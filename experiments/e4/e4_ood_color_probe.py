"""Day 8 Task 2: OOD Color Failure Probe (Weak Color Priors & Cross-OOD Donor)."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import socket
import time
from pathlib import Path

from dataclasses import asdict
import diffusers
import torch
import transformers

from benchmark.counterfactual_pairs import (
    COLORS,
    OOD_OBJECTS,
    CounterfactualPair,
    _distinct_color_pairs,
    _distinct_object_pairs,
    build_color_binding_pairs,
)
from evaluation.causal_metrics import (
    compute_pair_causal_outcome,
    summarize_causal_outcomes,
)
from evaluation.spatial_eval import SpatialColorEvaluator
from instrumentation.hooks import ActivationCache, DiTHookManager
from interventions.patching import InterventionController, InterventionSpec
from models.pixart_sigma import DEFAULT_MODEL_ID, PixArtSigmaRunner
from visualization.heatmaps import save_counterfactual_grid


WEAK_COLOR_PRIOR_OOD_OBJECTS: tuple[str, ...] = (
    "pillow",
    "bucket",
    "towel",
    "box",
    "lamp",
    "plate",
)

SEEDS = [42, 123, 456]
PEAK_STEPS = [4, 5, 6, 7]


def build_weak_prior_color_pairs(num_pairs: int = 18, base_seed: int = 8000) -> list[CounterfactualPair]:
    rng = random.Random(base_seed)
    obj_pairs = _distinct_object_pairs(WEAK_COLOR_PRIOR_OOD_OBJECTS)
    color_pairs = _distinct_color_pairs(COLORS)
    rng.shuffle(obj_pairs)
    pairs = []
    for idx in range(num_pairs):
        obj_a, obj_b = obj_pairs[idx % len(obj_pairs)]
        c_a, c_b = color_pairs[(idx * 7 + rng.randrange(len(color_pairs))) % len(color_pairs)]
        tpl = "A {color_a} {obj_a} on the left and a {color_b} {obj_b} on the right, clean studio photo"
        pairs.append(
            CounterfactualPair(
                pair_id=f"weak_prior_ood_{idx:04d}",
                task="color_binding",
                split="ood",
                clean_prompt=tpl.format(color_a=c_a, obj_a=obj_a, color_b=c_b, obj_b=obj_b),
                corrupt_prompt=tpl.format(color_a=c_b, obj_a=obj_a, color_b=c_a, obj_b=obj_b),
                obj_a=obj_a,
                obj_b=obj_b,
                color_a_clean=c_a,
                color_b_clean=c_b,
                color_a_corrupt=c_b,
                color_b_corrupt=c_a,
                relation_clean="left",
                relation_corrupt="left",
                template_id="fixed_lr_swap_colors",
                seed=base_seed + idx,
            )
        )
    return pairs


def _select_valid_pairs(
    runner: PixArtSigmaRunner,
    evaluator: SpatialColorEvaluator,
    candidates: list[CounterfactualPair],
    encoded: dict,
    neg_entry,
    num_pairs: int = 3,
    label: str = "probe",
) -> list[CounterfactualPair]:
    chosen: list[CounterfactualPair] = []
    for pair in candidates:
        if len(chosen) >= num_pairs:
            break
        valid_seeds = 0
        for sd in SEEDS:
            res_c = runner.generate(prompt_entry=encoded[pair.clean_prompt], negative_entry=neg_entry, seed=sd)
            res_r = runner.generate(prompt_entry=encoded[pair.corrupt_prompt], negative_entry=neg_entry, seed=sd)
            ev_c = evaluator.evaluate_image(
                res_c.image,
                obj_a=pair.obj_a,
                obj_b=pair.obj_b,
                color_a=pair.color_a_clean,
                color_b=pair.color_b_clean,
                expected_relation="left",
                compute_embedding=False,
            )
            ev_r_nat = evaluator.evaluate_image(
                res_r.image,
                obj_a=pair.obj_a,
                obj_b=pair.obj_b,
                color_a=pair.color_a_corrupt,
                color_b=pair.color_b_corrupt,
                expected_relation="left",
                compute_embedding=False,
            )
            ev_r_cln = evaluator.evaluate_image(
                res_r.image,
                obj_a=pair.obj_a,
                obj_b=pair.obj_b,
                color_a=pair.color_a_clean,
                color_b=pair.color_b_clean,
                expected_relation="left",
                compute_embedding=False,
            )
            ok = bool(
                ev_c.both_detected
                and ev_c.color_binding_correct
                and ev_r_nat.both_detected
                and ev_r_nat.color_binding_correct
                and ((ev_c.color_a_margin or 0.0) + (ev_c.color_b_margin or 0.0))
                - ((ev_r_cln.color_a_margin or 0.0) + (ev_r_cln.color_b_margin or 0.0))
                > 0.02
            )
            if ok:
                valid_seeds += 1
        if valid_seeds >= 2:
            chosen.append(pair)
            print(f"[{label}] Selected {pair.pair_id} ({pair.color_a_clean} {pair.obj_a} / {pair.color_b_clean} {pair.obj_b}, {valid_seeds}/3 valid)")
    return chosen


def _run_color_probe_variant(
    runner: PixArtSigmaRunner,
    evaluator: SpatialColorEvaluator,
    chosen: list[CounterfactualPair],
    encoded: dict,
    neg_entry,
    variant_name: str,
    cross_ood_donor_map: dict[str, str] | None = None,
    grid_path: Path | None = None,
) -> dict:
    """Evaluate L10-11, L11H01, random_head, and seed_variation on a list of pairs."""
    instances = [(p, sd) for p in chosen for sd in SEEDS]
    clean_caches = {}
    shifted_caches = {}
    clean_evals = {}
    corrupt_evals = {}
    clean_imgs = {}
    corrupt_imgs = {}

    for pair, sd in instances:
        iid = f"{pair.pair_id}_s{sd}"
        donor_prompt = (
            cross_ood_donor_map[pair.pair_id]
            if cross_ood_donor_map is not None
            else pair.clean_prompt
        )
        mgr_c = DiTHookManager(
            runner.transformer,
            layers=[10, 11],
            hook_points=["attn2_out", "attn2_head_pre_proj"],
            steps=PEAK_STEPS,
            branch="cond",
            store_cpu=True,
        )
        with mgr_c.active() as cc:
            res_c = runner.generate(
                prompt_entry=encoded[donor_prompt],
                negative_entry=neg_entry,
                seed=sd,
                step_callbacks=[mgr_c],
            )
            mgr_c.cache = ActivationCache()

        res_r = runner.generate(
            prompt_entry=encoded[pair.corrupt_prompt],
            negative_entry=neg_entry,
            seed=sd,
        )

        # Evaluate clean reference on target's clean colors (or donor's clean image if same-pair)
        res_c_target = (
            res_c
            if cross_ood_donor_map is None
            else runner.generate(prompt_entry=encoded[pair.clean_prompt], negative_entry=neg_entry, seed=sd)
        )
        ev_c = evaluator.evaluate_image(
            res_c_target.image,
            obj_a=pair.obj_a,
            obj_b=pair.obj_b,
            color_a=pair.color_a_clean,
            color_b=pair.color_b_clean,
            expected_relation="left",
        )
        ev_r = evaluator.evaluate_image(
            res_r.image,
            obj_a=pair.obj_a,
            obj_b=pair.obj_b,
            color_a=pair.color_a_clean,
            color_b=pair.color_b_clean,
            expected_relation="left",
        )

        mgr_sh = DiTHookManager(
            runner.transformer,
            layers=[10, 11],
            hook_points=["attn2_out", "attn2_head_pre_proj"],
            steps=PEAK_STEPS,
            branch="cond",
            store_cpu=True,
        )
        with mgr_sh.active() as sc:
            runner.generate(
                prompt_entry=encoded[donor_prompt],
                negative_entry=neg_entry,
                seed=sd + 999,
                step_callbacks=[mgr_sh],
            )
            mgr_sh.cache = ActivationCache()

        clean_caches[iid] = cc
        shifted_caches[iid] = sc
        clean_evals[iid] = ev_c
        corrupt_evals[iid] = ev_r
        clean_imgs[iid] = res_c_target.image
        corrupt_imgs[iid] = res_r.image

    specs_map = {
        "L10-11_W1": lambda cc, sc: [
            InterventionSpec(
                kind="patch",
                hook_point="attn2_out",
                layers=[10, 11],
                steps=PEAK_STEPS,
                source_cache=cc,
                branch="cond",
            )
        ],
        "L11H01_W1": lambda cc, sc: [
            InterventionSpec(
                kind="patch",
                hook_point="attn2_head_pre_proj",
                layers=[11],
                steps=PEAK_STEPS,
                heads=[1],
                source_cache=cc,
                branch="cond",
            )
        ],
        "random_head": lambda cc, sc: [
            InterventionSpec(
                kind="patch",
                hook_point="attn2_head_pre_proj",
                layers=[10],
                steps=PEAK_STEPS,
                heads=[2],
                source_cache=cc,
                branch="cond",
            )
        ],
        "seed_variation_L10-11": lambda cc, sc: [
            InterventionSpec(
                kind="patch",
                hook_point="attn2_out",
                layers=[10, 11],
                steps=PEAK_STEPS,
                source_cache=sc,
                branch="cond",
            )
        ],
        "seed_variation_L11H01": lambda cc, sc: [
            InterventionSpec(
                kind="patch",
                hook_point="attn2_head_pre_proj",
                layers=[11],
                steps=PEAK_STEPS,
                heads=[1],
                source_cache=sc,
                branch="cond",
            )
        ],
    }

    summary = {}
    grid_rows = []
    img_by_iid: dict[str, dict] = {f"{p.pair_id}_s{sd}": {} for p, sd in instances}

    for cname, spec_fn in specs_map.items():
        outcomes = []
        for pair, sd in instances:
            iid = f"{pair.pair_id}_s{sd}"
            specs = spec_fn(clean_caches[iid], shifted_caches[iid])
            ctrl = InterventionController(runner.transformer, specs)
            with ctrl.active():
                res_p = runner.generate(
                    prompt_entry=encoded[pair.corrupt_prompt],
                    negative_entry=neg_entry,
                    seed=sd,
                    step_callbacks=[ctrl],
                )
            ev_p = evaluator.evaluate_image(
                res_p.image,
                obj_a=pair.obj_a,
                obj_b=pair.obj_b,
                color_a=pair.color_a_clean,
                color_b=pair.color_b_clean,
                expected_relation="left",
            )
            outc = compute_pair_causal_outcome(
                pair_id=iid,
                task="color_binding",
                clean=clean_evals[iid],
                corrupt=corrupt_evals[iid],
                patched=ev_p,
                clean_relation="left",
                corrupt_relation="left",
            )
            outcomes.append(outc)
            img_by_iid[iid][cname] = res_p.image

        summary[cname] = asdict(summarize_causal_outcomes(outcomes))
        print(
            f"[{variant_name}] {cname:<22} | n_valid={summary[cname]['n_valid']}/{summary[cname]['n_total']} "
            f"tau={summary[cname]['tau_mean']:.4f} flip={summary[cname]['flip_rate']:.4f}"
        )

    if grid_path is not None:
        for pair in chosen:
            iid = f"{pair.pair_id}_s42"
            grid_rows.append(
                (
                    pair.pair_id,
                    [
                        ("Clean", clean_imgs[iid]),
                        ("Corrupt", corrupt_imgs[iid]),
                        ("L10-11", img_by_iid[iid]["L10-11_W1"]),
                        ("L11H01", img_by_iid[iid]["L11H01_W1"]),
                        ("SeedVar", img_by_iid[iid]["seed_variation_L10-11"]),
                    ],
                )
            )
        save_counterfactual_grid(grid_rows, grid_path, tile_size=224)

    return {
        "n_pairs": len(chosen),
        "n_instances": len(instances),
        "pairs": [p.to_dict() for p in chosen],
        "conditions": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-device", default="cuda:2")
    parser.add_argument("--eval-device", default="cuda:3")
    args = parser.parse_args()

    t0 = time.time()
    runner = PixArtSigmaRunner(model_id=DEFAULT_MODEL_ID, device=args.gen_device, dtype=torch.bfloat16)
    evaluator = SpatialColorEvaluator(device=args.eval_device, box_threshold=0.18, text_threshold=0.18)

    weak_candidates = build_weak_prior_color_pairs(num_pairs=18, base_seed=8000)
    orig_ood_all = [
        p
        for p in build_color_binding_pairs(
            num_dev=6, num_test=6, num_ood=30, templates=("fixed_lr_swap_colors",), base_seed=6000
        )
        if p.split == "ood"
    ]

    # Build cross-OOD donor prompts (different OOD objects carrying the exact same target colors).
    cross_donor_prompts = {}
    extra_prompts = []
    for i, p in enumerate(orig_ood_all[:10]):
        # Pick two OOD objects disjoint from (p.obj_a, p.obj_b)
        other_objs = [o for o in OOD_OBJECTS if o not in (p.obj_a, p.obj_b)]
        d_obj_a, d_obj_b = other_objs[i % len(other_objs)], other_objs[(i + 1) % len(other_objs)]
        dp = f"A {p.color_a_clean} {d_obj_a} on the left and a {p.color_b_clean} {d_obj_b} on the right, clean studio photo"
        cross_donor_prompts[p.pair_id] = dp
        extra_prompts.append(dp)

    all_prompts = (
        [p.clean_prompt for p in weak_candidates]
        + [p.corrupt_prompt for p in weak_candidates]
        + [p.clean_prompt for p in orig_ood_all[:10]]
        + [p.corrupt_prompt for p in orig_ood_all[:10]]
        + extra_prompts
    )
    encoded = runner.encode_and_cache_prompts(all_prompts)
    neg_entry = encoded[""]
    runner.load_denoiser()
    evaluator.load()

    chosen_weak = _select_valid_pairs(
        runner, evaluator, weak_candidates, encoded, neg_entry, num_pairs=3, label="weak_prior_ood"
    )
    chosen_orig_ood = _select_valid_pairs(
        runner, evaluator, orig_ood_all[:10], encoded, neg_entry, num_pairs=3, label="orig_ood"
    )

    res_weak = _run_color_probe_variant(
        runner,
        evaluator,
        chosen_weak,
        encoded,
        neg_entry,
        variant_name="weak_color_prior_ood",
        cross_ood_donor_map=None,
        grid_path=Path("experiments/e4/e4_ood_weak_prior_color_grid.png"),
    )

    res_cross_ood = _run_color_probe_variant(
        runner,
        evaluator,
        chosen_orig_ood,
        encoded,
        neg_entry,
        variant_name="cross_ood_donor_to_ood",
        cross_ood_donor_map=cross_donor_prompts,
        grid_path=Path("experiments/e4/e4_ood_cross_donor_color_grid.png"),
    )

    weak_l11 = res_weak["conditions"]["L11H01_W1"]["tau_mean"]
    weak_l10 = res_weak["conditions"]["L10-11_W1"]["tau_mean"]
    weak_sv = res_weak["conditions"]["seed_variation_L10-11"]["tau_mean"]
    cross_l11 = res_cross_ood["conditions"]["L11H01_W1"]["tau_mean"]

    if weak_l10 > 0.25 and weak_l10 > weak_sv:
        diagnosis = "prior_driven"
    else:
        diagnosis = "circuit_bound"

    out = {
        "experiment": "E4_ood_color_probe",
        "checkpoint": DEFAULT_MODEL_ID,
        "checkpoint_label": "512-MS",
        "host": socket.gethostname(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "weak_color_prior_objects": list(WEAK_COLOR_PRIOR_OOD_OBJECTS),
        "variant_weak_color_prior_ood": res_weak,
        "variant_cross_ood_donor_L11H01": res_cross_ood,
        "diagnosis": {
            "conclusion": diagnosis,
            "weak_prior_L10_11_tau": weak_l10,
            "weak_prior_L11H01_tau": weak_l11,
            "weak_prior_seed_variation_tau": weak_sv,
            "cross_ood_donor_L11H01_tau": cross_l11,
        },
    }

    out_path = Path("experiments/e4/e4_ood_color_probe.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s | diagnosis={diagnosis}")

    del runner
    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
