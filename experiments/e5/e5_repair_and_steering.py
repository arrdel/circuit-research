"""Day 8 Task 1: E5 Repair (H5 Test) + Meral-Style Fixed Steering Comparison."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import socket
import time
from pathlib import Path

from dataclasses import asdict
import diffusers
import numpy as np
import torch
import transformers

from evaluation.causal_metrics import (
    compute_pair_causal_outcome,
    summarize_causal_outcomes,
)
from evaluation.spatial_eval import SpatialColorEvaluator
from instrumentation.hooks import ActivationCache, DiTHookManager
from interventions.patching import InterventionController, InterventionSpec
from models.pixart_sigma import DEFAULT_MODEL_ID, PixArtSigmaRunner
from visualization.heatmaps import save_counterfactual_grid


MODEL_512 = DEFAULT_MODEL_ID
MODEL_1024 = "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS"
SEEDS = [42, 123, 456]
PEAK_STEPS = [4, 5, 6, 7]
CONSOL_STEPS = [8, 9, 10, 11]

E1_COALITION = {10: [6, 8, 15], 11: [1, 11, 13]}
# Matched-footprint off-circuit random control: 1 head in L14, 6 heads in L14-15, 2 layers attn1_out in L16-17.
RANDOM_MATCHED_SINGLE = (14, [10])
RANDOM_MATCHED_COALITION = {14: [1, 4, 9], 15: [2, 7, 12]}
RANDOM_MATCHED_ATTN1 = [16, 17]

# E4 terse dev pairs used to fit Meral-style input-independent steering vectors (no reward, disjoint from E0 p4/p5).
STEERING_FIT_PROMPTS = [
    (
        "A green umbrella to the left of a purple clock on a plain white background",
        "A green umbrella on the left and a purple clock on the right, clean studio photo",
    ),
    (
        "A purple book to the left of a yellow banana on a plain white background",
        "A purple book on the left and a yellow banana on the right, clean studio photo",
    ),
    (
        "A blue car to the left of a red apple on a plain white background",
        "A blue car on the left and a red apple on the right, clean studio photo",
    ),
    (
        "A green chair to the left of a yellow cat on a plain white background",
        "A green chair on the left and a yellow cat on the right, clean studio photo",
    ),
]

E5_CASES = [
    {
        "case_group": "p4_multi_object",
        "terse_prompt": "Red cube left of blue sphere, green cylinder in front.",
        "donor_prompt": "A red cube on the left and a blue sphere on the right, green cylinder in front, clean studio photo",
        "obj_a": "cube",
        "obj_b": "sphere",
        "color_a": "red",
        "color_b": "blue",
        "extra_obj": "cylinder",
        "extra_color": "green",
    },
    {
        "case_group": "p5_numeracy",
        "terse_prompt": "Two red cubes and one blue sphere.",
        "donor_prompt": "Two red cubes on the left and one blue sphere on the right, clean studio photo",
        "obj_a": "cube",
        "obj_b": "sphere",
        "color_a": "red",
        "color_b": "blue",
        "extra_obj": None,
        "extra_color": None,
    },
]


def _build_specs(mode: str, src_cache: ActivationCache, seed: int = 0) -> list[InterventionSpec]:
    if mode == "combined_circuit":
        specs = [
            InterventionSpec(
                kind="patch",
                hook_point="attn2_head_pre_proj",
                layers=[3],
                steps=PEAK_STEPS,
                heads=[2],
                source_cache=src_cache,
                branch="cond",
            )
        ]
        for l_idx, h_list in E1_COALITION.items():
            specs.append(
                InterventionSpec(
                    kind="patch",
                    hook_point="attn2_head_pre_proj",
                    layers=[l_idx],
                    steps=PEAK_STEPS,
                    heads=h_list,
                    source_cache=src_cache,
                    branch="cond",
                )
            )
        specs.append(
            InterventionSpec(
                kind="patch",
                hook_point="attn1_out",
                layers=[6, 7],
                steps=CONSOL_STEPS,
                source_cache=src_cache,
                branch="cond",
            )
        )
        return specs

    if mode == "random_matched_control":
        # Exact matched parameter/tensor footprint at off-circuit layers L14-17.
        specs = [
            InterventionSpec(
                kind="patch",
                hook_point="attn2_head_pre_proj",
                layers=[RANDOM_MATCHED_SINGLE[0]],
                steps=PEAK_STEPS,
                heads=RANDOM_MATCHED_SINGLE[1],
                source_cache=src_cache,
                branch="cond",
            )
        ]
        for l_idx, h_list in RANDOM_MATCHED_COALITION.items():
            specs.append(
                InterventionSpec(
                    kind="patch",
                    hook_point="attn2_head_pre_proj",
                    layers=[l_idx],
                    steps=PEAK_STEPS,
                    heads=h_list,
                    source_cache=src_cache,
                    branch="cond",
                )
            )
        specs.append(
            InterventionSpec(
                kind="patch",
                hook_point="attn1_out",
                layers=RANDOM_MATCHED_ATTN1,
                steps=CONSOL_STEPS,
                source_cache=src_cache,
                branch="cond",
            )
        )
        return specs

    if mode == "random_norm_matched":
        # Norm-matched Gaussian noise at the exact circuit sites.
        specs = [
            InterventionSpec(
                kind="random_norm_matched",
                hook_point="attn2_head_pre_proj",
                layers=[3],
                steps=PEAK_STEPS,
                heads=[2],
                branch="cond",
                seed=seed + 11,
            )
        ]
        for l_idx, h_list in E1_COALITION.items():
            specs.append(
                InterventionSpec(
                    kind="random_norm_matched",
                    hook_point="attn2_head_pre_proj",
                    layers=[l_idx],
                    steps=PEAK_STEPS,
                    heads=h_list,
                    branch="cond",
                    seed=seed + 23 + l_idx,
                )
            )
        specs.append(
            InterventionSpec(
                kind="random_norm_matched",
                hook_point="attn1_out",
                layers=[6, 7],
                steps=CONSOL_STEPS,
                branch="cond",
                seed=seed + 53,
            )
        )
        return specs

    if mode == "fixed_steering":
        # Meral-style input-independent constant steering vector added at the circuit sites.
        specs = [
            InterventionSpec(
                kind="add",
                hook_point="attn2_head_pre_proj",
                layers=[3],
                steps=PEAK_STEPS,
                heads=[2],
                source_cache=src_cache,
                branch="cond",
                alpha=1.0,
            )
        ]
        for l_idx, h_list in E1_COALITION.items():
            specs.append(
                InterventionSpec(
                    kind="add",
                    hook_point="attn2_head_pre_proj",
                    layers=[l_idx],
                    steps=PEAK_STEPS,
                    heads=h_list,
                    source_cache=src_cache,
                    branch="cond",
                    alpha=1.0,
                )
            )
        specs.append(
            InterventionSpec(
                kind="add",
                hook_point="attn1_out",
                layers=[6, 7],
                steps=CONSOL_STEPS,
                source_cache=src_cache,
                branch="cond",
                alpha=1.0,
            )
        )
        return specs

    raise ValueError(f"Unknown mode: {mode}")


def _fit_meral_steering_cache(
    runner: PixArtSigmaRunner,
    resolution: int,
    fit_seeds: list[int] | None = None,
) -> ActivationCache:
    """Fit input-independent constant steering vectors from donor - terse residuals (no reward)."""
    if fit_seeds is None:
        fit_seeds = [42, 123]

    prompts = []
    for t_p, d_p in STEERING_FIT_PROMPTS:
        prompts.extend([t_p, d_p])
    encoded = runner.encode_and_cache_prompts(prompts)
    neg_entry = encoded[""]

    accum: dict[tuple[int, int, str], list[torch.Tensor]] = {}

    for t_p, d_p in STEERING_FIT_PROMPTS:
        for sd in fit_seeds:
            mgr_t = DiTHookManager(
                runner.transformer,
                layers=[3, 6, 7, 10, 11],
                hook_points=["attn2_head_pre_proj", "attn1_out"],
                steps=PEAK_STEPS + CONSOL_STEPS,
                branch="cond",
                store_cpu=True,
            )
            with mgr_t.active() as t_cache:
                runner.generate(
                    prompt_entry=encoded[t_p],
                    negative_entry=neg_entry,
                    seed=sd,
                    height=resolution,
                    width=resolution,
                    step_callbacks=[mgr_t],
                )
                mgr_t.cache = ActivationCache()

            mgr_d = DiTHookManager(
                runner.transformer,
                layers=[3, 6, 7, 10, 11],
                hook_points=["attn2_head_pre_proj", "attn1_out"],
                steps=PEAK_STEPS + CONSOL_STEPS,
                branch="cond",
                store_cpu=True,
            )
            with mgr_d.active() as d_cache:
                runner.generate(
                    prompt_entry=encoded[d_p],
                    negative_entry=neg_entry,
                    seed=sd,
                    height=resolution,
                    width=resolution,
                    step_callbacks=[mgr_d],
                )
                mgr_d.cache = ActivationCache()

            for step_idx in PEAK_STEPS:
                for l_idx in [3, 10, 11]:
                    diff = d_cache.get(step_idx, l_idx, "attn2_head_pre_proj").float() - t_cache.get(
                        step_idx, l_idx, "attn2_head_pre_proj"
                    ).float()
                    # Constant shift vector across tokens: shape (1, 1, D)
                    const_vec = diff.mean(dim=1, keepdim=True)
                    accum.setdefault((step_idx, l_idx, "attn2_head_pre_proj"), []).append(const_vec)

            for step_idx in CONSOL_STEPS:
                for l_idx in [6, 7]:
                    diff = d_cache.get(step_idx, l_idx, "attn1_out").float() - t_cache.get(
                        step_idx, l_idx, "attn1_out"
                    ).float()
                    const_vec = diff.mean(dim=1, keepdim=True)
                    accum.setdefault((step_idx, l_idx, "attn1_out"), []).append(const_vec)

    steering_cache = ActivationCache()
    for (step_idx, l_idx, hp), vecs in accum.items():
        mean_vec = torch.stack(vecs, dim=0).mean(dim=0)  # (1, 1, D)
        steering_cache.set(step_idx, l_idx, hp, mean_vec)
    return steering_cache


def _detect_all_boxes(evaluator: SpatialColorEvaluator, image, caption: str) -> list:
    from evaluation.spatial_eval import DetectionBox

    evaluator.load()
    w, h = image.size
    inputs = evaluator._det_processor(images=image, text=caption, return_tensors="pt").to(evaluator.device)
    with torch.no_grad():
        outputs = evaluator._det_model(**inputs)
    results = evaluator._det_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=evaluator.box_threshold,
        text_threshold=evaluator.text_threshold,
        target_sizes=[(h, w)],
    )[0]
    labels = results.get("text_labels", results.get("labels", []))
    boxes = []
    for box_t, score_t, lbl in zip(results["boxes"], results["scores"], labels):
        x1, y1, x2, y2 = box_t.tolist()
        boxes.append(
            DetectionBox(
                label=str(lbl),
                score=float(score_t.item()),
                x1=max(0.0, min(1.0, x1 / w)),
                y1=max(0.0, min(1.0, y1 / h)),
                x2=max(0.0, min(1.0, x2 / w)),
                y2=max(0.0, min(1.0, y2 / h)),
            )
        )
    return boxes


def _evaluate_extra_metrics(
    evaluator: SpatialColorEvaluator,
    image,
    case: dict,
) -> dict:
    """Check extra object detection/color for p4 (cylinder) and cube count for p5."""
    out = {}
    if case["extra_obj"] is not None:
        dets = _detect_all_boxes(evaluator, image, f"{case['obj_a']} . {case['obj_b']} . {case['extra_obj']} .")
        cyl_boxes = [d for d in dets if case["extra_obj"] in d.label.lower()]
        out["extra_obj_detected"] = len(cyl_boxes) > 0
        out["extra_obj_count"] = len(cyl_boxes)
        if cyl_boxes:
            best_cyl = max(cyl_boxes, key=lambda d: d.score)
            m_red = evaluator.score_crop_colors(image, best_cyl, case["extra_obj"], case["extra_color"], "red")
            m_blue = evaluator.score_crop_colors(image, best_cyl, case["extra_obj"], case["extra_color"], "blue")
            m = min(m_red, m_blue)
            out["extra_obj_color_margin"] = m
            out["extra_obj_color_correct"] = m > 0.0
        else:
            out["extra_obj_color_margin"] = None
            out["extra_obj_color_correct"] = False
    if case["case_group"] == "p5_numeracy":
        dets = _detect_all_boxes(evaluator, image, "cube . sphere .")
        cubes = [d for d in dets if "cube" in d.label.lower()]
        spheres = [d for d in dets if "sphere" in d.label.lower()]
        out["cube_count"] = len(cubes)
        out["sphere_count"] = len(spheres)
        out["numeracy_exact"] = len(cubes) == 2 and len(spheres) == 1
    return out


def run_checkpoint(
    model_id: str,
    ckpt_label: str,
    resolution: int,
    gen_device: str,
    eval_device: str,
    img_dir: Path,
) -> dict:
    print(f"\n=== Running E5 on {ckpt_label} ({model_id}, {resolution}x{resolution}) ===")
    runner = PixArtSigmaRunner(model_id=model_id, device=gen_device, dtype=torch.bfloat16)
    prompts = []
    for c in E5_CASES:
        prompts.extend([c["terse_prompt"], c["donor_prompt"]])
    encoded = runner.encode_and_cache_prompts(prompts)
    neg_entry = encoded[""]
    runner.load_denoiser()

    evaluator = SpatialColorEvaluator(device=eval_device, box_threshold=0.18, text_threshold=0.18)
    evaluator.load()

    print(f"[{ckpt_label}] Fitting Meral-style fixed steering vectors on 4 disjoint dev prompts x 2 seeds...")
    steering_cache = _fit_meral_steering_cache(runner, resolution=resolution)

    modes = ["combined_circuit", "random_matched_control", "random_norm_matched", "fixed_steering"]
    outcomes_by_mode: dict[str, list] = {m: [] for m in modes}
    outcomes_by_group: dict[str, dict[str, list]] = {
        c["case_group"]: {m: [] for m in modes} for c in E5_CASES
    }
    instance_records = []
    grid_rows = []

    all_layers = sorted({3, 6, 7, 10, 11, 14, 15, 16, 17})

    for c in E5_CASES:
        for sd in SEEDS:
            cid = f"{ckpt_label}_{c['case_group']}_s{sd}"
            res_terse = runner.generate(
                prompt_entry=encoded[c["terse_prompt"]],
                negative_entry=neg_entry,
                seed=sd,
                height=resolution,
                width=resolution,
            )
            ev_terse = evaluator.evaluate_image(
                res_terse.image,
                obj_a=c["obj_a"],
                obj_b=c["obj_b"],
                color_a=c["color_a"],
                color_b=c["color_b"],
                expected_relation="left",
            )
            extra_terse = _evaluate_extra_metrics(evaluator, res_terse.image, c)

            mgr = DiTHookManager(
                runner.transformer,
                layers=all_layers,
                hook_points=["attn2_head_pre_proj", "attn1_out"],
                steps=PEAK_STEPS + CONSOL_STEPS,
                branch="cond",
                store_cpu=True,
            )
            with mgr.active() as d_cache:
                res_donor = runner.generate(
                    prompt_entry=encoded[c["donor_prompt"]],
                    negative_entry=neg_entry,
                    seed=sd,
                    height=resolution,
                    width=resolution,
                    step_callbacks=[mgr],
                )
                mgr.cache = ActivationCache()
            ev_donor = evaluator.evaluate_image(
                res_donor.image,
                obj_a=c["obj_a"],
                obj_b=c["obj_b"],
                color_a=c["color_a"],
                color_b=c["color_b"],
                expected_relation="left",
            )
            extra_donor = _evaluate_extra_metrics(evaluator, res_donor.image, c)

            res_terse.image.save(img_dir / f"{cid}_terse.png")
            res_donor.image.save(img_dir / f"{cid}_donor.png")

            row_tiles = [("Donor", res_donor.image), ("Terse Base", res_terse.image)]
            per_mode = {}

            for mode in modes:
                src = steering_cache if mode == "fixed_steering" else d_cache
                specs = _build_specs(mode, src, seed=sd)
                ctrl = InterventionController(runner.transformer, specs)
                with ctrl.active():
                    res_p = runner.generate(
                        prompt_entry=encoded[c["terse_prompt"]],
                        negative_entry=neg_entry,
                        seed=sd,
                        height=resolution,
                        width=resolution,
                        step_callbacks=[ctrl],
                    )
                res_p.image.save(img_dir / f"{cid}_{mode}.png")
                ev_p = evaluator.evaluate_image(
                    res_p.image,
                    obj_a=c["obj_a"],
                    obj_b=c["obj_b"],
                    color_a=c["color_a"],
                    color_b=c["color_b"],
                    expected_relation="left",
                )
                extra_p = _evaluate_extra_metrics(evaluator, res_p.image, c)

                outc = compute_pair_causal_outcome(
                    pair_id=cid,
                    task="spatial_lr",
                    clean=ev_donor,
                    corrupt=ev_terse,
                    patched=ev_p,
                    clean_relation="left",
                    corrupt_relation="right",
                )
                outcomes_by_mode[mode].append(outc)
                outcomes_by_group[c["case_group"]][mode].append(outc)

                per_mode[mode] = {
                    "dx": ev_p.dx,
                    "relation_pred": ev_p.relation_pred,
                    "relation_correct": ev_p.relation_correct,
                    "color_binding_correct": ev_p.color_binding_correct,
                    "both_detected": ev_p.both_detected,
                    "valid_counterfactual": outc.valid_counterfactual,
                    "tau_toward_donor": outc.tau,
                    "flipped": outc.flipped_to_clean,
                    "sigma": outc.sigma_non_target,
                    "extra": extra_p,
                }
                short_name = {
                    "combined_circuit": "Combined",
                    "random_matched_control": "RandMatched",
                    "random_norm_matched": "RandNorm",
                    "fixed_steering": "FixedSteer",
                }[mode]
                row_tiles.append((short_name, res_p.image))
                tau_str = f"{outc.tau:.4f}" if outc.tau is not None else "None"
                print(
                    f"[{cid}] {mode:<22} | dx={ev_p.dx} rel={ev_p.relation_pred} "
                    f"tau={tau_str} valid={outc.valid_counterfactual} color_ok={ev_p.color_binding_correct}"
                )

            grid_rows.append((cid, row_tiles))
            instance_records.append(
                {
                    "case_id": cid,
                    "case_group": c["case_group"],
                    "seed": sd,
                    "terse_prompt": c["terse_prompt"],
                    "donor_prompt": c["donor_prompt"],
                    "terse_base": {
                        "dx": ev_terse.dx,
                        "relation_pred": ev_terse.relation_pred,
                        "relation_correct": ev_terse.relation_correct,
                        "color_binding_correct": ev_terse.color_binding_correct,
                        "both_detected": ev_terse.both_detected,
                        "extra": extra_terse,
                    },
                    "donor_base": {
                        "dx": ev_donor.dx,
                        "relation_pred": ev_donor.relation_pred,
                        "relation_correct": ev_donor.relation_correct,
                        "color_binding_correct": ev_donor.color_binding_correct,
                        "both_detected": ev_donor.both_detected,
                        "extra": extra_donor,
                    },
                    "interventions": per_mode,
                }
            )

    save_counterfactual_grid(
        grid_rows,
        Path(f"experiments/e5/e5_{ckpt_label.lower().replace('-', '_')}_grid.png"),
        tile_size=224,
    )

    summary_all = {m: asdict(summarize_causal_outcomes(outcomes_by_mode[m])) for m in modes}
    summary_by_group = {
        grp: {m: asdict(summarize_causal_outcomes(outcomes_by_group[grp][m])) for m in modes}
        for grp in outcomes_by_group
    }

    comb_tau = summary_all["combined_circuit"]["tau_mean"] or 0.0
    rand_m_tau = summary_all["random_matched_control"]["tau_mean"] or 0.0
    rand_n_tau = summary_all["random_norm_matched"]["tau_mean"] or 0.0
    steer_tau = summary_all["fixed_steering"]["tau_mean"] or 0.0

    h5_pass = bool(comb_tau > rand_m_tau and comb_tau > rand_n_tau and comb_tau > 0.20)

    del runner
    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "checkpoint": model_id,
        "checkpoint_label": ckpt_label,
        "resolution": f"{resolution}x{resolution}",
        "n_instances": len(instance_records),
        "summary_overall": summary_all,
        "summary_by_group": summary_by_group,
        "h5_verdict": {
            "passed": h5_pass,
            "combined_tau": comb_tau,
            "random_matched_tau": rand_m_tau,
            "random_norm_matched_tau": rand_n_tau,
            "delta_vs_random_matched": comb_tau - rand_m_tau,
            "delta_vs_random_norm": comb_tau - rand_n_tau,
        },
        "steering_comparison": {
            "combined_tau": comb_tau,
            "fixed_steering_tau": steer_tau,
            "patching_minus_steering_tau": comb_tau - steer_tau,
            "combined_flip_rate": summary_all["combined_circuit"]["flip_rate"],
            "fixed_steering_flip_rate": summary_all["fixed_steering"]["flip_rate"],
        },
        "instances": instance_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-device", default="cuda:0")
    parser.add_argument("--eval-device", default="cuda:1")
    args = parser.parse_args()

    t0 = time.time()
    img_dir = Path("experiments/e5/images")
    img_dir.mkdir(parents=True, exist_ok=True)

    res_512 = run_checkpoint(MODEL_512, "512-MS", 512, args.gen_device, args.eval_device, img_dir)
    res_1024 = run_checkpoint(MODEL_1024, "1024-MS", 1024, args.gen_device, args.eval_device, img_dir)

    out = {
        "experiment": "E5_repair_and_steering",
        "host": socket.gethostname(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "results_512_ms": res_512,
        "results_1024_ms": res_1024,
    }

    out_path = Path("experiments/e5/e5_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
