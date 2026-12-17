"""Day 9 Task 2: Self-Attention (attn1_out) Layout-Channel Sweep across L0-27 @ W2[8-11]."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import socket
import time
from dataclasses import asdict
from pathlib import Path

import diffusers
import matplotlib.pyplot as plt
import torch
import transformers

from benchmark.counterfactual_pairs import CounterfactualPair, build_spatial_lr_pairs
from evaluation.causal_metrics import (
    compute_pair_causal_outcome,
    summarize_causal_outcomes,
)
from evaluation.spatial_eval import SpatialColorEvaluator
from instrumentation.hooks import ActivationCache, DiTHookManager
from interventions.patching import InterventionController, InterventionSpec
from models.pixart_sigma import DEFAULT_MODEL_ID, PixArtSigmaRunner


SEEDS = [42, 123, 456]
W2_STEPS = [8, 9, 10, 11]
W4_STEPS = [16, 17, 18, 19]
LAYER_GROUPS = [(2 * i, 2 * i + 1) for i in range(14)]


def _select_e1_test_instances(
    runner: PixArtSigmaRunner,
    encoded: dict,
    evaluator: SpatialColorEvaluator,
    candidates: list[CounterfactualPair],
    target_pairs: int = 6,
) -> list[tuple[CounterfactualPair, int]]:
    neg_entry = encoded[""]
    chosen: list[CounterfactualPair] = []
    for pair in candidates:
        if len(chosen) >= target_pairs:
            break
        valid_seeds = 0
        for sd in SEEDS:
            res_c = runner.generate(prompt_entry=encoded[pair.clean_prompt], negative_entry=neg_entry, seed=sd)
            ev_c = evaluator.evaluate_image(
                res_c.image,
                obj_a=pair.obj_a,
                obj_b=pair.obj_b,
                color_a=pair.color_a_clean,
                color_b=pair.color_b_clean,
                expected_relation=pair.relation_clean,
                compute_embedding=False,
            )
            res_r = runner.generate(prompt_entry=encoded[pair.corrupt_prompt], negative_entry=neg_entry, seed=sd)
            ev_r = evaluator.evaluate_image(
                res_r.image,
                obj_a=pair.obj_a,
                obj_b=pair.obj_b,
                color_a=pair.color_a_corrupt,
                color_b=pair.color_b_corrupt,
                expected_relation=pair.relation_corrupt,
                compute_embedding=False,
            )
            if (
                ev_c.dx is not None
                and ev_r.dx is not None
                and ev_c.relation_pred == pair.relation_clean
                and ev_r.relation_pred == pair.relation_corrupt
                and (ev_c.dx - ev_r.dx) > 0.04
            ):
                valid_seeds += 1
        if valid_seeds >= 2:
            chosen.append(pair)
            print(f"[attn1_sweep] Selected {pair.pair_id} ({valid_seeds}/3 valid)")
    return [(p, sd) for p in chosen for sd in SEEDS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-device", default="cuda:0")
    parser.add_argument("--eval-device", default="cuda:1")
    args = parser.parse_args()

    t0 = time.time()
    all_pairs = build_spatial_lr_pairs(num_dev=32, num_test=64, num_ood=32, base_seed=1000)
    test_candidates = [p for p in all_pairs if p.split == "test"][:16]

    runner = PixArtSigmaRunner(model_id=DEFAULT_MODEL_ID, device=args.gen_device, dtype=torch.bfloat16)
    prompts = [p.clean_prompt for p in test_candidates] + [p.corrupt_prompt for p in test_candidates]
    encoded = runner.encode_and_cache_prompts(prompts)
    neg_entry = encoded[""]
    runner.load_denoiser()

    evaluator = SpatialColorEvaluator(device=args.eval_device, box_threshold=0.18, text_threshold=0.18)
    evaluator.load()

    instances = _select_e1_test_instances(runner, encoded, evaluator, test_candidates, target_pairs=6)

    clean_caches = {}
    corrupt_caches = {}
    clean_evals = {}
    corrupt_evals = {}

    all_layers = list(range(28))
    for pair, sd in instances:
        iid = f"{pair.pair_id}_s{sd}"
        mgr_c = DiTHookManager(
            runner.transformer,
            layers=all_layers,
            hook_points=["attn1_out", "attn2_head_pre_proj"],
            steps=W2_STEPS + W4_STEPS,
            branch="cond",
            store_cpu=True,
        )
        with mgr_c.active() as cc:
            res_c = runner.generate(
                prompt_entry=encoded[pair.clean_prompt], negative_entry=neg_entry, seed=sd, step_callbacks=[mgr_c]
            )
            mgr_c.cache = ActivationCache()

        mgr_r = DiTHookManager(
            runner.transformer,
            layers=[6, 7],
            hook_points=["attn1_out"],
            steps=W2_STEPS,
            branch="cond",
            store_cpu=True,
        )
        with mgr_r.active() as rc:
            res_r = runner.generate(
                prompt_entry=encoded[pair.corrupt_prompt], negative_entry=neg_entry, seed=sd, step_callbacks=[mgr_r]
            )
            mgr_r.cache = ActivationCache()

        clean_caches[iid] = cc
        corrupt_caches[iid] = rc
        clean_evals[iid] = evaluator.evaluate_image(
            res_c.image,
            obj_a=pair.obj_a,
            obj_b=pair.obj_b,
            color_a=pair.color_a_clean,
            color_b=pair.color_b_clean,
            expected_relation=pair.relation_clean,
        )
        corrupt_evals[iid] = evaluator.evaluate_image(
            res_r.image,
            obj_a=pair.obj_a,
            obj_b=pair.obj_b,
            color_a=pair.color_a_corrupt,
            color_b=pair.color_b_corrupt,
            expected_relation=pair.relation_corrupt,
        )

    layer_group_summaries = {}
    for l0, l1 in LAYER_GROUPS:
        gname = f"L{l0}-{l1}"
        outcomes = []
        for pair, sd in instances:
            iid = f"{pair.pair_id}_s{sd}"
            specs = [
                InterventionSpec(
                    kind="patch",
                    hook_point="attn1_out",
                    layers=[l0, l1],
                    steps=W2_STEPS,
                    source_cache=clean_caches[iid],
                    branch="cond",
                )
            ]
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
                color_a=pair.color_a_corrupt,
                color_b=pair.color_b_corrupt,
                expected_relation=pair.relation_corrupt,
            )
            outcomes.append(
                compute_pair_causal_outcome(
                    pair_id=iid,
                    task="spatial_lr",
                    clean=clean_evals[iid],
                    corrupt=corrupt_evals[iid],
                    patched=ev_p,
                    clean_relation=pair.relation_clean,
                    corrupt_relation=pair.relation_corrupt,
                )
            )
        summ = asdict(summarize_causal_outcomes(outcomes))
        layer_group_summaries[gname] = summ
        print(
            f"[attn1_out @ W2] {gname:<7} | n_valid={summ['n_valid']}/{summ['n_total']} "
            f"tau={summ['tau_mean']:.4f} flip={summ['flip_rate']:.4f} sigma={summ['sigma_mean']:.4f}"
        )

    # Controls: random_head (L3H10 @ W2) and same_prompt_noop (L6-7 attn1_out corrupt->corrupt @ W2)
    controls = {}
    ctrl_specs = {
        "random_head_L3H10_W2": lambda iid: [
            InterventionSpec(
                kind="patch",
                hook_point="attn2_head_pre_proj",
                layers=[3],
                steps=W2_STEPS,
                heads=[10],
                source_cache=clean_caches[iid],
                branch="cond",
            )
        ],
        "wrong_timestep_L6-7_W4": lambda iid: [
            InterventionSpec(
                kind="patch",
                hook_point="attn1_out",
                layers=[6, 7],
                steps=W4_STEPS,
                source_cache=clean_caches[iid],
                branch="cond",
            )
        ],
        "same_prompt_noop_L6-7_W2": lambda iid: [
            InterventionSpec(
                kind="patch",
                hook_point="attn1_out",
                layers=[6, 7],
                steps=W2_STEPS,
                source_cache=corrupt_caches[iid],
                branch="cond",
            )
        ],
    }

    for cname, fn in ctrl_specs.items():
        outcomes = []
        for pair, sd in instances:
            iid = f"{pair.pair_id}_s{sd}"
            ctrl = InterventionController(runner.transformer, fn(iid))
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
                color_a=pair.color_a_corrupt,
                color_b=pair.color_b_corrupt,
                expected_relation=pair.relation_corrupt,
            )
            outcomes.append(
                compute_pair_causal_outcome(
                    pair_id=iid,
                    task="spatial_lr",
                    clean=clean_evals[iid],
                    corrupt=corrupt_evals[iid],
                    patched=ev_p,
                    clean_relation=pair.relation_clean,
                    corrupt_relation=pair.relation_corrupt,
                )
            )
        controls[cname] = asdict(summarize_causal_outcomes(outcomes))
        print(f"[control] {cname:<26} | tau={controls[cname]['tau_mean']:.4f} flip={controls[cname]['flip_rate']:.4f}")

    # Plot layer-group profile
    labels = list(layer_group_summaries.keys())
    taus = [layer_group_summaries[k]["tau_mean"] for k in labels]
    lo = [layer_group_summaries[k]["tau_mean"] - layer_group_summaries[k]["tau_ci_low"] for k in labels]
    hi = [layer_group_summaries[k]["tau_ci_high"] - layer_group_summaries[k]["tau_mean"] for k in labels]

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(labels, taus, yerr=[lo, hi], capsize=3, color="#2563eb", alpha=0.88)
    ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.0, label="tau = 0.50")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Spatial Transfer (tau)")
    ax.set_xlabel("DiT Layer Group (attn1_out @ W2[8-11])")
    ax.set_title("PixArt-Sigma 512-MS: Self-Attention Layout-Channel Sweep (L0-27)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig_path = Path("experiments/e5/attn1_layout_sweep.png")
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)

    out = {
        "experiment": "E5_attn1_layout_sweep",
        "checkpoint": DEFAULT_MODEL_ID,
        "checkpoint_label": "512-MS",
        "window": "W2[8-11]",
        "host": socket.gethostname(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "n_instances": len(instances),
        "layer_groups": layer_group_summaries,
        "controls": controls,
    }
    out_path = Path("experiments/e5/attn1_layout_sweep.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path} in {out['elapsed_sec']}s")

    del runner
    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
