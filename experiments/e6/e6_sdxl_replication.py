"""Day 9 Task 1: E6 Second-Architecture Replication on SDXL (UNet)."""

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
import torch
import transformers
from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

from benchmark.counterfactual_pairs import CounterfactualPair, build_spatial_lr_pairs
from evaluation.causal_metrics import (
    compute_pair_causal_outcome,
    summarize_causal_outcomes,
)
from evaluation.spatial_eval import SpatialColorEvaluator
from visualization.heatmaps import save_counterfactual_grid


MODEL_SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
SEEDS = [42, 123, 456]
WINDOWS = [
    ("W0[0-3]", [0, 1, 2, 3]),
    ("W1[4-7]", [4, 5, 6, 7]),
    ("W2[8-11]", [8, 9, 10, 11]),
    ("W3[12-15]", [12, 13, 14, 15]),
]
W4_STEPS = [16, 17, 18, 19]


def _group_sdxl_attn2(unet) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {
        "down_1": [],
        "down_2_a": [],
        "down_2_b": [],
        "mid": [],
        "up_0_a": [],
        "up_0_b": [],
        "up_0_c": [],
        "up_1": [],
    }
    for name, _ in unet.named_modules():
        if not name.endswith(".attn2"):
            continue
        if name.startswith("down_blocks.1."):
            groups["down_1"].append(name)
        elif name.startswith("down_blocks.2.attentions.0."):
            groups["down_2_a"].append(name)
        elif name.startswith("down_blocks.2.attentions.1."):
            groups["down_2_b"].append(name)
        elif name.startswith("mid_block."):
            groups["mid"].append(name)
        elif name.startswith("up_blocks.0.attentions.0."):
            groups["up_0_a"].append(name)
        elif name.startswith("up_blocks.0.attentions.1."):
            groups["up_0_b"].append(name)
        elif name.startswith("up_blocks.0.attentions.2."):
            groups["up_0_c"].append(name)
        elif name.startswith("up_blocks.1."):
            groups["up_1"].append(name)
    return {k: v for k, v in groups.items() if v}


class SDXLHookState:
    def __init__(self, unet) -> None:
        self.unet = unet
        self.modules = {name: mod for name, mod in unet.named_modules() if name.endswith(".attn2")}
        self.step_idx = 0
        self.handles: list = []

    def step_callback(self, pipe, step_index: int, timestep, callback_kwargs):
        self.step_idx = step_index + 1
        return callback_kwargs

    def clear(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _capture_sdxl(
    pipe: StableDiffusionXLPipeline,
    prompt: str,
    seed: int,
    module_names: list[str],
    steps: list[int],
    capture_pre_proj: bool = False,
) -> tuple:
    state = SDXLHookState(pipe.unet)
    step_set = set(steps)
    cache: dict[tuple[int, str, str], torch.Tensor] = {}

    for mname in module_names:
        mod = state.modules[mname]

        def _make_out_hook(name: str):
            def _hook(_m, _inp, out):
                if state.step_idx in step_set:
                    cond = out[out.shape[0] // 2 :].detach().cpu() if out.shape[0] >= 2 else out.detach().cpu()
                    cache[(state.step_idx, name, "out")] = cond
            return _hook

        state.handles.append(mod.register_forward_hook(_make_out_hook(mname)))

        if capture_pre_proj:
            def _make_pre_hook(name: str):
                def _pre(_m, inp):
                    if state.step_idx in step_set:
                        x = inp[0]
                        cond = x[x.shape[0] // 2 :].detach().cpu() if x.shape[0] >= 2 else x.detach().cpu()
                        cache[(state.step_idx, name, "pre")] = cond
                return _pre

            state.handles.append(mod.to_out[0].register_forward_pre_hook(_make_pre_hook(mname)))

    gen = torch.Generator(device=pipe.device).manual_seed(seed)
    try:
        img = pipe(
            prompt=prompt,
            num_inference_steps=20,
            guidance_scale=7.5,
            generator=gen,
            callback_on_step_end=state.step_callback,
            output_type="pil",
        ).images[0]
    finally:
        state.clear()
    return img, cache


def _run_patched_sdxl(
    pipe: StableDiffusionXLPipeline,
    prompt: str,
    seed: int,
    cache: dict[tuple[int, str, str], torch.Tensor],
    steps: list[int],
    module_names: list[str] | None = None,
    head_specs: dict[str, list[int]] | None = None,
):
    """Patch either full attn2 outputs (`module_names`) or specific pre-proj heads (`head_specs`)."""
    state = SDXLHookState(pipe.unet)
    step_set = set(steps)

    if module_names is not None:
        for mname in module_names:
            mod = state.modules[mname]

            def _make_out_patch(name: str):
                def _hook(_m, _inp, out):
                    if state.step_idx in step_set and (state.step_idx, name, "out") in cache:
                        patched = out.clone()
                        src = cache[(state.step_idx, name, "out")].to(device=out.device, dtype=out.dtype)
                        if out.shape[0] >= 2:
                            patched[out.shape[0] // 2 :] = src
                        else:
                            patched[:] = src
                        return patched
                    return out
                return _hook

            state.handles.append(mod.register_forward_hook(_make_out_patch(mname)))

    if head_specs is not None:
        for mname, h_list in head_specs.items():
            mod = state.modules[mname]
            n_heads = int(mod.heads)

            def _make_head_patch(name: str, heads: list[int], num_heads: int):
                def _pre(_m, inp):
                    if state.step_idx in step_set and (state.step_idx, name, "pre") in cache:
                        x = inp[0].clone()
                        b_start = x.shape[0] // 2 if x.shape[0] >= 2 else 0
                        sub = x[b_start:]
                        bs, seq_len, inner_dim = sub.shape
                        h_dim = inner_dim // num_heads
                        sub_v = sub.view(bs, seq_len, num_heads, h_dim)
                        src = cache[(state.step_idx, name, "pre")].to(device=x.device, dtype=x.dtype)
                        src_v = src.view(bs, seq_len, num_heads, h_dim)
                        h_idx = torch.tensor(heads, device=x.device, dtype=torch.long)
                        sub_v[:, :, h_idx] = src_v[:, :, h_idx]
                        x[b_start:] = sub_v.reshape(bs, seq_len, inner_dim)
                        return (x,) + inp[1:]
                    return inp
                return _pre

            state.handles.append(mod.to_out[0].register_forward_pre_hook(_make_head_patch(mname, h_list, n_heads)))

    gen = torch.Generator(device=pipe.device).manual_seed(seed)
    try:
        img = pipe(
            prompt=prompt,
            num_inference_steps=20,
            guidance_scale=7.5,
            generator=gen,
            callback_on_step_end=state.step_callback,
            output_type="pil",
        ).images[0]
    finally:
        state.clear()
    return img


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-device", default="cuda:2")
    parser.add_argument("--eval-device", default="cuda:3")
    args = parser.parse_args()

    t0 = time.time()
    img_dir = Path("experiments/e6/images")
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading SDXL ({MODEL_SDXL}) on {args.gen_device}...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_SDXL,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    ).to(args.gen_device)
    pipe.set_progress_bar_config(disable=True)

    evaluator = SpatialColorEvaluator(device=args.eval_device, box_threshold=0.18, text_threshold=0.18)
    evaluator.load()

    groups = _group_sdxl_attn2(pipe.unet)
    all_attn2 = [m for ms in groups.values() for m in ms]
    print(f"SDXL attn2 groups: { {k: len(v) for k, v in groups.items()} } (total={len(all_attn2)})")

    all_pairs = build_spatial_lr_pairs(num_dev=32, num_test=64, num_ood=32, base_seed=1000)
    test_candidates = [p for p in all_pairs if p.split == "test"]

    chosen: list[CounterfactualPair] = []
    fallback_one: list[CounterfactualPair] = []
    for pair in test_candidates:
        if len(chosen) >= 4:
            break
        valid = 0
        for sd in SEEDS:
            gen_c = torch.Generator(device=pipe.device).manual_seed(sd)
            img_c = pipe(prompt=pair.clean_prompt, num_inference_steps=20, guidance_scale=7.5, generator=gen_c).images[0]
            ev_c = evaluator.evaluate_image(
                img_c, obj_a=pair.obj_a, obj_b=pair.obj_b, color_a=pair.color_a_clean, color_b=pair.color_b_clean,
                expected_relation=pair.relation_clean, compute_embedding=False,
            )
            gen_r = torch.Generator(device=pipe.device).manual_seed(sd)
            img_r = pipe(prompt=pair.corrupt_prompt, num_inference_steps=20, guidance_scale=7.5, generator=gen_r).images[0]
            ev_r = evaluator.evaluate_image(
                img_r, obj_a=pair.obj_a, obj_b=pair.obj_b, color_a=pair.color_a_corrupt, color_b=pair.color_b_corrupt,
                expected_relation=pair.relation_corrupt, compute_embedding=False,
            )
            if (
                ev_c.dx is not None
                and ev_r.dx is not None
                and ev_c.relation_pred == pair.relation_clean
                and ev_r.relation_pred == pair.relation_corrupt
                and (ev_c.dx - ev_r.dx) > 0.04
            ):
                valid += 1
        if valid >= 2:
            chosen.append(pair)
            print(f"[E6 SDXL] Selected {pair.pair_id} ({valid}/3 valid)")
        elif valid == 1 and len(fallback_one) < 6:
            fallback_one.append(pair)
            print(f"[E6 SDXL] Fallback candidate {pair.pair_id} (1/3 valid)")

    while len(chosen) < 4 and fallback_one:
        chosen.append(fallback_one.pop(0))
    assert len(chosen) > 0, "No valid SDXL counterfactual pairs found!"

    instances_all = [(p, sd) for p in chosen for sd in SEEDS]
    instances_scan = [(p, sd) for p in chosen[:2] for sd in SEEDS]

    all_steps = [s for _, st in WINDOWS for s in st] + W4_STEPS
    clean_caches = {}
    corrupt_caches = {}
    shifted_caches = {}
    clean_evals = {}
    corrupt_evals = {}
    clean_imgs = {}
    corrupt_imgs = {}

    for pair, sd in instances_all:
        iid = f"{pair.pair_id}_s{sd}"
        img_c, cc = _capture_sdxl(pipe, pair.clean_prompt, sd, all_attn2, all_steps, capture_pre_proj=True)
        img_r, rc = _capture_sdxl(pipe, pair.corrupt_prompt, sd, all_attn2, all_steps, capture_pre_proj=False)
        _, sc = _capture_sdxl(pipe, pair.clean_prompt, sd + 999, all_attn2, all_steps, capture_pre_proj=True)

        clean_caches[iid] = cc
        corrupt_caches[iid] = rc
        shifted_caches[iid] = sc
        clean_imgs[iid] = img_c
        corrupt_imgs[iid] = img_r
        clean_evals[iid] = evaluator.evaluate_image(
            img_c, obj_a=pair.obj_a, obj_b=pair.obj_b, color_a=pair.color_a_clean, color_b=pair.color_b_clean,
            expected_relation=pair.relation_clean,
        )
        corrupt_evals[iid] = evaluator.evaluate_image(
            img_r, obj_a=pair.obj_a, obj_b=pair.obj_b, color_a=pair.color_a_corrupt, color_b=pair.color_b_corrupt,
            expected_relation=pair.relation_corrupt,
        )

    # Stage 1: Coarse scan (8 groups x 4 windows) on instances_scan (N=6)
    coarse_scan = {}
    best_cell = ("", "", -1.0, [])
    for gname, mlist in groups.items():
        coarse_scan[gname] = {}
        for wname, wsteps in WINDOWS:
            outcomes = []
            for pair, sd in instances_scan:
                iid = f"{pair.pair_id}_s{sd}"
                img_p = _run_patched_sdxl(pipe, pair.corrupt_prompt, sd, clean_caches[iid], wsteps, module_names=mlist)
                ev_p = evaluator.evaluate_image(
                    img_p, obj_a=pair.obj_a, obj_b=pair.obj_b, color_a=pair.color_a_corrupt, color_b=pair.color_b_corrupt,
                    expected_relation=pair.relation_corrupt,
                )
                outcomes.append(
                    compute_pair_causal_outcome(
                        pair_id=iid, task="spatial_lr", clean=clean_evals[iid], corrupt=corrupt_evals[iid],
                        patched=ev_p, clean_relation=pair.relation_clean, corrupt_relation=pair.relation_corrupt,
                    )
                )
            summ = asdict(summarize_causal_outcomes(outcomes))
            coarse_scan[gname][wname] = summ
            t_val = summ["tau_mean"] or 0.0
            f_val = summ["flip_rate"] or 0.0
            print(f"[SDXL Stage 1] {gname:<10} @ {wname} | tau={t_val:.4f} flip={f_val:.4f}")
            if t_val > best_cell[2]:
                best_cell = (gname, wname, t_val, wsteps)

    peak_group, peak_win_name, _, peak_steps = best_cell
    print(f"\n[SDXL Peak Cell] {peak_group} @ {peak_win_name}")

    # Stage 2a: Module scan inside peak_group on instances_scan (N=6)
    mod_scan = {}
    for mname in groups[peak_group]:
        outcomes = []
        for pair, sd in instances_scan:
            iid = f"{pair.pair_id}_s{sd}"
            img_p = _run_patched_sdxl(pipe, pair.corrupt_prompt, sd, clean_caches[iid], peak_steps, module_names=[mname])
            ev_p = evaluator.evaluate_image(
                img_p, obj_a=pair.obj_a, obj_b=pair.obj_b, color_a=pair.color_a_corrupt, color_b=pair.color_b_corrupt,
                expected_relation=pair.relation_corrupt,
            )
            outcomes.append(
                compute_pair_causal_outcome(
                    pair_id=iid, task="spatial_lr", clean=clean_evals[iid], corrupt=corrupt_evals[iid],
                    patched=ev_p, clean_relation=pair.relation_clean, corrupt_relation=pair.relation_corrupt,
                )
            )
        summ = asdict(summarize_causal_outcomes(outcomes))
        mod_scan[mname] = summ
        print(f"[SDXL ModScan] {mname} | tau={summ['tau_mean']:.4f}")

    top_modules = sorted(mod_scan.keys(), key=lambda k: mod_scan[k]["tau_mean"] or 0.0, reverse=True)[:2]

    # Stage 2b: Per-head scan inside top-2 modules on instances_scan (N=6)
    head_scan = {}
    for mname in top_modules:
        n_heads = int(pipe.unet.get_submodule(mname).heads)
        for h_idx in range(n_heads):
            hname = f"{mname}:H{h_idx:02d}"
            outcomes = []
            for pair, sd in instances_scan:
                iid = f"{pair.pair_id}_s{sd}"
                img_p = _run_patched_sdxl(
                    pipe, pair.corrupt_prompt, sd, clean_caches[iid], peak_steps, head_specs={mname: [h_idx]}
                )
                ev_p = evaluator.evaluate_image(
                    img_p, obj_a=pair.obj_a, obj_b=pair.obj_b, color_a=pair.color_a_corrupt, color_b=pair.color_b_corrupt,
                    expected_relation=pair.relation_corrupt,
                )
                outcomes.append(
                    compute_pair_causal_outcome(
                        pair_id=iid, task="spatial_lr", clean=clean_evals[iid], corrupt=corrupt_evals[iid],
                        patched=ev_p, clean_relation=pair.relation_clean, corrupt_relation=pair.relation_corrupt,
                    )
                )
            summ = asdict(summarize_causal_outcomes(outcomes))
            head_scan[hname] = summ
            print(f"[SDXL HeadScan] {hname} | tau={summ['tau_mean']:.4f}")

    ranked_heads = sorted(head_scan.keys(), key=lambda k: head_scan[k]["tau_mean"] or 0.0, reverse=True)

    def _to_head_spec(hlist: list[str]) -> dict[str, list[int]]:
        out_sp: dict[str, list[int]] = {}
        for item in hlist:
            m, h = item.rsplit(":H", 1)
            out_sp.setdefault(m, []).append(int(h))
        return out_sp

    # Pick a non-peak module for random_head control
    non_peak_group = "up_1" if peak_group != "up_1" else "down_1"
    rand_mod = groups[non_peak_group][0]

    # Stage 3: Full evaluation on N=12 instances with all 4 controls
    eval_conditions = {
        "peak_block_group": (groups[peak_group], None, peak_steps, "clean"),
        "top1_head": (None, _to_head_spec(ranked_heads[:1]), peak_steps, "clean"),
        "top3_heads": (None, _to_head_spec(ranked_heads[:3]), peak_steps, "clean"),
        "top6_heads": (None, _to_head_spec(ranked_heads[:6]), peak_steps, "clean"),
        "ctrl_random_head": (None, {rand_mod: [0]}, peak_steps, "clean"),
        "ctrl_wrong_timestep": (groups[peak_group], None, W4_STEPS, "clean"),
        "ctrl_same_prompt_noop": (groups[peak_group], None, peak_steps, "corrupt"),
        "ctrl_seed_variation": (groups[peak_group], None, peak_steps, "shifted"),
    }

    full_results = {}
    grid_rows = []
    imgs_by_iid: dict[str, dict] = {f"{p.pair_id}_s{sd}": {} for p, sd in instances_all}

    for cname, (mlist, hspec, wsteps, ctype) in eval_conditions.items():
        outcomes = []
        for pair, sd in instances_all:
            iid = f"{pair.pair_id}_s{sd}"
            src_c = (
                clean_caches[iid]
                if ctype == "clean"
                else (corrupt_caches[iid] if ctype == "corrupt" else shifted_caches[iid])
            )
            img_p = _run_patched_sdxl(
                pipe, pair.corrupt_prompt, sd, src_c, wsteps, module_names=mlist, head_specs=hspec
            )
            img_p.save(img_dir / f"sdxl_{iid}_{cname}.png")
            imgs_by_iid[iid][cname] = img_p
            ev_p = evaluator.evaluate_image(
                img_p, obj_a=pair.obj_a, obj_b=pair.obj_b, color_a=pair.color_a_corrupt, color_b=pair.color_b_corrupt,
                expected_relation=pair.relation_corrupt,
            )
            outcomes.append(
                compute_pair_causal_outcome(
                    pair_id=iid, task="spatial_lr", clean=clean_evals[iid], corrupt=corrupt_evals[iid],
                    patched=ev_p, clean_relation=pair.relation_clean, corrupt_relation=pair.relation_corrupt,
                )
            )
        full_results[cname] = asdict(summarize_causal_outcomes(outcomes))
        print(
            f"[SDXL Full N=12] {cname:<22} | tau={full_results[cname]['tau_mean']:.4f} "
            f"flip={full_results[cname]['flip_rate']:.4f} sigma={full_results[cname]['sigma_mean']:.4f}"
        )

    for pair in chosen:
        iid = f"{pair.pair_id}_s42"
        clean_imgs[iid].save(img_dir / f"sdxl_{iid}_clean.png")
        corrupt_imgs[iid].save(img_dir / f"sdxl_{iid}_corrupt.png")
        grid_rows.append(
            (
                pair.pair_id,
                [
                    ("Clean", clean_imgs[iid]),
                    ("Corrupt", corrupt_imgs[iid]),
                    ("PeakGroup", imgs_by_iid[iid]["peak_block_group"]),
                    ("Top1Head", imgs_by_iid[iid]["top1_head"]),
                    ("Top6Heads", imgs_by_iid[iid]["top6_heads"]),
                    ("RandHead", imgs_by_iid[iid]["ctrl_random_head"]),
                ],
            )
        )
    save_counterfactual_grid(grid_rows, Path("experiments/e6/e6_sdxl_grid.png"), tile_size=224)

    out = {
        "experiment": "E6_second_architecture_sdxl",
        "checkpoint": MODEL_SDXL,
        "checkpoint_label": "SDXL-base-1.0",
        "flux_status": "skipped_gated_no_hf_token (black-forest-labs/FLUX.1-dev is gated=auto and HF_TOKEN is not configured)",
        "host": socket.gethostname(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "n_pairs": len(chosen),
        "n_instances_full": len(instances_all),
        "n_instances_scan": len(instances_scan),
        "peak_cell": {"group": peak_group, "window": peak_win_name, "steps": peak_steps},
        "top_modules": top_modules,
        "top_heads_ranked": [(h, head_scan[h]["tau_mean"]) for h in ranked_heads[:10]],
        "coarse_scan": coarse_scan,
        "module_scan": mod_scan,
        "head_scan": head_scan,
        "full_evaluation": full_results,
    }
    out_path = Path("experiments/e6/e6_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s")

    del pipe
    del evaluator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
