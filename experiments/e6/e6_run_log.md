# E6 Run Log: Second-Architecture Replication on SDXL-base-1.0

- **Script:** `experiments/e6/e6_sdxl_replication.py`
- **Results JSON:** `experiments/e6/e6_results.json`
- **Grid & Images:** `experiments/e6/e6_sdxl_grid.png`, `experiments/e6/images/`
- **Checkpoint:** `SDXL-base-1.0` (`stabilityai/stable-diffusion-xl-base-1.0`, UNet, `1024x1024`, `bfloat16`, `EulerDiscreteScheduler`, 20 steps, CFG 7.5)
- **FLUX.1-dev Status:** Skipped (`black-forest-labs/FLUX.1-dev` is `gated: auto` and no `HF_TOKEN` is configured on this host); stopped at SDXL as instructed.
- **Host / GPUs:** `titan3` (`NVIDIA RTX A6000`, `cuda:2` generation, `cuda:3` evaluation)

## Dataset & Selection

- Built from `build_spatial_lr_pairs` (`test` split, `base_seed=1000`), scanning all 64 `test` pairs across seeds `[42, 123, 456]`.
- Because SDXL's baseline left/right accuracy on these explicit positional prompts is lower than PixArt-Sigma's, only 1 pair (`spatial_lr_test_0026`) had `2/3` valid baseline seeds and 6 pairs had `1/3` valid seeds (`0003, 0005, 0018, 0027, 0034, 0042`); we selected 4 pairs (`0026, 0003, 0005, 0018`) x 3 seeds = `12` instances (`N=5` valid counterfactuals in full evaluation; `N=3` valid in the 2-pair Stage 1/2 scan).

## Stage 1 & 2 Localization (`N=3` valid scan)

- **Stage 1 (8 UNet `attn2` block groups x 4 windows):** Peak cell is **`down_2_b @ W0[0-3]`** (`tau = 1.0000`, `flip = 1.0000`), followed by `up_0_b @ W0` (`0.7611`), `up_0_a @ W1` (`0.7488`), `down_2_b @ W1` (`0.7431`), and `mid @ W0` (`0.6667`). Transfer drops to `<= 0.0923` in `W2[8-11]` and `W3[12-15]` (except `up_0_a @ W2 = 0.4133`).
- **Stage 2 (Module & Head Scan inside `down_2_b @ W0[0-3]`):** Top modules are `down_blocks.2.attentions.1.transformer_blocks.0.attn2` (`1.0000`) and `blocks.7.attn2` (`0.9884`). Top single heads on the scan are `blocks.7.attn2:H12` (`0.7510`), `blocks.0.attn2:H14` (`0.6713`), `blocks.0.attn2:H13` (`0.6711`), `blocks.0.attn2:H08` (`0.6667`), `blocks.0.attn2:H11` (`0.6667`), `blocks.7.attn2:H10` (`0.6574`).

## Stage 3 Full Evaluation (`SDXL-base-1.0`, `N=5/12` valid)

| Condition | `tau_mean` | `95% CI` | `flip_rate` | `sigma_mean` |
| --- | ---: | --- | ---: | ---: |
| `peak_block_group` (`down_2_b @ W0[0-3]`) | `0.8020` | `[0.4059, 1.0000]` | `0.8000` | `0.9058` |
| `top1_head` (`blocks.7.attn2:H12`) | `0.4509` | `[0.0546, 0.8472]` | `0.4000` | `0.9816` |
| `top3_heads` (`blocks.7:H12 + blocks.0:H13,H14`) | `0.8133` | `[0.4529, 1.0000]` | `0.8000` | `0.9173` |
| `top6_heads` | `0.6061` | `[0.2099, 1.0000]` | `0.6000` | `0.9781` |
| `ctrl_random_head` (`up_1.attentions.0.blocks.0:H00 @ W0`) | `0.4526` | `[0.0526, 0.8526]` | `0.4000` | `0.9884` |
| `ctrl_wrong_timestep` (`down_2_b @ W4[16-19]`) | `0.0002` | `[0.0000, 0.0004]` | `0.0000` | `0.9995` |
| `ctrl_same_prompt_noop` | `0.0000` | `[0.0000, 0.0000]` | `0.0000` | `1.0000` |
| `ctrl_seed_variation` (`s+999`) | `0.2136` | `[0.0303, 0.5180]` | `0.2000` | `0.7768` |

## Replication Verdict

- **Temporal & Stage Localization Replicates:** On `SDXL-base-1.0`, spatial transfer is sharply localized to early denoising (`W0[0-3]`, vs `W4[16-19] = 0.0002`) and the `32x32` UNet bottleneck (`down_2_b`, `top3_heads = 0.8133` vs `ctrl_seed_variation = 0.2136` and `noop = 0.0000`).
- **Head-Level Localization Is More Distributed Than PixArt-Sigma:** Unlike PixArt-Sigma (`random_head = 0.0042`, single bottleneck head `L3H02 = 0.5468`), SDXL's `ctrl_random_head` (`0.4526`) ties `top1_head` (`0.4509`), and 26/40 scanned heads in `blocks.0` and `blocks.7` exceed `0.40`. Thus SDXL exhibits early-step cross-attention spatial routing that is **distributed/redundant across heads** rather than concentrated in a single-head bottleneck.
