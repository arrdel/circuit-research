# E5 Run Log: Compositional Repair (H5 Test) and Meral-Style Fixed Steering Comparison

- **Script:** `experiments/e5/e5_repair_and_steering.py`
- **Results JSON:** `experiments/e5/e5_results.json`
- **Grids & Images:** `experiments/e5/e5_512_ms_grid.png`, `experiments/e5/e5_1024_ms_grid.png`, `experiments/e5/images/`
- **Host / GPUs:** `titan3` (`NVIDIA RTX A6000`, `cuda:0` generation, `cuda:1` evaluation)
- **Checkpoints:**
  - `512-MS`: `PixArt-alpha/PixArt-Sigma-XL-2-512-MS` (`512x512`, `bfloat16`, 20 steps, CFG 4.5)
  - `1024-MS`: `PixArt-alpha/PixArt-Sigma-XL-2-1024-MS` (`1024x1024`, `bfloat16`, 20 steps, CFG 4.5)
- **Cases & Seeds:** `p4_multi_object` (`"Red cube left of blue sphere, green cylinder in front."`) and `p5_numeracy` (`"Two red cubes and one blue sphere."`), seeds `[42, 123, 456]`.
- **Interventions:**
  1. `combined_circuit`: `L3H02 @ W1[4-7]` + `L10-11 coalition (L10H06, L10H08, L10H15, L11H01, L11H11, L11H13) @ W1[4-7]` + `L6-7 attn1_out @ W2[8-11]`.
  2. `random_matched_control`: Matched parameter/tensor footprint at off-circuit layers (`L14H10 @ W1[4-7]` + `L14[1,4,9], L15[2,7,12] @ W1[4-7]` + `L16-17 attn1_out @ W2[8-11]`).
  3. `random_norm_matched`: Norm-matched Gaussian noise at the exact `combined_circuit` sites.
  4. `fixed_steering`: Meral-style input-independent constant shift vector (`mean(donor - terse)` across 4 disjoint E4 dev prompts x 2 seeds, no reward) added at the `combined_circuit` sites.

## Summary Results

### `512-MS` (`N=3` valid counterfactuals, all from `p4_multi_object`; `p5_numeracy` had `0/3` valid counterfactuals because base `terse` on `512-MS` did not invert `dx`)

| Mode | `tau_mean` | `95% CI` | `flip_rate` | `sigma_mean` |
| --- | ---: | --- | ---: | ---: |
| `combined_circuit` | `1.0000` | `[1.0000, 1.0000]` | `1.0000` | `0.9867` |
| `random_matched_control` | `0.9978` | `[0.9935, 1.0000]` | `1.0000` | `0.9884` |
| `random_norm_matched` | `0.1739` | `[0.0000, 0.5146]` | `0.3333` | `0.9422` |
| `fixed_steering` | `0.0015` | `[0.0000, 0.0046]` | `0.0000` | `0.9914` |

### `1024-MS` (`N=4` valid counterfactuals: `p4` seeds `42, 456` + `p5` seeds `42, 123`)

| Mode | `tau_mean` | `95% CI` | `flip_rate` | `sigma_mean` |
| --- | ---: | --- | ---: | ---: |
| `combined_circuit` | `0.9852` | `[0.9665, 0.9982]` | `1.0000` | `0.7216` |
| `random_matched_control` | `0.9355` | `[0.8684, 0.9969]` | `1.0000` | `0.7185` |
| `random_norm_matched` | `0.2076` | `[0.1307, 0.2951]` | `0.0000` | `0.7169` |
| `fixed_steering` | `0.0004` | `[0.0000, 0.0011]` | `0.0000` | `0.9907` |

- `1024-MS` `p4_multi_object` (`N=2` valid): `combined_circuit = 0.9770` vs `random_matched_control = 0.9127`, `random_norm_matched = 0.1699`, `fixed_steering = 0.0000`.
- `1024-MS` `p5_numeracy` (`N=2` valid): `combined_circuit = 0.9935` vs `random_matched_control = 0.9583`, `random_norm_matched = 0.2452`, `fixed_steering = 0.0008`.

## H5 Verdict and Steering Comparison

1. **H5 Verdict (`passed = true`, with an important mechanistic caveat):**
   - `combined_circuit` strongly outperforms `random_norm_matched` at the exact circuit sites (`1.0000` vs `0.1739` on `512-MS`, delta `+0.8261`; `0.9852` vs `0.2076` on `1024-MS`, delta `+0.7777`).
   - `combined_circuit` also edges out `random_matched_control` numerically (`1.0000` vs `0.9978` on `512-MS`, delta `+0.0022`; `0.9852` vs `0.9355` on `1024-MS`, delta `+0.0498`), though the margin is small because `random_matched_control` includes full-token `L16-17 attn1_out @ W2[8-11]`, showing that overwriting the entire spatial self-attention output at mid-late layers transfers donor layout even off-circuit, whereas cross-attention head localization (`L3H02`, `L10-11`) is sharply specific.
2. **Steering Comparison:**
   - Input-dependent `combined_circuit` patching outperforms Meral-style fixed steering by **`+0.9985` `tau`** on `512-MS` (`1.0000` vs `0.0015`, flip `1.0000` vs `0.0000`) and **`+0.9849` `tau`** on `1024-MS` (`0.9852` vs `0.0004`, flip `1.0000` vs `0.0000`). A constant input-independent shift cannot execute prompt-conditioned spatial layout transfer.
