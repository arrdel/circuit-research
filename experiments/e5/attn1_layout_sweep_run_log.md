# E5 Self-Attention (`attn1_out`) Layout-Channel Sweep Run Log

- **Script:** `experiments/e5/attn1_layout_sweep.py`
- **Results JSON:** `experiments/e5/attn1_layout_sweep.json`
- **Plot:** `experiments/e5/attn1_layout_sweep.png`
- **Checkpoint:** `512-MS` (`PixArt-alpha/PixArt-Sigma-XL-2-512-MS`, `512x512`, `bfloat16`, 20 steps, CFG 4.5)
- **Window:** `W2[8-11]` across all 14 layer groups `L0-27` (`[0,1]` through `[26,27]`)
- **Dataset:** E1 `test` split (`5` selected object-disjoint pairs x `3` seeds = `15` instances, `N=10` valid counterfactuals)

## Layer-Group Profile (`attn1_out @ W2[8-11]`)

| Layer Group | `tau_mean` | `95% CI` | `flip_rate` | `sigma_mean` |
| --- | ---: | --- | ---: | ---: |
| `L0-1` | `0.0049` | `[0.0005, 0.0110]` | `0.0000` | `0.9620` |
| `L2-3` | `0.0690` | `[0.0085, 0.1636]` | `0.1000` | `0.9140` |
| `L4-5` | `0.4893` | `[0.2219, 0.7420]` | `0.5000` | `0.8424` |
| `L6-7` | `0.8869` | `[0.6929, 0.9963]` | `0.9000` | `0.8740` |
| `L8-9` | `0.7206` | `[0.4535, 0.9462]` | `0.7000` | `0.9118` |
| `L10-11` | `0.2130` | `[0.0668, 0.4227]` | `0.1000` | `0.8281` |
| `L12-13` | `0.2471` | `[0.0619, 0.4832]` | `0.3000` | `0.7991` |
| `L14-15` | `0.7894` | `[0.5566, 0.9630]` | `0.8000` | `0.9088` |
| `L16-17` | `0.5069` | `[0.2207, 0.7966]` | `0.4000` | `0.9411` |
| `L18-19` | `0.7624` | `[0.5284, 0.9531]` | `0.7000` | `0.9064` |
| `L20-21` | `0.0284` | `[0.0067, 0.0561]` | `0.0000` | `0.9464` |
| `L22-23` | `0.1133` | `[0.0080, 0.3016]` | `0.1000` | `0.8816` |
| `L24-25` | `0.7078` | `[0.4257, 0.9522]` | `0.8000` | `0.8828` |
| `L26-27` | `0.1069` | `[0.0072, 0.2518]` | `0.1000` | `0.8204` |

## Controls

- `random_head_L3H10_W2`: `tau = 0.0004`, `flip = 0.0000`, `sigma = 0.9963`
- `same_prompt_noop_L6-7_W2`: `tau = 0.0000`, `flip = 0.0000`, `sigma = 1.0000`
- `wrong_timestep_L6-7_W4`: `tau = 0.5185`, `flip = 0.5000`, `sigma = 0.8927`

## Interpretation

Unlike cross-attention (`attn2_out @ W1[4-7]`), which is tightly localized to `L2-3` and `L10-11` (`<= 0.082` above `L14`), the self-attention (`attn1_out @ W2[8-11]`) layout channel is **multi-band distributed across mid-to-late layers**: `L6-7` (`0.8869`) is the global peak, with secondary high-transfer bands at `L8-9` (`0.7206`), `L14-15` (`0.7894`), `L16-17` (`0.5069`), `L18-19` (`0.7624`), and `L24-25` (`0.7078`), separated by dips at `L10-13` (`0.21-0.25`) and `L20-23` (`0.03-0.11`). This directly explains why the E5 `random_matched_control` (which included `L16-17 attn1_out @ W2`) transferred layout at `0.9978` (`512-MS`) and `0.9355` (`1024-MS`).
