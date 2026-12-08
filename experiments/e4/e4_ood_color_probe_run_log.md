# E4 OOD Color Failure Probe Run Log

- **Script:** `experiments/e4/e4_ood_color_probe.py`
- **Results JSON:** `experiments/e4/e4_ood_color_probe.json`
- **Grids:** `experiments/e4/e4_ood_weak_prior_color_grid.png`, `experiments/e4/e4_ood_cross_donor_color_grid.png`
- **Checkpoint:** `512-MS` (`PixArt-alpha/PixArt-Sigma-XL-2-512-MS`, `512x512`, `bfloat16`, 20 steps, CFG 4.5)
- **Host / GPUs:** `titan3` (`NVIDIA RTX A6000`, `cuda:2` generation, `cuda:3` evaluation)

## Experimental Variants

1. **Variant 1: Weak-Color-Prior OOD Objects (`weak_color_prior_ood`, `N=8 of 9` valid):**
   - Unseen object pool with no canonical color: `("pillow", "bucket", "towel", "box", "lamp", "plate")`.
   - Selected pairs: `weak_prior_ood_0006` (`yellow bucket` / `blue towel`), `weak_prior_ood_0007` (`red lamp` / `purple pillow`), `weak_prior_ood_0012` (`blue plate` / `yellow pillow`) across seeds `[42, 123, 456]`.
2. **Variant 2: Cross-OOD Donor Test (`cross_ood_donor_to_ood`, `N=6 of 9` valid):**
   - Donor activations drawn from a different OOD object pair in `OOD_OBJECTS` carrying the exact target colors (`color_a_clean`, `color_b_clean`), patched into the original OOD target pairs (`color_binding_ood_0001`, `0002`, `0003`).

## Results (`512-MS`)

### Variant 1: Weak-Color-Prior OOD (`N=8/9` valid)

| Condition | `tau_color` | `95% CI` | `flip_rate` | `sigma_mean` |
| --- | ---: | --- | ---: | ---: |
| `L10-11_W1` | `0.0787` | `[0.0072, 0.1856]` | `0.0000` | `0.9936` |
| `L11H01_W1` | `0.0850` | `[0.0046, 0.1993]` | `0.0000` | `0.9961` |
| `random_head` (`L10H02`) | `0.0033` | `[0.0000, 0.0097]` | `0.0000` | `0.9985` |
| `seed_variation_L10-11` (`s+999`) | `0.1423` | `[0.0170, 0.3343]` | `0.0000` | `0.9927` |
| `seed_variation_L11H01` (`s+999`) | `0.0366` | `[0.0063, 0.0736]` | `0.0000` | `0.9956` |

### Variant 2: Cross-OOD Donor to OOD Target (`N=6/9` valid)

| Condition | `tau_color` | `95% CI` | `flip_rate` | `sigma_mean` |
| --- | ---: | --- | ---: | ---: |
| `L10-11_W1` | `0.0619` | `[0.0012, 0.1558]` | `0.0000` | `0.9931` |
| `L11H01_W1` | `0.0578` | `[0.0002, 0.1544]` | `0.0000` | `0.9967` |
| `random_head` (`L10H02`) | `0.0212` | `[0.0000, 0.0604]` | `0.0000` | `0.9985` |
| `seed_variation_L10-11` (`s+999`) | `0.0519` | `[0.0000, 0.1304]` | `0.0000` | `0.9929` |
| `seed_variation_L11H01` (`s+999`) | `0.0137` | `[0.0000, 0.0410]` | `0.0000` | `0.9961` |

## Diagnosis

**Conclusion: `circuit_bound` (not `prior_driven`).**
Removing canonical object-color priors via weak-prior OOD objects (`bucket`, `towel`, `lamp`, `pillow`, `plate`) does not rescue color-binding transfer (`L10-11 tau_color = 0.0787`, `L11H01 = 0.0850`, `0/8` flips, and `seed_variation_L10-11 = 0.1423` still exceeds patching). Drawing the donor from a different OOD pair also yields low transfer (`L11H01 = 0.0578`, `0/6` flips). Unlike the spatial routing circuit (which generalized 100% to OOD objects), the `L11H01` / `L10-11` cross-attention color-binding transfer is circuit-bound and does not generalize color-to-object bindings to unseen OOD nouns.
