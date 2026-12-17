# CIRCUIT Technical Report Outline

**Working Title:** Temporally Localized Cross-Attention Circuits for Spatial Relations and Attribute Binding in Diffusion Transformers

**Scope:** Controlled counterfactual activation patching (`tau`, `flip_rate`, `sigma_non_target`) on `PixArt-Sigma` (`512-MS` and `1024-MS`, 28 DiT blocks, 16 heads/block, T5-XXL conditioning) plus cross-architecture replication on `SDXL-base-1.0` (UNet).

---

## 1. Core Claim Structure (Each Claim Tied to Measured Evidence)

1. **Claim 1 (Temporally and Layer-Localized Cross-Attention Relational Read):**
   - Spatial left/right routing in `PixArt-Sigma` (`512-MS`) is sharply localized to cross-attention (`attn2_out`) during early denoising steps `W1[4-7]` at two peaks: `L10-11` (`tau = 0.6903`, `95% CI [0.4643, 0.8956]`, `flip = 0.6923`, `sigma = 0.9349`) and `L2-3` (`tau = 0.5522`, `flip = 0.5385`, `sigma = 0.9099`), while layers `L14-27` and late window `W4[16-19]` remain `<= 0.082` (`experiments/e1/e1_full_results.json`, `N=13` valid on object-disjoint `test` split).
   - Tight controls: `random_head` (`0.0042`), `wrong_timestep` (`0.0005`), `same_prompt_noop` (`0.0000`).
   - Replicates on `1024-MS` (`N=7` valid, `experiments/e1/e1_1024_check.json`): `L10-11 @ W1[4-7]` `tau = 0.4901` (`flip = 0.4286`), `L2-3 @ W1[4-7]` `tau = 0.4991` (`flip = 0.4286`), controls `<= 0.0002`.

2. **Claim 2 (Two-Regime Head Structure: Bottleneck vs. Distributed Coalition):**
   - `L2-3` is a single-head text-reading bottleneck: **`L3H02`** alone achieves `tau = 0.5468` (`flip = 0.5385`, `99.0%` of the `L2-3` group), while all 31 other heads in `L2-3` remain `<= 0.0955` (`experiments/e1/e1_full_results.json`, `experiments/e1/head_analysis.md`).
   - `L10-11` is a 6-head routing coalition: `L10H15` (`0.3129`), `L10H06` (`0.2585`), `L11H11` (`0.1710`), `L10H08` (`0.1357`), `L11H01` (`0.1123`), `L11H13` (`0.0940`) compose to `0.6903`, while 20/32 heads remain `< 0.02`.

3. **Claim 3 (Three-Stage Cross-Attention-to-Self-Attention Handoff):**
   - Stage 1 (`L2-3 @ W1[4-7]`): `attn2_in_txt` (`0.6300`) and `attn2_out` (`0.6795`) carry transfer (`attn1_out = 0.0723`, `ff_out = 0.0753`).
   - Stage 2 (`L10-11 @ W1[4-7]`): `attn2_out` (`0.7912`) and `attn1_out` (`0.7191`) dominate while `attn2_in_txt` drops (`0.1503`).
   - Stage 3 (`L6-7 @ W2[8-11]`): downstream self-attention `attn1_out` consolidates the layout (`tau = 0.9424`, `flip = 0.8889`), while `attn2_out` fades (`0.2166`) and `attn2_in_txt` vanishes (`0.0008`) (`experiments/e1/e1_1024_check.json`).
   - Self-attention layout-channel sweep across `L0-27 @ W2[8-11]` (`experiments/e5/attn1_layout_sweep.json`, `512-MS`, `N=10/15` valid): confirms a **multi-band distributed** layout channel (`L6-7 = 0.8869` peak, `L8-9 = 0.7206`, `L14-15 = 0.7894`, `L16-17 = 0.5069`, `L18-19 = 0.7624`, `L24-25 = 0.7078`, with dips at `L10-13 = 0.21-0.25` and `L20-23 = 0.03-0.11`; `random_head = 0.0004`, `noop = 0.0000`, `wrong_timestep_W4 = 0.5185`).

4. **Claim 4 (Head-Level Double Dissociation Between Spatial Relations and Color Binding):**
   - E3 color binding (`512-MS`, `test`, `N=15` valid, `experiments/e3/e3_full_results.json`) localizes to `L10-11 @ W1[4-7]` (`tau_color = 0.3535`, `flip = 0.3333`, `spatial_preserve_rate = 1.0000`) and is driven by single head **`L11H01`** (`tau_color = 0.3820`, `flip = 0.3333`), while 62 other heads remain `<= 0.043` and `L11H13` is `0.0511`.
   - Full `L0-27 x W0-4` color scan (`experiments/e3/e3_color_scan.json`, `N=12`) confirms nothing outside `L10-11 @ W1[4-7]` (`0.4090`) beats `L11H01` (`0.3820`).
   - Double dissociation: `L3H02` (`tau_spatial = 0.5468` vs `tau_color = 0.009`), `L10H15` (`0.3129` vs `0.012`), `L11H01` (`tau_color = 0.3820` vs `tau_spatial = 0.1123`).

5. **Claim 5 (Terse-Prompt Rescue, OOD Spatial Generalization, and OOD Color Negative Result):**
   - E4 terse rescue (`512-MS`, `N=8` failing instances, `experiments/e4/e4_results.json`): `combined_circuit` (`L3H02 + L10-11 coalition + L6-7 attn1_out`) rescues `8/8` (`tau = 0.8438`, `flip = 1.0000`, `sigma = 0.8866`) while `L3H02` alone fails (`0.0297`) and `random_head` is `0.0027`. On `1024-MS` E0 failures, `combined_circuit` flips `e0_p1_s42` (`tau = 0.9939`), `e0_p1_s123` (`1.0000`), `e0_p4_s42` (`0.9797`), `e0_p5_s42` (`0.9864`).
   - OOD spatial (`512-MS`, `N=9` valid): `L10-11` `tau = 0.9901` (`flip = 1.0000`), `L6-7 attn1_out` `0.9968` (100% OOD generalization).
   - OOD color (`512-MS`, `N=7 of 9` valid): negative (`L10-11` `tau_color = 0.1128`, `L11H01` `0.0791`, `ctrl_seed_variation` `0.2780`). The OOD color probe (`experiments/e4/e4_ood_color_probe.json`) rules out canonical color priors (`weak_prior_ood` `N=8/9`: `L10-11 = 0.0787`, `L11H01 = 0.0850`, `seed_variation = 0.1423`; `cross_ood_donor` `N=6/9`: `L11H01 = 0.0578`), establishing that OOD color failure is **circuit-bound**.

6. **Claim 6 (Input-Dependent Patching vs. Fixed Steering and Prompt-to-Prompt):**
   - E5 systematic repair (`experiments/e5/e5_results.json`): `combined_circuit` passes H5 against `random_norm_matched` (`512-MS`: `1.0000` vs `0.1739`; `1024-MS`: `0.9852` vs `0.2076`) and beats Meral-style fixed steering vectors by **`+0.9985` `tau`** (`512-MS`: `1.0000` vs `0.0015`) and **`+0.9849` `tau`** (`1024-MS`: `0.9852` vs `0.0004`).
   - Paired P2P vs. patching (`experiments/e1/p2p_vs_patching_paired.json`, `N=13` shared): tied at `L10-11` (`0.6845` vs `0.6857`, both `flip = 0.6923`) and `L2-3` (`0.5540` vs `0.5494`). Across 64 heads (`experiments/e1/baseline_comparison_full.json`, `N=12`), per-head P2P (`rho = 0.483, p = 0.0001`), Roy ablation (`rho = 0.383, p = 0.0018`), and DAAM (`rho = 0.370, p = 0.0026`) correlate significantly with patching, while Zarei, Maliha KL spike, Revelio linear probe, and spatial gradient do not.

7. **Claim 7 (Cross-Architecture Replication on SDXL UNet):**
   - E6 (`experiments/e6/e6_results.json`, `SDXL-base-1.0`, `N=5/12` valid): temporal localization (`W0[0-3]`, `down_2_b = 0.8020`, `top3_heads = 0.8133`, `flip = 0.8000` vs `ctrl_wrong_timestep = 0.0002`, `noop = 0.0000`, `ctrl_seed_variation = 0.2136`) replicates off PixArt-Sigma onto SDXL, **but** individual-head structure is more distributed/redundant (`ctrl_random_head = 0.4526` ties `top1_head = 0.4509`). `FLUX.1-dev` was skipped as gated without `HF_TOKEN`.

---

## 2. Planned Figures and Tables (All Mapped to Source Files)

- **Figure 1 (E0 Failure Taxonomy & Preposition Insensitivity):** `experiments/e0/e0_results.json`, `experiments/e0/failures.md`, `experiments/e0/images/` (`p1` vs `p3`, `p4`, `p5` on `1024-MS`).
- **Figure 2 (E1 `L0-27 x W0-4` Spatial Localization Heatmap & `1024-MS` Replication):** `experiments/e1/e1_full_results.json`, `experiments/e1/e1_1024_check.json`, `experiments/e1/e1_full_grid.png`.
- **Figure 3 (Two-Regime Head Profile & Three-Stage `attn2`-to-`attn1` Handoff):** `experiments/e1/images/full_head_tau.png`, `experiments/e1/head_analysis.md`, `experiments/e1/e1_1024_check.json`, `experiments/e5/attn1_layout_sweep.png`.
- **Figure 4 (E3 Color-Binding Scan & Spatial-vs-Color Double Dissociation):** `experiments/e3/e3_full_results.json`, `experiments/e3/e3_color_scan.json`, `experiments/e3/images/e3_pilot_head_tau.png`.
- **Figure 5 (7-Baseline Comparison & Paired P2P Parity):** `experiments/e1/baseline_comparison_full.json`, `experiments/e1/p2p_vs_patching_paired.json`, `interpretability/baseline_comparison.md`.
- **Figure 6 (E4/E5 Generalization, Terse Rescue, and Patching vs. Fixed Steering):** `experiments/e4/e4_results.json`, `experiments/e4/e4a_terse_rescue_512_grid.png`, `experiments/e4/e4a_terse_rescue_1024_grid.png`, `experiments/e4/e4b_ood_spatial_lr_grid.png`, `experiments/e4/e4b_ood_color_binding_grid.png`, `experiments/e4/e4_ood_weak_prior_color_grid.png`, `experiments/e5/e5_results.json`, `experiments/e5/e5_512_ms_grid.png`, `experiments/e5/e5_1024_ms_grid.png`.
- **Figure 7 (E6 Cross-Architecture SDXL Replication):** `experiments/e6/e6_results.json`, `experiments/e6/e6_sdxl_grid.png`.

---

## 3. Limitations (Stated Plainly)

1. **Circuit-Bound OOD Color Non-Generalization:** Color-binding patching (`L10-11` `0.1128`, `L11H01` `0.0791`, `7 of 9` valid) does not generalize to unseen objects (`experiments/e4/e4_results.json`), and `ctrl_seed_variation` (`0.2780`) exceeds patching. Weak-prior OOD objects (`L10-11 = 0.0787`, `L11H01 = 0.0850`) and cross-OOD donors (`0.0578`) confirm this is circuit-bound (`experiments/e4/e4_ood_color_probe.json`).
2. **Layout-vs-Color Trade-Off on Terse Rescue:** Rescuing `1024-MS` E0 failures (`e0_p1_s42`, `e0_p1_s123`, `e0_p5_s42`) flips `dx` (`tau >= 0.986`) but sets `color_binding_correct = false`, leaving residual color tint/leakage (`experiments/e4/e4_results.json`, `experiments/e5/e5_results.json`).
3. **Self-Attention Layout Channel Is Distributed:** In E5 (`experiments/e5/e5_results.json`), `random_matched_control` (including off-circuit `L16-17 attn1_out @ W2[8-11]`) transfers layout at `0.9978` (`512-MS`) and `0.9355` (`1024-MS`), showing that full-token `attn1_out` patching at mid-late layers is not localized like `attn2` cross-attention heads (`experiments/e5/attn1_layout_sweep.json`).
4. **Small Sample Sizes on Sub-Studies:** `1024-MS` confirmation (`N=7`), E4 terse rescue (`N=8`), E4 OOD color (`N=7 of 9`), and E5 `512-MS` (`N=3` valid on `p4`, `0/3` on `p5`) / `1024-MS` (`N=4` valid) have modest `N`, and binary flip rates on E1 (`0.6923` `512-MS`, `0.4286` `1024-MS`) and E3 (`0.3333`) are below `1.0`.
5. **DiT-to-DiT Stretch Blocked by Gated Weights:** `black-forest-labs/FLUX.1-dev` is gated (`gated: auto`) without an `HF_TOKEN` on this host, limiting E6 to `SDXL-base-1.0`.

---

## 4. Related-Work Positioning (`research/reading-notes-2026-11-24.md`)

- **Cross-Attention Attribution & Ablation in Diffusion Models:**
  - **DAAM** (`arXiv:2210.04885`) and **Zarei et al.** (`arXiv:2505.18832`) use observational attention-map grounding or attention-weighted value norms; CIRCUIT shows DAAM partially correlates (`rho = 0.370`) while Zarei fails to rank 64 heads (`rho = 0.232, p = 0.0651`).
  - **Maliha & Hougen** (ACL 2026) use single-token removal KL spikes (`Delta = A * V * W_O`), which anti-correlate in `L2-3` (`rho = -0.553`) and miss the full circuit (`rho = -0.159`).
  - **Roy et al.** (`arXiv:2506.17237`) use destructive head ablation; CIRCUIT exposes redundancy asymmetry where ablation misses `L10H15` on `N=6` (`rho = 0.026`) and under-ranks secondary coalition heads (`L10H06`) on `N=12` (`rho = 0.383`).
  - **ConceptAttention** (`arXiv:2502.04320`) extracts zero-shot concept saliency in DiTs rather than counterfactual relational composition.
- **Probing, Steering, and Attention Swapping:**
  - **Revelio** (`arXiv:2411.16725`) Diff-C linear probes fail to locate causal routing heads (`rho = -0.087, p = 0.4939`).
  - **Prompt-to-Prompt** (`arXiv:2208.01626`) swaps `A_clean` attention maps; CIRCUIT shows P2P ties activation patching at `L10-11` (`0.6857` vs `0.6845`, `N=13`) and is the strongest baseline head predictor (`rho = 0.483`), while counterfactual patching additionally resolves `attn2_in_txt` vs `attn2_out` vs `attn1_out` sublayer routing.
  - **Meral et al.** (`arXiv:2611.26627`) show RL post-training acts like fixed, input-independent activation steering; CIRCUIT demonstrates directly in E5 that fixed steering fails on prompt-conditioned spatial swaps (`tau <= 0.0015`) whereas input-dependent patching succeeds (`0.9852-1.0000`).
  - **Wang et al.** (`arXiv:2601.06338`, spatial gradient diagnostic) and **DLM-Scope** (discrete text diffusion SAEs) do not isolate multi-component DiT spatial/binding circuits; **T2I-CompBench** provides compositional evaluation framing alongside CIRCUIT's controlled counterfactual pairs.
