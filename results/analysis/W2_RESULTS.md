# W2 results (pre-registered in paper/PREREG_W2.md), computed 28 Nov 2026 17:45

All 35 runs done (W2-{cmamae,targeted,random13}-s10..s19, W2-erm-s10..s14), no errors records.
Test = hospital 2 (85,054 patches). Values: mean ± SD over seeds, accuracy in %.

| Arm | R0 standard | R1 SWA (primary) | R2 SWA+TTA | Worst-slide R1 | AUC R1 | Tumour rate R1 |
|---|---|---|---|---|---|---|
| CMA-MAE (ours) | 92.60 ± 1.58 | **95.18 ± 0.25** [94.7, 95.5] | 94.22 ± 0.73 | 90.9 | 98.81 | 46.7% |
| random13 | 92.66 ± 1.80 | **95.21 ± 0.20** [95.0, 95.6] | 94.89 ± 0.19 | 91.0 | 98.72 | 46.8% |
| targeted (Gao port) | 93.41 ± 1.01 | 91.98 ± 0.77 | 91.89 ± 0.67 | 83.0 | 98.59 | 42.8% |
| ERM (5 seeds) | 56.51 ± 6.01 | 71.02 ± 3.60 | (= R1) | 49.4 | 82.04 | 28.3% |

Pre-registered tests:
- H1 (CMA-MAE R1 non-inferior to ContriMix 94.6 ± 1.2, n=10, δ=1, Welch): diff +0.58, 90% CI [-0.13, +1.28], df 9.8, p = 1.2e-3. **PASS.** Superiority not shown (two-sided p = 0.17).
- H2 (CMA-MAE R1 > targeted R1, paired t): +3.19, t = 12.2, p = 6.8e-7. **PASS.** (Cluster bootstrap still to run.)
- H3 (SWA gain bigger for CMA-MAE): +2.58 vs -1.42, one-sided paired p = 6.6e-5. **PASS.** SWA hurts targeted.
- H4 (bias): |rate - 50| 2.98 vs 7.22, p = 6.0e-7; targeted rate 42.8% < 50, p = 7.5e-10. **PASS.**

Secondary:
- CMA-MAE vs random13 at R1: -0.03, p = 0.72. The search adds nothing over uniform genome sampling.
- random13 vs targeted R1: p = 2.1e-7. random13 vs ContriMix: +0.61, 90% CI [-0.10, +1.31].
- TTA (R2) does not help (lowers CMA-MAE by 1.0).
- SWA raises ERM from 56.5 to 71.0, which is far from enough on its own.
- SWA cuts the seed SD about 6 to 9 times (1.58 -> 0.25, 1.80 -> 0.20).

## Added 28 Nov 2026, 18:50 (the rest of the pre-registered analysis, plus diagnostics)

Run IDs: W2-{cmamae,targeted,random13}-s10..s19, W2-erm-s10..s14, W-{...}-s0..s4.

**H2 support, slide x seed cluster bootstrap (10,000 draws):** CMA-MAE - targeted at R1 = +3.20, 95% CI [-0.09, +5.09], one-sided P = 0.029. The seed-level test is very strong (p = 6.8e-7), but with only 10 test slides the slide-level interval just touches zero. The gain sits mostly on slides 22, 28 and 29 (targeted 88.3 / 91.3 / 83.0 against 93.1 / 95.8 / 91.2). Report both.

**Secondary tests (Holm within the family):**
- random13 vs targeted, R1: p = 2.1e-7 (Holm 1.3e-6); R2: p = 3.0e-7 (Holm 1.5e-6).
- CMA-MAE vs random13, R1: -0.03, p = 0.72; bootstrap CI [-0.41, +0.25]. No difference.
- TTA lowers accuracy: CMA-MAE R2 - R1 = -0.96 (Holm p = 1.1e-3); random13 -0.32 (Holm p = 9.8e-4).
- Seed variance against ContriMix's SD of 1.2 (n = 10): F = 22.4, p = 4.0e-5 (CMA-MAE); F = 36.8, p = 4.9e-6 (random13). All 10 CMA-MAE seeds are above 94.6 (minimum 94.68).

**Standard readout pooled over W and W2 (15 seeds; ERM 10):** CMA-MAE 92.98 +/- 1.60, random13 92.51 +/- 1.77, targeted 93.02 +/- 1.45, ERM 61.80 +/- 9.25. Under the standard validation-selected readout the three augmentations are equal, and our port of the targeted jitter matches its published 92.1 +/- 3.1.

**Ensembles of k SWA models (mean probability; all or 120 random subsets):**

| Arm | k = 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| CMA-MAE | 95.18 | 95.36 | 95.42 | 95.48 | 95.54 |
| random13 | 95.20 | 95.34 | 95.38 | 95.41 | 95.43 |
| targeted | 91.98 | 92.14 | 92.20 | 92.23 | 92.28 |

Averaging already removed the seed variance, so ensembles add only 0.2-0.4.

**Where the remaining errors on hospital 2 are (uses test labels; analysis only):**
- Threshold: accuracy at 0.5 / at the best threshold / at the threshold that predicts 50% tumour: CMA-MAE 95.18 / 95.47 / 95.25; random13 95.20 / 95.50 / 95.22; **targeted 91.98 / 94.86 / 94.77**. The targeted arm's loss is a decision-threshold shift (bias); the genome arms have almost none.
- Sensitivity / specificity at 0.5: CMA-MAE 92.2 / 98.2; random13 92.0 / 98.5; targeted 84.8 / 99.2.
- 2.42% of patches are wrong on all 10 CMA-MAE seeds; 92% of them are tumour patches. 3.44% are wrong on at least 8 seeds, and 2.99% are also wrong for the targeted arm on at least 8 seeds.
- So about 95.5 is the ceiling for this model family on hospital 2; the rest is a fixed set of tumour patches that every method misses.

**Hospital 1 (validation hospital, prepared 10,000-patch subset), the same W2 models:**

| Arm | SWA | Best single epoch (selected) | Mean epoch 5-9 | SD over epochs 5-9 |
|---|---|---|---|---|
| CMA-MAE | 92.08 +/- 0.53 | 92.22 | 88.42 | 3.19 |
| random13 | 91.98 +/- 0.59 | 92.17 | 88.46 | 3.89 |
| targeted | 93.42 +/- 0.21 | 92.58 | 89.59 | 3.07 |
| ERM | 80.22 +/- 1.06 | 84.51 | 80.28 | 2.18 |

- Targeted beats the genome on hospital 1: CMA-MAE - targeted = -1.33 (p = 2.4e-5); random13 - targeted = -1.43 (p = 1.0e-5). The ranking is the opposite of hospital 2.
- Mean of the two unseen hospitals: CMA-MAE 93.63, random13 93.59, targeted 92.70 (paired p = 5e-4).
- The validation hospital alone justifies averaging: SWA beats the mean epoch by 3.5-4 points for every augmented arm (p < 1e-3). The test hospital is not needed to motivate SWA.

**Literature checked 28 Nov 2026 (sources in REVIEW_AND_PLAN_V3 section 11):**
- WILDS leaderboard (closed; no longer maintained). Without unlabeled data: CLIP ViT-L 96.5 (pretrained, flagged as non-standard), ContriMix 94.6 +/- 1.2 (val 91.9 +/- 0.7), MBDG 93.3 (pretrained), targeted 92.1 +/- 3.1 (val 92.7). With unlabeled target data: Connect Later 95.0 +/- 0.9, ICON 93.8. So 95.18 is above every DenseNet-121 entry in both tables.
- WILDS rules: 10 seeds for Camelyon17; no pretraining; test set never used for training or selection; no batch statistics at evaluation. SWA with BatchNorm statistics from training data meets all of them.
- ContriMix: AdamW 1e-4, flips and 90-degree rotations, "training time was 12 GPU-hours (RTX8000)". Ours: about 1.1 GPU-hours on a T4 per run.
- PathoWAve (arXiv 2406.15685, MWSCAS 2024): weight averaging across parallel augmentation trajectories, ResNet-50, 94.36 on Camelyon17-WILDS, no seed spread reported; claims to be the first weight-averaging method for pathology DG. Cite it; do not claim averaging as new.
- arXiv 2603.15980 (March 2026) still lists ContriMix 94.6 as the best DenseNet-121 result.
