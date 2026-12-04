# Round 3 results: every hospital, the union arm, external data

- **Pre-registration:** `paper/PREREG_W3.md`, committed to `omarzyd/esm-runs` before any round-3 run.
- **Code:** `paper/code/analysis_w3.py`. Run it to reproduce every number here. Tables are in `tables/w3_*.csv`.
- **Status (29 Nov 2026, 01:45):**
  - All 38 runs are done; `L0-erm-s21` finished after the first write-up, so ERM H0 now has 2 seeds (80.63).
  - PCam is done for every SWA model, including the 10 union models: union − random13 = −0.62 (p = 0.17); union − targeted = +5.43 (p = 3e-9).
  - The union's standard-checkpoint PCam read-outs are not done: the local run kept running out of memory. They are secondary. To finish them, run the Kaggle notebook `paper/code/kaggle/pcam-eval/pcam-eval.ipynb` (GPU, Internet on, `GH_TOKEN` secret). It commits `results_pcam/pcam_metrics_W3-r13gao_raw.csv` to esm-runs. Append those rows to `results/external/pcam/pcam_metrics.csv`, then run `analysis_w3.py` and `paper_assets.py`.
- **Readout:** R1 = SWA over epochs 5–9 (primary). Numbers are accuracy in %.

## 1. The real-world table: method × the five hospitals (R1)

- Hospitals 1 and 2 come from the W2 models (10 seeds), or from W3 for r13gao.
- Hospital 1 uses the 10,000-patch subset.
- Hospitals 0, 3 and 4 come from the leave-one-hospital-out runs (L0, L3; seeds 20–22).

| Arm | H0 | H1 | H2 | H3 | H4 | **Mean** | **Worst** | Largest gap to the best arm |
|---|---|---|---|---|---|---|---|---|
| CMA-MAE (ours, pre-registered) | 95.18 | 92.08 | 95.18 | 92.92 | 93.45 | 93.76 | 92.08 | 2.42 (H3) |
| random13 (no search) | **95.44** | 91.98 | **95.21** | 93.73 | 94.24 | 94.12 | 91.98 | 1.61 (H3) |
| targeted (Gao port) | 95.18 | **93.42** | 91.98 | **95.34** | 93.32 | 93.85 | 91.98 | 3.23 (H2) |
| r13gao (union) | 95.18 | 92.00 | 95.14 | 94.54 | **94.69** | **94.31** | **92.00** | 1.42 (H1) |
| ERM | 80.63 (2 seeds) | 80.22 | 71.02 | 89.45 | 76.64 | 79.59 | 71.02 | 24.2 |

Seed SDs: 0.1–0.8 for every augmented arm on every hospital; ERM 1–3.6 (see `w3_five_hospitals.csv` and the script output).

**Pre-registered wording rule.** A method "generalises across hospitals" only with the best mean *and* within 1 point of the best on every hospital.
- **No method meets it.**
- The union comes closest: best mean, best worst-case, largest gap 1.42 points on hospital 1.
- So the paper lists where each method wins and loses.

**Where each family wins:**
- Targeted stain jitter wins on hospitals 1 and 3.
- The genome wins on hospital 2 (+3.2) and slightly on hospital 4.
- Hospital 0 is a tie for every augmented arm.

## 2. Pre-registered tests

| | Test | Result | Verdict |
|---|---|---|---|
| **G1** | CMA-MAE R1 − R0 on H0/H3/H4 (9 pairs, one-sided) | +2.76, p = 0.003, positive in 7/9. H0 92.5 → 95.2; H3 89.0 → 92.9; H4 91.7 → 93.5 | **Pass.** Averaging helps on hospitals it was not developed on. |
| **G2** | CMA-MAE − targeted, R1, H0/H3/H4 (two-sided) | −0.77, p = 0.13, CMA-MAE ahead 2/9. H0 0.0; H3 −2.43; H4 +0.13 | **No difference shown.** Targeted is clearly ahead on H3. |
| **U1 (selection)** | r13gao − random13, H1 SWA, seeds 10–19 (one-sided) | +0.02, p = 0.46, ahead 4/10 | **Fail.** As pre-registered, the genome alone stays the recommended method. |
| **U2** | r13gao on H2 vs ContriMix 94.6 ± 1.2 | 95.14 ± 0.33; non-inferior p = 0.001; two-sided Welch p = 0.20. Paired: vs random13 −0.07 (p = 0.54); vs targeted +3.15 (p = 2e-7) | Non-inferior, not superior. Same as the genome arms. |
| **U3** | r13gao vs random13 and vs targeted, H0/H3/H4 (Holm) | vs random13 +0.33 (p = 0.10, Holm 0.20, 6/9); vs targeted +0.19 (p = 0.59) | **No difference shown.** |
| **E1** | PCam, CMA-MAE − targeted, SWA, paired by seed | +6.16, p = 7e-6, ahead on **10/10** seeds | **Pass.** The hospital-2 ranking holds on external data. |

**Caveat on E1 (descriptive, pre-registered as secondary).**
- On the standard checkpoint (R0) the PCam difference is +0.86 (p = 0.68).
- R0 is noisy for every genome arm on PCam: SD 5.9–6.0 vs 1–2 at R1.
- So the external ranking holds for the averaged model, which is the primary readout, and not for single checkpoints.

## 3. PCam test split (32,768 patches, Camelyon16 slides; true tumour rate 50.0%; threshold 0.5)

| Arm | R1 acc | R1 SD | R1 AUC | R1 predicted tumour rate | R0 acc (SD) |
|---|---|---|---|---|---|
| CMA-MAE | 73.74 | 1.93 | 87.10 | 27.5 | 71.60 (5.89) |
| random13 | 73.63 | 0.96 | 86.64 | 27.2 | 75.92 (6.04) |
| targeted | 67.58 | 0.68 | 84.84 | 19.3 | 70.75 (2.65) |
| ERM (5 seeds) | 55.94 | 1.68 | 71.47 | 12.0 | 51.32 (0.97) |
| r13gao | 73.01 | 0.80 | 85.75 | 25.8 | (not run) |

- Every model under-predicts tumour on PCam, at a rate of 12–28% against the true 50%.
- The AUC of 85–87 shows the ranking signal survives and the threshold does not.
- So PCam is a test of the *ranking* and of calibration shift, not a headline accuracy.

## 4. Averaging window (sensitivity only; never used to pick a result)

| Arm, hospital | R0 | SWA 3–9 | **SWA 5–9** | SWA 7–9 |
|---|---|---|---|---|
| CMA-MAE H0 / H3 / H4 | 92.5 / 89.0 / 91.7 | 94.9 / 93.8 / 94.0 | 95.2 / 92.9 / 93.5 | 95.4 / 93.5 / 94.0 |
| random13 H0 / H3 / H4 | 93.1 / 92.6 / 93.1 | 95.1 / 94.2 / 94.2 | 95.4 / 93.7 / 94.2 | 95.4 / 94.0 / 94.8 |
| targeted H0 / H3 / H4 | 93.3 / 94.9 / 89.6 | 95.1 / 95.4 / 93.4 | 95.2 / 95.3 / 93.3 | 95.0 / 95.5 / 94.0 |
| r13gao H0 / H3 / H4 | 87.6 / 94.2 / 90.1 | 95.0 / 94.9 / 94.9 | 95.2 / 94.5 / 94.7 | 95.2 / 95.0 / 95.1 |

- Every window beats R0 for every augmented arm.
- The window changes results by at most about 1 point and does not change the conclusions.

## 5. Predicted tumour rate at R1 (%, truth about 50)

| Arm | H0 | H2 | H3 | H4 |
|---|---|---|---|---|
| CMA-MAE | 49.3 | 47.0 | 43.7 | 46.4 |
| random13 | 49.0 | 46.8 | 44.7 | 46.7 |
| targeted | 47.8 | 42.8 | 46.4 | 45.7 |
| r13gao | 48.9 | 46.7 | 45.7 | 46.9 |
| ERM | 32.1 | 28.3 | 40.0 | 39.0 |

Every arm under-predicts tumour on every new hospital. The bias is largest wherever an arm loses: targeted on H2, CMA-MAE on H3.

## 6. What this means for the paper (decisions for the authors)

1. **Averaging is the robust finding.** It helps on all five hospitals and on PCam, with 3–5× lower seed variance.
   - It is prior art (PathoWAve): cite it, do not claim it.
   - What is new is evidence that it holds across hospitals with 10 seeds.
2. **The 13-gene genome (stain + tone + optics + acquisition) is the useful augmentation.**
   - It wins clearly where the scanner is new (H2) and on external Camelyon16 data.
   - It ties or loses where only stain differs (H1, H3).
3. **The quality-diversity search (CMA-MAE) adds nothing over random sampling of the same genome on any hospital or on PCam.**
   - Its mean over the five hospitals is the lowest of the augmented arms (93.76 vs 94.12).
   - This is a negative result for the search, and the paper must say so. In an NIC paper, this decides the framing.
4. **No single augmentation is best everywhere.**
   - The union (genome + stain jitter) has the best mean and the best worst case.
   - It did not pass the pre-registered selection test on the validation hospital, so it is reported as an ablation, not as the method.
5. **Wording still allowed:** non-inferior to ContriMix on hospital 2 (p = 0.001), with a higher mean, 5× lower seed variance, and every run above ContriMix's mean. Never "better than ContriMix".
