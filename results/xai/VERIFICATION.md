# Verification of the explainability results

Run on 2026-12-04 21:34 by `paper/code/verify_xai.py`: the trained weights are reloaded and the results are recomputed with code that uses neither Captum nor the functions of `xai.py`.

## 0. The patches

- PASS: patches in xai_maps.npz equal the fetched test-hospital patches (max pixel difference): recomputed 0.0, stored 0.0 (tolerance 0)
- PASS: labels equal the fetched labels (mismatches): recomputed 0.0, stored 0.0 (tolerance 0)
- PASS: all 1,000 patches come from hospital 2: recomputed 0.0, stored 0.0 (tolerance 0)
- PASS: class balance (tumour share): recomputed 0.5, stored 0.5 (tolerance 0)

Patches shown in Fig. 8: sample rows [84, 54] (labels [1, 1]); the candidate sets hold 53 and 34 patches, and one of each is drawn at random with a fixed seed.

## 1 to 4. Predictions, maps and recolouring, recomputed from the weights

- PASS: recoloured patches to H0 equal the stored ones (max pixel difference, 300 patches): recomputed 0.0, stored 0.0 (tolerance 1)
- PASS: recoloured patches to H3 equal the stored ones (max pixel difference, 300 patches): recomputed 0.0, stored 0.0 (tolerance 1)
- PASS: recoloured patches to H4 equal the stored ones (max pixel difference, 300 patches): recomputed 0.0, stored 0.0 (tolerance 1)
- PASS: erm seed 10: log-odds after recolouring to H0, Fig. 8 patches: recomputed [4.3516, 4.3621], stored [4.3516, 4.3621] (tolerance 0.002)
- PASS: erm seed 10: hand-written Grad-CAM vs stored map, recoloured Fig. 8 patches (correlation): recomputed [1.0, 1.0], stored [1.0, 1.0] (tolerance 0.001)
- PASS: erm seed 10: log-odds of all 1,000 patches (max abs difference): recomputed 0.0, stored 0.0 (tolerance 0.002)
- PASS: erm seed 10: hand-written Grad-CAM vs stored map, 100 random patches (lowest correlation; 40 empty maps skipped): recomputed 1.0, stored 1.0 (tolerance 0.001)
- PASS: erm seed 10: the same maps, largest absolute difference relative to the map maximum: recomputed 0.0, stored 0.0 (tolerance 0.01)
- PASS: erm seed 10: Grad-CAM of the Fig. 8 patches (correlation): recomputed [1.0, 1.0], stored [1.0, 1.0] (tolerance 0.001)
  - probabilities printed in Fig. 8 for erm: original [0.1, 0.88], recoloured [0.99, 0.99]
- PASS: erm seed 10: decisions flipped by each of the 13 genes (worse bound), Fig. 9a: recomputed [0.444, 0.248, 0.364, 0.336, 0.322, 0.568, 0.284, 0.438, 0.132, 0.118, 0.026, 0.082, 0.074], stored [0.444, 0.248, 0.364, 0.336, 0.322, 0.568, 0.284, 0.438, 0.132, 0.118, 0.026, 0.082, 0.074] (tolerance 0.004)
  (erm seed 10 done, 174 s)
- PASS: targeted seed 10: log-odds of all 1,000 patches (max abs difference): recomputed 0.0, stored 0.0 (tolerance 0.002)
- PASS: targeted seed 10: hand-written Grad-CAM vs stored map, 100 random patches (lowest correlation; 17 empty maps skipped): recomputed 1.0, stored 1.0 (tolerance 0.001)
- PASS: targeted seed 10: the same maps, largest absolute difference relative to the map maximum: recomputed 0.0001, stored 0.0 (tolerance 0.01)
- PASS: targeted seed 10: decisions flipped by each of the 13 genes (worse bound), Fig. 9a: recomputed [0.066, 0.07, 0.018, 0.012, 0.062, 0.052, 0.17, 0.006, 0.068, 0.088, 0.006, 0.012, 0.03], stored [0.066, 0.07, 0.018, 0.012, 0.062, 0.052, 0.17, 0.006, 0.068, 0.088, 0.006, 0.012, 0.03] (tolerance 0.004)
  (targeted seed 10 done, 382 s)
- PASS: random13 seed 10: log-odds after recolouring to H0, Fig. 8 patches: recomputed [4.1069, 4.0564], stored [4.1069, 4.0564] (tolerance 0.002)
- PASS: random13 seed 10: hand-written Grad-CAM vs stored map, recoloured Fig. 8 patches (correlation): recomputed [1.0, 1.0], stored [1.0, 1.0] (tolerance 0.001)
- PASS: random13 seed 10: log-odds of all 1,000 patches (max abs difference): recomputed 0.0, stored 0.0 (tolerance 0.002)
- PASS: random13 seed 10: hand-written Grad-CAM vs stored map, 100 random patches (lowest correlation; 28 empty maps skipped): recomputed 1.0, stored 1.0 (tolerance 0.001)
- PASS: random13 seed 10: the same maps, largest absolute difference relative to the map maximum: recomputed 0.0, stored 0.0 (tolerance 0.01)
- PASS: random13 seed 10: Grad-CAM of the Fig. 8 patches (correlation): recomputed [1.0, 1.0], stored [1.0, 1.0] (tolerance 0.001)
  - probabilities printed in Fig. 8 for random13: original [0.98, 0.98], recoloured [0.98, 0.98]
  - Integrated Gradients, 128 steps by hand vs the stored 16-step maps of the Fig. 8 patches: correlation of the positive part [0.994, 0.996]; completeness error at 128 steps 0.038 log-odds
- PASS: random13 seed 10: decisions flipped by each of the 13 genes (worse bound), Fig. 9a: recomputed [0.036, 0.02, 0.012, 0.014, 0.024, 0.028, 0.02, 0.014, 0.038, 0.012, 0.014, 0.02, 0.03], stored [0.036, 0.02, 0.012, 0.014, 0.024, 0.028, 0.02, 0.014, 0.038, 0.012, 0.014, 0.02, 0.03] (tolerance 0.004)
  (random13 seed 10 done, 592 s)
- PASS: cmamae seed 10: log-odds of all 1,000 patches (max abs difference): recomputed 0.0, stored 0.0 (tolerance 0.002)
- PASS: cmamae seed 10: hand-written Grad-CAM vs stored map, 100 random patches (lowest correlation; 32 empty maps skipped): recomputed 1.0, stored 1.0 (tolerance 0.001)
- PASS: cmamae seed 10: the same maps, largest absolute difference relative to the map maximum: recomputed 0.0, stored 0.0 (tolerance 0.01)
- PASS: cmamae seed 10: decisions flipped by each of the 13 genes (worse bound), Fig. 9a: recomputed [0.024, 0.02, 0.004, 0.016, 0.016, 0.018, 0.014, 0.02, 0.034, 0.012, 0.002, 0.012, 0.04], stored [0.024, 0.02, 0.004, 0.016, 0.016, 0.018, 0.014, 0.02, 0.034, 0.012, 0.002, 0.012, 0.04] (tolerance 0.004)
  (cmamae seed 10 done, 795 s)
  (erm seed 11 done, 851 s)
  (targeted seed 11 done, 897 s)
  (random13 seed 11 done, 941 s)
  (cmamae seed 11 done, 993 s)
  (erm seed 12 done, 1039 s)
  (targeted seed 12 done, 1088 s)
  (random13 seed 12 done, 1138 s)
  (cmamae seed 12 done, 1193 s)
- PASS: accuracy of the 12 models on the 1,000 patches (Fig. 9b, hollow markers): recomputed [0.742, 0.922, 0.954, 0.959, 0.687, 0.924, 0.963, 0.957, 0.662, 0.921, 0.952, 0.953], stored [0.742, 0.922, 0.954, 0.959, 0.687, 0.924, 0.963, 0.957, 0.662, 0.921, 0.952, 0.953] (tolerance 1e-09)
- PASS: accuracy after recolouring, 12 models x 3 target hospitals (Fig. 9b, filled markers): recomputed [0.925, 0.886, 0.946, 0.954, 0.935, 0.943, 0.949, 0.945, 0.961, 0.958, 0.955, 0.957, 0.924, 0.892, 0.93, 0.951, 0.942, 0.939, 0.963, 0.953, 0.965, 0.951, 0.955, 0.955, 0.92, 0.869, 0.929, 0.953, 0.945, 0.942, 0.944, 0.943, 0.956, 0.954, 0.956, 0.954], stored [0.925, 0.886, 0.946, 0.954, 0.935, 0.943, 0.949, 0.945, 0.961, 0.958, 0.955, 0.957, 0.924, 0.892, 0.93, 0.951, 0.942, 0.939, 0.963, 0.953, 0.965, 0.951, 0.955, 0.955, 0.92, 0.869, 0.929, 0.953, 0.945, 0.942, 0.944, 0.943, 0.956, 0.954, 0.956, 0.954] (tolerance 0.002)
- PASS: decisions flipped by recolouring, 12 models x 3 targets: recomputed [0.255, 0.28, 0.236, 0.058, 0.037, 0.059, 0.025, 0.025, 0.021, 0.013, 0.02, 0.02, 0.315, 0.339, 0.275, 0.039, 0.036, 0.041, 0.026, 0.028, 0.02, 0.02, 0.02, 0.016, 0.332, 0.351, 0.323, 0.048, 0.044, 0.051, 0.024, 0.025, 0.014, 0.021, 0.031, 0.021], stored [0.255, 0.28, 0.236, 0.058, 0.037, 0.059, 0.025, 0.025, 0.021, 0.013, 0.02, 0.02, 0.315, 0.339, 0.275, 0.039, 0.036, 0.041, 0.026, 0.028, 0.02, 0.02, 0.02, 0.016, 0.332, 0.351, 0.323, 0.048, 0.044, 0.051, 0.024, 0.025, 0.014, 0.021, 0.031, 0.021] (tolerance 0.002)
- PASS: Grad-CAM agreement before and after recolouring, 12 models x 3 targets: recomputed [0.2512, 0.3802, 0.2494, 0.851, 0.9069, 0.6905, 0.9488, 0.9418, 0.962, 0.9605, 0.9477, 0.9534, 0.2031, 0.413, 0.1321, 0.8594, 0.914, 0.6892, 0.9736, 0.9668, 0.9624, 0.9593, 0.9513, 0.9572, 0.2561, 0.4039, 0.2424, 0.8517, 0.8944, 0.7169, 0.9582, 0.9525, 0.9608, 0.9466, 0.9419, 0.9216], stored [0.2512, 0.3802, 0.2494, 0.851, 0.9069, 0.6905, 0.9488, 0.9418, 0.962, 0.9605, 0.9477, 0.9534, 0.2031, 0.413, 0.1321, 0.8594, 0.914, 0.6892, 0.9736, 0.9668, 0.9624, 0.9593, 0.9513, 0.9572, 0.2561, 0.4039, 0.2424, 0.8517, 0.8944, 0.7169, 0.9582, 0.9525, 0.9608, 0.9466, 0.9419, 0.9216] (tolerance 0.01)

## 6. Hospital probe with a different split of the folds

Stored values use fold seed 0; these use fold seed 7, so small differences are expected.

| Method | stored mean (%) | recomputed mean (%) |
|---|---|---|
| erm | 46.8 | 47.8 |
| targeted | 40.7 | 40.4 |
| random13 | 35.7 | 37.0 |
| cmamae | 38.6 | 38.8 |

- PASS: hospital probe, per model, new folds vs stored: recomputed [0.444, 0.397, 0.396, 0.372, 0.506, 0.378, 0.405, 0.437, 0.484, 0.438, 0.308, 0.354], stored [0.429, 0.4, 0.39, 0.369, 0.496, 0.388, 0.388, 0.434, 0.479, 0.433, 0.292, 0.356] (tolerance 0.03)
- PASS: the sampled genome is below ERM on each seed with the new folds

## 7. Numbers printed in the paper against the result files

- PASS: \res{XaccERM}: recomputed 69.7, stored 69.7 (tolerance 0.05)
- PASS: \res{XrecERM}: recomputed 91.3, stored 91.3 (tolerance 0.05)
- PASS: \res{XrecFlipERM}: recomputed 30.1, stored 30.1 (tolerance 0.05)
- PASS: \res{XstabERM}: recomputed 0.28, stored 0.28 (tolerance 0.005)
- PASS: \res{XflipAllERM}: recomputed 24.7, stored 24.7 (tolerance 0.05)
- PASS: \res{XphERM}: recomputed 46.8, stored 46.8 (tolerance 0.05)
- PASS: \res{XaccTG}: recomputed 92.2, stored 92.2 (tolerance 0.05)
- PASS: \res{XrecTG}: recomputed 94.5, stored 94.5 (tolerance 0.05)
- PASS: \res{XrecFlipTG}: recomputed 4.6, stored 4.6 (tolerance 0.05)
- PASS: \res{XstabTG}: recomputed 0.82, stored 0.82 (tolerance 0.005)
- PASS: \res{XflipAllTG}: recomputed 5.1, stored 5.1 (tolerance 0.05)
- PASS: \res{XphTG}: recomputed 40.7, stored 40.7 (tolerance 0.05)
- PASS: \res{XaccRT}: recomputed 95.6, stored 95.6 (tolerance 0.05)
- PASS: \res{XrecRT}: recomputed 95.3, stored 95.3 (tolerance 0.05)
- PASS: \res{XrecFlipRT}: recomputed 2.3, stored 2.3 (tolerance 0.05)
- PASS: \res{XstabRT}: recomputed 0.96, stored 0.96 (tolerance 0.005)
- PASS: \res{XflipAllRT}: recomputed 2.1, stored 2.1 (tolerance 0.05)
- PASS: \res{XphRT}: recomputed 35.7, stored 35.7 (tolerance 0.05)
- PASS: \res{XaccCM}: recomputed 95.6, stored 95.6 (tolerance 0.05)
- PASS: \res{XrecCM}: recomputed 95.5, stored 95.5 (tolerance 0.05)
- PASS: \res{XrecFlipCM}: recomputed 2.0, stored 2.0 (tolerance 0.05)
- PASS: \res{XstabCM}: recomputed 0.95, stored 0.95 (tolerance 0.005)
- PASS: \res{XflipAllCM}: recomputed 2.0, stored 2.0 (tolerance 0.05)
- PASS: \res{XphCM}: recomputed 38.6, stored 38.6 (tolerance 0.05)

## Result: all checks passed
(22.5 minutes on CPU)
