# Physically Constrained Stain and Scanner Augmentation for Domain Generalisation in Computational Pathology: Nature-Inspired Search versus Uniform Sampling

Code, notebooks and run records for the paper of the same title by Omar Zayed, Ahmed Moatasem and Rana Abdelfattah (School of Computational Science and Artificial Intelligence, Zewail City of Science, Technology and Innovation). The paper and its supplement will be added here once it is submitted.

A tumour classifier trained on some hospitals loses accuracy at a new one. We augment each training patch with 13 bounded physical transformations of stain, tone, scanner optics and acquisition (a 13-gene "genome"), compare ten nature-inspired search algorithms with uniform sampling of the same genome, and explain the resulting models. Benchmark: Camelyon17-WILDS, official protocol, DenseNet-121 from scratch.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | `esm_core.py` (data, genome, search algorithms, training), the analysis scripts, `xai.py` (explainability), `verify_xai.py` (independent check of the explanations), Kaggle and Colab worker notebooks |
| `notebooks/` | Eight executed notebooks that walk through the method and reproduce every table and figure from the saved results |
| `results/` | Raw records of all 382 training runs, generated tables and figures, the external PatchCamelyon results, the explainability results and the two pre-registrations |

## Where each part of the method lives

| Part | Notebook(s) | Code in `code/` |
|---|---|---|
| Data preprocessing | `01_dataset_and_preprocessing` | `esm_core.py` (`prepare`, `load_split`, `load_loho`, `load_fold`, `norm`), `kaggle/esm-prepare` |
| Baseline model | `04_model_training_and_integration` (ERM: DenseNet-121, no augmentation), `02_stain_genome_augmentation` (published stain jitter baselines) | `esm_core.py` (`make_model`, `ArmNone`, `stain_jitter_gao`, `hed_tellez`) |
| NIC algorithm | `03_nic_search_algorithms` (CMA-MAE, MAP-Elites, CMA-ES, GA, DE, PSO, ABC, ACO, GWO, random sampling), `02_stain_genome_augmentation` (the 13-gene genome they optimise) | `esm_core.py` (`decode`, `apply_genome`, `Evaluator`, `ArmRibs`, `ArmMealpy`, `ArmRandom`, `make_arm`) |
| NIC-AI integration | `04_model_training_and_integration` (the search runs inside the training loop) | `esm_core.py` (`run_one`, `make_views`, `probe_batch`) |
| Training | `04_model_training_and_integration`, `05_experiment_runner` (run lists, distributed queue) | `esm_core.py` (`run_one`, `recompute_bn`, `queue_worker`), `kaggle/esm-train`, `colab/` |
| Testing | `04_model_training_and_integration` (end-to-end test runs, read-outs on the unseen hospital), `05_experiment_runner` (self-test), `07_figures_paper_assets_and_external_test` (external PatchCamelyon test) | `esm_core.py` (`readout`, `predict`, `selftest`, `test_baselines`, `--smoke`), `pcam_eval.py` |
| Evaluation | `06_results_and_analysis` (all tables, statistics, pre-registered tests, error analysis) | `merge_results.py`, `analysis.py`, `analysis_w3.py` |
| Visualisation | `06_results_and_analysis`, `07_figures_paper_assets_and_external_test` | `figures_phase2.py`, `paper_assets.py` |
| Explainability | `08_explainability_xai` (Grad-CAM, Integrated Gradients, gene counterfactuals, recolouring, probes, t-SNE) | `xai.py`, `paper_assets.py` (the `xai` functions), `verify_xai.py` (independent check) |

Code cells in notebooks 01 to 05 are verbatim copies of `code/esm_core.py`, and the method cells of notebook 08 are
verbatim copies of `code/xai.py`, shown one part at a time. Notebooks 06 and 07 run the scripts in `code/` on the
files in `results/`.

## Running

```
pip install -r requirements.txt
cd notebooks
jupyter notebook
```

All eight notebooks run on a CPU in about five minutes in total. They use the synthetic test data, the six example
patches in `results/external/pcam/demo_patches.npz` and the saved results. Notebook 08 needs no model weights: it
recomputes the explainability tables from `results/xai/`. Two of its three figures need the saved maps
(`xai_maps.npz`, about 60 MB, not included), so they are shown from the paper's figure files in
`results/xai/figures/`.

The full training runs need the prepared Camelyon17-WILDS data (about 10 GB) and a GPU. They were run on Kaggle T4
GPUs as described in `notebooks/05_experiment_runner.ipynb`. One run, and the explainability
analysis of the 12 round-two models (about 90 minutes on a CPU), are reproduced with:

```
python code/esm_core.py --prepare --out DATA_DIR --full
python code/esm_core.py --runs W2-random13-s10 --data DATA_DIR --out OUT
python code/xai.py --run --data DATA_DIR
python code/xai.py --genes --data DATA_DIR
```

Model weights (one file per run) are not included because of their size; `xai.py` reads the averaged weights from
`results/external/pcam/weights/`.

## Main result (hospital 2, official WILDS recipe, averaged weights, 10 seeds)

| Method | Accuracy (%) |
|---|---|
| ERM baseline (no augmentation, 5 seeds) | 71.02 |
| Published stain jitter (Gao et al.) | 91.98 |
| CMA-MAE search of the genome | 95.18 ± 0.25 |
| Sampled genome (uniform sampling) | 95.21 ± 0.20 |

The genome raises accuracy on the unseen hospital by about 24 points over the baseline and 3.2 points over
published stain jitter. Searching the genome with a nature-inspired algorithm gives the same accuracy as sampling it
at random.

Explainability (notebook 08; 3 seeds per method, 1,000 patches of hospital 2; exploratory, not pre-registered):
recolouring the test patches to the colours of the training hospitals lifts ERM from 69.7% to
91.3% and flips 30.1% of its decisions, against 2.3% for the sampled genome.

## Sources

Code adapted from official libraries and documentation: WILDS, torchvision, scikit-image (colour deconvolution,
colour spaces), kornia, pyribs, mealpy, PyTorch SWA utilities, Captum (Grad-CAM, Integrated Gradients) and
scikit-learn (probes, t-SNE). Each source is cited in the header of `code/esm_core.py` and `code/xai.py`. Custom
glue code is marked `# GLUE`.
