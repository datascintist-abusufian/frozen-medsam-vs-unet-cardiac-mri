# Frozen MedSAM Does Not Replace a Task-Specific U-Net for Cardiac MRI Segmentation

**A Controlled Evaluation on ACDC**

Md Abu Sufian, Mingbo Niu

This repository contains the complete implementation for the paper. It compares a task-specific 2D U-Net with the medical foundation model [MedSAM](https://github.com/bowang-lab/MedSAM), used as released (no ACDC-specific fine-tuning), for segmenting the left ventricle (LV), right ventricle (RV) and myocardium (MYO) on the ACDC cine cardiac MRI dataset.

## Pipeline overview

![Pipeline block diagram: real ACDC input slice, U-Net prediction, U-Net-to-MedSAM cascade prediction and error map, oracle and perturbed box prompts, and myocardium Dice versus box margin](pipeline_block_diagram.png)

The diagram uses real ACDC slices and real model outputs from the study (example case: patient003, end-diastole).

- **A. Task-specific U-Net.** The cine MRI slice goes into a 2D U-Net trained on ACDC, which reaches cohort Dice of 0.924 (LV), 0.862 (MYO) and 0.853 (RV).
- **B. Automatic cascade (RQ2).** The U-Net's predicted mask is turned into a box prompt for frozen MedSAM. MedSAM keeps the RV and LV but largely misses the thin myocardial ring (error map); cohort myocardium Dice falls from 0.862 to 0.463.
- **C. Box-precision test (RQ3).** MedSAM is prompted with the ground-truth (oracle) box or a loosened (perturbed) box. Myocardium Dice rises from 0.250 at a 0 px margin to 0.689 at 20 px, so a tight box around a ring is a key failure factor.

## Study design

- **Data:** the 100 officially labelled ACDC patients (001-100), end-diastole and end-systole.
- **Protocol:** 5-fold patient-level cross-validation, stratified by diagnostic group (4 patients per group per fold); 3 training seeds per fold (42, 123, 2026), giving 15 U-Nets; fixed 60 epochs, final-epoch checkpoint; protocol constants hashed into a configuration fingerprint and checkpoints SHA-256 checksummed.
- **MedSAM prompt conditions:**
  - *Oracle:* box from the ground-truth mask (privileged reference)
  - *Cascade:* box from the U-Net's own prediction (fully automatic U-Net-to-MedSAM pipeline)
  - *Perturbed:* oracle box loosened by 0-20 px per edge (10 draws per patient)
- **Evaluation:** patient-level Dice, IoU and HD95; 95% patient-level bootstrap CIs; null-centred bootstrap p-values with Holm-Bonferroni correction for the 9 confirmatory tests; calibration (ECE, Brier), clinical measures (EDV, ESV, EF, myocardial mass) with Bland-Altman agreement, margin and translation sweeps, and prompt-failure accounting.

## Repository contents

| File | Description |
|---|---|
| `cardiac_mri_segmentation.ipynb` | Full pipeline. Sections 1-12 implement the locked confirmatory protocol; Section 13 is exploratory post-hoc analysis; Section 14 produces the journal image-level analyses; Section 15 produces the remaining manuscript figures and tables. |
| `scripts/journal_image_analyses.py` | The Section 14 code as a standalone file (identical to the notebook cell). |
| `scripts/manuscript_figures.py` | The Section 15 code as a standalone file (identical to the notebook cell). |
| `splits/acdc_5fold_seed4200.json` | The patient-level 5-fold split (fold seed 4200, 4 patients per diagnostic group per fold). Section 15 asserts it equals the run's `folds.json`. |
| `tests/test_section15_smoke.py` | Smoke test that runs Section 15 end to end on synthetic data, without ACDC or a GPU. |
| `pipeline_block_diagram.png` | Pipeline overview with real inputs and outputs (shown above). |
| `requirements.txt` | Python dependencies. |
| `LICENSE` | MIT licence. |

Notebook sections:

1. Environment and reproducibility configuration
2. Dataset acquisition and integrity checking
3. Data loading and header audit
4. Stratified 5-fold patient-level split
5. Preprocessing and cache construction
6. MedSAM loading, metric definitions and calibration sampling
7. U-Net dataset, architecture, training loop and fold-seed management
8. Box-prompt conditions and full-volume inference
9. Main fold x seed training-and-evaluation loop
10. Translation sweep, bootstrap confidence intervals and summary tables
11. Confirmatory statistics, calibration aggregation and clinical translation
12. Prompt-failure accounting, result figures and run metadata
13. Exploratory post-hoc analysis
14. Journal image-level analyses (see below)
15. Manuscript figures and tables (see below)

## Section 14: journal image-level analyses

Run Section 14 after Sections 1-13 have completed the full run. It reuses the cached slices, cached MedSAM embeddings, the 15 trained checkpoints and the exact box constructions of the main pipeline, so its numbers are consistent with the paper's tables. It is descriptive and does not change any confirmatory result.

| Output (in `outputs/cv_v2_final/`) | Content |
|---|---|
| `figures_journal/fig_qualitative_all_methods.png` | Input, ground truth, U-Net, cascade, oracle-box and perturbed-box predictions at basal, mid and apical slices, ED and ES, for the predeclared typical patient (mean cascade Dice closest to the cohort median), with per-panel Dice. |
| `figures_journal/fig_per_patient_distributions.png` | Per-patient Dice and HD95 distributions (violin + box + points) for all four methods and three structures. |
| `figures_journal/fig_slice_position.png` | Slice Dice by position (basal / mid / apical; apex identified from the ground-truth LV area), patient-averaged with 95% bootstrap CIs. |
| `tables/slice_level_dice.csv`, `tables/slice_position_summary.csv` | Slice-level values and the position summary behind the figure. |

To use the figures in the manuscript, upload the three PNG files to the Overleaf project's `figures/` folder; the manuscript includes them automatically when the files are present.

## Section 15: manuscript figures and tables

Run Section 15 after Section 14, in the same session. It renders the manuscript items that earlier sections do not produce, from the run's cached slices, checkpoints and tables, so no number in these figures is typed in by hand. Like Section 14 it is descriptive and does not change any confirmatory result.

| Output (in `outputs/cv_v2_final/`) | Manuscript item |
|---|---|
| `figures_manuscript/fig1_pipeline_block_diagram.png` | Figure 1, pipeline overview (patient003, ED, mid slice, its test fold, seed 42) |
| `figures_manuscript/fig3_8_box_construction.png` | Figure 3.8, oracle / cascade / perturbed box construction (patient001, ED) |
| `figures_manuscript/fig_dice_heatmaps.png`, `tables/heatmap_by_group.csv`, `tables/heatmap_by_phase.csv` | Dice heatmaps by diagnostic group and by cardiac phase |
| `figures_manuscript/fig_forest_confirmatory.png`, `tables/confirmatory_tests_holm_adjusted.csv` | Forest plot of the nine confirmatory tests, with Holm-adjusted p-values |
| `tables/cohort_summary.csv` | Table 3.1, cohort summary recomputed from the ACDC files |

It also checks that `splits/acdc_5fold_seed4200.json` is identical to the split the run used, and stops with an error if it is not.

To check the Section 15 code without data or a GPU:

```bash
pip install nibabel matplotlib pandas scipy pytest
python -m pytest tests/test_section15_smoke.py -q
```

The test builds a synthetic 100-patient ACDC-like cohort, takes the box, metric, seeding and slice-position functions directly from the notebook, replaces only the trained U-Net and MedSAM with deterministic stand-ins, and checks every output (including that the Holm-adjusted p-values agree with the notebook's own `holm_reject`).

## Requirements

The experiments were run on a single NVIDIA A100 (40 GB) in Google Colab with Python 3.13, PyTorch 2.11 (CUDA 12.8), NumPy 2.1 and MONAI 1.3. The first notebook cell installs the remaining packages; to set up locally instead:

```bash
pip install -r requirements.txt
```

## Data and model weights

**ACDC.** The notebook downloads ACDC from the Kaggle mirror `samdazel/automated-cardiac-diagnosis-challenge-miccai17`, which reproduces the official folder layout. You need a Kaggle API token: when running in Colab, the notebook asks you to upload `kaggle.json` and stores it in `.secrets/` (git-ignored; never commit it). Only patients 001-100 are used. ACDC is released for non-commercial research use; see the [ACDC challenge page](https://www.creatis.insa-lyon.fr/Challenge/acdc/) and cite Bernard et al. (2018), IEEE TMI.

**MedSAM.** The `medsam_vit_b.pth` checkpoint is downloaded from [Zenodo record 10689643](https://zenodo.org/records/10689643) and verified by MD5 (`3bb6db55bd0c9ca30b61248bca72f8d6`).

No data, checkpoints or outputs are stored in this repository.

## Running

Open `cardiac_mri_segmentation.ipynb` (Colab or Jupyter with a CUDA GPU) and run all cells in order. Set `PILOT_MODE = True` in Section 1 for a quick single fold/seed check; outputs then go to `outputs/pilot/`. The full run (5 folds x 3 seeds) took about 3 h 40 min on an A100 and about 7.5 GB of disk, mostly cached MedSAM embeddings.

Outputs are written to:

- `outputs/cv/`: per-fold, per-seed predictions and metrics
- `outputs/tables/`: summary and confirmatory tables
- `outputs/figures/`: result figures
- `outputs/run_metadata/`: configuration fingerprint, checkpoint checksums and environment record

## Citation

If you use this code, please cite the paper (citation details will be added on publication).

## Contact

Md Abu Sufian, m.sufian@uel.ac.uk
