# Can a Frozen Medical Foundation Model Replace a Task-Specific U-Net?

**A Controlled Evaluation of MedSAM for Cardiac MRI Segmentation**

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
| `cardiac_mri_segmentation.ipynb` | Full pipeline. Sections 1-12 implement the locked confirmatory protocol; Section 13 is exploratory post-hoc analysis; Section 14 produces the journal image-level analyses. |
| `scripts/journal_image_analyses.py` | The Section 14 code as a standalone file (identical to the notebook cell). |
| `scripts/section15_merge_ablation.py` | Section 15: merge (overlap-resolution) ablation - per-structure Dice before vs after the masks are merged. |
| `scripts/run_merge_ablation_local.py` | Runs Section 15 for the oracle box only (no U-Nets needed), outside Colab/Jupyter. |
| `scripts/run_cascade_merge_local.py` | Trains the 15 fold x seed U-Nets with the notebook's own code (resumable), then runs Section 15 for the oracle and the cascade. |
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
15. Merge ablation, post hoc (standalone scripts in `scripts/`; see below)

## Section 14: journal image-level analyses

Run Section 14 after Sections 1-13 have completed the full run. It reuses the cached slices, cached MedSAM embeddings, the 15 trained checkpoints and the exact box constructions of the main pipeline, so its numbers are consistent with the paper's tables. It is descriptive and does not change any confirmatory result.

| Output (in `outputs/cv_v2_final/`) | Content |
|---|---|
| `figures_journal/fig_qualitative_all_methods.png` | Input, ground truth, U-Net, cascade, oracle-box and perturbed-box predictions at basal, mid and apical slices, ED and ES, for the predeclared typical patient (mean cascade Dice closest to the cohort median), with per-panel Dice. |
| `figures_journal/fig_per_patient_distributions.png` | Per-patient Dice and HD95 distributions (violin + box + points) for all four methods and three structures. |
| `figures_journal/fig_slice_position.png` | Slice Dice by position (basal / mid / apical; apex identified from the ground-truth LV area), patient-averaged with 95% bootstrap CIs. |
| `tables/slice_level_dice.csv`, `tables/slice_position_summary.csv` | Slice-level values and the position summary behind the figure. |

To use the figures in the manuscript, upload the three PNG files to the Overleaf project's `figures/` folder; the manuscript includes them automatically when the files are present.

## Section 15: merge ablation (post hoc, exploratory)

MedSAM is prompted once per structure, and the three probability maps are merged into one label map by giving each pixel to the structure with the highest probability (>= 0.5). Section 15 tests whether this merging step, rather than box geometry, explains MedSAM's results. For every slice it keeps each structure's own thresholded mask ("before merging") alongside the merged label map used in the paper ("after merging"), and scores both with the paper's patient-level volume Dice. It also records where ground-truth myocardium pixels end up, how much of the myocardium mask lies inside the ground-truth LV cavity, and LV volumes before and after merging. It does not change any confirmatory result.

The scripts run Sections 1-8 of the notebook (definitions, data checks, folds, cache) in one Python process, then Section 15, so no Colab or Jupyter is needed. Put the ACDC data in `data/raw/` (or a `database/` folder in the project root) and run from the repository root:

```bash
python scripts/run_merge_ablation_local.py --oracle-only   # oracle box only, about 10 min with a GPU
python scripts/run_cascade_merge_local.py                  # trains 15 U-Nets, then oracle + cascade
```

`run_cascade_merge_local.py` trains each U-Net with the notebook's `train_unet_fold_seed` (same folds, seeds, configuration and 60 epochs), saves it to `outputs/cv/fold_XX/seed_Y/`, and skips finished ones, so it can be stopped and restarted. On an NVIDIA RTX 5060 Ti each U-Net took about 6.4 min (about 95 min for all 15), and Section 15 took a few minutes. It ends with a check against the paper's main Dice table; in our run the retrained U-Nets matched the original U-Net and cascade Dice within 0.007 on every structure, and the oracle values were reproduced exactly. Everything printed is also saved to `outputs/cascade_merge_run_<date>.log`.

Outputs (in `outputs/tables/` and `outputs/figures_journal/`; the cascade run adds the suffix `_with_cascade`):

| File | Content |
|---|---|
| `merge_ablation_summary*.csv` | Dice before and after merging, the difference, and 95% bootstrap CIs, per condition and structure |
| `merge_pixel_accounting*.csv` | Where ground-truth myocardium pixels go after merging; share of the myocardium mask inside the LV cavity; LV pixels lost |
| `merge_lv_volumes*.csv` | LV EDV/ESV before and after merging, with bias against ground truth |
| `merge_ablation_patient*.csv` | Per-patient values behind the summary |
| `merge_reproduction_check_with_cascade.csv`, `merge_unet_dice_with_cascade.csv` | Comparison of the retrained run with the paper |
| `fig_merge_ablation*.png` | Bar chart of Dice before vs after merging |

Main result (patient-level Dice, n = 100):

| Condition | Structure | Before merging | After merging (paper) |
|---|---|---|---|
| Oracle box | RV | 0.936 | 0.936 |
| Oracle box | MYO | 0.382 | 0.486 |
| Oracle box | LV | 0.952 | 0.845 |
| Cascade | RV | 0.859 | 0.861 |
| Cascade | MYO | 0.367 | 0.467 |
| Cascade | LV | 0.921 | 0.824 |

Merging does not cause the myocardium failure: the myocardium box gives a filled disc (62-65% of its pixels inside the LV cavity) that never covers about half of the ring, and merging slightly improves myocardium Dice. Merging does cause MedSAM's LV shortfall and its LV volume bias (EDV bias within 1 mL before merging, about -40 mL after).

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
