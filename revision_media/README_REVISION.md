# Medical Image Analysis revision: how to run

Everything runs from the project folder that holds `cardiac_mri_segmentation.ipynb`
(for you: `E:\Foundation Model`), in PowerShell, on one GPU. Each step is resumable.
Read `PROTOCOL_v3.md` first. It fixes what is tested before you see any new number.

## 0. One-time setup

```powershell
cd "E:\Foundation Model"
pip install -r revision_media\requirements_revision.txt
# MedSAM2 (frozen second foundation model)
git clone https://github.com/bowang-lab/MedSAM2
$env:SAM2_BUILD_CUDA = "0"; pip install -e .\MedSAM2
# download MedSAM2_latest.pt from https://huggingface.co/wanglab/MedSAM2 into checkpoints\
# nnU-Net folders (set these in every new PowerShell window, or in your profile)
$env:nnUNet_raw          = "E:\Foundation Model\nnunet\nnUNet_raw"
$env:nnUNet_preprocessed = "E:\Foundation Model\nnunet\nnUNet_preprocessed"
$env:nnUNet_results      = "E:\Foundation Model\nnunet\nnUNet_results"
python -m pytest revision_media\tests -q          # 4 geometry tests, no GPU needed
python revision_media\tests\smoke_pipeline.py     # whole pipeline on synthetic data, mocked models
```

Before running anything new, do the gates in PROTOCOL_v3.md section 4. Then commit
`PROTOCOL_v3.md` and this folder to GitHub.

## 1. Use one set of U-Nets for everything

If the original 15 Colab checkpoints are still in `outputs\cv_v2_final\cv`, use them. Otherwise
use the retrained local set in `outputs\cv`. Pass that folder as `--cv-dir` to every script below, so
every table in the revised paper comes from the same 15 models.

## 2. nnU-Net baseline on the paper's folds

```powershell
python revision_media\nnunet_prepare.py acdc
nnUNetv2_plan_and_preprocess -d 201 -c 2d --verify_dataset_integrity
python revision_media\nnunet_prepare.py splits --cv-dir outputs\cv
0..4 | ForEach-Object { nnUNetv2_train 201 2d $_ -tr nnUNetTrainer_250epochs }
```

Each fold writes its held-out predictions (final checkpoint) to `fold_k\validation`. Check the
time per epoch in the first log. 250 epochs x 5 folds is the long step, so start it first.

## 3. ACDC: GAPD with MedSAM and MedSAM2, prompted by GT, U-Net and nnU-Net

```powershell
# pilot: 3 patients, MedSAM only, to check speed and outputs
python revision_media\run_acdc_prompting.py --cv-dir outputs\cv --backends medsam --sources oracle,unet --limit 3
# full run
python revision_media\run_acdc_prompting.py --cv-dir outputs\cv --backends medsam,medsam2 `
    --medsam2-ckpt checkpoints\MedSAM2_latest.pt `
    --nnunet-dir "$env:nnUNet_results\Dataset201_ACDC100\nnUNetTrainer_250epochs__nnUNetPlans__2d"
```

Outputs go to `outputs\revision_media\acdc\`:
- `acdc_summary.csv`: every method x source x strategy, Dice/IoU/HD95 with CIs
- `margin_selection.json`: m_epi per held-out fold and the frozen `m_all`
- `acdc_patient_seedavg.csv`

Delete the pilot's `patients\*.json` before the full run, or keep the same arguments (the files
record their configuration and are only reused when it matches).

## 4. M&Ms external test

Only start this after `margin_selection.json` exists and PROTOCOL_v3.md is committed.

```powershell
python revision_media\mnms_prepare.py --mnms-dir "E:\data\MnM\OpenDataset" `
    --info-csv "E:\data\MnM\OpenDataset\211230_M&Ms_Dataset_information_diagnosis_opendataset.csv"
# look at outputs\revision_media\mnms\mnms_qc_montage.png and the orientation cosine it printed
0..4 | ForEach-Object { nnUNetv2_predict -i outputs\revision_media\mnms\nnunet_imagesTs `
    -o "outputs\revision_media\mnms\nnunet_pred\fold_$_" -d 201 -c 2d -f $_ -tr nnUNetTrainer_250epochs }
python revision_media\run_mnms_external.py --cv-dir outputs\cv --backends medsam,medsam2 `
    --medsam2-ckpt checkpoints\MedSAM2_latest.pt --nnunet-mnms-dir outputs\revision_media\mnms\nnunet_pred
```

## 5. Statistics and tables for the paper

```powershell
python revision_media\stats_v3.py
```

This writes `outputs\revision_media\stats\confirmatory_v3.csv` (the 18 pre-specified tests) and
`main_table_acdc.csv` / `main_table_mnms.csv` (the main comparison tables). Send these files back
and the manuscript placeholders (`\tbd{...}`) can be filled in.

## 6. Optional: confirm the ACDC download

```powershell
python revision_media\acdc_verify_official.py --mirror data\raw\database --official "E:\data\ACDC_official\database"
```

## Files

| File | What it does |
|---|---|
| `gapd.py` | GAPD prompts and composition, plus the paper's arg-max and the hierarchy ablation (pure NumPy) |
| `backends.py` | Frozen MedSAM / MedSAM2 behind one interface; identical boxes for both |
| `sources.py` | Prompt sources: the paper's U-Nets, nnU-Net predictions |
| `run_acdc_prompting.py` | ACDC experiment and nested margin selection |
| `nnunet_prepare.py` | nnU-Net dataset and `splits_final.json` from the paper's `folds.json` |
| `mnms_prepare.py` | M&Ms extraction, label remap with a geometric check, orientation QC, cache |
| `run_mnms_external.py` | External test of every method with the frozen margin |
| `stats_v3.py`, `stats_core.py` | Confirmatory tests (the paper's bootstrap + Holm, copied verbatim) |
| `acdc_verify_official.py` | Mirror-vs-official ACDC comparison |
| `tests/` | Geometry unit tests and an end-to-end smoke test with mocked models |
