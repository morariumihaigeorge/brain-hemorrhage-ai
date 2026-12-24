# Brain Hemorrhage AI

An end-to-end, reproducible medical AI system that analyses non-contrast **brain CT examinations** (DICOM series or NIfTI) in **two stages**:

1. **Stage 1 — Detection, 5-Subtype Classification & Localization:**
   - Determines whether acute intracranial hemorrhage (ICH) is present (`DETECTED`, `NOT DETECTED`, or `UNCERTAIN — NEEDS REVIEW`).
   - Independently classifies all 5 hemorrhage subtypes: **Epidural (EDH)**, **Intraparenchymal (IPH)**, **Intraventricular (IVH)**, **Subarachnoid (SAH)**, and **Subdural (SDH)**, plus **Multiple Hemorrhage Types**.
   - Highlights the suspected hemorrhage region on every CT slice using a 5-fold DeepLabV3+ localization ensemble.
2. **Stage 2 — Radiological Severity Classification:**
   - Whenever hemorrhage is detected, classifies CT radiological severity (`MILD`, `MODERATE`, `SEVERE / CRITICAL`) using real measurable CT biomarkers:
     - **Estimated hemorrhage volume (mL / cm³)** computed from 3D localization/segmentation masks × physical CT millimeter spacing (aligned with the clinical Hemphill ICH Score ≥ 30 mL cutoff).
     - **Affected slice extent**, **intraventricular extension (IVH)**, and **multi-compartment involvement**.
     - Optional fine-tuned neural **Stage-2 Severity Head** (`SeveritySequenceHead`) for calibrated volume regression + **Mass Effect & Midline Shift** detection (trained on MIRA / PhysioNet / CQ500).
     - Built-in clinical safety alerts (e.g., even small-volume SAH or EDH can be acutely life-threatening).

> [!CAUTION]
> **Research and educational use only.** This software is NOT a medical device, has NOT undergone clinical validation, and must NEVER be used for diagnosis, triage, or patient management.

---

## Architecture & Pretrained Base Model

- **Base Stage-1 Backbone:** [`ianpan/ct-head-hemorrhage-detection`](https://huggingface.co/ianpan/ct-head-hemorrhage-detection) (**MIT License**, 161 MB total):
  - 9-channel 2.5D `MaxViT-Tiny` slice encoder (3 adjacent slices × Brain `40/80`, Subdural `80/200`, Bone `600/2800` windows at `512×512`).
  - 2-layer Bidirectional GRU sequence head with class-specific attention (fine-tunable via `scripts/finetune_stage1.py`).
  - 5-fold DeepLabV3+ localization decoders sharing the frozen encoder.
- **Zero-181-GB-Download Cloud Data Access:** `ich_ai.data.s3_remote_zip.RemoteS3Zip` reads only the 124.7 MB ZIP64 index of the 194.67 GB RSNA S3 archive over HTTP Range requests and selectively downloads only requested studies — keeping your personal computer and Colab disk lightweight.
- **Web Application:** `app/app.py` (Gradio) — accepts DICOM series (`.zip` or multiple `.dcm`) and NIfTI (`.nii` / `.nii.gz`), shows Stage 1 + Stage 2 results, interactive CT windowing + highlight overlays, per-slice probability timeline, and downloadable JSON reports. Ready for **free permanent internet hosting on Hugging Face Spaces** (`Dockerfile` + `app/README_HF_SPACE.md`).

---

## Repository Layout

```
brain-hemorrhage-ai/
├── app/
│   ├── app.py                   # Gradio web app (DICOM series + NIfTI -> Stage 1 + Stage 2)
│   └── README_HF_SPACE.md       # Free permanent web hosting guide (Hugging Face Spaces)
├── configs/
│   ├── classification.yaml      # Stage-1 fine-tuning & calibration config
│   ├── severity.yaml            # Stage-2 radiological severity config
│   └── segmentation.yaml        # Standalone segmentation config
├── documentation/
│   ├── datasets.md              # Verified audit of RSNA, MIRA, PhysioNet, HemSeg-500, CQ500
│   ├── architecture.md          # Stage 1 + Stage 2 architecture & cs281 audit rationale
│   ├── methodology.md           # Leakage controls, metrics, CLAIM checklist
│   ├── limitations.md           # Honest limitations & clinical caveats
│   ├── model_card.md            # Model card template
│   ├── literature.md            # Verified bibliography
│   ├── roadmap.md               # Development phases & preservation plan
│   └── progress_log.md          # Dated engineering & validation log
├── notebooks/
│   ├── 01_s3_subset_and_exploration.ipynb
│   ├── 02_finetune_stage1_and_calibrate.ipynb
│   ├── 03_train_severity_and_external_val.ipynb
│   └── 04_launch_or_deploy_app.ipynb
├── scripts/
│   ├── prepare_s3_subset.py     # Selective S3 RSNA extraction & feature caching
│   ├── finetune_stage1.py       # Fine-tune Stage-1 BiGRU + temperature calibration
│   └── predict.py               # End-to-end CLI inference on DICOM/NIfTI
├── src/ich_ai/                  # Installable Python package (Colab-independent)
│   ├── data/                    # RemoteS3Zip + RSNA CSV parser + leakage-free patient splits
│   ├── preprocessing/           # Unified DICOM/ZIP/NIfTI loader, HU windows, overlays
│   ├── models/                  # Stage1Detector + Stage2 RadiologicalSeverityAssessor & Neural Head
│   ├── training/                # Stage-1 fine-tuning, temperature scaling, Stage-2 training
│   ├── evaluation/              # ROC/PR-AUC, bootstrap CIs, ECE, Dice/IoU/HD95, QWK, plots
│   └── inference/               # Unified ICHAnalysisPipeline
├── tests/                       # Automated unit & integration tests (pytest)
├── Dockerfile                   # Reproducible container (local & Hugging Face Docker Spaces)
├── CITATION.cff                 # Archival citation metadata (Zenodo-ready)
├── LICENSE                      # MIT License (code only; datasets retain original terms)
├── pyproject.toml
├── requirements.txt
└── environment.yml
```

## Quick Start

### 1. Run the Web App locally (or in Docker)
```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
pip install -r requirements.txt
pip install --no-deps -e .
python app/app.py
```

### 2. Run End-to-End Inference via CLI
```bash
python scripts/predict.py --input /path/to/dicom_series_or_nifti --out report.json
```

### 3. Fine-Tune & Calibrate on Google Colab (Free GPU, No 181 GB Download)
Open the notebooks in `notebooks/` in order (`01` → `04`). Store your private RSNA MIRA S3 link in **Colab Secrets** under `RSNA_S3_URL` — never commit URLs, keys, or medical images to Git.

### 4. Run Automated Tests
```bash
pytest -v
```
