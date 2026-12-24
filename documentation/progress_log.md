# Progress Log

One entry per working session. Never delete entries; correct them with a new dated entry.

## 2026-12-23 — Phase 0: planning and dataset audit
- Audited the 5 requested datasets at their primary sources (see `datasets.md`).
- Key findings:
  - MIRA dataset 11 (359 exams) and HemSeg-500 (525 scans) are derived from RSNA 2019 (not independent).
  - CQ500 original website is offline; dataset available on Academic Torrents (28.66 GB, CC BY-NC-SA 4.0).
  - PhysioNet CT-ICH requires a signed DUA (restricted access).
  - Seg-CQ500 (Zenodo, CC BY 4.0, 2.5 GB) adds 51 external segmentation masks.
- Created repository skeleton, configs, documentation; initial smoke tests passed (2/2).

## 2026-12-24 — v0.2.0: Full Stage 1 + Stage 2 Severity System, Selective S3 Access & Web App
- **Repo audit (`philippemnoel/cs281-rsna-hemorrhage-project`):** inspected all 5 notebooks; confirmed no pretrained weights, binary-only (`any`), outdated 2019 TensorFlow 1.x/Keras Windows code, buggy PNG windowing, and no license. Adopted MIT-licensed [`ianpan/ct-head-hemorrhage-detection`](https://huggingface.co/ianpan/ct-head-hemorrhage-detection) (161 MB, 2.5D MaxViT-Tiny + 2-layer BiGRU + 5-fold DeepLabV3+) as the Stage-1 base model.
- **Selective S3 ZIP64 reader (`ich_ai.data.s3_remote_zip.RemoteS3Zip`):** verified live on the RSNA MIRA presigned S3 link (HTTP 206 `Accept-Ranges: bytes`). Fetched ONLY the 124.7 MB ZIP64 index (~18 s) instead of downloading the 194.67 GB (181.3 GiB) archive.
- **Exact verified RSNA `stage_2_train.csv` statistics:** 752,803 unique labeled slices; 107,933 positive (14.34%); 32,074 multi-subtype slices (29.7% of positives); EDH 3,145 (0.42%), IVH 26,205 (3.48%), SAH 35,675 (4.74%), IPH 36,118 (4.80%), SDH 47,166 (6.27%).
- **Implemented complete package (`src/ich_ai/`):**
  - `data/s3_remote_zip.py` + `data/splits.py` (strict zero-leakage patient-level splits)
  - `preprocessing/ct_io.py` (DICOM series / ZIP / single DICOM / NIfTI, HU conversion, physical spacing, windowing, overlays, zip-slip protection)
  - `models/stage1_detector.py` (2.5D MaxViT + BiGRU + 5-fold DeepLabV3+, fine-tuned checkpoint loading, temperature calibration, uncertainty band)
  - `models/stage2_severity.py` (`RadiologicalSeverityAssessor` + trainable `SeveritySequenceHead` for volume mL, volumetric tier, Mass Effect & Midline Shift)
  - `training/finetune_sequence.py`, `training/calibrate.py`, `training/train_severity.py`
  - `evaluation/metrics.py` (ROC/PR-AUC, Sensitivity, Specificity, F1, bootstrap CIs, ECE, Dice/IoU/HD95, severity QWK)
  - `inference/pipeline.py`, CLI scripts (`scripts/`), Gradio web app (`app/app.py`), `Dockerfile`, `LICENSE` (MIT), `CITATION.cff`, and 4 Google Colab notebooks (`notebooks/01`–`04`).
- **Verification:**
  - Automated unit + Gradio smoke tests: **12/12 passed** (`pytest -v`).
  - Live integration test on 4 complete real RSNA brain CT studies selectively pulled from S3 (~26 s/study on 4-core CPU; **note: integration check only, not an unbiased evaluation benchmark**):
    - `ID_01c99e86` (GT: IPH, 4 pos slices) → Stage 1: DETECTED (IPH 98.3%), Stage 2: MILD (est. 3.72 mL, 4/32 slices)
    - `ID_025e07b6` (GT: IPH, 5 pos slices) → Stage 1: DETECTED (IPH 99.1%), Stage 2: MODERATE (est. 10.79 mL, 6/32 slices)
    - `ID_03b098dd` (GT: IPH, 8 pos slices) → Stage 1: DETECTED (IPH 99.6%), Stage 2: MODERATE (est. 28.11 mL, 8/32 slices)
    - `ID_018a0378` (GT: IPH, 10 pos slices) → Stage 1: DETECTED (IPH 99.7%), Stage 2: SEVERE / CRITICAL (est. 45.23 mL, 10/32 slices)
  - End-to-end Stage-1 fine-tuning + calibration save/reload round-trip verified (`sequence_finetuned.safetensors` + `calibration.json`).
  - Gradio web app callback verified end-to-end on a real RSNA DICOM series `.zip` upload.
  - Security audit: zero medical images, zero model weights, and zero signed URLs in Git.
