# Model Card — Brain Hemorrhage AI (Stage 1 + Stage 2)

Based on Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019).

| Field | Value |
|---|---|
| **System / Version** | `ich_ai` v0.2.0 (Stage-1 Detection/Classification/Localization + Stage-2 Radiological Severity) |
| **Date** | 2026-12-24 |
| **Stage-1 Base Backbone** | [`ianpan/ct-head-hemorrhage-detection`](https://huggingface.co/ianpan/ct-head-hemorrhage-detection) (MIT License, 161 MB): 9-ch 2.5D MaxViT-Tiny + 2-layer BiGRU + 5-fold DeepLabV3+ |
| **Stage-1 Extension** | Fine-tunable BiGRU sequence head (`scripts/finetune_stage1.py`) + per-class temperature scaling & Youden thresholds (`calibration.json`) + uncertainty band |
| **Stage-2 Severity** | `RadiologicalSeverityAssessor` (physical 3D volume mL from spacing + slice extent + IVH + multi-compartment + SAH/EDH alerts) + trainable `SeveritySequenceHead` (volume mL + tier + Mass Effect + Midline Shift) |
| **Inputs** | Non-contrast axial head CT in Hounsfield Units: DICOM series (folder / `.zip` / multi-`.dcm`) or 3D NIfTI (`.nii` / `.nii.gz`) |
| **Outputs** | Verdict (`DETECTED` / `NOT DETECTED` / `UNCERTAIN — NEEDS REVIEW`), 5 subtype scores + `any`, per-slice localization heatmaps, Stage-2 Radiological Severity (`NONE` / `MILD` / `MODERATE` / `SEVERE / CRITICAL`) |
| **Upstream Held-out RSNA Performance** | 1,450 studies (989 patients): Series AUROC `0.980` (`any`), macro `0.963` (`EDH 0.926`, `IPH 0.969`, `IVH 0.987`, `SAH 0.954`, `SDH 0.960`) — *upstream benchmark; not external validation* |
| **Fine-tuned & External Metrics** | *Populated automatically in `reports/metrics/` after running Notebooks 02 & 03 on Colab GPU* |
| **Intended Use** | Research, education, and technical demonstration only |
| **Out-of-Scope Use** | Any clinical diagnosis, triage, exclusion, or patient care |
| **Data Governance** | Zero medical images or presigned URLs stored in Git; S3 accessed selectively via HTTP Range requests |
| **Code License** | MIT License (`LICENSE`); underlying medical datasets retain their original non-commercial/restricted licenses |
