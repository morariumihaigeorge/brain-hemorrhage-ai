# Methodology (draft study protocol)

Status: **draft, Phase 0**. This file is written *before* any experiment so that the analysis plan
cannot be adjusted after seeing results. Changes must be dated and justified.

## Research objective
Develop and evaluate a deep-learning system that detects acute intracranial hemorrhage and its
five subtypes on non-contrast head CT, and assess how well it generalises to data from other
institutions.

## Hypotheses
- **H1:** A 2.5D model (neighbouring slices) achieves higher mean per-subtype ROC-AUC than a 2D
  model trained on identical data, splits and budget (internal test set).
- **H2:** Performance drops on external data (CQ500, PhysioNet) compared with the internal test
  set; we quantify the drop per subtype with 95% bootstrap confidence intervals.

## Data
- Development: RSNA 2019 `stage_2_train`, split **by patient** into train / validation / internal
  test (70/15/15), stratified by `any`. Pilot: 1,000 studies; then scaled up.
- External tests: CQ500 (scan-level majority vote of 3 readers as reference), PhysioNet CT-ICH.
- Inclusion: non-contrast axial head CT with readable pixel data and position information.
- Exclusion (documented with counts): corrupt files, missing `ImagePositionPatient`, fewer than
  N slices (N fixed in Phase 1), non-head or post-operative scans if identifiable.

## Leakage controls
- Patient-level split; the split file is saved, versioned and reused by every experiment.
- RSNA-derived segmentation datasets (MIRA, HemSeg) inherit the RSNA split of their patients.
- Thresholds, calibration and model selection use the **validation** set only; the internal test
  set is evaluated once per final model; external sets are never used for tuning.

## Outcomes and metrics
- Per subtype and `any`: ROC-AUC, PR-AUC, sensitivity, specificity, precision, F1 at the chosen
  operating point, confusion matrix; 95% CIs by bootstrap over patients.
- Exam-level metrics are primary (the app works per exam); slice-level metrics are secondary.
- Calibration: reliability diagram, expected calibration error, before/after temperature scaling.
- Segmentation: Dice, IoU, sensitivity, precision, 95th-percentile Hausdorff distance (per case, then averaged).
- Error analysis: review of false negatives and false positives by subtype, slice thickness, scanner.

## Reporting
Follow the CLAIM checklist for AI in medical imaging (Mongan et al. 2020; 2024 update).
