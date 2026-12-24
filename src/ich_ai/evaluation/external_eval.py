"""External validation helpers for independent CT cohorts (CQ500, PhysioNet CT-ICH).

Evaluates a trained Stage-1 (+ optional Stage-2) pipeline on an external cohort without
any tuning, producing per-subtype ROC-AUC, PR-AUC, Sensitivity, Specificity, F1, ECE,
95% patient-level bootstrap confidence intervals, and ROC/PR curves.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ich_ai import CLASS_NAMES
from ich_ai.evaluation.metrics import (
    evaluate_multilabel_classification,
    plot_roc_and_pr_curves,
)
from ich_ai.inference.pipeline import ICHAnalysisPipeline


def run_external_evaluation(
    manifest_csv: str | Path,
    output_dir: str | Path,
    *,
    dataset_name: str = "external_cohort",
    sequence_checkpoint: str | Path | None = None,
    calibration_path: str | Path | None = None,
    n_bootstrap: int = 500,
    device: str | None = None,
) -> dict:
    """Run external validation from a CSV manifest.

    Required manifest columns:
        - `scan_path`: path to DICOM folder, `.zip`, or `.nii/.nii.gz` file
        - `patient_id`: unique patient identifier for patient-level bootstrap CIs
        - 6 binary ground-truth columns: `epidural`, `intraparenchymal`,
          `intraventricular`, `subarachnoid`, `subdural`, `any`
    """
    df = pd.read_csv(manifest_csv)
    required = {"scan_path", "patient_id", *CLASS_NAMES}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest CSV is missing required columns: {sorted(missing)}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = ICHAnalysisPipeline(
        device=device,
        sequence_checkpoint=sequence_checkpoint,
        calibration_path=calibration_path,
        load_segmentation=False,
    )

    y_true_list, y_prob_list, pat_ids, failed = [], [], [], []
    records = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Evaluating {dataset_name}"):
        scan_path = Path(str(row["scan_path"]))
        try:
            res = pipeline.analyze(scan_path, return_segmentation=False)
            probs = [res.stage1.series_probs[c] for c in CLASS_NAMES]
            y_prob_list.append(probs)
            y_true_list.append([int(row[c]) for c in CLASS_NAMES])
            pat_ids.append(str(row["patient_id"]))
            records.append(
                {
                    "patient_id": str(row["patient_id"]),
                    "scan_path": str(scan_path),
                    "verdict": res.stage1.verdict,
                    "severity_grade": res.severity.grade,
                    **{f"prob_{c}": round(res.stage1.series_probs[c], 5) for c in CLASS_NAMES},
                    **{f"gt_{c}": int(row[c]) for c in CLASS_NAMES},
                }
            )
        except Exception as exc:
            failed.append({"scan_path": str(scan_path), "error": str(exc)})

    if not y_true_list:
        raise RuntimeError(f"No scans succeeded in external evaluation ({len(failed)} failed).")

    y_true = np.asarray(y_true_list, dtype=int)
    y_prob = np.asarray(y_prob_list, dtype=np.float64)
    pats = np.asarray(pat_ids)

    metrics = evaluate_multilabel_classification(
        y_true,
        y_prob,
        thresholds=pipeline.stage1.calibration.thresholds,
        patient_ids=pats,
        n_bootstrap=n_bootstrap if len(y_true) >= 15 else 0,
    )
    roc_pr_path = plot_roc_and_pr_curves(
        y_true,
        y_prob,
        out_dir / f"{dataset_name}_roc_pr.png",
        title_prefix=f"External Validation ({dataset_name})",
    )

    pd.DataFrame(records).to_csv(out_dir / f"{dataset_name}_predictions.csv", index=False)
    report = {
        "dataset_name": dataset_name,
        "model_version": pipeline.stage1.model_version,
        "is_calibrated": pipeline.stage1.calibration.is_calibrated,
        "n_evaluated": int(len(y_true)),
        "n_failed": int(len(failed)),
        "failed_scans": failed,
        "roc_pr_plot": str(roc_pr_path),
        "metrics": metrics,
    }
    (out_dir / f"{dataset_name}_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
