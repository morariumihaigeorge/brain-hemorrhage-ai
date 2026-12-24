#!/usr/bin/env python3
"""Run independent external validation on a CT cohort manifest (e.g. CQ500 or PhysioNet CT-ICH)."""

from __future__ import annotations

import argparse

from ich_ai.evaluation.external_eval import run_external_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="External validation on CQ500 / PhysioNet CT-ICH")
    parser.add_argument("--manifest", required=True, help="CSV with scan_path, patient_id, and 6 label columns")
    parser.add_argument("--out-dir", required=True, help="Directory to save JSON report, CSV, and ROC/PR plots")
    parser.add_argument("--name", default="external_cohort", help="Cohort name for report titles")
    parser.add_argument("--sequence-ckpt", default=None, help="Optional fine-tuned Stage-1 BiGRU .safetensors")
    parser.add_argument("--calibration", default=None, help="Optional calibration.json")
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    rep = run_external_evaluation(
        args.manifest,
        args.out_dir,
        dataset_name=args.name,
        sequence_checkpoint=args.sequence_ckpt,
        calibration_path=args.calibration,
        n_bootstrap=args.n_bootstrap,
        device=args.device,
    )
    print(f"Evaluated {rep['n_evaluated']} scans ({rep['n_failed']} failed).")
    print("Macro ROC-AUC:", rep["metrics"]["macro_roc_auc"])
    print("ROC/PR Plot:  ", rep["roc_pr_plot"])


if __name__ == "__main__":
    main()
