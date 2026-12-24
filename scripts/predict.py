#!/usr/bin/env python3
"""Run end-to-end Stage 1 (Detection & 5-Subtype Classification) + Stage 2 (Severity) on a CT scan.

Examples:
    python scripts/predict.py --input /path/to/dicom_folder --out report.json
    python scripts/predict.py --input /path/to/ct_scan.nii.gz --out report.json
    python scripts/predict.py --input /path/to/dicom_series.zip --sequence-ckpt ckpt.safetensors
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ich_ai.inference.pipeline import ICHAnalysisPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Brain CT ICH Detection, Classification & Severity CLI")
    parser.add_argument("--input", required=True, help="DICOM folder, ZIP archive, single .dcm, or NIfTI (.nii/.nii.gz)")
    parser.add_argument("--out", default=None, help="Optional path to save JSON report")
    parser.add_argument("--sequence-ckpt", default=None, help="Optional fine-tuned Stage-1 BiGRU .safetensors")
    parser.add_argument("--calibration", default=None, help="Optional calibration.json from temperature scaling")
    parser.add_argument("--severity-ckpt", default=None, help="Optional trained Stage-2 severity .safetensors")
    parser.add_argument("--no-seg", action="store_true", help="Skip 5-fold localization decoders (faster, no volume/overlay)")
    parser.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    args = parser.parse_args()

    pipeline = ICHAnalysisPipeline(
        device=args.device,
        sequence_checkpoint=args.sequence_ckpt,
        calibration_path=args.calibration,
        severity_checkpoint=args.severity_ckpt,
        load_segmentation=not args.no_seg,
    )
    res = pipeline.analyze(args.input, return_segmentation=not args.no_seg)
    report = res.to_report_dict()

    print("\n=== STAGE 1: DETECTION & SUBTYPE CLASSIFICATION ===")
    s1 = report["stage1_detection_and_classification"]
    print(f"Intracranial Hemorrhage: {s1['verdict']} (any={s1['scores']['any']*100:.1f}%)")
    print(f"Calibration status:      {s1['calibration_source']}")
    for name, pct in s1["subtypes_display"].items():
        print(f"  - {name:36s}: {pct:5.1f}%")
    if s1["multiple_subtypes"]:
        print(f"  -> Multiple hemorrhage types detected: {s1['detected_subtypes']}")

    print("\n=== STAGE 2: RADIOLOGICAL SEVERITY ===")
    s2 = report["stage2_radiological_severity"]
    print(f"Severity Grade:          {s2['grade']}")
    print(f"Summary:                 {s2['summary']}")
    for r in s2["reasons"]:
        print(f"  • {r}")
    print(f"\nProcessed in {report['processing_seconds']:.2f}s | Model: {report['model_version']}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_path}")


if __name__ == "__main__":
    main()
