#!/usr/bin/env python3
"""Selectively extract an RSNA study subset from S3 (without downloading 181 GB) and cache features.

Requires the environment variable `RSNA_S3_URL` to contain your presigned RSNA MIRA link.
The URL is NEVER printed or written to disk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ich_ai import CLASS_NAMES
from ich_ai.data.s3_remote_zip import RemoteS3Zip
from ich_ai.data.splits import (
    make_patient_level_splits,
    parse_rsna_stage2_csv,
    read_dicom_header_row,
    summarize_rsna_labels,
    verify_no_patient_leakage,
)
from ich_ai.models.stage1_detector import Stage1Detector
from ich_ai.preprocessing.ct_io import load_dicom_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Selective S3 RSNA subset builder & feature extractor")
    parser.add_argument("--work-dir", required=True, help="Local/Drive scratch directory (OUTSIDE git repo)")
    parser.add_argument("--n-slices-probe", type=int, default=4000, help="Initial slice sample to discover studies")
    parser.add_argument("--max-studies", type=int, default=50, help="Target number of complete studies to extract")
    parser.add_argument("--extract-features", action="store_true", help="Also run Stage-1 encoder & save .npz features")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    rz = RemoteS3Zip.from_env("RSNA_S3_URL")
    rz.load_or_fetch_index(work / "rsna_zip_index.json.gz")
    print(f"Indexed {len(rz.entries):,} files from {rz.safe_url}")

    csv_entry = next(n for n in rz.entries if n.endswith("stage_2_train.csv"))
    csv_path = rz.extract_file(csv_entry, work / "stage_2_train.csv")
    wide = parse_rsna_stage2_csv(csv_path)
    stats = summarize_rsna_labels(wide)
    (work / "rsna_label_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"RSNA unique slices: {stats['total_unique_slices']:,} | positive: {stats['positive_any_slices']:,}")

    # Build lookup from SOPInstanceUID -> ZIP entry name.
    train_prefix = next(n for n in rz.entries if "stage_2_train/" in n and n.endswith(".dcm")).rsplit("/", 1)[0]
    uid_to_entry = {
        Path(n).stem: n for n in rz.entries if n.startswith(train_prefix + "/") and n.endswith(".dcm")
    }
    wide = wide[wide["sop_instance_uid"].isin(uid_to_entry)].reset_index(drop=True)

    # Sample balanced positive & negative slices so every subtype is well represented.
    rng = np.random.RandomState(args.seed)
    pos_uids = wide[wide["any"] == 1]["sop_instance_uid"].to_numpy()
    neg_uids = wide[wide["any"] == 0]["sop_instance_uid"].to_numpy()
    n_pos = min(len(pos_uids), args.n_slices_probe // 2)
    n_neg = min(len(neg_uids), args.n_slices_probe - n_pos)
    probe_uids = np.concatenate([
        rng.choice(pos_uids, size=n_pos, replace=False),
        rng.choice(neg_uids, size=n_neg, replace=False),
    ])

    dcm_dir = work / "dicoms_subset"
    rz.extract_many([uid_to_entry[u] for u in probe_uids], dcm_dir, max_workers=8)

    rows = []
    for p in tqdm(sorted(dcm_dir.glob("*.dcm")), desc="Reading DICOM headers"):
        row = read_dicom_header_row(p)
        if row is not None:
            rows.append(row)
    meta = pd.DataFrame(rows).merge(wide, on="sop_instance_uid", how="inner")

    # Group by study and keep up to `max_studies` studies with the most slices present.
    study_counts = meta.groupby(["patient_id", "study_uid", "series_uid"], as_index=False).agg(
        n_slices=("sop_instance_uid", "count"),
        any=("any", "max"),
    )
    chosen = study_counts.sort_values("n_slices", ascending=False).head(args.max_studies).copy()
    chosen = make_patient_level_splits(chosen, patient_col="patient_id", stratify_col="any", seed=args.seed)
    verify_no_patient_leakage(chosen, patient_col="patient_id", split_col="split")
    chosen.to_csv(work / "splits.csv", index=False)
    meta.to_csv(work / "subset_metadata.csv", index=False)
    print(f"Saved patient-level splits for {len(chosen)} studies to {work / 'splits.csv'}")

    if args.extract_features:
        feat_dir = work / "features"
        feat_dir.mkdir(parents=True, exist_ok=True)
        detector = Stage1Detector(load_segmentation=False)
        for _, srow in tqdm(chosen.iterrows(), total=len(chosen), desc="Extracting Stage-1 features"):
            s_meta = meta[meta["series_uid"] == srow["series_uid"]].sort_values("z_pos")
            vol = load_dicom_files(s_meta["path"].tolist())
            res = detector.predict_volume(vol, return_segmentation=False)
            sorted_uids = vol.metadata.get("sorted_sop_uids", [])
            label_lookup = s_meta.set_index("sop_instance_uid")[list(CLASS_NAMES)]
            slice_y = label_lookup.loc[sorted_uids].to_numpy(dtype=np.float32)
            series_y = slice_y.max(axis=0)
            np.savez_compressed(
                feat_dir / f"{srow['split']}_{srow['series_uid']}.npz",
                pooled_features=res.pooled_features.astype(np.float16),
                base_slice_logits=res.base_slice_logits.astype(np.float32),
                slice_logits=res.slice_logits.astype(np.float32),
                slice_labels=slice_y,
                series_labels=series_y,
                patient_id=str(srow["patient_id"]),
                voxel_volume_ml=float(vol.voxel_volume_ml),
            )
        print(f"Saved study feature bundles to {feat_dir}")


if __name__ == "__main__":
    main()
