"""Unit and integration tests for ich_ai (runs fast on CPU with synthetic & edge-case data)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch

from ich_ai import CLASS_NAMES, SUBTYPES
from ich_ai.data.s3_remote_zip import redact_url
from ich_ai.data.splits import (
    make_patient_level_splits,
    parse_rsna_stage2_csv,
    summarize_rsna_labels,
    verify_no_patient_leakage,
)
from ich_ai.evaluation.metrics import (
    evaluate_multilabel_classification,
    evaluate_severity_predictions,
    segmentation_metrics_3d,
)
from ich_ai.models.stage1_detector import CalibrationConfig, Stage1Result, build_2p5d_slab
from ich_ai.models.stage2_severity import (
    RadiologicalSeverityAssessor,
    SeveritySequenceHead,
)
from ich_ai.preprocessing.ct_io import (
    CTVolume,
    apply_ct_window,
    load_ct_input,
    overlay_heatmap_on_ct,
    render_ct_slice_rgb,
)
from ich_ai.training.calibrate import fit_temperature_scaling
from ich_ai.training.train_severity import (
    SeverityTrainConfig,
    compute_ground_truth_volume_ml,
    train_severity_head,
    volume_ml_to_tier,
)


def test_redact_url_removes_aws_signature():
    raw = "https://s3-us-west-2.amazonaws.com/bucket/file.zip?X-Amz-Signature=SECRET123&X-Amz-Credential=KEY"
    clean = redact_url(raw)
    assert "SECRET123" not in clean
    assert "X-Amz" not in clean
    assert clean == "https://s3-us-west-2.amazonaws.com/bucket/file.zip"


def test_rsna_csv_parsing_and_summary(tmp_path: Path):
    rows = []
    for uid, pos in [("ID_001", {"intraparenchymal", "intraventricular", "any"}), ("ID_002", set())]:
        for c in CLASS_NAMES:
            rows.append({"ID": f"{uid}_{c}", "Label": 1 if c in pos else 0})
    # Add duplicate row with conflicting 0/1 to verify conservative max aggregation
    rows.append({"ID": "ID_001_any", "Label": 0})
    csv_path = tmp_path / "stage_2_train.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    wide = parse_rsna_stage2_csv(csv_path)
    assert list(wide.columns) == ["sop_instance_uid", *CLASS_NAMES]
    assert len(wide) == 2
    stats = summarize_rsna_labels(wide)
    assert stats["positive_any_slices"] == 1
    assert stats["multi_subtype_slices"] == 1


def test_patient_level_splits_have_zero_leakage():
    # 30 patients, 2 studies each = 60 studies
    records = []
    for p in range(30):
        pos = 1 if p % 3 == 0 else 0
        for s in range(2):
            records.append({"patient_id": f"PAT_{p:03d}", "study_uid": f"ST_{p}_{s}", "any": pos})
    df = pd.DataFrame(records)
    split_df = make_patient_level_splits(df, seed=42)
    verify_no_patient_leakage(split_df)
    assert set(split_df["split"].unique()) == {"train", "val", "test"}

    # Deliberate leakage must raise
    bad = split_df.copy()
    bad.loc[0, "split"] = "val" if bad.loc[0, "split"] == "train" else "train"
    with pytest.raises(ValueError, match="LEAKAGE"):
        verify_no_patient_leakage(bad)


def test_nifti_loading_windowing_and_overlay(tmp_path: Path):
    # Create a synthetic 12-slice head CT in HU with known voxel zooms (0.5, 0.5, 5.0 mm)
    arr_xyz = np.full((128, 128, 12), -1000.0, dtype=np.float32)
    arr_xyz[30:98, 30:98, 2:10] = 35.0  # brain parenchyma
    arr_xyz[50:70, 50:70, 4:7] = 70.0   # hyperdense acute bleed
    affine = np.diag([0.5, 0.5, 5.0, 1.0])
    nifti_path = tmp_path / "synthetic_ct.nii.gz"
    nib.save(nib.Nifti1Image(arr_xyz, affine), str(nifti_path))

    vol = load_ct_input(nifti_path)
    assert vol.source_format == "nifti"
    assert vol.hu.shape == (12, 128, 128)
    assert vol.spacing_verified is True
    assert pytest.approx(vol.spacing_mm, rel=1e-3) == (5.0, 0.5, 0.5)

    slab = build_2p5d_slab(vol.hu, 5)
    assert slab.shape == (9, 512, 512)
    assert 0.0 <= slab.min() <= slab.max() <= 1.0

    rgb = render_ct_slice_rgb(vol.hu[5], window_mode="3window")
    assert rgb.shape == (128, 128, 3) and rgb.dtype == np.uint8

    prob = np.zeros((512, 512), dtype=np.float32)
    prob[220:280, 220:280] = 0.85
    ov = overlay_heatmap_on_ct(vol.hu[5], prob, window_mode="brain")
    assert ov.shape == (512, 512, 3) and ov.dtype == np.uint8


def test_zip_slip_is_blocked(tmp_path: Path):
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../outside.txt", b"bad")
    with pytest.raises(ValueError, match="Unsafe path"):
        load_ct_input(bad_zip)


def test_stage2_severity_grading_and_clinical_cutoffs():
    vol = CTVolume(
        hu=np.zeros((20, 512, 512), dtype=np.float32),
        spacing_mm=(5.0, 0.5, 0.5),  # 1 voxel = 1.25 mm^3 = 0.00125 mL
        spacing_verified=True,
        source_format="nifti",
    )

    # Case 1: Large IPH (>= 30 mL -> 28,000 voxels = 35 mL) + IVH -> SEVERE / CRITICAL
    seg_big = np.zeros((20, 6, 512, 512), dtype=np.float32)
    seg_big[5:12, 5, 200:264, 200:263] = 0.9  # 7 * 64 * 63 = 28,224 voxels = 35.28 mL
    slice_probs = np.zeros((20, 6), dtype=np.float32)
    slice_probs[5:12, 5] = 0.95
    slice_probs[5:12, 1] = 0.92
    slice_probs[6:10, 2] = 0.80

    s1_big = Stage1Result(
        has_hemorrhage=True,
        verdict="DETECTED",
        uncertain=False,
        uncertainty_reasons=[],
        multiple_subtypes=True,
        detected_subtypes=["intraparenchymal", "intraventricular"],
        series_probs={
            "epidural": 0.02,
            "intraparenchymal": 0.94,
            "intraventricular": 0.82,
            "subarachnoid": 0.05,
            "subdural": 0.03,
            "any": 0.97,
        },
        series_logits=np.zeros(6, dtype=np.float32),
        slice_probs=slice_probs,
        slice_logits=np.zeros((20, 6), dtype=np.float32),
        base_slice_logits=np.zeros((20, 6), dtype=np.float32),
        pooled_features=np.zeros((20, 512), dtype=np.float32),
        sequence_attention=np.zeros((20, 6), dtype=np.float32),
        segmentation_probs=seg_big,
        is_calibrated=False,
        calibration_source="uncalibrated",
        model_version="test",
    )
    assessor = RadiologicalSeverityAssessor()
    sev_big = assessor.assess(vol, s1_big)
    assert sev_big.grade == "SEVERE / CRITICAL"
    assert sev_big.estimated_volume_ml is not None and sev_big.estimated_volume_ml > 30.0
    assert sev_big.ivh_present is True

    # Case 2: Small SAH (< 10 mL) -> MILD volumetric grade BUT triggers SAH safety caveat!
    seg_small = np.zeros((20, 6, 512, 512), dtype=np.float32)
    seg_small[8:10, 5, 240:260, 240:260] = 0.8  # 2 * 400 = 800 voxels = 1.0 mL
    s1_sah = Stage1Result(
        has_hemorrhage=True,
        verdict="DETECTED",
        uncertain=False,
        uncertainty_reasons=[],
        multiple_subtypes=False,
        detected_subtypes=["subarachnoid"],
        series_probs={
            "epidural": 0.01,
            "intraparenchymal": 0.04,
            "intraventricular": 0.02,
            "subarachnoid": 0.88,
            "subdural": 0.03,
            "any": 0.91,
        },
        series_logits=np.zeros(6, dtype=np.float32),
        slice_probs=np.repeat(np.where(np.arange(20)[:, None] == 8, 0.9, 0.02), 6, axis=1).astype(np.float32),
        slice_logits=np.zeros((20, 6), dtype=np.float32),
        base_slice_logits=np.zeros((20, 6), dtype=np.float32),
        pooled_features=np.zeros((20, 512), dtype=np.float32),
        sequence_attention=np.zeros((20, 6), dtype=np.float32),
        segmentation_probs=seg_small,
        is_calibrated=False,
        calibration_source="uncalibrated",
        model_version="test",
    )
    sev_sah = assessor.assess(vol, s1_sah)
    assert sev_sah.grade == "MILD"
    assert any("Subarachnoid" in c for c in sev_sah.clinical_caveats)


def test_temperature_calibration_and_severity_head_training(tmp_path: Path):
    rng = np.random.RandomState(42)
    val_targets = rng.randint(0, 2, size=(40, 6)).astype(np.float32)
    val_logits = (val_targets * 4.0 - 2.0) + rng.normal(0, 0.8, size=(40, 6))
    cal_cfg, cal_rep = fit_temperature_scaling(val_logits, val_targets, source_label="unit_test")
    assert cal_cfg.is_calibrated is True
    saved = cal_cfg.save(tmp_path / "cal.json")
    reloaded = CalibrationConfig.load(saved)
    assert reloaded.temperatures == cal_cfg.temperatures

    # Train SeveritySequenceHead for 2 epochs on synthetic feature bundles
    npz_dir = tmp_path / "sev_npz"
    npz_dir.mkdir()
    paths = []
    for i in range(12):
        vol_ml = float(i * 4.5)
        p = npz_dir / f"study_{i}.npz"
        np.savez(
            p,
            pooled_features=rng.randn(10, 512).astype(np.float32),
            slice_logits=rng.randn(10, 6).astype(np.float32),
            voxel_volume_ml=0.00125,
            gt_volume_ml=vol_ml,
            gt_severity_tier=volume_ml_to_tier(vol_ml),
            gt_mass_effect=1.0 if vol_ml >= 20 else 0.0,
            gt_midline_shift=1.0 if vol_ml >= 30 else 0.0,
        )
        paths.append(p)

    rep = train_severity_head(
        paths[:8],
        paths[8:],
        tmp_path / "sev_out",
        config=SeverityTrainConfig(epochs=2, batch_size=4, seed=42),
        device="cpu",
    )
    assert Path(rep["checkpoint"]).exists()
    # Verify trained checkpoint reloads into RadiologicalSeverityAssessor cleanly
    assessor = RadiologicalSeverityAssessor(severity_checkpoint=rep["checkpoint"], device="cpu")
    assert assessor.neural_head is not None


def test_segmentation_and_classification_metrics():
    gt = np.zeros((10, 32, 32), dtype=bool)
    gt[3:6, 10:20, 10:20] = True
    pred = np.zeros((10, 32, 32), dtype=bool)
    pred[3:6, 11:21, 10:20] = True
    m = segmentation_metrics_3d(pred, gt, spacing_mm=(5.0, 1.0, 1.0))
    assert 0.85 < m["dice"] < 0.95
    assert m["hd95_mm"] >= 0.0
    assert compute_ground_truth_volume_ml(gt, (5.0, 1.0, 1.0)) == pytest.approx(1.5)

    y_t = np.array([[1, 0, 1, 0, 0, 1], [0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 1], [0, 0, 0, 1, 0, 1]])
    y_p = np.array([[0.9, 0.1, 0.8, 0.1, 0.1, 0.95], [0.1, 0.1, 0.1, 0.1, 0.1, 0.05], [0.1, 0.8, 0.1, 0.1, 0.1, 0.85], [0.1, 0.1, 0.1, 0.8, 0.1, 0.9]])
    cm = evaluate_multilabel_classification(y_t, y_p)
    assert cm["per_class"]["any"]["roc_auc"] == pytest.approx(1.0)
    sm = evaluate_severity_predictions([0, 1, 2, 1], [0, 1, 2, 2], vol_true_ml=[2, 15, 40, 18], vol_pred_ml=[3, 14, 38, 22])
    assert sm["quadratic_weighted_kappa"] > 0.7


def test_training_curves_and_external_manifest_validation(tmp_path: Path):
    from ich_ai.evaluation.external_eval import run_external_evaluation
    from ich_ai.evaluation.metrics import plot_training_curves

    hist = [
        {"epoch": 1, "train_loss": 0.42, "val_loss": 0.39, "val_macro_roc_auc": 0.88},
        {"epoch": 2, "train_loss": 0.31, "val_loss": 0.33, "val_macro_roc_auc": 0.92},
    ]
    out_png = plot_training_curves(hist, tmp_path / "curves.png")
    assert out_png.exists() and out_png.stat().st_size > 1000

    bad_csv = tmp_path / "bad_manifest.csv"
    pd.DataFrame([{"scan_path": "a.nii.gz"}]).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        run_external_evaluation(bad_csv, tmp_path / "ext_out")

