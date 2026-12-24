"""Smoke tests for the Gradio web application UI assembly and HTML/slice rendering."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Ensure app/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import app as web_app
from ich_ai.inference.pipeline import AnalysisOutput
from ich_ai.models.stage1_detector import Stage1Result
from ich_ai.models.stage2_severity import RadiologicalSeverityAssessor
from ich_ai.preprocessing.ct_io import CTVolume


def test_gradio_blocks_builds_cleanly():
    demo = web_app.build_app()
    assert demo is not None


def test_verdict_html_and_slice_viewer_render():
    vol = CTVolume(
        hu=np.full((10, 128, 128), 30.0, dtype=np.float32),
        spacing_mm=(5.0, 0.5, 0.5),
        spacing_verified=True,
        source_format="dicom_series",
    )
    seg = np.zeros((10, 6, 512, 512), dtype=np.float32)
    seg[4:7, 5, 220:270, 220:270] = 0.85
    slice_probs = np.zeros((10, 6), dtype=np.float32)
    slice_probs[4:7, 5] = 0.92
    slice_probs[4:7, 1] = 0.89

    s1 = Stage1Result(
        has_hemorrhage=True,
        verdict="DETECTED",
        uncertain=False,
        uncertainty_reasons=[],
        multiple_subtypes=False,
        detected_subtypes=["intraparenchymal"],
        series_probs={
            "epidural": 0.02,
            "intraparenchymal": 0.91,
            "intraventricular": 0.04,
            "subarachnoid": 0.02,
            "subdural": 0.01,
            "any": 0.94,
        },
        series_logits=np.zeros(6, dtype=np.float32),
        slice_probs=slice_probs,
        slice_logits=np.zeros((10, 6), dtype=np.float32),
        base_slice_logits=np.zeros((10, 6), dtype=np.float32),
        pooled_features=np.zeros((10, 512), dtype=np.float32),
        sequence_attention=np.zeros((10, 6), dtype=np.float32),
        segmentation_probs=seg,
        is_calibrated=False,
        calibration_source="uncalibrated",
        model_version="ich_ai test",
    )
    sev = RadiologicalSeverityAssessor().assess(vol, s1)
    out = AnalysisOutput(volume=vol, stage1=s1, severity=sev, processing_seconds=1.23)

    html_str = web_app._render_verdict_html(out)
    assert "DETECTED" in html_str
    assert "Stage 2 — Radiological Severity" in html_str
    assert "Intraparenchymal Hemorrhage (IPH)" in html_str

    orig, ov, fig = web_app._render_slice_views(out, 5, "brain", "any", 0.25)
    assert orig.shape == (512, 512, 3)
    assert ov.shape == (512, 512, 3)
    assert fig is not None
