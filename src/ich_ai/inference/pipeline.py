"""End-to-end inference pipeline tying together CT I/O -> Stage 1 -> Stage 2 Severity.

Both the CLI (`scripts/predict.py`) and the Gradio web app (`app/app.py`) call this single
pipeline, guaranteeing 100% consistent preprocessing, thresholding, and severity logic.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from ich_ai import SUBTYPES, SUBTYPE_DISPLAY_NAMES
from ich_ai.models.stage1_detector import DEFAULT_BASE_REPO, Stage1Detector, Stage1Result
from ich_ai.models.stage2_severity import RadiologicalSeverityAssessor, SeverityResult
from ich_ai.preprocessing.ct_io import CTVolume, load_ct_input


@dataclass
class AnalysisOutput:
    """Complete result returned for one brain CT examination."""

    volume: CTVolume
    stage1: Stage1Result
    severity: SeverityResult
    processing_seconds: float

    def to_report_dict(self) -> dict:
        """Return a JSON-serializable summary report (without raw arrays)."""
        return {
            "disclaimer": (
                "RESEARCH AND EDUCATIONAL USE ONLY. Not a medical device; must not be used "
                "for clinical diagnosis, triage, or treatment decisions."
            ),
            "model_version": self.stage1.model_version,
            "processing_seconds": round(self.processing_seconds, 2),
            "input": {
                "source_format": self.volume.source_format,
                "num_slices": self.volume.num_slices,
                "spacing_mm_zyx": list(self.volume.spacing_mm),
                "spacing_verified": self.volume.spacing_verified,
                "warnings": list(self.volume.warnings),
            },
            "stage1_detection_and_classification": {
                "verdict": self.stage1.verdict,
                "has_hemorrhage": self.stage1.has_hemorrhage,
                "uncertain": self.stage1.uncertain,
                "uncertainty_reasons": list(self.stage1.uncertainty_reasons),
                "multiple_subtypes": self.stage1.multiple_subtypes,
                "detected_subtypes": list(self.stage1.detected_subtypes),
                "is_calibrated": self.stage1.is_calibrated,
                "calibration_source": self.stage1.calibration_source,
                "scores": {
                    k: round(v, 4) for k, v in self.stage1.series_probs.items()
                },
                "subtypes_display": {
                    SUBTYPE_DISPLAY_NAMES[st]: round(self.stage1.series_probs[st] * 100.0, 2)
                    for st in SUBTYPES
                },
            },
            "stage2_radiological_severity": asdict(self.severity),
        }


class ICHAnalysisPipeline:
    """High-level facade: pass a DICOM series, ZIP, or NIfTI and receive full Stage 1 + Stage 2 results."""

    def __init__(
        self,
        *,
        base_repo: str = DEFAULT_BASE_REPO,
        device: str | None = None,
        local_dir: str | Path | None = None,
        sequence_checkpoint: str | Path | None = None,
        calibration_path: str | Path | None = None,
        severity_checkpoint: str | Path | None = None,
        load_segmentation: bool = True,
    ) -> None:
        self.stage1 = Stage1Detector(
            base_repo=base_repo,
            device=device,
            local_dir=local_dir,
            sequence_checkpoint=sequence_checkpoint,
            calibration_path=calibration_path,
            load_segmentation=load_segmentation,
        )
        self.stage2 = RadiologicalSeverityAssessor(
            severity_checkpoint=severity_checkpoint,
            device=self.stage1.device,
        )

    def analyze(
        self,
        input_source: str | Path | Sequence[str | Path] | CTVolume,
        *,
        return_segmentation: bool = True,
        batch_size: int | None = None,
    ) -> AnalysisOutput:
        t0 = time.perf_counter()
        volume = (
            input_source
            if isinstance(input_source, CTVolume)
            else load_ct_input(input_source)
        )
        stage1_res = self.stage1.predict_volume(
            volume,
            batch_size=batch_size,
            return_segmentation=return_segmentation,
        )
        severity_res = self.stage2.assess(volume, stage1_res)
        elapsed = time.perf_counter() - t0
        return AnalysisOutput(
            volume=volume,
            stage1=stage1_res,
            severity=severity_res,
            processing_seconds=elapsed,
        )
