"""Stage 2: Radiological Hemorrhage Severity Classification (runs after Stage-1 bleed detection).

Scientific rationale:
    A classifier's confidence probability (e.g. "91% sure IPH is present") is NOT clinical
    severity. Real neuroradiology severity assessment on head CT is driven by measurable
    anatomical burden and secondary complications:
        1. Hematoma volume in mL (cm^3) — in the validated clinical ICH Score (Hemphill et al.,
           Stroke 2001), supratentorial hematoma volume >= 30 mL is a major mortality risk factor.
        2. Intraventricular extension (IVH) — another independent point in the ICH Score.
        3. Multi-compartment hemorrhage (>= 2 simultaneous hemorrhage subtypes).
        4. Mass effect & midline shift (brain compression/displacement) — trained from real
           radiologist consensus labels (e.g. CQ500: 491 scans, 3 radiologists).
        5. Subtype-specific clinical risk caveats — e.g. even a small-volume subarachnoid (SAH)
           or epidural (EDH) hemorrhage can be acutely life-threatening.

Architecture:
    - `SeveritySequenceHead`: Trainable PyTorch BiGRU + attention head over Stage-1 per-slice
      512-D embeddings + Stage-1 logits + normalized slice position. Trains on:
        * Real radiologist 3D mask volumes (MIRA Dataset 11, PhysioNet CT-ICH, Seg-CQ500) ->
          calibrated volume in mL + volumetric severity tier (<10 / 10-30 / >=30 mL).
        * CQ500 3-radiologist labels -> Mass Effect & Midline Shift probabilities.
    - `RadiologicalSeverityAssessor`: Transparent Stage-2 engine that computes physical 3D
      biomarkers from the CT volume + Stage-1 localization maps, optionally fuses a trained
      `SeveritySequenceHead` checkpoint, and outputs a clear Radiological Severity Grade
      (`NONE`, `MILD`, `MODERATE`, `SEVERE / CRITICAL`) with a full evidence breakdown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file

from ich_ai import CLASS_NAMES, SUBTYPES
from ich_ai.models.stage1_detector import Stage1Result
from ich_ai.preprocessing.ct_io import CTVolume


class SeveritySequenceHead(nn.Module):
    """Trainable Stage-2 neural severity head over Stage-1 per-slice CT embeddings.

    Inputs per slice (feature_dim = 512 + 6 + 1 = 519):
        - 512-D frozen/fine-tuned Stage-1 slice embedding
        - 6 Stage-1 slice logits
        - 1 normalized z-position in [0, 1]
    Plus scan-level scalar `log_voxel_vol_ml` so the network knows physical CT resolution.
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        num_stage1_classes: int = 6,
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        in_dim = embedding_dim + num_stage1_classes + 1
        self.input_norm = nn.LayerNorm(in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim * 2,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        ctx_dim = hidden_dim * 2
        self.attn = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.fusion = nn.Sequential(
            nn.Linear(ctx_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Head 1: 3-class volumetric severity tier (0=Mild <10 mL, 1=Moderate 10-30 mL, 2=Severe >=30 mL)
        self.severity_tier_head = nn.Linear(hidden_dim, 3)
        # Head 2: Continuous log1p(volume_ml) regression
        self.log_volume_head = nn.Linear(hidden_dim, 1)
        # Head 3: Critical radiological complications [mass_effect, midline_shift]
        self.critical_head = nn.Linear(hidden_dim, 2)

    def forward(
        self,
        embeddings: torch.Tensor,         # (B, T, 512)
        slice_logits: torch.Tensor,       # (B, T, 6)
        positions: torch.Tensor,          # (B, T) in [0, 1]
        valid_mask: torch.Tensor,         # (B, T) bool
        log_voxel_vol: torch.Tensor,      # (B, 1) log1p(voxel_vol_ml * 1000)
    ) -> dict[str, torch.Tensor]:
        x = torch.cat([embeddings, slice_logits, positions.unsqueeze(-1)], dim=-1)
        x = self.proj(self.input_norm(x))
        ctx, _ = self.gru(x)  # (B, T, 2*H)

        scores = self.attn(ctx).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(~valid_mask, -1e4)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.sum(ctx * weights.unsqueeze(-1), dim=1)  # (B, 2*H)

        fused = self.fusion(torch.cat([pooled, log_voxel_vol], dim=-1))
        return {
            "severity_tier_logits": self.severity_tier_head(fused),
            "log_volume_ml": self.log_volume_head(fused).squeeze(-1),
            "critical_logits": self.critical_head(fused),
            "slice_attention": weights,
        }


@dataclass
class SeverityResult:
    """Transparent, scientifically defensible Stage-2 radiological severity assessment."""

    grade: str                                  # 'NONE' | 'MILD' | 'MODERATE' | 'SEVERE / CRITICAL'
    grade_level: int                            # 0, 1, 2, 3
    summary: str
    estimated_volume_ml: float | None
    volume_is_calibrated: bool
    affected_slices: int
    total_slices: int
    affected_slice_fraction: float
    peak_slice_index: int
    peak_slice_area_cm2: float | None
    ivh_present: bool
    multi_compartment: bool
    detected_subtypes: list[str]
    mass_effect_prob: float | None = None
    midline_shift_prob: float | None = None
    neural_severity_probs: dict[str, float] | None = None
    mode: str = "quantitative_radiological"
    reasons: list[str] = field(default_factory=list)
    clinical_caveats: list[str] = field(default_factory=list)


def _effective_512_pixel_area_mm2(
    orig_h: int, orig_w: int, dy_mm: float, dx_mm: float, large_threshold: int = 640
) -> float:
    """Physical area (mm^2) of one pixel in the 512x512 model coordinate frame."""
    if orig_h > large_threshold or orig_w > large_threshold:
        eff_dy = dy_mm * (orig_h / 512.0)
        eff_dx = dx_mm * (orig_w / 512.0)
    else:
        # Center-crop/pad preserves pixel size 1:1.
        eff_dy, eff_dx = dy_mm, dx_mm
    return float(eff_dy * eff_dx)


class RadiologicalSeverityAssessor:
    """Stage-2 radiological severity classifier running after Stage-1 bleed detection.

    Thresholds aligned with neuroradiology literature:
        - Hematoma volume >= 30.0 mL: high-risk threshold from Hemphill et al. (2001) ICH Score.
        - Hematoma volume 10.0–30.0 mL: moderate volumetric burden.
        - Hematoma volume < 10.0 mL: localized / small volumetric burden.
        - Intraventricular extension (IVH) and multi-compartment bleeds increase radiological tier.
        - Mass effect / midline shift (when neural severity checkpoint is loaded) escalates to
          SEVERE / CRITICAL.
    """

    def __init__(
        self,
        *,
        severity_checkpoint: str | Path | None = None,
        device: str | torch.device | None = None,
        mask_threshold: float = 0.35,
        slice_prob_threshold: float = 0.50,
        mild_max_ml: float = 10.0,
        severe_min_ml: float = 30.0,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.mask_threshold = mask_threshold
        self.slice_prob_threshold = slice_prob_threshold
        self.mild_max_ml = mild_max_ml
        self.severe_min_ml = severe_min_ml

        self.neural_head: SeveritySequenceHead | None = None
        if severity_checkpoint is not None:
            head = SeveritySequenceHead()
            head.load_state_dict(load_file(str(severity_checkpoint), device="cpu"), strict=True)
            self.neural_head = head.eval().to(self.device)

    @torch.inference_mode()
    def assess(self, volume: CTVolume, stage1: Stage1Result) -> SeverityResult:
        """Compute Stage-2 radiological severity given the CT volume and Stage-1 outputs."""
        total_slices = volume.num_slices
        any_idx = CLASS_NAMES.index("any")
        slice_any_probs = stage1.slice_probs[:, any_idx]
        peak_slice_idx = int(np.argmax(slice_any_probs))
        affected_slices = int(np.sum(slice_any_probs >= self.slice_prob_threshold))
        affected_frac = float(affected_slices / max(total_slices, 1))

        # If Stage 1 did not detect hemorrhage (and is not uncertain), severity is NONE.
        if (not stage1.has_hemorrhage) and (not stage1.uncertain):
            return SeverityResult(
                grade="NONE",
                grade_level=0,
                summary="No acute intracranial hemorrhage detected; severity grading not applicable.",
                estimated_volume_ml=0.0 if stage1.segmentation_probs is not None else None,
                volume_is_calibrated=self.neural_head is not None,
                affected_slices=0,
                total_slices=total_slices,
                affected_slice_fraction=0.0,
                peak_slice_index=peak_slice_idx,
                peak_slice_area_cm2=0.0 if stage1.segmentation_probs is not None else None,
                ivh_present=False,
                multi_compartment=False,
                detected_subtypes=[],
                mode="neural_and_quantitative" if self.neural_head is not None else "quantitative_radiological",
                reasons=["Stage-1 detector scored below the hemorrhage detection threshold."],
                clinical_caveats=[
                    "A negative AI screen does not exclude subtle hemorrhage. Always review clinically."
                ],
            )

        # 1. Measure physical 3D extent from Stage-1 localization maps + true CT voxel spacing.
        dz, dy, dx = volume.spacing_mm
        _, orig_h, orig_w = volume.hu.shape
        px_area_mm2 = _effective_512_pixel_area_mm2(orig_h, orig_w, dy, dx)

        mask_volume_ml: float | None = None
        peak_area_cm2: float | None = None
        if stage1.segmentation_probs is not None:
            # Combine `any` channel with max across subtype channels so no localized bleed is missed.
            any_mask_prob = np.maximum(
                stage1.segmentation_probs[:, any_idx],
                stage1.segmentation_probs[:, : len(SUBTYPES)].max(axis=1),
            )
            bin_mask = any_mask_prob >= self.mask_threshold
            voxel_counts_per_slice = bin_mask.sum(axis=(1, 2))
            total_voxels = int(voxel_counts_per_slice.sum())
            mask_volume_ml = float(total_voxels * px_area_mm2 * dz / 1000.0)
            peak_area_cm2 = float(int(voxel_counts_per_slice.max()) * px_area_mm2 / 100.0)
            if total_voxels > 0:
                peak_slice_idx = int(np.argmax(voxel_counts_per_slice))

        # 2. Optional neural Stage-2 predictions (trained on MIRA/PhysioNet volumes + CQ500 MLS/ME).
        mass_effect_prob: float | None = None
        midline_shift_prob: float | None = None
        neural_severity_probs: dict[str, float] | None = None
        neural_volume_ml: float | None = None

        if self.neural_head is not None:
            emb = torch.from_numpy(stage1.pooled_features).float().unsqueeze(0).to(self.device)
            s_log = torch.from_numpy(stage1.slice_logits).float().unsqueeze(0).to(self.device)
            pos = torch.linspace(0.0, 1.0, steps=total_slices, device=self.device).unsqueeze(0)
            vmask = torch.ones((1, total_slices), dtype=torch.bool, device=self.device)
            lv = torch.tensor([[np.log1p(volume.voxel_volume_ml * 1000.0)]], dtype=torch.float32, device=self.device)
            out = self.neural_head(emb, s_log, pos, vmask, lv)
            tier_p = torch.softmax(out["severity_tier_logits"][0], dim=-1).cpu().numpy()
            neural_severity_probs = {
                "MILD": float(tier_p[0]),
                "MODERATE": float(tier_p[1]),
                "SEVERE / CRITICAL": float(tier_p[2]),
            }
            neural_volume_ml = float(np.expm1(max(float(out["log_volume_ml"][0].cpu()), 0.0)))
            crit_p = torch.sigmoid(out["critical_logits"][0]).cpu().numpy()
            mass_effect_prob = float(crit_p[0])
            midline_shift_prob = float(crit_p[1])

        est_vol_ml = neural_volume_ml if neural_volume_ml is not None else mask_volume_ml
        ivh_present = "intraventricular" in stage1.detected_subtypes
        multi_compartment = stage1.multiple_subtypes

        # 3. Transparent radiological severity grading rules.
        reasons: list[str] = []
        grade_level = 1  # start at MILD when hemorrhage is present

        if est_vol_ml is not None:
            vol_note = (
                "calibrated neural estimate"
                if neural_volume_ml is not None
                else "localization-map estimate (not yet volumetrically calibrated)"
            )
            if est_vol_ml >= self.severe_min_ml:
                grade_level = max(grade_level, 3)
                reasons.append(
                    f"Large estimated hemorrhage burden: ~{est_vol_ml:.1f} mL ({vol_note}; "
                    f"exceeds the {self.severe_min_ml:.0f} mL high-risk ICH Score cutoff)."
                )
            elif est_vol_ml >= self.mild_max_ml:
                grade_level = max(grade_level, 2)
                reasons.append(
                    f"Moderate estimated hemorrhage burden: ~{est_vol_ml:.1f} mL ({vol_note}; "
                    f"{self.mild_max_ml:.0f}–{self.severe_min_ml:.0f} mL range)."
                )
            else:
                reasons.append(
                    f"Small/localized estimated hemorrhage burden: ~{est_vol_ml:.1f} mL ({vol_note}; "
                    f"<{self.mild_max_ml:.0f} mL)."
                )
        else:
            # Fallback using slice-extent when segmentation was disabled.
            if affected_frac >= 0.45:
                grade_level = max(grade_level, 3)
            elif affected_frac >= 0.20:
                grade_level = max(grade_level, 2)

        reasons.append(
            f"Involves {affected_slices} of {total_slices} CT slices ({affected_frac*100:.0f}% of scan extent)."
        )

        if ivh_present:
            grade_level = max(grade_level, 2)
            reasons.append(
                "Intraventricular extension (IVH) detected — an independent severity factor in the clinical ICH Score."
            )

        if multi_compartment:
            grade_level = max(grade_level, 2)
            if len(stage1.detected_subtypes) >= 3 or (ivh_present and est_vol_ml is not None and est_vol_ml >= self.mild_max_ml):
                grade_level = max(grade_level, 3)
            reasons.append(
                f"Multi-compartment bleed: {len(stage1.detected_subtypes)} subtypes detected "
                f"({', '.join(stage1.detected_subtypes)})."
            )

        if mass_effect_prob is not None and mass_effect_prob >= 0.5:
            grade_level = max(grade_level, 3)
            reasons.append(f"Neural severity head flagged Mass Effect ({mass_effect_prob*100:.1f}%).")
        if midline_shift_prob is not None and midline_shift_prob >= 0.5:
            grade_level = max(grade_level, 3)
            reasons.append(f"Neural severity head flagged Midline Shift ({midline_shift_prob*100:.1f}%).")

        # Escalate if scan has widespread slice involvement (>50% of slices) alongside positive bleed.
        if affected_frac >= 0.50 and total_slices >= 10:
            grade_level = max(grade_level, 3)
            reasons.append("Widespread craniocaudal involvement (≥50% of slices positive).")

        grade_map = {0: "NONE", 1: "MILD", 2: "MODERATE", 3: "SEVERE / CRITICAL"}
        grade = grade_map[grade_level]

        # 4. Honest clinical & scientific caveats (essential for medical AI safety!).
        caveats: list[str] = []
        if "subarachnoid" in stage1.detected_subtypes or "epidural" in stage1.detected_subtypes:
            caveats.append(
                "Clinical alert: Subarachnoid (SAH) and epidural (EDH) hemorrhages can be acutely "
                "life-threatening even at small volumes (<10 mL). Never rely on volumetric grade alone."
            )
        if neural_volume_ml is None:
            caveats.append(
                "Estimated volume is derived from Stage-1 localization maps (not a calibrated 3D "
                "volumetric segmentation model yet). Train/attach the Stage-2 MIRA+PhysioNet checkpoint "
                "for calibrated mL volume and CQ500 Mass Effect / Midline Shift predictions."
            )
        if not volume.spacing_verified:
            caveats.append(
                "CT voxel spacing metadata was incomplete; physical volume (mL) is approximate."
            )
        if stage1.uncertain:
            caveats.append(
                "Stage-1 detection was flagged UNCERTAIN; treat this severity estimate as provisional."
            )
        caveats.append(
            "Radiological CT severity is NOT a complete clinical prognosis. Full clinical scoring "
            "(e.g. Hemphill ICH Score) also requires patient age, Glasgow Coma Scale (GCS), and exam."
        )

        vol_str = f" (~{est_vol_ml:.1f} mL est.)" if est_vol_ml is not None else ""
        summary = (
            f"CT Radiological Severity: {grade}{vol_str} across {affected_slices}/{total_slices} slices."
        )

        return SeverityResult(
            grade=grade,
            grade_level=grade_level,
            summary=summary,
            estimated_volume_ml=round(est_vol_ml, 2) if est_vol_ml is not None else None,
            volume_is_calibrated=neural_volume_ml is not None,
            affected_slices=affected_slices,
            total_slices=total_slices,
            affected_slice_fraction=round(affected_frac, 4),
            peak_slice_index=peak_slice_idx,
            peak_slice_area_cm2=round(peak_area_cm2, 2) if peak_area_cm2 is not None else None,
            ivh_present=ivh_present,
            multi_compartment=multi_compartment,
            detected_subtypes=list(stage1.detected_subtypes),
            mass_effect_prob=round(mass_effect_prob, 4) if mass_effect_prob is not None else None,
            midline_shift_prob=round(midline_shift_prob, 4) if midline_shift_prob is not None else None,
            neural_severity_probs=neural_severity_probs,
            mode="neural_and_quantitative" if self.neural_head is not None else "quantitative_radiological",
            reasons=reasons,
            clinical_caveats=caveats,
        )
