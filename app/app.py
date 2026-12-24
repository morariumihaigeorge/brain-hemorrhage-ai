"""Web Application: AI-Powered Brain CT Intracranial Hemorrhage Detection, Subtype & Severity System.

Run locally or in Google Colab:
    python app/app.py                   # local server on http://0.0.0.0:7860
    python app/app.py --share           # creates a temporary public *.gradio.live URL

Deploy permanently for FREE on Hugging Face Spaces:
    See `app/README_HF_SPACE.md` for the 2-minute deployment instructions.
    Model weights are downloaded at startup from Hugging Face Hub and are NEVER
    committed to git.

Optional environment variables to plug in your fine-tuned checkpoints:
    ICH_BASE_REPO        (default: ianpan/ct-head-hemorrhage-detection)
    ICH_SEQUENCE_CKPT    (path to fine-tuned sequence_finetuned.safetensors)
    ICH_CALIBRATION_PATH (path to calibration.json)
    ICH_SEVERITY_CKPT    (path to stage2_severity.safetensors)
"""

from __future__ import annotations

import argparse
import html
import json
import os
import tempfile
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np

from ich_ai import CLASS_NAMES, SUBTYPES, SUBTYPE_DISPLAY_NAMES
from ich_ai.evaluation.metrics import plot_slice_timeline
from ich_ai.inference.pipeline import AnalysisOutput, ICHAnalysisPipeline
from ich_ai.preprocessing.ct_io import (
    center_crop_or_pad_2d,
    overlay_heatmap_on_ct,
    render_ct_slice_rgb,
)

_PIPELINE_CACHE: dict[str, ICHAnalysisPipeline] = {}


def get_pipeline(load_segmentation: bool = True) -> ICHAnalysisPipeline:
    """Lazy-load and cache the Stage 1 + Stage 2 pipeline so weights load only once."""
    key = f"seg={load_segmentation}"
    if key not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[key] = ICHAnalysisPipeline(
            base_repo=os.environ.get("ICH_BASE_REPO", "ianpan/ct-head-hemorrhage-detection"),
            sequence_checkpoint=os.environ.get("ICH_SEQUENCE_CKPT") or None,
            calibration_path=os.environ.get("ICH_CALIBRATION_PATH") or None,
            severity_checkpoint=os.environ.get("ICH_SEVERITY_CKPT") or None,
            load_segmentation=load_segmentation,
        )
    return _PIPELINE_CACHE[key]


def _render_verdict_html(res: AnalysisOutput) -> str:
    s1 = res.stage1
    s2 = res.severity

    if s1.verdict == "DETECTED":
        bg, border, badge = "#fef2f2", "#dc2626", "#b91c1c"
    elif s1.verdict.startswith("UNCERTAIN"):
        bg, border, badge = "#fffbeb", "#d97706", "#b45309"
    else:
        bg, border, badge = "#ecfdf5", "#16a34a", "#15803d"

    sev_colors = {
        "NONE": ("#f3f4f6", "#374151"),
        "MILD": ("#fef9c3", "#854d0e"),
        "MODERATE": ("#ffedd5", "#9a3412"),
        "SEVERE / CRITICAL": ("#fee2e2", "#991b1b"),
    }
    sev_bg, sev_fg = sev_colors.get(s2.grade, ("#f3f4f6", "#374151"))

    cal_pill = (
        '<span style="background:#dcfce7;color:#166534;padding:2px 8px;border-radius:999px;font-size:12px;">'
        'Temperature-Calibrated</span>'
        if s1.is_calibrated
        else '<span style="background:#fef3c7;color:#92400e;padding:2px 8px;border-radius:999px;font-size:12px;">'
        'Uncalibrated Model Scores (not clinical probabilities)</span>'
    )

    multi_pill = (
        '<span style="background:#ede9fe;color:#5b21b6;padding:2px 8px;border-radius:999px;font-size:12px;margin-left:6px;">'
        'Multiple Hemorrhage Types</span>'
        if s1.multiple_subtypes
        else ""
    )

    # Stage 1 subtype bars
    rows_html = []
    for st in SUBTYPES:
        pct = s1.series_probs[st] * 100.0
        is_hit = st in s1.detected_subtypes
        bar_col = "#dc2626" if is_hit else "#64748b"
        label = html.escape(SUBTYPE_DISPLAY_NAMES[st])
        tag = " <strong>(DETECTED)</strong>" if is_hit else ""
        rows_html.append(
            f"""
            <div style="margin:7px 0;">
              <div style="display:flex;justify-content:space-between;font-size:13.5px;margin-bottom:2px;">
                <span>{label}{tag}</span>
                <span style="font-weight:600;">{pct:.1f}%</span>
              </div>
              <div style="background:#e2e8f0;height:9px;border-radius:6px;overflow:hidden;">
                <div style="width:{min(max(pct, 0.5), 100):.1f}%;background:{bar_col};height:100%;"></div>
              </div>
            </div>
            """
        )

    # Uncertainty reasons if any
    unc_html = ""
    if s1.uncertainty_reasons:
        items = "".join(f"<li>{html.escape(r)}</li>" for r in s1.uncertainty_reasons)
        unc_html = f"""
        <div style="margin-top:10px;padding:10px 12px;background:#fffbeb;border-left:4px solid #f59e0b;border-radius:6px;font-size:13px;color:#78350f;">
          <strong>Confidence / Quality Notice:</strong>
          <ul style="margin:4px 0 0 18px;padding:0;">{items}</ul>
        </div>
        """

    # Stage 2 severity metrics & explanation
    vol_display = (
        f"{s2.estimated_volume_ml:.1f} mL"
        if s2.estimated_volume_ml is not None
        else "N/A (overlay off)"
    )
    area_display = (
        f"{s2.peak_slice_area_cm2:.1f} cm²"
        if s2.peak_slice_area_cm2 is not None
        else "N/A"
    )
    me_display = f"{s2.mass_effect_prob*100:.1f}%" if s2.mass_effect_prob is not None else "Not attached"
    mls_display = f"{s2.midline_shift_prob*100:.1f}%" if s2.midline_shift_prob is not None else "Not attached"

    reasons_li = "".join(f"<li>{html.escape(r)}</li>" for r in s2.reasons)
    caveats_li = "".join(f"<li>{html.escape(c)}</li>" for c in s2.clinical_caveats)

    return f"""
    <div style="font-family:system-ui,-apple-system,sans-serif;color:#0f172a;">
      <!-- Stage 1 Verdict Banner -->
      <div style="background:{bg};border:2px solid {border};border-radius:12px;padding:16px 18px;margin-bottom:14px;">
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;">
          <div>
            <div style="font-size:12px;letter-spacing:0.06em;text-transform:uppercase;color:#475569;font-weight:600;">
              Stage 1 — Intracranial Hemorrhage Detection
            </div>
            <div style="font-size:24px;font-weight:800;color:{badge};margin-top:2px;">
              {html.escape(s1.verdict)}
            </div>
          </div>
          <div style="text-align:right;">
            <div style="font-size:13px;color:#334155;">Overall ICH Score: <strong>{s1.series_probs['any']*100:.1f}%</strong></div>
            <div style="margin-top:4px;">{cal_pill}{multi_pill}</div>
          </div>
        </div>
        {unc_html}
      </div>

      <!-- Two-column cards: Stage 1 Subtypes + Stage 2 Severity -->
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;">
        <div style="background:#ffffff;border:1px solid #cbd5e1;border-radius:12px;padding:15px 17px;">
          <div style="font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;color:#334155;margin-bottom:8px;">
            Stage 1 — Hemorrhage Subtype Classification
          </div>
          {''.join(rows_html)}
          <div style="font-size:12px;color:#64748b;margin-top:10px;">
            Multi-label probabilities: each subtype is evaluated independently because multiple bleed types can co-occur.
          </div>
        </div>

        <div style="background:#ffffff;border:1px solid #cbd5e1;border-radius:12px;padding:15px 17px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <div style="font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;color:#334155;">
              Stage 2 — Radiological Severity
            </div>
            <span style="background:{sev_bg};color:{sev_fg};font-weight:800;padding:4px 12px;border-radius:999px;font-size:13px;">
              {html.escape(s2.grade)}
            </span>
          </div>

          <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-bottom:10px;font-size:13px;">
            <div style="background:#f8fafc;padding:8px 10px;border-radius:8px;border:1px solid #e2e8f0;">
              <div style="color:#64748b;font-size:11.5px;">Est. Hemorrhage Volume</div>
              <div style="font-weight:700;font-size:15px;">{vol_display}</div>
            </div>
            <div style="background:#f8fafc;padding:8px 10px;border-radius:8px;border:1px solid #e2e8f0;">
              <div style="color:#64748b;font-size:11.5px;">Affected CT Slices</div>
              <div style="font-weight:700;font-size:15px;">{s2.affected_slices} / {s2.total_slices} ({s2.affected_slice_fraction*100:.0f}%)</div>
            </div>
            <div style="background:#f8fafc;padding:8px 10px;border-radius:8px;border:1px solid #e2e8f0;">
              <div style="color:#64748b;font-size:11.5px;">Peak Slice Area / IVH</div>
              <div style="font-weight:700;font-size:14px;">{area_display} · IVH: {'Yes' if s2.ivh_present else 'No'}</div>
            </div>
            <div style="background:#f8fafc;padding:8px 10px;border-radius:8px;border:1px solid #e2e8f0;">
              <div style="color:#64748b;font-size:11.5px;">Mass Effect / Midline Shift</div>
              <div style="font-weight:700;font-size:13.5px;">ME: {me_display} · MLS: {mls_display}</div>
            </div>
          </div>

          <div style="font-size:12.5px;color:#1e293b;">
            <strong>Severity Basis:</strong>
            <ul style="margin:4px 0 8px 18px;padding:0;">{reasons_li}</ul>
          </div>
          <div style="font-size:12px;color:#475569;background:#f8fafc;padding:8px 10px;border-radius:8px;">
            <strong>Important Caveats:</strong>
            <ul style="margin:4px 0 0 16px;padding:0;">{caveats_li}</ul>
          </div>
        </div>
      </div>

      <!-- Processing Metadata Footer -->
      <div style="margin-top:10px;font-size:12px;color:#475569;display:flex;flex-wrap:wrap;gap:14px;">
        <span><strong>Format:</strong> {html.escape(res.volume.source_format)}</span>
        <span><strong>Slices:</strong> {res.volume.num_slices}</span>
        <span><strong>Spacing (z,y,x):</strong> {res.volume.spacing_mm[0]:.2f} × {res.volume.spacing_mm[1]:.2f} × {res.volume.spacing_mm[2]:.2f} mm</span>
        <span><strong>Time:</strong> {res.processing_seconds:.2f}s</span>
        <span><strong>Model:</strong> {html.escape(s1.model_version)}</span>
      </div>
    </div>
    """


def _render_slice_views(
    res: AnalysisOutput | None,
    slice_idx: int,
    window_mode: str,
    overlay_channel: str,
    overlay_threshold: float,
):
    if res is None:
        return None, None, None
    idx = int(np.clip(slice_idx, 0, res.volume.num_slices - 1))
    hu_slice = res.volume.hu[idx]
    orig_rgb = render_ct_slice_rgb(center_crop_or_pad_2d(hu_slice, size=512), window_mode=window_mode)

    prob_map = None
    if res.stage1.segmentation_probs is not None:
        ch_idx = CLASS_NAMES.index(overlay_channel) if overlay_channel in CLASS_NAMES else CLASS_NAMES.index("any")
        prob_map = res.stage1.segmentation_probs[idx, ch_idx]

    overlay_rgb = overlay_heatmap_on_ct(
        hu_slice,
        prob_map,
        window_mode=window_mode,
        threshold=float(overlay_threshold),
    )
    fig = plot_slice_timeline(res.stage1.slice_probs, selected_slice=idx)
    return orig_rgb, overlay_rgb, fig


def run_analysis(files, enable_segmentation: bool, window_mode: str, overlay_channel: str, overlay_threshold: float):
    """Gradio callback: run Stage 1 + Stage 2 on uploaded CT examination."""
    if not files:
        raise gr.Error("Please upload a DICOM series (.zip or multiple .dcm files) or a NIfTI (.nii / .nii.gz) scan.")

    paths = [f.name if hasattr(f, "name") else str(f) for f in (files if isinstance(files, list) else [files])]
    pipeline = get_pipeline(load_segmentation=enable_segmentation)
    res = pipeline.analyze(paths, return_segmentation=enable_segmentation)

    peak_idx = int(res.severity.peak_slice_index)
    summary_html = _render_verdict_html(res)
    orig_img, ov_img, fig = _render_slice_views(
        res, peak_idx, window_mode, overlay_channel, overlay_threshold
    )
    report_dict = res.to_report_dict()

    # Save downloadable JSON report to a unique temporary file (safe for concurrent users).
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="ich_report_", delete=False, encoding="utf-8"
    ) as tmp_f:
        json.dump(report_dict, tmp_f, indent=2)
        tmp_json_path = tmp_f.name

    slider_update = gr.Slider(
        minimum=0,
        maximum=max(res.volume.num_slices - 1, 1),
        value=peak_idx,
        step=1,
        interactive=res.volume.num_slices > 1,
        label=f"Axial CT Slice (0 – {res.volume.num_slices - 1}; peak suspicious slice = {peak_idx})",
    )
    return res, summary_html, slider_update, orig_img, ov_img, fig, report_dict, tmp_json_path


def update_viewer(state, slice_idx, window_mode, overlay_channel, overlay_threshold):
    if state is None:
        return None, None, None
    orig_img, ov_img, fig = _render_slice_views(
        state, int(slice_idx), window_mode, overlay_channel, float(overlay_threshold)
    )
    return orig_img, ov_img, fig


CUSTOM_CSS = """
.research-banner {
    background: #1e293b;
    color: #f8fafc;
    padding: 12px 16px;
    border-radius: 10px;
    border-left: 5px solid #f59e0b;
    font-size: 13.5px;
    margin-bottom: 10px;
}
"""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Brain Hemorrhage AI — Detection, Classification & Severity") as demo:
        analysis_state = gr.State(value=None)

        gr.Markdown(
            """
            # Brain Hemorrhage AI — CT Detection, Subtype Classification & Radiological Severity
            Upload a **non-contrast axial brain CT examination** as a **DICOM series** (`.zip` or multiple `.dcm` files)
            or a **3D NIfTI volume** (`.nii` / `.nii.gz`).
            """
        )
        gr.HTML(
            """
            <div class="research-banner">
              <strong>RESEARCH & EDUCATIONAL USE ONLY.</strong>
              This system is not a certified medical device, has not undergone clinical validation,
              and must <strong>never</strong> be used for patient diagnosis, triage, or treatment decisions.
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                file_input = gr.File(
                    label="Upload Brain CT Examination (.zip DICOM series, multiple .dcm files, or .nii/.nii.gz)",
                    file_count="multiple",
                )
            with gr.Column(scale=1):
                seg_toggle = gr.Checkbox(
                    label="Enable hemorrhage localization overlay & volume estimate (5-fold DeepLabV3+)",
                    value=True,
                )
                analyze_btn = gr.Button("Analyze Brain CT Scan", variant="primary", size="lg")
                download_json = gr.File(label="Download JSON Report", interactive=False)

        summary_output = gr.HTML(
            value="<div style='padding:18px;background:#f8fafc;border:1px dashed #cbd5e1;border-radius:10px;color:#475569;'>"
            "Upload a CT scan above and click <strong>Analyze Brain CT Scan</strong> to run Stage 1 "
            "(Detection + 5-Subtype Classification + Localization) and Stage 2 (Radiological Severity).</div>"
        )

        gr.Markdown("### Interactive CT Slice Viewer & Localization Overlay")
        with gr.Row():
            slice_slider = gr.Slider(minimum=0, maximum=1, value=0, step=1, label="Axial CT Slice", interactive=False)
            window_radio = gr.Radio(
                choices=["brain", "subdural", "bone", "3window"],
                value="brain",
                label="CT Window",
            )
            channel_dropdown = gr.Dropdown(
                choices=list(CLASS_NAMES),
                value="any",
                label="Overlay Channel",
            )
            thr_slider = gr.Slider(
                minimum=0.05, maximum=0.90, value=0.25, step=0.05, label="Overlay Threshold"
            )

        with gr.Row():
            orig_image = gr.Image(label="Original CT Slice (Windowed 512×512)", type="numpy")
            overlay_image = gr.Image(label="Suspected Hemorrhage Highlight Overlay", type="numpy")

        timeline_plot = gr.Plot(label="Per-Slice Probability Profile")

        with gr.Accordion("Detailed Structured JSON Report", open=False):
            json_output = gr.JSON(label="Analysis Output")

        analyze_btn.click(
            fn=run_analysis,
            inputs=[file_input, seg_toggle, window_radio, channel_dropdown, thr_slider],
            outputs=[
                analysis_state,
                summary_output,
                slice_slider,
                orig_image,
                overlay_image,
                timeline_plot,
                json_output,
                download_json,
            ],
        )

        for ctrl in (slice_slider, window_radio, channel_dropdown, thr_slider):
            ctrl.change(
                fn=update_viewer,
                inputs=[analysis_state, slice_slider, window_radio, channel_dropdown, thr_slider],
                outputs=[orig_image, overlay_image, timeline_plot],
            )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Brain Hemorrhage AI Gradio Web App")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    parser.add_argument("--share", action="store_true", help="Create a public *.gradio.live share URL")
    args = parser.parse_args()

    demo = build_app()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
