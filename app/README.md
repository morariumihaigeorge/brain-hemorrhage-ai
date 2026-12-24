# Web Application

`app/app.py` is a complete **Gradio** web application accepting **DICOM series** (`.zip` or multiple
`.dcm` files) and **NIfTI** (`.nii` / `.nii.gz`) brain CT scans.

It displays:
- **Stage 1:** Detection verdict (`DETECTED` / `NOT DETECTED` / `UNCERTAIN — NEEDS REVIEW`), all 5
  subtype bars, calibration status pill, and multi-subtype badge.
- **Stage 2:** Radiological Severity (`NONE` / `MILD` / `MODERATE` / `SEVERE / CRITICAL`),
  estimated volume (mL), affected slice count, peak slice area, IVH/multi-compartment flags,
  Mass Effect / Midline Shift (when trained Stage-2 head is attached), plain-English severity
  reasoning, and clinical safety caveats.
- **Interactive CT Viewer:** Brain / Subdural / Bone / 3-Window RGB selector, slice slider (auto-jumps
  to peak suspicious slice), hemorrhage highlight overlay, per-slice probability timeline, and
  downloadable JSON report.

See [`README_HF_SPACE.md`](README_HF_SPACE.md) to host it publicly for free on Hugging Face Spaces.
