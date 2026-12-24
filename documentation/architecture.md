# Architecture & Engineering Decisions

Updated: **2026-12-24** (Stage 1 + Stage 2 Severity system implemented & verified).

## 1. Why We Replaced `cs281-rsna-hemorrhage-project` With `ianpan/ct-head-hemorrhage-detection`

During our Phase 0.5 audit, we inspected every file in `philippemnoel/cs281-rsna-hemorrhage-project`:
- **No pretrained weights** exist in that repo (cannot be fine-tuned).
- **Binary only** (`any` hemorrhage yes/no) — discards all 5 hemorrhage subtypes.
- **Broken 2019 TensorFlow 1.x / Keras code** with hardcoded Windows paths and a preprocessing bug (applying HU windowing formulas to 8-bit 0–255 PNGs, plus truncating every scan to the middle 24 slices at 128×128).
- **No open-source license file.**

We retained the strong architectural principle (CNN per slice + Bidirectional RNN across ordered slices) and adopted **[`ianpan/ct-head-hemorrhage-detection`](https://huggingface.co/ianpan/ct-head-hemorrhage-detection)** (**MIT License**, 161 MB total, PyTorch + `timm` + `.safetensors`) as our pretrained Stage-1 base model.

## 2. Two-Stage System Design

```mermaid
flowchart TD
    A["Input: DICOM Series (folder / .zip / multi-.dcm) or NIfTI (.nii/.nii.gz)"] --> B["ich_ai.preprocessing.ct_io\nPhysical z-sorting, HU conversion, voxel spacing (dz, dy, dx), QA checks"]
    B --> C["9-Channel 2.5D Slabs (512x512)\n3 adjacent slices [k-1, k, k+1] x 3 CT windows (Brain 40/80, Subdural 80/200, Bone 600/2800)"]
    C --> D["Stage 1a: Shared MaxViT-Tiny Encoder\n-> 512-D pooled slice embeddings + multiscale feature pyramid"]
    D --> E["Stage 1b: 2-Layer Bidirectional GRU + Class Attention\n(fine-tunable on RSNA S3 subset via scripts/finetune_stage1.py)"]
    D --> F["Stage 1c: 5-Fold DeepLabV3+ Localization Decoders\n-> per-slice hemorrhage heatmaps (6 x 512 x 512)"]
    E --> G["Per-Class Temperature Scaling + Operating Thresholds + Uncertainty Band\n-> DETECTED / NOT DETECTED / UNCERTAIN + 5 Subtypes + Multiple Types"]
    G --> H{"Hemorrhage Detected?"}
    H -- "No" --> I["Stage 2: Severity = NONE"]
    H -- "Yes / Uncertain" --> J["Stage 2: RadiologicalSeverityAssessor\n• Physical 3D volume (mL) from mask x spacing\n• Affected slice extent & peak slice area (cm²)\n• IVH extension & multi-compartment flags\n• Optional SeveritySequenceHead (calibrated mL + Mass Effect + Midline Shift)"]
    F --> J
    J --> K["Final Output: MILD / MODERATE / SEVERE-CRITICAL\n+ Transparent Evidence Breakdown + Clinical Caveats + Interactive Web Viewer"]
```

## 3. Stage-2 Severity Scientific Basis

- **Confidence score ≠ clinical severity.** Stage 2 never maps Stage-1 confidence directly to severity.
- **Volumetric tiers** follow the validated clinical **Hemphill ICH Score** (*Stroke* 2001):
  - **Mild:** `< 10 mL`, single compartment, no IVH, no mass effect / midline shift.
  - **Moderate:** `10–30 mL`, OR intraventricular extension (IVH), OR multi-compartment bleed.
  - **Severe / Critical:** `≥ 30 mL`, OR Mass Effect / Midline Shift detected, OR widespread involvement (≥ 50% of slices) / multi-compartment + IVH.
- **Safety caveat:** Even small-volume **SAH** (e.g., aneurysmal rupture) or **EDH** (rapidly expanding arterial bleed) can be acutely life-threatening; the system always prints an explicit warning whenever SAH or EDH is detected regardless of volumetric tier.
- **Trainable neural Stage-2 head (`SeveritySequenceHead`):** Takes `(D, 512)` Stage-1 embeddings + `(D, 6)` slice logits + normalized slice position + physical voxel volume and trains with masked multi-task losses on real radiologist ground truth (MIRA Dataset 11, PhysioNet CT-ICH, Seg-CQ500 volumes; CQ500 Mass Effect & Midline Shift).

## 4. Checkpoint & Preservation Format

- All weights saved in **`.safetensors`** (safe, zero arbitrary code execution).
- Calibration parameters saved in human-readable **`calibration.json`** with explicit `is_calibrated: true|false` flag.
- Containerized via **`Dockerfile`** for 5–10 year reproducibility independent of Colab.
