"""Unified medical-image I/O, Hounsfield Unit conversion, CT windowing, and visualization.

Every entry point (training, evaluation, CLI, and the Gradio web app) uses THIS module
so preprocessing is 100% identical between training and inference.

Supported inputs:
    1. A folder containing a DICOM series (`*.dcm`)
    2. A list of individual `.dcm` files uploaded together
    3. A `.zip` archive containing a DICOM series (handles nested folders & zip-slip safety)
    4. A NIfTI 3D brain CT volume (`.nii` or `.nii.gz`)
"""

from __future__ import annotations

import shutil
import tempfile
import warnings
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

# RSNA 2019 anonymized DICOMs replace numeric UIDs with "ID_xxxx", triggering harmless pydicom warnings.
warnings.filterwarnings("ignore", message="Invalid value for VR UI", module="pydicom")

# Standard neuroradiology CT windows: (center / level, width) in Hounsfield Units (HU).
CT_WINDOWS: dict[str, tuple[float, float]] = {
    "brain": (40.0, 80.0),      # soft brain parenchyma & acute blood (0 to 80 HU)
    "subdural": (80.0, 200.0),  # subdural/epidural bleeds near skull (-20 to 180 HU)
    "bone": (600.0, 2800.0),    # skull fractures & dense calcifications (-800 to 2000 HU)
}


@dataclass
class CTVolume:
    """Standardized 3D head CT volume in Hounsfield Units (HU), ordered inferior-to-superior."""

    hu: np.ndarray                                # shape (D, H, W), dtype float32
    spacing_mm: tuple[float, float, float]        # (dz, dy, dx) in millimeters
    spacing_verified: bool                        # True if read from real DICOM/NIfTI metadata
    source_format: str                            # 'dicom_series' | 'dicom_single' | 'nifti'
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def num_slices(self) -> int:
        return int(self.hu.shape[0])

    @property
    def voxel_volume_ml(self) -> float:
        """Physical volume of one voxel in milliliters (1 mL = 1,000 mm^3)."""
        dz, dy, dx = self.spacing_mm
        return float((dz * dy * dx) / 1000.0)


def apply_ct_window(
    hu_array: np.ndarray,
    center: float,
    width: float,
    *,
    to_uint8: bool = False,
) -> np.ndarray:
    """Clip HU values to [center - width/2, center + width/2] and scale to [0, 1] (or 0-255)."""
    lower = center - width / 2.0
    upper = center + width / 2.0
    clipped = np.clip(hu_array.astype(np.float32, copy=False), lower, upper)
    scaled = (clipped - lower) / (width + 1e-6)
    if to_uint8:
        return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    return scaled


def render_ct_slice_rgb(hu_slice: np.ndarray, window_mode: str = "brain") -> np.ndarray:
    """Render a 2D HU slice into an RGB uint8 image for human viewing.

    Args:
        hu_slice: 2D array in Hounsfield Units.
        window_mode: One of `'brain'`, `'subdural'`, `'bone'`, or `'3window'` (RGB composite).
    """
    mode = window_mode.lower().strip()
    if mode == "3window":
        r = apply_ct_window(hu_slice, *CT_WINDOWS["brain"], to_uint8=True)
        g = apply_ct_window(hu_slice, *CT_WINDOWS["subdural"], to_uint8=True)
        b = apply_ct_window(hu_slice, *CT_WINDOWS["bone"], to_uint8=True)
        return np.stack([r, g, b], axis=-1)
    if mode not in CT_WINDOWS:
        raise ValueError(f"Unknown window_mode {window_mode!r}; expected {list(CT_WINDOWS) + ['3window']}.")
    gray = apply_ct_window(hu_slice, *CT_WINDOWS[mode], to_uint8=True)
    return np.stack([gray, gray, gray], axis=-1)


def center_crop_or_pad_2d(image: np.ndarray, size: int = 512, large_threshold: int = 640) -> np.ndarray:
    """Match the exact spatial geometry used by the Stage-1 model (512x512).

    If either dimension exceeds `large_threshold`, resize with area interpolation.
    Otherwise center-crop or zero-pad to `(size, size)`.
    """
    h, w = image.shape[:2]
    if h > large_threshold or w > large_threshold:
        return cv2.resize(image.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    top = max((h - size) // 2, 0)
    left = max((w - size) // 2, 0)
    cropped = image[top : top + size, left : left + size]
    pad_h = size - cropped.shape[0]
    pad_w = size - cropped.shape[1]
    pad_spec = [(pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)]
    if cropped.ndim == 3:
        pad_spec.append((0, 0))
    return np.pad(cropped, pad_spec, mode="constant", constant_values=0)


def overlay_heatmap_on_ct(
    hu_slice: np.ndarray,
    prob_map_512: np.ndarray | None,
    *,
    window_mode: str = "brain",
    threshold: float = 0.25,
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay a 512x512 probability heatmap + contour onto a windowed CT slice (512x512 RGB)."""
    hu_512 = center_crop_or_pad_2d(hu_slice, size=512)
    base_rgb = render_ct_slice_rgb(hu_512, window_mode=window_mode)
    if prob_map_512 is None:
        return base_rgb

    prob = np.asarray(prob_map_512, dtype=np.float32)
    if prob.shape != (512, 512):
        prob = cv2.resize(prob, (512, 512), interpolation=cv2.INTER_LINEAR)

    mask = prob >= threshold
    if not np.any(mask):
        return base_rgb

    # Map [threshold, 1.0] -> [0, 255] with a clean warm colormap (COLORMAP_TURBO -> RGB).
    norm = np.clip((prob - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    blended = base_rgb.copy().astype(np.float32)
    weight = (alpha * (0.35 + 0.65 * norm))[..., None] * mask[..., None]
    blended = blended * (1.0 - weight) + heat_rgb.astype(np.float32) * weight
    out = np.clip(blended, 0, 255).astype(np.uint8)

    # Draw crisp yellow contour around highlighted hemorrhage region.
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, (255, 230, 60), thickness=1)
    return out


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a ZIP safely while preventing zip-slip path traversal attacks."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (dest_dir / info.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe path in ZIP archive: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _read_single_dicom_hu(path: Path) -> tuple[np.ndarray, dict] | None:
    """Read one DICOM file into a 2D float32 HU array + geometry metadata."""
    import pydicom

    try:
        ds = pydicom.dcmread(str(path), force=True)
    except Exception:
        return None
    if not hasattr(ds, "PixelData"):
        return None

    # Skip scout / localizer images when flagged in ImageType.
    img_type = [str(x).upper() for x in getattr(ds, "ImageType", [])]
    if any(tok in img_type for tok in ("LOCALIZER", "SCOUT")):
        return None

    try:
        arr = ds.pixel_array.astype(np.float32)
    except Exception:
        return None

    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        return None

    slope_raw = getattr(ds, "RescaleSlope", None)
    intercept_raw = getattr(ds, "RescaleIntercept", None)
    rescale_present = slope_raw is not None and intercept_raw is not None
    slope = float(slope_raw) if slope_raw is not None else 1.0
    intercept = float(intercept_raw) if intercept_raw is not None else 0.0
    hu = arr * slope + intercept

    ipp = getattr(ds, "ImagePositionPatient", None)
    iop = getattr(ds, "ImageOrientationPatient", None)
    z_proj: float | None = None
    if ipp is not None and len(ipp) >= 3:
        ipp_vec = np.array([float(ipp[0]), float(ipp[1]), float(ipp[2])], dtype=np.float64)
        if iop is not None and len(iop) >= 6:
            row_cos = np.array([float(iop[0]), float(iop[1]), float(iop[2])], dtype=np.float64)
            col_cos = np.array([float(iop[3]), float(iop[4]), float(iop[5])], dtype=np.float64)
            normal = np.cross(row_cos, col_cos)
            z_proj = float(np.dot(ipp_vec, normal))
        else:
            z_proj = float(ipp_vec[2])

    px = getattr(ds, "PixelSpacing", None)
    dy = float(px[0]) if px is not None and len(px) >= 2 else None
    dx = float(px[1]) if px is not None and len(px) >= 2 else None
    thickness = getattr(ds, "SliceThickness", None)
    thickness_f = float(thickness) if thickness is not None else None
    inst_num = getattr(ds, "InstanceNumber", None)
    inst_i = int(inst_num) if inst_num is not None else None

    meta = {
        "path": str(path),
        "sop_uid": str(getattr(ds, "SOPInstanceUID", path.stem)),
        "series_uid": str(getattr(ds, "SeriesInstanceUID", "unknown_series")),
        "study_uid": str(getattr(ds, "StudyInstanceUID", "")),
        "modality": str(getattr(ds, "Modality", "UNKNOWN")),
        "series_description": str(getattr(ds, "SeriesDescription", "")),
        "z_proj": z_proj,
        "instance_number": inst_i,
        "dy": dy,
        "dx": dx,
        "slice_thickness": thickness_f,
        "rescale_present": rescale_present,
    }
    return hu, meta


def load_dicom_files(file_paths: Sequence[str | Path]) -> CTVolume:
    """Load one or more DICOM files, pick the primary series, sort physically, convert to HU."""
    warnings: list[str] = []
    loaded: list[tuple[np.ndarray, dict]] = []
    skipped = 0

    for p in file_paths:
        path = Path(p)
        if not path.is_file() or path.name.startswith("."):
            continue
        item = _read_single_dicom_hu(path)
        if item is None:
            skipped += 1
        else:
            loaded.append(item)

    if not loaded:
        raise ValueError("No readable 2D CT DICOM slices were found in the uploaded input.")

    # Group by SeriesInstanceUID; if multiple series exist, pick the largest CT series.
    by_series: dict[str, list[tuple[np.ndarray, dict]]] = defaultdict(list)
    for item in loaded:
        by_series[item[1]["series_uid"]].append(item)

    if len(by_series) > 1:
        # Prefer series with Modality == CT and highest slice count (typical axial brain series).
        def _series_score(kv):
            items = kv[1]
            is_ct = 1 if items[0][1]["modality"].upper() == "CT" else 0
            desc = items[0][1]["series_description"].lower()
            is_bone_only = 1 if ("bone" in desc and "brain" not in desc) else 0
            return (is_ct, -is_bone_only, len(items))

        chosen_uid, series_items = max(by_series.items(), key=_series_score)
        warnings.append(
            f"Multiple DICOM series ({len(by_series)}) detected; automatically selected "
            f"series {chosen_uid!r} ({len(series_items)} slices)."
        )
    else:
        chosen_uid, series_items = next(iter(by_series.items()))

    # Sort slices physically (projected ImagePositionPatient), falling back to InstanceNumber.
    has_z = all(item[1]["z_proj"] is not None for item in series_items)
    if has_z:
        series_items.sort(key=lambda it: it[1]["z_proj"])
        # Deduplicate exact duplicate slice positions.
        deduped = []
        seen_z = set()
        for it in series_items:
            z_key = round(it[1]["z_proj"], 3)
            if z_key not in seen_z:
                seen_z.add(z_key)
                deduped.append(it)
        if len(deduped) < len(series_items):
            warnings.append(f"Removed {len(series_items) - len(deduped)} duplicate slice position(s).")
        series_items = deduped
    else:
        series_items.sort(
            key=lambda it: (
                it[1]["instance_number"] if it[1]["instance_number"] is not None else 0,
                it[1]["path"],
            )
        )
        warnings.append(
            "ImagePositionPatient missing on some slices; fell back to InstanceNumber sorting."
        )

    # Ensure consistent 2D shape across slices.
    target_h = int(np.median([it[0].shape[0] for it in series_items]))
    target_w = int(np.median([it[0].shape[1] for it in series_items]))
    slices = []
    for arr, _ in series_items:
        if arr.shape != (target_h, target_w):
            arr = cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        slices.append(arr)
    volume_hu = np.stack(slices, axis=0).astype(np.float32)

    # Compute true physical voxel spacing (dz, dy, dx) in mm.
    dys = [it[1]["dy"] for it in series_items if it[1]["dy"] is not None and it[1]["dy"] > 0]
    dxs = [it[1]["dx"] for it in series_items if it[1]["dx"] is not None and it[1]["dx"] > 0]
    thicknesses = [
        it[1]["slice_thickness"]
        for it in series_items
        if it[1]["slice_thickness"] is not None and it[1]["slice_thickness"] > 0
    ]

    z_diffs = []
    if has_z and len(series_items) >= 2:
        zs = [it[1]["z_proj"] for it in series_items]
        z_diffs = [abs(zs[i + 1] - zs[i]) for i in range(len(zs) - 1) if abs(zs[i + 1] - zs[i]) > 0.05]

    spacing_verified = bool(dys and dxs and (z_diffs or thicknesses))
    dy = float(np.median(dys)) if dys else 0.5
    dx = float(np.median(dxs)) if dxs else 0.5
    if z_diffs:
        dz = float(np.median(z_diffs))
    elif thicknesses:
        dz = float(np.median(thicknesses))
    else:
        dz = 5.0

    if not spacing_verified:
        warnings.append(
            "Physical voxel spacing metadata was incomplete; volume estimate uses fallback spacing "
            f"({dz:.2f} x {dy:.2f} x {dx:.2f} mm) and should be interpreted with caution."
        )

    modalities = {it[1]["modality"].upper() for it in series_items}
    if "CT" not in modalities:
        warnings.append(f"DICOM Modality is {sorted(modalities)}, not CT. Results may be invalid.")
    if not all(it[1]["rescale_present"] for it in series_items):
        warnings.append("RescaleSlope/RescaleIntercept missing on some slices; HU scaling assumed 1/0.")
    if len(series_items) == 1:
        warnings.append(
            "Single DICOM slice uploaded. 2.5D neighbor context and full-exam volumetric severity "
            "require a complete multi-slice CT series."
        )

    vol = CTVolume(
        hu=volume_hu,
        spacing_mm=(dz, dy, dx),
        spacing_verified=spacing_verified,
        source_format="dicom_single" if len(series_items) == 1 else "dicom_series",
        metadata={
            "series_uid": chosen_uid,
            "modality": sorted(modalities),
            "num_slices": len(series_items),
            "skipped_files": skipped,
            "sorted_sop_uids": [it[1]["sop_uid"] for it in series_items],
            "shape_dhw": list(volume_hu.shape),
            "spacing_mm_zyx": [round(dz, 3), round(dy, 3), round(dx, 3)],
            "hu_min": float(np.min(volume_hu)),
            "hu_max": float(np.max(volume_hu)),
        },
        warnings=warnings,
    )
    validate_ct_volume(vol)
    return vol


def load_nifti_volume(nifti_path: str | Path) -> CTVolume:
    """Load a NIfTI (.nii / .nii.gz) head CT volume, reorient to LPS (D, H, W), extract spacing."""
    import nibabel as nib

    nifti_path = Path(nifti_path)
    img = nib.load(str(nifti_path))
    if img.ndim == 4 and img.shape[-1] == 1:
        img = nib.Nifti1Image(img.get_fdata()[..., 0], img.affine, img.header)
    if img.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI volume, got shape {img.shape}.")

    # Reorient to canonical LPS (Left, Posterior, Superior) so axial slices match DICOM layout.
    orig_ornt = nib.io_orientation(img.affine)
    target_ornt = nib.orientations.axcodes2ornt(("L", "P", "S"))
    transform = nib.orientations.ornt_transform(orig_ornt, target_ornt)
    reoriented = img.as_reoriented(transform)

    # Nibabel stores (X=L, Y=P, Z=S); transpose to (D=Z, H=Y, W=X) to match DICOM convention.
    data_xyz = np.asarray(reoriented.get_fdata(dtype=np.float32), dtype=np.float32)
    volume_dhw = np.ascontiguousarray(np.transpose(data_xyz, (2, 1, 0)))

    zooms = reoriented.header.get_zooms()[:3]  # (dx, dy, dz)
    dx, dy, dz = float(zooms[0]), float(zooms[1]), float(zooms[2])
    spacing_verified = all(z > 0 for z in (dx, dy, dz))
    if not spacing_verified:
        dx, dy, dz = 0.5, 0.5, 5.0

    warnings: list[str] = []
    if not spacing_verified:
        warnings.append("NIfTI header had invalid voxel zooms; using fallback spacing.")

    vol = CTVolume(
        hu=volume_dhw,
        spacing_mm=(dz, dy, dx),
        spacing_verified=spacing_verified,
        source_format="nifti",
        metadata={
            "filename": nifti_path.name,
            "num_slices": int(volume_dhw.shape[0]),
            "shape_dhw": list(volume_dhw.shape),
            "spacing_mm_zyx": [round(dz, 3), round(dy, 3), round(dx, 3)],
            "hu_min": float(np.nanmin(volume_dhw)),
            "hu_max": float(np.nanmax(volume_dhw)),
        },
        warnings=warnings,
    )
    validate_ct_volume(vol)
    return vol


def validate_ct_volume(vol: CTVolume) -> None:
    """Run basic CT quality checks and append honest warnings when inputs look unusual."""
    if not np.isfinite(vol.hu).all():
        vol.hu = np.nan_to_num(vol.hu, nan=-1024.0, posinf=3071.0, neginf=-1024.0)
        vol.warnings.append("Non-finite voxel values (NaN/Inf) were replaced with air (-1024 HU).")

    hu_min, hu_max = float(vol.hu.min()), float(vol.hu.max())
    if hu_min >= 0.0 and hu_max <= 255.0:
        vol.warnings.append(
            "Pixel values are in [0, 255]. This looks like a pre-windowed 8-bit image rather than "
            "raw CT Hounsfield Units (typically -1000 to +3000 HU); predictions may be unreliable."
        )
    if vol.num_slices < 8 and vol.source_format != "dicom_single":
        vol.warnings.append(
            f"Only {vol.num_slices} slices detected. A typical axial head CT has 20–60 slices."
        )


def load_ct_input(input_source: str | Path | Sequence[str | Path]) -> CTVolume:
    """Load any supported CT examination input (folder, list of files, ZIP, or NIfTI)."""
    if isinstance(input_source, (list, tuple)):
        paths = [Path(p) for p in input_source]
        if len(paths) == 1:
            return load_ct_input(paths[0])
        # Multiple uploaded files: either DICOMs or a single NIfTI among them.
        niftis = [p for p in paths if p.name.lower().endswith((".nii", ".nii.gz"))]
        if niftis:
            return load_nifti_volume(niftis[0])
        zips = [p for p in paths if p.name.lower().endswith(".zip")]
        if zips:
            return load_ct_input(zips[0])
        return load_dicom_files(paths)

    path = Path(input_source)
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    if path.is_dir():
        niftis = sorted(
            [p for p in path.rglob("*") if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz"))]
        )
        dcms = sorted(
            [p for p in path.rglob("*") if p.is_file() and not p.name.startswith(".") and not p.name.lower().endswith((".nii", ".nii.gz", ".csv", ".json", ".txt", ".md"))]
        )
        if dcms:
            return load_dicom_files(dcms)
        if niftis:
            return load_nifti_volume(niftis[0])
        raise ValueError(f"No DICOM or NIfTI files found in directory: {path}")

    lname = path.name.lower()
    if lname.endswith((".nii", ".nii.gz")):
        return load_nifti_volume(path)

    if lname.endswith(".zip"):
        with tempfile.TemporaryDirectory(prefix="ich_ct_zip_") as tmp:
            tmp_dir = Path(tmp)
            _safe_extract_zip(path, tmp_dir)
            return load_ct_input(tmp_dir)

    # Otherwise assume a single DICOM file (even without .dcm extension).
    return load_dicom_files([path])
