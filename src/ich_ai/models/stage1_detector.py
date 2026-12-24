"""Stage 1: Brain CT Intracranial Hemorrhage Detection, 5-Subtype Classification & Localization.

Architecture (built on the MIT-licensed `ianpan/ct-head-hemorrhage-detection` backbone):
    1. 2.5D Slice Encoder: MaxViT-Tiny taking 9 channels = 3 adjacent slices (k-1, k, k+1)
       x 3 CT windows (Brain 40/80, Subdural 80/200, Bone 600/2800) at 512x512.
    2. Sequence Model: 2-layer Bidirectional GRU with class-specific attention across all
       ordered slices of the examination, producing context-aware slice & exam predictions.
    3. Localization Branch: 5-fold DeepLabV3+ decoder ensemble sharing the frozen encoder,
       producing per-slice spatial probability heatmaps for all 6 classes.

Extensions added by `brain-hemorrhage-ai`:
    - Seamless loading of fine-tuned sequence checkpoints (`.safetensors`).
    - Explicit per-class temperature scaling & validation-selected operating thresholds.
    - Transparent `is_calibrated` tracking (never misrepresents raw scores as calibrated).
    - Uncertainty flagging when predictions lie near the decision boundary or inputs fail QA.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from ich_ai import CLASS_NAMES, SUBTYPES, __version__
from ich_ai.preprocessing.ct_io import CTVolume

DEFAULT_BASE_REPO = "ianpan/ct-head-hemorrhage-detection"
WINDOW_CENTERS = np.asarray([40.0, 80.0, 600.0], dtype=np.float32)
WINDOW_WIDTHS = np.asarray([80.0, 200.0, 2800.0], dtype=np.float32)
LARGE_IMAGE_RESIZE_THRESHOLD = 640
MAX_SEQUENCE_LENGTH = 64
SLICE_BLEND_ALPHAS = torch.tensor([0.75, 0.75, 0.75, 0.75, 0.75, 1.0], dtype=torch.float32)
SERIES_BLEND_ALPHAS = torch.tensor([0.5, 0.25, 0.5, 1.0, 0.5, 0.5], dtype=torch.float32)


def build_classifier_config():
    from skp.configs import Config
    from skp.configs.defaults import classification_2d_defaults

    cfg = Config()
    classification_2d_defaults(cfg)
    cfg.backbone = "maxvit_tiny_tf_512.in1k"
    cfg.pretrained = False
    cfg.num_input_channels = 9
    cfg.num_classes = 6
    cfg.pool = "avg"
    cfg.dropout = 0.2
    cfg.normalization = "linear"
    cfg.normalization_params = {
        "input_min": 0.0,
        "input_max": 1.0,
        "output_min": -1.0,
        "output_max": 1.0,
    }
    cfg.backbone_img_size = False
    cfg.image_height = 512
    cfg.image_width = 512
    return cfg


def build_segmenter_config():
    from skp.configs import Config
    from skp.configs.defaults import segmentation_2d_defaults

    cfg = Config()
    segmentation_2d_defaults(cfg)
    cfg.backbone = "maxvit_tiny_tf_512.in1k"
    cfg.pretrained = False
    cfg.num_input_channels = 9
    cfg.num_classes = 6
    cfg.normalization = "linear"
    cfg.normalization_params = {
        "input_min": 0.0,
        "input_max": 1.0,
        "output_min": -1.0,
        "output_max": 1.0,
    }
    cfg.backbone_img_size = False
    cfg.image_height = 512
    cfg.image_width = 512
    cfg.decoder_type = "DeepLabV3PlusDecoder"
    cfg.decoder_out_channels = 256
    cfg.decoder_norm_layer = "bn"
    cfg.decoder_act_layer = "relu"
    cfg.decoder_attention_type = None
    cfg.decoder_center_block = False
    cfg.aspp_separable = True
    cfg.aspp_dropout = 0.1
    cfg.atrous_rates = (6, 12, 18, 24)
    cfg.seg_dropout = 0.0
    return cfg


def build_sequence_config():
    from skp.configs import Config

    cfg = Config()
    cfg.feature_dim = 512
    cfg.num_classes = 6
    cfg.sequence_projection_dim = 512
    cfg.sequence_hidden_dim = 256
    cfg.sequence_num_layers = 2
    cfg.sequence_dropout = 0.2
    cfg.sequence_architecture = "gru"
    cfg.attention_dim = 128
    cfg.dropout = 0.2
    cfg.feature_noise_std = 0.02
    cfg.feature_dropout = 0.05
    cfg.slice_feature_dropout = 0.02
    return cfg


def window_hu_slice_512(image: np.ndarray | None) -> np.ndarray:
    """Convert one 2D HU slice into a (3, 512, 512) float32 array in [0, 1]."""
    if image is None:
        return np.zeros((3, 512, 512), dtype=np.float32)
    arr = np.asarray(image, dtype=np.float32)
    h, w = arr.shape
    if h > LARGE_IMAGE_RESIZE_THRESHOLD or w > LARGE_IMAGE_RESIZE_THRESHOLD:
        arr = cv2.resize(arr, (512, 512), interpolation=cv2.INTER_AREA)
        h, w = arr.shape
    top = max((h - 512) // 2, 0)
    left = max((w - 512) // 2, 0)
    arr = arr[top : top + 512, left : left + 512]
    lower = WINDOW_CENTERS - WINDOW_WIDTHS / 2.0
    upper = WINDOW_CENTERS + WINDOW_WIDTHS / 2.0
    x = np.clip(arr[None], lower[:, None, None], upper[:, None, None])
    x = (x - lower[:, None, None]) / (WINDOW_WIDTHS[:, None, None] + 1e-6)
    pad_h = 512 - x.shape[1]
    pad_w = 512 - x.shape[2]
    return np.pad(
        x,
        ((0, 0), (pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
        mode="constant",
        constant_values=0.0,
    )


def build_2p5d_slab(volume_hu: np.ndarray, center_idx: int) -> np.ndarray:
    """Build a 9-channel 2.5D slab from slices [k-1, k, k+1] (zero-padded at ends)."""
    d = len(volume_hu)
    slices = [
        volume_hu[idx] if 0 <= idx < d else None
        for idx in (center_idx - 1, center_idx, center_idx + 1)
    ]
    windowed = np.stack([window_hu_slice_512(s) for s in slices], axis=0)
    return np.ascontiguousarray(windowed.reshape(9, 512, 512))


@dataclass
class CalibrationConfig:
    """Per-class temperatures, operating thresholds, and uncertainty margins."""

    temperatures: dict[str, float] = field(
        default_factory=lambda: {c: 1.0 for c in CLASS_NAMES}
    )
    thresholds: dict[str, float] = field(
        default_factory=lambda: {c: 0.5 for c in CLASS_NAMES}
    )
    uncertainty_margin: float = 0.15
    is_calibrated: bool = False
    calibration_source: str = "uncalibrated (default raw sigmoid outputs)"

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def temperature_tensor(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(
            [max(float(self.temperatures.get(c, 1.0)), 1e-3) for c in CLASS_NAMES],
            dtype=torch.float32,
            device=device,
        )


@dataclass
class Stage1Result:
    """Structured output of Stage-1 detection, subtype classification & localization."""

    has_hemorrhage: bool
    verdict: str                                 # 'DETECTED' | 'NOT DETECTED' | 'UNCERTAIN — NEEDS REVIEW'
    uncertain: bool
    uncertainty_reasons: list[str]
    multiple_subtypes: bool
    detected_subtypes: list[str]
    series_probs: dict[str, float]               # per-class exam probability (0..1)
    series_logits: np.ndarray                    # shape (6,) raw blended logits
    slice_probs: np.ndarray                      # shape (D, 6)
    slice_logits: np.ndarray                     # shape (D, 6)
    base_slice_logits: np.ndarray                # shape (D, 6)
    pooled_features: np.ndarray                  # shape (D, 512)
    sequence_attention: np.ndarray               # shape (D, 6)
    segmentation_probs: np.ndarray | None        # shape (D, 6, 512, 512) if requested
    is_calibrated: bool
    calibration_source: str
    model_version: str


class Stage1Detector:
    """Unified Stage-1 2.5D MaxViT + BiGRU + 5-fold DeepLabV3+ detector."""

    def __init__(
        self,
        *,
        base_repo: str = DEFAULT_BASE_REPO,
        device: str | torch.device | None = None,
        local_dir: str | Path | None = None,
        sequence_checkpoint: str | Path | None = None,
        calibration_path: str | Path | None = None,
        load_segmentation: bool = True,
    ) -> None:
        from skp.models.classification.ich_sequence import Net as SequenceModel
        from skp.models.classification.net2d import Net as Classifier
        from skp.models.segmentation.base import Net as Segmenter

        self.base_repo = base_repo
        self.local_dir = Path(local_dir) if local_dir is not None else None
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.load_segmentation = load_segmentation

        # 1. Load classifier + share its exact encoder weights with the segmentation pyramid.
        classifier_state = load_file(self._artifact("classifier/model.safetensors"), device="cpu")
        classifier = Classifier(build_classifier_config())
        classifier.load_state_dict(classifier_state, strict=True)
        classifier.eval()

        segmenter = Segmenter(build_segmenter_config())
        segmenter_state = segmenter.state_dict()
        shared_encoder = {}
        for key, value in classifier_state.items():
            if not key.startswith("backbone.") or key.startswith("backbone.head."):
                continue
            enc_key = key.removeprefix("backbone.")
            if enc_key.startswith("stages."):
                enc_key = "stages_" + enc_key.removeprefix("stages.")
            seg_key = "encoder." + enc_key
            if seg_key in segmenter_state:
                shared_encoder[seg_key] = value
        expected = {f"encoder.{k}" for k in segmenter.encoder.state_dict()}
        if set(shared_encoder) != expected:
            missing = sorted(expected - set(shared_encoder))
            raise RuntimeError(f"Missing encoder keys while loading Stage-1 weights: {missing[:5]}")
        segmenter.load_state_dict(shared_encoder, strict=False)

        self.encoder = segmenter.encoder.eval().to(self.device)
        self.classifier_head = classifier.backbone.head.eval().to(self.device)
        self.classifier_pooling = classifier.pooling.eval().to(self.device)
        self.classifier_linear = classifier.linear.eval().to(self.device)

        # 2. Load sequence BiGRU head (either fine-tuned checkpoint or pretrained base).
        self.sequence_model = SequenceModel(build_sequence_config())
        if sequence_checkpoint is not None:
            seq_path = str(sequence_checkpoint)
            self.sequence_source = f"fine-tuned:{Path(seq_path).name}"
        else:
            seq_path = self._artifact("sequence/model.safetensors")
            self.sequence_source = f"pretrained:{base_repo}"
        self.sequence_model.load_state_dict(load_file(seq_path, device="cpu"), strict=True)
        self.sequence_model.eval().to(self.device)

        # 3. Load 5-fold DeepLabV3+ localization decoders (optional for feature-only runs).
        self.segmentation_decoders: list[torch.nn.Module] = []
        self.segmentation_heads: list[torch.nn.Module] = []
        if load_segmentation:
            for fold in range(5):
                fold_state = load_file(
                    self._artifact(f"segmentation/fold{fold}.safetensors"), device="cpu"
                )
                dec_state = {
                    k.removeprefix("decoder."): v
                    for k, v in fold_state.items()
                    if k.startswith("decoder.")
                }
                head_state = {
                    k.removeprefix("segmentation_head."): v
                    for k, v in fold_state.items()
                    if k.startswith("segmentation_head.")
                }
                dec = copy.deepcopy(segmenter.decoder)
                head = copy.deepcopy(segmenter.segmentation_head)
                dec.load_state_dict(dec_state, strict=True)
                head.load_state_dict(head_state, strict=True)
                self.segmentation_decoders.append(dec.eval().to(self.device))
                self.segmentation_heads.append(head.eval().to(self.device))

        # 4. Load calibration config (or honest uncalibrated defaults).
        self.calibration = (
            CalibrationConfig.load(calibration_path)
            if calibration_path is not None
            else CalibrationConfig()
        )
        self.model_version = f"ich_ai v{__version__} | stage1={self.sequence_source}"

    def _artifact(self, filename: str) -> str:
        if self.local_dir is not None:
            return str(self.local_dir / filename)
        return hf_hub_download(repo_id=self.base_repo, filename=filename)

    @staticmethod
    def _resample_indices(length: int) -> np.ndarray:
        if length <= MAX_SEQUENCE_LENGTH:
            return np.arange(length, dtype=np.int64)
        return np.rint(np.linspace(0, length - 1, MAX_SEQUENCE_LENGTH)).astype(np.int64)

    @staticmethod
    def _restore_predictions(
        preds: torch.Tensor, sampled_indices: np.ndarray, original_length: int
    ) -> torch.Tensor:
        orig = np.arange(original_length, dtype=np.int64)
        right = np.clip(np.searchsorted(sampled_indices, orig, side="left"), 0, len(sampled_indices) - 1)
        left = np.clip(right - 1, 0, len(sampled_indices) - 1)
        choose_left = np.abs(orig - sampled_indices[left]) <= np.abs(sampled_indices[right] - orig)
        nearest = np.where(choose_left, left, right)
        return preds[torch.from_numpy(nearest).to(preds.device)]

    @torch.inference_mode()
    def _encode_batch(
        self, tensor: torch.Tensor, *, return_segmentation: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
            feature_maps = self.encoder(tensor * 2.0 - 1.0)
            cls_map = self.classifier_head(feature_maps[-1], pre_logits=True)
            pooled = self.classifier_pooling(cls_map)
            base_logits = self.classifier_linear(pooled)

        segmentation = None
        if return_segmentation and self.segmentation_decoders:
            fold_masks = []
            for dec, head in zip(self.segmentation_decoders, self.segmentation_heads):
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                    fold_logits = head(dec(feature_maps)[-1])
                fold_masks.append(fold_logits.float().sigmoid())
            segmentation = torch.stack(fold_masks).mean(0)
        return pooled.float(), base_logits.float(), segmentation

    @torch.inference_mode()
    def predict_volume(
        self,
        volume: CTVolume | np.ndarray,
        *,
        batch_size: int | None = None,
        return_segmentation: bool = True,
        long_series_mode: str = "resample",
    ) -> Stage1Result:
        """Run complete Stage-1 detection, 5-subtype classification & localization on a CT volume."""
        if isinstance(volume, CTVolume):
            hu = volume.hu
            input_warnings = list(volume.warnings)
        else:
            hu = np.asarray(volume, dtype=np.float32)
            input_warnings = []

        if hu.ndim != 3 or len(hu) == 0:
            raise ValueError(f"Expected non-empty (D, H, W) HU volume, got {hu.shape}.")

        if batch_size is None:
            batch_size = 4 if self.device.type == "cuda" else 2
        do_seg = bool(return_segmentation and self.segmentation_decoders)

        pooled_batches = []
        base_logit_batches = []
        seg_batches = []
        for start in range(0, len(hu), batch_size):
            stop = min(start + batch_size, len(hu))
            slabs = np.stack([build_2p5d_slab(hu, idx) for idx in range(start, stop)], axis=0)
            tensor = torch.from_numpy(slabs).to(self.device)
            pooled, base_logits, seg = self._encode_batch(tensor, return_segmentation=do_seg)
            pooled_batches.append(pooled)
            base_logit_batches.append(base_logits)
            if seg is not None:
                seg_batches.append(seg.cpu())

        pooled_all = torch.cat(pooled_batches, dim=0)
        base_logits_all = torch.cat(base_logit_batches, dim=0)

        original_length = len(pooled_all)
        sampled = (
            np.arange(original_length, dtype=np.int64)
            if long_series_mode == "full"
            else self._resample_indices(original_length)
        )
        sampled_t = torch.from_numpy(sampled).to(self.device)
        seq_len = len(sampled)
        pos = sampled_t.float() / max(original_length - 1, 1)

        seq_batch = {
            "x": pooled_all[sampled_t].unsqueeze(0),
            "position": pos.unsqueeze(0),
            "valid_mask": torch.ones((1, seq_len), dtype=torch.bool, device=self.device),
            "length": torch.tensor([seq_len], dtype=torch.long, device=self.device),
        }
        seq_out = self.sequence_model(seq_batch)
        ctx_sampled_logits = seq_out["slice_logits"][0].float()
        ctx_slice_logits = self._restore_predictions(ctx_sampled_logits, sampled, original_length)

        slice_alpha = SLICE_BLEND_ALPHAS.to(self.device)
        blended_slice_logits = (1.0 - slice_alpha) * base_logits_all + slice_alpha * ctx_slice_logits

        base_series_prob = base_logits_all.sigmoid().amax(0).clamp(1e-6, 1.0 - 1e-6)
        base_series_logits = torch.logit(base_series_prob)
        ctx_series_logits = seq_out["series_logits"][0].float()
        series_alpha = SERIES_BLEND_ALPHAS.to(self.device)
        blended_series_logits = (1.0 - series_alpha) * base_series_logits + series_alpha * ctx_series_logits

        # Apply temperature scaling (if calibrated; T=1.0 leaves logits untouched).
        temps = self.calibration.temperature_tensor(self.device)
        cal_slice_probs = (blended_slice_logits / temps).sigmoid().cpu().numpy()
        cal_series_probs = (blended_series_logits / temps).sigmoid().cpu().numpy()
        series_probs_dict = {
            name: float(cal_series_probs[i]) for i, name in enumerate(CLASS_NAMES)
        }

        # Apply operating thresholds + uncertainty checks.
        t_any = float(self.calibration.thresholds.get("any", 0.5))
        margin = float(self.calibration.uncertainty_margin)
        p_any = series_probs_dict["any"]
        has_hemorrhage = p_any >= t_any

        detected_subtypes = [
            st for st in SUBTYPES if series_probs_dict[st] >= float(self.calibration.thresholds.get(st, 0.5))
        ]
        multiple_subtypes = len(detected_subtypes) >= 2

        uncertainty_reasons: list[str] = []
        if abs(p_any - t_any) <= margin:
            uncertainty_reasons.append(
                f"Overall hemorrhage score ({p_any*100:.1f}%) is close to the decision threshold "
                f"({t_any*100:.0f}% ± {margin*100:.0f}%)."
            )
        if has_hemorrhage and not detected_subtypes:
            uncertainty_reasons.append(
                "Overall hemorrhage exceeded threshold, but no single subtype passed its subtype threshold."
            )
        if (not has_hemorrhage) and detected_subtypes:
            uncertainty_reasons.append(
                f"Subtype score(s) {detected_subtypes} exceeded threshold while overall 'any' score "
                f"({p_any*100:.1f}%) stayed below {t_any*100:.0f}%."
            )
        for w in input_warnings:
            if any(k in w.lower() for k in ("not ct", "8-bit", "single dicom")):
                uncertainty_reasons.append(w)

        uncertain = len(uncertainty_reasons) > 0
        if uncertain and abs(p_any - t_any) <= margin:
            verdict = "UNCERTAIN — NEEDS REVIEW"
        elif has_hemorrhage:
            verdict = "DETECTED"
        else:
            verdict = "NOT DETECTED"

        # Restore sequence attention back to original slice indices for per-slice plots.
        seq_attn = self._restore_predictions(
            seq_out["sequence_attention"][0].float(), sampled, original_length
        ).cpu().numpy()

        seg_np = torch.cat(seg_batches, dim=0).numpy() if seg_batches else None

        return Stage1Result(
            has_hemorrhage=has_hemorrhage,
            verdict=verdict,
            uncertain=uncertain,
            uncertainty_reasons=uncertainty_reasons,
            multiple_subtypes=multiple_subtypes,
            detected_subtypes=detected_subtypes,
            series_probs=series_probs_dict,
            series_logits=blended_series_logits.cpu().numpy(),
            slice_probs=cal_slice_probs,
            slice_logits=blended_slice_logits.cpu().numpy(),
            base_slice_logits=base_logits_all.cpu().numpy(),
            pooled_features=pooled_all.cpu().numpy(),
            sequence_attention=seq_attn,
            segmentation_probs=seg_np,
            is_calibrated=self.calibration.is_calibrated,
            calibration_source=self.calibration.calibration_source,
            model_version=self.model_version,
        )
