# Architecture

Status: **proposal (Phase 0)**. To be updated with real measurements after each experiment.

## 1. Problem framing

**Multi-label, not multi-class.** One examination can contain several hemorrhage types at the same
time. The model therefore outputs **six independent probabilities** (`any` + 5 subtypes), each
with its own sigmoid, instead of choosing one class with softmax.

The categories you asked for are *derived* from those outputs:

| Displayed category | Rule (thresholds chosen on the validation set) |
|---|---|
| No hemorrhage detected | `p(any) < t_any` |
| Hemorrhage detected | `p(any) ≥ t_any` |
| Subtype X present | `p(X) ≥ t_X` |
| Multiple hemorrhage types | two or more subtypes above threshold |
| **Uncertain / needs review** | any probability inside an "uncertainty band" around its threshold, or input fails quality checks |

## 2. Options compared

| Approach | What the model sees | Pros | Cons | Free GPU feasible? |
|---|---|---|---|---|
| **2D** | One slice (3 CT windows as RGB) | Simple; ImageNet pretraining works directly; labels exist per slice | Ignores neighbouring slices, which radiologists use | Yes |
| **2.5D** | Slice + neighbours (k−1, k, k+1) | Adds 3D context at 2D cost; was used by most top RSNA 2019 solutions | Needs correct slice ordering (z-position); a few design choices | **Yes** |
| **2.5D + sequence model** | Per-slice features → BiGRU/Transformer over the whole exam | Exam-level decision; best published RSNA results (Wang et al. 2021) | Two-stage training | Yes |
| **3D CNN** (3D ResNet, MONAI) | The whole volume | Full context | Few pretrained weights; needs much more GPU memory; only exam-level labels for many datasets; slice thickness varies (resampling) | Marginal |

### Backbones (2D/2.5D)

| Backbone | Params (approx.) | Role in this project |
|---|---|---|
| **EfficientNet-B0** | ~5 M | **Baseline**: strong accuracy per compute, runs on CPU for the free web demo |
| EfficientNetV2-S | ~21 M | Upgrade candidate once the pipeline is proven |
| ResNet50 | ~25 M | Classic comparator, well understood |
| DenseNet121 | ~8 M | Common in medical imaging literature; comparator |
| MobileNetV3-Large | ~5 M | Lightweight comparator (continuity with your earlier work) |

Parameter counts are the standard ImageNet versions; we will report the exact numbers measured by our code.

### Segmentation

| Model | Pros | Cons |
|---|---|---|
| **2D U-Net + ResNet34 encoder** (segmentation_models_pytorch) | Pretrained encoder, fast, works with few cases | No 3D context |
| 3D U-Net (MONAI) | 3D consistency | Heavier; small datasets |
| nnU-Net | Strongest published baseline on HemSeg (Dice ≈ 0.79, reported by the HemSeg authors) | Long training (hours–days on a T4); less educational |

## 3. Recommended path

1. **Baseline A (2D):** EfficientNet-B0, input = brain/subdural/bone windows of one slice.
2. **Baseline B (2.5D):** same backbone, input = neighbouring slices. The main question for the
   first experiment is *does 2.5D beat 2D on the same data and splits?*
3. **Exam-level model:** freeze the best slice model, extract per-slice embeddings, train a small
   BiGRU over the slice sequence → exam-level probabilities (this is what the app needs).
4. **Calibration:** temperature scaling on the validation set, measured with reliability diagrams/ECE.
5. **Segmentation:** 2D U-Net/ResNet34 on PhysioNet + MIRA, binary "blood" mask first.
6. **Explainability:** Grad-CAM heat-maps for the classifier, clearly labelled as *not* a segmentation.

## 4. Inference pipeline (shared by evaluation and the app)

```mermaid
flowchart LR
    A["Upload: DICOM series (zip/folder) or NIfTI"] --> B["Load + sort slices by z-position"]
    B --> C["Quality checks: modality CT, head, slice count, spacing"]
    C --> D["Convert to Hounsfield units"]
    D --> E["Windows: brain / subdural / bone, resize 256"]
    E --> F["2.5D slice classifier"]
    F --> G["Exam-level aggregator"]
    G --> H["Thresholds + uncertainty band"]
    E --> I["Segmentation model (optional)"]
    H --> J["Report: probabilities, flags, model version"]
    I --> J
```

## 5. Checkpoint format (to be fixed in Phase 3)

`model.safetensors` (weights only, no pickled code) + `config.yaml` (exact architecture and
preprocessing) + `thresholds.json` + `model_card.md`, versioned with semantic versions (e.g. `v0.1.0`).
