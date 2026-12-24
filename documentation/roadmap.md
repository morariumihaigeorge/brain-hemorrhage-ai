# Development Roadmap (Updated for Stage 1 + Stage 2 Severity & Selective S3 Access)

| Stage | Goal | Implementation Status | Output / Artifacts |
|---|---|---|---|
| **Phase 0** | Dataset audit (RSNA, MIRA, PhysioNet, HemSeg-500, CQ500, Seg-CQ500) + repo audit (`cs281` vs `ianpan`) | ✅ Completed | `documentation/datasets.md`, `architecture.md` |
| **Phase 1** | Zero-181-GB S3 selective ZIP64 extractor + exact RSNA label statistics + leakage-free patient splitting | ✅ Completed & verified live on S3 | `src/ich_ai/data/`, `scripts/prepare_s3_subset.py`, `notebooks/01_*.ipynb` |
| **Phase 2** | Unified DICOM series / ZIP / NIfTI loader, HU windowing, physical voxel spacing, CT QA, overlays | ✅ Completed & unit-tested | `src/ich_ai/preprocessing/ct_io.py` |
| **Phase 3** | Stage-1 2.5D MaxViT + BiGRU + 5-fold DeepLabV3+ detector + BiGRU fine-tuning + temperature calibration | ✅ Completed & tested end-to-end | `src/ich_ai/models/stage1_detector.py`, `src/ich_ai/training/`, `notebooks/02_*.ipynb` |
| **Phase 4** | Stage-2 Radiological Severity Classifier (physical 3D volume mL, IVH, multi-compartment, SAH/EDH safety alerts + trainable `SeveritySequenceHead`) | ✅ Completed & tested | `src/ich_ai/models/stage2_severity.py`, `src/ich_ai/training/train_severity.py`, `notebooks/03_*.ipynb` |
| **Phase 5** | Gradio Web Application + Docker + Free Hugging Face Spaces deployment kit | ✅ Completed & verified | `app/app.py`, `Dockerfile`, `app/README_HF_SPACE.md`, `notebooks/04_*.ipynb` |
| **Phase 6** | Full Colab GPU fine-tuning on 150–1,000+ RSNA studies, MIRA/PhysioNet severity training, & CQ500 external validation | ⏳ Ready to run in Colab | Run `notebooks/01` → `03` on free Colab T4 GPU |
| **Phase 7** | Permanent archival publication (GitHub tagged release `v1.0.0`, HF Model Hub, Zenodo DOI, HF Spaces public app) | ⏳ Ready after Phase 6 | Public URL + Zenodo DOI + evaluation report |
