# Progress Log

One entry per working session. Never delete entries; correct them with a new dated entry.

## 2026-12-23 — Phase 0: planning and dataset audit
- Audited the 5 requested datasets at their primary sources (see `datasets.md`).
- Key findings:
  - MIRA dataset 11 (359 exams) and HemSeg-500 (525 scans) are both derived from RSNA 2019 → not independent.
  - CQ500 original website is offline; dataset available on Academic Torrents (28.66 GB, CC BY-NC-SA 4.0).
  - PhysioNet CT-ICH requires a signed DUA (restricted access).
  - Kaggle CLI supports single-file download from competitions (`-f`), enabling selective download.
  - RSNA data can be used directly inside Kaggle Notebooks without downloading.
- Created repository skeleton, draft configs, documentation; package smoke tests pass (2/2).
- Nothing downloaded, no paid resources used.
- **Waiting for:** your review and approval of the plan.
