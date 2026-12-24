# Dataset Inventory

Last audited: **2026-12-23** (Phase 0). Nothing has been downloaded yet.

Legend: ✅ verified from the primary source during the audit · ⚠️ reported by a secondary
source or not yet checkable (needs login) — to be confirmed in Phase 1 · ❓ unknown.

---

## Summary

| # | Dataset | Task use | Size (scans) | Format | Access | Overlaps with |
|---|---|---|---|---|---|---|
| 1 | RSNA ICH Detection 2019 (Kaggle) | Classification training | 25,312 exams / 874,035 images ✅ | DICOM + CSV | Kaggle account + accept competition rules | Source of #2 and #4 |
| 2 | RSNA MIRA ICH/IVH/PHE Segmentation | Segmentation | 359 exams, 357 patients ✅ | NIfTI (.nii.gz) + CSV ✅ | MIRA registration + Research Use Agreement ✅ | **Subset of #1** ✅ |
| 3 | PhysioNet CT-ICH v1.3.1 | Segmentation + external test | 75 scans public (82 collected) ✅ | NIfTI + CSV ✅ | PhysioNet account + sign DUA ✅ | None known |
| 4 | HemSeg-500 | Segmentation (IPH, IVH) | 525 scans ✅ | Labels only; images from #1 ✅ | GitHub labels + Kaggle images | **Subset of #1** ✅ |
| 5 | CQ500 (Qure.ai) | External test (classification) | 491 scans, 193,317 slices ✅ | DICOM (zip per scan) + reads CSV | Academic Torrents (original site offline) ✅ | Seg-CQ500 labels (#5b) |
| 5b | Seg-CQ500 (Zenodo) | External test (segmentation) | 51 CQ500 scans ✅ | Masks, 2.5 GB zip ✅ | Open, CC BY 4.0 ✅ | **Subset of #5** |

> [!IMPORTANT]
> Datasets **2 and 4 are re-annotations of RSNA 2019 scans**. They are *not* independent of
> dataset 1. Any patient used in their test sets must be kept out of classification training
> (and vice-versa). Only **CQ500 and PhysioNet** come from different institutions and
> countries, so only they can be used for *external* validation.

---

## 1. RSNA Intracranial Hemorrhage Detection (2019)

- **URL:** https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection ✅ (HTTP 200)
- **Also distributed via:** RSNA MIRA (https://mira.rsna.org/dataset/1) and AWS Open Data
  (`arn:aws:s3:::intracranial-hemorrhage`, us-west-2, **controlled access**) ✅
- **Content:** 874,035 CT images in 25,312 unique exams ✅ (RSNA press release / Flanders 2020).
  Contributing institutions: "three" (MIRA page) vs "four" (AWS registry) — ⚠️ to reconcile from the paper.
- **Labels:** image-level (per slice), multi-label: `any`, `epidural`, `intraparenchymal`,
  `intraventricular`, `subarachnoid`, `subdural`. Labelled by 60+ volunteer radiologists (RSNA + ASNR) ✅.
- **Files on RSNA MIRA S3 (`rsna-ihd-dataset.zip`):** exact size **194.67 GB (181.3 GiB)**, **874,037 entries** ✅ (`stage_2_train/`: **752,803** DICOMs, `stage_2_test/`: **121,232** DICOMs, `stage_2_train.csv`: 119.7 MB, `stage_2_sample_submission.csv`) — verified via 124.7 MB ZIP64 Central Directory index without downloading the 194.67 GB file.
- **Exact `stage_2_train.csv` slice-level label distribution (verified 2026-12-24):**
  - Unique labeled slices: **752,803**
  - Positive (`any`): **107,933** (14.34%) · Negative: **644,870** (85.66%)
  - Multi-subtype slices (≥ 2 simultaneous subtypes): **32,074** (29.7% of positive slices)
  - Subdural (SDH): **47,166** (6.27%) · Intraparenchymal (IPH): **36,118** (4.80%) · Subarachnoid (SAH): **35,675** (4.74%) · Intraventricular (IVH): **26,205** (3.48%) · Epidural (EDH): **3,145** (0.42%)
- **Patient/study IDs:** inside DICOM headers (`PatientID`, `StudyInstanceUID`,
  `SeriesInstanceUID`) — extracted by `ich_ai.data.splits` for strict patient-level splits.
- **Licence:** non-commercial research and education only; no attempt to re-identify; cite
  Flanders et al. 2020 ✅. Never redistribute raw images or public image caches.
- **Zero-181-GB-Download Cloud Access (verified live!):**
  - **S3 HTTP Range Selective Extraction (`ich_ai.data.s3_remote_zip.RemoteS3Zip`):** Verified live on the RSNA MIRA presigned S3 URL (`Accept-Ranges: bytes`). Reads only the 124.7 MB ZIP64 index (~18 seconds) and extracts individual CSVs and DICOMs directly into Colab without downloading the 194.67 GB archive!
  - **Kaggle Notebooks / CLI:** Also supports direct attachment inside Kaggle or single-file `-f` downloads.
- **Use in this project:** primary training/validation/internal-test data for classification.
- **Citation:** Flanders AE, et al. *Construction of a Machine Learning Dataset through
  Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge.* Radiology: Artificial
  Intelligence 2020;2(3):e190211. doi:10.1148/ryai.2020190211 ✅

## 2. RSNA ICH, IVH and Perihematomal Edema CT Segmentation Dataset (MIRA dataset 11)

- **URL:** https://mira.rsna.org/dataset/11 ✅ (HTTP 200; content needs login).
  Metadata verified from RSNA's official registry file `RSNA/AI-Challenge-Data` on GitHub ✅.
- **Content:** voxel-level masks of intracerebral hemorrhage (ICH), intraventricular hemorrhage
  (IVH) and perihematomal edema (PHE) for **359 non-contrast head CT exams (357 patients)**
  selected from RSNA 2019 ✅.
- **Format:** zip with NIfTI (`.nii.gz`) CT volumes + matching three-label NIfTI masks, and a CSV
  mapping each exam to its RSNA 2019 identifiers ✅. Hosted on S3
  (`intracerebral-hemorrhage-multiclass-segmentation`, us-west-2) with MIRA-controlled access ✅.
- **Annotators:** Université de Montréal / CHUM team ✅. The 183-exam external test set from CHUM is **not** included ✅.
- **Size in GB:** ❓ (visible only after login).
- **Licence:** individual MIRA registration; non-commercial research; RSNA MIRA Dataset Research Use Agreement ✅.
- **Note on labels:** "ICH" here means *intracerebral* (≈ intraparenchymal) hemorrhage — **not**
  all five subtypes. This dataset cannot teach the model to segment SDH, EDH or SAH.
- **Use:** segmentation training (IPH/IVH), cross-check of classification on a labelled subset.
- **Citation:** Wu AN, et al. *Multiclass Segmentation of Intracerebral Hemorrhage,
  Intraventricular Hemorrhage, and Perihematomal Edema: Public CT Dataset and Benchmark.*
  Radiology Advances 2026. doi:10.1093/radadv/umag036 ✅; dataset doi:10.1148/dataset.msich.2026 ✅

## 3. PhysioNet CT-ICH v1.3.1

- **URL:** https://physionet.org/content/ct-ich/1.3.1/ ✅ (page read in full)
- **Content:** 82 CT scans collected from patients with traumatic brain injury (Al Hilla Teaching
  Hospital, Iraq, Feb–Aug 2018); **75 scans released** in NIfTI; 36 scans with ICH; ~30 slices per
  scan at 5 mm; subjects #59–65 missing ✅. Mean age 27.8 ± 19.5 y; 46 M / 36 F ✅.
- **Labels:** per-slice subtype labels (IVH, IPH, SAH, EDH, SDH) + fracture (`hemorrhage_diagnosis_raw_ct.csv`);
  per-patient labels (`patient_demographics.csv`); hemorrhage masks per slice in NIfTI (`masks/`) ✅.
  Two radiologists, consensus ✅. Masks are a single "hemorrhage" class (not per subtype) ⚠️ to confirm on the files.
- **Size in GB:** ❓ (file list visible only after signing the DUA).
- **Licence:** **Restricted access** — PhysioNet account + sign *PhysioNet Restricted Health Data
  Use Agreement 1.5.0*; licence *PhysioNet Restricted Health Data License 1.5.0* ✅. No redistribution.
- **Colab access:** after approval, files can be fetched with `wget --user <username> --ask-password -r -N -c -np <url>` ⚠️ (standard PhysioNet method; confirm on the files page). Never store the password in code.
- **Use:** segmentation training/validation and **external** test for classification (different
  country, scanner, population; note the much younger, trauma-only population).
- **Citation:** Hssayeni M. (2020). PhysioNet. doi:10.13026/4nae-zg36 ✅ and Hssayeni MD, et al.
  *Intracranial Hemorrhage Segmentation Using a Deep Convolutional Model.* Data 2020;5(1):14 ✅

## 4. HemSeg-500

- **URL:** https://github.com/songchangwei/HemSeg500 ✅ (read via GitHub API)
- **Content:** voxel annotations for **525 scans** (316 IPH, 209 IVH) ✅. The annotation index
  `annotion_file_info_500.jsonl` has 525 lines and uses **RSNA patient IDs** (e.g. `ID_00b44201`) ✅.
- **Format:** labels in `data/HemSeg-500.zip` (189 KB per GitHub API; contents ⚠️ not yet inspected);
  CT images must be taken from RSNA Kaggle DICOMs and converted to NIfTI with their `dcm2nii.py` ✅.
- **Licence:** repository has **no licence file** ✅ → legally "all rights reserved"; ⚠️ we should
  email the authors before any use beyond private research. Images remain under RSNA terms.
- **Use:** optional additional IPH/IVH segmentation data. Lower priority than MIRA (smaller
  per-label detail, unclear licence, same source images).
- **Citation:** Song C, et al. *HemSeg-200: A Voxel-Annotated Dataset for Intracerebral
  Hemorrhages Segmentation in Brain CT Scans.* arXiv:2405.14559 (2024) ✅

## 5. CQ500 (Qure.ai)

- **Original URL** http://headctstudy.qure.ai/dataset — ❌ **does not resolve** (DNS failure, 2026-12-23).
- **Current source:** Academic Torrents
  https://academictorrents.com/details/47e9d8aab761e75fd0a81982fa62bddf3a173831 ✅
  (archived original site: https://web.archive.org/web/20220816011051/http://headctstudy.qure.ai/).
- **Content:** 491 CT scans, 193,317 slices; anonymised DICOMs + the radiologists' reads ✅.
  Collected from centres in India in two batches (B1: 214, B2: 277 scans); each scan read by 3
  independent radiologists ✅ (Chilamkurthy 2018).
- **Format:** 491 per-scan zip files (`CQ500-CT-<n>.zip`, ~6 MB – 215 MB each), total **28.66 GB** ✅.
- **Labels:** scan-level (not slice-level) findings including ICH and each subtype, per reader ⚠️ (file `reads.csv`, to confirm).
  Scans often contain several series (different kernels/thicknesses) — we must choose one series per scan.
- **Licence:** **CC BY-NC-SA 4.0** ✅ (non-commercial, attribution, share-alike).
- **Colab access:** torrent client in Colab (e.g. `aria2c`) can fetch **selected files** from a
  torrent ⚠️ (to be tested on a small file first). Torrent speed depends on seeders (4 listed).
- **Use:** **external validation** of the classifier (different country, scanners, protocols).
  Also a candidate source of demo examples for the public app (licence permits non-commercial sharing).
- **Citation:** Chilamkurthy S, et al. *Deep learning algorithms for detection of critical findings
  in head CT scans: a retrospective study.* Lancet 2018;392:2388–96. doi:10.1016/S0140-6736(18)31645-3 ✅

### 5b. Seg-CQ500

- **URL:** https://zenodo.org/records/8063221 ✅ — 51 CQ500 scans with 3D ICH masks by two
  Karolinska radiologists; `Seg-CQ500.zip` 2.5 GB; **CC BY 4.0**; doi:10.5281/zenodo.8063221 ✅.
- **Use:** external test for the segmentation model. Citation: Spahr A, et al. Front. Neuroimaging
  2023;2:1157565. doi:10.3389/fnimg.2023.1157565 ✅

---

## Candidate additional datasets (not yet audited)

| Name | Why interesting | Status |
|---|---|---|
| BHSD (brain hemorrhage segmentation dataset) | Multi-class (5 subtypes) 3D masks | ❓ audit in Phase 6 |
| INSTANCE 2022 challenge | ICH segmentation challenge data | ❓ audit in Phase 6 |
| Hemorica (arXiv 2509.22993) | Recent CT dataset with subtype labels | ❓ audit in Phase 6 |
| BleedScene3D (Sci Data 2026) | Annotations across 5 public datasets incl. CQ500 & PhysioNet | ❓ audit in Phase 6 |

## Storage plan

| Item | Where | Approx. size |
|---|---|---|
| RSNA raw DICOMs | **stay on Kaggle** (never copied) | ~180 GB |
| RSNA metadata table (IDs, z-position, labels) | Kaggle output → Google Drive | < 0.5 GB ⚠️ estimate |
| Pilot cache: 1,000 studies, 256×256, 3 windows, uint8 | Kaggle private dataset (+ optional Drive copy) | ~3–7 GB ⚠️ estimate |
| CQ500 (selected series only) | Colab temporary disk → cache on Drive | ≤ 28.7 GB raw; ~2–4 GB cached ⚠️ |
| PhysioNet CT-ICH | Colab temporary disk → Drive | ❓ |
| MIRA segmentation set | Colab temporary disk → Drive | ❓ |
| Checkpoints | Google Drive (+ Hugging Face Hub for releases) | ~20–100 MB each |

Free Google Drive is **15 GB** shared with Gmail/Photos, so only metadata, small caches and
checkpoints go there. Large caches stay on Kaggle.

## Data-handling rules

1. Never commit images, masks or image-derived caches to GitHub.
2. Never publish derived caches publicly (Kaggle datasets made from RSNA stay **private**).
3. Never paste patient images or restricted files into AI chat tools or public services.
4. Keep credentials out of code (Kaggle token via Colab Secrets / Kaggle settings only).
5. Record every acquisition (date, source, version, checksum) in `progress_log.md`.
