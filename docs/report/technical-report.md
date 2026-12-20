# รายงานฉบับรวมทั้งเล่ม: ระบบนิเวศ Pure-Rust `*Core` / `ICSO-Core` และ `icso-ai`

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

## สารบัญรวมเล่มอัตโนมัติ (Compiled Table of Contents)

- [รายงานทางเทคนิคฉบับสมบูรณ์: ระบบนิเวศ Pure-Rust `*Core` / `ICSO-Core` และส่วนขยาย Layer 3 (`icso-ai` / `icso-dl-rust`)](#รายงานทางเทคนคฉบบสมบรณ-ระบบนเวศ-pure-rust-core-icso-core-และสวนขยาย-layer-3-icso-ai-icso-dl-rust)
 - [บทคัดย่อ (ภาษาไทย)](#บทคดยอ-ภาษาไทย)
 - [Abstract (English)](#abstract-english)
 - [ตารางอักษรย่อและสัญลักษณ์ (Symbols & Nomenclature)](#ตารางอกษรยอและสญลกษณ-symbols-nomenclature)
 - [ตารางแม่บท: สถานะ Repositories, Tag Commit vs `main HEAD`, Assets, ขนาด Wheel และ Zenodo DOIs (9 คลัง)](#ตารางแมบท-สถานะ-repositories-tag-commit-vs-main-head-assets-ขนาด-wheel-และ-zenodo-dois-9-คลง)
- [บทที่ 1: บทนำ กรอบโครงการ ECO-WIND และขอบเขตวิจัย](#บทท-1-บทนำ-กรอบโครงการ-eco-wind-และขอบเขตวจย)
 - [1.1 ที่มาของปัญหาเชิงอุตสาหกรรม (Industrial SCADA & Edge PLC Constraints)](#11-ทมาของปญหาเชงอตสาหกรรม-industrial-scada-edge-plc-constraints)
 - [1.2 กรอบการสนับสนุนและเป้าหมายทางวิศวกรรม](#12-กรอบการสนบสนนและเปาหมายทางวศวกรรม)
 - [1.3 ขอบเขตงานวิจัย 48 โมดูลหลัก และแผนต่อยอดระยะถัดไป](#section)
- [บทที่ 2: สถาปัตยกรรม 8 Repositories และมาตรฐาน Golden CI](#บทท-2-สถาปตยกรรม-8-repositories-และมาตรฐาน-golden-ci)
 - [2.1 โครงสร้าง Acyclic Dependency DAG (Layer 0 -> Layer 1 -> Layer 2 -> Layer 3)](#21-โครงสราง-acyclic-dependency-dag-layer-0---layer-1---layer-2---layer-3)
 - [2.2 เหตุผลเชิงสถาปัตยกรรมของการคุมจำนวนคลัง Layer 3](#22-เหตผลเชงสถาปตยกรรมของการคมจำนวนคลง-layer-3)
 - [2.3 การแยกโหมด Zero-CUDA Edge vs. GPU Workstation](#23-การแยกโหมด-zero-cuda-edge-vs-gpu-workstation)
 - [2.4 มาตรฐาน Golden CI และ Anti-Math-Washing Numerical Guards](#24-มาตรฐาน-golden-ci-และ-anti-math-washing-numerical-guards)
- [บทที่ 3: Layer 0 — แกนรากฐาน `CoreHub v0.1.5`](#บทท-3-layer-0-แกนรากฐาน-corehub-v015)
 - [3.1 ภาพรวม Workspace `CoreHub v0.1.5`](#31-ภาพรวม-workspace-corehub-v015)
 - [3.2 Crate `core-nonparam` (`#![no_std]`, Zero-Heap)](#32-crate-core-nonparam-no_std-zero-heap)
 - [3.3 Crate `core-ops` (`#![no_std]` + `alloc` opt-in)](#33-crate-core-ops-no_std-alloc-opt-in)
 - [3.4 Crate `core-wavelet` (`#![no_std]`, Zero-BLAS)](#section)
 - [3.5 Crate `core-verify` (`std`-only) และ `corehub-py`](#35-crate-core-verify-std-only-และ-corehub-py)
- [บทที่ 4: Layer 1 — 4 Spoke Repositories (`AnemoCore`, `StromaCore`, `InvariaCore`, `AetioCore`)](#บทท-4-layer-1-4-spoke-repositories-anemocore-stromacore-invariacore-aetiocore)
 - [4.1 `AnemoCore v0.3.7` (พลศาสตร์ลม 3D Wake, Arrhenius และพยากรณ์กังหัน)](#41-anemocore-v037-พลศาสตรลม-3d-wake-arrhenius-และพยากรณกงหน)
 - [4.2 `StromaCore v0.1.4` (ความหนาแน่น Born-Hermite, ACI และสเปกตรัมฟื้นตัว)](#42-stromacore-v014-ความหนาแนน-born-hermite-aci-และสเปกตรมฟนตว)
 - [4.3 `InvariaCore v0.2.4` (Sheaf Curvature, SpanGuard และ Antipodal Guard)](#43-invariacore-v024-sheaf-curvature-spanguard-และ-antipodal-guard)
 - [4.4 `AetioCore v0.1.8` (PLSc-SEM, Rank-DAG และ Scale-Separated Causality)](#44-aetiocore-v018-plsc-sem-rank-dag-และ-scale-separated-causality)
 - [4.5 ตารางเปรียบเทียบเชิงขวางของ 4 Spoke Repositories](#45-ตารางเปรยบเทยบเชงขวางของ-4-spoke-repositories)
- [บทที่ 5: Layer 2 — ระบบควบคุมวงปิด `ICSO-Core v0.1.4`, PLC Bridge และ Lean 4](#บทท-5-layer-2-ระบบควบคมวงปด-icso-core-v014-plc-bridge-และ-lean-4)
 - [5.1 แกนหลัก `icso-core`, `icso-op` และ `icso-stats` (`#![no_std]`, `#![forbid(unsafe_code)]`)](#51-แกนหลก-icso-core-icso-op-และ-icso-stats-no_std-forbidunsafe_code)
 - [5.2 `icso-plc-bridge`: Industrial Scan Guard (`< 1 ms`)](#52-icso-plc-bridge-industrial-scan-guard-1-ms)
 - [5.3 Cross-Language Bindings (`icso-py`, `icso-r`) & Release Size Profile](#53-cross-language-bindings-icso-py-icso-r-release-size-profile)
 - [5.4 ข้อกำหนดเชิงรูปนัย (`lean4/ICSO/`)](#54-ขอกำหนดเชงรปนย-lean4icso)
- [บทที่ 6: Layer 3 — Monorepo `icso-ai` และ Edge Runtime `icso-dl-rust`](#บทท-6-layer-3-monorepo-icso-ai-และ-edge-runtime-icso-dl-rust)
 - [6.1 การคัดกรอง 3-Group Backprop Screening (ป้องกัน Math-Washing)](#61-การคดกรอง-3-group-backprop-screening-ปองกน-math-washing)
 - [6.2 สถาปัตยกรรม `icso-ai/` และ `icso-model-spec`](#62-สถาปตยกรรม-icso-ai-และ-icso-model-spec)
 - [6.3 `icso-ml` และสมการปิดรูป (`circular_tobit.py` & `born_hermite.py`)](#63-icso-ml-และสมการปดรป-circular_tobitpy-born_hermitepy)
 - [6.4 สถานะ Python Bindings (`_bridge.py`)](#64-สถานะ-python-bindings-_bridgepy)
 - [6.5 `icso-dl-rust` (`icso-micro-nn`) และ Scaffolds](#65-icso-dl-rust-icso-micro-nn-และ-scaffolds)
- [บทที่ 7: การทวนสอบ CI/CD และผล Benchmark 5 แกนระดับ Q1 (`SEED = 42`)](#บทท-7-การทวนสอบ-cicd-และผล-benchmark-5-แกนระดบ-q1-seed-42)
 - [7.1 Zero-BLAS Audit, Unit Tests, ขนาด Wheel และ CI/CD](#71-zero-blas-audit-unit-tests-ขนาด-wheel-และ-cicd)
 - [7.2 ผล Benchmark 5 แกนระดับ Q1 (`CoreHub c91f67c`, `SEED = 42`, 54 Subprocesses)](#72-ผล-benchmark-5-แกนระดบ-q1-corehub-c91f67c-seed-42-54-subprocesses)
 - [7.3 ผลทวนสอบ Layer 3 (`icso-ai` + `icso-dl-rust`, `SEED = 42`)](#73-ผลทวนสอบ-layer-3-icso-ai-icso-dl-rust-seed-42)
 - [7.4 การวิเคราะห์ข้อจำกัดและ Threats to Validity (8 ประเด็น)](#74-การวเคราะหขอจำกดและ-threats-to-validity-8-ประเดน)
 - [7.5 ผลการทวนสอบโปรโตคอลรอบ v2 (Split-Conformal, Online ACI, MAD Pre-filter และ Matched `StromaRegressor`)](#75-ผลการทวนสอบโปรโตคอลรอบ-v2-split-conformal-online-aci-mad-pre-filter-และ-matched-stromaregressor)
 - [7.6 ผลการทวนสอบข้าม 22 ฐานข้อมูล (รอบ v3, `SEED = 42`) และ Track B/C](#76-ผลการทวนสอบขาม-22-ฐานขอมล-รอบ-v3-seed-42-และ-track-bc)
 - [7.7 ผลการทวนสอบ Thermal Normal Behavior Model (NBM) ในหน่วยอุณหภูมิจริง (`°C`, `CoreHub ecc3fe4`)](#77-ผลการทวนสอบ-thermal-normal-behavior-model-nbm-ในหนวยอณหภมจรง-c-corehub-ecc3fe4)
 - [7.8 การทวนสอบ Born-PMM Imputation, Gap-Duration Tilting และผลกระทบต่อ Jensen Correction (`CoreHub b02b856`)](#78-การทวนสอบ-born-pmm-imputation-gap-duration-tilting-และผลกระทบตอ-jensen-correction-corehub-b02b856)
- [บทที่ 8: แผนงานต่อเนื่อง `[WIP]` และ `[PLANNED]` (แผนต่อยอดระยะถัดไป)](#section)
 - [8.1 งานวิศวกรรมระยะสั้น (Short-Term Engineering Backlog)](#81-งานวศวกรรมระยะสน-short-term-engineering-backlog)
 - [8.2 ส่วนเสริม Workstation & Edge AI (`[DESIGN / PLANNED]`)](#82-สวนเสรม-workstation-edge-ai-design-planned)
 - [8.3 แผนต่อยอดงานวิจัยระยะถัดไป (`[DESIGN / PLANNED]`)](#section)
- [บทที่ 9: เอกสารอ้างอิง 5 หมวด (References)](#บทท-9-เอกสารอางอง-5-หมวด-references)
 - [หมวดที่ 1 — Repositories, Release Artifacts, PyPI และ Zenodo DOIs (9 คลัง)](#หมวดท-1-repositories-release-artifacts-pypi-และ-zenodo-dois-9-คลง)
 - [หมวดที่ 3 — วรรณกรรมฐานทฤษฎีและมาตรฐาน](#หมวดท-3-วรรณกรรมฐานทฤษฎและมาตรฐาน)
 - [หมวดที่ 4 — ชุดข้อมูลทวนสอบ (Read-Only, ไม่รวมไฟล์ข้อมูลดิบใน Git/รายงาน)](#หมวดท-4-ชดขอมลทวนสอบ-read-only-ไมรวมไฟลขอมลดบใน-gitรายงาน)
 - [หมวดที่ 5 — เครื่องมือ ซอฟต์แวร์ฐาน และกรอบทุนวิจัย](#หมวดท-5-เครองมอ-ซอฟตแวรฐาน-และกรอบทนวจย)
- [ภาคผนวก ก: เมทริกซ์เชื่อมโยง Module / Method -> Implementation -> Test (`48 โมดูลหลัก`)](#section)
 - [ก.1 เมทริกซ์แม่บทระดับโมดูลและระเบียบวิธี (`48 โมดูลหลัก`)](#section)
 - [ก.2 สรุปจำนวน `#[test]` / Unit Tests ในซอร์สโค้ดทุกคลัง](#ก2-สรปจำนวน-test-unit-tests-ในซอรสโคดทกคลง)
- [ภาคผนวก ข: ตารางดิบ Benchmark 5 แกน (`v1`: 54 แถว, `v2`: 60 แถว, `SEED = 42`)](#ภาคผนวก-ข-ตารางดบ-benchmark-5-แกน-v1-54-แถว-v2-60-แถว-seed-42)
 - [ข.1 สรุป JSON Schema & Metadata (`bench_baselines_5axis.json`)](#ข1-สรป-json-schema-metadata-bench_baselines_5axisjson)
 - [ข.2 ตารางผลดิบครบทั้ง 54 แถว](#ข2-ตารางผลดบครบทง-54-แถว)
 - [ข.3 ต้นฉบับ LaTeX (`CoreHub/artifacts/bench_baselines_5axis.tex`)](#ข3-ตนฉบบ-latex-corehubartifactsbench_baselines_5axistex)
 - [ข.4 ผลรอบ v2 (`bench_baselines_5axis_v2.json` — 60 Subprocesses)](#ข4-ผลรอบ-v2-bench_baselines_5axis_v2json-60-subprocesses)

---
# รายงานทางเทคนิคฉบับสมบูรณ์: ระบบนิเวศ Pure-Rust `*Core` / `ICSO-Core` และส่วนขยาย Layer 3 (`icso-ai` / `icso-dl-rust`)

**โครงการ:** EU Erasmus+ CBHE **ECO-WIND** (Grant No. `ERASMUS-EDU-2025-CBHE-101177220`)  
**สถานะข้อมูล:** ณ วันที่ 20 ธันวาคม 2569 | **Seed มาตรฐาน:** `SEED = 42` | **สัญญาอนุญาต:** Dual License `MIT OR Apache-2.0`  
*Developed for the Pure-Rust `*Core` / `ICSO-Core` scientific ecosystem (EU Erasmus+ CBHE ECO-WIND, Grant No. ERASMUS-EDU-2025-CBHE-101177220).*

---

## บทคัดย่อ (ภาษาไทย)
รายงานฉบับนี้นำเสนอสถาปัตยกรรมทางวิศวกรรมและการทวนสอบเชิงตัวเลขของระบบนิเวศการคำนวณทางวิทยาศาสตร์ Pure-Rust **`*Core` / `ICSO-Core`** ซึ่งออกแบบให้ทำงานแบบไร้การพึ่งพา C/FORTRAN BLAS (`Zero-BLAS`), รองรับโหมด `#![no_std]` และ Zero-Heap ในเส้นทาง Hot Path, และจำกัดหน่วยความจำ `Peak RSS <= 150.0 MiB` สำหรับงาน SCADA/PLC พลังงานลมและการควบคุมวงปิด ภายใต้กรอบโครงการ **EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)** โครงสร้างระบบประกอบด้วย **8 คลังพัฒนาหลัก** (`CoreHub v0.1.5`, `AnemoCore v0.3.7`, `StromaCore v0.1.4`, `InvariaCore v0.2.4`, `AetioCore v0.1.8`, `ICSO-Core v0.1.4`, `icso-ai v0.1.0`, `icso-dl-rust v0.1.0`) และพอร์ทัลกลาง **`ecowind-benchmarks`** (`v0.1.0`) ครอบคลุมงานวิจัย 48 โมดูลหลัก

ผลการทดสอบ 5 แกนระดับ Q1 (`SEED = 42`, Subprocess แยกต่อโมเดล 54 แถวบนข้อมูลจริง `SMARTEOLE`, `Kelmarsh`, `Penmanshiel`, `EDP`, `RED-BASIS-2026` และชุดสังเคราะห์ `synthetic_seed42`) ยืนยันว่า `star_core_icso` ใช้ `Peak RSS` เพียง **`72.02–83.52 MiB`** บนชุดข้อมูลจริง (และ **`31.79 MiB`** บน `synthetic_seed42`) ซึ่งต่ำกว่าขีดจำกัด `150.0 MiB` และต่ำกว่า GBDT มาตรฐาน (`xgboost`, `lightgbm`, `catboost`, `sklearn_hist_gbdt`: `117.07–197.43 MiB`) พร้อมค่า `Anytime FAR = 0.0` ในทุกชุดข้อมูล และ Wheels ของทั้ง 5 คลังมีขนาด `0.2307–0.6382 MiB` (`< 5 MiB`) ด้าน Layer 3 (`icso-ai` + `icso-dl-rust`) ผ่านการทดสอบ Parity ครบทั้ง 8 ชุดทดสอบ Python (`0.00%` Boundary Violation นอก `[L, U]`, `Kelmarsh` Walk-Forward MAE = `0.1752`) และ 2 ชุดทดสอบ Rust `#![no_std]` (`< 1e-12` ใน `f64` และ `< 1e-6` ใน `f32` พร้อมตรวจสอบ IEEE 802.3 CRC32)

## Abstract (English)
This technical report documents the systems architecture, formal safety guards, and empirical Q1 benchmarking of the Pure-Rust **`*Core` / `ICSO-Core`** scientific ecosystem and its Layer-3 extensions (**`icso-ai`** and **`icso-dl-rust`**), developed for the **EU Erasmus+ CBHE ECO-WIND** project (Grant No. `ERASMUS-EDU-2025-CBHE-101177220`). Adhering strictly to `Zero-BLAS`, `#![no_std]` hot-path compatibility, `SEED = 42`, and `MIT OR Apache-2.0` dual licensing, the ecosystem spans 8 core development repositories plus the `ecowind-benchmarks` portal, integrating 48 core mathematical and physics modules.

Across 54 isolated 5-axis benchmark runs (`SMARTEOLE`, `Kelmarsh`, `Penmanshiel`, `EDP`, `RED-BASIS-2026`, and `synthetic_seed42`), the Pure-Rust `star_core_icso` engine maintains `Peak RSS` at **`72.02–83.52 MiB`** on real datasets (**`31.79 MiB`** synthetic), well below the `150.0 MiB` budget and standard GBDT baselines (`117.07–197.43 MiB`), while achieving `Anytime FAR = 0.0` and sub-`5 MiB` wheel sizes (`0.2307–0.6382 MiB`). Layer-3 verification passes all 8 Python suites (`0.00%` boundary violation outside `[L, U]`, Kelmarsh walk-forward MAE `0.1752`) and 2 Rust `#![no_std]` edge-binary parity tests (`< 1e-12` in `f64`, `< 1e-6` in `f32`, IEEE 802.3 CRC32 verified).

---

## ตารางอักษรย่อและสัญลักษณ์ (Symbols & Nomenclature)
| สัญลักษณ์ / คำย่อ | ความหมายทางคณิตศาสตร์และวิศวกรรม |
| :--- | :--- |
| `SEED = 42` | ค่าตั้งต้นสุ่มคงที่สำหรับทุกการทดลองและ CI Benchmark |
| `Peak RSS` | Resident Set Size สูงสุดต่อ Subprocess (MiB); เกณฑ์ Pure-Rust `<= 150.0 MiB` |
| `MNAR` / `IPCW` | Missing Not At Random / Inverse Probability of Censoring Weighting |
| `FDIA` | False Data Injection Attack (ในการทดสอบใช้การฉีด +5.0 ที่คอลัมน์ 0 สัดส่วน 20%) |
| `FAR` / `Cov95` | False Alarm Rate (Anytime Rank e-Process, $\alpha = 0.05$) / Empirical 95% Coverage |
| $(\gamma, h)$ | พารามิเตอร์ Olsen ของ Circular-Tobit ($h = 1/\sigma$, $\gamma = \mu/\sigma$, $\tau = \ln h$) |
| $\lambda(z)$ | Inverse Mills Ratio $\phi(z)/\Phi(z)$ คำนวณด้วย `erfcx` และ Laplace Continued Fraction |
| $R_{\text{smooth}}(c)$ | ตัวปรับเรียบจลน์ Born-Hermite $O(M)$: $\mathbb{E}[Z^2] + R_{\text{smooth}}(c) = 2\bar{N} + 1$ |
| `CRC32` | IEEE 802.3 Cyclic Redundancy Check (พหุนาม `0xEDB88320`) สำหรับ Edge Binary `.icso` |

---

## ตารางแม่บท: สถานะ Repositories, Tag Commit vs `main HEAD`, Assets, ขนาด Wheel และ Zenodo DOIs (9 คลัง)
| Layer | Repository | Version / Tag | Tag Commit | `main HEAD` | GitHub Release & Assets | ขนาด Wheel (`macosx_10_12_x86_64`) | Zenodo Version DOI | Zenodo Concept DOI |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **Layer 0** | `CoreHub` | `0.1.5` (`v0.1.5`) | `3d0e146` | `dcff352` *(หลัง `b02b856`, `7dc502f`)* | `HTTP 200` (`draft=False`, `2026-12-17T11:26:18Z`) | — | `10.5281/zenodo.25329874` | `10.5281/zenodo.25091770` |
| **Layer 1** | `AnemoCore` | `0.3.7` (`v0.3.7`) | `e8ce580` | `a8ce43e` | `HTTP 200` (`4` assets) | `0.5829 MiB` | `10.5281/zenodo.25317517` | `10.5281/zenodo.24495519` |
| **Layer 1** | `StromaCore` | `0.1.4` (`v0.1.4`) | `a103c4d` | `394bc3f` | `HTTP 200` (`3` assets) | `0.2860 MiB` | `10.5281/zenodo.25317518` | `10.5281/zenodo.24572198` |
| **Layer 1** | `InvariaCore` | `0.2.4` (`v0.2.4`) | `a93043e` | `09639b8` | `HTTP 200` (`6` assets) | `0.2527 MiB` | `10.5281/zenodo.25324669` | `10.5281/zenodo.24570186` |
| **Layer 1** | `AetioCore` | `0.1.8` (`v0.1.8`) | `51ac257` | `9415519` | `HTTP 200` (`6` assets) | `0.6382 MiB` | `10.5281/zenodo.25318158` | `10.5281/zenodo.24568458` |
| **Layer 2** | `ICSO-Core` | `0.1.4` (`v0.1.4`) | `2cb354c` | `a023363` *(หลัง `8d2d213`)* | `HTTP 200` (`4` assets) + PyPI `0.1.4` (`200 OK`) | `0.2307 MiB` | `10.5281/zenodo.25323564` | `10.5281/zenodo.25149707` |
| **Portal** | `ecowind-benchmarks` | `v0.1.0` | — | `67f7714` | Benchmark & dataset portal | — | — | — |
| **Layer 3 (Py)** | `icso-ai` | `0.1.0` | — | `61e0c9b` *(local)* | `local git init` แล้ว (`61e0c9b`; ยังไม่มี remote/CI) | — | — | — |
| **Layer 3 (Rust)** | `icso-dl-rust` | `0.1.0` | — | `84a69cb` *(local)* | `local git init` แล้ว (`84a69cb`; ยังไม่มี remote/CI) | — | — | — |

---

# บทที่ 1: บทนำ กรอบโครงการ ECO-WIND และขอบเขตวิจัย

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

---

## 1.1 ที่มาของปัญหาเชิงอุตสาหกรรม (Industrial SCADA & Edge PLC Constraints)
ระบบเฝ้าระวังและควบคุมกังหันลมและโรงไฟฟ้าอัจฉริยะผ่านข้อมูล **SCADA (Supervisory Control and Data Acquisition)** และ **PLC (Programmable Logic Controller)** เผชิญข้อจำกัดทางคณิตศาสตร์และฮาร์ดแวร์พร้อมกัน 4 ประการ ได้แก่:

1. **ความไม่สมบูรณ์แบบไม่สุ่ม (MNAR — Missing Not At Random):** ข้อมูลเซนเซอร์มักสูญหายหรือถูกตัดทอนในช่วงที่ความเร็วลมสูงจัด กำลังไฟฟ้าถูกจำกัดขอบเขต $[L_i, U_i]$ (Curtailment / Rated Cap) หรืออุปกรณ์เข้าสู่โหมดป้องกัน ซึ่งทำให้ตัวประมาณค่ามาตรฐานแบบ Gaussian/MSE เกิดความเอนเอียงเชิงระบบ
2. **การโจมตีและสัญญาณรบกวนแบบ False Data Injection Attack (FDIA):** ค่าผิดปกติแบบฉับพลันหรือการฉีดข้อมูลเท็จเข้าสู่บัสสื่อสารอุตสาหกรรม (Modbus TCP / PROFINET) สามารถทำให้ตัวแบบเชิงเส้นหรือ GBDT ที่ไม่ทนทานเกิดค่าทำนายเบี่ยงเบนอย่างรุนแรง
3. **งบประมาณเวลาและหน่วยความจำบน Edge PLC:** รอบสแกนของ PLC เชิงอุตสาหกรรม (เช่น Siemens SIMATIC Industrial Edge, Rockwell FactoryTalk AI, Schneider EcoStruxure Edge AI) ต้องการเวลาประมวลผลระดับ `< 1 ms` ต่อรอบ และหน่วยความจำ `Peak RSS <= 150.0 MiB` โดยปราศจากไลบรารี C/FORTRAN BLAS (`OpenBLAS`, `LAPACK`) หรือ CUDA Runtime
4. **ความถูกต้องเชิงตัวเลขและการรับรองความปลอดภัย (Certified Safety):** โมเดล ML/AI แบบดั้งเดิมมักขาดขอบเขตความมั่นใจแบบ Anytime-Valid และขาดการคงสมบัติเชิงฟิสิกส์ (Port-Hamiltonian energy conservation, Lyapunov stability)

## 1.2 กรอบการสนับสนุนและเป้าหมายทางวิศวกรรม
ระบบนิเวศ **`*Core` / `ICSO-Core`** ได้รับการพัฒนาภายใต้โครงการ **EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)** โดยมีเป้าหมายหลัก 4 ด้าน:
- **Pure-Rust `#![no_std]` + Zero-BLAS + Zero-Heap Hot Path:** แกนคำนวณหลักคอมไพล์ได้ทั้งในโหมดฝังตัว (`--no-default-features`) และโหมดมาตรฐาน
- **Multi-Language Interoperability:** ส่งออก Python Wheels (`PyO3`/`maturin`) ขนาด `< 5 MiB` (ปล่อย GIL, Zero-Copy NumPy/Polars) และแพ็กเกจ R (`extendr`, CRAN-ready)
- **Strict Numerical Stability (Anti-Math-Washing):** ป้องกัน Cancellation, Underflow และ Rounding Error ในการคำนวณฟังก์ชันพิเศษและการปรับปรุงความหนาแน่นความน่าจะเป็น
- **End-to-End Edge Export & Parity:** เชื่อมต่อจาก Layer 3 Python (`icso-ai`) ไปยัง Layer 3 Rust (`icso-dl-rust` / `icso-micro-nn`) ด้วยรูปแบบ Edge Binary 32-byte header ที่ตรวจสอบ IEEE 802.3 CRC32 ได้

## 1.3 ขอบเขตงานวิจัย 48 โมดูลหลัก และแผนต่อยอดระยะถัดไป
ระบบนิเวศครอบคลุมการบูรณาการเชิงลึกของงานวิจัย **48 โมดูลหลัก** กระจายตามลำดับชั้น (Layer 0 -> 1 -> 2 -> 3) โดยแยกขอบเขตของเปเปอร์ที่มีรหัสใกล้กันอย่างชัดเจนตั้งแต่ต้นเล่ม:
- **Discrete-Gradient AVF Port-Hamiltonian Sheaf Integrator:** *Discrete-Gradient Average Vector Field (AVF) Port-Hamiltonian Sheaf Integrator* อยู่ใน `ICSO-Core/crates/icso-op/src/port_hamiltonian_sheaf.rs` (และใช้ต่อใน `icso-dl` บล็อก `DiscreteGradPhResidual`)
- **High-Breakdown Power-Law Chirp RUL Estimator:** *High-Breakdown Power-Law Chirp RUL Estimator* อยู่ใน `AnemoCore/crates/anemocore/src/chirp_rul.rs` (และโมดูล Python `icso_ml/survival/chirp_rul.py`)

สำหรับการขยายขีดความสามารถระยะถัดไป **แผนต่อยอดระยะถัดไป** ได้รับการจัดทำโครงร่างสถาปัตยกรรมไว้ในบทที่ 8 ภายใต้สถานะ **`[DESIGN / PLANNED]`** (ยังไม่นำเข้าสู่โค้ดหลักจนกว่าจะผ่านการทวนสอบเชิงทฤษฎีและ Benchmark ตามรอบเวอร์ชันถัดไป)

---

# บทที่ 2: สถาปัตยกรรม 8 Repositories และมาตรฐาน Golden CI

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

---

## 2.1 โครงสร้าง Acyclic Dependency DAG (Layer 0 -> Layer 1 -> Layer 2 -> Layer 3)
ระบบนิเวศทั้งหมดยึดหลัก **Strict Acyclic Dependency DAG** เพื่อป้องกันการพึ่งพาวงกลมและแยกส่วนแกนฝังตัว (`#![no_std]`) ออกจากส่วนประสานงานระดับสูง:

![แผนภาพสถาปัตยกรรมระบบนิเวศ *Core และ ICSO-Core](./assets/fig_mermaid_01_nop.png)

## 2.2 เหตุผลเชิงสถาปัตยกรรมของการคุมจำนวนคลัง Layer 3
เพื่อควบคุมภาระการบำรุงรักษา CI/CD และป้องกันการกระจายตัวของคลังซ้ำซ้อน จึงยุบส่วนขยาย Layer 3 ออกเป็นเพียง 2 Workspace หลัก ได้แก่:
1. **`icso-ai/` (Python Monorepo):** รวม `icso-model-spec`, `icso-bench`, `icso-ml` และ Scaffolds (`icso-dl`, `icso-llm-guard`) ไว้ด้วยกัน โดยบังคับแยก `icso-ml` ออกจาก `torch` (ห้าม `icso-ml` ดึง `torch` เข้าโปรเซส) เพื่อรักษาสภาพแวดล้อม Zero-CUDA และ `Peak RSS` ต่ำสำหรับงาน GBDT/Edge
2. **`icso-dl-rust/` (Rust Workspace):** รวม `icso-micro-nn` (`#![no_std]`, Zero-Dependency) และ Scaffolds (`icso-burn-backend`, `icso-onnx-hook`) ทำให้จำนวนคลังพัฒนาทั้งระบบอยู่ที่ **8 Repositories** (และรวมเป็น **9 Repositories** เมื่อนับรวมพอร์ทัล `ecowind-benchmarks`)

## 2.3 การแยกโหมด Zero-CUDA Edge vs. GPU Workstation
| มิติเปรียบเทียบ | โหมด Edge / PLC (`Zero-CUDA`) | โหมด GPU Workstation (Scaffolds) |
| :--- | :--- | :--- |
| **คลังที่รับผิดชอบ** | `CoreHub`, 4 Spokes, `ICSO-Core`, `icso-ml`, `icso-micro-nn` | `packages/icso-dl/`, `crates/icso-burn-backend/`, `crates/icso-onnx-hook/` |
| **คุณสมบัติแกนคำนวณ** | `#![no_std]`, `libm`, `#![forbid(unsafe_code)]`, Zero-BLAS | Pure-PyTorch GPU Ops (`AMP fp32-guarded zones`), `burn`/`wgpu` |
| **ขนาดและหน่วยความจำ** | Python Wheel `< 5 MiB` (`0.2307–0.6382 MiB`), Pure-Rust RSS `<= 150.0 MiB` | ใช้หน่วยความจำ GPU/Workstation (ไม่รันใน Edge CI) |
| **การสื่อสารข้ามชั้น** | `.icso` 32-byte header + IEEE 802.3 CRC32 + 8-byte aligned | Interchange `manifest.json` + `.npz` / `safetensors`-ready |

## 2.4 มาตรฐาน Golden CI และ Anti-Math-Washing Numerical Guards
ทุกคลังในระบบนิเวศปฏิบัติตามเกณฑ์ Golden CI และตัวป้องกันความคลาดเคลื่อนเชิงตัวเลขดังนี้:
- **Zero C/FORTRAN BLAS:** ตรวจสอบ `Cargo.lock` ทุกคลังต้องไม่พบ `openblas`, `blas-src`, `lapack-src`, `ndarray-linalg`
- **Reproducibility & Licensing:** กำหนด `SEED = 42` และสัญญาอนุญาต Dual License `MIT OR Apache-2.0`
- **Inverse Mills Ratio:** คำนวณ $\lambda(z) = \phi(z)/\Phi(z)$ ผ่าน `scipy.special.erfcx` และใช้ Laplace Continued Fraction 28 ชั้นสำหรับ $z + \lambda(z)$ เมื่อ $z < -10$ เพื่อป้องกัน Catastrophic Cancellation
- **Integer Lifting:** ใช้ `UP_SCALE` แบบจำนวนเต็ม (shift `>> 1`, `>> 2`) โดยไม่พึ่ง `fesetround` ของฮาร์ดแวร์
- **Born-Hermite:** ใช้ Normalized 3-Term Hermite Recurrence บนกริด `float64` และสะสมผลรวมใน `f64`
- **Release CI Decoupling:** แยก `macos-latest` (`aarch64`) ออกเป็น job อิสระ `build-wheels-macos-arm64` (`continue-on-error: true`, รองรับ `skip_macos_arm64`) เพื่อให้ `ubuntu-latest`, `windows-latest`, `macos-15-intel` ออก Release ได้โดยไม่ติดคิว timeout 15 นาที

---

# บทที่ 3: Layer 0 — แกนรากฐาน `CoreHub v0.1.5`

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

---

## 3.1 ภาพรวม Workspace `CoreHub v0.1.5`
`CoreHub` (`v0.1.5`, tag `3d0e146`, `main dcff352` (หลัง v1 `c91f67c`, v2 `53cab06`, v3 `76fd1c6`, `7dc502f`, `b02b856`)) ทำหน้าที่เป็น Layer-0 Primitives, Benchmark Suite และ Umbrella Documentation Portal ประกอบด้วย 5 Workspace Crates ได้แก่ `core-nonparam`, `core-ops`, `core-wavelet`, `core-verify`, และ `corehub-py`

## 3.2 Crate `core-nonparam` (`#![no_std]`, Zero-Heap)
`core-nonparam` รวมตัวประมาณค่าสถิติไร้พารามิเตอร์และการตรวจจับความผิดปกติที่ทำงานได้โดยไม่พึ่งพา Heap (`--no-default-features` ใช้ `libm`):
- **โมดูลที่รีแฟกเตอร์รองรับ Slice `#![no_std]`:**
 - `chatterjee.rs`: เปิด `chatterjee_xi_slice(x, y, scratch)` (แก้ tie-correction) และ `azadkia_chatterjee_tn(y, x, z_cond, scratch)` สำหรับวัดการพึ่งพาแบบมีเงื่อนไข $T_n \in [0, 1]$
 - `theil_sen.rs`: เปิด `fast_theil_sen_slice(x, y, scratch)` แบบ Zero-Heap ทนทานต่อค่าผิดปกติ 29.3%–50%
 - `rank_eprocess.rs`: เปิด helper `log_wealth_increment()` ต่อรอบสำหรับให้ `CertifiedLogEProcess` ใช้งาน
- **โมดูลใหม่ (Log-q, Entanglement, Thermal & Missingness):**
 - `logq_frame.rs`: เฟรม $\ln_q$ สำหรับการแยกสเกลพลังงานและสเปกตรัม
 - `entanglement_rank.rs`: การจัดอันดับความเกี่ยวพันเชิงสเปกตรัมสำหรับ Rank-Adaptive Learning
 - `thermal_logq.rs` & `thermo_entangle.rs`: ขอบเขตเชิงเทอร์โมไดนามิกส์บน Log-$q$ และ Entanglement
 - `missing_mech.rs`: ตัวจำแนกกลไกข้อมูลสูญหาย (MCAR/MAR/MNAR), `ImputationMode` (`born_hermite_sample`, fail-closed `Err("empty_donor_pool")`), `estimate_edge_tilt_gamma`, และ `gap_duration_tilted_born_pmm` (`MAX_CAND = 64`, log-sum-exp stabilized tilting, fallback `gamma = 0` เมื่อ `sigma1_sq <= 1e-12`)
 - ร่วมกับโมดูลฐานเดิม: `eval_stats.rs`, `pw_ad.rs` (Anderson-Darling / Runs Test), และ `tridiag_ops.rs`

## 3.3 Crate `core-ops` (`#![no_std]` + `alloc` opt-in)
ตรวจจาก `core-ops/src/lib.rs` (private local workspace) กำหนด `#![forbid(unsafe_code)]` พร้อม Shared Traits และ Error Type ดังนี้:
- **`CoreOpsError`:** `InvalidDimension`, `BufferTooSmall`, `NonHurwitz`, `SingularMatrix`, `NonConvergence`, `InvalidConfig`, `NumericalInstability`
- **Shared Traits:**
 - `MatrixFreeOp`: `dim(&self) -> usize`, `matvec(&self, x: &[f64], out: &mut [f64])` สำหรับตัวดำเนินการเชิงเส้น $O(n)$ / $O(n \log n)$ / $O(n^{1.5})$
 - `SheafCsrView`: `n_nodes()`, `row_ptr()`, `col_idx()`, `edge_weights()`, `matvec_laplacian(x, out)` สำหรับ Sheaf Laplacian แบบ Pure-Slice `#![no_std]`
 - `SmoothLoss`: `value_grad(y, z)` และ `curvature_upper_bound()` สำหรับ GSOR & Proximal-Woodbury ADMM
 - `SafeProjection`: `project_in_place(u_nom, eps_fp, u_out)`
 - `DiscreteGradientPhOp`: `energy(z)` และ `step_avf(z_k, u_k, dt, z_next, scratch)`
- **โมดูลคณิตศาสตร์และตัวแก้สมการ:**
 - `math_special.rs` (3-term normalized Hermite basis), `gsor_sheaf.rs`, `sem_pca_sheaf.rs`, `fisher_arrhenius.rs`, `tropical_arrhenius.rs`, `mfg_arrhenius_bid.rs`, `ot_fleet_arrh.rs`, และ `thermo_speed_limit.rs`

## 3.4 Crate `core-wavelet` (`#![no_std]`, Zero-BLAS)
ตรวจจาก `core-wavelet/src/lib.rs` (private local workspace) กำหนด `#![forbid(unsafe_code)]`, 3 Shared Traits (`WaveletFilter`, `LiftingScheme<T>`, `MultiScaleBank`), Radix-2 FFT/IFFT แบบ iterative ไร้ Heap (`fft_radix2_in_place`) และครบทั้ง **8 โมดูล**:
1. `scattering.rs`: 2nd-order analytic Morlet `WaveletScattering` ($S^{(0..2)}$) คงพลังงานและเสถียรต่อการยืดหด $\varepsilon \in [-0.2, 0.2]$
2. `sheaf_wavelet.rs`: `ChebyshevSheafWavelet` บน `MatrixFreeOp` ความซับซ้อน $O(K |E| d^2)$
3. `fsst2.rs`: 2nd-order Synchrosqueezing Transform สำหรับสัญญาณความถี่แปรผันตามเวลา
4. `lifting_int.rs`: In-place integer CDF 5/3 (`>> 1`, `>> 2`, 0-bit error บนสัญญาณ ADC 16-bit)
5. `lifting_robust.rs`: `MedianLifting` และ `TheilSenLifting` (เรียก `fast_theil_sen_slice`) ทนต่อ spike $\pm 10^{12}$
6. `leaders_multifractal.rs`: Wavelet Leaders สำหรับการวิเคราะห์ Multifractal
7. `shearlet.rs`: Directional Shearlet filterbank สำหรับโครงสร้าง 2D/Wake
8. `modwt.rs`: Maximal Overlap Discrete Wavelet Transform แบบ causal zero-padding

## 3.5 Crate `core-verify` (`std`-only) และ `corehub-py`
- **`core-verify`:** รันเฉพาะฝั่ง Host (`std`-only) มี `proof_dag_pruner.rs` สำหรับตรวจและตัดทอน Proof DAG รวมถึงตัวช่วยทวนสอบเชิงรูปแบบ
- **`corehub-py`:** ตรวจจาก `corehub-py/src/lib.rs` (private local workspace) เปิด PyO3 bindings (ปล่อย GIL ผ่าน `py.allow_threads`) สำหรับแกน `core-nonparam` ได้แก่ `RankEProcess`, `chatterjee_xi`, `asymmetric_orientation`, `azadkia_chatterjee_tn`, `fast_theil_sen`, `spatial_median`, `runs_test`, `friedman_test`, `nemenyi_cd`, และ `wilcoxon_signed_rank`

---

# บทที่ 4: Layer 1 — 4 Spoke Repositories (`AnemoCore`, `StromaCore`, `InvariaCore`, `AetioCore`)

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

---

## 4.1 `AnemoCore v0.3.7` (พลศาสตร์ลม 3D Wake, Arrhenius และพยากรณ์กังหัน)
- **เมทาดาทา:** `v0.3.7` (tag `e8ce580` / `main a8ce43e`), Version DOI `10.5281/zenodo.25317517` (Concept `10.5281/zenodo.24495519`), ขนาด Wheel `0.5829 MiB` (`128` Python exports), พบ `120` `#[test]` ใน `crates/`

### 4.1.1 การรีแฟกเตอร์และส่วนขยาย CFD 3 มิติ
- `od_scsa.rs`: รองรับ pre-focused buffer ที่ส่งต่อมาจาก `diffraction_comb.rs` (`NSlitRecursiveComb`) เพื่อลดการสแกนซ้ำในตัวดำเนินการ Semiclassical Schrödinger $H_h = -h^2 \Delta - V$
- `crates/anemocore-cfd3d`: เปิด read-only slice accessors สำหรับสนามความเร็ว `u`, vorticity `omega`, และอุณหภูมิ `temp` ภายใต้ feature gate `#[cfg(feature = "cfd3d")]` พร้อม `Lbm3dSolver` (Matrix-Free 3D LBM-LES) และ `lbm3d_helicity_arrh.rs` สำหรับวิเคราะห์ Helicity ร่วมกับ Arrhenius

### 4.1.2 โมดูลหลัก สมการ และ Paper Mapping
| โมดูล (`.rs`) | Paper | Struct / Public API หลัก | สมการและแนวคิดเชิงตัวเลข |
| :--- | :---: | :--- | :--- |
| `circular_tobit.rs` | `Tobit-Olsen` | `CircularTobitModel` | Two-sided Tobit Olsen $(\gamma, h)$ บน $[L_i, U_i]$ ร่วมกับมุม $\cos(k\theta), \sin(k\theta)$ |
| `conformal_survival.rs` | `IPCW-Conformal` | Split-Conformal & IPCW Survival | ช่วงทำนาย $\hat{q}_{1-\alpha}$ ถ่วงน้ำหนัก $1/p_{\text{obs}}$ ใต้ MNAR |
| `chirp_rul.rs` | **`Chirp-RUL`** | `ChirpRulEstimator::fit_theil_sen_beta` | *High-Breakdown Power-Law Chirp RUL Estimator* ($f(t)^{-\frac{1}{\beta}}$ หาจุด singularity $t_{\text{fail}}$ ด้วย Theil-Sen) — **แยกจาก `AVF-PH-Sheaf` ในบทที่ 5** |
| `diffraction_comb.rs` | `NSlit-Comb` | `NSlitRecursiveComb` | กรองฮาร์มอนิกแบบ $N$-slit recursion ก่อนเข้า OD-SCSA |
| `arrhenius_stochastic.rs` | `Arrhenius-Stoch` | `jensen_corrected_dose`, `born_arrhenius_expectation` | Two-sided Jensen gap enclosure สำหรับอัตราเร่งการเสื่อมสภาพ $\mathbb{E}[e^{-E_a/(RT)}]$ |
| `eyring_vft_sheaf.rs` | `Eyring-VFT-Sheaf` | `eyring_vft_rate`, `curvature_kappa_a`, `sheaf_multi_fleet_ea` | Eyring/VFT non-Arrhenius curvature + Theil-Sen / GSOR Sheaf ข้ามฟลีต |
| `flash_temp_grating.rs` | `Flash-Grating` | `N`-fold noise-induced bias suppression | ลดอคติความผันผวนอุณหภูมิฉับพลันด้วย Flash-Temp Grating |
| `fractional_arrhenius.rs` & `polymer_knot_kinetics.rs` | `Frac-Arrhenius` | Fractional Arrhenius / Knot Kinetics | จลนศาสตร์การเสื่อมสภาพแบบ Fractional order |
| `scada_fleet.rs` & `parabolic_rom.rs` | `SCADA-Fleet` / Tier II | `parabolic_wake_march` | แบบจำลอง Wake 2D Parabolic ROM และรวมข้อมูลฟลีต (`#[cfg(feature = "fleet")]`) |

$$k_{\text{Arrh}}(T) = A \exp\!\left(-\frac{E_a}{R T}\right), \qquad f(t) = c (t_{\text{fail}} - t)^{-\beta} \implies f(t)^{-1/\beta} \propto (t_{\text{fail}} - t)$$

### 4.1.3 Python Bindings และ Firmware `STM32F401`
- `bindings/python`: เปิด 128 exports ใน `anemocore 0.3.7` (รวม `CircularTobitModel`, `parabolic_wake_march`, `od_scsa_analyze`, `py_causal_modwt_db4`, และ `Lbm3dSolver` เมื่อเปิด `cfd3d`) ส่วนโมดูลใหม่ `Arrhenius-Stoch, Eyring-VFT-Sheaf, Flash-Grating, Frac-Arrhenius, LBM3D-Helicity, SCADA-Fleet` ยังอยู่เฉพาะใน Rust (`python_fallback` ใน Layer 3)
- `firmware/stm32f401`: ตรวจจาก `firmware/stm32f401/Cargo.toml` (private local workspace) และ `src/lib.rs` (private local workspace) พบเป็นเฟิร์มแวร์ `#![no_std]` (`opt-level = "z"`, `lto = true`, `publish = false`) ที่เชื่อม `anemocore` (`default-features = false`) ผ่าน 3 โมดูลคือ `FixedPointRingBuffer`, `FaultAlarmEvaluator`, และ `EdgePipeline::process_dma_frame`

---

## 4.2 `StromaCore v0.1.4` (ความหนาแน่น Born-Hermite, ACI และสเปกตรัมฟื้นตัว)
- **เมทาดาทา:** `v0.1.4` (tag `a103c4d` / `main 394bc3f`), Version DOI `10.5281/zenodo.25317518` (Concept `10.5281/zenodo.24572198`), ขนาด Wheel `0.2860 MiB` (`24` Python exports), พบ `8` `#[test]` ใน `crates/`

### 4.2.1 โมดูลหลักและ Trait แยกส่วน
- **`born_hermite.rs`:** นิยาม Trait `BornDensity` และ `BornHermiteDensity` ด้วยฟังก์ชันคลื่น $\psi(z) = \sum_{k=0}^{M} c_k h_k(z)$ ($\|c\|_2 = 1$) โดยความหนาแน่น $p(z) = |\psi(z)|^2 \ge 0$ และการันตี $\int_{-\infty}^{\infty} p(z)\,dz = 1$
- **`fp_spectral_gap.rs`:** เปิด helpers คำนวณช่องว่างสเปกตรัม Fokker-Planck $\lambda_2 - \lambda_1$ เพื่อวัดอัตราการลู่เข้าสู่สมดุลของระบบสุ่ม
- **โมดูลสำคัญอื่น:** `born_weibull.rs`, `conformal_aci.rs` (`OnlineAci` ปรับระดับความเชื่อมั่น $\alpha_t$ แบบออนไลน์), `curved_arrhenius.rs`, `kramers_nonasymp.rs`, `lindblad_aging.rs` (`Lindblad-Aging` — Open Quantum CPTP Lindblad degradation cell), `tunneling_escape.rs` (`barrier_transmission_exact`), `tur_entropy.rs` (`TUR-Entropy` — Thermodynamic Uncertainty Relation), และ `engine.rs` (`StromaRegressor` / `StromaModel`)
- `bindings/python`: เปิด 24 exports (เช่น `StromaRegressor`, `born_weibull_*`, `born_aci_step`, `fp_spectral_gap`, `fast_theil_sen`) ส่วน `Curved-Arrhenius, Kramers-NonAsymp, Lindblad-Aging, TUR-Entropy` ยังไม่มี PyO3 binding

---

## 4.3 `InvariaCore v0.2.4` (Sheaf Curvature, SpanGuard และ Antipodal Guard)
- **เมทาดาทา:** `v0.2.4` (tag `a93043e` / `main ec8f06c`), Version DOI `10.5281/zenodo.25324669` (Concept `10.5281/zenodo.24570186`), ขนาด Wheel `0.2527 MiB` (`38` Python exports ใน `invariacore`), พบ `20` `#[test]` ใน `crates/`

### 4.3.1 การรีแฟกเตอร์ `#![no_std]` และโครงสร้าง 2 Crates
- **`invariacore-core` (`#![no_std]`):**
 - แชร์ค่าคงที่ `pub const R_GAS: f64 = 8.314_462_6` ใน `lib.rs` เพื่อให้โมดูลเทอร์โมไดนามิกส์ทำงานได้ในโหมด `--no-default-features`
 - `sheaf_schrodinger.rs`: รีแฟกเตอร์ `CellularSheafLaplacian` ให้ implement `MatrixFreeOp` และ `SheafCsrView` แบบ Zero-Copy CSR
 - โมดูลความปลอดภัยและโทโพโลยี: `sheaf_curvature.rs`, `span_guard.rs` (`Span-Guard` — Tri-Regime Rayleigh polarity guard), `antipodal_coincidence.rs`, `drift_filter.rs` / `fdia_observer.rs`, `tropical_sheaf` / `phase_braid.rs`, `zerosum_thermal.rs` / `thermal_spanguard.rs`
- **`invariacore-dl` (`bindings/python-dl` -> `invariacore_dl`):** แยกเลเยอร์โครงข่าย Sheaf/Spectral (`dim_net.rs`, `sheaf_net.rs`, `spectral_net.rs`, `spectral_rmt.rs`, `tape.rs`) ออกเป็นแพ็กเกจ PyPI คู่ขนาน โดย `invariacore` เปิด 38 exports (`sheaf_schrodinger_localize`, `l1_sheaf_energy`, `fit_theil_sen_edge`, `RankEProcess`) ส่วน `FDIA-Observer, Phase-Braid, ZeroSum-Thermal` ยังไม่มี PyO3 binding

---

## 4.4 `AetioCore v0.1.8` (PLSc-SEM, Rank-DAG และ Scale-Separated Causality)
- **เมทาดาทา:** `v0.1.8` (tag `51ac257` / `main 9415519`), Version DOI `10.5281/zenodo.25318158` (Concept `10.5281/zenodo.24568458`), ขนาด Wheel `0.6382 MiB` (`18` Python exports ใน `aetiocore_sem`), พบ `68` `#[test]` ใน `semflow/` และ `semflow-dl/`

### 4.4.1 สถาปัตยกรรม 8 Crates และโมดูลเชิงสาเหตุ
- **Workspace 8 Crates:** `sem-traits`, `sem-dsl`, `sem-autodiff`, `sem-pls`, `sem-cb`, `sem-py` (`aetiocore_sem`) และ `semflow-dl-core`, `semflow-dl-py` (`aetiocore_sem_dl`)
- **`semflow/crates/sem-pls/`:**
 - `chatterjee_dag.rs`: `RankDagDiscovery` และ `discover_scale_separated_dags` ซึ่งเชื่อมกับ `core_wavelet::modwt` เพื่อค้นพบโครงสร้างเชิงสาเหตุแยกตามสเกลความถี่
 - `lib.rs`: เพิ่ม Auto-Rank Selection (`fit_pls_with_auto_rank`) โดยใช้ `renyi2_rank_floor` จาก `core-nonparam`
 - `causal_jnf.rs` (`std`-only): `CausalJnf` สำหรับแยกองค์ประกอบ Jordan Normal Form ของกราฟเชิงสาเหตุ
- `sem-py`: เปิด 18 exports (`fit_pls_f64`/`f32`, `fit_cb_f64`/`f32`, `discover_rank_dag`, `rank_dependence_pair`) ส่วน `Entanglement-Rank/MODWT-DAG` และ `Causal-JNF` ยังอยู่เฉพาะใน Rust

---

## 4.5 ตารางเปรียบเทียบเชิงขวางของ 4 Spoke Repositories
| Spoke Repo | การพึ่งพา `CoreHub` | Feature Flags หลัก | `#![no_std]` Core | Python Exports | โมดูลที่ยังไม่มี PyO3 Binding |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`AnemoCore v0.3.7`** | `core-nonparam`, `core-ops`, `core-wavelet` | `std`, `aero`, `econ`, `cfd3d`, `fleet` | รองรับ | `128` | `Arrhenius-Stoch, Eyring-VFT-Sheaf, Flash-Grating, Frac-Arrhenius, LBM3D-Helicity, SCADA-Fleet` |
| **`StromaCore v0.1.4`** | `core-nonparam`, `core-ops`, `core-wavelet` | `std` | รองรับ | `24` | `Curved-Arrhenius, Kramers-NonAsymp, Lindblad-Aging, TUR-Entropy` |
| **`InvariaCore v0.2.4`** | `core-nonparam`, `core-ops`, `core-wavelet` | `std`, `physics`, `finance`, `audit` | รองรับ | `38` (`+dl`) | `FDIA-Observer, Phase-Braid, ZeroSum-Thermal` |
| **`AetioCore v0.1.8`** | `core-nonparam`, `core-ops`, `core-wavelet` | `std` (`faer`, `rayon`) | Host `std` | `18` (`+dl`) | `Causal-JNF, Entanglement-Rank/MODWT-DAG` |

---

# บทที่ 5: Layer 2 — ระบบควบคุมวงปิด `ICSO-Core v0.1.4`, PLC Bridge และ Lean 4

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

---

## 5.1 แกนหลัก `icso-core`, `icso-op` และ `icso-stats` (`#![no_std]`, `#![forbid(unsafe_code)]`)
`ICSO-Core` (`v0.1.4`, tag `2cb354c` / `main 94b571a`, พบ `44` `#[test]` ใน `crates/`) ทำหน้าที่เป็น Layer-2 Closed-Loop Operator ที่หลอมรวมผลลัพธ์จาก `CoreHub` และ 4 Spokes เข้าสู่ระบบควบคุมแบบ Zero-Heap:

### 5.1.1 `icso-core` (`#![no_std]`)
- **Re-export Shared Traits:** ส่งต่อ `CoreOpsError`, `DiscreteGradientPhOp`, `MatrixFreeOp`, `SafeProjection`, `SheafCsrView`, `SmoothLoss` จาก `core-ops`
- **โครงสร้าง Zero-Heap:** กำหนด `DEFAULT_SEED = 42`, `MatrixView<'a, T>`, `MatrixMutView<'a, T>`, และ `FixedRingBuffer<T, const N: usize>` (alias ของ `RingBuffer<T, N>`) สำหรับหน้าต่างข้อมูลแบบ stack/inline
- **`IcsoError`:** ครอบคลุม `InvalidDimension`, `BufferTooSmall`, `SingularMatrix`, `NonHurwitz`, `OverflowRisk`, `InfeasibleProjection`, `NumericalInstability`, `InvalidConfig`, `NonConvergence` พร้อม `From<CoreOpsError>`

### 5.1.2 `icso-op`: ตัวดำเนินการ 5 ขั้นตอนและโมดูลความปลอดภัย
ตัวดำเนินการ `IcsoPipeline5Stage` ประสานงาน 5 ขั้นตอน ($\mathcal{L}_{\text{spec}} \to \mathcal{S}_{\text{sch}} \to \mathcal{G}_{\text{SPS}} \to \mathcal{C}_{\text{ACI}} \to \Pi_{\text{cons}}$) ร่วมกับโมดูลความปลอดภัยหลัก:
- **`lyapunov_bifurcation.rs`:** `lyapunov_margin` และ `project_bifurcation_safe_f32` ตรวจสอบเสถียรภาพ Hurwitz ของระบบ
- **`certified_guard.rs`:** `CertifiedLogEProcess` และ `project_tightened_safe_f32` ($\Pi_{\text{cons}}$) บังคับกรอบ $[l_i + \varepsilon_{\text{fp}}, u_i - \varepsilon_{\text{fp}}]$ เพื่อชดเชยความคลาดเคลื่อนจุดลอยตัว
- **`port_hamiltonian_sheaf.rs`:** *Discrete-Gradient Average Vector Field (AVF) Port-Hamiltonian Sheaf Integrator* คงสมดุลพลังงาน $H(z_{k+1}) - H(z_k) = \nabla_{\text{AVF}} H^\top (z_{k+1} - z_k)$ บน Sheaf — **แตกต่างจาก `Chirp-RUL` ในบทที่ 4 (`AnemoCore/chirp_rul.rs`) ซึ่งเป็นตัวประมาณค่า RUL แบบ Power-Law Chirp**
- **`thermal_budget_ctrl.rs`:** `pontryagin_shadow_derate` และ `ThermalZohCbfGuard` สำหรับควบคุมงบประมาณความร้อนด้วย Zero-Order-Hold Control Barrier Function
- **`fk_thermal_guard.rs`:** `certify_fk_network_margin` สำหรับขอบเขต Frank-Kamenetskii บนเครือข่ายความร้อน
- โมดูลเสริม: `ab_strassen.rs`, `sem_pca_sheaf.rs`, `sheaf_monarch.rs`

### 5.1.3 `icso-stats` (`#![no_std]`)
ตรวจจาก `icso-stats/src/lib.rs` (private local workspace) ให้บริการสถิติไร้พารามิเตอร์แบบ Zero-Heap ได้แก่ `rank_e_process_sequence` ($M_T = \prod_t (1 + \lambda (u_t - 0.5))$), `sequential_rank_e_value`, Chatterjee $\xi_n$ และ $T_n$, Fast Theil-Sen, Weiszfeld Spatial Median, Power-Weighted Anderson-Darling $A^2_{\text{PW}}$, และ `Q1EvalReport`

---

## 5.2 `icso-plc-bridge`: Industrial Scan Guard (`< 1 ms`)
ตรวจจาก `icso-plc-bridge/src/lib.rs` (private local workspace) แบ่งสถานะชัดเจน:
- **`[IMPLEMENTED]`:** `PlcStreamSimulator`, `EdgeAiClosedLoopBridge`, และชุดตรวจจับความผิดปกติระดับ `< 1 ms` ที่เรียก Lyapunov-Margin, Proof-DAG-Pruner, Span-Guard (`tri_regime_polarity_check`), Antipodal-Coinc (`zero_sum_antipodal_energy`, `DualRingCoincidenceGuard`), Thermal-Budget-CBF, และ FK-Thermal-Guard
- **`Cdf53TelemetryFrame`:** บีบอัด/คืนสภาพเฟรมข้อมูลจำนวนเต็มแบบ 0-bit error ผ่าน `Cdf53Int::default().forward_in_place` และ `inverse_in_place` พร้อมตรวจขอบเขต `overflow_bound` ($2^J \cdot B$)
- **การตรวจความสมบูรณ์ข้อมูลขาเข้า:** คัดกรองค่า `NaN`, `Inf`, และตรวจสถานะ endianness ในเฟรมจำลอง (`ModbusTcpCodec`, `ProfinetFrameCodec`, `OpcUaPayloadStub` อยู่ในสถานะ `[WIP]`; vendor SDK จริงสำหรับ Siemens SIMATIC Industrial Edge, Rockwell FactoryTalk AI, Schneider EcoStruxure Edge อยู่ในสถานะ `[PLANNED]`)

---

## 5.3 Cross-Language Bindings (`icso-py`, `icso-r`) & Release Size Profile
- **`icso-py`:** ใช้ `PyO3` + `maturin` ปล่อย GIL (`py.allow_threads`), เปิด `22` exports ใน `icso 0.1.4` (ครอบคลุม `ICSOOperator`, Lyapunov-Margin, Proof-DAG-Pruner, AVF-PH-Sheaf, Antipodal-Coinc, Thermal-Budget-CBF, FK-Thermal-Guard, และสถิติจาก `icso-stats`) ขนาด Wheel `0.2307 MiB` (`< 5 MiB`), เผยแพร่บน PyPI `icso-core 0.1.4` (`200 OK`) และ Zenodo Version DOI `10.5281/zenodo.25323564` (Concept `10.5281/zenodo.25149707`)
- **`icso-r`:** แพ็กเกจ R ผ่าน `extendr` (แยกออกจาก `default-members` ใน root `Cargo.toml` เพื่อความพร้อมระดับ CRAN)
- **ค่า `[profile.release]` จริงใน `ICSO-Core/Cargo.toml` (private local workspace):**
 `opt-level = "s"`, `lto = "fat"`, `codegen-units = 1`, `strip = true`

---

## 5.4 ข้อกำหนดเชิงรูปนัย (`lean4/ICSO/`)
ตรวจสอบไฟล์ทั้ง 3 ใน `ICSO-Core/lean4/ICSO/` แบบอ่านตรงจากดิสก์:
1. **`lakefile.lean` (`205` bytes):** ตั้งค่า `autoImplicit := false` และกำหนด target `ICSO` ประกอบด้วย `ICSO.VilleAndSafety` และ `ICSO.IntegerLifting`
2. **`VilleAndSafety.lean` (`3,912` bytes):** นิยาม `DiscreteEProcess`, `VilleBoundSpec` และพิสูจน์ 3 ทฤษฎีบทสำคัญบน `Rat`:
 - `ville_type1_error_bound`: $P(\text{alarm}) \cdot \frac{1}{\alpha} \le 1$
 - `certified_log_e_soundness`: หาก $\hat{L} - \hat{e} \ge \text{thr}$ แล้ว $L_{\text{exact}} \ge \text{thr}$
 - `tightened_projection_safety`: หาก $\hat{x} \in [\text{lo} + \varepsilon_{\text{fp}}, \text{hi} - \varepsilon_{\text{fp}}]$ และ $|x_{\text{exact}} - \hat{x}| \le \varepsilon_{\text{fp}}$ แล้ว $x_{\text{exact}} \in [\text{lo}, \text{hi}]$
3. **`IntegerLifting.lean` (`1,990` bytes):** นิยาม `fwdCdf53Step` / `invCdf53Step` / `overflowBound` และพิสูจน์:
 - `inv_cdf53_fwd_cdf53`: การผันกลับได้แบบ 0-bit (`invCdf53Step p u (fwdCdf53Step p u s d) = (s, d)`)
 - `overflow_bound_step` และ `overflow_bound_nonneg`: ขอบเขต $2^J \cdot B$

> **ผลทวนสอบเชิงรูปนัยจริง (`leanprover/lean4:v4.37.1`, Lake `5.0.0`, `ICSO-Core 8d2d213`):** รัน `lake build` สำเร็จครบ **`7 jobs`** (`0 errors`, **`0 sorry`**, **`0 admit`**, **`0 custom axiom`**; ปักเวอร์ชันใน `lean-toolchain` และตั้ง `srcDir := ".."` ใน `lakefile.lean`) และตรวจ `#print axioms` ทั้ง 5 ทฤษฎีบทหลักดังนี้:
> - `ville_type1_error_bound`, `certified_log_e_soundness`, `tightened_projection_safety` -> `[propext, Classical.choice, Quot.sound]`
> - `inv_cdf53_fwd_cdf53`, `overflow_bound_step` -> `[propext]` *(ไม่มี `sorryAx` หรือ axiom ภายนอก)*

---

# บทที่ 6: Layer 3 — Monorepo `icso-ai` และ Edge Runtime `icso-dl-rust`

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

---

## 6.1 การคัดกรอง 3-Group Backprop Screening (ป้องกัน Math-Washing)
ในการเชื่อมต่อแกนคำนวณทางฟิสิกส์เข้าสู่การเรียนรู้ของเครื่องและโครงข่ายประสาทเทียม ต้องแยกโมดูลตามความสามารถในการหาอนุพันธ์และข้อกำหนดความปลอดภัยออกเป็น 3 กลุ่ม:

| กลุ่ม (Group) | ขอบเขตการทำงาน | รายการ Papers / โมดูล | นโยบายการฝึกและการวางบน GPU/Edge |
| :--- | :--- | :--- | :--- |
| **Group A: Differentiable** | หาอนุพันธ์ได้ตรงตลอดเส้นทาง | `GSOR-Sheaf`, `MatrixFreeOp`, `Tobit-Olsen` (Tobit), `OD-SCSA / Born-Hermite` (Born-Hermite), `Sheaf-Curvature`, `AVF-PH-Sheaf` (`DiscreteGradPhResidual`), `LogQ-Frame/Thermal-LogQ`, `Kramers-NonAsymp`, `Lindblad-Aging` (`LindbladAgingCell`), `SCADA-Fleet`, `Tropical-Arrh` (`TropicalArrheniusHead`), `Fisher-Arrhenius` (Fisher-Rao), `Wavelet-Scattering`, `Sheaf-Wavelet`, `MODWT-DAG` | ฝึกแบบ end-to-end ได้; ฟังก์ชันพิเศษ (`erfcx`, Born normalization, PH energy) ต้องอยู่ในโซน `fp32`/`fp64`-guarded นอก `AMP autocast` |
| **Group B: Hybrid / Scheduled / Front-End** | สกัดคุณลักษณะล่วงหน้าหรือปรับพารามิเตอร์แบบสลับรอบ | `Entanglement-Rank` (`E-LoRA` rank-adaptive), `WSST2-FSST2` (`WSST2`), `Robust-Lifting` (`Median/Theil-Sen` lifting), `Multifractal-Leaders` (`Wavelet Leaders`), `Shearlet` (`Shearlet`) | ใช้เป็นตัวสกัดคุณลักษณะแบบ read-only หรือปรับ rank แบบ scheduled ระหว่าง epoch |
| **Group C: Runtime Guard / Discrete** | ตัวตัดสินใจไม่ต่อเนื่องและใบรับรองความปลอดภัย (**ห้ามยัดเข้า Autograd**) | `Lyapunov-Margin/Thermal-Budget-CBF/FK-Thermal-Guard` ($\Pi_{\text{cons}}$), `Proof-DAG-Pruner` (`ProofDag` / `CertifiedLogEProcess`), `Span-Guard/FDIA-Observer` (SpanGuard), `Antipodal-Coinc/Phase-Braid`, `ZeroSum-Thermal`, `CDF-5/3-Int` (CDF 5/3), `Missing-Mech` (Missingness Gate) | ทำงานเฉพาะตอน Inference / Closed-Loop Guard เท่านั้น |

---

## 6.2 สถาปัตยกรรม `icso-ai/` และ `icso-model-spec`
Monorepo `icso-ai/` แบ่งรูปแบบการบันทึกโมเดลเป็น 2 ชั้นชัดเจนใน `packages/icso-model-spec/`:
1. **Interchange Format (`manifest.json` + `weights.npz`):** เก็บพารามิเตอร์ (`schema_version`, `model_kind`, `dtype`, `circular_tobit_h`, `bounds_LU`, `born_hermite_c`, `soe_lambda_w`, `ipcw_quantile`) พร้อมน้ำหนักอาร์เรย์ (รองรับ `safetensors` เมื่อติดตั้งภายหลัง)
2. **Flat Little-Endian Edge Binary (`.icso`):** ออกแบบด้วย Header คงที่ **32 bytes** เพื่อ **8-byte alignment** บน ARM/MCU `#![no_std]` (Payload เริ่มที่ Offset `32`, แต่ละ Section มี Header 16 bytes `<4sIII` และ Section Payload ถูก pad ด้วย `0x00` ให้หาร 8 ลงตัวเสมอ):

| Byte Offset | ขนาด (Bytes) | ชนิดข้อมูล (LE) | ฟิลด์ | คำอธิบาย |
| :---: | :---: | :---: | :--- | :--- |
| `0..4` | `4` | `char[4]` | `magic` | ค่าคงที่ `b"ICSO"` |
| `4..6` | `2` | `u16` | `version` | เวอร์ชันรูปแบบ (ปัจจุบัน `1`) |
| `6..8` | `2` | `u16` | `flags_dtype` | bit 0: `1 = float64`, `0 = float32` |
| `8..12` | `4` | `u32` | `model_kind` | รหัสชนิดโมเดล |
| `12..16` | `4` | `u32` | `payload_len` | ความยาว Payload ทั้งหมด (ต้องหาร `8` ลงตัว) |
| `16..20` | `4` | `u32` | `crc32` | IEEE 802.3 CRC32 (`zlib.crc32`) คำนวณเฉพาะ `payload` |
| `20..24` | `4` | `u32` | `n_sections` | จำนวน Sections ใน Payload |
| `24..32` | `8` | `u64` | `reserved` | สำรอง (`0`) เพื่อให้ Offset แรกของ Payload อยู่ที่ `32` |

สำหรับการนำเข้าข้อมูล SCADA จาก `polars 2.0.0` ใน `signal_features.py` ใช้ `.to_numpy()` ควบคู่กับ `np.ascontiguousarray(..., dtype=np.float64)` และ `arr.setflags(write=False)` เพื่อตรวจความต่อเนื่องแบบ Read-Only โดยไม่ต้องเพิ่ม `pyo3-arrow` เข้า `icso-py`

---

## 6.3 `icso-ml` และสมการปิดรูป (`circular_tobit.py` & `born_hermite.py`)
### 6.3.1 `circular_tobit.py` (ล็อก `np.float64` ตลอดเส้นทาง)
- **การเข้ารหัสมุมต่อเนื่อง:** `encode_circular_angles` แปลงมุมลมเป็น $[\cos(k\theta), \sin(k\theta)]$ ให้ต่อเนื่องที่ $0^\circ/360^\circ$
- **Olsen Reparameterization $(\boldsymbol{\gamma}, h)$:** กำหนด $h > 0$, $\tau = \ln h$, $a_i = h L_i - \gamma_i$, $b_i = \gamma_i - h U_i$, $r_i = h y_i - \gamma_i$:
 $$\ell_i = \begin{cases} -\ln\Phi(a_i), & y_i \le L_i \\ \frac{1}{2}r_i^2 - \ln h + \frac{1}{2}\ln(2\pi), & L_i < y_i < U_i \\ -\ln\Phi(b_i), & y_i \ge U_i \end{cases}$$
 โดยอนุพันธ์เทียบ $\gamma_i$ คือ $g_i = \lambda(a_i)$ (ซ้าย), $\gamma_i - h y_i$ (กลาง), $-\lambda(b_i)$ (ขวา) และอนุพันธ์อันดับสอง $h_i = \lambda(z)(z + \lambda(z))$ (ซ้าย/ขวา) หรือ $1$ (กลาง)
- **เสถียรภาพหางการแจกแจง (`erfcx` + Laplace Continued Fraction 28 ชั้น):** `inv_mills_ratio(z)` ใช้ $\sqrt{2/\pi} / \operatorname{erfcx}(-z/\sqrt{2})$ ส่วน `mills_plus_z(z)` เมื่อ $z < -10$ ($t = -z > 0$) คำนวณ $z + \lambda(z) = \frac{1}{t + \frac{2}{t + \frac{3}{t + \dots}}}$ ลึก **28 ชั้น** ทำให้ที่ $z = -30.0$ ได้ $h_i \approx 0.998896$ และที่ $z = +30.0$ ได้ค่า $h_i > 0$ ใน `float64` ($\approx 4.4 \times 10^{-195}$) ปราศจาก Underflow/NaN
- **Block Coordinate Ascent & Guards:** `fit_circular_tobit_bca` สลับการเทรนต้นไม้ `xgboost 3.4.1` / `lightgbm 4.7.0` กับ 1D Newton + backtracking บน $\tau = \ln h$ โดยมี guard ตรวจ **$|I_0| \ge 1$** ก่อนอัปเดต $h$ (หมายเหตุ: สำหรับ GBDT วิธีนี้ลู่เข้าสู่จุดเหมาะเฉพาะถิ่น ไม่รับประกัน global optimum) และ `expected_power_bounded` บีบค่าคาดหวังให้อยู่ใน $[L_i, U_i]$ เสมอ (`0.00%` boundary violation)

### 6.3.2 `born_hermite.py`
ใช้ 3-term normalized Hermite recurrence $\psi(z) = \sum_{k=0}^{M} c_k h_k(z)$ ($\mathbf{c} = \mathbf{w}/\|\mathbf{w}\|_2$), NLL มี floor $\varepsilon = 10^{-12}$, และตัวปรับเรียบจลน์ $\mathcal{O}(M)$:
$$\mathcal{R}_{\text{smooth}}(\mathbf{c}) = \sum_{k=0}^{M}\left(k + \frac{1}{2}\right)c_k^2 - \sum_{k=0}^{M-2}\sqrt{(k+1)(k+2)}\,c_k c_{k+2}$$
$$\frac{\partial \mathcal{R}_{\text{smooth}}}{\partial c_m} = (2m+1)c_m - \sqrt{m(m-1)}c_{m-2} - \sqrt{(m+1)(m+2)}c_{m+2}$$
พร้อม tangent-space projection $\nabla_{\mathbf{w}}\mathcal{R}_{\text{smooth}} = (\nabla_{\mathbf{c}}\mathcal{R}_{\text{smooth}} - 2\mathcal{R}_{\text{smooth}}(\mathbf{c})\mathbf{c})/\|\mathbf{w}\|_2$, เอกลักษณ์ $\mathbb{E}[Z^2] + \mathcal{R}_{\text{smooth}} = 2\bar{N} + 1$ (ที่ $\varepsilon = 0$), และ `fisher_rao_natural_step`

### 6.3.3 โมดูลเสริมและ `icso-bench`
- `ipcw_conformal.py`: Weighted split-conformal quantile $\hat{q}_{1-\alpha}$ ถ่วงน้ำหนัก $1/p_{\text{obs}}$
- `chirp_rul.py`: Theil-Sen power-law singularity RUL estimator
- `certified_alarm.py`: เชื่อม `icso.RankEProcessGuard` ($\alpha = 0.05$)
- `missingness_gate.py` (`Missing-Mech` skeleton), `export/artifact.py`, และ `icso-bench` (`walk_forward_splits` มี embargo gap + `CatBoostBaseline` ผ่าน `catboost 1.2.10`)

---

## 6.4 สถานะ Python Bindings (`_bridge.py`)
`_bridge.py` บังคับเวอร์ชันขั้นต่ำ (`anemocore >= 0.3.7`, `stromacore >= 0.1.4`, `invariacore >= 0.2.4`, `aetiocore_sem >= 0.1.8`, `icso >= 0.1.4`) และรายงานสถานะรายฟังก์ชันดังนี้:

| สถานะ | จำนวน | รายการคีย์ใน `get_backend_report()["functions"]` |
| :--- | :---: | :--- |
| **`rust_wheel`** | `14` | `P79_circular_tobit_eval`, `P80_born_hermite_eval`, `P81_lyapunov_margin`, `P83_certified_log_e_process`, `P83_tightened_safe_projection`, `P84a_ph_avf_step`, `P86_logq_frame`, `P88_antipodal_coincidence_check`, `P89_conformal_survival`, `P93_pontryagin_shadow_derate`, `P106_pi_cons_fk_clamp`, `P111_fisher_rao_stroma`, `P113_scattering_modwt`, `P118_rank_dag` *(หมายเหตุ: เป็นการ map ผ่าน PyO3 wrappers ที่มีอยู่เดิมใน 5 wheels)* |
| **`python_fallback`** | `16` | `P82b_causal_jnf`, `P91_arrhenius_stochastic`, `P92_eyring_vft_sheaf`, `P94_flash_temp_grating`, `P96_sheaf_obstruction`, `P97_tropical_sheaf`, `P98_born_aci_drift`, `P100_stroma_wavelet`, `P101_lindblad_aging`, `P103_anemo_fatigue`, `P104_invaria_sheaf`, `P105_anemo_wake_sheaf`, `P107_stroma_spectral`, `P109_anemo_scada`, `P116_cdf53_telemetry`, `P120_scale_separated_dag` |

---

## 6.5 `icso-dl-rust` (`icso-micro-nn`) และ Scaffolds
- **`icso-micro-nn` (`#![no_std]`, Zero-Dependency, คอมไพล์และรันเทสต์แล้ว):** พาร์เซอร์อ่าน Header 32-byte, ตรวจสอบ IEEE 802.3 CRC32 (`crc32_ieee`), และ 8-byte alignment พร้อม `parse_sections` / `read_section_f64`
- **Scaffolds (ยังไม่ดึง `torch`/`burn`/`wgpu`/`onnx`):** `icso-burn-backend`, `icso-onnx-hook`, `icso-llm-guard` (4-gate verifier + `Q4_K_M`/`IQ4_XS` drift auditor), และ `icso-dl` (Pure-PyTorch Ops บน GPU เพื่อเลี่ยงคอขวด PCIe copy โดยมี 5 Drop-in Blocks: `DiscreteGradPhResidual` `AVF-PH-Sheaf`, `SheafCurvatureLoss` `Sheaf-Curvature`, `LindbladAgingCell` `Lindblad-Aging`, `TropicalArrheniusHead` `Tropical-Arrh`, `E-LoRA` `Entanglement-Rank`)

---

# บทที่ 7: การทวนสอบ CI/CD และผล Benchmark 5 แกนระดับ Q1 (`SEED = 42`)

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

---

## 7.1 Zero-BLAS Audit, Unit Tests, ขนาด Wheel และ CI/CD
- **Zero-BLAS Audit:** ตรวจสอบ `Cargo.lock` ของทั้ง 6 คลังหลัก (รวม `AetioCore/semflow/Cargo.lock` และ `ICSO-Core/crates/icso-r/Cargo.lock`) ไม่พบ `openblas`, `blas-src`, `lapack-src`, หรือ `ndarray-linalg` (`0` hits)
- **CI Release Decoupling:** แก้ปัญหา `macos-latest` (`aarch64`) queue timeout 15 นาที (`steps=0`, `cancelled`) โดยแยก job `build-wheels-macos-arm64` (`continue-on-error: true`, `skip_macos_arm64`) ออกจาก `build-wheels` ใน `InvariaCore`, `AnemoCore`, `StromaCore`, `AetioCore`, `ICSO-Core` พร้อม `force_release`, `skip-existing: true` และเพิ่ม `catboost_info/` ใน `.gitignore` ครบทั้ง 6 คลัง

| Repository / Workspace | จำนวน `#[test]` ในโค้ด | ผลรัน Unit Tests ที่บันทึกไว้ | ขนาด Wheel (`macosx_10_12_x86_64`) |
| :--- | :---: | :--- | :---: |
| `CoreHub v0.1.5` | `31` | `cargo test --workspace` ผ่าน (รวม `core-wavelet` 8 โมดูล) | — |
| `AnemoCore v0.3.7` | `120` | `cargo test` (default + `cfd3d`) ผ่าน | `0.5829 MiB` (`4` assets) |
| `StromaCore v0.1.4` | `8` | `cargo test` ผ่าน | `0.2860 MiB` (`3` assets) |
| `InvariaCore v0.2.4` | `20` | `cargo test` ผ่าน | `0.2527 MiB` (`6` assets) |
| `AetioCore v0.1.8` | `68` | `cargo test` ผ่าน | `0.6382 MiB` (`6` assets) |
| `ICSO-Core v0.1.4` | `44` | `cargo test --features icso-core/cfd3d` ผ่าน (`26`+ tests) | `0.2307 MiB` (`4` assets, PyPI `200 OK`) |
| `icso-ai` (Layer 3 Py) | `8` (Python) | `8 passed, 0 failed` (`SEED = 42`) | — |
| `icso-dl-rust` (`icso-micro-nn`) | `2` (Rust) | `cargo test -p icso-micro-nn`: `2 passed, 0 failed` | — |

---

## 7.2 ผล Benchmark 5 แกนระดับ Q1 (`CoreHub c91f67c`, `SEED = 42`, 54 Subprocesses)
- **รายการ `[NOT INSTALLED]` (ไม่สร้างตัวเลขสมมติ):** `ngboost, torch, PatchTST (official PyTorch), Anomaly Transformer (official PyTorch), SAITS / pypots (official PyTorch), Mamba-2 / mamba-ssm (official CUDA/PyTorch)`
- **ช่วง `Peak RSS` จากไฟล์ JSON จริง:** `star_core_icso` บน `real:*` = **`72.02–83.52 MiB`**, บน `synthetic_seed42` = **`31.79 MiB`** (`<= 150.0 MiB`); GBDT ทั้ง 4 ตัว = **`117.07–197.43 MiB`**; `[STYLE-APPROX]` = **`29.07–83.44 MiB`**

![เปรียบเทียบ Peak RSS (MiB) และ Inference Latency p50 (ms) ของ star_core_icso เทียบกับ 4 GBDT Baselines ข้าม 6 ชุดข้อมูล (v1, SEED = 42)](./assets/fig_bench_rss_latency.png)

| Dataset | Model | Kind | Clean MAE | RMSE | CRPS | MNAR IPCW MAE | FDIA 20% MAE | Anytime FAR | Cov95 | p50 (ms) | Peak RSS (MiB) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `real:smarteole` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.7879 | 1.0673 | 0.5854 | 0.8373 | 0.8077 | 0.0000 | 0.8222 | 0.4739 | 74.20 |
| `real:smarteole` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.7589 | 1.0408 | 0.5705 | 0.8086 | 0.7702 | 0.0440 | 0.8056 | 0.5385 | 183.55 |
| `real:smarteole` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.7588 | 1.0397 | 0.5661 | 0.8100 | 0.7626 | 0.0429 | 0.8167 | 1.1817 | 184.78 |
| `real:smarteole` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.7638 | 1.0426 | 0.5615 | 0.8204 | 0.7663 | 0.0405 | 0.8861 | 0.6210 | 139.09 |
| `real:smarteole` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.7538 | 1.0325 | 0.5602 | 0.8039 | 0.7592 | 0.0452 | 0.8278 | 0.8327 | 189.62 |
| `real:smarteole` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.8003 | 1.0647 | 0.5798 | 0.8445 | 0.8027 | 0.0452 | 0.8861 | 0.0055 | 71.91 |
| `real:smarteole` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.8003 | 1.0647 | 0.5798 | 0.8445 | 0.8027 | 0.0452 | 0.8861 | 0.0027 | 71.05 |
| `real:smarteole` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.7965 | 1.0597 | 0.5759 | 0.8429 | 0.8027 | 0.0452 | 0.8889 | 0.0205 | 71.46 |
| `real:smarteole` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.8003 | 1.0647 | 0.5798 | 0.8445 | 0.8027 | 0.0452 | 0.8861 | 0.0027 | 71.56 |
| `real:kelmarsh` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.0704 | 0.1150 | 0.0578 | 0.0703 | 0.4858 | 0.0000 | 0.7944 | 0.5001 | 83.52 |
| `real:kelmarsh` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.0110 | 0.0471 | 0.0102 | 0.0117 | 0.0110 | 0.0869 | 0.9833 | 0.5066 | 188.96 |
| `real:kelmarsh` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.0102 | 0.0226 | 0.0150 | 0.0101 | 0.0101 | 0.0405 | 0.9917 | 1.1147 | 190.88 |
| `real:kelmarsh` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.0103 | 0.0195 | 0.0150 | 0.0104 | 0.0123 | 0.0345 | 0.9944 | 0.6242 | 144.32 |
| `real:kelmarsh` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.0113 | 0.0292 | 0.0139 | 0.0115 | 0.0111 | 0.0405 | 0.9889 | 0.8103 | 194.32 |
| `real:kelmarsh` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.3126 | 0.5119 | 0.2536 | 0.3116 | 0.3136 | 0.0333 | 0.7944 | 0.0027 | 66.66 |
| `real:kelmarsh` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.3126 | 0.5119 | 0.2536 | 0.3116 | 0.3136 | 0.0333 | 0.7944 | 0.0028 | 66.89 |
| `real:kelmarsh` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.3090 | 0.4972 | 0.2501 | 0.3086 | 0.3135 | 0.0333 | 0.7861 | 0.0212 | 70.49 |
| `real:kelmarsh` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.3126 | 0.5119 | 0.2536 | 0.3116 | 0.3136 | 0.0333 | 0.7944 | 0.0027 | 66.49 |
| `real:penmanshiel` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.5051 | 0.6488 | 0.3716 | 0.5270 | 1.0586 | 0.0000 | 0.8361 | 0.4295 | 83.47 |
| `real:penmanshiel` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.5762 | 0.7237 | 0.4400 | 0.6039 | 1.1264 | 0.0476 | 0.6861 | 0.5301 | 190.99 |
| `real:penmanshiel` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.5557 | 0.6968 | 0.4151 | 0.5858 | 1.0550 | 0.0476 | 0.7444 | 1.1762 | 192.49 |
| `real:penmanshiel` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.5282 | 0.6698 | 0.3831 | 0.5572 | 0.6261 | 0.0548 | 0.8722 | 0.5903 | 145.96 |
| `real:penmanshiel` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.5552 | 0.6981 | 0.4144 | 0.5846 | 1.0129 | 0.0488 | 0.7611 | 1.2845 | 196.44 |
| `real:penmanshiel` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.4615 | 0.5771 | 0.3277 | 0.4768 | 1.1845 | 0.0488 | 0.9750 | 0.0027 | 66.49 |
| `real:penmanshiel` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.4615 | 0.5771 | 0.3277 | 0.4768 | 1.1845 | 0.0488 | 0.9750 | 0.0049 | 67.08 |
| `real:penmanshiel` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.4552 | 0.5711 | 0.3243 | 0.4712 | 1.1833 | 0.0488 | 0.9778 | 0.0366 | 74.16 |
| `real:penmanshiel` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.4615 | 0.5771 | 0.3277 | 0.4768 | 1.1845 | 0.0488 | 0.9750 | 0.0027 | 66.52 |
| `real:edp` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.8632 | 0.9725 | 0.5788 | 0.8994 | 0.8697 | 0.0000 | 0.9639 | 0.4361 | 79.03 |
| `real:edp` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.8439 | 0.9640 | 0.5763 | 0.8861 | 0.8439 | 0.0714 | 0.9222 | 0.6649 | 192.32 |
| `real:edp` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.8501 | 0.9692 | 0.5753 | 0.8892 | 0.8501 | 0.0762 | 0.9361 | 1.1591 | 193.54 |
| `real:edp` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.8691 | 0.9779 | 0.5789 | 0.9130 | 0.8691 | 0.0714 | 0.9917 | 0.5815 | 144.93 |
| `real:edp` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.8490 | 0.9664 | 0.5734 | 0.8879 | 0.8490 | 0.0762 | 0.9472 | 0.9448 | 197.43 |
| `real:edp` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.6811 | 0.7767 | 0.4533 | 0.7152 | 0.6811 | 0.0857 | 1.0000 | 0.0027 | 72.96 |
| `real:edp` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.6811 | 0.7767 | 0.4533 | 0.7152 | 0.6811 | 0.0857 | 1.0000 | 0.0027 | 73.97 |
| `real:edp` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.6800 | 0.7741 | 0.4520 | 0.7144 | 0.6810 | 0.0857 | 1.0000 | 0.0215 | 70.14 |
| `real:edp` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.6811 | 0.7767 | 0.4533 | 0.7152 | 0.6811 | 0.0857 | 1.0000 | 0.0028 | 69.86 |
| `real:red_basis_2026` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.1113 | 0.1372 | 0.1048 | 0.1104 | 0.1910 | 0.0000 | 0.0444 | 0.4579 | 72.02 |
| `real:red_basis_2026` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.1859 | 0.3062 | 0.1803 | 0.2016 | 0.1859 | 0.0369 | 0.5167 | 0.6784 | 177.25 |
| `real:red_basis_2026` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.2450 | 0.4050 | 0.2365 | 0.2669 | 0.2450 | 0.0214 | 0.6028 | 1.1063 | 178.59 |
| `real:red_basis_2026` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.3699 | 0.4604 | 0.3465 | 0.3939 | 0.3699 | 0.0571 | 0.1306 | 0.5928 | 132.69 |
| `real:red_basis_2026` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.2481 | 0.3991 | 0.2378 | 0.2692 | 0.2481 | 0.0238 | 0.5444 | 0.8780 | 183.54 |
| `real:red_basis_2026` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.0001 | 0.0001 | 0.0000 | 0.0001 | 0.0001 | 0.0464 | 0.3083 | 0.0025 | 83.44 |
| `real:red_basis_2026` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.0001 | 0.0001 | 0.0000 | 0.0001 | 0.0001 | 0.0464 | 0.3083 | 0.0025 | 74.52 |
| `real:red_basis_2026` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.3150 | 0.3607 | 0.3150 | 0.3153 | 0.0003 | 0.0464 | 0.0000 | 0.0238 | 77.52 |
| `real:red_basis_2026` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.0001 | 0.0001 | 0.0000 | 0.0001 | 0.0001 | 0.0464 | 0.3083 | 0.0025 | 75.24 |
| `synthetic_seed42` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.1304 | 0.1629 | 0.0937 | 0.1298 | 0.5798 | 0.0000 | 0.8571 | 0.4069 | 31.79 |
| `synthetic_seed42` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.1758 | 0.2287 | 0.1319 | 0.1800 | 0.5288 | 0.0419 | 0.7695 | 0.4925 | 143.49 |
| `synthetic_seed42` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.1772 | 0.2327 | 0.1301 | 0.1817 | 0.4739 | 0.0391 | 0.8442 | 1.0321 | 145.08 |
| `synthetic_seed42` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.1854 | 0.2487 | 0.1339 | 0.1906 | 0.4682 | 0.0475 | 0.9091 | 0.5970 | 117.07 |
| `synthetic_seed42` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.1773 | 0.2334 | 0.1305 | 0.1811 | 0.4588 | 0.0377 | 0.8474 | 0.7748 | 149.35 |
| `synthetic_seed42` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.1376 | 0.1800 | 0.0992 | 0.1378 | 0.9216 | 0.0517 | 0.9351 | 0.0026 | 29.11 |
| `synthetic_seed42` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.1376 | 0.1800 | 0.0992 | 0.1378 | 0.9216 | 0.0517 | 0.9351 | 0.0025 | 29.11 |
| `synthetic_seed42` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.2323 | 0.2926 | 0.1763 | 0.2385 | 0.9216 | 0.0517 | 0.7013 | 0.0214 | 29.07 |
| `synthetic_seed42` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.1376 | 0.1800 | 0.0992 | 0.1378 | 0.9216 | 0.0517 | 0.9351 | 0.0024 | 29.10 |

---

## 7.3 ผลทวนสอบ Layer 3 (`icso-ai` + `icso-dl-rust`, `SEED = 42`)
- **Circular-Tobit:** Finite-difference gradient/Hessian ทั้ง 3 ช่วง `<= 1e-6`, ที่ $z = -30.0$ ได้ $h_i \approx 0.998896$ และ $z = +30.0$ ได้ $h_i > 0$, guard $|I_0| = 0$ คงค่า `tau`, ความต่อเนื่อง $0^\circ/360^\circ$, **`0.00%` boundary violation** นอก $[L, U]$, และ Walk-Forward MAE บน `Kelmarsh` (`embargo = 5`, normalized `[0, 1]`) = **`0.1752`** (`PEAK_RSS_MIB = 206.26` เมื่อรัน XGBoost+LightGBM+CatBoost+Polars รวมในโปรเซสเดียว)
- **Born-Hermite:** $\int p = 1$, $\mathbb{E}[Z^2] + \mathcal{R}_{\text{smooth}} = 2\bar{N} + 1$ ที่ $\varepsilon = 0$, VJP เทียบ $\mathbf{w}$ `<= 1e-6`
- **Cross-Language Parity (`icso-micro-nn`):** `2 passed, 0 failed` อ่านไฟล์ `.icso` จาก Python ได้ Parity `< 1e-12` (`f64`) และ `< 1e-6` (`f32`) พร้อมปฏิเสธ magic ผิด / payload ไม่ aligned / CRC32 corrupt

---

## 7.4 การวิเคราะห์ข้อจำกัดและ Threats to Validity (8 ประเด็น)
1. **`Cov95` ต่ำกว่า 0.95 (`0.7944–0.8861` และ `0.0444` บน `red_basis_2026`):** ใช้ `1.96 * sigma_train` จาก residual ชุด Train บนการแบ่งเวลา 70/30 แทน Split-Conformal calibration set
2. **`FDIA 20%` บน `star_core_icso`:** `bench_baselines_q1.py` ทำเพียง output clipping `[-2.5, 2.5]` โดยไม่ได้กรอง/Winsorize feature คอลัมน์ 0 ที่ถูกฉีด `+5.0` ก่อนเข้าโมเดล
3. **ช่องว่าง Clean MAE บน `kelmarsh` (`0.0704` vs `0.0102–0.0113`):** เกิดจากความต่างของ hyperparameter/regularization และ quantile-binning ของ `StromaRegressor` เทียบกับ GBDT
4. **ไม่มี Wheel `macos-arm64` (`aarch64`) ในรอบ Release นี้:** คิว `macos-latest` บน GitHub Actions timeout 15 นาที จึงแยกเป็น job `build-wheels-macos-arm64` (`continue-on-error: true`)
5. **`CoreHub v0.1.5` เผยแพร่สมบูรณ์ทั้งบน GitHub และ Zenodo (`HTTP 200`, `draft=False`, `2026-12-17T11:26:18Z`):** ได้รับ Zenodo Version DOI `10.5281/zenodo.25329874` คู่กับ Concept DOI `10.5281/zenodo.25091770` (`main fa8d3db`)
6. **Lean 4 (`lean4/ICSO/`) ผ่านการทวนสอบจริงแล้ว (`ICSO-Core 8d2d213`):** คอมไพล์ `lake build` บน `leanprover/lean4:v4.37.1` (Lake `5.0.0`) สำเร็จ (`7 jobs`, `0 sorry`, `0 admit`, `0 custom axiom`; `VilleAndSafety.lean` ใช้เฉพาะ `[propext, Classical.choice, Quot.sound]` และ `IntegerLifting.lean` ใช้เฉพาะ `[propext]`)
7. **Python Bindings ยังไม่ครบทุกโมดูล และ RSS ของ `icso-ai` test runner:** มี 16 โมดูลใน `_bridge.py` ที่ยังใช้ `python_fallback` และโปรเซสทดสอบรวมหลายไลบรารีใช้ `206.26 MiB` (ต่างจาก single-engine Pure-Rust `31.79–83.52 MiB`)
8. **`[STYLE-APPROX]` ไม่ใช่ PyTorch จริง:** ตัวแทนเชิงสถิติ NumPy 4 ตัวใช้สำหรับเปรียบเทียบเชิงโครงสร้างเท่านั้น ขณะที่ `ngboost`, `torch`, `PatchTST`, `Anomaly Transformer`, `SAITS`, `Mamba-2` ยัง `[NOT INSTALLED]`

---

## 7.5 ผลการทวนสอบโปรโตคอลรอบ v2 (Split-Conformal, Online ACI, MAD Pre-filter และ Matched `StromaRegressor`)
- **การออกแบบ Zero Temporal Leakage:** แบ่งเวลาตามลำดับจริง 3 ส่วน (`Train 50% / Calibration 20% / Test 30%`: `600/240/360` สำหรับข้อมูลจริงและ `512/204/308` สำหรับ `synthetic_seed42`)
- **เหตุผลการเลือก Gibbs–Candès Split-Conformal ACI:** ตรวจ signature จริงของ `stromacore.born_aci_step(y_t, alpha, alpha_t, eta, k, c, coeffs)` พบว่าผูกกับพารามิเตอร์ความหนาแน่น Born-Hermite `(k, c, coeffs)` จึงใช้ Split-Conformal ACI (`gamma = 0.02`, zero lookahead, พร้อมทดสอบ `gamma = 0.01, 0.05`) บนชุด `Calibration` เพื่อให้เปรียบเทียบข้ามทั้ง 10 โมเดลได้อย่างเป็นธรรม

### 7.5.1 ตารางเทียบ v1 vs v2 ของ `star_core_icso` และ `star_core_icso_matched` (ครบ 6 ชุดข้อมูล)
| Model | Dataset (`N_tr/N_cal/N_te`) | Clean MAE (`pf`) | FDIA20 `raw` -> `pf` (`flag%`, ms) | `Cov95` (v1 -> `SC` -> `ACI`) | `MPIW95` (`SC`/`ACI`) | `Winkler95` (`SC`/`ACI`) | `p50` (ms) | `RSS` (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `star_core_icso` | `real:smarteole` (`600/240/360`) | 0.8070 (0.8058) | 0.8162 -> 0.8152 (4.72%, 0.118) | 0.8222 -> 0.9083 -> **0.9167** | 3.1732/3.4019 | 6.0984/5.6018 | 0.4693 | 74.02 |
| `star_core_icso_matched` | `real:smarteole` (`600/240/360`) | 0.8050 (0.8038) | 0.8195 -> 0.8184 (4.72%, 0.088) | — -> 0.8944 -> **0.9222** | 3.1201/3.2950 | 6.1303/5.6755 | 1.1616 | 74.20 |
| `star_core_icso` | `real:kelmarsh` (`600/240/360`) | 0.0571 (0.1171) | 0.4370 -> 0.3174 (45.83%, 0.119) | 0.7944 -> 0.8528 -> **0.9056** | 0.2649/0.2854 | 0.6113/0.4409 | 0.4846 | 83.25 |
| `star_core_icso_matched` | `real:kelmarsh` (`600/240/360`) | 0.0502 (0.1076) | 0.4311 -> 0.3092 (45.83%, 0.089) | — -> 0.8583 -> **0.9056** | 0.2601/0.2752 | 0.5896/0.4265 | 1.1545 | 82.45 |
| `star_core_icso` | `real:penmanshiel` (`600/240/360`) | 0.5558 (0.5506) | 1.1323 -> 1.2970 (21.11%, 0.073) | 0.8361 -> 0.9611 -> **0.9528** | 2.8560/2.6473 | 3.1609/2.9574 | 0.4653 | 84.14 |
| `star_core_icso_matched` | `real:penmanshiel` (`600/240/360`) | 0.6320 (0.6294) | 1.1995 -> 1.3419 (21.11%, 0.132) | — -> 0.8750 -> **0.9500** | 2.5973/2.8632 | 4.2572/3.2004 | 1.1461 | 84.00 |
| `star_core_icso` | `real:edp` (`600/240/360`) | 0.8601 (0.8813) | 0.8666 -> 0.8813 (28.89%, 0.079) | 0.9639 -> 1.0000 -> **0.9750** | 5.4798/3.6501 | 5.4798/3.8161 | 0.4471 | 80.82 |
| `star_core_icso_matched` | `real:edp` (`600/240/360`) | 0.8535 (0.8723) | 0.8635 -> 0.8726 (28.89%, 0.071) | — -> 0.9972 -> **0.9694** | 5.6553/3.8345 | 5.6691/4.1675 | 1.1264 | 85.29 |
| `star_core_icso` | `real:red_basis_2026` (`600/240/360`) | 0.1405 (0.1910) | 0.4725 -> 0.1931 (50.83%, 0.049) | 0.0444 -> 0.3972 -> **0.6139** | 0.2208/0.2815 | 1.8254/1.2781 | 0.4898 | 74.23 |
| `star_core_icso_matched` | `real:red_basis_2026` (`600/240/360`) | 0.1402 (0.1905) | 0.4723 -> 0.1927 (50.83%, 0.050) | — -> 0.3500 -> **0.6111** | 0.2130/0.2796 | 1.9055/1.2814 | 1.1593 | 80.85 |
| `star_core_icso` | `synthetic_seed42` (`512/204/308`) | 0.1366 (0.1366) | 0.5813 -> 0.6681 (18.51%, 0.066) | 0.8571 -> 0.9286 -> **0.9448** | 0.6158/0.6725 | 0.8410/0.8600 | 0.6554 | 32.04 |
| `star_core_icso_matched` | `synthetic_seed42` (`512/204/308`) | 0.1422 (0.1422) | 0.5852 -> 0.6713 (18.51%, 0.042) | — -> 0.9318 -> **0.9448** | 0.6485/0.6828 | 0.8433/0.8715 | 1.0014 | 32.01 |

![เปรียบเทียบ Empirical Coverage (Cov95) ของ star_core_icso ระหว่าง v1 (Gauss-Train) กับ v2 (Split-Conformal และ Online ACI gamma=0.02) ข้าม 6 ชุดข้อมูล](./assets/fig_bench_v1_v2_cov95.png)

### 7.5.2 ตาราง `real:kelmarsh` ครบ 10 โมเดล (v2) และ ACI `gamma` Sensitivity (`star_core_icso`)
| Model | Clean MAE (`pf`) | FDIA20 `raw` -> `pf` | `Cov95_SC` | `Cov95_ACI` | `MPIW95_ACI` | `Winkler95_ACI` | `FAR` | `p50` (ms) | `RSS` (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `star_core_icso` | 0.0571 (0.1171) | 0.4370 -> 0.3174 | 0.8528 | 0.9056 | 0.2854 | 0.4409 | 0.0000 | 0.4846 | 83.25 |
| `star_core_icso_matched` | 0.0502 (0.1076) | 0.4311 -> 0.3092 | 0.8583 | 0.9056 | 0.2752 | 0.4265 | 0.0000 | 1.1545 | 82.45 |
| `xgboost_3_4_1` | 0.0097 (0.0110) | 0.0096 -> 0.0109 | 0.9611 | 0.9722 | 0.0535 | 0.1238 | 0.1150 | 0.5099 | 189.44 |
| `lightgbm_4_7_0` | 0.0096 (0.0122) | 0.0095 -> 0.0121 | 0.9500 | 0.9667 | 0.0332 | 0.1012 | 0.0517 | 1.2184 | 190.87 |
| `catboost_1_2_10` | 0.0127 (0.0147) | 0.0140 -> 0.0160 | 0.9889 | 0.9750 | 0.0651 | 0.1138 | 0.0500 | 0.6033 | 145.15 |
| `sklearn_hist_gbdt` | 0.0095 (0.0131) | 0.0095 -> 0.0131 | 0.9472 | 0.9611 | 0.0402 | 0.1065 | 0.0533 | 0.8449 | 194.76 |
| `patchtst_style [STYLE-APPROX]` | 0.2830 (0.0761) | 0.2845 -> 0.0787 | 0.7472 | 0.8500 | 0.9062 | 2.9222 | 0.0300 | 0.0028 | 81.08 |
| `anomaly_transformer_style [STYLE-APPROX]` | 0.2830 (0.0761) | 0.2845 -> 0.0787 | 0.7472 | 0.8500 | 0.9062 | 2.9222 | 0.0300 | 0.0029 | 81.13 |
| `mamba_ssm_style [STYLE-APPROX]` | 0.2815 (0.0740) | 0.2845 -> 0.0761 | 0.7333 | 0.8389 | 0.8666 | 3.1875 | 0.0367 | 0.0210 | 83.22 |
| `saits_bert_imputer [STYLE-APPROX]` | 0.2830 (0.0761) | 0.2845 -> 0.0787 | 0.7472 | 0.8500 | 0.9062 | 2.9222 | 0.0300 | 0.0027 | 81.20 |

| Dataset (`star_core_icso`) | `Cov95_ACI (gamma=0.01)` | `Cov95_ACI (gamma=0.02)` | `Cov95_ACI (gamma=0.05)` |
| :--- | :---: | :---: | :---: |
| `real:smarteole` | 0.9139 | 0.9167 | 0.9139 |
| `real:kelmarsh` | 0.9056 | 0.9056 | 0.9000 |
| `real:penmanshiel` | 0.9472 | 0.9528 | 0.9528 |
| `real:edp` | 0.9861 | 0.9750 | 0.9611 |
| `real:red_basis_2026` | 0.6139 | 0.6139 | 0.6083 |
| `synthetic_seed42` | 0.9448 | 0.9448 | 0.9416 |

![การวิเคราะห์ Trade-off บน real:kelmarsh (v2): Clean MAE vs FDIA20 (raw vs MAD prefilter k=4.0) และ Peak RSS (MiB)](./assets/fig_bench_kelmarsh_tradeoff.png)

### 7.5.3 ข้อจำกัดและ Trade-off ที่ตรวจพบในรอบ v2
1. **`prefilter_flag_rate` สูงบนข้อมูลธรรมชาติที่มี Drift:** แม้บนข้อมูลสะอาด `x_te` ที่ยังไม่ถูกโจมตี `kelmarsh` ถูก flag `33.61%` (และรวม FDIA เป็น `45.83%`) ส่วน `red_basis_2026` ถูก flag `38.89%` (รวม FDIA เป็น `50.83%`) เนื่องจาก `spot_px`/`perp_px` มี MAD ชุด Train แคบ (`0.0885`) เมื่อเกิดการเปลี่ยนระดับราคาระหว่างสินทรัพย์
2. **`FDIA20` บน `penmanshiel` และ `synthetic_seed42` สูงขึ้นหลัง pre-filter:** การตัดขอบ `med + 4*MAD` แทนการอิ่มตัวที่ขอบนอก `[-2.5, 2.5]` รวมถึงการตัดข้อมูลลมแรงตามธรรมชาติบน `penmanshiel` (`clean_flag = 19.44%`) ทำให้ `FDIA20` เพิ่มจาก `1.1323 -> 1.2970` และ `0.5813 -> 0.6681`
3. **`star_core_icso_matched` กับงบเวลาและตัวแปรแฝง:** การเพิ่ม `depth=6, n_estimators=80` พร้อมเปลี่ยน `online_rls=False` ทำให้ `p50` เพิ่มเป็น `1.00–1.16 ms` (เกินงบ `< 1 ms` เล็กน้อย) และบน `penmanshiel` MAE เพิ่มจาก `0.5558 -> 0.6320` ทั้งนี้สมมติฐานเรื่องโครงสร้าง `oblique/global_basis` vs exact histogram GBDT ยังต้องแยกทดลอง `online_rls` และ `max_oblique_nnz=0` ออกจากกันในรอบ v3
4. **ความซ้ำกันของ 3 `[STYLE-APPROX]` Proxies:** `patchtst_style`, `anomaly_transformer_style`, และ `saits_bert_imputer` ใช้ตัวแทน Ridge เชิงเส้น `reg_l2 = 1e-2` เหมือนกัน จึงได้ค่าเท่ากันทุกประการ (เช่น `0.2830` บน `kelmarsh`)

---

## 7.6 ผลการทวนสอบข้าม 22 ฐานข้อมูล (รอบ v3, `SEED = 42`) และ Track B/C
การทดลองรอบ `v3` (`CoreHub/benchmarks/bench_all_db_v3.py`, commit `76fd1c6`) ขยายขอบเขตสู่ **`22` ฐานข้อมูล Time-Series/Regression ใช้งานจริง** แบ่งเป็น **`19` ชุดอิสระ (`is_independent=True`)** (`6` Anchor + `5` Wind SCADA ใหม่: `care_farm_b`, `care_farm_c`, `db5_la_haute_borne`, `db6_vestas_v52`, `db7_smd10towfgr` + `8` Cross-Domain: `nordpool_ee/delu/no1`, `antarctica_wind`, `pv_weather_rad`, `ecoirrigate_soil`, `oil_params`, `zema_hydraulic`) และ **`3` ชุด `[SITE-OVERLAP]` (`is_independent=False`)** (`overlap_care_farm_a`, `overlap_db3_kelmarsh`, `overlap_db4_penmanshiel` ซึ่งไม่นับรวมใน Friedman/Nemenyi) พร้อมคัดออก **`3` ชุด** เนื่องจากขนาดตัวอย่างต่ำกว่าเกณฑ์ (`wildfire_pm25` $N=24$/kit, `lube_arrhenius` $N=112$, `dga_25_7si` $N=25$)

### 7.6.1 Track A: Clean 6-Model Main Comparison, 9-Model Friedman/Nemenyi และ RollACI
คำนวณอันดับด้วย `scipy.stats.rankdata(..., method='average')` ข้าม `19` ชุดอิสระ (และชุดทดสอบความทนทาน `n_indep = 16` ที่ตัด `oil_params`, `red_basis_2026`, `care_farm_c` ออก):

| ชุดเทียบ / ตัวชี้วัด | $\chi^2$ (Friedman) | $p$-value | Nemenyi CD | Mean Rank (`method='average'`) |
| :--- | :---: | :---: | :---: | :--- |
| **Clean 6-Model (`matched`, `n=19`)** | `8.624` | `0.1250` | `1.730` | **`star_core_icso_matched` (3.053)** > `linear_ridge` (`3.158`) > `lightgbm` (`3.263`) > `xgboost` (`3.316`) > `hist_gbdt` (`3.632`) > `catboost` (`4.579`) |
| **Clean 6-Model (`default`, `n=19`)** | `8.383` | `0.1363` | `1.730` | `lightgbm` (`3.053`) > `linear_ridge` (`3.158`) > `xgboost` (`3.263`) > **`star_core_icso` (3.421)** > `hist_gbdt` (`3.526`) > `catboost` (`4.579`) |
| **Clean 6-Model (`matched`, `n=16`)** | `8.429` | `0.1341` | `1.885` | **`star_core_icso_matched` (2.813)** > `lightgbm` (`3.125`) > `xgboost` (`3.250`) > `linear_ridge` (`3.563`) > `hist_gbdt` (`3.688`) > `catboost` (`4.563`) |
| **9-Model (`NMAE_iqr`, `n=19`)** | `12.338` | `0.1368` | `2.756` | **`matched` (3.895)**, `ridge` (`4.526`), `lgbm` (`4.579`), **`default`=`norls` (4.816)**, `xgb` (`4.895`), `hist` (`5.105`), `axis` (`5.789`), `cat` (`6.579`) |
| **9-Model (`Peak RSS`, `n=19`)** | **`137.375`** | **`8.33e-26`** | `2.756` | `ridge` (`1.263`), **`norls` (3.105)**, **`default` (3.158)**, **`matched` (3.526)**, **`axis` (3.947)** < `cat` (`6.000`), `xgb` (`7.000`), `lgbm` (`8.000`), `hist` (`9.000`) |

- **Win / Tie / Loss (`n = 19`):** `star_core_icso_matched` ชนะค่าเฉลี่ย 4 GBDTs ที่ **`12W / 0T / 7L`** และเทียบ Best GBDT ที่ **`8W / 2T / 9L`**; บน `star_core_icso` ผ่านเพดาน `Peak RSS <= 150 MiB` ครบ **`19/19`**, `Anytime FAR <= 0.05` **`19/19` (`0.00`)**, และ `Cov95_RollACI >= 0.90` **`19/19`**
- **Batch Latency vs Single-Row:** ตัวจับเวลาใน `v3` วัดรวมทั้ง Batch `720` แถว (`1.260–1.459 ms/batch` ผ่าน PyO3+ICSO) คิดเป็นความหน่วงเฉลี่ย **`1.75–2.03 µs/row`** (แยกจาก unbatched single-row PLC call)

| Dataset (`star_core_icso`) | `SC` (Cov / MPIW / Winkler) | `ACI` (Cov / MPIW / Winkler) | **`RollACI (W=120)`** (Cov / MPIW / Winkler) |
| :--- | :---: | :---: | :---: |
| `red_basis_2026` | `0.688 / 0.238 / 4.250` | `0.725 / 0.410 / 3.390` | **`0.939 / 1.004 / 1.077`** |
| `care_farm_b` | `0.829 / 0.578 / 0.851` | `0.942 / 0.610 / 0.753` | **`0.947 / 0.669 / 0.779`** |
| `ecoirrigate_soil` | `0.853 / 1.924 / 3.049` | `0.942 / 2.244 / 2.667` | **`0.949 / 2.319 / 2.645`** |
| `kelmarsh` | `0.988 / 0.616 / 0.660` | `0.950 / 0.253 / 0.451` | **`0.946 / 0.325 / 0.435`** |
| `penmanshiel` | `0.943 / 3.321 / 4.224` | `0.953 / 3.319 / 4.148` | **`0.953 / 3.497 / 4.192`** |

![Heatmap ค่า Relative MAE เทียบค่าเฉลี่ย 4-GBDT ครบ 22 ฐานข้อมูล x 9 โมเดล (clipped colormap vmax=2.0)](./assets/fig_v3_nmae_heatmap.png)

![Mean Rank NMAE_iqr และ Peak RSS บน 19 ชุดข้อมูลอิสระ (rankdata method='average')](./assets/fig_v3_friedman_cd.png)

![เปรียบเทียบ 95% Coverage: Static SC vs. Static-Cal ACI vs. Rolling ACI (W=120)](./assets/fig_v3_cov95_rollaci.png)

![Ablation บน kelmarsh, penmanshiel และ red_basis_2026: default vs matched vs axis(nnz=0) vs norls](./assets/fig_v3_kelmarsh_ablation.png)

### 7.6.2 Explicit Threats to Validity ของรอบ v3
1. **`oil_params` (`22.63×`):** `raw y_tr` มี spike สูงถึง `654.309` (`std = 205.075`, `IQR = 11.522`) ขณะที่ `y_te` อยู่ใน `[157.420, 189.881]` ทำให้ตัวฟิตเชิงเส้น/เอียงใน `StromaRegressor` ถูกดึงค่าคาดเคลื่อน (`clean_mae = 0.39005` เทียบ `0.017` ของ GBDTs)
2. **Collinearity (`red_basis_2026` & `care_farm_c`):** `red_basis_2026` มี `funding_8h_pct` ที่ `max|corr| = 1.000000` กับ `funding_apr_bps` (`linear_ridge = 0.00004`) และ `care_farm_c` มี `max|corr| = 0.999989` จึงแยกทดสอบ sensitivity check `n=16` เพื่อความโปร่งใส
3. **Batch Statelessness ของ `online_rls`:** `predict(x_te)` ไม่ได้อัปเดตสถานะ RLS แบบออนไลน์ ทำให้ `star_core_icso` และ `norls` ได้ `clean_mae` เท่ากันทุกทศนิยม (`diff <= 1e-12`)
4. **`penmanshiel` `FDIA Roll-MAD` False Clipping:** `flag_rate_clean = 0.275` บนลมกระโชกปกติทำให้ `fdia_roll_mad = 1.0983 > fdia_raw = 0.8654`
5. **ข้อจำกัด Binding:** `core-wavelet::lifting_int` ยังเป็น `[RUST-ONLY]` ไม่มี PyO3 binding ใน `anemocore 0.3.7`

### 7.6.3 Track B (CMS Vibration) & Track C (SEM, Classification, WEO Audit)
จากการรัน `CoreHub/benchmarks/bench_track_bc_companion.py` (`CoreHub/artifacts/bench_track_bc_v3.json`):
- **Track B (`N = 16,384` สำหรับ `py_causal_modwt_db4` & `scipy.signal.welch + np.fft.rfft`; `N = 256` สำหรับ `od_scsa_analyze`):** บน `ottawa_healthy` (`H-A-1.mat`), `ottawa_fault` (`I-A-1.mat`), `floating_5mw` (`EC1.mat`), `mixed_fault` (`BF_1200.csv`), `multisensor_gearbox` (`AN10.csv`), `tacholess_cmmno` (`data_CMMNO2014.csv`) — `py_causal_modwt_db4` ทำ `p50 = 4.13–7.70 ms` (`2.13M–3.97M sps`), `od_scsa_analyze` (`N=256`) ทำ `p50 = 0.029–0.042 ms` (`6.08M–8.90M sps`), `scipy+rfft` ทำ `p50 = 3.19–5.05 ms` (`Parseval rel_err <= 6.66e-16`), `core-wavelet::lifting_int` เป็น `[RUST-ONLY]` และ **`isolated RSS` (`anemocore + numpy` เท่านั้น) = `32.34 MiB`** (เทียบ `368.0 MiB` เมื่อโหลด `polars + scipy` ร่วมด้วย)
- **Track C — SEM (`aetiocore_sem 0.1.8`):** `industry4_sem` (`N=350`, `8` cols) `fit_pls_f64 = 8.06 ms` (`converged=True`), `discover_rank_dag = 252.55 ms` (`0` edges, `split Jaccard = 0.0`); `role_playing_sem` (`N=279`, `10` cols) `fit_pls_f64 = 0.17 ms` (`converged=True`), `discover_rank_dag = 248.44 ms` (`0` edges, `split Jaccard = 0.0`)
- **Track C — Tabular Classification:** `cair_cvd_2025` (`N=1,529`, `pos_rate=0.476`): `CatBoost` AUROC **`0.7205`** (`LogLoss=0.6146`), `XGBoost` `0.7099`, `LightGBM` `0.7047`, `HistGBDT` `0.7028`; `customer_churn` (`N=5,878`, `10` cols): ได้ AUROC `0.99984–0.99999` โดยมี **`Recency` importance = `0.7380`** (บ่งชี้ว่า `ChurnLabel` นิยามจากเกณฑ์ `Recency` โดยตรง); `aetiocore_sem` & `invariacore` เป็น `[NOT-APPLICABLE: SEM/Physics-only]`
- **`Extended IMF WEO` (`.xlsx`):** มี 3 ชีต (`Outturns`, `Variables`, `ReadMe`, `181,878` แถว) โดยแถวแรกว่างและแถวที่ 2 เริ่มด้วยตัวเลขโดยตรง ติดสถานะ **`[DEFERRED: multi-sheet panel schema]`**

---

## 7.7 ผลการทวนสอบ Thermal Normal Behavior Model (NBM) ในหน่วยอุณหภูมิจริง (`°C`, `CoreHub ecc3fe4`)
จากผลการรัน `CoreHub/benchmarks/bench_thermal_nbm_v3.py` (`CoreHub/artifacts/bench_thermal_nbm_v3.json`, `SEED = 42`, `28` isolated subprocesses) แบบ Chronological Walk-Forward (`Train 50% / Cal 20% / Test 30%`, `n = 8,000` แถวปกติต่อชุด, single-turbine causal lags `t-1, t-2, t-6`, ไม่ shuffle ข้ามเวลา):
- **สรุปผลเทียบเกณฑ์ `MAE <= 2.0 °C`:** ทุกโมเดลทั้ง **28/28** การทดลองผ่านเกณฑ์ (`PASS`) โดย **`star_core_icso_matched`** (Pure Rust, **`33.02–33.43 MiB` RSS** เล็กกว่า GBDT ~4–4.5×) ชนะอันดับ #1 ด้าน MAE บน 3 จาก 4 ชุดข้อมูล (`DB4_Penmanshiel`: `0.6855 °C`, `DB5_LaHauteBorne`: `0.8948 °C`, `CARE_v6_WFA_0`: `0.4840 °C`) และห่างจาก `sklearn_hist_gbdt` เพียง `0.0007 °C` บน `DB3_Kelmarsh` (`0.6255` vs `0.6248 °C`)
- **ข้อสังเกต `Anytime FAR` & Regime Shift (`DB5_LaHauteBorne`):** บน `DB3_Kelmarsh` (`star_core_icso_matched`) และ `DB4_Penmanshiel` (`star_core_icso`, `star_core_icso_matched`) ได้ `FAR = 0.0000` ขณะที่ GBDT ทั้ง 4 ตัวบน `DB4_Penmanshiel` ได้ `0.7196–0.8037`; ส่วน **`DB5_LaHauteBorne` (`R80711`)** ทุกโมเดลได้ `FAR = 0.9746–0.9904` เนื่องจาก **regime/distribution shift ระหว่างช่วง `Train/Cal` กับ `Test`** (ประเด็น non-stationary calibration) แม้ `Cov95_RollACI (W=120)` ยังคงเกาะเป้าหมายที่ `0.9492–0.9500`

| Dataset | Model | Clean MAE (°C) | RMSE (°C) | Q95 Err (°C) | Max Err (°C) | `MAE<=2°C` | `Cov95_RollACI` | `MPIW95` (°C) | `Anytime FAR` | Peak RSS (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DB3_Kelmarsh` | `star_core_icso` | 0.7034 | 1.3888 | 1.8638 | 24.0779 | **PASS** | 0.9500 | 5.9177 | 0.0004 | 33.41 |
| `DB3_Kelmarsh` | `star_core_icso_matched` | 0.6255 | 1.3932 | 1.6940 | 27.7725 | **PASS** | 0.9500 | 5.4840 | 0.0000 | 33.38 |
| `DB3_Kelmarsh` | `xgboost` | 0.7220 | 1.6530 | 2.2545 | 36.0274 | **PASS** | 0.9496 | 6.2272 | 0.0000 | 147.51 |
| `DB3_Kelmarsh` | `lightgbm` | 0.6362 | 1.3150 | 1.7621 | 30.2425 | **PASS** | 0.9500 | 4.6731 | 0.0000 | 147.02 |
| `DB3_Kelmarsh` | `catboost` | 0.7093 | 1.3857 | 1.7715 | 29.4887 | **PASS** | 0.9496 | 5.2592 | 0.0004 | 122.13 |
| `DB3_Kelmarsh` | `sklearn_hist_gbdt` | 0.6248 | 1.3320 | 1.7414 | 31.3231 | **PASS** | 0.9496 | 4.8963 | 0.0000 | 151.27 |
| `DB3_Kelmarsh` | `linear_ridge_l2_1e2` | 1.0104 | 1.7053 | 2.6247 | 22.5708 | **PASS** | 0.9492 | 7.1096 | 0.0000 | 31.27 |
| `DB4_Penmanshiel` | `star_core_icso` | 0.7341 | 1.2919 | 2.0550 | 12.9108 | **PASS** | 0.9492 | 4.9894 | 0.0000 | 33.39 |
| `DB4_Penmanshiel` | `star_core_icso_matched` | 0.6855 | 1.1828 | 1.9626 | 11.4628 | **PASS** | 0.9496 | 4.7188 | 0.0000 | 33.36 |
| `DB4_Penmanshiel` | `xgboost` | 0.8439 | 1.5343 | 1.9216 | 17.2167 | **PASS** | 0.9492 | 5.6157 | 0.7196 | 146.57 |
| `DB4_Penmanshiel` | `lightgbm` | 0.8148 | 1.3865 | 1.9854 | 14.8462 | **PASS** | 0.9492 | 5.1475 | 0.7283 | 146.97 |
| `DB4_Penmanshiel` | `catboost` | 0.9516 | 1.5390 | 2.1179 | 17.4593 | **PASS** | 0.9492 | 5.6734 | 0.8037 | 121.86 |
| `DB4_Penmanshiel` | `sklearn_hist_gbdt` | 0.8422 | 1.4216 | 1.9544 | 15.6040 | **PASS** | 0.9496 | 5.2456 | 0.7229 | 151.41 |
| `DB4_Penmanshiel` | `linear_ridge_l2_1e2` | 1.2151 | 1.7177 | 3.0320 | 10.9055 | **PASS** | 0.9496 | 6.7304 | 0.0000 | 31.30 |
| `DB5_LaHauteBorne` | `star_core_icso` | 0.8961 | 1.1251 | 2.2810 | 4.3357 | **PASS** | 0.9496 | 4.6388 | 0.9875 | 33.37 |
| `DB5_LaHauteBorne` | `star_core_icso_matched` | 0.8948 | 1.1247 | 2.2597 | 5.3116 | **PASS** | 0.9492 | 4.8502 | 0.9904 | 33.43 |
| `DB5_LaHauteBorne` | `xgboost` | 0.9161 | 1.1722 | 2.2926 | 7.5724 | **PASS** | 0.9500 | 5.0108 | 0.9888 | 145.87 |
| `DB5_LaHauteBorne` | `lightgbm` | 0.9150 | 1.1666 | 2.2773 | 7.4218 | **PASS** | 0.9500 | 4.9291 | 0.9875 | 146.85 |
| `DB5_LaHauteBorne` | `catboost` | 0.9798 | 1.2254 | 2.4073 | 6.0668 | **PASS** | 0.9496 | 4.8325 | 0.9808 | 121.70 |
| `DB5_LaHauteBorne` | `sklearn_hist_gbdt` | 0.9196 | 1.1701 | 2.3322 | 6.4456 | **PASS** | 0.9500 | 4.8443 | 0.9883 | 151.40 |
| `DB5_LaHauteBorne` | `linear_ridge_l2_1e2` | 1.1169 | 1.3732 | 2.6979 | 5.8230 | **PASS** | 0.9496 | 5.2631 | 0.9746 | 31.33 |
| `CARE_v6_WFA_0` | `star_core_icso` | 0.5053 | 0.8333 | 1.5000 | 10.0704 | **PASS** | 0.9508 | 3.6839 | 0.0671 | 32.93 |
| `CARE_v6_WFA_0` | `star_core_icso_matched` | 0.4840 | 0.7979 | 1.3789 | 11.5166 | **PASS** | 0.9508 | 3.4874 | 0.0621 | 33.02 |
| `CARE_v6_WFA_0` | `xgboost` | 0.5097 | 0.7572 | 1.4001 | 6.4330 | **PASS** | 0.9508 | 3.2487 | 0.0892 | 145.34 |
| `CARE_v6_WFA_0` | `lightgbm` | 0.5300 | 0.8703 | 1.3382 | 13.7701 | **PASS** | 0.9504 | 3.1842 | 0.0013 | 145.74 |
| `CARE_v6_WFA_0` | `catboost` | 0.5100 | 0.8471 | 1.3315 | 11.6602 | **PASS** | 0.9500 | 3.0792 | 0.0112 | 119.56 |
| `CARE_v6_WFA_0` | `sklearn_hist_gbdt` | 0.5292 | 0.8724 | 1.3202 | 13.8308 | **PASS** | 0.9504 | 3.1874 | 0.0000 | 150.55 |
| `CARE_v6_WFA_0` | `linear_ridge_l2_1e2` | 0.6504 | 1.0881 | 1.5854 | 15.1386 | **PASS** | 0.9517 | 4.4656 | 0.0004 | 30.50 |

---

## 7.8 การทวนสอบ Born-PMM Imputation, Gap-Duration Tilting และผลกระทบต่อ Jensen Correction (`CoreHub b02b856`)
การเติมค่าหายแบบ deterministic (เช่น linear interpolation หรือ point regression) กดความแปรปรวนเฉพาะช่วงที่ขาดหายให้เข้าใกล้ศูนย์ ทำให้เกิดการประเมิน Arrhenius cumulative thermal damage (CTD) ต่ำกว่าความเป็นจริง แม้จะใช้ตัวแก้ความโค้งของฟังก์ชันความเสียหายแล้วก็ตาม โมดูล `core-nonparam` (`missing_mech.rs`, `#![no_std]` Zero-Heap, fail-closed `Err("empty_donor_pool")`, `13` unit tests + `5` theorem tests passed, `clippy -D warnings` = `0`) จึงมีทั้งโหมด `born_hermite_sample` (`7dc502f`) และโหมดเสริม `gap_duration_tilted_born_pmm` (`b02b856`, ใช้ stack scratchpad ขนาด `MAX_CAND = 64` และ exponential tilting `w_k = exp(gamma * y_k - eta_max)` ที่เสถียรด้วย log-sum-exp พร้อม fallback สู่ `gamma = 0` เมื่อ `sigma1_sq <= 1e-12`) บนข้อมูล SCADA (`SEED = 42`, `bench_imputation_jensen.py`, `60` แถว จาก `4` ชุดข้อมูล)

| ชุดข้อมูล / กลไก | Missing % | `deterministic_linear` (`var_ratio` / `CTD_bias`) | `born_hermite_sample` (`var_ratio` / `CTD_bias` / `cov_Q95`) | `gap_tilted_born_pmm` (`var_ratio` / `CTD_bias` / `cov_Q95`) | ข้อสังเกต |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `DB4_Penmanshiel` (`mar`) | `29.00%` | `0.9647` / `-2.807%` | **`0.9951` / `+0.021%` / `1.0000`** | `0.9729` / `-1.399%` / `1.0000` | `born_hermite_sample` ดีสุดบน `MAR` |
| `DB5_LaHauteBorne` (`mar`) | `29.45%` | `0.9575` / `-1.675%` | **`1.0023` / `-0.080%` / `0.9975`** | `0.9662` / `-1.226%` / `0.9983` | `born_hermite_sample` ดีสุดบน `MAR` |
| `DB3_Kelmarsh` (`mar`) | `28.40%` | `0.9903` / `-0.826%` | `1.0049` / `+0.887%` / `0.9393` | **`0.9867` / `+0.321%` / `0.9577`** | Tilting ลด bias และเพิ่ม `cov_Q95` |
| `synthetic_seed42` (`mcar`) | `20.40%` | `0.9637` / `-0.946%` | `0.9853` / `-0.465%` / `0.9951` | **`0.9941` / `-0.102%` / `0.9951`** | Tilting ลด bias และรักษา variance |
| `synthetic_seed42` (`block_mnar`) | `15.35%` | `0.9371` / `-4.214%` | **`0.9728` / `-2.007%` / `0.9935`** | `0.9536` / `-3.322%` / `0.9902` | Tilting ไม่ช่วยกรณีไม่มี edge-jump จริง |
| `DB3_Kelmarsh` (`block_mnar`) | `18.50%` | `0.9948` / `+0.380%` | `1.0450` / `-3.824%` / `0.9162` | **`1.0014` / `-0.535%` / `0.9905`** | ลด bias ~`86.0%` และดึง `cov_Q95` ขึ้น |
| `DB4_Penmanshiel` (`block_mnar`) | `18.50%` | `1.0203` / `-2.381%` | **`0.9758` / `-1.353%` / `0.9973`** | `0.9549` / `-2.038%` / `0.9986` | `born_hermite_sample` เสถียรกว่า |
| `DB5_LaHauteBorne` (`block_mnar`) | `19.85%` | `0.9883` / `+0.216%` | `0.9742` / `-2.938%` / `1.0000` | **`0.9592` / `-1.544%` / `1.0000`** | ลด bias เกือบครึ่งหนึ่ง (~`47.4%`) |

> **ขอบเขตและข้อจำกัด (Adaptive Routing Policy):** `gap_tilted_born_pmm` ลด Jensen underestimation และปรับปรุง `cov_Q95` ได้เด่นชัดบน `block_mnar` ที่มีการเปลี่ยนผ่านระดับสัญญาณบริเวณขอบช่องว่าง (`DB3_Kelmarsh`: `-3.824%` → `-0.535%`, `DB5_LaHauteBorne`: `-2.938%` → `-1.544%`) อย่างไรก็ตาม บน `MAR` แบบ stationary (`DB4_Penmanshiel`, `DB5_LaHauteBorne`) และ `block_mnar` ที่ไม่มี edge-jump สอดคล้อง (`synthetic_seed42`, `DB4_Penmanshiel`) โหมด `born_hermite_sample` แบบไม่ tilt ยังคงรักษา `var_ratio` และ `CTD_bias` ได้ดีกว่า ดังนั้นในการใช้งานจริงควรใช้ **Adaptive Routing Policy** ตาม regime/edge-jump detector แทนการแทนที่ `born_hermite_sample` ทั้งหมด (พร้อมแนบ missingness indicator และรองรับ `bench_tensor_equivariance.py`: `3/3` passed)

---

# บทที่ 8: แผนงานต่อเนื่อง `[WIP]` และ `[PLANNED]` (แผนต่อยอดระยะถัดไป)

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

> สถานะของรายการทั้งหมดในบทนี้คือ **`[WIP]`** หรือ **`[DESIGN / PLANNED]`** ยังไม่ได้นำเข้าสู่เวอร์ชันเผยแพร่ปัจจุบัน

---

## 8.1 งานวิศวกรรมระยะสั้น (Short-Term Engineering Backlog)
1. **Zenodo Version DOI ของ `CoreHub v0.1.5` (`[COMPLETED]`):** ออก Version DOI `10.5281/zenodo.25329874` คู่กับ Concept DOI `10.5281/zenodo.25091770` และอัปเดตลง `CoreHub/README.md` (`fa8d3db`) แล้ว
2. **เปิด PyO3 Bindings สำหรับ 16 โมดูล `python_fallback`:** เพิ่ม wrapper ใน 5 คลังหลักสำหรับ `Causal-JNF, Arrhenius-Stoch, Eyring-VFT-Sheaf, Flash-Grating, FDIA-Observer, Phase-Braid, Curved-Arrhenius, Kramers-NonAsymp, Lindblad-Aging, Frac-Arrhenius, ZeroSum-Thermal, LBM3D-Helicity, TUR-Entropy, SCADA-Fleet, CDF-5/3-Int, MODWT-DAG` และจัดระเบียบการแมปใน `_bridge.py` ให้ตรงกับฟังก์ชันต้นทางโดยตรง
3. **โปรโตคอล Benchmark รอบ `v3` (ดำเนินการแล้วใน `CoreHub 76fd1c6`) และงานต่อยอดถัดไป (`[PLANNED]`):**
 - **ดำเนินการแล้วใน `v3`:** ทวนสอบข้าม `22` ฐานข้อมูล (`19` independent + `3` `[SITE-OVERLAP]`, คัดออก `3` ชุด), แยก ablation `max_oblique_nnz=0` vs `online_rls=False`, ใช้ Rolling MAD (`W=120`) และ `RollACI` (`W=120, gamma=0.02`) แก้ non-stationary shift, คำนวณ `rankdata(method='average')` และ Clean 6-Model Friedman/Nemenyi, พร้อมเพิ่ม Track B (CMS Vibration) และ Track C (SEM + Classification + WEO Audit)
 - **งานค้างระยะถัดไป (`[PLANNED]`):** วัดเวลา **single-row unbatched PLC call** แยกจาก batch 720 แถว, ออกแบบ **adaptive/regime-aware MAD** สำหรับลมกระโชก (ลด `flag_rate_clean=0.275` บน `penmanshiel`), ทดสอบโหมด **streaming `online_rls`** รายแถว, ปรับ robust target clipping สำหรับข้อมูล heavy-tailed (`oil_params`), และผูก `stromacore.born_aci_step` เข้ากับ `BornHermiteHead` โดยตรง
4. **ติดตั้ง Lean 4 Toolchain และรัน `lake build` (`[COMPLETED]`):** ทวนสอบ `VilleAndSafety.lean` และ `IntegerLifting.lean` แบบ standalone บน `leanprover/lean4:v4.37.1` (Lake `5.0.0`, ไร้ Mathlib) ผ่านครบทั้ง 5 ทฤษฎีบท (`ICSO-Core 8d2d213`, `0 sorry`, `0 custom axiom`)
5. **Cross-Compile `aarch64-apple-darwin` บน `macos-15-intel`:** เพิ่ม target Apple Silicon ใน `build-wheels` เพื่อผลิต wheel `arm64` โดยไม่ต้องรอคิว `macos-latest` timeout 15 นาที
6. **เปิดใช้งาน CI/Release สำหรับ `icso-ai/` (`61e0c9b`) และ `icso-dl-rust/` (`84a69cb`):** ผูก `git remote`, กำหนด CI path filters และ Release workflow แยกจาก 6 คลังหลัก

---

## 8.2 ส่วนเสริม Workstation & Edge AI (`[DESIGN / PLANNED]`)
- **`icso-dl`:** Pure-PyTorch GPU Drop-in 5 Blocks (`DiscreteGradPhResidual` AVF-PH-Sheaf, `SheafCurvatureLoss` Sheaf-Curvature, `LindbladAgingCell` Lindblad-Aging, `TropicalArrheniusHead` Tropical-Arrh, `E-LoRA` Entanglement-Rank) พร้อม `AMP fp32-guarded zones`
- **`icso-burn-backend` & `icso-onnx-hook`:** Backend ทางเลือกแบบ Zero-CUDA (`ndarray` / `wgpu`) และ ONNX Runtime hook สำหรับงาน edge/workstation
- **`icso-llm-guard`:** OpenAI-compatible reverse proxy + MCP interceptor + 4-gate verifier (`Rank-DAG/MODWT` -> `Lyapunov-Margin/Thermal-Budget-CBF/FK-Thermal-Guard` -> `Pi_cons` -> `CertifiedLogEProcess`) และ offline quantization drift auditor สำหรับ `Q4_K_M` / `IQ4_XS`
- **ความสามารถเสริมใน Spoke/CFD:** `gpu-wgpu`, `vtk-export`, `out-of-core-io`, และ `fem-aeroelastic`

---

## 8.3 แผนต่อยอดงานวิจัยระยะถัดไป (`[DESIGN / PLANNED]`)
| Paper | ชื่อแนวคิด / หัวข้อออกแบบ (`[DESIGN / PLANNED]`) | ชั้นเป้าหมาย |
| :---: | :--- | :--- |
| `ICSO-PH-SOE-Next` | `ICSO-PH-SOE`: Fractional-SOE + Port-Hamiltonian + Sheaf Wavelet | `ICSO-Core` / `icso-dl` |
| `E-LoRA-Sheaf-Next` | `E-LoRA` + Sheaf-Curvature Fine-Tuning | `AetioCore` / `icso-dl` |
| `Physics-Boosting-Next` | Physics-Bounded Newton-Boosting & Probabilistic Heads (`Circular-Tobit` / `Born-Hermite` / `MNAR-IPCW`) | `icso-ml` / `StromaCore` / `AnemoCore` |
| `WSS-Net-Next` | Zero-CUDA `WSS-Net` (`Wavelet-Scattering × Sheaf-Wavelet`) | `CoreHub` / `icso-dl-rust` |

---

# บทที่ 9: เอกสารอ้างอิง 4 หมวด (References — ฉบับเผยแพร่ก่อนตีพิมพ์)

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

---

## หมวดที่ 1 — Repositories, Release Artifacts, PyPI และ Zenodo DOIs (9 คลัง)
1. **CoreHub (`v0.1.5`):** Tag `3d0e146` / `main dcff352` (ต่อจาก v1 `c91f67c`, v2 `53cab06`, v3 `76fd1c6`, `7dc502f`, `b02b856`) — GitHub Release `v0.1.5` (`HTTP 200`, `draft=False`, `2026-12-17T11:26:18Z`), Concept DOI `10.5281/zenodo.25091770`, Version DOI `v0.1.5`: `10.5281/zenodo.25329874`.
2. **AnemoCore (`v0.3.7`):** Tag `e8ce580` / `main a8ce43e` — GitHub Release `v0.3.7` (`HTTP 200`, `4` assets), Zenodo Version DOI `10.5281/zenodo.25317517` (Concept DOI `10.5281/zenodo.24495519`).
3. **StromaCore (`v0.1.4`):** Tag `a103c4d` / `main 394bc3f` — GitHub Release `v0.1.4` (`HTTP 200`, `3` assets), Zenodo Version DOI `10.5281/zenodo.25317518` (Concept DOI `10.5281/zenodo.24572198`).
4. **InvariaCore (`v0.2.4`):** Tag `a93043e` / `main 09639b8` — GitHub Release `v0.2.4` (`HTTP 200`, `6` assets), Zenodo Version DOI `10.5281/zenodo.25324669` (Concept DOI `10.5281/zenodo.24570186`).
5. **AetioCore (`v0.1.8`):** Tag `51ac257` / `main 9415519` — GitHub Release `v0.1.8` (`HTTP 200`, `6` assets), Zenodo Version DOI `10.5281/zenodo.25318158` (Concept DOI `10.5281/zenodo.24568458`).
6. **ICSO-Core (`v0.1.4`):** Tag `2cb354c` / `main a023363` (หลัง Lean `4.37.1` `8d2d213`) — GitHub Release `v0.1.4` (`HTTP 200`, `4` assets), PyPI `icso-core 0.1.4` (`200 OK`), Zenodo Version DOI `10.5281/zenodo.25323564` (Concept DOI `10.5281/zenodo.25149707`).
7. **ecowind-benchmarks (`v0.1.0`):** `main 67f7714` — พอร์ทัลตาราง Benchmark และแคตตาล็อกฐานข้อมูล.
8. **icso-ai (`v0.1.0`):** `[LOCAL PROTOTYPE]` (`(private local workspace)`).
9. **icso-dl-rust (`v0.1.0`):** `[LOCAL PROTOTYPE]` (`(private local workspace)`).

---

## หมวดที่ 2 — วรรณกรรมฐานทฤษฎีและมาตรฐาน
1. IEEE Std 754-2019 (Floating-Point Arithmetic) `IEEE Computer Society (2019) IEEE Standard for Floating-Point Arithmetic (IEEE Std 754-2019). https://doi.org/10.1109/IEEESTD.2019.8766229 [@ieee754_2019]`
2. IEEE Std 802.3 (Ethernet & CRC32 Polynomial `0xEDB88320`) (citation pending final bibliography)
3. IEC 61131-3 (Programmable Controllers — Programming Languages) `(2013) IEC 61131-3:2013 Programmable Controllers --- Part 3: Programming Languages. [@iec61131_3_2013]`
4. Chatterjee, S. / Azadkia, M. & Chatterjee, S. — Rank Correlation $\xi_n$ and Conditional Dependence $T_n$ (citation pending final bibliography)
5. Theil, H. & Sen, P. K. — Robust Linear Regression Estimator (citation pending final bibliography)
6. Olsen, R. J. — Reparameterization of the Tobit Model $(\gamma, h)$ (citation pending final bibliography)
7. Vovk, V., Gammerman, A., Shafer, G. / Barber et al. — Conformal Prediction & Weighted Exchangeability (citation pending final bibliography)
8. Ville, J. / Ramdas, A. et al. — Supermartingale e-Processes & Anytime-Valid Inference (citation pending final bibliography)
9. Sweldens, W. — Lifting Scheme & Reversible Integer CDF 5/3 Wavelet (citation pending final bibliography)
10. Percival, D. B. & Walden, A. T. — Maximal Overlap Discrete Wavelet Transform (MODWT) (citation pending final bibliography)
11. van Oosterom, A. & Strackee, J. — Solid Angle & Gauss Linking Number (citation pending final bibliography)
12. Frank-Kamenetskii, D. A. — Thermal Explosion Criticality (citation pending final bibliography)
13. Lindblad, G. — Generators of Quantum Dynamical Semigroups (CPTP) (citation pending final bibliography)
14. Discrete-Gradient Average Vector Field (AVF) Port-Hamiltonian Integrators (citation pending final bibliography)

---

## หมวดที่ 3 — ชุดข้อมูลทวนสอบ (Read-Only, ไม่รวมไฟล์ข้อมูลดิบใน Git/รายงาน)
| ชุดข้อมูล | ชื่อไฟล์จริงบนเครื่อง | ขนาดไฟล์ | DOI / แหล่งอ้างอิง |
| :--- | :--- | :---: | :--- |
| **SMARTEOLE** | `ds1_smarteole_scada.parquet` | `25M` | `10.5281/zenodo.7342466` |
| **Kelmarsh** | `kelmarsh.csv` | `11M` | `10.5281/zenodo.23646100` (อ้างอิงร่วม `10.5281/zenodo.16807551`) |
| **Penmanshiel** | `penmanshiel.csv` | `7.2M` | `10.5281/zenodo.23646100` (อ้างอิงร่วม `10.5281/zenodo.5946808`) |
| **EDP** | `edp.csv` | `3.0M` | `10.5281/zenodo.23646100` |
| **RED-BASIS-2026** | `basis_trade_observations.jsonl` | `51M` | `10.5281/zenodo.21211414` |
| **Synthetic (`SEED = 42`)** | สร้างในหน่วยความจำ (`1024 x 8`) | — | `CoreHub/benchmarks/bench_baselines_q1.py` |

---

## หมวดที่ 4 — เครื่องมือ ซอฟต์แวร์ฐาน และกรอบทุนวิจัย
- **ติดตั้งและใช้งานจริง:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo`, `python3 3.12`, `pandoc` (`/usr/local/bin/pandoc`), `numpy 1.26.4`, `polars 2.0.0`, `scipy 1.17.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `catboost 1.2.10`, `mkdocs 1.6.1`, GitHub Actions, Zenodo
- **รายการ `[NOT INSTALLED]`:** `ngboost`, `torch`, `PatchTST (official PyTorch)`, `Anomaly Transformer (official PyTorch)`, `SAITS / pypots (official PyTorch)`, `Mamba-2 / mamba-ssm (official CUDA/PyTorch)`, `xelatex`, Lean 4 toolchain (`lake`)
- **กรอบทุนวิจัย:** Developed for the Pure-Rust `*Core` / `ICSO-Core` scientific ecosystem (EU Erasmus+ CBHE ECO-WIND, Grant No. ERASMUS-EDU-2025-CBHE-101177220).

---

# ภาคผนวก ก: เมทริกซ์เชื่อมโยง Module / Method -> Implementation -> Test

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

---

## ก.1 เมทริกซ์แม่บทระดับโมดูลและระเบียบวิธี (Module / Method Matrix)
> **หมายเหตุ:** ชื่อฟังก์ชันที่ขึ้นต้นด้วย `Pxx_` ในคอลัมน์ `_bridge.py` เป็น internal API identifier ของแพ็กเกจ `icso_bench` เพื่อความเข้ากันได้ของซอร์สโค้ดจริง
| Module / Method ID | Layer | Repository | Crate / Package | File Path | Core Rust API / Key Struct | Python Binding Status (`_bridge.py`) | Lean 4 / Test Guard |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `GSOR-Sheaf` | L0 | `CoreHub` | `core-ops` | `crates/core-ops/src/gsor_sheaf.rs` | `SmoothLoss`, `gsor_sheaf` | Rust-only | `core-ops` unit tests |
| `MatrixFreeOp` | L0 | `CoreHub` | `core-ops` | `crates/core-ops/src/lib.rs` | `MatrixFreeOp`, `SheafCsrView` | Rust-only | `core-ops` unit tests |
| `Tobit-Olsen` | L1/L3 | `AnemoCore` / `icso-ai` | `anemocore` / `icso-ml` | `circular_tobit.rs` / `circular_tobit.py` | `CircularTobitModel` | `rust_wheel` (`P79_circular_tobit_eval`) | `test_circular_tobit_parity.py` |
| `OD-SCSA` | L1 | `AnemoCore` | `anemocore` | `crates/anemocore/src/od_scsa.rs` | `od_scsa_analyze`, `adaptive_h_bound` | `rust_wheel` (`P80_born_hermite_eval`) | `anemocore` unit tests |
| `Born-Hermite` | L1/L3 | `StromaCore` / `icso-ai` | `stroma-core` / `icso-ml` | `born_hermite.rs` / `born_hermite.py` | `BornDensity`, `BornHermiteDensity` | `rust_wheel` (`P80_born_hermite_eval`) | `test_born_hermite_moments.py` |
| `Lyapunov-Margin` | L2 | `ICSO-Core` | `icso-op` | `lyapunov_bifurcation.rs` | `lyapunov_margin` | `rust_wheel` (`P81_lyapunov_margin`) | `icso-op` unit tests |
| `Sheaf-Curvature` | L1 | `InvariaCore` | `invariacore-core` | `sheaf_curvature.rs` | Sectional curvature | PyO3 in `invariacore` | `invariacore-core` tests |
| `Causal-JNF` | L1 | `AetioCore` | `sem-pls` | `causal_jnf.rs` | `CausalJnf` (`std`-only) | `python_fallback` (`P82b_causal_jnf`) | `sem-pls` tests |
| `Proof-DAG-Pruner` | L0/L2 | `CoreHub` / `ICSO-Core` | `core-verify` / `icso-op` | `proof_dag_pruner.rs` / `certified_guard.rs` | `CertifiedLogEProcess`, `project_tightened_safe_f32` | `rust_wheel` (`P83_certified_log_e_process`, `P83_tightened_safe_projection`) | `VilleAndSafety.lean` (`0 sorry`) |
| `AVF-PH-Sheaf` | L2 | `ICSO-Core` | `icso-op` | `port_hamiltonian_sheaf.rs` | `DiscreteGradientPhOp` (AVF) | `rust_wheel` (`P84a_ph_avf_step`) | `icso-op` unit tests |
| `Chirp-RUL` | L1/L3 | `AnemoCore` / `icso-ai` | `anemocore` / `icso-ml` | `chirp_rul.rs` / `chirp_rul.py` | `ChirpRulEstimator` | Python (`ChirpRulModel`) / Rust | `anemocore` unit tests |
| `NSlit-Comb` | L1 | `AnemoCore` | `anemocore` | `diffraction_comb.rs` | `NSlitRecursiveComb` | PyO3 in `anemocore` | `anemocore` unit tests |
| `LogQ-Frame` | L0 | `CoreHub` | `core-nonparam` | `logq_frame.rs` | `LogQTightFrame`, `OctaveDecimator` | `rust_wheel` (`P86_logq_frame`) | `core-nonparam` tests |
| `Span-Guard` | L1/L2 | `InvariaCore` / `ICSO-Core` | `invariacore-core` / `icso-plc-bridge` | `span_guard.rs` / `lib.rs` | `tri_regime_polarity_check` | PyO3 in `invariacore` | `invariacore` / `plc-bridge` tests |
| `Antipodal-Coinc` | L1/L2 | `InvariaCore` / `ICSO-Core` | `invariacore-core` / `icso-plc-bridge` | `antipodal_coincidence.rs` / `lib.rs` | `DualRingCoincidenceGuard` | `rust_wheel` (`P88_antipodal_coincidence_check`) | `icso-plc-bridge` tests |
| `IPCW-Conformal` | L1/L3 | `AnemoCore` / `icso-ai` | `anemocore` / `icso-ml` | `conformal_survival.rs` / `ipcw_conformal.py` | IPCW Split-Conformal | `rust_wheel` (`P89_conformal_survival`) | `test_ipcw_conformal_coverage.py` |
| `Entanglement-Rank` | L0/L1 | `CoreHub` / `AetioCore` | `core-nonparam` / `sem-pls` | `entanglement_rank.rs` / `lib.rs` | `renyi2_rank_floor` | `Rust-only` | `sem-pls` tests |
| `Arrhenius-Stoch` | L1 | `AnemoCore` | `anemocore` | `arrhenius_stochastic.rs` | `jensen_corrected_dose` | `python_fallback` (`P91_arrhenius_stochastic`) | `anemocore` tests |
| `Eyring-VFT-Sheaf` | L1 | `AnemoCore` | `anemocore` | `eyring_vft_sheaf.rs` | `eyring_vft_rate`, `sheaf_multi_fleet_ea` | `python_fallback` (`P92_eyring_vft_sheaf`) | `anemocore` tests |
| `Thermal-Budget-CBF` | L2 | `ICSO-Core` | `icso-op` | `thermal_budget_ctrl.rs` | `pontryagin_shadow_derate`, `ThermalZohCbfGuard` | `rust_wheel` (`P93_pontryagin_shadow_derate`) | `icso-op` tests |
| `Flash-Grating` | L1 | `AnemoCore` | `anemocore` | `flash_temp_grating.rs` | Bias suppression | `python_fallback` (`P94_flash_temp_grating`) | `anemocore` tests |
| `Thermal-LogQ` | L0 | `CoreHub` | `core-nonparam` | `thermal_logq.rs` | Thermal Log-$q$ bound | `Rust-only` | `core-nonparam` tests |
| `FDIA-Observer` | L1 | `InvariaCore` | `invariacore-core` | `fdia_observer.rs` / `drift_filter.rs` | Sheaf FDIA observer | `python_fallback` (`P96_sheaf_obstruction`) | `invariacore` tests |
| `Phase-Braid` | L1 | `InvariaCore` | `invariacore-core` | `phase_braid.rs` | Tropical sheaf / braid | `python_fallback` (`P97_tropical_sheaf`) | `invariacore` tests |
| `Curved-Arrhenius` | L1 | `StromaCore` | `stroma-core` | `curved_arrhenius.rs` | Curved Arrhenius | `python_fallback` (`P98_born_aci_drift`) | `stroma-core` tests |
| `Thermo-Entangle` | L0 | `CoreHub` | `core-nonparam` | `thermo_entangle.rs` | Entanglement bound | `Rust-only` | `core-nonparam` tests |
| `Kramers-NonAsymp` | L1 | `StromaCore` | `stroma-core` | `kramers_nonasymp.rs` | Non-asymptotic Kramers | `python_fallback` (`P100_stroma_wavelet`) | `stroma-core` tests |
| `Lindblad-Aging` | L1 | `StromaCore` | `stroma-core` | `lindblad_aging.rs` | CPTP Lindblad cell | `python_fallback` (`P101_lindblad_aging`) | `stroma-core` tests |
| `Thermo-Speed-Limit` | L0 | `CoreHub` | `core-ops` | `thermo_speed_limit.rs` | Speed limit bound | `Rust-only` | `core-ops` tests |
| `Frac-Arrhenius` | L1 | `AnemoCore` | `anemocore` | `fractional_arrhenius.rs` | Fractional kinetics | `python_fallback` (`P103_anemo_fatigue`) | `anemocore` tests |
| `ZeroSum-Thermal` | L1 | `InvariaCore` | `invariacore-core` | `zerosum_thermal.rs` | Zero-sum thermal guard | `python_fallback` (`P104_invaria_sheaf`) | `invariacore` tests |
| `LBM3D-Helicity` | L1 | `AnemoCore` | `anemocore` | `lbm3d_helicity_arrh.rs` | Helicity Arrhenius (`cfd3d`) | `python_fallback` (`P105_anemo_wake_sheaf`) | `anemocore` tests |
| `FK-Thermal-Guard` | L2 | `ICSO-Core` | `icso-op` | `fk_thermal_guard.rs` | `certify_fk_network_margin` | `rust_wheel` (`P106_pi_cons_fk_clamp`) | `icso-op` tests |
| `TUR-Entropy` | L1 | `StromaCore` | `stroma-core` | `tur_entropy.rs` | TUR entropy bound | `python_fallback` (`P107_stroma_spectral`) | `stroma-core` tests |
| `OT-Fleet-Arrh` | L0 | `CoreHub` | `core-ops` | `ot_fleet_arrh.rs` | OT Fleet Arrhenius | `Rust-only` | `core-ops` tests |
| `SCADA-Fleet` | L1 | `AnemoCore` | `anemocore` | `scada_fleet.rs` | SCADA fleet (`fleet`) | `python_fallback` (`P109_anemo_scada`) | `anemocore` tests |
| `Tropical-Arrh` | L0 | `CoreHub` | `core-ops` | `tropical_arrhenius.rs` | Tropical Arrhenius | `Rust-only` | `core-ops` tests |
| `Fisher-Arrhenius` | L0/L3 | `CoreHub` / `icso-ai` | `core-ops` / `icso-ml` | `fisher_arrhenius.rs` / `born_hermite.py` | `fisher_rao_natural_step` | `rust_wheel` (`P111_fisher_rao_stroma`) | `core-ops` tests |
| `MFG-Arrh-Bid` | L0 | `CoreHub` | `core-ops` | `mfg_arrhenius_bid.rs` | MFG Arrhenius bid | `Rust-only` | `core-ops` tests |
| `Wavelet-Scattering` | L0 | `CoreHub` | `core-wavelet` | `scattering.rs` | `WaveletScattering` | `rust_wheel` (`P113_scattering_modwt`) | `core-wavelet` tests |
| `Sheaf-Wavelet` | L0 | `CoreHub` | `core-wavelet` | `sheaf_wavelet.rs` | `ChebyshevSheafWavelet` | `Rust-only` | `core-wavelet` tests |
| `WSST2-FSST2` | L0 | `CoreHub` | `core-wavelet` | `fsst2.rs` | Synchrosqueezing WSST2 | `Rust-only` | `core-wavelet` tests |
| `CDF-5/3-Int` | L0/L2 | `CoreHub` / `ICSO-Core` | `core-wavelet` / `icso-plc-bridge` | `lifting_int.rs` / `lib.rs` | `Cdf53Int`, `Cdf53TelemetryFrame` | `python_fallback` (`P116_cdf53_telemetry`) | `IntegerLifting.lean` (`0 sorry`) |
| `Robust-Lifting` | L0 | `CoreHub` | `core-wavelet` | `lifting_robust.rs` | `MedianLifting`, `TheilSenLifting` | `Rust-only` | `core-wavelet` tests |
| `Multifractal-Leaders` | L0/L1 | `CoreHub` / `AetioCore` | `core-wavelet` / `sem-pls` | `leaders_multifractal.rs` / `chatterjee_dag.rs` | `RankDagDiscovery` | `rust_wheel` (`P118_rank_dag`) | `sem-pls` tests |
| `Shearlet` | L0 | `CoreHub` | `core-wavelet` | `shearlet.rs` | Directional Shearlet | `Rust-only` | `core-wavelet` tests |
| `MODWT-DAG` | L0/L1 | `CoreHub` / `AetioCore` | `core-wavelet` / `sem-pls` | `modwt.rs` / `chatterjee_dag.rs` | `discover_scale_separated_dags` | `python_fallback` (`P120_scale_separated_dag`) | `sem-pls` tests |
| `Missing-Mech` | L0/L3 | `CoreHub` / `icso-ai` | `core-nonparam` / `icso-ml` | `missing_mech.rs` / `missingness_gate.py` | `MissingnessGate` | Python (`icso-ml`) / Rust | `core-nonparam` tests |

---

## ก.2 สรุปจำนวน `#[test]` / Unit Tests ในซอร์สโค้ดทุกคลัง
| Repository / Workspace | จำนวน Unit Tests ในโค้ด | หมายเหตุ |
| :--- | :---: | :--- |
| `CoreHub` (`crates/`) | `31` | รวม `core-nonparam`, `core-ops`, `core-wavelet`, `core-verify` |
| `AnemoCore` (`crates/`) | `120` | รวม unit & parity tests |
| `StromaCore` (`crates/`) | `8` | ครอบคลุม `stroma-core` |
| `InvariaCore` (`crates/`) | `20` | ครอบคลุม `invariacore-core`, `invariacore-dl` |
| `AetioCore` (`semflow*/`) | `68` | ครอบคลุม 8 crates |
| `ICSO-Core` (`crates/`) | `44` | ครอบคลุม `icso-core`, `icso-op`, `icso-stats`, `icso-plc-bridge` |
| `icso-ai` (`tests/`) | `8` | Python verification gate (`SEED = 42`) |
| `icso-dl-rust` (`icso-micro-nn`) | `2` | `#![no_std]` parser & cross-language parity |

---

# ภาคผนวก ข: ตารางดิบ Benchmark 5 แกน (`v1`: 54 แถว, `v2`: 60 แถว, `SEED = 42`)

**พัฒนาภายใต้โครงการ EU Erasmus+ CBHE ECO-WIND (Grant No. ERASMUS-EDU-2025-CBHE-101177220)**

---

## ข.1 สรุป JSON Schema & Metadata (`bench_baselines_5axis.json`)
- **SEED:** `42`
- **จำนวนแถวรวม:** `54` (`6` datasets × `9` models)
- **Datasets:** `real:smarteole, real:kelmarsh, real:penmanshiel, real:edp, real:red_basis_2026, synthetic_seed42`
- **Models:** `star_core_icso, xgboost_3_4_1, lightgbm_4_7_0, catboost_1_2_10, sklearn_hist_gbdt, patchtst_style [STYLE-APPROX], anomaly_transformer_style [STYLE-APPROX], mamba_ssm_style [STYLE-APPROX], saits_bert_imputer [STYLE-APPROX]`
- **รายการ `[NOT INSTALLED]`:** `ngboost, torch, PatchTST (official PyTorch), Anomaly Transformer (official PyTorch), SAITS / pypots (official PyTorch), Mamba-2 / mamba-ssm (official CUDA/PyTorch)`

---

## ข.2 ตารางผลดิบครบทั้ง 54 แถว

| Dataset | Model | Kind | Clean MAE | RMSE | CRPS | MNAR IPCW MAE | FDIA 20% MAE | Anytime FAR | Cov95 | p50 (ms) | p99 (ms) | Peak RSS (MiB) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `real:smarteole` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.7879 | 1.0673 | 0.5854 | 0.8373 | 0.8077 | 0.0000 | 0.8222 | 0.4739 | 2.0192 | 74.20 |
| `real:smarteole` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.7589 | 1.0408 | 0.5705 | 0.8086 | 0.7702 | 0.0440 | 0.8056 | 0.5385 | 1.8629 | 183.55 |
| `real:smarteole` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.7588 | 1.0397 | 0.5661 | 0.8100 | 0.7626 | 0.0429 | 0.8167 | 1.1817 | 3.0736 | 184.78 |
| `real:smarteole` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.7638 | 1.0426 | 0.5615 | 0.8204 | 0.7663 | 0.0405 | 0.8861 | 0.6210 | 2.2301 | 139.09 |
| `real:smarteole` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.7538 | 1.0325 | 0.5602 | 0.8039 | 0.7592 | 0.0452 | 0.8278 | 0.8327 | 10.4838 | 189.62 |
| `real:smarteole` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.8003 | 1.0647 | 0.5798 | 0.8445 | 0.8027 | 0.0452 | 0.8861 | 0.0055 | 0.0142 | 71.91 |
| `real:smarteole` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.8003 | 1.0647 | 0.5798 | 0.8445 | 0.8027 | 0.0452 | 0.8861 | 0.0027 | 0.0037 | 71.05 |
| `real:smarteole` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.7965 | 1.0597 | 0.5759 | 0.8429 | 0.8027 | 0.0452 | 0.8889 | 0.0205 | 0.0735 | 71.46 |
| `real:smarteole` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.8003 | 1.0647 | 0.5798 | 0.8445 | 0.8027 | 0.0452 | 0.8861 | 0.0027 | 0.0038 | 71.56 |
| `real:kelmarsh` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.0704 | 0.1150 | 0.0578 | 0.0703 | 0.4858 | 0.0000 | 0.7944 | 0.5001 | 1.3174 | 83.52 |
| `real:kelmarsh` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.0110 | 0.0471 | 0.0102 | 0.0117 | 0.0110 | 0.0869 | 0.9833 | 0.5066 | 2.3124 | 188.96 |
| `real:kelmarsh` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.0102 | 0.0226 | 0.0150 | 0.0101 | 0.0101 | 0.0405 | 0.9917 | 1.1147 | 2.8083 | 190.88 |
| `real:kelmarsh` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.0103 | 0.0195 | 0.0150 | 0.0104 | 0.0123 | 0.0345 | 0.9944 | 0.6242 | 1.7884 | 144.32 |
| `real:kelmarsh` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.0113 | 0.0292 | 0.0139 | 0.0115 | 0.0111 | 0.0405 | 0.9889 | 0.8103 | 19.4454 | 194.32 |
| `real:kelmarsh` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.3126 | 0.5119 | 0.2536 | 0.3116 | 0.3136 | 0.0333 | 0.7944 | 0.0027 | 0.0725 | 66.66 |
| `real:kelmarsh` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.3126 | 0.5119 | 0.2536 | 0.3116 | 0.3136 | 0.0333 | 0.7944 | 0.0028 | 0.0041 | 66.89 |
| `real:kelmarsh` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.3090 | 0.4972 | 0.2501 | 0.3086 | 0.3135 | 0.0333 | 0.7861 | 0.0212 | 0.0584 | 70.49 |
| `real:kelmarsh` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.3126 | 0.5119 | 0.2536 | 0.3116 | 0.3136 | 0.0333 | 0.7944 | 0.0027 | 0.0037 | 66.49 |
| `real:penmanshiel` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.5051 | 0.6488 | 0.3716 | 0.5270 | 1.0586 | 0.0000 | 0.8361 | 0.4295 | 1.2739 | 83.47 |
| `real:penmanshiel` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.5762 | 0.7237 | 0.4400 | 0.6039 | 1.1264 | 0.0476 | 0.6861 | 0.5301 | 3.6914 | 190.99 |
| `real:penmanshiel` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.5557 | 0.6968 | 0.4151 | 0.5858 | 1.0550 | 0.0476 | 0.7444 | 1.1762 | 4.0273 | 192.49 |
| `real:penmanshiel` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.5282 | 0.6698 | 0.3831 | 0.5572 | 0.6261 | 0.0548 | 0.8722 | 0.5903 | 1.3203 | 145.96 |
| `real:penmanshiel` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.5552 | 0.6981 | 0.4144 | 0.5846 | 1.0129 | 0.0488 | 0.7611 | 1.2845 | 13.1836 | 196.44 |
| `real:penmanshiel` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.4615 | 0.5771 | 0.3277 | 0.4768 | 1.1845 | 0.0488 | 0.9750 | 0.0027 | 0.0061 | 66.49 |
| `real:penmanshiel` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.4615 | 0.5771 | 0.3277 | 0.4768 | 1.1845 | 0.0488 | 0.9750 | 0.0049 | 0.0066 | 67.08 |
| `real:penmanshiel` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.4552 | 0.5711 | 0.3243 | 0.4712 | 1.1833 | 0.0488 | 0.9778 | 0.0366 | 0.2715 | 74.16 |
| `real:penmanshiel` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.4615 | 0.5771 | 0.3277 | 0.4768 | 1.1845 | 0.0488 | 0.9750 | 0.0027 | 0.0036 | 66.52 |
| `real:edp` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.8632 | 0.9725 | 0.5788 | 0.8994 | 0.8697 | 0.0000 | 0.9639 | 0.4361 | 1.4400 | 79.03 |
| `real:edp` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.8439 | 0.9640 | 0.5763 | 0.8861 | 0.8439 | 0.0714 | 0.9222 | 0.6649 | 3.5109 | 192.32 |
| `real:edp` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.8501 | 0.9692 | 0.5753 | 0.8892 | 0.8501 | 0.0762 | 0.9361 | 1.1591 | 4.2073 | 193.54 |
| `real:edp` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.8691 | 0.9779 | 0.5789 | 0.9130 | 0.8691 | 0.0714 | 0.9917 | 0.5815 | 1.3693 | 144.93 |
| `real:edp` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.8490 | 0.9664 | 0.5734 | 0.8879 | 0.8490 | 0.0762 | 0.9472 | 0.9448 | 17.2375 | 197.43 |
| `real:edp` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.6811 | 0.7767 | 0.4533 | 0.7152 | 0.6811 | 0.0857 | 1.0000 | 0.0027 | 0.0037 | 72.96 |
| `real:edp` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.6811 | 0.7767 | 0.4533 | 0.7152 | 0.6811 | 0.0857 | 1.0000 | 0.0027 | 0.0143 | 73.97 |
| `real:edp` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.6800 | 0.7741 | 0.4520 | 0.7144 | 0.6810 | 0.0857 | 1.0000 | 0.0215 | 0.0442 | 70.14 |
| `real:edp` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.6811 | 0.7767 | 0.4533 | 0.7152 | 0.6811 | 0.0857 | 1.0000 | 0.0028 | 0.0039 | 69.86 |
| `real:red_basis_2026` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.1113 | 0.1372 | 0.1048 | 0.1104 | 0.1910 | 0.0000 | 0.0444 | 0.4579 | 2.4401 | 72.02 |
| `real:red_basis_2026` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.1859 | 0.3062 | 0.1803 | 0.2016 | 0.1859 | 0.0369 | 0.5167 | 0.6784 | 3.3165 | 177.25 |
| `real:red_basis_2026` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.2450 | 0.4050 | 0.2365 | 0.2669 | 0.2450 | 0.0214 | 0.6028 | 1.1063 | 2.8359 | 178.59 |
| `real:red_basis_2026` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.3699 | 0.4604 | 0.3465 | 0.3939 | 0.3699 | 0.0571 | 0.1306 | 0.5928 | 2.5837 | 132.69 |
| `real:red_basis_2026` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.2481 | 0.3991 | 0.2378 | 0.2692 | 0.2481 | 0.0238 | 0.5444 | 0.8780 | 3.8328 | 183.54 |
| `real:red_basis_2026` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.0001 | 0.0001 | 0.0000 | 0.0001 | 0.0001 | 0.0464 | 0.3083 | 0.0025 | 0.0452 | 83.44 |
| `real:red_basis_2026` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.0001 | 0.0001 | 0.0000 | 0.0001 | 0.0001 | 0.0464 | 0.3083 | 0.0025 | 0.0034 | 74.52 |
| `real:red_basis_2026` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.3150 | 0.3607 | 0.3150 | 0.3153 | 0.0003 | 0.0464 | 0.0000 | 0.0238 | 0.1109 | 77.52 |
| `real:red_basis_2026` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.0001 | 0.0001 | 0.0000 | 0.0001 | 0.0001 | 0.0464 | 0.3083 | 0.0025 | 0.0036 | 75.24 |
| `synthetic_seed42` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.1304 | 0.1629 | 0.0937 | 0.1298 | 0.5798 | 0.0000 | 0.8571 | 0.4069 | 0.9381 | 31.79 |
| `synthetic_seed42` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.1758 | 0.2287 | 0.1319 | 0.1800 | 0.5288 | 0.0419 | 0.7695 | 0.4925 | 2.4006 | 143.49 |
| `synthetic_seed42` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.1772 | 0.2327 | 0.1301 | 0.1817 | 0.4739 | 0.0391 | 0.8442 | 1.0321 | 2.5647 | 145.08 |
| `synthetic_seed42` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.1854 | 0.2487 | 0.1339 | 0.1906 | 0.4682 | 0.0475 | 0.9091 | 0.5970 | 1.3872 | 117.07 |
| `synthetic_seed42` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.1773 | 0.2334 | 0.1305 | 0.1811 | 0.4588 | 0.0377 | 0.8474 | 0.7748 | 9.4158 | 149.35 |
| `synthetic_seed42` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.1376 | 0.1800 | 0.0992 | 0.1378 | 0.9216 | 0.0517 | 0.9351 | 0.0026 | 0.0036 | 29.11 |
| `synthetic_seed42` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.1376 | 0.1800 | 0.0992 | 0.1378 | 0.9216 | 0.0517 | 0.9351 | 0.0025 | 0.0035 | 29.11 |
| `synthetic_seed42` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.2323 | 0.2926 | 0.1763 | 0.2385 | 0.9216 | 0.0517 | 0.7013 | 0.0214 | 0.0722 | 29.07 |
| `synthetic_seed42` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.1376 | 0.1800 | 0.0992 | 0.1378 | 0.9216 | 0.0517 | 0.9351 | 0.0024 | 0.0034 | 29.10 |

---

## ข.3 ต้นฉบับ LaTeX (`CoreHub/artifacts/bench_baselines_5axis.tex`)

```latex
\begin{table}[t]
\centering
\caption{5-Axis Q1 Industrial Benchmark (SEED=42, Isolated Subprocesses).}
\begin{tabular}{llrrrrrrr}
\toprule
Dataset & Model & MAE & RMSE & CRPS & IPCW & FDIA20 & p50(ms) & RSS(MiB) \\
\midrule
real:smarteole & star\_core\_icso & 0.7879 & 1.0673 & 0.5854 & 0.8373 & 0.8077 & 0.474 & 74.20 \\
real:smarteole & xgboost\_3\_4\_1 & 0.7589 & 1.0408 & 0.5705 & 0.8086 & 0.7702 & 0.538 & 183.55 \\
real:smarteole & lightgbm\_4\_7\_0 & 0.7588 & 1.0397 & 0.5661 & 0.8100 & 0.7626 & 1.182 & 184.78 \\
real:smarteole & catboost\_1\_2\_10 & 0.7638 & 1.0426 & 0.5615 & 0.8204 & 0.7663 & 0.621 & 139.09 \\
real:smarteole & sklearn\_hist\_gbdt & 0.7538 & 1.0325 & 0.5602 & 0.8039 & 0.7592 & 0.833 & 189.62 \\
real:smarteole & patchtst\_style [STYLE-APPROX] & 0.8003 & 1.0647 & 0.5798 & 0.8445 & 0.8027 & 0.005 & 71.91 \\
real:smarteole & anomaly\_transformer\_style [STYLE-APPROX] & 0.8003 & 1.0647 & 0.5798 & 0.8445 & 0.8027 & 0.003 & 71.05 \\
real:smarteole & mamba\_ssm\_style [STYLE-APPROX] & 0.7965 & 1.0597 & 0.5759 & 0.8429 & 0.8027 & 0.021 & 71.46 \\
real:smarteole & saits\_bert\_imputer [STYLE-APPROX] & 0.8003 & 1.0647 & 0.5798 & 0.8445 & 0.8027 & 0.003 & 71.56 \\
real:kelmarsh & star\_core\_icso & 0.0704 & 0.1150 & 0.0578 & 0.0703 & 0.4858 & 0.500 & 83.52 \\
real:kelmarsh & xgboost\_3\_4\_1 & 0.0110 & 0.0471 & 0.0102 & 0.0117 & 0.0110 & 0.507 & 188.96 \\
real:kelmarsh & lightgbm\_4\_7\_0 & 0.0102 & 0.0226 & 0.0150 & 0.0101 & 0.0101 & 1.115 & 190.88 \\
real:kelmarsh & catboost\_1\_2\_10 & 0.0103 & 0.0195 & 0.0150 & 0.0104 & 0.0123 & 0.624 & 144.32 \\
real:kelmarsh & sklearn\_hist\_gbdt & 0.0113 & 0.0292 & 0.0139 & 0.0115 & 0.0111 & 0.810 & 194.32 \\
real:kelmarsh & patchtst\_style [STYLE-APPROX] & 0.3126 & 0.5119 & 0.2536 & 0.3116 & 0.3136 & 0.003 & 66.66 \\
real:kelmarsh & anomaly\_transformer\_style [STYLE-APPROX] & 0.3126 & 0.5119 & 0.2536 & 0.3116 & 0.3136 & 0.003 & 66.89 \\
real:kelmarsh & mamba\_ssm\_style [STYLE-APPROX] & 0.3090 & 0.4972 & 0.2501 & 0.3086 & 0.3135 & 0.021 & 70.49 \\
real:kelmarsh & saits\_bert\_imputer [STYLE-APPROX] & 0.3126 & 0.5119 & 0.2536 & 0.3116 & 0.3136 & 0.003 & 66.49 \\
real:penmanshiel & star\_core\_icso & 0.5051 & 0.6488 & 0.3716 & 0.5270 & 1.0586 & 0.429 & 83.47 \\
real:penmanshiel & xgboost\_3\_4\_1 & 0.5762 & 0.7237 & 0.4400 & 0.6039 & 1.1264 & 0.530 & 190.99 \\
real:penmanshiel & lightgbm\_4\_7\_0 & 0.5557 & 0.6968 & 0.4151 & 0.5858 & 1.0550 & 1.176 & 192.49 \\
real:penmanshiel & catboost\_1\_2\_10 & 0.5282 & 0.6698 & 0.3831 & 0.5572 & 0.6261 & 0.590 & 145.96 \\
real:penmanshiel & sklearn\_hist\_gbdt & 0.5552 & 0.6981 & 0.4144 & 0.5846 & 1.0129 & 1.284 & 196.44 \\
real:penmanshiel & patchtst\_style [STYLE-APPROX] & 0.4615 & 0.5771 & 0.3277 & 0.4768 & 1.1845 & 0.003 & 66.49 \\
real:penmanshiel & anomaly\_transformer\_style [STYLE-APPROX] & 0.4615 & 0.5771 & 0.3277 & 0.4768 & 1.1845 & 0.005 & 67.08 \\
real:penmanshiel & mamba\_ssm\_style [STYLE-APPROX] & 0.4552 & 0.5711 & 0.3243 & 0.4712 & 1.1833 & 0.037 & 74.16 \\
real:penmanshiel & saits\_bert\_imputer [STYLE-APPROX] & 0.4615 & 0.5771 & 0.3277 & 0.4768 & 1.1845 & 0.003 & 66.52 \\
real:edp & star\_core\_icso & 0.8632 & 0.9725 & 0.5788 & 0.8994 & 0.8697 & 0.436 & 79.03 \\
real:edp & xgboost\_3\_4\_1 & 0.8439 & 0.9640 & 0.5763 & 0.8861 & 0.8439 & 0.665 & 192.32 \\
real:edp & lightgbm\_4\_7\_0 & 0.8501 & 0.9692 & 0.5753 & 0.8892 & 0.8501 & 1.159 & 193.54 \\
real:edp & catboost\_1\_2\_10 & 0.8691 & 0.9779 & 0.5789 & 0.9130 & 0.8691 & 0.582 & 144.93 \\
real:edp & sklearn\_hist\_gbdt & 0.8490 & 0.9664 & 0.5734 & 0.8879 & 0.8490 & 0.945 & 197.43 \\
real:edp & patchtst\_style [STYLE-APPROX] & 0.6811 & 0.7767 & 0.4533 & 0.7152 & 0.6811 & 0.003 & 72.96 \\
real:edp & anomaly\_transformer\_style [STYLE-APPROX] & 0.6811 & 0.7767 & 0.4533 & 0.7152 & 0.6811 & 0.003 & 73.97 \\
real:edp & mamba\_ssm\_style [STYLE-APPROX] & 0.6800 & 0.7741 & 0.4520 & 0.7144 & 0.6810 & 0.021 & 70.14 \\
real:edp & saits\_bert\_imputer [STYLE-APPROX] & 0.6811 & 0.7767 & 0.4533 & 0.7152 & 0.6811 & 0.003 & 69.86 \\
real:red\_basis\_2026 & star\_core\_icso & 0.1113 & 0.1372 & 0.1048 & 0.1104 & 0.1910 & 0.458 & 72.02 \\
real:red\_basis\_2026 & xgboost\_3\_4\_1 & 0.1859 & 0.3062 & 0.1803 & 0.2016 & 0.1859 & 0.678 & 177.25 \\
real:red\_basis\_2026 & lightgbm\_4\_7\_0 & 0.2450 & 0.4050 & 0.2365 & 0.2669 & 0.2450 & 1.106 & 178.59 \\
real:red\_basis\_2026 & catboost\_1\_2\_10 & 0.3699 & 0.4604 & 0.3465 & 0.3939 & 0.3699 & 0.593 & 132.69 \\
real:red\_basis\_2026 & sklearn\_hist\_gbdt & 0.2481 & 0.3991 & 0.2378 & 0.2692 & 0.2481 & 0.878 & 183.54 \\
real:red\_basis\_2026 & patchtst\_style [STYLE-APPROX] & 0.0001 & 0.0001 & 0.0000 & 0.0001 & 0.0001 & 0.003 & 83.44 \\
real:red\_basis\_2026 & anomaly\_transformer\_style [STYLE-APPROX] & 0.0001 & 0.0001 & 0.0000 & 0.0001 & 0.0001 & 0.003 & 74.52 \\
real:red\_basis\_2026 & mamba\_ssm\_style [STYLE-APPROX] & 0.3150 & 0.3607 & 0.3150 & 0.3153 & 0.0003 & 0.024 & 77.52 \\
real:red\_basis\_2026 & saits\_bert\_imputer [STYLE-APPROX] & 0.0001 & 0.0001 & 0.0000 & 0.0001 & 0.0001 & 0.003 & 75.24 \\
synthetic\_seed42 & star\_core\_icso & 0.1304 & 0.1629 & 0.0937 & 0.1298 & 0.5798 & 0.407 & 31.79 \\
synthetic\_seed42 & xgboost\_3\_4\_1 & 0.1758 & 0.2287 & 0.1319 & 0.1800 & 0.5288 & 0.492 & 143.49 \\
synthetic\_seed42 & lightgbm\_4\_7\_0 & 0.1772 & 0.2327 & 0.1301 & 0.1817 & 0.4739 & 1.032 & 145.08 \\
synthetic\_seed42 & catboost\_1\_2\_10 & 0.1854 & 0.2487 & 0.1339 & 0.1906 & 0.4682 & 0.597 & 117.07 \\
synthetic\_seed42 & sklearn\_hist\_gbdt & 0.1773 & 0.2334 & 0.1305 & 0.1811 & 0.4588 & 0.775 & 149.35 \\
synthetic\_seed42 & patchtst\_style [STYLE-APPROX] & 0.1376 & 0.1800 & 0.0992 & 0.1378 & 0.9216 & 0.003 & 29.11 \\
synthetic\_seed42 & anomaly\_transformer\_style [STYLE-APPROX] & 0.1376 & 0.1800 & 0.0992 & 0.1378 & 0.9216 & 0.003 & 29.11 \\
synthetic\_seed42 & mamba\_ssm\_style [STYLE-APPROX] & 0.2323 & 0.2926 & 0.1763 & 0.2385 & 0.9216 & 0.021 & 29.07 \\
synthetic\_seed42 & saits\_bert\_imputer [STYLE-APPROX] & 0.1376 & 0.1800 & 0.0992 & 0.1378 & 0.9216 & 0.002 & 29.10 \\
\bottomrule
\end{tabular}
\end{table}
% NOT_INSTALLED: ngboost, torch, PatchTST (official PyTorch), Anomaly Transformer (official PyTorch), SAITS / pypots (official PyTorch), Mamba-2 / mamba-ssm (official CUDA/PyTorch)
```

---

## ข.4 ผลรอบ v2 (`bench_baselines_5axis_v2.json` — 60 Subprocesses)
- **Protocol:** `v2_split_conformal_aci_prefilter` | **SEED:** `42` | **ACI_GAMMA:** `0.02` | **MAD_K:** `4.0`

| Dataset | Model | Kind | Clean MAE | Clean_pf | FDIA_raw | FDIA_pf | Cov_SC | Cov_ACI | MPIW_ACI | Winkler_ACI | p50 (ms) | Peak RSS (MiB) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `real:smarteole` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.8070 | 0.8058 | 0.8162 | 0.8152 | 0.9083 | 0.9167 | 3.4019 | 5.6018 | 0.4693 | 74.02 |
| `real:smarteole` | `star_core_icso_matched` | `IMPLEMENTED_PURE_RUST` | 0.8050 | 0.8038 | 0.8195 | 0.8184 | 0.8944 | 0.9222 | 3.2950 | 5.6755 | 1.1616 | 74.20 |
| `real:smarteole` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.7851 | 0.7851 | 0.7930 | 0.7930 | 0.9306 | 0.9278 | 3.3339 | 5.3561 | 0.5044 | 180.55 |
| `real:smarteole` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.7812 | 0.7812 | 0.7854 | 0.7854 | 0.9222 | 0.9250 | 3.3747 | 5.3687 | 1.8172 | 185.07 |
| `real:smarteole` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.8009 | 0.8009 | 0.8000 | 0.8000 | 0.9139 | 0.9222 | 3.2744 | 5.4201 | 0.6249 | 137.91 |
| `real:smarteole` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.7918 | 0.7918 | 0.7943 | 0.7943 | 0.9250 | 0.9333 | 3.3526 | 5.3571 | 1.2471 | 189.57 |
| `real:smarteole` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.8373 | 0.8370 | 0.8390 | 0.8386 | 0.8500 | 0.9167 | 3.5290 | 5.1597 | 0.0026 | 71.93 |
| `real:smarteole` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.8373 | 0.8370 | 0.8390 | 0.8386 | 0.8500 | 0.9167 | 3.5290 | 5.1597 | 0.0029 | 71.87 |
| `real:smarteole` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.8318 | 0.8314 | 0.8390 | 0.8331 | 0.8528 | 0.9139 | 3.5420 | 5.1796 | 0.0412 | 72.19 |
| `real:smarteole` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.8373 | 0.8370 | 0.8390 | 0.8386 | 0.8500 | 0.9167 | 3.5290 | 5.1597 | 0.0027 | 72.13 |
| `real:kelmarsh` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.0571 | 0.1171 | 0.4370 | 0.3174 | 0.8528 | 0.9056 | 0.2854 | 0.4409 | 0.4846 | 83.25 |
| `real:kelmarsh` | `star_core_icso_matched` | `IMPLEMENTED_PURE_RUST` | 0.0502 | 0.1076 | 0.4311 | 0.3092 | 0.8583 | 0.9056 | 0.2752 | 0.4265 | 1.1545 | 82.45 |
| `real:kelmarsh` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.0097 | 0.0110 | 0.0096 | 0.0109 | 0.9611 | 0.9722 | 0.0535 | 0.1238 | 0.5099 | 189.44 |
| `real:kelmarsh` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.0096 | 0.0122 | 0.0095 | 0.0121 | 0.9500 | 0.9667 | 0.0332 | 0.1012 | 1.2184 | 190.87 |
| `real:kelmarsh` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.0127 | 0.0147 | 0.0140 | 0.0160 | 0.9889 | 0.9750 | 0.0651 | 0.1138 | 0.6033 | 145.15 |
| `real:kelmarsh` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.0095 | 0.0131 | 0.0095 | 0.0131 | 0.9472 | 0.9611 | 0.0402 | 0.1065 | 0.8449 | 194.76 |
| `real:kelmarsh` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.2830 | 0.0761 | 0.2845 | 0.0787 | 0.7472 | 0.8500 | 0.9062 | 2.9222 | 0.0028 | 81.08 |
| `real:kelmarsh` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.2830 | 0.0761 | 0.2845 | 0.0787 | 0.7472 | 0.8500 | 0.9062 | 2.9222 | 0.0029 | 81.13 |
| `real:kelmarsh` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.2815 | 0.0740 | 0.2845 | 0.0761 | 0.7333 | 0.8389 | 0.8666 | 3.1875 | 0.0210 | 83.22 |
| `real:kelmarsh` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.2830 | 0.0761 | 0.2845 | 0.0787 | 0.7472 | 0.8500 | 0.9062 | 2.9222 | 0.0027 | 81.20 |
| `real:penmanshiel` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.5558 | 0.5506 | 1.1323 | 1.2970 | 0.9611 | 0.9528 | 2.6473 | 2.9574 | 0.4653 | 84.14 |
| `real:penmanshiel` | `star_core_icso_matched` | `IMPLEMENTED_PURE_RUST` | 0.6320 | 0.6294 | 1.1995 | 1.3419 | 0.8750 | 0.9500 | 2.8632 | 3.2004 | 1.1461 | 84.00 |
| `real:penmanshiel` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.6413 | 0.6413 | 0.9973 | 0.9973 | 0.8639 | 0.9583 | 2.7441 | 3.0437 | 0.5872 | 191.31 |
| `real:penmanshiel` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.5905 | 0.5905 | 1.0058 | 1.0058 | 0.9056 | 0.9583 | 2.6941 | 2.9687 | 1.0745 | 192.68 |
| `real:penmanshiel` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.5542 | 0.5542 | 0.6347 | 0.6347 | 0.9111 | 0.9583 | 2.5117 | 2.8808 | 0.6109 | 146.25 |
| `real:penmanshiel` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.5988 | 0.5988 | 1.0240 | 1.0240 | 0.9083 | 0.9583 | 2.6908 | 2.9486 | 0.7590 | 196.81 |
| `real:penmanshiel` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.5373 | 0.5335 | 1.0948 | 1.0858 | 0.9583 | 0.9528 | 2.3199 | 2.6886 | 0.0027 | 81.86 |
| `real:penmanshiel` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.5373 | 0.5335 | 1.0948 | 1.0858 | 0.9583 | 0.9528 | 2.3199 | 2.6886 | 0.0027 | 81.77 |
| `real:penmanshiel` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.5370 | 0.5320 | 1.0939 | 1.0671 | 0.9417 | 0.9528 | 2.3113 | 2.6341 | 0.0222 | 82.24 |
| `real:penmanshiel` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.5373 | 0.5335 | 1.0948 | 1.0858 | 0.9583 | 0.9528 | 2.3199 | 2.6886 | 0.0060 | 82.16 |
| `real:edp` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.8601 | 0.8813 | 0.8666 | 0.8813 | 1.0000 | 0.9750 | 3.6501 | 3.8161 | 0.4471 | 80.82 |
| `real:edp` | `star_core_icso_matched` | `IMPLEMENTED_PURE_RUST` | 0.8535 | 0.8723 | 0.8635 | 0.8726 | 0.9972 | 0.9694 | 3.8345 | 4.1675 | 1.1264 | 85.29 |
| `real:edp` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.8303 | 0.8290 | 0.8303 | 0.8290 | 1.0000 | 0.9778 | 3.9980 | 4.0628 | 0.5115 | 190.81 |
| `real:edp` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.8508 | 0.8510 | 0.8508 | 0.8510 | 1.0000 | 0.9778 | 3.8759 | 3.9800 | 1.0963 | 193.65 |
| `real:edp` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.8601 | 0.8496 | 0.8601 | 0.8496 | 1.0000 | 0.9750 | 3.5978 | 3.6592 | 0.6250 | 147.14 |
| `real:edp` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.8449 | 0.8450 | 0.8449 | 0.8450 | 1.0000 | 0.9750 | 3.9002 | 4.0191 | 1.4745 | 200.55 |
| `real:edp` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.9089 | 0.9240 | 0.9089 | 0.9240 | 1.0000 | 0.9639 | 3.5890 | 3.7039 | 0.0047 | 81.12 |
| `real:edp` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.9089 | 0.9240 | 0.9089 | 0.9240 | 1.0000 | 0.9639 | 3.5890 | 3.7039 | 0.0028 | 83.25 |
| `real:edp` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.9073 | 0.9222 | 0.9089 | 0.9222 | 1.0000 | 0.9639 | 3.5715 | 3.6860 | 0.0215 | 78.70 |
| `real:edp` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.9089 | 0.9240 | 0.9089 | 0.9240 | 1.0000 | 0.9639 | 3.5890 | 3.7039 | 0.0050 | 81.23 |
| `real:red_basis_2026` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.1405 | 0.1910 | 0.4725 | 0.1931 | 0.3972 | 0.6139 | 0.2815 | 1.2781 | 0.4898 | 74.23 |
| `real:red_basis_2026` | `star_core_icso_matched` | `IMPLEMENTED_PURE_RUST` | 0.1402 | 0.1905 | 0.4723 | 0.1927 | 0.3500 | 0.6111 | 0.2796 | 1.2814 | 1.1593 | 80.85 |
| `real:red_basis_2026` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.8290 | 0.8284 | 0.8290 | 0.8284 | 0.6667 | 0.6667 | 3.6029 | 11.2132 | 0.5138 | 177.59 |
| `real:red_basis_2026` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.8077 | 0.8084 | 0.8077 | 0.8084 | 0.6667 | 0.6667 | 3.6017 | 11.2182 | 1.0787 | 178.44 |
| `real:red_basis_2026` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 1.0138 | 0.9853 | 1.0138 | 0.9853 | 0.6667 | 0.6667 | 3.7697 | 11.3288 | 0.5823 | 133.43 |
| `real:red_basis_2026` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.8126 | 0.8134 | 0.8126 | 0.8134 | 0.6667 | 0.6667 | 3.6008 | 11.2110 | 0.7953 | 184.56 |
| `real:red_basis_2026` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.3667 | 0.4056 | 0.0001 | 0.0010 | 0.0025 | 72.98 |
| `real:red_basis_2026` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.3667 | 0.4056 | 0.0001 | 0.0010 | 0.0024 | 72.57 |
| `real:red_basis_2026` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.4458 | 0.4458 | 0.0004 | 0.4458 | 0.3500 | 0.3889 | 1.0011 | 4.1488 | 0.0205 | 79.02 |
| `real:red_basis_2026` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.3667 | 0.4056 | 0.0001 | 0.0010 | 0.0024 | 80.83 |
| `synthetic_seed42` | `star_core_icso` | `IMPLEMENTED_PURE_RUST` | 0.1366 | 0.1366 | 0.5813 | 0.6681 | 0.9286 | 0.9448 | 0.6725 | 0.8600 | 0.6554 | 32.04 |
| `synthetic_seed42` | `star_core_icso_matched` | `IMPLEMENTED_PURE_RUST` | 0.1422 | 0.1422 | 0.5852 | 0.6713 | 0.9318 | 0.9448 | 0.6828 | 0.8715 | 1.0014 | 32.01 |
| `synthetic_seed42` | `xgboost_3_4_1` | `IMPLEMENTED_ML` | 0.1822 | 0.1822 | 0.5428 | 0.5428 | 0.9383 | 0.9513 | 1.0425 | 1.4961 | 0.4798 | 143.60 |
| `synthetic_seed42` | `lightgbm_4_7_0` | `IMPLEMENTED_ML` | 0.1898 | 0.1898 | 0.4827 | 0.4827 | 0.9643 | 0.9513 | 1.2673 | 1.6465 | 1.6006 | 145.06 |
| `synthetic_seed42` | `catboost_1_2_10` | `IMPLEMENTED_ML` | 0.2052 | 0.2052 | 0.4956 | 0.4956 | 0.9513 | 0.9513 | 1.1237 | 1.6885 | 0.5824 | 117.26 |
| `synthetic_seed42` | `sklearn_hist_gbdt` | `IMPLEMENTED_ML` | 0.1882 | 0.1882 | 0.4878 | 0.4878 | 0.9513 | 0.9513 | 1.2557 | 1.6374 | 0.7345 | 149.70 |
| `synthetic_seed42` | `patchtst_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.1418 | 0.1418 | 0.9292 | 0.6778 | 0.9416 | 0.9448 | 0.7214 | 1.0377 | 0.0025 | 29.39 |
| `synthetic_seed42` | `anomaly_transformer_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.1418 | 0.1418 | 0.9292 | 0.6778 | 0.9416 | 0.9448 | 0.7214 | 1.0377 | 0.0024 | 29.47 |
| `synthetic_seed42` | `mamba_ssm_style [STYLE-APPROX]` | `STYLE-APPROX` | 0.2401 | 0.2401 | 0.9291 | 0.7146 | 0.9091 | 0.9481 | 1.3422 | 1.5780 | 0.0216 | 29.45 |
| `synthetic_seed42` | `saits_bert_imputer [STYLE-APPROX]` | `STYLE-APPROX` | 0.1418 | 0.1418 | 0.9292 | 0.6778 | 0.9416 | 0.9448 | 0.7214 | 1.0377 | 0.0026 | 29.41 |

```latex
\begin{table}[t]
\centering
\caption{5-Axis Q1 Benchmark v2 (Split-Conformal + ACI + Robust Pre-filter, SEED=42).}
\begin{tabular}{llrrrrrrrr}
\toprule
Dataset & Model & MAE & FDIA\_raw & FDIA\_pf & Cov\_SC & Cov\_ACI & MPIW\_ACI & p50(ms) & RSS(MiB) \\
\midrule
real:smarteole & star\_core\_icso & 0.8070 & 0.8162 & 0.8152 & 0.9083 & 0.9167 & 3.4019 & 0.469 & 74.02 \\
real:smarteole & star\_core\_icso\_matched & 0.8050 & 0.8195 & 0.8184 & 0.8944 & 0.9222 & 3.2950 & 1.162 & 74.20 \\
real:smarteole & xgboost\_3\_4\_1 & 0.7851 & 0.7930 & 0.7930 & 0.9306 & 0.9278 & 3.3339 & 0.504 & 180.55 \\
real:smarteole & lightgbm\_4\_7\_0 & 0.7812 & 0.7854 & 0.7854 & 0.9222 & 0.9250 & 3.3747 & 1.817 & 185.07 \\
real:smarteole & catboost\_1\_2\_10 & 0.8009 & 0.8000 & 0.8000 & 0.9139 & 0.9222 & 3.2744 & 0.625 & 137.91 \\
real:smarteole & sklearn\_hist\_gbdt & 0.7918 & 0.7943 & 0.7943 & 0.9250 & 0.9333 & 3.3526 & 1.247 & 189.57 \\
real:smarteole & patchtst\_style [STYLE-APPROX] & 0.8373 & 0.8390 & 0.8386 & 0.8500 & 0.9167 & 3.5290 & 0.003 & 71.93 \\
real:smarteole & anomaly\_transformer\_style [STYLE-APPROX] & 0.8373 & 0.8390 & 0.8386 & 0.8500 & 0.9167 & 3.5290 & 0.003 & 71.87 \\
real:smarteole & mamba\_ssm\_style [STYLE-APPROX] & 0.8318 & 0.8390 & 0.8331 & 0.8528 & 0.9139 & 3.5420 & 0.041 & 72.19 \\
real:smarteole & saits\_bert\_imputer [STYLE-APPROX] & 0.8373 & 0.8390 & 0.8386 & 0.8500 & 0.9167 & 3.5290 & 0.003 & 72.13 \\
real:kelmarsh & star\_core\_icso & 0.0571 & 0.4370 & 0.3174 & 0.8528 & 0.9056 & 0.2854 & 0.485 & 83.25 \\
real:kelmarsh & star\_core\_icso\_matched & 0.0502 & 0.4311 & 0.3092 & 0.8583 & 0.9056 & 0.2752 & 1.155 & 82.45 \\
real:kelmarsh & xgboost\_3\_4\_1 & 0.0097 & 0.0096 & 0.0109 & 0.9611 & 0.9722 & 0.0535 & 0.510 & 189.44 \\
real:kelmarsh & lightgbm\_4\_7\_0 & 0.0096 & 0.0095 & 0.0121 & 0.9500 & 0.9667 & 0.0332 & 1.218 & 190.87 \\
real:kelmarsh & catboost\_1\_2\_10 & 0.0127 & 0.0140 & 0.0160 & 0.9889 & 0.9750 & 0.0651 & 0.603 & 145.15 \\
real:kelmarsh & sklearn\_hist\_gbdt & 0.0095 & 0.0095 & 0.0131 & 0.9472 & 0.9611 & 0.0402 & 0.845 & 194.76 \\
real:kelmarsh & patchtst\_style [STYLE-APPROX] & 0.2830 & 0.2845 & 0.0787 & 0.7472 & 0.8500 & 0.9062 & 0.003 & 81.08 \\
real:kelmarsh & anomaly\_transformer\_style [STYLE-APPROX] & 0.2830 & 0.2845 & 0.0787 & 0.7472 & 0.8500 & 0.9062 & 0.003 & 81.13 \\
real:kelmarsh & mamba\_ssm\_style [STYLE-APPROX] & 0.2815 & 0.2845 & 0.0761 & 0.7333 & 0.8389 & 0.8666 & 0.021 & 83.22 \\
real:kelmarsh & saits\_bert\_imputer [STYLE-APPROX] & 0.2830 & 0.2845 & 0.0787 & 0.7472 & 0.8500 & 0.9062 & 0.003 & 81.20 \\
real:penmanshiel & star\_core\_icso & 0.5558 & 1.1323 & 1.2970 & 0.9611 & 0.9528 & 2.6473 & 0.465 & 84.14 \\
real:penmanshiel & star\_core\_icso\_matched & 0.6320 & 1.1995 & 1.3419 & 0.8750 & 0.9500 & 2.8632 & 1.146 & 84.00 \\
real:penmanshiel & xgboost\_3\_4\_1 & 0.6413 & 0.9973 & 0.9973 & 0.8639 & 0.9583 & 2.7441 & 0.587 & 191.31 \\
real:penmanshiel & lightgbm\_4\_7\_0 & 0.5905 & 1.0058 & 1.0058 & 0.9056 & 0.9583 & 2.6941 & 1.075 & 192.68 \\
real:penmanshiel & catboost\_1\_2\_10 & 0.5542 & 0.6347 & 0.6347 & 0.9111 & 0.9583 & 2.5117 & 0.611 & 146.25 \\
real:penmanshiel & sklearn\_hist\_gbdt & 0.5988 & 1.0240 & 1.0240 & 0.9083 & 0.9583 & 2.6908 & 0.759 & 196.81 \\
real:penmanshiel & patchtst\_style [STYLE-APPROX] & 0.5373 & 1.0948 & 1.0858 & 0.9583 & 0.9528 & 2.3199 & 0.003 & 81.86 \\
real:penmanshiel & anomaly\_transformer\_style [STYLE-APPROX] & 0.5373 & 1.0948 & 1.0858 & 0.9583 & 0.9528 & 2.3199 & 0.003 & 81.77 \\
real:penmanshiel & mamba\_ssm\_style [STYLE-APPROX] & 0.5370 & 1.0939 & 1.0671 & 0.9417 & 0.9528 & 2.3113 & 0.022 & 82.24 \\
real:penmanshiel & saits\_bert\_imputer [STYLE-APPROX] & 0.5373 & 1.0948 & 1.0858 & 0.9583 & 0.9528 & 2.3199 & 0.006 & 82.16 \\
real:edp & star\_core\_icso & 0.8601 & 0.8666 & 0.8813 & 1.0000 & 0.9750 & 3.6501 & 0.447 & 80.82 \\
real:edp & star\_core\_icso\_matched & 0.8535 & 0.8635 & 0.8726 & 0.9972 & 0.9694 & 3.8345 & 1.126 & 85.29 \\
real:edp & xgboost\_3\_4\_1 & 0.8303 & 0.8303 & 0.8290 & 1.0000 & 0.9778 & 3.9980 & 0.511 & 190.81 \\
real:edp & lightgbm\_4\_7\_0 & 0.8508 & 0.8508 & 0.8510 & 1.0000 & 0.9778 & 3.8759 & 1.096 & 193.65 \\
real:edp & catboost\_1\_2\_10 & 0.8601 & 0.8601 & 0.8496 & 1.0000 & 0.9750 & 3.5978 & 0.625 & 147.14 \\
real:edp & sklearn\_hist\_gbdt & 0.8449 & 0.8449 & 0.8450 & 1.0000 & 0.9750 & 3.9002 & 1.474 & 200.55 \\
real:edp & patchtst\_style [STYLE-APPROX] & 0.9089 & 0.9089 & 0.9240 & 1.0000 & 0.9639 & 3.5890 & 0.005 & 81.12 \\
real:edp & anomaly\_transformer\_style [STYLE-APPROX] & 0.9089 & 0.9089 & 0.9240 & 1.0000 & 0.9639 & 3.5890 & 0.003 & 83.25 \\
real:edp & mamba\_ssm\_style [STYLE-APPROX] & 0.9073 & 0.9089 & 0.9222 & 1.0000 & 0.9639 & 3.5715 & 0.021 & 78.70 \\
real:edp & saits\_bert\_imputer [STYLE-APPROX] & 0.9089 & 0.9089 & 0.9240 & 1.0000 & 0.9639 & 3.5890 & 0.005 & 81.23 \\
real:red\_basis\_2026 & star\_core\_icso & 0.1405 & 0.4725 & 0.1931 & 0.3972 & 0.6139 & 0.2815 & 0.490 & 74.23 \\
real:red\_basis\_2026 & star\_core\_icso\_matched & 0.1402 & 0.4723 & 0.1927 & 0.3500 & 0.6111 & 0.2796 & 1.159 & 80.85 \\
real:red\_basis\_2026 & xgboost\_3\_4\_1 & 0.8290 & 0.8290 & 0.8284 & 0.6667 & 0.6667 & 3.6029 & 0.514 & 177.59 \\
real:red\_basis\_2026 & lightgbm\_4\_7\_0 & 0.8077 & 0.8077 & 0.8084 & 0.6667 & 0.6667 & 3.6017 & 1.079 & 178.44 \\
real:red\_basis\_2026 & catboost\_1\_2\_10 & 1.0138 & 1.0138 & 0.9853 & 0.6667 & 0.6667 & 3.7697 & 0.582 & 133.43 \\
real:red\_basis\_2026 & sklearn\_hist\_gbdt & 0.8126 & 0.8126 & 0.8134 & 0.6667 & 0.6667 & 3.6008 & 0.795 & 184.56 \\
real:red\_basis\_2026 & patchtst\_style [STYLE-APPROX] & 0.0001 & 0.0001 & 0.0001 & 0.3667 & 0.4056 & 0.0001 & 0.003 & 72.98 \\
real:red\_basis\_2026 & anomaly\_transformer\_style [STYLE-APPROX] & 0.0001 & 0.0001 & 0.0001 & 0.3667 & 0.4056 & 0.0001 & 0.002 & 72.57 \\
real:red\_basis\_2026 & mamba\_ssm\_style [STYLE-APPROX] & 0.4458 & 0.0004 & 0.4458 & 0.3500 & 0.3889 & 1.0011 & 0.021 & 79.02 \\
real:red\_basis\_2026 & saits\_bert\_imputer [STYLE-APPROX] & 0.0001 & 0.0001 & 0.0001 & 0.3667 & 0.4056 & 0.0001 & 0.002 & 80.83 \\
synthetic\_seed42 & star\_core\_icso & 0.1366 & 0.5813 & 0.6681 & 0.9286 & 0.9448 & 0.6725 & 0.655 & 32.04 \\
synthetic\_seed42 & star\_core\_icso\_matched & 0.1422 & 0.5852 & 0.6713 & 0.9318 & 0.9448 & 0.6828 & 1.001 & 32.01 \\
synthetic\_seed42 & xgboost\_3\_4\_1 & 0.1822 & 0.5428 & 0.5428 & 0.9383 & 0.9513 & 1.0425 & 0.480 & 143.60 \\
synthetic\_seed42 & lightgbm\_4\_7\_0 & 0.1898 & 0.4827 & 0.4827 & 0.9643 & 0.9513 & 1.2673 & 1.601 & 145.06 \\
synthetic\_seed42 & catboost\_1\_2\_10 & 0.2052 & 0.4956 & 0.4956 & 0.9513 & 0.9513 & 1.1237 & 0.582 & 117.26 \\
synthetic\_seed42 & sklearn\_hist\_gbdt & 0.1882 & 0.4878 & 0.4878 & 0.9513 & 0.9513 & 1.2557 & 0.735 & 149.70 \\
synthetic\_seed42 & patchtst\_style [STYLE-APPROX] & 0.1418 & 0.9292 & 0.6778 & 0.9416 & 0.9448 & 0.7214 & 0.003 & 29.39 \\
synthetic\_seed42 & anomaly\_transformer\_style [STYLE-APPROX] & 0.1418 & 0.9292 & 0.6778 & 0.9416 & 0.9448 & 0.7214 & 0.002 & 29.47 \\
synthetic\_seed42 & mamba\_ssm\_style [STYLE-APPROX] & 0.2401 & 0.9291 & 0.7146 & 0.9091 & 0.9481 & 1.3422 & 0.022 & 29.45 \\
synthetic\_seed42 & saits\_bert\_imputer [STYLE-APPROX] & 0.1418 & 0.9292 & 0.6778 & 0.9416 & 0.9448 & 0.7214 & 0.003 & 29.41 \\
\bottomrule
\end{tabular}
\end{table}
% NOT_INSTALLED: ngboost, torch, PatchTST (official PyTorch), Anomaly Transformer (official PyTorch), SAITS / pypots (official PyTorch), Mamba-2 / mamba-ssm (official CUDA/PyTorch)
```
