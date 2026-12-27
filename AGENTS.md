# 🏥 Korean–US EHR Clinical AI Validation — AGENTS.md

이 문서는 `ehr-serialization-benchmark/` 프로젝트의 **작업 지침서**입니다. Antigravity, Claude Code, ChatGPT/Codex 등 AI 에이전트는 작업 시작 전 본 문서를 읽고 아래 폴더 구조·중복 방지·갱신 규칙을 준수합니다. (`CLAUDE.md`는 이 파일과 동일한 내용으로 동기화합니다.)

---

## 1. 프로젝트 개요 (What is this folder?)

* **연구 목적:** 해외(미국)와 국내(한국) 정형 EHR의 공통 22개 임상 변수(인구통계 4 + 혈액검사 18)를 **2×2 텍스트 직렬화(`EN` vs `KO-EN` × `Raw 수치` vs `공식 참고치 LNH 태그`)** 및 **비교 직렬화(`GenHPF` 자릿수 분리)**로 변환한 뒤, 5개 임상 BERT 계열 언어모델의 예측 성능·캘리브레이션·언어/참고치/직렬화 효과를 공정 비교 검증합니다.
* **코호트 & 태스크 (4개 CSV, 5-Fold CV — 독립 테스트셋 없음, 전 결과 5-Fold OOF 검증 기준):**
  * **미국 ICU (`PhysioNet Challenge 2012`):** `p12_mortality.csv` ($n=8,000$, 양성 14.03%), `p12_aki.csv` ($n=7,648$, 양성 13.56%; 0–24h 입력 → 24–48h KDIGO AKI)
  * **한국 수술 코호트 (`SNUH VitalDB`):** `vitaldb_mortality.csv` ($n=6,318$, 양성 0.82%), `vitaldb_aki.csv` ($n=4,224$, 양성 6.79%; `dt <= opend` 입력 → 술후 KDIGO AKI, `subject_id` 그룹 분할)
* **5개 대상 모델 (`model_key` 표준명):**
  1. `bi_biobert` — `silber2258/bi-BioBERT` (120.6M, 한·영 이중언어)
  2. `bi_km_bert` — `silber2258/bi-KM-BERT` (120.6M, 한·영 이중언어)
  3. `bio_clinicalbert` — `emilyalsentzer/Bio_ClinicalBERT` (110M, 영문 임상)
  4. `core_outcome` — `bvanaken/CORe-clinical-outcome-biobert-v1` (110M, 영문 임상 결과 특화)
  5. `gatortron_base` — `UFNLP/gatortron-base` (345M, 영문 Megatron-BERT 임상)

---

## 2. 표준 디렉토리 구조 (9대 폴더 + 루트 핵심 문서 5종)

> **⚠️ 폴더 정리 핵심 규칙:** 루트(`ehr-serialization-benchmark/`)에 새로운 임의 폴더(`figures/`, `outputs/`, `코랩 코드/`, `result_*` 등)나 문서·엑셀·압축파일(`.docx`, `.pptx`, `.xlsx`, `.zip`)을 새로 만들지 말고, 반드시 아래 표준 폴더 중 해당하는 위치에 저장합니다.

```text
ehr-serialization-benchmark/
├── AGENTS.md                        # ★ 프로젝트 작업 규칙 (CLAUDE.md와 100% 동기화)
├── CLAUDE.md                        # ★ AGENTS.md 동기화 사본
├── DATASET_ANALYSIS.md              # 코호트·22개 변수·토큰 정밀 대조표
├── CLINICAL_REFERENCE_RANGES.md     # 공적 임상 참고치 원전 (US ABIM / KR SNUH·KSLM·KDCA)
├── RESULTS_INTERPRETATION.md        # 2×2 + GenHPF 검증 결과 종합 해석 및 원인 분석 보고서
├── data/                            # [로컬 전용·저장소 미포함] 원본 데이터 (physionet2012/, vitaldb/)
├── kaggle_dataset/                  # [로컬 전용·저장소 미포함] 최종 2×2 직렬화 CSV 4종 + 참고치 원전
├── genhpf_dataset/                  # [로컬 전용·저장소 미포함] GenHPF 직렬화 CSV 4종 + 변환 요약 JSON
├── scripts/                         # 데이터셋·노트북·지표 CSV·시각화 생성 Python 스크립트
├── notebooks/                       # Colab/로컬 학습·시각화 노트북 (ipynb/ 포함; kaggle/, legacy_colab/는 저장소 미포함)
├── results/                         # 모델별 5-Fold OOF 결과 + PROGRESS.md + CHECKPOINTS.json + 통합 CSV (_archives/는 저장소 미포함)
├── figure/                          # 전체 시각화 통합 허브 + INDEX.md
├── docs/                            # 보고서(reports/), 결측률 분석(missingness_20261207/), 발표자료(presentation.pdf)
└── paper/                           # [로컬 전용·저장소 미포함] 참고 논문 PDF 12편
```

| 경로 | 저장 내용 및 역할 | 수정/접근 주의사항 |
|---|---|---|
| `data/` | 원본 데이터 (`physionet2012/`, `vitaldb/`) — 저장소 미포함 | **절대 삭제·덮어쓰기 금지 (Read-only)** |
| `kaggle_dataset/` | 최종 2×2 33컬럼 CSV 4종 + 공적 참고치 문서(`CLINICAL_REFERENCE_RANGES.md`, `.json`, `dataset_summary.json`) — 저장소 미포함 | Kaggle/Colab 업로드용 **단일 진실 공급원** — 절대 수정 금지 |
| `genhpf_dataset/` | GenHPF `text_genhpf` 컬럼 포함 CSV 4종 + `genhpf_conversion_summary.json` — 저장소 미포함 | GenHPF 학습용 **단일 진실 공급원** — 절대 수정 금지 |
| `scripts/` | `build_kaggle_datasets.py`, `build_kaggle_notebooks.py`, `export_test_metrics_csv.py`, `plot_genhpf_fold_auroc.py`, `plot_by_model_tracks.py`, `merge_physionet2012.py`, `build_design_docx.py` | 신규 생성·수정 시 독립 검증 필수 (`__pycache__` 방치 금지) |
| `notebooks/` | `ipynb/`(Colab/로컬 학습 5종), `feature_ablation.ipynb`, `paired_bootstrap_oof.ipynb`, `validation_auroc_visualization.ipynb` (`kaggle/`, `legacy_colab/`는 저장소 미포함) | 노트북 안에 그림 폴더를 두지 말고 모든 플롯은 `figure/`로 출력 |
| **`results/`** | **모델별 5-Fold 결과(`results/<model_key>/`)**, **[PROGRESS.md](results/PROGRESS.md)**, **[CHECKPOINTS.json](results/CHECKPOINTS.json)**, 통합 CSV 4종 (`_archives/` 원본 ZIP 26개는 저장소 미포함) | 새 학습 결과 반영 시 반드시 `PROGRESS.md`·`CHECKPOINTS.json`·통합 CSV 갱신 |
| **`figure/`** | **전체 시각화 통합 허브** + **[INDEX.md](figure/INDEX.md)** (`summary/`, `by_model/`, `by_track/`, `architecture/`, `eda/`, `results_5fold_20261206/`) | 새 그림 생성 시 용도별 하위 폴더에 저장하고 `figure/INDEX.md` 갱신 (`figures/` 별도 생성 금지) |
| `docs/` | `reports/`(보고서 `.md`), `missingness_20261207/`(결측률 해석 `.md`·막대그래프), `presentation.pdf`(익명화 발표자료 34장) | 문서·발표자료·보조 분석 산출물은 루트가 아닌 `docs/`에 정리 |
| `paper/` | 참고 논문 PDF 12편 (`BioBERT`, `KM-BERT`, `bi-BERT`, `ClinicalBERT`, `CORe`, `GatorTron`, `GenHPF`, `BioClinical ModernBERT`, `k-mimic` 등) — 저장소 미포함 | 문헌 PDF만 보관 (발표자료 `.pptx`나 `*(1).pdf` 중복본 저장 금지) |

---

## 3. `results/` 학습 결과 정리 표준 규칙 (CRITICAL)

### 3-1. 표준 디렉토리 레이아웃
모든 모델의 학습 산출물은 반드시 아래 표준 `model_key` 폴더 아래에 정리합니다.

```text
results/
├── PROGRESS.md                             # ★ 필수 48개(240 fold) + GenHPF 20개(100 fold) 정량 비교표 (항상 최신 유지)
├── CHECKPOINTS.json                        # ★ .pt 매칭 fold(278개) + 원본 ZIP SHA-256 매니페스트
├── master_experiment_metrics.csv           # 기존 2×2 트랙 통합 실험 지표·Confusion Matrix (56행)
├── master_fold_metrics.csv                 # 기존 2×2 트랙 Fold별 상세 지표 (278행)
├── master_experiment_metrics_genhpf.csv    # GenHPF 비교 트랙 통합 실험 지표 (20행)
├── master_fold_metrics_genhpf.csv          # GenHPF 비교 트랙 Fold별 상세 지표 (100행)
├── _archives/                              # 원본 ZIP 영구 보관소 (2×2 가중치 포함 21개 + GenHPF OOF 5개 = 26개)
├── bi_biobert/                             # silber2258/bi-BioBERT
├── bi_km_bert/                             # silber2258/bi-KM-BERT
├── bio_clinicalbert/                       # emilyalsentzer/Bio_ClinicalBERT
├── core_outcome/                           # bvanaken/CORe-clinical-outcome-biobert-v1
└── gatortron_base/                         # UFNLP/gatortron-base
```

### 3-2. 모델별 트랙 범위 및 완료 현황
1. **필수 2×2 트랙 (48개 실험, 240/240 fold 완료 · `.pt` 가중치 보존):**
   * 해외 영문 3모델(`bio_clinicalbert`, `core_outcome`, `gatortron_base`): 모델당 8개 (`p12_*__EN_{RAW,LNH}`, `vitaldb_*__EN_{RAW,LNH}`)
   * 이중언어 2모델(`bi_biobert`, `bi_km_bert`): 모델당 12개 (위 8개 + `vitaldb_*__KO_EN_{RAW,LNH}`)
   * *(참고: 영문 모델의 `KO_EN_*` 참고 실험 8개 중 38 fold는 `master_experiment_metrics.csv`에 `is_required=False`로 별도 집계)*
2. **GenHPF 비교 트랙 (20개 실험, 100/100 fold 완료 · OOF 전용, `.pt` 미포함):**
   * 5개 모델 × 4개 데이터셋(`p12_mortality`, `p12_aki`, `vitaldb_mortality`, `vitaldb_aki`) × `__GENHPF`
   * 필수 240 fold 집계와 혼동하지 않도록 별도 표 및 `master_*_genhpf.csv`로 분리 관리

각 모델 폴더 내부의 표준 산출물:
1. `<dataset>__<TRACK>/oof_fold{0..4}.csv` & `meta_fold{0..4}.json` — Fold별 예측 로짓/확률 및 에폭 로그 (완료 판정 기준 파일)
2. `oof_<model_key>_<dataset>__<TRACK>.csv` — 통합 OOF 예측값(`y_true`, `y_logit`, `y_prob`, `y_prob_platt`, `icu_flag`, `fold`)
3. `metrics_<model_key>_<dataset>__<TRACK>.json` — AUROC, AUPRC, Brier, ECE(Raw/Platt), 95% Bootstrap CI, ICU 서브그룹 지표, UNK%
4. `results_summary_<model_key>[_GENHPF].csv` & `roc_pr_curves_<model_key>[_GENHPF].png` — 모델 단위 요약 CSV 및 ROC/PR 곡선

### 3-3. 새 학습 결과 반영 체크리스트
1. 다운로드한 원본 ZIP을 `results/_archives/`에 복사하고 SHA-256 일치 확인 (이미 동일 해시 ZIP이 있으면 중복 저장 금지).
2. `results/<model_key>/`에 기존 완료 Fold를 덮어쓰지 않고 표준 구조로 배치 (부분 실행의 최상위 `results_summary_*.csv` 대신 `<dataset>__<TRACK>/meta_fold{k}.json`·`oof_fold{k}.csv` 기준으로 판정).
3. `scripts/export_test_metrics_csv.py`(기본 또는 `--genhpf --results-dir results`)를 실행해 수치·환자 ID 무결성을 검증하고 통합 CSV 갱신.
4. **[results/PROGRESS.md](results/PROGRESS.md)**와 **[results/CHECKPOINTS.json](results/CHECKPOINTS.json)**을 즉시 업데이트.

---

## 4. `figure/` 시각화 표준 규칙

모든 그림 파일은 루트 `figure/` 아래 용도별 하위 폴더에만 저장하고 **[figure/INDEX.md](figure/INDEX.md)**를 함께 갱신합니다. (`figures/`나 `notebooks/` 아래에 별도 그림 폴더 생성 금지)

| 하위 폴더 | 저장 대상 |
|---|---|
| `figure/summary/` | 전체 모델 × 트랙 통합 요약 비교 그림 (`by_model_all_tracks_oof_barplot.*`, `GENHPF_vs_EN_RAW_EN_LNH_fold_auroc.*`) |
| `figure/by_model/` | 개별 모델별 직렬화 트랙 비교 2×2 박스플롯 (`by_model_<model_key>_fold_auroc.*`) |
| `figure/by_track/original_2x2/` | 기존 2×2 필수 트랙별 모델 비교 5-Fold 박스플롯 (12개 SVG, 기본 y축) |
| `figure/by_track/original_2x2_ylim_04_09/` | 기존 2×2 필수 트랙별 모델 비교 5-Fold 박스플롯 (12개 SVG, 통일 y축 `0.4–0.9`) |
| `figure/by_track/genhpf/` | GenHPF 트랙별 모델 비교 5-Fold 박스플롯 (4과제 × SVG/PNG) |
| `figure/by_track/ko_en_with_bioclinicalbert/` | VitalDB `KO_EN` + `BioClinicalBERT` 참고 비교 박스플롯 (4과제 × SVG/PNG) |
| `figure/architecture/` | 파이프라인·도메인 시프트·모델 아키텍처 개념도 (`fig1_*`, `fig2_*`, `fig3_*`) |
| `figure/eda/` | 피처–라벨 상관관계 등 탐색적 데이터 분석 그림 |
| `figure/results_5fold_20261206/` | 2026-12-06 발표용 5-Fold AUROC/AUPRC 요약 세트 (보존) |

---

## 5. 작업 파일 관리 및 중복 방지 수칙

여러 AI 에이전트가 같은 작업 폴더에서 병행 작업할 수 있으므로, 아래 수칙을 지켜 충돌과 파일 난립을 방지합니다.

1. **파일 생성 위치 고정 (No Root Clutter):**
   * Python 코드 → `scripts/`
   * Jupyter/Colab 노트북 → `notebooks/` (기존 참고용은 `notebooks/legacy_colab/`)
   * 시각화 이미지(`.png`, `.svg`, `.jpg`) → `figure/<category>/`
   * 보고서·엑셀(`.docx`, `.xlsx`) → `docs/reports/`, `docs/<topic>/` (발표자료는 익명화 PDF로 변환해 `docs/presentation.pdf`로 보관)
   * 참고 논문(`.pdf`) → `paper/`
2. **중복 파일 생성·방치 금지 (Zero Duplicates):**
   * 이미 압축을 푼 폴더 옆에 원본 `.zip`을 중복 보관하지 않습니다 (단, 학습 가중치·예측 원본 ZIP은 `results/_archives/`에만 1부 영구 보관).
   * `*(1).*`, `복사본`, `~$*.pptx`(Office 임시 잠금 파일), `scripts/__pycache__/`를 방치하지 않습니다.
   * 삭제 전에는 반드시 **SHA-256 해시 대조로 100% 동일 사본임을 검증**한 경우에만 삭제합니다.
3. **문서 최신화 & 동기화:**
   * `results/PROGRESS.md`, `results/CHECKPOINTS.json`, `figure/INDEX.md`, `RESULTS_INTERPRETATION.md`, `AGENTS.md`를 편집하기 전에는 항상 현재 디스크의 최신 내용을 먼저 읽고 수정합니다.
   * `AGENTS.md`를 수정하면 **같은 작업 안에서 반드시 `CLAUDE.md`도 동일 내용으로 동기화**합니다.
4. **절대 경로 하드코딩 금지:**
   * PC마다 마운트 경로가 다르므로, 모든 스크립트·노트북·문서 링크는 `Path(__file__).resolve().parents[1]` 또는 프로젝트 상대 경로를 사용합니다.

---

## 6. 핵심 불변 규칙 (Guardrails)

1. **데이터 무결성:** (로컬 보관본의) `data/`, `kaggle_dataset/`, `genhpf_dataset/` 원본 파일과 `results/_archives/`의 검증된 가중치 ZIP을 절대 임의로 삭제·변조하지 않습니다.
2. **누수 방지:** `p12_aki`는 0–24h 입력만 사용, `vitaldb_*`는 `dt <= opend` 입력 + `subject_id` 그룹 분할 유지, `icu_flag`는 텍스트에 넣지 않고 서브그룹 평가에만 사용합니다.
3. **토크나이저·참고치 고정:** 모든 모델 `max_length=256` 명시(`silber2258/bi-*`의 `model_max_length=1e30` 우회), 공적 참고치(미국 ABIM / 한국 SNUH Lab·KSLM·KDCA) 임의 변경 금지.
4. **코드 검증 필수:** `scripts/`의 Python 코드를 생성·수정할 때는 완료 전 독립 검증 서브에이전트(`python-code-verifier`)를 거쳐 사용자 의도 충족과 기술적 무결성을 확인합니다.
