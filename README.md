# Korean–US EHR Clinical BERT Serialization Benchmark

미국(PhysioNet Challenge 2012)과 한국(VitalDB) 정형 EHR의 공통 22개 임상 변수(인구통계 4 + 혈액·가스검사 18)를 **텍스트 직렬화(text serialization)**하여, 5개 임상 BERT 계열 언어모델의 예측 성능 차이를 비교 검증한 프로젝트입니다.

> *AI-Based Biomedical Natural Language Processing* 수업 프로젝트로 수행했습니다.

- **코호트·태스크 (4종)**: PhysioNet 2012(P12) 사망·AKI, VitalDB 사망·AKI — 5-Fold 교차검증 OOF 평가
- **직렬화 트랙**: 언어(`EN` vs `KO-EN`) × 수치 표현(`RAW` 수치 vs 공식 임상 참고치 `LNH` 태그) 2×2 + 비교 트랙 `GENHPF`(자릿수 분리)
- **모델 (5종)**: `bi-BioBERT`, `bi-KM-BERT`(한·영 이중언어) / `Bio_ClinicalBERT`, `CORe`, `GatorTron-base`(영문 임상)
- **평가**: 환자·수술 단위 5-Fold 통합 OOF AUROC·AUPRC(AP), Brier, ECE(Raw/Platt), 95% Bootstrap CI, 2,000회 paired bootstrap + Holm 보정

---

## 📁 폴더 구조

```text
ehr-serialization-benchmark/
├── README.md
├── AGENTS.md                         # 작업 지침서 (CLAUDE.md와 동일 내용)
├── CLAUDE.md
├── DATASET_ANALYSIS.md               # 코호트·공통 22개 변수·전처리 규칙 분석
├── CLINICAL_REFERENCE_RANGES.md      # 공적 성인 임상 참고치 기준서 (ABIM / SNUH·KSLM·KDCA)
├── RESULTS_INTERPRETATION.md         # 2×2 + GenHPF 검증 결과 종합 해석
├── docs/
│   ├── missingness_20261207/         # 결측률·변수-라벨 상관 해석 (.md + bar_plots/)
│   ├── reports/                      # 보강 분석 보고서 (.md)
│   └── presentation.pdf              # 익명화된 발표자료 (PDF 34장)
├── figure/                           # 전체 시각화 통합 허브 (INDEX.md 포함)
│   ├── summary/  by_model/  by_track/  architecture/  eda/  results_5fold_20261206/
├── notebooks/                        # 학습·분석 노트북 (ipynb/ 모델 5종 + 분석 3종)
│   └── ipynb/                        # 모델별 5-Fold 학습 노트북 5종
├── results/
│   ├── PROGRESS.md                   # 전체 실험·Fold별 성능 상세표
│   ├── CHECKPOINTS.json              # 가중치 ZIP·체크포인트·OOF 해시 매니페스트
│   ├── master_experiment_metrics.csv      # 2×2 트랙 통합 실험 지표 (56행)
│   ├── master_fold_metrics.csv            # 2×2 트랙 Fold별 상세 지표 (278행)
│   ├── master_experiment_metrics_genhpf.csv
│   ├── master_fold_metrics_genhpf.csv
│   ├── stats_paired_bootstrap/       # paired bootstrap · Holm 보정 통계 (CSV + summary_report.md)
│   └── <model_key>/                  # 모델별 OOF 예측 CSV · 지표 JSON · 요약 CSV · ROC/PR 곡선
└── scripts/                          # 데이터셋 구축·지표 집계·시각화 Python 스크립트
```

> **저장소 미포함 안내**: 원본 데이터(`data/`, `kaggle_dataset/`, `genhpf_dataset/`), 모델 가중치 ZIP(`results/_archives/`), 참고 논문 PDF(`paper/`), `notebooks/kaggle/`, `notebooks/legacy_colab/`, 발표자료 원본 `.pptx`, 보고서 `.docx`, `GUIDE.md`, `Suggestion.md` 등은 용량·라이선스 사유로 저장소에 포함하지 않았습니다(`.gitignore` 참고). 익명화된 발표자료는 `docs/presentation.pdf`로 포함했습니다. 아래의 **OOF 예측 CSV·지표 JSON·통합 CSV**와 **스크립트·노트북**은 모두 포함되어 있습니다.

---

## 📊 주요 결과

### 1. 데이터셋·태스크

| 코호트·태스크 | 입력 → 예측 | 표본 수 (양성) | 양성률 | 22개 변수 결측률 |
|---|---|---:|---:|---:|
| P12 사망 | ICU 입실 후 0–48h → 원내 사망 | 8,000 (1,122) | 14.03% | 21.61% |
| P12 AKI | ICU 입실 후 0–24h → 24–48h KDIGO AKI | 7,648 (1,037) | 13.56% | 23.31% |
| VitalDB 사망 | 수술 종료까지(`dt ≤ opend`) → 원내 사망 | 6,318 (52) | 0.82% | 16.58% |
| VitalDB AKI | 수술 종료까지 → 수술 후 KDIGO AKI | 4,224 (287) | 6.79% | 9.82% |

- 공통 22개 변수: 인구통계/신체 4개(age, sex, height, weight) + 혈액·가스검사 18개(alb, alt, ast, bun, cr, gluc, hco3, hct, k, lac, na, pao2, pco2, ph, plt, sao2, tbil, wbc)
- VitalDB는 `subject_id` 그룹 분할(같은 환자의 반복 수술을 같은 fold에 배정), P12는 환자 단위 분할입니다. 독립 테스트셋 없이 5-Fold OOF로 평가했습니다.

### 2. 5-Fold 통합 OOF AUROC — 필수 2×2 트랙 + GenHPF

| 코호트·과제 | 입력 트랙 | bi-BioBERT | bi-KM-BERT | Bio_ClinicalBERT | CORe | GatorTron |
|---|---|---:|---:|---:|---:|---:|
| P12 사망 | `EN_RAW` | 0.7727 | 0.7720 | 0.7638 | 0.7408 | 0.7837 |
| P12 사망 | `EN_LNH` | 0.7659 | 0.7676 | 0.7731 | 0.7719 | **0.7880** |
| P12 사망 | `GENHPF` | 0.7534 | 0.7569 | 0.7518 | 0.7258 | 0.7561 |
| P12 AKI | `EN_RAW` | 0.7566 | 0.7571 | 0.7660 | 0.7598 | 0.7733 |
| P12 AKI | `EN_LNH` | 0.7741 | 0.7632 | 0.7644 | 0.7658 | **0.7821** |
| P12 AKI | `GENHPF` | 0.7543 | 0.7564 | 0.7557 | 0.7543 | 0.7645 |
| VitalDB 사망 | `EN_RAW` | 0.5375 | 0.5455 | 0.4680 | 0.5287 | 0.5786 |
| VitalDB 사망 | `EN_LNH` | 0.6089 | **0.6495** | 0.5274 | 0.6155 | 0.5235 |
| VitalDB 사망 | `GENHPF` | 0.5191 | 0.4983 | 0.5580 | 0.4813 | 0.5715 |
| VitalDB AKI | `EN_RAW` | 0.7931 | 0.7830 | 0.7833 | 0.7411 | 0.7859 |
| VitalDB AKI | `EN_LNH` | 0.7783 | 0.7849 | 0.7733 | 0.7846 | **0.8154** |
| VitalDB AKI | `GENHPF` | 0.7908 | 0.7593 | 0.7471 | 0.6895 | 0.7299 |

### 3. VitalDB 한·영 혼용(`KO_EN`) 트랙 — 이중언어 모델

| 코호트·과제 | 입력 트랙 | bi-BioBERT | bi-KM-BERT |
|---|---|---:|---:|
| VitalDB 사망 | `KO_EN_RAW` | 0.5446 | 0.5449 |
| VitalDB 사망 | `KO_EN_LNH` | 0.6162 | 0.5541 |
| VitalDB AKI | `KO_EN_RAW` | 0.7959 | 0.7776 |
| VitalDB AKI | `KO_EN_LNH` | 0.7912 | 0.7945 |

### 4. 과제별 최고 성능과 핵심 관찰

| 코호트·과제 | 최고 모델 · 트랙 | OOF AUROC [95% CI] | OOF AP [95% CI] |
|---|---|---:|---:|
| P12 사망 | GatorTron · `EN_LNH` | 0.7880 [0.7742, 0.8023] | 0.3965 [0.3678, 0.4271] |
| P12 AKI | GatorTron · `EN_LNH` | 0.7821 [0.7666, 0.7967] | 0.3458 [0.3194, 0.3752] |
| VitalDB 사망 | bi-KM-BERT · `EN_LNH` | 0.6495 [0.5420, 0.7459] | 0.0242 [0.0115, 0.0494] |
| VitalDB AKI | GatorTron · `EN_LNH` | 0.8154 [0.7856, 0.8429] | 0.3824 [0.3236, 0.4465] |

- **사망은 P12가 모든 모델·트랙(EN_RAW/EN_LNH, 10쌍)에서 높고**, **AKI는 10쌍 중 9쌍에서 VitalDB가 높습니다**(예외: CORe `EN_RAW` 0.7598 vs 0.7411).
- **언어(EN vs KO_EN)보다 임상 세팅·검사 프로토콜 차이가 성능을 지배**합니다. VitalDB AKI에서 이중언어 모델의 EN vs KO_EN 차이는 0.013 이하(±0.01 수준)인 반면, Cohort·과제 간 격차는 약 0.15~0.27에 달합니다. VitalDB 사망(양성 52건)은 클래스 불균형이 커 fold 간 변동이 큽니다.
- **참고치 태그(`LNH`)는 저양성률·원수치 신호가 약한 환경에서 보완 신호**로 작용합니다(VitalDB 사망 EN_LNH에서 bi-KM-BERT 0.6495).
- **GenHPF 직렬화(자릿수 분리)는 영문 직렬화보다 대체로 낮은 성능**을 보였습니다. 통합 OOF AUROC는 `EN_RAW` 대비 20개 비교 중 19개, `EN_LNH` 대비 17개에서 낮았습니다.
- **통계적 유의성(2,000회 paired bootstrap, Holm 보정 p < 0.05)**: 가장 강한 차이는 `영문 직렬화 − GenHPF`로, P12 사망 AUROC 9/10쌍, VitalDB AKI 7/10쌍, P12 AKI 4/10쌍에서 유의했습니다. 모델 간·트랙 간 전체 비교는 [`results/stats_paired_bootstrap/summary_report.md`](results/stats_paired_bootstrap/summary_report.md)에 정리되어 있습니다.

---

## 🛠 사용 방법

### 요구 환경

- Python 3.10+ / PyTorch / HuggingFace `transformers` / `scikit-learn` / `pandas` / `numpy` / `scipy` / `matplotlib` / `tqdm`

### 노트북

- `notebooks/ipynb/ipynb_<model_key>.ipynb` — 모델별 5-Fold 학습 노트북 5종 (Colab/로컬 실행용, `DATA_DIR`에 `genhpf_dataset` CSV 폴더 지정)
- `notebooks/feature_ablation.ipynb` — 변수별 제거 ablation 재현
- `notebooks/paired_bootstrap_oof.ipynb` — paired bootstrap · Holm 보정 통계 재계산 (`results/stats_paired_bootstrap/`)
- `notebooks/validation_auroc_visualization.ipynb` — 검증 AUROC 시각화

### 스크립트

```bash
# 5-Fold OOF 지표·혼동행렬 통합 CSV 생성 (기본 / GenHPF)
python scripts/export_test_metrics_csv.py --results-dir results
python scripts/export_test_metrics_csv.py --genhpf --results-dir results

# 시각화 생성
python scripts/plot_genhpf_fold_auroc.py
python scripts/plot_by_model_tracks.py
python scripts/plot_paired_bootstrap_annotations.py

# 데이터 전처리 (원본 데이터 필요 — 저장소 미포함)
python scripts/merge_physionet2012.py
python scripts/build_kaggle_datasets.py
```

- `scripts/`에는 노트북 생성(`build_kaggle_notebooks.py`), 결측률 시각화(`plot_speech_results.py`), 발표자료/설계서 빌드(`build_speech_pptx.py`, `build_design_docx.py`) 스크립트도 함께 포함되어 있습니다.
- 노트북과 스크립트는 프로젝트 루트(`ehr-serialization-benchmark/`) 또는 `notebooks/`에서 실행하며, 상대 경로(`Path(__file__).resolve().parents[1]`)로 폴더를 찾습니다.
- `results/CHECKPOINTS.json`의 `archive` 경로(`results/_archives/...`)가 가리키는 모델 가중치 ZIP은 저장소에 포함하지 않았습니다. 가중치를 복원할 때는 원본 ZIP을 `results/_archives/`에 두고 `checkpoint_entry` 경로를 사용하세요.

---

## 📚 관련 문서

- [RESULTS_INTERPRETATION.md](RESULTS_INTERPRETATION.md) — 검증 결과 종합 해석 및 GenHPF 성능 하락 원인 분석
- [DATASET_ANALYSIS.md](DATASET_ANALYSIS.md) — 코호트·22개 변수·전처리 규칙 상세
- [CLINICAL_REFERENCE_RANGES.md](CLINICAL_REFERENCE_RANGES.md) — 공적 성인 임상 참고치 기준서
- [results/PROGRESS.md](results/PROGRESS.md) — 전체 실험·Fold별 성능 상세표
- [figure/INDEX.md](figure/INDEX.md) — 시각화 카탈로그
- [docs/missingness_20261207/missingness_correlation_performance_interpretation.md](docs/missingness_20261207/missingness_correlation_performance_interpretation.md) — 결측률·상관·성능 해석
- [docs/reports/raw_vs_lnh_blood_lab_analysis.md](docs/reports/raw_vs_lnh_blood_lab_analysis.md) — LNH 참고치 태그의 신호 증폭 기전 분석
- [docs/reports/임상 예측 성능 해석 검토와 보강 자료.md](docs/reports/임상%20예측%20성능%20해석%20검토와%20보강%20자료.md) — 임상 예측 성능 해석 검토 보고서
- [docs/presentation.pdf](docs/presentation.pdf) — 발표자료 (익명화, PDF 34장 · GitHub에서 바로 미리보기 가능)

---

## 📄 라이선스 및 데이터 출처

- 이 저장소에는 별도의 오픈소스 라이선스가 지정되어 있지 않습니다. 코드·문서·결과물을 이용할 때는 저장소 소유자에게 먼저 문의하세요.
- 원본 데이터는 저장소에 포함되어 있지 않습니다. 각 데이터의 라이선스·이용약관에 따라 원천에서 직접 받아 사용해야 합니다.
  - **PhysioNet Challenge 2012** — [PhysioNet](https://physionet.org/content/challenge-2012/) (MIMIC-II 기반)
  - **VitalDB** — [VitalDB](https://vitaldb.net/) (서울대학교병원 수술·중환자 코호트)
- 사전학습 모델은 각 HuggingFace 모델의 라이선스를 따릅니다: `silber2258/bi-BioBERT`, `silber2258/bi-KM-BERT`, `emilyalsentzer/Bio_ClinicalBERT`, `bvanaken/CORe-clinical-outcome-biobert-v1`, `UFNLP/gatortron-base`
