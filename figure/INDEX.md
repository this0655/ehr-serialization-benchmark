# 한·미 EHR 검증 연구 시각화 카탈로그 (`figure/`)

2026-12-13 · `ehr-serialization-benchmark/figure/` 아래의 **기존 시각화 66개 파일과 통계 표시판 74개 파일**을 비교 축과 용도에 따라 표준 구조로 통합 정리한 안내서입니다(기존 `figures/` 3종과 `notebooks/figure(0.4-0.9)/` 12종 포함). 모든 성능 그래프는 `results/`의 **5-Fold 교차검증 홀드아웃(Validation / OOF)** 예측을 기반으로 하며, 수치 원천은 [results/PROGRESS.md](../results/PROGRESS.md)와 일치합니다.

---

## 디렉토리 구조

```text
figure/
├── INDEX.md                               # ★ 본 시각화 구조·목록 안내서
├── summary/                               # 전체 모델 × 직렬화 트랙 한눈에 비교 (4개: 2종 × SVG/PNG)
├── by_model/                              # 모델별 직렬화 트랙 비교 원본 10개
│   └── paired_bootstrap/                  # 모델별 5종 × SVG/PNG, Holm 보정 p값
├── by_track/                              # 트랙별 모델 비교 5-Fold 박스플롯 원본 40개
│   ├── original_2x2/                      #   ├─ 기존 2×2 필수 트랙 (12개 SVG, 기본 y축 0.7–0.9 / 0.4–0.9)
│   ├── original_2x2_ylim_04_09/           #   ├─ 기존 2×2 필수 트랙 통일 y축 버전 (12개 SVG, 전 패널 0.4–0.9)
│   ├── genhpf/                            #   ├─ GenHPF 직렬화 트랙 (8개: 4과제 × SVG/PNG)
│   ├── ko_en_with_bioclinicalbert/        # VitalDB KO_EN + BioClinicalBERT 참고 비교 원본 8개
│   └── paired_bootstrap/                  # 위 4개 폴더별 통계 표시판 32종 × SVG/PNG
├── architecture/                          # 파이프라인·도메인 시프트·모델 구조 개념도 (3개 PNG)
├── eda/                                   # 데이터·피처 탐색적 분석 및 RAW vs LNH 상관 시각화 (2개: JPG/PNG)
└── results_5fold_20261206/                # 2026-12-06 발표용 5-Fold AUROC/AUPRC 요약 세트 (7개 PNG)
```

*(참고: 결측률 막대그래프 4종은 결측률 분석 보고서·엑셀과 함께 [docs/missingness_20261207/bar_plots/](../docs/missingness_20261207/bar_plots/)에 보관되어 있습니다.)*

---

## 통계 표시판 · 5-fold AUROC와 Holm 보정 p값

| 보고 싶은 비교 | 전체 폴더 | 예시 |
|---|---|---|
| 트랙 고정 · 모델 간 비교 | [트랙별 통계 그림](by_track/paired_bootstrap/) · [기본 축](by_track/paired_bootstrap/original_2x2/) · [0.4–0.9 통일 축](by_track/paired_bootstrap/original_2x2_ylim_04_09/) · [GenHPF](by_track/paired_bootstrap/genhpf/) · [BioClinicalBERT 참고 비교](by_track/paired_bootstrap/ko_en_with_bioclinicalbert/) | [VitalDB AKI · EN_LNH (PNG)](by_track/paired_bootstrap/original_2x2/VitalDB_EN_AKI_LNH_fold_auroc_holm.png) |
| 모델 고정 · 입력 트랙 간 비교 | [모델별 통계 그림](by_model/paired_bootstrap/) | [bi-BioBERT · 4개 과제 (PNG)](by_model/paired_bootstrap/by_model_bi_biobert_fold_auroc_holm.png) |

각 그림은 PNG와 SVG로 제공됩니다. 점 5개는 검증 fold별 AUROC, 빈 마름모는 5개 fold의 OOF 로짓을 합쳐 계산한 AUROC입니다. 기존 그림에 4개 fold만 반영된 경우에도 통계 표시판은 같은 완료 OOF의 5개 fold를 모두 사용합니다.

괄호는 pooled OOF AUROC 차이에 대해 Holm 보정 후 유의한 쌍을 연결합니다. 괄호의 숫자는 보정 p값이며 별표 하나, 둘, 셋은 각각 p < 0.05, p < 0.01, p < 0.001을 뜻합니다. 유의한 쌍이 없는 패널에는 유의 건수와 검정한 쌍의 수를 적었습니다. P12는 환자 단위, VitalDB는 동일 환자의 수술을 묶어 2,000회 복원추출했습니다. VitalDB 사망은 52/6,318건(0.82%)의 참고 과제입니다.

트랙별 그림은 표시된 모델 쌍의 `all_model_pairs` 결과를, 모델별 그림은 언어·참고 범위 태그·GenHPF 비교군의 결과를 사용합니다. 보정 p값은 전체 검정에서 계산한 값을 유지합니다. [모델 간 통계 CSV](../results/stats_paired_bootstrap/axis1_model_comparison.csv) · [트랙 간 통계 CSV](../results/stats_paired_bootstrap/axis2_track_comparison.csv) · [재생성 스크립트](../scripts/plot_paired_bootstrap_annotations.py)

---

## 1. 통합 요약 비교 (`summary/`)

발표나 보고서에서 **전체 모델과 직렬화 방식(원본 `EN_RAW`/`EN_LNH`/`KO_EN_*` vs. `GENHPF`)의 차이를 한 장으로 보여줄 때** 가장 먼저 사용하는 대표 그림입니다.

| 파일 | 형식 | 구성 및 핵심 내용 |
|---|---|---|
| **모델별 전체 트랙 OOF AUROC 바플롯** | [PNG](summary/by_model_all_tracks_oof_barplot.png) · [SVG](summary/by_model_all_tracks_oof_barplot.svg) | 2×2 과제 패널 · x축 5개 모델 · 각 모델의 전체 트랙(`EN_RAW`, `EN_LNH`, `KO_EN_RAW`, `KO_EN_LNH`, `GENHPF`) 5-Fold 통합 OOF AUROC + 95% Bootstrap CI |
| **원본 vs. GenHPF 5-Fold 박스플롯** | [PNG](summary/GENHPF_vs_EN_RAW_EN_LNH_fold_auroc.png) · [SVG](summary/GENHPF_vs_EN_RAW_EN_LNH_fold_auroc.svg) | 2×2 과제 패널 · x축 5개 모델 · `EN_RAW` / `EN_LNH` / `GENHPF` 3트랙의 Fold 분포 직접 대조 |

---

## 2. 모델별 트랙 비교 (`by_model/`)

각 모델 하나를 고정하고, **직렬화 전처리 방식에 따라 성능이 얼마나 달라지는지** 4개 과제(`P12 AKI`, `VitalDB AKI`, `P12 Mortality`, `VitalDB Mortality`) 2×2 패널로 모은 5-Fold 박스플롯입니다. 각 박스 상단에 Fold 평균(`μ`)과 통합 `OOF` AUROC를 함께 표기했습니다.

| 모델 | 반영 트랙 (P12 / VitalDB) | 파일 |
|---|---|---|
| **bi-BioBERT** | P12 3트랙 / VitalDB 5트랙 (`KO_EN_*` 포함) | [PNG](by_model/by_model_bi_biobert_fold_auroc.png) · [SVG](by_model/by_model_bi_biobert_fold_auroc.svg) |
| **bi-KM-BERT** | P12 3트랙 / VitalDB 5트랙 (`KO_EN_*` 포함) | [PNG](by_model/by_model_bi_km_bert_fold_auroc.png) · [SVG](by_model/by_model_bi_km_bert_fold_auroc.svg) |
| **BioClinicalBERT** | P12 3트랙 / VitalDB 3트랙 | [PNG](by_model/by_model_bio_clinicalbert_fold_auroc.png) · [SVG](by_model/by_model_bio_clinicalbert_fold_auroc.svg) |
| **CORe** | P12 3트랙 / VitalDB 3트랙 | [PNG](by_model/by_model_core_outcome_fold_auroc.png) · [SVG](by_model/by_model_core_outcome_fold_auroc.svg) |
| **GatorTron** | P12 3트랙 / VitalDB 3트랙 | [PNG](by_model/by_model_gatortron_base_fold_auroc.png) · [SVG](by_model/by_model_gatortron_base_fold_auroc.svg) |

---

## 3. 트랙별 모델 비교 (`by_track/`)

특정 코호트·과제·입력 트랙을 고정하고 **x축에 모델들을 나란히 배치한** 5-Fold Validation AUROC 박스플롯입니다.

### 3-1. 기존 2×2 필수 트랙 (`original_2x2/` 기본 y축 · `original_2x2_ylim_04_09/` 통일 `0.4–0.9` y축)

| 코호트·언어 | 과제 | `RAW` (기본 / 통일축) | `LNH` (기본 / 통일축) |
|---|---|---|---|
| **P12 (`EN`)** · 5모델 | AKI | [기본](by_track/original_2x2/P12_EN_AKI_RAW_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/P12_EN_AKI_RAW_fold_auroc.svg) | [기본](by_track/original_2x2/P12_EN_AKI_LNH_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/P12_EN_AKI_LNH_fold_auroc.svg) |
| **P12 (`EN`)** · 5모델 | Mortality | [기본](by_track/original_2x2/P12_EN_Mortality_RAW_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/P12_EN_Mortality_RAW_fold_auroc.svg) | [기본](by_track/original_2x2/P12_EN_Mortality_LNH_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/P12_EN_Mortality_LNH_fold_auroc.svg) |
| **VitalDB (`EN`)** · 5모델 | AKI | [기본](by_track/original_2x2/VitalDB_EN_AKI_RAW_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/VitalDB_EN_AKI_RAW_fold_auroc.svg) | [기본](by_track/original_2x2/VitalDB_EN_AKI_LNH_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/VitalDB_EN_AKI_LNH_fold_auroc.svg) |
| **VitalDB (`EN`)** · 5모델 | Mortality | [기본](by_track/original_2x2/VitalDB_EN_Mortality_RAW_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/VitalDB_EN_Mortality_RAW_fold_auroc.svg) | [기본](by_track/original_2x2/VitalDB_EN_Mortality_LNH_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/VitalDB_EN_Mortality_LNH_fold_auroc.svg) |
| **VitalDB (`KO_EN`)** · 이중언어 2모델 | AKI | [기본](by_track/original_2x2/VitalDB_KO_EN_AKI_RAW_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/VitalDB_KO_EN_AKI_RAW_fold_auroc.svg) | [기본](by_track/original_2x2/VitalDB_KO_EN_AKI_LNH_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/VitalDB_KO_EN_AKI_LNH_fold_auroc.svg) |
| **VitalDB (`KO_EN`)** · 이중언어 2모델 | Mortality | [기본](by_track/original_2x2/VitalDB_KO_EN_Mortality_RAW_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/VitalDB_KO_EN_Mortality_RAW_fold_auroc.svg) | [기본](by_track/original_2x2/VitalDB_KO_EN_Mortality_LNH_fold_auroc.svg) · [0.4–0.9](by_track/original_2x2_ylim_04_09/VitalDB_KO_EN_Mortality_LNH_fold_auroc.svg) |

### 3-2. GenHPF 직렬화 트랙 (`by_track/genhpf/`, 8개: SVG & PNG)

| 코호트 | 과제 | 파일 (5모델) |
|---|---|---|
| **P12 (`EN`)** | AKI | [PNG](by_track/genhpf/P12_EN_AKI_GENHPF_fold_auroc.png) · [SVG](by_track/genhpf/P12_EN_AKI_GENHPF_fold_auroc.svg) |
| **P12 (`EN`)** | Mortality | [PNG](by_track/genhpf/P12_EN_Mortality_GENHPF_fold_auroc.png) · [SVG](by_track/genhpf/P12_EN_Mortality_GENHPF_fold_auroc.svg) |
| **VitalDB (`EN`)** | AKI (`y=0.6–0.9`) | [PNG](by_track/genhpf/VitalDB_EN_AKI_GENHPF_fold_auroc.png) · [SVG](by_track/genhpf/VitalDB_EN_AKI_GENHPF_fold_auroc.svg) |
| **VitalDB (`EN`)** | Mortality (`y=0.4–0.9`) | [PNG](by_track/genhpf/VitalDB_EN_Mortality_GENHPF_fold_auroc.png) · [SVG](by_track/genhpf/VitalDB_EN_Mortality_GENHPF_fold_auroc.svg) |

### 3-3. VitalDB 한·영 혼용 + BioClinicalBERT 참고 비교 (`by_track/ko_en_with_bioclinicalbert/`, 8개)

| 과제 | `KO_EN_RAW` | `KO_EN_LNH` |
|---|---|---|
| **VitalDB AKI** | [PNG](by_track/ko_en_with_bioclinicalbert/VitalDB_KO_EN_AKI_RAW_with_BioClinicalBERT_fold_auroc.png) · [SVG](by_track/ko_en_with_bioclinicalbert/VitalDB_KO_EN_AKI_RAW_with_BioClinicalBERT_fold_auroc.svg) | [PNG](by_track/ko_en_with_bioclinicalbert/VitalDB_KO_EN_AKI_LNH_with_BioClinicalBERT_fold_auroc.png) · [SVG](by_track/ko_en_with_bioclinicalbert/VitalDB_KO_EN_AKI_LNH_with_BioClinicalBERT_fold_auroc.svg) |
| **VitalDB Mortality** | [PNG](by_track/ko_en_with_bioclinicalbert/VitalDB_KO_EN_Mortality_RAW_with_BioClinicalBERT_fold_auroc.png) · [SVG](by_track/ko_en_with_bioclinicalbert/VitalDB_KO_EN_Mortality_RAW_with_BioClinicalBERT_fold_auroc.svg) | [PNG](by_track/ko_en_with_bioclinicalbert/VitalDB_KO_EN_Mortality_LNH_with_BioClinicalBERT_fold_auroc.png) · [SVG](by_track/ko_en_with_bioclinicalbert/VitalDB_KO_EN_Mortality_LNH_with_BioClinicalBERT_fold_auroc.svg) |

---

## 4. 개념도·데이터 분석 및 발표용 요약 세트 (`architecture/`, `eda/`, `results_5fold_20261206/`)

| 폴더 | 파일 | 설명 |
|---|---|---|
| `architecture/` | [fig1_pipeline_overview.png](architecture/fig1_pipeline_overview.png) · [fig2_domain_shift.png](architecture/fig2_domain_shift.png) · [fig3_model_architectures.png](architecture/fig3_model_architectures.png) | 연구 파이프라인, 한·미 도메인 시프트, 5개 모델 아키텍처 개념도 |
| `eda/` | [feature_label_correlation_bar.jpg](eda/feature_label_correlation_bar.jpg) | 4개 데이터셋 공통 22개 피처와 라벨 간 상관계수(Pearson $r$) 비교 막대그래프 |
| `eda/` | [raw_vs_lnh_blood_lab_correlation.png](eda/raw_vs_lnh_blood_lab_correlation.png) | VitalDB AKI·Mortality에서 `RAW` vs `LNH` 태그 부착 전후 기본 혈액검사 12종 예측확률(`y_prob`) 상관계수 변화 2×2 비교 |
| `results_5fold_20261206/` | [01_mortality.png](results_5fold_20261206/01_mortality.png) · [02_aki.png](results_5fold_20261206/02_aki.png) · [03_language.png](results_5fold_20261206/03_language.png) · [04_oof.png](results_5fold_20261206/04_oof.png) | 2026-12-06 기준 기존 2×2 트랙 5-Fold AUROC 발표용 요약 세트 |
| `results_5fold_20261206/` | [05_mortality_auprc.png](results_5fold_20261206/05_mortality_auprc.png) · [06_aki_auprc.png](results_5fold_20261206/06_aki_auprc.png) · [07_language_auprc.png](results_5fold_20261206/07_language_auprc.png) | 2026-12-06 기준 기존 2×2 트랙 5-Fold AUPRC 발표용 요약 세트 |

---

## 5. 생성 스크립트 및 재생성 방법

| 대상 | 생성 스크립트 / 노트북 |
|---|---|
| `by_track/original_2x2/` | [notebooks/validation_auroc_visualization.ipynb](../notebooks/validation_auroc_visualization.ipynb) |
| `by_track/genhpf/` · `summary/GENHPF_vs_EN_RAW_EN_LNH_*` | [scripts/plot_genhpf_fold_auroc.py](../scripts/plot_genhpf_fold_auroc.py) (`--figure-dir` 지정 가능) |
| `by_model/` · `summary/by_model_all_tracks_oof_barplot.*` | [scripts/plot_by_model_tracks.py](../scripts/plot_by_model_tracks.py) (`--figure-dir` 지정 가능) |
| 모델별 ROC/PR 곡선 | `results/<model_key>/roc_pr_curves_<model_key>[_GENHPF].png` (학습 노트북 자동 생성) |
