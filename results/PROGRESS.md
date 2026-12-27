# 한·미 EHR 검증 연구 진행표

2026-12-12 · **필수 실험 48개 모두 5-fold를 확보했습니다.** 예측 CSV·메타데이터 JSON·같은 실행의 체크포인트(`.pt`)가 짝지어진 필수 fold는 **240/240개(100%)**입니다. 남은 필수 학습은 없습니다. 추가로 **GenHPF 직렬화 비교 실험 20개(5개 모델 × 4개 과제, 100/100 fold)** 결과를 반영했습니다.

- **GenHPF 비교 실험(2026-12-12 추가)**: 5개 모델(`bi-BioBERT`, `bi-KM-BERT`, `CORe`, `Bio_ClinicalBERT`, `GatorTron`)의 `p12_mortality`, `p12_aki`, `vitaldb_mortality`, `vitaldb_aki` 5-fold OOF 결과(총 20개 실험·100 fold, `text_genhpf`, 체크포인트 `.pt` 미포함)를 각 `results/<model_key>/`에 정리하고 원본 ZIP 5개를 `results/_archives/`에 보관했습니다.
- **Bio_ClinicalBERT**의 F4를 추가했습니다. 영문 필수 8개와 한·영 혼용 참고 4개 실험 모두 F0–4를 확보했습니다.
- **CORe** 한국 AKI EN_LNH에서 새로 확보한 F3·F4의 예측은 이전 실행과 다릅니다. 새 가중치 옆에 저장된 CSV·JSON을 사용했습니다. F0–2는 기존 실행과 바이트 단위로 일치했습니다.
- 아래 점수는 환자별 검증 예측을 합친 **OOF 성능**입니다. 가중치 로드, 독립 테스트셋 추론, 모델 간 차이 검정은 이번 정리에서 실행하지 않았습니다.
- **통합 홀드아웃(OOF) 지표 및 Confusion Matrix CSV**:
  - 기존 2×2 트랙(체크포인트 매칭): [실험 요약표 (56행)](master_experiment_metrics.csv) · [Fold별 상세표 (278행)](master_fold_metrics.csv)
  - GenHPF 비교 트랙(OOF 전용): [GenHPF 실험 요약표 (20행)](master_experiment_metrics_genhpf.csv) · [GenHPF Fold별 상세표 (100행)](master_fold_metrics_genhpf.csv)
  - `AUROC`, `AUPRC`, 95% CI, `Brier`, `ECE`, Out-of-Fold `Best-F1`·`Youden's J`·`0.5` 기준 `TP/FP/TN/FN` 및 파생 지표(`Sensitivity`, `Specificity`, `PPV`, `NPV`, `F1`, `Accuracy`, `MCC`), VitalDB ICU 서브그룹 수록 (`scripts/export_test_metrics_csv.py`).

## 모델별 필수 실험 현황

| 모델 | F0 확보 | 5-fold 완료 실험 | 완료 fold | 남은 fold | 모델별 결과 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [bi-BioBERT](bi_biobert/) | 12/12 | 12/12 | 60/60 | 0 | [요약](bi_biobert/results_summary_bi_biobert.csv) · [곡선](bi_biobert/roc_pr_curves_bi_biobert.png) |
| [bi-KM-BERT](bi_km_bert/) | 12/12 | 12/12 | 60/60 | 0 | [요약](bi_km_bert/results_summary_bi_km_bert.csv) · [곡선](bi_km_bert/roc_pr_curves_bi_km_bert.png) |
| [CORe](core_outcome/) | 8/8 | 8/8 | 40/40 | 0 | [요약](core_outcome/results_summary_core_outcome.csv) · [곡선](core_outcome/roc_pr_curves_core_outcome.png) |
| [Bio_ClinicalBERT](bio_clinicalbert/) | 8/8 | 8/8 | 40/40 | 0 | [요약](bio_clinicalbert/results_summary_bio_clinicalbert.csv) · [곡선](bio_clinicalbert/roc_pr_curves_bio_clinicalbert.png) |
| [GatorTron](gatortron_base/) | 8/8 | 8/8 | 40/40 | 0 | [요약](gatortron_base/results_summary_gatortron_base.csv) · [곡선](gatortron_base/roc_pr_curves_gatortron_base.png) |
| **합계** | **48/48** | **48/48** | **240/240** | **0** |  |

### GenHPF 비교 실험 현황 (필수 48개 외 별도 집계)

GenHPF 직렬화(`text_genhpf`: 소문자 키 + 자릿수 공백 분리 수치, 단위·참고치 태그 없음)로 5개 모델 × 4개 과제(`p12_mortality`, `p12_aki`, `vitaldb_mortality`, `vitaldb_aki`)를 5-fold 학습한 OOF 결과입니다. 가중치(`.pt`)는 미포함이며 필수 240 fold 집계와는 분리해 관리합니다.

| 모델 | 5-fold 완료 실험 | 완료 fold | 체크포인트(`.pt`) | 모델별 GenHPF 결과 |
| --- | ---: | ---: | ---: | ---: |
| [bi-BioBERT](bi_biobert/) | 4/4 | 20/20 | 미포함 (OOF 전용) | [요약](bi_biobert/results_summary_bi_biobert_GENHPF.csv) · [곡선](bi_biobert/roc_pr_curves_bi_biobert_GENHPF.png) |
| [bi-KM-BERT](bi_km_bert/) | 4/4 | 20/20 | 미포함 (OOF 전용) | [요약](bi_km_bert/results_summary_bi_km_bert_GENHPF.csv) · [곡선](bi_km_bert/roc_pr_curves_bi_km_bert_GENHPF.png) |
| [CORe](core_outcome/) | 4/4 | 20/20 | 미포함 (OOF 전용) | [요약](core_outcome/results_summary_core_outcome_GENHPF.csv) · [곡선](core_outcome/roc_pr_curves_core_outcome_GENHPF.png) |
| [Bio_ClinicalBERT](bio_clinicalbert/) | 4/4 | 20/20 | 미포함 (OOF 전용) | [요약](bio_clinicalbert/results_summary_bio_clinicalbert_GENHPF.csv) · [곡선](bio_clinicalbert/roc_pr_curves_bio_clinicalbert_GENHPF.png) |
| [GatorTron](gatortron_base/) | 4/4 | 20/20 | 미포함 (OOF 전용) | [요약](gatortron_base/results_summary_gatortron_base_GENHPF.csv) · [곡선](gatortron_base/roc_pr_curves_gatortron_base_GENHPF.png) |
| **합계** | **20/20** | **100/100** | **0/100** |  |

## 테스트 평가에 사용할 체크포인트 찾기

1. [체크포인트 목록](CHECKPOINTS.json)의 `matched`에서 모델(`model`), 실험(`experiment`), fold 번호(`fold`)를 찾습니다. 필수 실험은 `required`가 `true`입니다.
2. `archive`에 지정된 ZIP에서 `checkpoint_entry` 경로의 가중치를 꺼냅니다. `archive`, `oof`, `meta` 경로는 `results/` 기준입니다.
3. 같은 모델·토크나이저·입력 트랙·길이 설정으로 가중치를 복원한 뒤 독립 테스트셋에서 추론합니다.

원본 ZIP 21개(`_archives/` 폴더, 저장소 미포함) 안에 가중치를 보존했습니다(GenHPF OOF 전용 ZIP 5개도 함께 보관해 총 26개). 가중치 ZIP은 용량 문제로 저장소에 포함하지 않았습니다. 각 fold의 SHA-256은 같은 ZIP 폴더의 원본과 대조한 CSV·JSON의 해시입니다. 체크포인트 CRC32는 ZIP에 기록된 값입니다. `archive_sha256`에는 다운로드 사본과 비교한 기존 ZIP 6개와 2026-12-12 추가된 GenHPF ZIP 5개의 전체 해시가 있습니다.

## 필수 실험별 체크포인트가 있는 fold

미국은 PhysioNet 2012, 한국은 VitalDB입니다. EN은 영문, KO_EN은 한·영 혼용입니다. RAW는 수치, LNH는 참고 범위에 따른 낮음·정상·높음 표시입니다. **전체**는 F0–4입니다. **—**는 필수 범위 밖입니다.

| 코호트·과제 | 입력 | bi-BioBERT | bi-KM-BERT | CORe | Bio_ClinicalBERT | GatorTron |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 미국 사망 | EN_RAW | 전체 | 전체 | 전체 | 전체 | 전체 |
| 미국 사망 | EN_LNH | 전체 | 전체 | 전체 | 전체 | 전체 |
| 미국 AKI | EN_RAW | 전체 | 전체 | 전체 | 전체 | 전체 |
| 미국 AKI | EN_LNH | 전체 | 전체 | 전체 | 전체 | 전체 |
| 한국 사망 | EN_RAW | 전체 | 전체 | 전체 | 전체 | 전체 |
| 한국 사망 | EN_LNH | 전체 | 전체 | 전체 | 전체 | 전체 |
| 한국 사망 | KO_EN_RAW | 전체 | 전체 | — | — | — |
| 한국 사망 | KO_EN_LNH | 전체 | 전체 | — | — | — |
| 한국 AKI | EN_RAW | 전체 | 전체 | 전체 | 전체 | 전체 |
| 한국 AKI | EN_LNH | 전체 | 전체 | 전체 | 전체 | 전체 |
| 한국 AKI | KO_EN_RAW | 전체 | 전체 | — | — | — |
| 한국 AKI | KO_EN_LNH | 전체 | 전체 | — | — | — |

## 성능 비교

각 칸은 보정 전 **AUROC / AUPRC**입니다. AUPRC는 평균 정밀도(AP)로 계산했습니다. 검증 fold의 AUROC로 최적 에폭을 선택한 코호트 내부 평가입니다. 같은 행과 같은 fold 범위에서 비교하세요.

### 5-fold 통합 OOF

| 코호트·과제 | 입력 | bi-BioBERT | bi-KM-BERT | CORe | Bio_ClinicalBERT | GatorTron |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 미국 사망 | EN_RAW | 0.7727 / 0.3643 | 0.7720 / 0.3640 | 0.7408 / 0.3112 | 0.7638 / 0.3599 | 0.7837 / 0.3910 |
| 미국 사망 | EN_LNH | 0.7659 / 0.3361 | 0.7676 / 0.3487 | 0.7719 / 0.3601 | 0.7731 / 0.3560 | 0.7880 / 0.3965 |
| 미국 사망 | GENHPF | 0.7534 / 0.3348 | 0.7569 / 0.3417 | 0.7258 / 0.3011 | 0.7518 / 0.3325 | 0.7561 / 0.3395 |
| 미국 AKI | EN_RAW | 0.7566 / 0.3322 | 0.7571 / 0.3350 | 0.7598 / 0.3190 | 0.7660 / 0.3263 | 0.7733 / 0.3410 |
| 미국 AKI | EN_LNH | 0.7741 / 0.3404 | 0.7632 / 0.3330 | 0.7658 / 0.3227 | 0.7644 / 0.3157 | 0.7821 / 0.3458 |
| 미국 AKI | GENHPF | 0.7543 / 0.3235 | 0.7564 / 0.3269 | 0.7543 / 0.3193 | 0.7557 / 0.3224 | 0.7645 / 0.3355 |
| 한국 사망 | EN_RAW | 0.5375 / 0.0125 | 0.5455 / 0.0109 | 0.5287 / 0.0095 | 0.4680 / 0.0079 | 0.5786 / 0.0123 |
| 한국 사망 | EN_LNH | 0.6089 / 0.0165 | 0.6495 / 0.0242 | 0.6155 / 0.0174 | 0.5274 / 0.0099 | 0.5235 / 0.0227 |
| 한국 사망 | KO_EN_RAW | 0.5446 / 0.0105 | 0.5449 / 0.0130 | — | — | — |
| 한국 사망 | KO_EN_LNH | 0.6162 / 0.0189 | 0.5541 / 0.0103 | — | — | — |
| 한국 사망 | GENHPF | 0.5191 / 0.0104 | 0.4983 / 0.0131 | 0.4813 / 0.0089 | 0.5580 / 0.0113 | 0.5715 / 0.0119 |
| 한국 AKI | EN_RAW | 0.7931 / 0.3335 | 0.7830 / 0.3208 | 0.7411 / 0.2934 | 0.7833 / 0.3084 | 0.7859 / 0.3280 |
| 한국 AKI | EN_LNH | 0.7783 / 0.3052 | 0.7849 / 0.2867 | 0.7846 / 0.3036 | 0.7733 / 0.3327 | 0.8154 / 0.3824 |
| 한국 AKI | KO_EN_RAW | 0.7959 / 0.3318 | 0.7776 / 0.2960 | — | — | — |
| 한국 AKI | KO_EN_LNH | 0.7912 / 0.3245 | 0.7945 / 0.3244 | — | — | — |
| 한국 AKI | GENHPF | 0.7908 / 0.3221 | 0.7593 / 0.2758 | 0.6895 / 0.2147 | 0.7471 / 0.2809 | 0.7299 / 0.2655 |

### Fold 0 공통 비교

| 코호트·과제 | 입력 | bi-BioBERT | bi-KM-BERT | CORe | Bio_ClinicalBERT | GatorTron |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 미국 사망 | EN_RAW | 0.7519 / 0.3202 | 0.7616 / 0.3313 | 0.7311 / 0.3235 | 0.7499 / 0.3396 | 0.7891 / 0.4012 |
| 미국 사망 | EN_LNH | 0.7608 / 0.3621 | 0.7552 / 0.3598 | 0.7523 / 0.3686 | 0.7535 / 0.3465 | 0.7734 / 0.3862 |
| 미국 사망 | GENHPF | 0.7448 / 0.3361 | 0.7429 / 0.3450 | 0.7173 / 0.3054 | 0.7241 / 0.3145 | 0.7429 / 0.3432 |
| 미국 AKI | EN_RAW | 0.7713 / 0.3584 | 0.7623 / 0.3381 | 0.7649 / 0.3402 | 0.7817 / 0.3604 | 0.7814 / 0.3569 |
| 미국 AKI | EN_LNH | 0.7677 / 0.3514 | 0.7716 / 0.3602 | 0.7590 / 0.3363 | 0.7620 / 0.3345 | 0.7902 / 0.3756 |
| 미국 AKI | GENHPF | 0.7620 / 0.3385 | 0.7669 / 0.3358 | 0.7734 / 0.3510 | 0.7609 / 0.3406 | 0.7787 / 0.3516 |
| 한국 사망 | EN_RAW | 0.6745 / 0.0204 | 0.6316 / 0.0166 | 0.6082 / 0.0153 | 0.6913 / 0.0229 | 0.7978 / 0.0527 |
| 한국 사망 | EN_LNH | 0.7422 / 0.2045 | 0.7549 / 0.1710 | 0.7649 / 0.0944 | 0.7576 / 0.0739 | 0.7592 / 0.0577 |
| 한국 사망 | KO_EN_RAW | 0.7717 / 0.0369 | 0.7039 / 0.0227 | — | — | — |
| 한국 사망 | KO_EN_LNH | 0.7676 / 0.1060 | 0.7632 / 0.1051 | — | — | — |
| 한국 사망 | GENHPF | 0.7081 / 0.0422 | 0.7271 / 0.1276 | 0.6482 / 0.0220 | 0.7363 / 0.0503 | 0.7834 / 0.0335 |
| 한국 AKI | EN_RAW | 0.8070 / 0.3507 | 0.7844 / 0.3187 | 0.7343 / 0.2734 | 0.7881 / 0.3023 | 0.8175 / 0.3675 |
| 한국 AKI | EN_LNH | 0.7908 / 0.3339 | 0.7473 / 0.2040 | 0.7977 / 0.3001 | 0.7821 / 0.2841 | 0.8184 / 0.3512 |
| 한국 AKI | KO_EN_RAW | 0.8042 / 0.3548 | 0.7767 / 0.3141 | — | — | — |
| 한국 AKI | KO_EN_LNH | 0.7981 / 0.3479 | 0.7948 / 0.3170 | — | — | — |
| 한국 AKI | GENHPF | 0.7835 / 0.3138 | 0.7823 / 0.3001 | 0.7171 / 0.2518 | 0.7512 / 0.2557 | 0.7691 / 0.3064 |

### 5-fold 상세 지표

95% 구간은 보정 전 OOF AUROC의 관측 행 단위 부트스트랩 구간입니다. ECE는 보정 오차입니다. Platt 보정 모형은 평가할 fold를 제외한 나머지 fold에 적합했습니다. JSON에는 Brier 점수, ICU 하위 집단 성능, 미등록 토큰 비율도 있습니다.

| 모델 | 실험·지표 JSON | Fold | Fold AUROC 평균 ± SD | OOF AUROC / AUPRC | AUROC 95% CI | ECE 원본 → Platt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bi-BioBERT | [미국 사망 EN_RAW](bi_biobert/metrics_bi_biobert_p12_mortality__EN_RAW.json) | 전체 | 0.7751 ± 0.0169 | 0.7727 / 0.3643 | 0.7579–0.7879 | 0.19966 → 0.00564 |
| bi-BioBERT | [미국 사망 EN_LNH](bi_biobert/metrics_bi_biobert_p12_mortality__EN_LNH.json) | 전체 | 0.7679 ± 0.0157 | 0.7659 / 0.3361 | 0.7518–0.7808 | 0.23751 → 0.00494 |
| bi-BioBERT | [미국 AKI EN_RAW](bi_biobert/metrics_bi_biobert_p12_aki__EN_RAW.json) | 전체 | 0.7662 ± 0.0128 | 0.7566 / 0.3322 | 0.7399–0.7732 | 0.24118 → 0.00727 |
| bi-BioBERT | [미국 AKI EN_LNH](bi_biobert/metrics_bi_biobert_p12_aki__EN_LNH.json) | 전체 | 0.7756 ± 0.0089 | 0.7741 / 0.3404 | 0.7590–0.7897 | 0.21850 → 0.00577 |
| bi-BioBERT | [한국 사망 EN_RAW](bi_biobert/metrics_bi_biobert_vitaldb_mortality__EN_RAW.json) | 전체 | 0.5949 ± 0.1152 | 0.5375 / 0.0125 | 0.4609–0.6085 | 0.00413 → 0.00041 |
| bi-BioBERT | [한국 사망 EN_LNH](bi_biobert/metrics_bi_biobert_vitaldb_mortality__EN_LNH.json) | 전체 | 0.6915 ± 0.1397 | 0.6089 / 0.0165 | 0.5146–0.6898 | 0.00415 → 0.00002 |
| bi-BioBERT | [한국 사망 KO_EN_RAW](bi_biobert/metrics_bi_biobert_vitaldb_mortality__KO_EN_RAW.json) | 전체 | 0.6217 ± 0.1291 | 0.5446 / 0.0105 | 0.4682–0.6155 | 0.00426 → 0.00014 |
| bi-BioBERT | [한국 사망 KO_EN_LNH](bi_biobert/metrics_bi_biobert_vitaldb_mortality__KO_EN_LNH.json) | 전체 | 0.7022 ± 0.1340 | 0.6162 / 0.0189 | 0.5268–0.6968 | 0.00300 → 0.00013 |
| bi-BioBERT | [한국 AKI EN_RAW](bi_biobert/metrics_bi_biobert_vitaldb_aki__EN_RAW.json) | 전체 | 0.8088 ± 0.0393 | 0.7931 / 0.3335 | 0.7614–0.8241 | 0.20044 → 0.00569 |
| bi-BioBERT | [한국 AKI EN_LNH](bi_biobert/metrics_bi_biobert_vitaldb_aki__EN_LNH.json) | 전체 | 0.7914 ± 0.0237 | 0.7783 / 0.3052 | 0.7457–0.8082 | 0.26794 → 0.00914 |
| bi-BioBERT | [한국 AKI KO_EN_RAW](bi_biobert/metrics_bi_biobert_vitaldb_aki__KO_EN_RAW.json) | 전체 | 0.8083 ± 0.0294 | 0.7959 / 0.3318 | 0.7648–0.8238 | 0.21413 → 0.00421 |
| bi-BioBERT | [한국 AKI KO_EN_LNH](bi_biobert/metrics_bi_biobert_vitaldb_aki__KO_EN_LNH.json) | 전체 | 0.8108 ± 0.0177 | 0.7912 / 0.3245 | 0.7585–0.8208 | 0.28254 → 0.00622 |
| bi-KM-BERT | [미국 사망 EN_RAW](bi_km_bert/metrics_bi_km_bert_p12_mortality__EN_RAW.json) | 전체 | 0.7752 ± 0.0149 | 0.7720 / 0.3640 | 0.7578–0.7861 | 0.21501 → 0.01222 |
| bi-KM-BERT | [미국 사망 EN_LNH](bi_km_bert/metrics_bi_km_bert_p12_mortality__EN_LNH.json) | 전체 | 0.7683 ± 0.0156 | 0.7676 / 0.3487 | 0.7536–0.7822 | 0.23287 → 0.00727 |
| bi-KM-BERT | [미국 AKI EN_RAW](bi_km_bert/metrics_bi_km_bert_p12_aki__EN_RAW.json) | 전체 | 0.7632 ± 0.0094 | 0.7571 / 0.3350 | 0.7402–0.7747 | 0.22458 → 0.00609 |
| bi-KM-BERT | [미국 AKI EN_LNH](bi_km_bert/metrics_bi_km_bert_p12_aki__EN_LNH.json) | 전체 | 0.7694 ± 0.0080 | 0.7632 / 0.3330 | 0.7475–0.7798 | 0.23597 → 0.00757 |
| bi-KM-BERT | [한국 사망 EN_RAW](bi_km_bert/metrics_bi_km_bert_vitaldb_mortality__EN_RAW.json) | 전체 | 0.6080 ± 0.1164 | 0.5455 / 0.0109 | 0.4650–0.6179 | 0.00232 → 0.00054 |
| bi-KM-BERT | [한국 사망 EN_LNH](bi_km_bert/metrics_bi_km_bert_vitaldb_mortality__EN_LNH.json) | 전체 | 0.7067 ± 0.1358 | 0.6495 / 0.0242 | 0.5525–0.7363 | 0.00171 → 0.00086 |
| bi-KM-BERT | [한국 사망 KO_EN_RAW](bi_km_bert/metrics_bi_km_bert_vitaldb_mortality__KO_EN_RAW.json) | 전체 | 0.6090 ± 0.1228 | 0.5449 / 0.0130 | 0.4687–0.6187 | 0.00461 → 0.00136 |
| bi-KM-BERT | [한국 사망 KO_EN_LNH](bi_km_bert/metrics_bi_km_bert_vitaldb_mortality__KO_EN_LNH.json) | 전체 | 0.6967 ± 0.1287 | 0.5541 / 0.0103 | 0.4790–0.6316 | 0.00222 → 0.00056 |
| bi-KM-BERT | [한국 AKI EN_RAW](bi_km_bert/metrics_bi_km_bert_vitaldb_aki__EN_RAW.json) | 전체 | 0.7973 ± 0.0269 | 0.7830 / 0.3208 | 0.7520–0.8144 | 0.21991 → 0.00684 |
| bi-KM-BERT | [한국 AKI EN_LNH](bi_km_bert/metrics_bi_km_bert_vitaldb_aki__EN_LNH.json) | 전체 | 0.7969 ± 0.0312 | 0.7849 / 0.2867 | 0.7558–0.8122 | 0.28600 → 0.00882 |
| bi-KM-BERT | [한국 AKI KO_EN_RAW](bi_km_bert/metrics_bi_km_bert_vitaldb_aki__KO_EN_RAW.json) | 전체 | 0.7836 ± 0.0311 | 0.7776 / 0.2960 | 0.7472–0.8074 | 0.24187 → 0.00456 |
| bi-KM-BERT | [한국 AKI KO_EN_LNH](bi_km_bert/metrics_bi_km_bert_vitaldb_aki__KO_EN_LNH.json) | 전체 | 0.7992 ± 0.0073 | 0.7945 / 0.3244 | 0.7620–0.8240 | 0.22765 → 0.01019 |
| CORe | [미국 사망 EN_RAW](core_outcome/metrics_core_outcome_p12_mortality__EN_RAW.json) | 전체 | 0.7458 ± 0.0182 | 0.7408 / 0.3112 | 0.7258–0.7560 | 0.24647 → 0.00490 |
| CORe | [미국 사망 EN_LNH](core_outcome/metrics_core_outcome_p12_mortality__EN_LNH.json) | 전체 | 0.7741 ± 0.0199 | 0.7719 / 0.3601 | 0.7581–0.7867 | 0.24694 → 0.00905 |
| CORe | [미국 AKI EN_RAW](core_outcome/metrics_core_outcome_p12_aki__EN_RAW.json) | 전체 | 0.7630 ± 0.0153 | 0.7598 / 0.3190 | 0.7445–0.7762 | 0.25583 → 0.01040 |
| CORe | [미국 AKI EN_LNH](core_outcome/metrics_core_outcome_p12_aki__EN_LNH.json) | 전체 | 0.7669 ± 0.0097 | 0.7658 / 0.3227 | 0.7508–0.7820 | 0.22697 → 0.00490 |
| CORe | [한국 사망 EN_RAW](core_outcome/metrics_core_outcome_vitaldb_mortality__EN_RAW.json) | 전체 | 0.5674 ± 0.1158 | 0.5287 / 0.0095 | 0.4521–0.5993 | 0.00510 → 0.00018 |
| CORe | [한국 사망 EN_LNH](core_outcome/metrics_core_outcome_vitaldb_mortality__EN_LNH.json) | 전체 | 0.6948 ± 0.1397 | 0.6155 / 0.0174 | 0.5303–0.7058 | 0.00435 → 0.00005 |
| CORe | [한국 AKI EN_RAW](core_outcome/metrics_core_outcome_vitaldb_aki__EN_RAW.json) | 전체 | 0.7454 ± 0.0206 | 0.7411 / 0.2934 | 0.7072–0.7755 | 0.25487 → 0.00567 |
| CORe | [한국 AKI EN_LNH](core_outcome/metrics_core_outcome_vitaldb_aki__EN_LNH.json) | 전체 | 0.8031 ± 0.0400 | 0.7846 / 0.3036 | 0.7536–0.8153 | 0.23570 → 0.00424 |
| Bio_ClinicalBERT | [미국 사망 EN_RAW](bio_clinicalbert/metrics_bio_clinicalbert_p12_mortality__EN_RAW.json) | 전체 | 0.7692 ± 0.0117 | 0.7638 / 0.3599 | 0.7486–0.7788 | 0.20601 → 0.00713 |
| Bio_ClinicalBERT | [미국 사망 EN_LNH](bio_clinicalbert/metrics_bio_clinicalbert_p12_mortality__EN_LNH.json) | 전체 | 0.7738 ± 0.0194 | 0.7731 / 0.3560 | 0.7589–0.7880 | 0.23143 → 0.00649 |
| Bio_ClinicalBERT | [미국 AKI EN_RAW](bio_clinicalbert/metrics_bio_clinicalbert_p12_aki__EN_RAW.json) | 전체 | 0.7669 ± 0.0152 | 0.7660 / 0.3263 | 0.7513–0.7817 | 0.24176 → 0.00612 |
| Bio_ClinicalBERT | [미국 AKI EN_LNH](bio_clinicalbert/metrics_bio_clinicalbert_p12_aki__EN_LNH.json) | 전체 | 0.7688 ± 0.0162 | 0.7644 / 0.3157 | 0.7491–0.7807 | 0.22249 → 0.00579 |
| Bio_ClinicalBERT | [한국 사망 EN_RAW](bio_clinicalbert/metrics_bio_clinicalbert_vitaldb_mortality__EN_RAW.json) | 전체 | 0.5917 ± 0.1044 | 0.4680 / 0.0079 | 0.3949–0.5449 | 0.00219 → 0.00009 |
| Bio_ClinicalBERT | [한국 사망 EN_LNH](bio_clinicalbert/metrics_bio_clinicalbert_vitaldb_mortality__EN_LNH.json) | 전체 | 0.7171 ± 0.1318 | 0.5274 / 0.0099 | 0.4549–0.5983 | 0.00190 → 0.00041 |
| Bio_ClinicalBERT | [한국 AKI EN_RAW](bio_clinicalbert/metrics_bio_clinicalbert_vitaldb_aki__EN_RAW.json) | 전체 | 0.7934 ± 0.0293 | 0.7833 / 0.3084 | 0.7525–0.8133 | 0.21794 → 0.00559 |
| Bio_ClinicalBERT | [한국 AKI EN_LNH](bio_clinicalbert/metrics_bio_clinicalbert_vitaldb_aki__EN_LNH.json) | 전체 | 0.8018 ± 0.0147 | 0.7733 / 0.3327 | 0.7386–0.8074 | 0.27277 → 0.00300 |
| GatorTron | [미국 사망 EN_RAW](gatortron_base/metrics_gatortron_base_p12_mortality__EN_RAW.json) | 전체 | 0.7877 ± 0.0260 | 0.7837 / 0.3910 | 0.7704–0.7979 | 0.21085 → 0.00860 |
| GatorTron | [미국 사망 EN_LNH](gatortron_base/metrics_gatortron_base_p12_mortality__EN_LNH.json) | 전체 | 0.7912 ± 0.0133 | 0.7880 / 0.3965 | 0.7745–0.8016 | 0.21205 → 0.00875 |
| GatorTron | [미국 AKI EN_RAW](gatortron_base/metrics_gatortron_base_p12_aki__EN_RAW.json) | 전체 | 0.7754 ± 0.0103 | 0.7733 / 0.3410 | 0.7578–0.7891 | 0.24742 → 0.00949 |
| GatorTron | [미국 AKI EN_LNH](gatortron_base/metrics_gatortron_base_p12_aki__EN_LNH.json) | 전체 | 0.7835 ± 0.0095 | 0.7821 / 0.3458 | 0.7676–0.7971 | 0.23146 → 0.00312 |
| GatorTron | [한국 사망 EN_RAW](gatortron_base/metrics_gatortron_base_vitaldb_mortality__EN_RAW.json) | 전체 | 0.5952 ± 0.1285 | 0.5786 / 0.0123 | 0.4925–0.6615 | 0.00274 → 0.00006 |
| GatorTron | [한국 사망 EN_LNH](gatortron_base/metrics_gatortron_base_vitaldb_mortality__EN_LNH.json) | 전체 | 0.6856 ± 0.1373 | 0.5235 / 0.0227 | 0.4330–0.6169 | 0.00084 → 0.00098 |
| GatorTron | [한국 AKI EN_RAW](gatortron_base/metrics_gatortron_base_vitaldb_aki__EN_RAW.json) | 전체 | 0.8285 ± 0.0295 | 0.7859 / 0.3280 | 0.7542–0.8201 | 0.19465 → 0.00700 |
| GatorTron | [한국 AKI EN_LNH](gatortron_base/metrics_gatortron_base_vitaldb_aki__EN_LNH.json) | 전체 | 0.8409 ± 0.0376 | 0.8154 / 0.3824 | 0.7846–0.8443 | 0.19211 → 0.00493 |

### 필수 범위 밖의 한국 한·영 혼용 실험

참고 실험 8개 중 체크포인트와 짝지은 38개 fold를 집계했습니다. GatorTron 한국 사망 KO_EN_RAW·KO_EN_LNH의 F4 두 개는 이전 실행의 예측만 있어 `predictions_only`에 따로 기록했습니다. 참고 결과는 필수 240개에 포함하지 않습니다.

| 모델 | 실험·지표 JSON | Fold | Fold AUROC 평균 ± SD | OOF AUROC / AUPRC | AUROC 95% CI | ECE 원본 → Platt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CORe | [한국 사망 KO_EN_RAW](core_outcome/metrics_core_outcome_vitaldb_mortality__KO_EN_RAW.json) | 전체 | 0.6366 ± 0.1233 | 0.4881 / 0.0140 | 0.4098–0.5733 | 0.00386 → 0.00070 |
| CORe | [한국 사망 KO_EN_LNH](core_outcome/metrics_core_outcome_vitaldb_mortality__KO_EN_LNH.json) | 전체 | 0.5734 ± 0.1257 | 0.4877 / 0.0090 | 0.4101–0.5766 | 0.00150 → 0.00154 |
| Bio_ClinicalBERT | [한국 사망 KO_EN_RAW](bio_clinicalbert/metrics_bio_clinicalbert_vitaldb_mortality__KO_EN_RAW.json) | 전체 | 0.6043 ± 0.1121 | 0.4803 / 0.0092 | 0.3998–0.5621 | 0.00379 → 0.00011 |
| Bio_ClinicalBERT | [한국 사망 KO_EN_LNH](bio_clinicalbert/metrics_bio_clinicalbert_vitaldb_mortality__KO_EN_LNH.json) | 전체 | 0.5967 ± 0.1522 | 0.5314 / 0.0123 | 0.4574–0.6072 | 0.00295 → 0.00019 |
| Bio_ClinicalBERT | [한국 AKI KO_EN_RAW](bio_clinicalbert/metrics_bio_clinicalbert_vitaldb_aki__KO_EN_RAW.json) | 전체 | 0.7665 ± 0.0304 | 0.7567 / 0.3156 | 0.7273–0.7867 | 0.27033 → 0.00308 |
| Bio_ClinicalBERT | [한국 AKI KO_EN_LNH](bio_clinicalbert/metrics_bio_clinicalbert_vitaldb_aki__KO_EN_LNH.json) | 전체 | 0.7720 ± 0.0260 | 0.7592 / 0.3124 | 0.7257–0.7900 | 0.26019 → 0.00472 |
| GatorTron | [한국 사망 KO_EN_RAW](gatortron_base/metrics_gatortron_base_vitaldb_mortality__KO_EN_RAW.json) | F0–3 | 0.5730 ± 0.1118 | 0.5844 / 0.0132 | 0.4938–0.6761 | 0.00688 → 0.00231 |
| GatorTron | [한국 사망 KO_EN_LNH](gatortron_base/metrics_gatortron_base_vitaldb_mortality__KO_EN_LNH.json) | F0–3 | 0.6364 ± 0.1821 | 0.6110 / 0.0365 | 0.5345–0.6967 | 0.00329 → 0.00263 |

### GenHPF 직렬화 5-fold 상세 지표 (20개 실험, 100 fold)

모든 모델에서 최대 토큰 수 108–126, 절단율 0.0%, `[UNK]` 비율 0.0%였습니다. `scripts/export_test_metrics_csv.py --genhpf --results-dir results`로 20개 실험·100개 fold의 환자 ID 일치 및 Fold/OOF 지표 무결성을 검증했습니다.

| 모델 | 실험·지표 JSON | Fold | Fold AUROC 평균 ± SD | OOF AUROC / AUPRC | AUROC 95% CI | ECE 원본 → Platt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bi-BioBERT | [미국 사망 GENHPF](bi_biobert/metrics_bi_biobert_p12_mortality__GENHPF.json) | 전체 | 0.7613 ± 0.0197 | 0.7534 / 0.3348 | 0.7387–0.7682 | 0.22092 → 0.01303 |
| bi-BioBERT | [미국 AKI GENHPF](bi_biobert/metrics_bi_biobert_p12_aki__GENHPF.json) | 전체 | 0.7588 ± 0.0124 | 0.7543 / 0.3235 | 0.7372–0.7718 | 0.22771 → 0.00734 |
| bi-BioBERT | [한국 사망 GENHPF](bi_biobert/metrics_bi_biobert_vitaldb_mortality__GENHPF.json) | 전체 | 0.6283 ± 0.1114 | 0.5191 / 0.0104 | 0.4472–0.5920 | 0.00635 → 0.00014 |
| bi-BioBERT | [한국 AKI GENHPF](bi_biobert/metrics_bi_biobert_vitaldb_aki__GENHPF.json) | 전체 | 0.8018 ± 0.0306 | 0.7908 / 0.3221 | 0.7601–0.8212 | 0.23699 → 0.00400 |
| bi-KM-BERT | [미국 사망 GENHPF](bi_km_bert/metrics_bi_km_bert_p12_mortality__GENHPF.json) | 전체 | 0.7601 ± 0.0159 | 0.7569 / 0.3417 | 0.7421–0.7720 | 0.21349 → 0.00516 |
| bi-KM-BERT | [미국 AKI GENHPF](bi_km_bert/metrics_bi_km_bert_p12_aki__GENHPF.json) | 전체 | 0.7622 ± 0.0064 | 0.7564 / 0.3269 | 0.7396–0.7731 | 0.22484 → 0.00263 |
| bi-KM-BERT | [한국 사망 GENHPF](bi_km_bert/metrics_bi_km_bert_vitaldb_mortality__GENHPF.json) | 전체 | 0.6339 ± 0.1034 | 0.4983 / 0.0131 | 0.4217–0.5808 | 0.00680 → 0.00068 |
| bi-KM-BERT | [한국 AKI GENHPF](bi_km_bert/metrics_bi_km_bert_vitaldb_aki__GENHPF.json) | 전체 | 0.7666 ± 0.0677 | 0.7593 / 0.2758 | 0.7289–0.7898 | 0.26465 → 0.00447 |
| CORe | [미국 사망 GENHPF](core_outcome/metrics_core_outcome_p12_mortality__GENHPF.json) | 전체 | 0.7311 ± 0.0180 | 0.7258 / 0.3011 | 0.7088–0.7413 | 0.24765 → 0.00905 |
| CORe | [미국 AKI GENHPF](core_outcome/metrics_core_outcome_p12_aki__GENHPF.json) | 전체 | 0.7617 ± 0.0178 | 0.7543 / 0.3193 | 0.7380–0.7719 | 0.23892 → 0.00439 |
| CORe | [한국 사망 GENHPF](core_outcome/metrics_core_outcome_vitaldb_mortality__GENHPF.json) | 전체 | 0.5822 ± 0.1095 | 0.4813 / 0.0089 | 0.4009–0.5651 | 0.00341 → 0.00156 |
| CORe | [한국 AKI GENHPF](core_outcome/metrics_core_outcome_vitaldb_aki__GENHPF.json) | 전체 | 0.7229 ± 0.0334 | 0.6895 / 0.2147 | 0.6558–0.7234 | 0.32044 → 0.01308 |
| Bio_ClinicalBERT | [미국 사망 GENHPF](bio_clinicalbert/metrics_bio_clinicalbert_p12_mortality__GENHPF.json) | 전체 | 0.7524 ± 0.0237 | 0.7518 / 0.3325 | 0.7366–0.7671 | 0.21830 → 0.00456 |
| Bio_ClinicalBERT | [미국 AKI GENHPF](bio_clinicalbert/metrics_bio_clinicalbert_p12_aki__GENHPF.json) | 전체 | 0.7640 ± 0.0154 | 0.7557 / 0.3224 | 0.7400–0.7722 | 0.23278 → 0.00333 |
| Bio_ClinicalBERT | [한국 사망 GENHPF](bio_clinicalbert/metrics_bio_clinicalbert_vitaldb_mortality__GENHPF.json) | 전체 | 0.6701 ± 0.1133 | 0.5580 / 0.0113 | 0.4823–0.6346 | 0.00445 → 0.00015 |
| Bio_ClinicalBERT | [한국 AKI GENHPF](bio_clinicalbert/metrics_bio_clinicalbert_vitaldb_aki__GENHPF.json) | 전체 | 0.7660 ± 0.0153 | 0.7471 / 0.2809 | 0.7132–0.7786 | 0.23730 → 0.00431 |
| GatorTron | [미국 사망 GENHPF](gatortron_base/metrics_gatortron_base_p12_mortality__GENHPF.json) | 전체 | 0.7569 ± 0.0148 | 0.7561 / 0.3395 | 0.7415–0.7708 | 0.23065 → 0.00627 |
| GatorTron | [미국 AKI GENHPF](gatortron_base/metrics_gatortron_base_p12_aki__GENHPF.json) | 전체 | 0.7727 ± 0.0086 | 0.7645 / 0.3355 | 0.7492–0.7810 | 0.20593 → 0.00661 |
| GatorTron | [한국 사망 GENHPF](gatortron_base/metrics_gatortron_base_vitaldb_mortality__GENHPF.json) | 전체 | 0.6507 ± 0.1033 | 0.5715 / 0.0119 | 0.4899–0.6509 | 0.00105 → 0.00062 |
| GatorTron | [한국 AKI GENHPF](gatortron_base/metrics_gatortron_base_vitaldb_aki__GENHPF.json) | 전체 | 0.7497 ± 0.0553 | 0.7299 / 0.2655 | 0.6971–0.7651 | 0.30668 → 0.00684 |

## ZIP별 선택 기준

> 참고: 이 절이 가리키는 `results/_archives/`의 ZIP과 이전 사본은 저장소에 포함하지 않았습니다.

대표 결과는 성능 순으로 고르지 않습니다. 모델·실험·fold 번호가 같아도 예측이 다르면 체크포인트와 같은 ZIP 폴더의 CSV·JSON을 사용합니다. 이전 실행(`_archives/previous/`)과 12월 4일(`_archives/previous/2026-12-04/`) 및 12월 5일(`_archives/previous/2026-12-05/`)에 갱신 대상이었던 파일의 사본을 보존했습니다. 이번 갱신 직전 사본(`_archives/previous/2026-12-06_before_fold4/`)도 보존했습니다. 사본 속 상대 경로는 `results/`를 기준으로 읽습니다.

| 모델 | 체크포인트와 CSV·JSON의 출처 | 별도 보존·제외한 결과 |
|---|---|---|
| bi-BioBERT | `bioBERT(1).zip` 43개, `bioBERT(2).zip` 17개 | 한국 AKI EN_RAW F3는 첫 ZIP의 가중치가 작아 두 번째 ZIP의 세 파일을 사용했습니다. |
| bi-KM-BERT | `results_bi_km_bert_full_with_weights_fold{k}.zip` F0–4 | `bi_km_bert_outputs_fold0.zip`과 `bi_km_bert_outputs_fold1.zip`의 예측이 새 실행과 달라 기존 F0·F1(`_archives/previous/bi_km_bert/`)을 분리했습니다. |
| CORe | `CORe_result_38_40.zip` 필수 38개·참고 10개, `results (1).zip` 필수 2개 | 한국 AKI EN_LNH의 F3·F4는 새 ZIP의 예측과 가중치를 사용했습니다. 이전 집계(`_archives/previous/core_outcome/metrics_core_outcome_vitaldb_aki__EN_LNH.json`)와 `CORe_result_2_40.zip`의 예측을 별도 보존했습니다. |
| Bio_ClinicalBERT | `results_bio_clinicalbert_full_with_weights_fold{k}.zip` F0–4 | F4 ZIP(`_archives/results_bio_clinicalbert_full_with_weights_fold4.zip`)의 12개 실험을 반영했습니다. |
| GatorTron | `GatorBERT fold_01_partial.zip` F0·F1, `GatorTron_fold_23_partial.zip` F2·F3, `GatorTron_rest.zip` AKI 3개 실험 F0–3, `GatorTron fold4.zip` 영문 F4 | 영문 F4는 기존 사망 실행(`_archives/previous/gatortron_base/`) 대신 가중치가 있는 새 ZIP을 사용했습니다. 한·영 혼용 사망 F4는 기존 예측만 있습니다. 이전 부분 실행의 미국 AKI EN_LNH F0·F2 가중치는 크기가 작아 제외했습니다. 같은 fold의 대표 결과는 `GatorTron_rest.zip`에서 가져왔습니다. |

bi-KM-BERT, Bio_ClinicalBERT, GatorTron과 CORe 한국 AKI EN_LNH는 선택한 fold만 프로젝트 노트북(`notebooks/kaggle/kaggle_bi_km_bert.ipynb`, 저장소 미포함)의 계산식으로 묶었습니다. 보정 전 OOF 부트스트랩은 1,000회, 시드 42입니다. 모델은 재학습하지 않았습니다.

### 다운로드 원본 대조 · 2026-12-06

- 다운로드 폴더에만 있던 GatorTron_rest.zip(`_archives/GatorTron_rest.zip`)을 복사했습니다. 원본과 프로젝트 사본의 전체 SHA-256이 일치했습니다. ZIP 46개 항목의 CRC32와 12개 가중치의 내부 파일 구조도 점검했습니다.
- `bioBERT(1).zip`, `bioBERT(2).zip`, `GatorTron fold4.zip`은 다운로드 원본과 Google Drive의 전체 SHA-256이 일치했습니다. 이전 GatorTron `results.zip`의 78개 파일도 보관본과 일치했습니다.
- `result_KMBERT_fold0_4`에 있는 bi-KM-BERT F4 ZIP은 기존 보관본과 전체 SHA-256이 같습니다. 이후 Drive에 올라온 별도 ZIP 두 개에서 Bio_ClinicalBERT F4와 CORe 한국 AKI EN_LNH F3·F4를 확보했습니다.

### GenHPF 결과 수집 및 대조 · 2026-12-12

- 5개 모델의 GenHPF Kaggle 산출물 ZIP(bibiobert_genhpf.zip, bi-KM-BERT_genhpf.zip, bioclinicalbert_genhpf.zip, core_genhpf.zip, gatortron_genhpf.zip)을 `results/_archives/`로 복사하고 전체 SHA-256 일치 여부를 확인했습니다(`CHECKPOINTS.json`의 `archive_sha256`에 기록).
- 각 ZIP의 `outputs/<model_key>/*` 파일(모델당 50개, 총 250개)을 기존 파일 덮어쓰기 없이 `results/<model_key>/`로 배치했습니다. GenHPF ZIP에는 가중치(`.pt`)가 포함되지 않았으며 `CHECKPOINTS.json`의 `matched` 항목은 변경하지 않았습니다.
- `python scripts/export_test_metrics_csv.py --genhpf --results-dir results`로 20개 실험·100개 fold의 환자 ID 일치, Fold/OOF 지표(`AUROC`, `AUPRC`, `Brier`, `ECE`, `Best-F1`), Confusion Matrix 합산 일치 여부를 검증하고 [master_experiment_metrics_genhpf.csv](master_experiment_metrics_genhpf.csv)와 [master_fold_metrics_genhpf.csv](master_fold_metrics_genhpf.csv)를 생성했습니다.
- 프로젝트 전체 정리 과정에서 `result_KMBERT_fold0_4/results_bi_km_bert_full_with_weights_fold4.zip`(5.79 GB)이 `_archives/` 보관본과 전체 SHA-256(`2a77892f...`)이 일치함을 재확인한 뒤 중복 폴더를 삭제했습니다.

## 남은 작업

필수 fold를 모두 확보해 추가 학습 명령은 필요하지 않습니다. 체크포인트 목록의 `excluded_checkpoints`는 이전 ZIP에서 크기가 작아 제외한 파일 4개입니다. 해당 모델·실험·fold는 모두 다른 ZIP의 정상 크기 파일로 대체했습니다.

모델 간 차이를 평가할 때는 같은 데이터셋의 OOF를 환자와 fold에 맞춰 정렬한 뒤 paired DeLong 또는 paired bootstrap 검정을 수행합니다. 독립 테스트 점수는 별도 평가로 구분합니다.

결과를 정리할 때마다 `PROGRESS.md`와 `CHECKPOINTS.json`을 함께 갱신하고 모델·실험별 fold 수와 출처를 대조합니다.
