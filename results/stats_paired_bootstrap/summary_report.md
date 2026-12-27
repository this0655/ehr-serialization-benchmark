# 임상 BERT의 정형 EHR 예측 성능

5-fold 통합 OOF · 부트스트랩 2,000회 · seed 42. 필수 2×2 실험 48개, GenHPF 20개, 영문 모델의 한·영 혼용 참고 실험 6개를 분석했습니다. 파일 누락 4개, 미완결 제외 2개입니다.

P12는 환자 행, VitalDB는 환자(subject_id)와 그 환자의 모든 수술을 함께 복원추출했습니다. AUROC와 AP(Average Precision)는 OOF 로짓으로 계산했습니다. 신뢰구간은 고정된 OOF 예측을 재표집한 백분위수 95% 구간입니다.

쌍대 검정은 같은 과제의 같은 재표집 표본에서 계산했습니다. Holm 보정은 지표별로 수행했습니다. 축 1은 트랙별, 축 2는 모델별로 같은 비교군을 묶었습니다. 언어 효과는 과제별로 국내 두 모델의 RAW·LNH 비교를 한 그룹으로, 영문 모델의 언어 비교를 별도 그룹으로 보정했습니다. 다른 비교군에서도 필수·참고 범위는 분리했습니다. 유의 기준은 보정 p < 0.05입니다.

## 핵심 과제

### VitalDB 수술 후 AKI

환자 4,041명, 관측 4,224건, 양성 287건 (6.79%).

필수 모델·트랙 조합에서 관측된 지표별 최고 pooled OOF 점수입니다.

| 지표 | 모델 | 트랙 | 점수 [95% CI] |
|---|---|---|---|
| AUROC | gatortron_base | EN_LNH | 0.8154 [0.7856, 0.8429] |
| AP | gatortron_base | EN_LNH | 0.3824 [0.3236, 0.4465] |

비교군별 Holm 유의 건수와 각 지표의 대표 비교입니다. 대표값은 해당 비교군에서 관측된 절대 차이가 가장 큰 쌍으로, 부호는 표에 적은 A − B 방향입니다.

| 비교군 | 지표 | 유의/검정 | 대표 비교 (A − B) | 차이 [95% CI] | Holm p |
|---|---|---:|---|---:|---:|
| 국내 120.6M − 해외 110M | AUROC | 2/8 | EN_RAW · bi_biobert − core_outcome | +0.0521 [+0.0190, +0.0834] | 0.0090 |
| 국내 120.6M − 해외 110M | AP | 0/8 | EN_LNH · bi_km_bert − bio_clinicalbert | -0.0461 [-0.0846, -0.0060] | 0.0960 |
| GatorTron − 다른 모델 | AUROC | 5/8 | EN_RAW · gatortron_base − core_outcome | +0.0449 [+0.0144, +0.0753] | 0.0240 |
| GatorTron − 다른 모델 | AP | 4/8 | EN_LNH · gatortron_base − bi_km_bert | +0.0957 [+0.0444, +0.1404] | 0.0040 |
| 영문 − 한·영 혼용 | AUROC | 0/4 | bi_biobert · EN_LNH − KO_EN_LNH | -0.0129 [-0.0322, +0.0046] | 0.6117 |
| 영문 − 한·영 혼용 | AP | 0/4 | bi_km_bert · EN_LNH − KO_EN_LNH | -0.0378 [-0.0781, +0.0014] | 0.2519 |
| RAW − LNH | AUROC | 2/7 | core_outcome · EN_RAW − EN_LNH | -0.0435 [-0.0701, -0.0150] | 0.0050 |
| RAW − LNH | AP | 1/7 | gatortron_base · EN_RAW − EN_LNH | -0.0544 [-0.0883, -0.0159] | 0.0060 |
| 영문 직렬화 − GenHPF | AUROC | 7/10 | core_outcome · EN_LNH − GENHPF | +0.0951 [+0.0629, +0.1272] | 0.0020 |
| 영문 직렬화 − GenHPF | AP | 5/10 | gatortron_base · EN_LNH − GENHPF | +0.1169 [+0.0629, +0.1710] | 0.0020 |

영문 모델의 한·영 혼용 트랙이 포함된 탐색적 비교 7행. 개별 결과와 전체 모델 쌍 보조 분석은 축별 CSV에 수록했습니다.

### PhysioNet 2012 AKI

환자 7,648명, 관측 7,648건, 양성 1,037건 (13.56%).

필수 모델·트랙 조합에서 관측된 지표별 최고 pooled OOF 점수입니다.

| 지표 | 모델 | 트랙 | 점수 [95% CI] |
|---|---|---|---|
| AUROC | gatortron_base | EN_LNH | 0.7821 [0.7666, 0.7967] |
| AP | gatortron_base | EN_LNH | 0.3458 [0.3194, 0.3752] |

비교군별 Holm 유의 건수와 각 지표의 대표 비교입니다. 대표값은 해당 비교군에서 관측된 절대 차이가 가장 큰 쌍으로, 부호는 표에 적은 A − B 방향입니다.

| 비교군 | 지표 | 유의/검정 | 대표 비교 (A − B) | 차이 [95% CI] | Holm p |
|---|---|---:|---|---:|---:|
| 국내 120.6M − 해외 110M | AUROC | 3/8 | EN_LNH · bi_biobert − bio_clinicalbert | +0.0097 [+0.0035, +0.0161] | 0.0240 |
| 국내 120.6M − 해외 110M | AP | 2/8 | EN_LNH · bi_biobert − bio_clinicalbert | +0.0248 [+0.0097, +0.0398] | 0.0120 |
| GatorTron − 다른 모델 | AUROC | 8/8 | EN_LNH · gatortron_base − bi_km_bert | +0.0189 [+0.0109, +0.0266] | 0.0040 |
| GatorTron − 다른 모델 | AP | 2/8 | EN_LNH · gatortron_base − bio_clinicalbert | +0.0301 [+0.0131, +0.0472] | 0.0080 |
| RAW − LNH | AUROC | 2/5 | bi_biobert · EN_RAW − EN_LNH | -0.0174 [-0.0257, -0.0098] | 0.0010 |
| RAW − LNH | AP | 0/5 | bio_clinicalbert · EN_RAW − EN_LNH | +0.0107 [-0.0052, +0.0270] | 0.1999 |
| 영문 직렬화 − GenHPF | AUROC | 4/10 | bi_biobert · EN_LNH − GENHPF | +0.0198 [+0.0112, +0.0287] | 0.0020 |
| 영문 직렬화 − GenHPF | AP | 1/10 | bi_biobert · EN_LNH − GENHPF | +0.0170 [+0.0035, +0.0309] | 0.0300 |

영문 모델의 한·영 혼용 트랙이 포함된 탐색적 비교 0행. 개별 결과와 전체 모델 쌍 보조 분석은 축별 CSV에 수록했습니다.

### PhysioNet 2012 사망

환자 8,000명, 관측 8,000건, 양성 1,122건 (14.03%).

필수 모델·트랙 조합에서 관측된 지표별 최고 pooled OOF 점수입니다.

| 지표 | 모델 | 트랙 | 점수 [95% CI] |
|---|---|---|---|
| AUROC | gatortron_base | EN_LNH | 0.7880 [0.7742, 0.8023] |
| AP | gatortron_base | EN_LNH | 0.3965 [0.3678, 0.4271] |

비교군별 Holm 유의 건수와 각 지표의 대표 비교입니다. 대표값은 해당 비교군에서 관측된 절대 차이가 가장 큰 쌍으로, 부호는 표에 적은 A − B 방향입니다.

| 비교군 | 지표 | 유의/검정 | 대표 비교 (A − B) | 차이 [95% CI] | Holm p |
|---|---|---:|---|---:|---:|
| 국내 120.6M − 해외 110M | AUROC | 2/8 | EN_RAW · bi_biobert − core_outcome | +0.0319 [+0.0207, +0.0427] | 0.0040 |
| 국내 120.6M − 해외 110M | AP | 4/8 | EN_RAW · bi_biobert − core_outcome | +0.0531 [+0.0307, +0.0761] | 0.0040 |
| GatorTron − 다른 모델 | AUROC | 8/8 | EN_RAW · gatortron_base − core_outcome | +0.0429 [+0.0310, +0.0553] | 0.0040 |
| GatorTron − 다른 모델 | AP | 6/8 | EN_RAW · gatortron_base − core_outcome | +0.0798 [+0.0563, +0.1010] | 0.0040 |
| RAW − LNH | AUROC | 1/5 | core_outcome · EN_RAW − EN_LNH | -0.0312 [-0.0406, -0.0214] | 0.0010 |
| RAW − LNH | AP | 2/5 | core_outcome · EN_RAW − EN_LNH | -0.0489 [-0.0701, -0.0275] | 0.0010 |
| 영문 직렬화 − GenHPF | AUROC | 9/10 | core_outcome · EN_LNH − GENHPF | +0.0461 [+0.0349, +0.0578] | 0.0020 |
| 영문 직렬화 − GenHPF | AP | 7/10 | core_outcome · EN_LNH − GENHPF | +0.0590 [+0.0373, +0.0824] | 0.0020 |

영문 모델의 한·영 혼용 트랙이 포함된 탐색적 비교 0행. 개별 결과와 전체 모델 쌍 보조 분석은 축별 CSV에 수록했습니다.

## 참고(저양성률 0.82%)

사망 사건이 52건인 참고 과제입니다. 효과의 방향과 추정 범위를 함께 확인하세요.

### VitalDB 사망

환자 6,045명, 관측 6,318건, 양성 52건 (0.82%).

필수 모델·트랙 조합에서 관측된 지표별 최고 pooled OOF 점수입니다.

| 지표 | 모델 | 트랙 | 점수 [95% CI] |
|---|---|---|---|
| AUROC | bi_km_bert | EN_LNH | 0.6495 [0.5420, 0.7459] |
| AP | bi_km_bert | EN_LNH | 0.0242 [0.0115, 0.0494] |

비교군별 Holm 유의 건수와 각 지표의 대표 비교입니다. 대표값은 해당 비교군에서 관측된 절대 차이가 가장 큰 쌍으로, 부호는 표에 적은 A − B 방향입니다.

| 비교군 | 지표 | 유의/검정 | 대표 비교 (A − B) | 차이 [95% CI] | Holm p |
|---|---|---:|---|---:|---:|
| 국내 120.6M − 해외 110M | AUROC | 0/8 | EN_LNH · bi_km_bert − bio_clinicalbert | +0.1221 [-0.0051, +0.2376] | 0.2399 |
| 국내 120.6M − 해외 110M | AP | 0/8 | EN_LNH · bi_km_bert − bio_clinicalbert | +0.0143 [+0.0000, +0.0381] | 0.2039 |
| GatorTron − 다른 모델 | AUROC | 0/8 | EN_LNH · gatortron_base − bi_km_bert | -0.1259 [-0.2652, +0.0110] | 0.3358 |
| GatorTron − 다른 모델 | AP | 0/8 | EN_LNH · gatortron_base − bio_clinicalbert | +0.0128 [-0.0035, +0.0676] | 0.7676 |
| 영문 − 한·영 혼용 | AUROC | 0/4 | bi_km_bert · EN_LNH − KO_EN_LNH | +0.0954 [-0.0221, +0.2092] | 0.3778 |
| 영문 − 한·영 혼용 | AP | 1/4 | bi_km_bert · EN_LNH − KO_EN_LNH | +0.0139 [+0.0030, +0.0349] | 0.0160 |
| RAW − LNH | AUROC | 0/7 | bi_km_bert · EN_RAW − EN_LNH | -0.1039 [-0.2036, -0.0038] | 0.0820 |
| RAW − LNH | AP | 2/7 | bi_km_bert · EN_RAW − EN_LNH | -0.0133 [-0.0343, -0.0024] | 0.0220 |
| 영문 직렬화 − GenHPF | AUROC | 0/10 | bi_km_bert · EN_LNH − GENHPF | +0.1512 [+0.0150, +0.2894] | 0.0620 |
| 영문 직렬화 − GenHPF | AP | 1/10 | bi_km_bert · EN_LNH − GENHPF | +0.0111 [-0.0094, +0.0321] | 0.4758 |

영문 모델의 한·영 혼용 트랙이 포함된 탐색적 비교 16행. 개별 결과와 전체 모델 쌍 보조 분석은 축별 CSV에 수록했습니다.
