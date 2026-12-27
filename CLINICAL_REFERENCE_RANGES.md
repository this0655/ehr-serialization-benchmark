# 공적 성인 임상 참고치 기준서 (Official Adult Clinical Reference Ranges)

본 문서는 `ehr-serialization-benchmark` 프로젝트의 **2×2 텍스트 직렬화(`Raw` vs `Low/Normal/High`)**에서 혈액·가스검사 18개 항목에 `[Low]`/`[Normal]`/`[High]` (`[낮음]`/`[정상]`/`[높음]`) 플래그를 부여할 때 사용한 **공적 의학 기관의 표준 성인 참고치 및 출처**를 기록한 공식 증빙 문서입니다.

---

## 1. 채택한 공적 권위 기관 (국가별 현지 EMR 표준 적용)

각 국가의 실제 병원 EMR 검사 결과지에는 해당 국가·병원의 공인 참고치를 기준으로 `L`(Low) / `H`(High) 플래그가 자동 출력됩니다. 본 연구는 이 실제 임상 환경을 공정하게 반영하기 위해 **미국 코호트에는 미국 공인 표준(ABIM)**을, **한국 코호트(서울대병원 VitalDB)에는 원천 병원인 서울대학교병원 진단검사의학과 및 대한진단검사의학회·질병관리청 공인 표준**을 적용했습니다.

| 적용 데이터셋 | 공적 권위 기관 | 공식 출처 (URL) |
|---|---|---|
| **미국 PhysioNet 2012**<br>(`p12_mortality.csv`, `p12_aki.csv`) | **ABIM** (American Board of Internal Medicine — 미국내과학회 전문의위원회) | [ABIM Laboratory Test Reference Ranges (PDF)](https://www.abim.org/Media/bfijryql/laboratory-reference-ranges.pdf) |
| **한국 VitalDB (서울대병원)**<br>(`vitaldb_mortality.csv`, `vitaldb_aki.csv`) | **서울대학교병원 진단검사의학과** (VitalDB 원천 병원 공식 검사안내)<br>보조: **대한진단검사의학회(KSLM)** & **질병관리청 국가건강정보포털(KDCA)** | • [서울대병원 진단검사의학과 (snuhlab.org)](https://www.snuhlab.org)<br>• [대한진단검사의학회 Lab Tests Online-KR (labtestsonline.kr)](https://labtestsonline.kr)<br>• [질병관리청 국가건강정보포털 (health.kdca.go.kr)](https://health.kdca.go.kr) |

---

## 2. 공통 18개 혈액·가스검사 공적 참고치 대조표

| # | 항목 (`US ↔ KR`) | 단위 | 🌍 미국 기준 (ABIM) | 🇰🇷 한국 기준 (SNUH Lab / KSLM) | 공식 출처 및 검사코드 |
|---:|---|---|---|---|---|
| 1 | `hct` (`HCT` ↔ `hct`) | % | M: `42.0–50.0`<br>F: `37.0–47.0` | M: `39.0–52.0`<br>F: `36.0–48.0` | US: ABIM Laboratory Test Reference Ranges (Hematocrit, blood)<br>KR: SNUH Lab L2004 (Hct, adult >=19y) |
| 2 | `wbc` (`WBC` ↔ `wbc`) | K/uL | `4.0–11.0` | `4.0–10.0` | US: ABIM Laboratory Test Reference Ranges (Leukocyte count: 4,000-11,000/uL)<br>KR: KSLM Lab Tests Online-KR & KDCA / SNUH L20 CBC (4,000-10,000/uL) |
| 3 | `plt` (`Platelets` ↔ `plt`) | K/uL | `150–450` | `150–450` | US: ABIM Laboratory Test Reference Ranges (Platelet count: 150,000-450,000/uL)<br>KR: KSLM Lab Tests Online-KR & KDCA / SNUH L20 CBC (150,000-450,000/uL) |
| 4 | `bun` (`BUN` ↔ `bun`) | mg/dL | `8.0–20.0` | `10.0–26.0` | US: ABIM Laboratory Test Reference Ranges (Urea nitrogen, serum/plasma)<br>KR: SNUH Lab L3006 (BUN) |
| 5 | `cr` (`Creatinine` ↔ `cr`) | mg/dL | M: `0.70–1.30`<br>F: `0.50–1.10` | `0.70–1.40` | US: ABIM Laboratory Test Reference Ranges (Creatinine, serum)<br>KR: SNUH Lab L3041 (Creatinine, adult) |
| 6 | `na` (`Na` ↔ `na`) | mEq/L | `136–145` | `135–145` | US: ABIM Laboratory Test Reference Ranges (Sodium, serum)<br>KR: SNUH Lab L3043 / KSLM Electrolyte Panel (135-145 mmol/L) |
| 7 | `k` (`K` ↔ `k`) | mEq/L | `3.5–5.0` | `3.5–5.5` | US: ABIM Laboratory Test Reference Ranges (Potassium, serum)<br>KR: SNUH Lab L3044 (Potassium, 3.5-5.5 mmol/L) |
| 8 | `gluc` (`Glucose` ↔ `gluc`) | mg/dL | `70–99` | `70–110` | US: ABIM Laboratory Test Reference Ranges (Glucose, plasma fasting)<br>KR: SNUH Lab L3005 (Glucose, 8h fasting) |
| 9 | `hco3` (`HCO3` ↔ `hco3`) | mEq/L | `23.0–28.0` | `21.0–29.0` | US: ABIM Laboratory Test Reference Ranges (Bicarbonate, serum)<br>KR: SNUH Lab L3082 (ABGA HCO3-, 21-29 mmol/L) |
| 10 | `ph` (`pH` ↔ `ph`) | - | `7.38–7.44` | `7.36–7.46` | US: ABIM Laboratory Test Reference Ranges (ABG pH, arterial)<br>KR: SNUH Lab L3082 (ABGA pH, arterial) |
| 11 | `pao2` (`PaO2` ↔ `po2`) | mmHg | `75–100` | `74–108` | US: ABIM Laboratory Test Reference Ranges (ABG PaO2, room air)<br>KR: SNUH Lab L3082 (ABGA pO2, arterial) |
| 12 | `pco2` (`PaCO2` ↔ `pco2`) | mmHg | `38–42` | `32–46` | US: ABIM Laboratory Test Reference Ranges (ABG PaCO2, arterial)<br>KR: SNUH Lab L3082 (ABGA pCO2, arterial) |
| 13 | `lac` (`Lactate` ↔ `lac`) | mmol/L | `0.7–2.1` | `0.7–2.5` | US: ABIM Laboratory Test Reference Ranges (Lactate, serum/plasma)<br>KR: SNUH Lab L3442 (Lactate, NaF blood) |
| 14 | `sao2` (`SaO2` ↔ `sao2`) | % | `95–100` | `92–100` | US: ABIM Laboratory Test Reference Ranges (ABG Oxygen saturation >=95%)<br>KR: SNUH Lab L3082 (ABGA O2 SAT lower bound 92%, physiological upper ceiling 100%) |
| 15 | `ast` (`AST` ↔ `ast`) | IU/L | `10–40` | `0–40` | US: ABIM Laboratory Test Reference Ranges (AST / SGOT)<br>KR: SNUH Lab L3014 / KSLM (AST / GOT: 0-40 IU/L) |
| 16 | `alt` (`ALT` ↔ `alt`) | IU/L | `10–40` | `0–40` | US: ABIM Laboratory Test Reference Ranges (ALT / SGPT)<br>KR: SNUH Lab L3015 (ALT / GPT: 0-40 IU/L) |
| 17 | `tbil` (`Bilirubin` ↔ `tbil`) | mg/dL | `0.3–1.0` | `0.2–1.2` | US: ABIM Laboratory Test Reference Ranges (Bilirubin, total, serum)<br>KR: SNUH Lab L3011 (Bilirubin, total: 0.2-1.2 mg/dL) |
| 18 | `alb` (`Albumin` ↔ `alb`) | g/dL | `3.5–5.5` | `3.3–5.2` | US: ABIM Laboratory Test Reference Ranges (Albumin, serum)<br>KR: SNUH Lab L3010 (Albumin: 3.3-5.2 g/dL) |

---

## 3. 공정성·투명성 보장을 위한 5대 적용 원칙

1. **임의 기준 전면 배제**: 연구자가 임의로 정한 추세 태그(`rising`/`falling`)나 서구·한국 기준이 다른 인구학 부가 태그(`BMI ≥ 25 vs ≥ 30`, `Elderly`)는 **전면 제거**하고, 오직 위 18개 혈액·가스검사의 공적 참고치 판정(`Low`/`Normal`/`High`)만 적용했습니다.
2. **성별 결측 환자 처리 정책**: 미국 PhysioNet 2012에서 `Gender`가 결측(`NaN`)인 8명 환자에 대해서는 남·여 성별별 참고치가 다른 항목(`HCT`, `Creatinine`)에 대해 성별을 임의로 추정하지 않고 **남·여 정상 범위의 합집합(`[min(low_M, low_F), max(high_M, high_F)]`)**을 보수적으로 적용했습니다.
3. **`SaO2` 상한 `100%` 생리적 원칙**: 동맥혈 산소포화도(`SaO2`)는 생리적으로 `100%`를 초과할 수 없으며 `95–100%`는 과산소 이상치가 아닙니다(고산소혈증은 `PaO2`로 반영됨). 따라서 ABIM(`≥ 95%`)과 서울대병원 `L3082`(하한 `92%`) 모두 상한은 `100%`로 통일하여 정상 산소포화도(`97–100%`)가 `[High]`로 오판정되는 오류를 차단했습니다.
4. **혈당(`Glucose`) 공복 기준 명시**: ABIM(`70–99 mg/dL`)과 서울대병원 `L3005`(`70–110 mg/dL`) 모두 공식 성인 공복 혈당 참고치를 기준으로 합니다. ICU·수술 중 채혈에는 비공복 혈당이 혼재되어 있으므로, 해당 참고치를 일관되게 적용했음을 투명하게 명시합니다.
5. **단위 및 토큰 길이 정책**: 표준 단위(`mg/dL`, `mEq/L`, `K/uL`, `mmHg`, `mmol/L`, `IU/L`, `g/dL`, `%`) 포함 (전 모델 256토큰 이내 검증 완료)

---

## 4. 2×2 텍스트 직렬화 프레임 요약

| 컬럼명 | 언어 축 | 표현 축 | 실제 형식 예시 |
|---|---|---|---|
| `text_en_raw` | 영문 (EN) | 순수 수치만 (Raw) | `DEMOGRAPHICS: 59yo male, Ht 162.2cm, Wt 60.5kg. LABS: HCT 33.0 ..., Cr 0.78 ...` |
| `text_en_lnh` | 영문 (EN) | 수치 + 공적 `[Low/Normal/High]` | `DEMOGRAPHICS: 59yo male, Ht 162.2cm, Wt 60.5kg. LABS: HCT 33.0 ... [Low], Cr 0.78 ... [Normal]` |
| `text_ko_en_raw` | 한·영 혼용 (KO-EN) | 순수 수치만 (Raw) | `환자정보: 59세 남환, 신장 162.2cm, 체중 60.5kg. 혈액검사: HCT 33.0 ..., Cr 0.78 ...` |
| `text_ko_en_lnh` | 한·영 혼용 (KO-EN) | 수치 + 공적 `[낮음/정상/높음]` | `환자정보: 59세 남환, 신장 162.2cm, 체중 60.5kg. 혈액검사: HCT 33.0 ... [낮음], Cr 0.78 ... [정상]` |
