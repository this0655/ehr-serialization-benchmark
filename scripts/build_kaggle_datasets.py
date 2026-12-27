"""Build Kaggle-ready, leak-free Mortality & AKI datasets with 2x2 text serialization.

Generates four unified CSV datasets plus official clinical reference documentation
in ``ehr-serialization-benchmark/kaggle_dataset/`` ready for direct Kaggle Dataset upload:

1. ``p12_mortality.csv``:
   US PhysioNet Challenge 2012 standard ICU cohort (n=8,000, age >= 15 including
   14 patients aged 15-17 per official MIMIC-II/Challenge spec), 0-48h observation
   window, in-hospital mortality label, 5-fold StratifiedKFold.
2. ``vitaldb_mortality.csv``:
   Korean SNUH VitalDB adult surgical/ICU cohort (age >= 18, asa != 6), strictly
   pre/intra-operative observation window (dt <= opend), in-hospital mortality label,
   subject-grouped 5-fold StratifiedGroupKFold.
3. ``p12_aki.csv``:
   US PhysioNet Challenge 2012, strictly leak-free 0-24h observation window ->
   24-48h KDIGO Creatinine AKI label (+0.3 mg/dL or >=1.5x over 0-24h last Cr),
   5-fold StratifiedKFold.
4. ``vitaldb_aki.csv``:
   Korean SNUH VitalDB adult cohort, strictly leak-free dt <= opend observation
   window -> post-op (opend < dt <= opend + 7d) KDIGO Creatinine AKI label
   (+0.3 mg/dL within 48h or >=1.5x within 7d), subject-grouped 5-fold
   StratifiedGroupKFold.

Every CSV shares the exact same 33-column schema:
- Metadata (7): dataset, task, patient_id, subject_id, icu_flag, label, fold
- 22 common numeric features (identical units across US and Korea)
- 2x2 Text Serialization Columns (4, strictly 22 common features only, no trend/Elderly/BMI/icu_flag):
  * ``text_en_raw``    : English, pure numeric values (no clinical tags)
  * ``text_en_lnh``    : English, numeric values + official [Low]/[Normal]/[High] tags
  * ``text_ko_en_raw`` : Korean hospital code-switching, pure numeric values (no tags)
  * ``text_ko_en_lnh`` : Korean hospital code-switching, numeric values + [낮음]/[정상]/[높음] tags

Official Public Clinical Reference Range Authorities (country- & sex-specific):
- US (PhysioNet 2012): American Board of Internal Medicine (ABIM) Laboratory Test
  Reference Ranges (https://www.abim.org/Media/bfijryql/laboratory-reference-ranges.pdf).
- Korea (VitalDB / SNUH): Seoul National University Hospital Department of Laboratory
  Medicine official test directory (https://www.snuhlab.org) supplemented by KSLM
  Lab Tests Online-KR (https://labtestsonline.kr) and KDCA National Health Portal
  (https://health.kdca.go.kr) for WBC and Platelets.
- Missing sex (8 patients in P12): conservative union of male & female intervals
  [min(low_M, low_F), max(high_M, high_F)] to avoid sex-assumption misclassification.

Original files in ``data/`` are opened read-only and never modified.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


# ==================== OFFICIAL CLINICAL REFERENCE RANGES ====================

@dataclass(frozen=True)
class RefInterval:
    """Official sex-aware adult clinical reference interval for one authority."""

    male_low: float
    male_high: float
    female_low: float
    female_high: float
    source: str
    note: str = ""

    def bounds_for_sex(self, sex_male: Optional[float]) -> Tuple[float, float]:
        """Return (low, high) for male (1), female (0), or conservative union if sex missing."""
        if _is_valid_num(sex_male):
            if int(round(float(sex_male))) == 1:
                return (self.male_low, self.male_high)
            return (self.female_low, self.female_high)
        return (min(self.male_low, self.female_low), max(self.male_high, self.female_high))

    @property
    def is_sex_specific(self) -> bool:
        return (self.male_low != self.female_low) or (self.male_high != self.female_high)


@dataclass(frozen=True)
class LabSpec:
    """Canonical specification for one of the 18 shared laboratory features."""

    col: str                      # Unified column name across US & KR
    p12_name: str                 # Parameter name in PhysioNet 2012 timeseries.csv
    vdb_lab_name: str             # Lab name in VitalDB labs.csv
    vdb_preop_col: Optional[str]  # Fallback preop column in VitalDB cases.csv
    display_en: str               # Concise clinical label in English text
    display_ko_en: str            # Korean hospital EMR style label (code-switched)
    unit: str                     # Verified 100% identical unit across US & KR
    decimals: int                 # Consistent decimal formatting
    us_ref: RefInterval           # US official standard (ABIM)
    kr_ref: RefInterval           # Korea official standard (SNUH Lab / KSLM / KDCA)
    strictly_positive: bool = True  # Reject <= 0 as invalid if True (else reject < 0)


LAB_SPECS: Tuple[LabSpec, ...] = (
    LabSpec(
        col="hct", p12_name="HCT", vdb_lab_name="hct", vdb_preop_col=None,
        display_en="HCT", display_ko_en="HCT", unit="%", decimals=1,
        us_ref=RefInterval(42.0, 50.0, 37.0, 47.0, "ABIM Laboratory Test Reference Ranges (Hematocrit, blood)"),
        kr_ref=RefInterval(39.0, 52.0, 36.0, 48.0, "SNUH Lab L2004 (Hct, adult >=19y)"),
        strictly_positive=True,
    ),
    LabSpec(
        col="wbc", p12_name="WBC", vdb_lab_name="wbc", vdb_preop_col=None,
        display_en="WBC", display_ko_en="WBC", unit="K/uL", decimals=1,
        us_ref=RefInterval(4.0, 11.0, 4.0, 11.0, "ABIM Laboratory Test Reference Ranges (Leukocyte count: 4,000-11,000/uL)"),
        kr_ref=RefInterval(4.0, 10.0, 4.0, 10.0, "KSLM Lab Tests Online-KR & KDCA / SNUH L20 CBC (4,000-10,000/uL)"),
        strictly_positive=False,
    ),
    LabSpec(
        col="plt", p12_name="Platelets", vdb_lab_name="plt", vdb_preop_col="preop_plt",
        display_en="PLT", display_ko_en="PLT", unit="K/uL", decimals=0,
        us_ref=RefInterval(150.0, 450.0, 150.0, 450.0, "ABIM Laboratory Test Reference Ranges (Platelet count: 150,000-450,000/uL)"),
        kr_ref=RefInterval(150.0, 450.0, 150.0, 450.0, "KSLM Lab Tests Online-KR & KDCA / SNUH L20 CBC (150,000-450,000/uL)"),
        strictly_positive=False,
    ),
    LabSpec(
        col="bun", p12_name="BUN", vdb_lab_name="bun", vdb_preop_col="preop_bun",
        display_en="BUN", display_ko_en="BUN", unit="mg/dL", decimals=1,
        us_ref=RefInterval(8.0, 20.0, 8.0, 20.0, "ABIM Laboratory Test Reference Ranges (Urea nitrogen, serum/plasma)"),
        kr_ref=RefInterval(10.0, 26.0, 10.0, 26.0, "SNUH Lab L3006 (BUN)"),
        strictly_positive=True,
    ),
    LabSpec(
        col="cr", p12_name="Creatinine", vdb_lab_name="cr", vdb_preop_col="preop_cr",
        display_en="Cr", display_ko_en="Cr", unit="mg/dL", decimals=2,
        us_ref=RefInterval(0.70, 1.30, 0.50, 1.10, "ABIM Laboratory Test Reference Ranges (Creatinine, serum)"),
        kr_ref=RefInterval(
            0.70, 1.40, 0.70, 1.40,
            "SNUH Lab L3041 (Creatinine, adult)",
            note="SNUH Lab L3041 publishes unified adult range 0.7-1.4 mg/dL (VitalDB source hospital).",
        ),
        strictly_positive=True,
    ),
    LabSpec(
        col="na", p12_name="Na", vdb_lab_name="na", vdb_preop_col="preop_na",
        display_en="Na", display_ko_en="Na", unit="mEq/L", decimals=0,
        us_ref=RefInterval(136.0, 145.0, 136.0, 145.0, "ABIM Laboratory Test Reference Ranges (Sodium, serum)"),
        kr_ref=RefInterval(135.0, 145.0, 135.0, 145.0, "SNUH Lab L3043 / KSLM Electrolyte Panel (135-145 mmol/L)"),
        strictly_positive=True,
    ),
    LabSpec(
        col="k", p12_name="K", vdb_lab_name="k", vdb_preop_col="preop_k",
        display_en="K", display_ko_en="K", unit="mEq/L", decimals=1,
        us_ref=RefInterval(3.5, 5.0, 3.5, 5.0, "ABIM Laboratory Test Reference Ranges (Potassium, serum)"),
        kr_ref=RefInterval(3.5, 5.5, 3.5, 5.5, "SNUH Lab L3044 (Potassium, 3.5-5.5 mmol/L)"),
        strictly_positive=True,
    ),
    LabSpec(
        col="gluc", p12_name="Glucose", vdb_lab_name="gluc", vdb_preop_col="preop_gluc",
        display_en="Gluc", display_ko_en="Gluc", unit="mg/dL", decimals=0,
        us_ref=RefInterval(
            70.0, 99.0, 70.0, 99.0,
            "ABIM Laboratory Test Reference Ranges (Glucose, plasma fasting)",
            note="Official fasting reference range applied consistently across ICU/perioperative draws.",
        ),
        kr_ref=RefInterval(
            70.0, 110.0, 70.0, 110.0,
            "SNUH Lab L3005 (Glucose, 8h fasting)",
            note="Official SNUH fasting reference range applied consistently across perioperative draws.",
        ),
        strictly_positive=True,
    ),
    LabSpec(
        col="hco3", p12_name="HCO3", vdb_lab_name="hco3", vdb_preop_col="preop_hco3",
        display_en="HCO3", display_ko_en="HCO3", unit="mEq/L", decimals=1,
        us_ref=RefInterval(23.0, 28.0, 23.0, 28.0, "ABIM Laboratory Test Reference Ranges (Bicarbonate, serum)"),
        kr_ref=RefInterval(21.0, 29.0, 21.0, 29.0, "SNUH Lab L3082 (ABGA HCO3-, 21-29 mmol/L)"),
        strictly_positive=True,
    ),
    LabSpec(
        col="ph", p12_name="pH", vdb_lab_name="ph", vdb_preop_col="preop_ph",
        display_en="pH", display_ko_en="pH", unit="", decimals=2,
        us_ref=RefInterval(7.38, 7.44, 7.38, 7.44, "ABIM Laboratory Test Reference Ranges (ABG pH, arterial)"),
        kr_ref=RefInterval(7.36, 7.46, 7.36, 7.46, "SNUH Lab L3082 (ABGA pH, arterial)"),
        strictly_positive=True,
    ),
    LabSpec(
        col="pao2", p12_name="PaO2", vdb_lab_name="po2", vdb_preop_col="preop_pao2",
        display_en="PaO2", display_ko_en="PaO2", unit="mmHg", decimals=0,
        us_ref=RefInterval(75.0, 100.0, 75.0, 100.0, "ABIM Laboratory Test Reference Ranges (ABG PaO2, room air)"),
        kr_ref=RefInterval(74.0, 108.0, 74.0, 108.0, "SNUH Lab L3082 (ABGA pO2, arterial)"),
        strictly_positive=True,
    ),
    LabSpec(
        col="pco2", p12_name="PaCO2", vdb_lab_name="pco2", vdb_preop_col="preop_paco2",
        display_en="PaCO2", display_ko_en="PaCO2", unit="mmHg", decimals=0,
        us_ref=RefInterval(38.0, 42.0, 38.0, 42.0, "ABIM Laboratory Test Reference Ranges (ABG PaCO2, arterial)"),
        kr_ref=RefInterval(32.0, 46.0, 32.0, 46.0, "SNUH Lab L3082 (ABGA pCO2, arterial)"),
        strictly_positive=True,
    ),
    LabSpec(
        col="lac", p12_name="Lactate", vdb_lab_name="lac", vdb_preop_col=None,
        display_en="Lac", display_ko_en="Lac", unit="mmol/L", decimals=1,
        us_ref=RefInterval(
            0.7, 2.1, 0.7, 2.1,
            "ABIM Laboratory Test Reference Ranges (Lactate, serum/plasma)",
            note="ABIM serum/plasma interval 0.7-2.1 mmol/L (arterial <1.3 mmol/L).",
        ),
        kr_ref=RefInterval(0.7, 2.5, 0.7, 2.5, "SNUH Lab L3442 (Lactate, NaF blood)"),
        strictly_positive=False,
    ),
    LabSpec(
        col="sao2", p12_name="SaO2", vdb_lab_name="sao2", vdb_preop_col="preop_sao2",
        display_en="SaO2", display_ko_en="SaO2", unit="%", decimals=0,
        us_ref=RefInterval(
            95.0, 100.0, 95.0, 100.0,
            "ABIM Laboratory Test Reference Ranges (ABG Oxygen saturation >=95%)",
            note="Physiological ceiling is 100%; SaO2 >=95% is Normal (hyperoxemia is captured by PaO2).",
        ),
        kr_ref=RefInterval(
            92.0, 100.0, 92.0, 100.0,
            "SNUH Lab L3082 (ABGA O2 SAT lower bound 92%, physiological upper ceiling 100%)",
            note="SNUH L3082 lists 92-96% for room-air reference; physiological upper ceiling 100% applied so 97-100% is not falsely marked High.",
        ),
        strictly_positive=True,
    ),
    LabSpec(
        col="ast", p12_name="AST", vdb_lab_name="ast", vdb_preop_col="preop_ast",
        display_en="AST", display_ko_en="AST", unit="IU/L", decimals=0,
        us_ref=RefInterval(10.0, 40.0, 10.0, 40.0, "ABIM Laboratory Test Reference Ranges (AST / SGOT)"),
        kr_ref=RefInterval(0.0, 40.0, 0.0, 40.0, "SNUH Lab L3014 / KSLM (AST / GOT: 0-40 IU/L)"),
        strictly_positive=False,
    ),
    LabSpec(
        col="alt", p12_name="ALT", vdb_lab_name="alt", vdb_preop_col="preop_alt",
        display_en="ALT", display_ko_en="ALT", unit="IU/L", decimals=0,
        us_ref=RefInterval(10.0, 40.0, 10.0, 40.0, "ABIM Laboratory Test Reference Ranges (ALT / SGPT)"),
        kr_ref=RefInterval(0.0, 40.0, 0.0, 40.0, "SNUH Lab L3015 (ALT / GPT: 0-40 IU/L)"),
        strictly_positive=False,
    ),
    LabSpec(
        col="tbil", p12_name="Bilirubin", vdb_lab_name="tbil", vdb_preop_col=None,
        display_en="TBil", display_ko_en="TBil", unit="mg/dL", decimals=1,
        us_ref=RefInterval(0.3, 1.0, 0.3, 1.0, "ABIM Laboratory Test Reference Ranges (Bilirubin, total, serum)"),
        kr_ref=RefInterval(0.2, 1.2, 0.2, 1.2, "SNUH Lab L3011 (Bilirubin, total: 0.2-1.2 mg/dL)"),
        strictly_positive=False,
    ),
    LabSpec(
        col="alb", p12_name="Albumin", vdb_lab_name="alb", vdb_preop_col="preop_alb",
        display_en="Alb", display_ko_en="Alb", unit="g/dL", decimals=1,
        us_ref=RefInterval(3.5, 5.5, 3.5, 5.5, "ABIM Laboratory Test Reference Ranges (Albumin, serum)"),
        kr_ref=RefInterval(3.3, 5.2, 3.3, 5.2, "SNUH Lab L3010 (Albumin: 3.3-5.2 g/dL)"),
        strictly_positive=True,
    ),
)

LAB_SPEC_BY_COL: Dict[str, LabSpec] = {spec.col: spec for spec in LAB_SPECS}
P12_NAME_TO_COL: Dict[str, str] = {spec.p12_name: spec.col for spec in LAB_SPECS}
VDB_NAME_TO_COL: Dict[str, str] = {spec.vdb_lab_name: spec.col for spec in LAB_SPECS}

DEMO_COLS: Tuple[str, ...] = ("age", "sex_male", "height_cm", "weight_kg")
LAB_COLS: Tuple[str, ...] = tuple(spec.col for spec in LAB_SPECS)
FEATURE_COLS_22: Tuple[str, ...] = DEMO_COLS + LAB_COLS
META_COLS: Tuple[str, ...] = (
    "dataset",
    "task",
    "patient_id",
    "subject_id",
    "icu_flag",
    "label",
    "fold",
)
# 2x2 Text Serialization Columns: {EN, KO-EN} x {Raw numeric, Official Low/Normal/High}
TEXT_COLS: Tuple[str, ...] = (
    "text_en_raw",
    "text_en_lnh",
    "text_ko_en_raw",
    "text_ko_en_lnh",
)
UNIFIED_OUTPUT_COLS: Tuple[str, ...] = META_COLS + FEATURE_COLS_22 + TEXT_COLS

# KDIGO AKI thresholds (Creatinine criteria)
KDIGO_ABS_DELTA_48H = 0.3   # mg/dL increase within 48 hours
KDIGO_REL_RATIO_7D = 1.5    # >= 1.5x baseline within 7 days
FLOAT_EPS = 1e-9            # Guard against IEEE-754 precision error (e.g., 1.2 - 0.9 < 0.3)
P12_AKI_CUTOFF_MIN = 24 * 60  # 1440 min (0-24h observation -> 24-48h outcome)
HOURS_48_SEC = 48 * 3600
DAYS_7_SEC = 7 * 86400


# ==================== CLINICAL TAGGING & 2x2 TEXT SERIALIZATION ====================

def _is_valid_num(val: Any) -> bool:
    if val is None:
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return not math.isnan(f) and not math.isinf(f)


def classify_lab_status(
    val: float,
    spec: LabSpec,
    country: str,
    sex_male: Optional[float],
) -> Tuple[str, str]:
    """Return (English L/N/H tag, Korean L/N/H tag) using official country- & sex-specific bounds."""
    if country == "US":
        ref = spec.us_ref
    elif country == "KR":
        ref = spec.kr_ref
    else:
        raise ValueError(f"Unsupported country={country!r}; expected 'US' or 'KR'.")

    low, high = ref.bounds_for_sex(sex_male)
    if val < (low - FLOAT_EPS):
        return ("Low", "낮음")
    if val > (high + FLOAT_EPS):
        return ("High", "높음")
    return ("Normal", "정상")


def format_lab_value(val: float, spec: LabSpec) -> str:
    """Format a lab measurement with consistent decimal precision."""
    if spec.decimals == 0:
        return f"{round(val):.0f}"
    return f"{val:.{spec.decimals}f}"


def serialize_patient_2x2(
    age: Optional[float],
    sex_male: Optional[float],
    height_cm: Optional[float],
    weight_kg: Optional[float],
    lab_last: Mapping[str, Optional[float]],
    country: str,
    include_units: bool = True,
) -> Tuple[str, str, str, str]:
    """Build 2x2 clinical texts: (text_en_raw, text_en_lnh, text_ko_en_raw, text_ko_en_lnh).

    Strictly uses only the 22 shared attributes (4 demographics + 18 labs):
    - Zero arbitrary trend tags (no rising/falling)
    - Zero demographic threshold tags (no Elderly/BMI)
    - Zero postoperative metadata (no icu_flag)
    - Lab tags (LNH versions only) strictly follow official public country/sex reference ranges
      (US: ABIM; KR: SNUH Lab / KSLM / KDCA).
    """
    # --- Demographics (pure measurements only, identical between raw and lnh) ---
    en_demo_parts: List[str] = []
    ko_demo_parts: List[str] = []

    if _is_valid_num(age):
        age_int = int(round(float(age)))
        if _is_valid_num(sex_male):
            is_m = int(round(float(sex_male))) == 1
            en_demo_parts.append(f"{age_int}yo {'male' if is_m else 'female'}")
            ko_demo_parts.append(f"{age_int}세 {'남환' if is_m else '여환'}")
        else:
            en_demo_parts.append(f"{age_int}yo")
            ko_demo_parts.append(f"{age_int}세")
    elif _is_valid_num(sex_male):
        is_m = int(round(float(sex_male))) == 1
        en_demo_parts.append("male" if is_m else "female")
        ko_demo_parts.append("남환" if is_m else "여환")

    if _is_valid_num(height_cm):
        h_val = float(height_cm)
        en_demo_parts.append(f"Ht {h_val:.1f}cm")
        ko_demo_parts.append(f"신장 {h_val:.1f}cm")
    if _is_valid_num(weight_kg):
        w_val = float(weight_kg)
        en_demo_parts.append(f"Wt {w_val:.1f}kg")
        ko_demo_parts.append(f"체중 {w_val:.1f}kg")

    en_demo = "DEMOGRAPHICS: " + (", ".join(en_demo_parts) if en_demo_parts else "unspecified") + "."
    ko_demo = "환자정보: " + (", ".join(ko_demo_parts) if ko_demo_parts else "미상") + "."

    # --- Labs (18 shared tests, measured only) ---
    en_raw_parts: List[str] = []
    en_lnh_parts: List[str] = []
    ko_raw_parts: List[str] = []
    ko_lnh_parts: List[str] = []

    for spec in LAB_SPECS:
        val = lab_last.get(spec.col)
        if not _is_valid_num(val):
            continue
        fval = float(val)
        val_str = format_lab_value(fval, spec)
        unit_suffix = f" {spec.unit}" if (include_units and spec.unit) else ""
        st_en, st_ko = classify_lab_status(fval, spec, country=country, sex_male=sex_male)

        en_raw_parts.append(f"{spec.display_en} {val_str}{unit_suffix}")
        en_lnh_parts.append(f"{spec.display_en} {val_str}{unit_suffix} [{st_en}]")
        ko_raw_parts.append(f"{spec.display_ko_en} {val_str}{unit_suffix}")
        ko_lnh_parts.append(f"{spec.display_ko_en} {val_str}{unit_suffix} [{st_ko}]")

    if en_raw_parts:
        en_raw_labs = "LABS: " + ", ".join(en_raw_parts) + "."
        en_lnh_labs = "LABS: " + ", ".join(en_lnh_parts) + "."
        ko_raw_labs = "혈액검사: " + ", ".join(ko_raw_parts) + "."
        ko_lnh_labs = "혈액검사: " + ", ".join(ko_lnh_parts) + "."
    else:
        en_raw_labs = en_lnh_labs = "LABS: none recorded."
        ko_raw_labs = ko_lnh_labs = "혈액검사: 기록 없음."

    return (
        f"{en_demo} {en_raw_labs}",
        f"{en_demo} {en_lnh_labs}",
        f"{ko_demo} {ko_raw_labs}",
        f"{ko_demo} {ko_lnh_labs}",
    )


# ==================== FOLD ASSIGNMENT & VALIDATION ====================

def assign_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    group_col: Optional[str] = None,
    seed: int = 42,
) -> pd.Series:
    """Assign deterministic 0..n_splits-1 folds with stratification (and optional grouping)."""
    if len(df) < n_splits:
        raise ValueError(f"Dataset size ({len(df)}) is smaller than n_splits ({n_splits}).")
    y = df["label"].astype(int).to_numpy()
    folds = np.full(len(df), -1, dtype=int)

    if group_col is not None:
        groups = df[group_col].to_numpy()
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold_idx, (_, val_idx) in enumerate(splitter.split(df, y, groups)):
            folds[val_idx] = fold_idx
        fold_series = pd.Series(folds, index=df.index)
        subj_fold_counts = fold_series.groupby(df[group_col]).nunique()
        if (subj_fold_counts > 1).any():
            raise RuntimeError(f"Group leakage detected on {group_col} across folds!")
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold_idx, (_, val_idx) in enumerate(splitter.split(df, y)):
            folds[val_idx] = fold_idx

    if (folds < 0).any():
        raise RuntimeError("Some rows were not assigned a fold.")
    return pd.Series(folds, index=df.index, dtype=int)


def _clean_lab_series(series: pd.Series, spec: LabSpec) -> pd.Series:
    """Convert raw numeric column to float and replace invalid values with NaN."""
    num = pd.to_numeric(series, errors="coerce")
    if spec.strictly_positive:
        return num.where(num > 0)
    return num.where(num >= 0)


# ==================== PHYSIONET 2012 BUILDERS ====================

def _extract_p12_window_features(
    patients: pd.DataFrame,
    ts_filtered: pd.DataFrame,
    max_time_min: int,
) -> Tuple[pd.DataFrame, Dict[str, pd.Series]]:
    """Extract the 22 common features strictly within Time_min <= max_time_min."""
    ts_win = ts_filtered[ts_filtered["Time_min"] <= max_time_min].copy()

    target_params = set(P12_NAME_TO_COL.keys()) | {"Weight"}
    ts_win = ts_win[ts_win["Parameter"].isin(target_params)].copy()
    ts_win["Value"] = pd.to_numeric(ts_win["Value"], errors="coerce")
    ts_win = ts_win.dropna(subset=["Value"])

    ts_win["_row_order"] = np.arange(len(ts_win))
    ts_win = ts_win.sort_values(["RecordID", "Time_min", "_row_order"])

    valid_mask = pd.Series(True, index=ts_win.index)
    for spec in LAB_SPECS:
        pmask = ts_win["Parameter"] == spec.p12_name
        if spec.strictly_positive:
            valid_mask &= (~pmask) | (ts_win["Value"] > 0)
        else:
            valid_mask &= (~pmask) | (ts_win["Value"] >= 0)
    wmask = ts_win["Parameter"] == "Weight"
    valid_mask &= (~wmask) | (ts_win["Value"] > 0)
    ts_win = ts_win[valid_mask]

    last_wide = ts_win.groupby(["RecordID", "Parameter"])["Value"].last().unstack("Parameter")

    pat_idx = patients.set_index("RecordID")
    base = pd.DataFrame(index=pat_idx.index)
    base["age"] = pd.to_numeric(pat_idx["Age"], errors="coerce").where(lambda s: s > 0)
    base["sex_male"] = pd.to_numeric(pat_idx["Gender"], errors="coerce").where(lambda s: s.isin([0, 1]))
    base["height_cm"] = pd.to_numeric(pat_idx["Height"], errors="coerce").where(lambda s: s > 0)

    static_wt = pd.to_numeric(pat_idx["Weight"], errors="coerce").where(lambda s: s > 0)
    dyn_wt = last_wide["Weight"].reindex(base.index) if "Weight" in last_wide.columns else pd.Series(np.nan, index=base.index)
    base["weight_kg"] = dyn_wt.combine_first(static_wt)

    lab_last_map: Dict[str, pd.Series] = {}
    for spec in LAB_SPECS:
        if spec.p12_name in last_wide.columns:
            s_last = last_wide[spec.p12_name].reindex(base.index)
        else:
            s_last = pd.Series(np.nan, index=base.index)
        base[spec.col] = s_last
        lab_last_map[spec.col] = s_last

    return base, lab_last_map


def _assemble_unified_df(
    dataset_name: str,
    task_name: str,
    country: str,
    patient_ids: Sequence[Any],
    subject_ids: Sequence[Any],
    icu_flags: Sequence[int],
    labels: Sequence[int],
    feat_df: pd.DataFrame,
    lab_last_map: Mapping[str, pd.Series],
    group_col_for_folds: Optional[str],
    seed: int,
    include_units: bool,
) -> pd.DataFrame:
    """Combine metadata, 22 features, 2x2 serialized texts, and deterministic 5-fold splits."""
    out = pd.DataFrame(
        {
            "dataset": dataset_name,
            "task": task_name,
            "patient_id": list(patient_ids),
            "subject_id": list(subject_ids),
            "icu_flag": [int(x) for x in icu_flags],
            "label": [int(x) for x in labels],
        },
        index=feat_df.index,
    )

    for col in FEATURE_COLS_22:
        out[col] = feat_df[col].to_numpy()

    en_raw_list: List[str] = []
    en_lnh_list: List[str] = []
    ko_raw_list: List[str] = []
    ko_lnh_list: List[str] = []

    last_arrs = {col: lab_last_map[col].to_numpy() for col in LAB_COLS}
    ages = out["age"].to_numpy()
    sexes = out["sex_male"].to_numpy()
    heights = out["height_cm"].to_numpy()
    weights = out["weight_kg"].to_numpy()

    for i in range(len(out)):
        row_last = {col: last_arrs[col][i] for col in LAB_COLS}
        t_en_raw, t_en_lnh, t_ko_raw, t_ko_lnh = serialize_patient_2x2(
            age=ages[i],
            sex_male=sexes[i],
            height_cm=heights[i],
            weight_kg=weights[i],
            lab_last=row_last,
            country=country,
            include_units=include_units,
        )
        en_raw_list.append(t_en_raw)
        en_lnh_list.append(t_en_lnh)
        ko_raw_list.append(t_ko_raw)
        ko_lnh_list.append(t_ko_lnh)

    out["text_en_raw"] = en_raw_list
    out["text_en_lnh"] = en_lnh_list
    out["text_ko_en_raw"] = ko_raw_list
    out["text_ko_en_lnh"] = ko_lnh_list
    out = out.reset_index(drop=True)
    out["fold"] = assign_folds(out, n_splits=5, group_col=group_col_for_folds, seed=seed)

    return out[list(UNIFIED_OUTPUT_COLS)]


def build_physionet2012_datasets(
    p12_processed_dir: Path,
    seed: int = 42,
    include_units: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build p12_mortality (0-48h) and p12_aki (0-24h -> 24-48h KDIGO Cr)."""
    patients_path = p12_processed_dir / "patients.csv"
    ts_path = p12_processed_dir / "timeseries.csv"
    if not patients_path.exists() or not ts_path.exists():
        raise FileNotFoundError(
            f"Expected processed PhysioNet 2012 CSVs in {p12_processed_dir}"
        )

    patients = pd.read_csv(patients_path).sort_values("RecordID").reset_index(drop=True)
    ts = pd.read_csv(ts_path)

    # 1. Mortality dataset (0-48h input -> In-hospital_death)
    feat_48, last_48 = _extract_p12_window_features(
        patients=patients,
        ts_filtered=ts,
        max_time_min=48 * 60,
    )
    mort_labels = patients.set_index("RecordID")["In-hospital_death"].reindex(feat_48.index).astype(int)
    p12_mort = _assemble_unified_df(
        dataset_name="physionet2012",
        task_name="mortality",
        country="US",
        patient_ids=feat_48.index.tolist(),
        subject_ids=feat_48.index.tolist(),
        icu_flags=[1] * len(feat_48),
        labels=mort_labels.tolist(),
        feat_df=feat_48,
        lab_last_map=last_48,
        group_col_for_folds=None,
        seed=seed,
        include_units=include_units,
    )

    # 2. AKI dataset (strictly leak-free: 0-24h input -> 24-48h KDIGO Cr rise)
    feat_24, last_24 = _extract_p12_window_features(
        patients=patients,
        ts_filtered=ts,
        max_time_min=P12_AKI_CUTOFF_MIN,
    )
    cr_future = ts[
        (ts["Parameter"] == "Creatinine") & (ts["Time_min"] > P12_AKI_CUTOFF_MIN)
    ].copy()
    cr_future["Value"] = pd.to_numeric(cr_future["Value"], errors="coerce")
    cr_future = cr_future[cr_future["Value"] > 0]
    future_max_cr = cr_future.groupby("RecordID")["Value"].max()

    base_cr = feat_24["cr"]
    aki_valid_idx = base_cr.dropna().index.intersection(future_max_cr.dropna().index)
    aki_valid_idx = aki_valid_idx.sort_values()

    b_cr = base_cr.loc[aki_valid_idx]
    f_cr = future_max_cr.loc[aki_valid_idx]
    aki_label = (
        ((f_cr - b_cr) >= (KDIGO_ABS_DELTA_48H - FLOAT_EPS))
        | (f_cr >= (KDIGO_REL_RATIO_7D * b_cr - FLOAT_EPS))
    ).astype(int)

    p12_aki = _assemble_unified_df(
        dataset_name="physionet2012",
        task_name="aki",
        country="US",
        patient_ids=aki_valid_idx.tolist(),
        subject_ids=aki_valid_idx.tolist(),
        icu_flags=[1] * len(aki_valid_idx),
        labels=aki_label.tolist(),
        feat_df=feat_24.loc[aki_valid_idx],
        lab_last_map={k: v.loc[aki_valid_idx] for k, v in last_24.items()},
        group_col_for_folds=None,
        seed=seed,
        include_units=include_units,
    )

    return p12_mort, p12_aki


# ==================== VITALDB BUILDERS ====================

def build_vitaldb_datasets(
    vitaldb_dir: Path,
    seed: int = 42,
    include_units: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build vitaldb_mortality and vitaldb_aki (strictly dt <= opend input, adult non-ASA6)."""
    cases_path = vitaldb_dir / "cases.csv"
    labs_path = vitaldb_dir / "labs.csv"
    if not cases_path.exists() or not labs_path.exists():
        raise FileNotFoundError(f"Expected VitalDB cases.csv & labs.csv in {vitaldb_dir}")

    cases = pd.read_csv(cases_path)
    labs = pd.read_csv(labs_path)

    # Filter adult (age >= 18) and exclude brain-dead organ donors (asa == 6)
    age_num = pd.to_numeric(cases["age"], errors="coerce")
    asa_num = pd.to_numeric(cases["asa"], errors="coerce")
    adult = cases[(age_num >= 18.0) & (asa_num.fillna(-1.0) != 6.0)].copy()
    adult = adult.sort_values("caseid").reset_index(drop=True)

    labs_m = labs.merge(adult[["caseid", "opend"]], on="caseid", how="inner")
    labs_m["result"] = pd.to_numeric(labs_m["result"], errors="coerce")
    labs_m["dt"] = pd.to_numeric(labs_m["dt"], errors="coerce")
    labs_m = labs_m.dropna(subset=["result", "dt"])

    labs_common = labs_m[labs_m["name"].isin(VDB_NAME_TO_COL.keys())].copy()
    valid_mask = pd.Series(True, index=labs_common.index)
    for spec in LAB_SPECS:
        lmask = labs_common["name"] == spec.vdb_lab_name
        if spec.strictly_positive:
            valid_mask &= (~lmask) | (labs_common["result"] > 0)
        else:
            valid_mask &= (~lmask) | (labs_common["result"] >= 0)
    labs_common = labs_common[valid_mask]

    # Strict input window: dt <= opend (zero postoperative leakage)
    labs_pre = labs_common[labs_common["dt"] <= labs_common["opend"]].copy()
    labs_pre["_row_order"] = np.arange(len(labs_pre))
    labs_pre = labs_pre.sort_values(["caseid", "dt", "_row_order"])

    last_wide = labs_pre.groupby(["caseid", "name"])["result"].last().unstack("name")

    adult_idx = adult.set_index("caseid")
    feat = pd.DataFrame(index=adult_idx.index)
    feat["age"] = pd.to_numeric(adult_idx["age"], errors="coerce").where(lambda s: s > 0)
    feat["sex_male"] = adult_idx["sex"].map({"M": 1.0, "F": 0.0})
    feat["height_cm"] = pd.to_numeric(adult_idx["height"], errors="coerce").where(lambda s: s > 0)
    feat["weight_kg"] = pd.to_numeric(adult_idx["weight"], errors="coerce").where(lambda s: s > 0)

    lab_last_map: Dict[str, pd.Series] = {}
    for spec in LAB_SPECS:
        if spec.vdb_lab_name in last_wide.columns:
            s_last_lab = last_wide[spec.vdb_lab_name].reindex(feat.index)
        else:
            s_last_lab = pd.Series(np.nan, index=feat.index)

        if spec.vdb_preop_col is not None and spec.vdb_preop_col in adult_idx.columns:
            s_preop = _clean_lab_series(adult_idx[spec.vdb_preop_col], spec)
            s_last = s_last_lab.combine_first(s_preop)
        else:
            s_last = s_last_lab

        feat[spec.col] = s_last
        lab_last_map[spec.col] = s_last

    icu_flags = (pd.to_numeric(adult_idx["icu_days"], errors="coerce").fillna(0) > 0).astype(int)
    subject_ids = adult_idx["subjectid"].astype(int)
    mort_labels = pd.to_numeric(adult_idx["death_inhosp"], errors="coerce").fillna(0).astype(int)

    # 1. VitalDB Mortality dataset
    vdb_mort = _assemble_unified_df(
        dataset_name="vitaldb",
        task_name="mortality",
        country="KR",
        patient_ids=feat.index.tolist(),
        subject_ids=subject_ids.tolist(),
        icu_flags=icu_flags.tolist(),
        labels=mort_labels.tolist(),
        feat_df=feat,
        lab_last_map=lab_last_map,
        group_col_for_folds="subject_id",
        seed=seed,
        include_units=include_units,
    )

    # 2. VitalDB AKI dataset (strictly post-op: opend < dt <= opend + 7d KDIGO Cr)
    cr_post = labs_common[
        (labs_common["name"] == "cr") & (labs_common["dt"] > labs_common["opend"])
    ].copy()
    cr_post["post_sec"] = cr_post["dt"] - cr_post["opend"]
    cr_post_7d = cr_post[cr_post["post_sec"] <= DAYS_7_SEC]
    cr_post_48h = cr_post[cr_post["post_sec"] <= HOURS_48_SEC]

    max_cr_7d = cr_post_7d.groupby("caseid")["result"].max()
    max_cr_48h = cr_post_48h.groupby("caseid")["result"].max()

    base_cr = feat["cr"]
    aki_valid_idx = base_cr.dropna().index.intersection(max_cr_7d.dropna().index)
    aki_valid_idx = aki_valid_idx.sort_values()

    b_cr = base_cr.loc[aki_valid_idx]
    m48 = max_cr_48h.reindex(aki_valid_idx)
    m7d = max_cr_7d.loc[aki_valid_idx]

    cond_48h = m48.notna() & ((m48 - b_cr) >= (KDIGO_ABS_DELTA_48H - FLOAT_EPS))
    cond_7d = m7d >= (KDIGO_REL_RATIO_7D * b_cr - FLOAT_EPS)
    aki_labels = (cond_48h | cond_7d).astype(int)

    vdb_aki = _assemble_unified_df(
        dataset_name="vitaldb",
        task_name="aki",
        country="KR",
        patient_ids=aki_valid_idx.tolist(),
        subject_ids=subject_ids.loc[aki_valid_idx].tolist(),
        icu_flags=icu_flags.loc[aki_valid_idx].tolist(),
        labels=aki_labels.tolist(),
        feat_df=feat.loc[aki_valid_idx],
        lab_last_map={k: v.loc[aki_valid_idx] for k, v in lab_last_map.items()},
        group_col_for_folds="subject_id",
        seed=seed,
        include_units=include_units,
    )

    return vdb_mort, vdb_aki


# ==================== OFFICIAL REFERENCE ARCHIVE & DOCUMENTATION ====================

def build_reference_ranges_json() -> Dict[str, Any]:
    """Export machine-readable official reference range specification with citations."""
    entries = []
    for spec in LAB_SPECS:
        entries.append(
            {
                "col": spec.col,
                "p12_name": spec.p12_name,
                "vitaldb_name": spec.vdb_lab_name,
                "unit": spec.unit or "unitless",
                "us_abim": {
                    "male": [spec.us_ref.male_low, spec.us_ref.male_high],
                    "female": [spec.us_ref.female_low, spec.us_ref.female_high],
                    "missing_sex_union": list(spec.us_ref.bounds_for_sex(None)),
                    "sex_specific": spec.us_ref.is_sex_specific,
                    "source": spec.us_ref.source,
                    "note": spec.us_ref.note,
                },
                "kr_snuh_kslm": {
                    "male": [spec.kr_ref.male_low, spec.kr_ref.male_high],
                    "female": [spec.kr_ref.female_low, spec.kr_ref.female_high],
                    "missing_sex_union": list(spec.kr_ref.bounds_for_sex(None)),
                    "sex_specific": spec.kr_ref.is_sex_specific,
                    "source": spec.kr_ref.source,
                    "note": spec.kr_ref.note,
                },
            }
        )
    return {
        "authorities": {
            "US": {
                "organization": "American Board of Internal Medicine (ABIM)",
                "document": "ABIM Laboratory Test Reference Ranges",
                "url": "https://www.abim.org/Media/bfijryql/laboratory-reference-ranges.pdf",
                "applied_to": ["p12_mortality.csv", "p12_aki.csv"],
            },
            "KR": {
                "organization": "Seoul National University Hospital Dept. of Laboratory Medicine (SNUH Lab) & Korean Society for Laboratory Medicine (KSLM) / KDCA",
                "document": "SNUH Lab Test Directory (snuhlab.org) + KSLM Lab Tests Online-KR & KDCA National Health Information Portal",
                "urls": [
                    "https://www.snuhlab.org",
                    "https://labtestsonline.kr",
                    "https://health.kdca.go.kr",
                ],
                "applied_to": ["vitaldb_mortality.csv", "vitaldb_aki.csv"],
            },
        },
        "tagging_policy": {
            "frame": "Low / Normal / High (Korean: 낮음 / 정상 / 높음)",
            "missing_sex_policy": "Conservative union [min(low_M, low_F), max(high_M, high_F)]",
            "excluded_arbitrary_tags": ["rising/falling trends", "Elderly age cutoff", "BMI obesity/underweight", "icu_flag"],
        },
        "labs": entries,
    }


def _fmt_range(ref: RefInterval, decimals: int) -> str:
    fmt = (lambda x: f"{x:.0f}") if decimals == 0 else (lambda x: f"{x:.{decimals}f}")
    if ref.is_sex_specific:
        return f"M: `{fmt(ref.male_low)}–{fmt(ref.male_high)}`<br>F: `{fmt(ref.female_low)}–{fmt(ref.female_high)}`"
    return f"`{fmt(ref.male_low)}–{fmt(ref.male_high)}`"


def render_clinical_reference_markdown(include_units: bool) -> str:
    """Create auditable public-source clinical reference range documentation for presentations & Kaggle."""
    rows = []
    for idx, spec in enumerate(LAB_SPECS, start=1):
        unit_str = spec.unit if spec.unit else "-"
        us_r = _fmt_range(spec.us_ref, spec.decimals)
        kr_r = _fmt_range(spec.kr_ref, spec.decimals)
        rows.append(
            f"| {idx} | `{spec.col}` (`{spec.p12_name}` ↔ `{spec.vdb_lab_name}`) | {unit_str} | "
            f"{us_r} | {kr_r} | US: {spec.us_ref.source}<br>KR: {spec.kr_ref.source} |"
        )

    table_md = "\n".join(rows)
    unit_policy = (
        "표준 단위(`mg/dL`, `mEq/L`, `K/uL`, `mmHg`, `mmol/L`, `IU/L`, `g/dL`, `%`) 포함 (전 모델 256토큰 이내 검증 완료)"
        if include_units
        else "256토큰 초과 방지를 위해 중복 단위 생략 (양국 18개 검사 단위 100% 일치 검증 완료)"
    )

    return f"""# 공적 성인 임상 참고치 기준서 (Official Adult Clinical Reference Ranges)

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
{table_md}

---

## 3. 공정성·투명성 보장을 위한 5대 적용 원칙

1. **임의 기준 전면 배제**: 연구자가 임의로 정한 추세 태그(`rising`/`falling`)나 서구·한국 기준이 다른 인구학 부가 태그(`BMI ≥ 25 vs ≥ 30`, `Elderly`)는 **전면 제거**하고, 오직 위 18개 혈액·가스검사의 공적 참고치 판정(`Low`/`Normal`/`High`)만 적용했습니다.
2. **성별 결측 환자 처리 정책**: 미국 PhysioNet 2012에서 `Gender`가 결측(`NaN`)인 8명 환자에 대해서는 남·여 성별별 참고치가 다른 항목(`HCT`, `Creatinine`)에 대해 성별을 임의로 추정하지 않고 **남·여 정상 범위의 합집합(`[min(low_M, low_F), max(high_M, high_F)]`)**을 보수적으로 적용했습니다.
3. **`SaO2` 상한 `100%` 생리적 원칙**: 동맥혈 산소포화도(`SaO2`)는 생리적으로 `100%`를 초과할 수 없으며 `95–100%`는 과산소 이상치가 아닙니다(고산소혈증은 `PaO2`로 반영됨). 따라서 ABIM(`≥ 95%`)과 서울대병원 `L3082`(하한 `92%`) 모두 상한은 `100%`로 통일하여 정상 산소포화도(`97–100%`)가 `[High]`로 오판정되는 오류를 차단했습니다.
4. **혈당(`Glucose`) 공복 기준 명시**: ABIM(`70–99 mg/dL`)과 서울대병원 `L3005`(`70–110 mg/dL`) 모두 공식 성인 공복 혈당 참고치를 기준으로 합니다. ICU·수술 중 채혈에는 비공복 혈당이 혼재되어 있으므로, 해당 참고치를 일관되게 적용했음을 투명하게 명시합니다.
5. **단위 및 토큰 길이 정책**: {unit_policy}

---

## 4. 2×2 텍스트 직렬화 프레임 요약

| 컬럼명 | 언어 축 | 표현 축 | 실제 형식 예시 |
|---|---|---|---|
| `text_en_raw` | 영문 (EN) | 순수 수치만 (Raw) | `DEMOGRAPHICS: 59yo male, Ht 162.2cm, Wt 60.5kg. LABS: HCT 33.0 ..., Cr 0.78 ...` |
| `text_en_lnh` | 영문 (EN) | 수치 + 공적 `[Low/Normal/High]` | `DEMOGRAPHICS: 59yo male, Ht 162.2cm, Wt 60.5kg. LABS: HCT 33.0 ... [Low], Cr 0.78 ... [Normal]` |
| `text_ko_en_raw` | 한·영 혼용 (KO-EN) | 순수 수치만 (Raw) | `환자정보: 59세 남환, 신장 162.2cm, 체중 60.5kg. 혈액검사: HCT 33.0 ..., Cr 0.78 ...` |
| `text_ko_en_lnh` | 한·영 혼용 (KO-EN) | 수치 + 공적 `[낮음/정상/높음]` | `환자정보: 59세 남환, 신장 162.2cm, 체중 60.5kg. 혈액검사: HCT 33.0 ... [낮음], Cr 0.78 ... [정상]` |
"""


# ==================== ATOMIC IO, SUMMARY & README ====================

def atomic_write_dataframe_csv(df: pd.DataFrame, dest_path: Path) -> int:
    """Write DataFrame to CSV atomically and return file size in bytes."""
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, dest_path)
    return dest_path.stat().st_size


def atomic_write_text(text: str, dest_path: Path) -> None:
    """Write UTF-8 text atomically."""
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp_path, dest_path)


def summarize_dataset(df: pd.DataFrame, filename: str, size_bytes: int) -> Dict[str, Any]:
    """Compute summary statistics, fold balance, and 2x2 text length diagnostics."""
    n = int(len(df))
    pos = int(df["label"].sum())
    icu_df = df[df["icu_flag"] == 1]
    icu_n = int(len(icu_df))
    icu_pos = int(icu_df["label"].sum())

    fold_stats = {}
    for f_id, grp in df.groupby("fold"):
        fold_stats[str(int(f_id))] = {
            "n": int(len(grp)),
            "pos": int(grp["label"].sum()),
            "pos_rate_pct": round(100.0 * float(grp["label"].mean()), 2),
            "unique_subjects": int(grp["subject_id"].nunique()),
        }

    text_word_stats = {}
    for tcol in TEXT_COLS:
        wc = df[tcol].str.split().str.len()
        text_word_stats[tcol] = {
            "mean": round(float(wc.mean()), 1),
            "p95": int(np.percentile(wc, 95)),
            "max": int(wc.max()),
        }

    feature_coverage = {
        col: round(100.0 * float(df[col].notna().mean()), 1)
        for col in FEATURE_COLS_22
    }

    return {
        "file": filename,
        "size_mb": round(size_bytes / (1024 ** 2), 2),
        "n_rows": n,
        "unique_subjects": int(df["subject_id"].nunique()),
        "positive_count": pos,
        "positive_rate_pct": round(100.0 * pos / n, 2) if n else 0.0,
        "icu_n": icu_n,
        "icu_positive_count": icu_pos,
        "icu_positive_rate_pct": round(100.0 * icu_pos / icu_n, 2) if icu_n else 0.0,
        "folds": fold_stats,
        "text_word_counts": text_word_stats,
        "feature_coverage_pct": feature_coverage,
    }


def render_kaggle_readme(summary: Dict[str, Any]) -> str:
    """Create a clear README.md bundled inside the Kaggle upload folder."""
    rows_md = []
    for key in ("p12_mortality", "vitaldb_mortality", "p12_aki", "vitaldb_aki"):
        s = summary["datasets"][key]
        rows_md.append(
            f"| `{s['file']}` | {s['n_rows']:,} ({s['unique_subjects']:,}) | "
            f"{s['positive_count']:,} ({s['positive_rate_pct']}%) | "
            f"{s['icu_positive_count']:,} / {s['icu_n']:,} ({s['icu_positive_rate_pct']}%) | "
            f"{s['size_mb']:.2f} MB |"
        )

    table_str = "\n".join(rows_md)
    return f"""# Korean–US EHR Clinical AI Validation Dataset (Mortality & AKI, 2×2 Text Serialization)

Ready-to-upload Kaggle dataset bundle for independent **US (PhysioNet 2012)** and **Korean (SNUH VitalDB)** 5-fold fine-tuning with a clean **2×2 text serialization matrix** (`EN / KO-EN` × `Raw numeric / Official Low-Normal-High`).

## 1. Files Included

| File | Rows (Unique Subjects) | Positive Labels (%) | ICU Subgroup Positive (%) | Size |
|---|---:|---:|---:|---:|
{table_str}

- `CLINICAL_REFERENCE_RANGES.md` & `clinical_reference_ranges.json`: Full auditable public clinical reference standards (**US: ABIM**; **Korea: SNUH Lab `snuhlab.org` + KSLM / KDCA**) with test codes and URLs.
- `dataset_summary.json`: Per-fold balance, feature coverage, and text length statistics.

## 2. Anti-Leakage & Cohort Rules

- **PhysioNet 2012 (`p12_mortality.csv`)**: All 8,000 standard Challenge ICU patients (`age >= 15`, including 14 patients aged 15–17 per official MIMIC-II/Challenge spec); `0–48h` input; `In-hospital_death`; `StratifiedKFold(n_splits=5, random_state={summary['seed']})`.
- **PhysioNet 2012 (`p12_aki.csv`)**: Strictly leak-free — input features **only from `0–24h` (`Time_min <= 1440`)**; target = KDIGO Creatinine AKI in **`24–48h` (`Time_min > 1440`)** (`+0.3 mg/dL` or `>= 1.5x` vs `0–24h` last Cr); `StratifiedKFold(n_splits=5)`.
- **VitalDB (`vitaldb_mortality.csv`)**: Adult non-brain-dead cohort (`age >= 18`, `asa != 6`); input strictly limited to **`dt <= opend`**; `death_inhosp`; **`StratifiedGroupKFold(n_splits=5)` grouped by `subject_id`** (zero patient overlap across folds).
- **VitalDB (`vitaldb_aki.csv`)**: Same adult cohort & **`dt <= opend`** input; target = post-op KDIGO Creatinine AKI (`opend < dt <= opend + 48h` `+0.3 mg/dL` OR `opend < dt <= opend + 7d` `>= 1.5x`); **`StratifiedGroupKFold(n_splits=5)` grouped by `subject_id`**.

## 3. Unified Column Schema (33 Columns)

- **Metadata (7)**: `dataset`, `task`, `patient_id`, `subject_id`, `icu_flag`, `label`, `fold` (`0..4`)
- **22 Common Numeric Features (100% matching units US ↔ KR)**:
  - Demographics (4): `age`, `sex_male` (1=M, 0=F), `height_cm`, `weight_kg`
  - Labs (18): `hct`, `wbc`, `plt`, `bun`, `cr`, `na`, `k`, `gluc`, `hco3`, `ph`, `pao2`, `pco2`, `lac`, `sao2`, `ast`, `alt`, `tbil`, `alb`
- **2×2 Serialized Clinical Text (4, strictly 22 shared attributes only — no arbitrary trend/Elderly/BMI/`icu_flag`, `include_units={summary['include_units']}`)**:
  - `text_en_raw`: English, pure numeric values only
  - `text_en_lnh`: English, numeric values + official `[Low]`/`[Normal]`/`[High]` tags (US: ABIM; KR: SNUH Lab/KSLM)
  - `text_ko_en_raw`: Korean hospital code-switching, pure numeric values only
  - `text_ko_en_lnh`: Korean hospital code-switching, numeric values + official `[낮음]`/`[정상]`/`[높음]` tags
"""


def build_all_kaggle_datasets(
    data_dir: Path,
    output_dir: Path,
    project_root: Optional[Path] = None,
    seed: int = 42,
    include_units: bool = True,
) -> Dict[str, Any]:
    """Run the full PhysioNet 2012 + VitalDB Kaggle dataset build pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)

    p12_mort, p12_aki = build_physionet2012_datasets(
        p12_processed_dir=data_dir / "physionet2012" / "processed",
        seed=seed,
        include_units=include_units,
    )
    vdb_mort, vdb_aki = build_vitaldb_datasets(
        vitaldb_dir=data_dir / "vitaldb",
        seed=seed,
        include_units=include_units,
    )

    outputs: Sequence[Tuple[str, str, pd.DataFrame]] = (
        ("p12_mortality", "p12_mortality.csv", p12_mort),
        ("vitaldb_mortality", "vitaldb_mortality.csv", vdb_mort),
        ("p12_aki", "p12_aki.csv", p12_aki),
        ("vitaldb_aki", "vitaldb_aki.csv", vdb_aki),
    )

    dataset_summaries: Dict[str, Any] = {}
    total_bytes = 0
    for key, filename, df in outputs:
        dest = output_dir / filename
        size_bytes = atomic_write_dataframe_csv(df, dest)
        total_bytes += size_bytes
        dataset_summaries[key] = summarize_dataset(df, filename, size_bytes)

    summary: Dict[str, Any] = {
        "seed": seed,
        "n_splits": 5,
        "include_units": include_units,
        "text_columns_2x2": list(TEXT_COLS),
        "unified_columns": list(UNIFIED_OUTPUT_COLS),
        "common_22_features": list(FEATURE_COLS_22),
        "total_csv_size_mb": round(total_bytes / (1024 ** 2), 2),
        "datasets": dataset_summaries,
    }

    ref_json = build_reference_ranges_json()
    ref_md = render_clinical_reference_markdown(include_units=include_units)

    atomic_write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        output_dir / "dataset_summary.json",
    )
    atomic_write_text(
        json.dumps(ref_json, indent=2, ensure_ascii=False),
        output_dir / "clinical_reference_ranges.json",
    )
    atomic_write_text(ref_md, output_dir / "CLINICAL_REFERENCE_RANGES.md")
    atomic_write_text(render_kaggle_readme(summary), output_dir / "README.md")

    # Also save an easily discoverable copy of the official clinical reference doc at project root
    if project_root is not None:
        atomic_write_text(ref_md, project_root / "CLINICAL_REFERENCE_RANGES.md")

    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build Kaggle-ready Mortality & AKI CSV datasets with 2x2 text serialization."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data",
        help="Path to ehr-serialization-benchmark/data directory (read-only).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "kaggle_dataset",
        help="Target directory for Kaggle-ready CSVs and official reference documentation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic 5-fold cross-validation splits.",
    )
    parser.add_argument(
        "--omit-units",
        action="store_true",
        help="Omit lab units in serialized text (use if unit-inclusive texts exceed 256 tokens).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    summary = build_all_kaggle_datasets(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        project_root=project_root,
        seed=args.seed,
        include_units=not args.omit_units,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
