"""Generate visual-first chart suite for speech PPTX following updated Suggestion.md.

Generates clean, data-verified PNG figures into ehr-serialization-benchmark/ppt_for_speech/figures/:
  - 03_p12_visual.png                  (Slide 3: P12 ICU unit mix, timeline & positivity)
  - 04_vitaldb_visual.png              (Slide 4: VitalDB pre-op timeline, split & positivity)
  - 05_why_aki_visual.png              (Slide 5: Positive cases per fold & positivity rates)
  - 06_common_22_visual.png            (Slide 6: 22 common clinical features visual map)
  - 07_kr_models_visual.png            (Slide 7: Korean bilingual models & KO-EN UNK/token stats)
  - 08_us_110m_visual.png              (Slide 8: Overseas 110M clinical models comparison diagram)
  - 09_gatortron_scale_visual.png      (Slide 9: GatorTron 345M scale/corpus & confounding diagram)
  - 10_five_models_bar.png             (Slide 10: 5 models parameter scale & role chart)
  - 13_serialization_tokens_visual.png (Slide 13: Token length & character/digit split comparison)
  - 14_experiment_matrix.png           (Slide 14: Actual executed experiment matrix grid — 68 runs)
  - 15_metrics_comparison_visual.png   (Slide 15: AUROC vs AP baseline & Paired vs Cross-cohort)
  - 16_bootstrap_holm_visual.png       (Slide 16: Paired bootstrap B=2,000 + Holm & legend guide)
  - 17_mortality_5model_3track_oof.png (Slide 17: Mortality P12/VitalDB 5-model x 3-track + KO-EN)
  - 18_aki_5model_3track_oof.png       (Slide 18: AKI P12/VitalDB identical layout/axes)
  - 19_vitaldb_kr_en_vs_koen.png       (Slide 19: VitalDB Korean 2 models EN vs KO-EN + Forest CI)
  - 20_mortality_vs_aki_slope.png      (Slide 20: Cohort order contrast P12 vs VitalDB slope chart)
  - 22_aki_spearman_dotplot.png        (Slide 22: Sorted Spearman rho dot plot for AKI features)
  - 23_ablation_delta_ap_heatmap.png   (Slide 23: 5-model x 22-feature ablation delta AP heatmap)
  - 24_aki_missingness_dumbbell.png    (Slide 24: Feature missingness dumbbell + complete-22 rate)
  - 25_ht_wt_model_sensitivity.png     (Slide 25: Low univariate rho vs model-specific Ht/Wt delta AP)
  - 26_lnh_vs_raw_forest.png           (Slide 26: EN_LNH - EN_RAW delta AUROC & delta AP forest plot)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STATS = RESULTS / "stats_paired_bootstrap"
KAGGLE_DIR = ROOT / "kaggle_dataset"
GENHPF_DIR = ROOT / "genhpf_dataset"
OUT_DIR = ROOT / "ppt_for_speech" / "figures"

MODEL_ORDER: List[str] = [
    "bi_biobert",
    "bi_km_bert",
    "bio_clinicalbert",
    "core_outcome",
    "gatortron_base",
]
BILINGUAL_ORDER: List[str] = ["bi_biobert", "bi_km_bert"]

MODEL_SHORT: Dict[str, str] = {
    "bi_biobert": "bi-BioBERT",
    "bi_km_bert": "bi-KM-BERT",
    "bio_clinicalbert": "Bio_ClinicalBERT",
    "core_outcome": "CORe",
    "gatortron_base": "GatorTron",
}

MODEL_LABELS: Dict[str, str] = {
    "bi_biobert": "bi-BioBERT\n(국내 120.6M)",
    "bi_km_bert": "bi-KM-BERT\n(국내 120.6M)",
    "bio_clinicalbert": "Bio_ClinicalBERT\n(해외 110M)",
    "core_outcome": "CORe\n(해외 110M)",
    "gatortron_base": "GatorTron\n(대형 345M)",
}

FEATURE_COLS: List[str] = [
    "age", "sex_male", "height_cm", "weight_kg",
    "hct", "wbc", "plt",
    "bun", "cr", "na", "k", "gluc",
    "ast", "alt", "tbil", "alb",
    "ph", "pao2", "pco2", "hco3", "sao2", "lac",
]

FEATURE_KO: Dict[str, str] = {
    "age": "연령 (Age)",
    "sex_male": "성별 (Sex)",
    "height_cm": "키 (Height)",
    "weight_kg": "몸무게 (Weight)",
    "hct": "HCT",
    "wbc": "WBC",
    "plt": "PLT",
    "bun": "BUN",
    "cr": "Creatinine",
    "na": "Na",
    "k": "K",
    "gluc": "Glucose",
    "ast": "AST",
    "alt": "ALT",
    "tbil": "Total Bilirubin",
    "alb": "Albumin",
    "ph": "pH",
    "pao2": "PaO2",
    "pco2": "PaCO2",
    "hco3": "HCO3-",
    "sao2": "SaO2",
    "lac": "Lactate",
}

DEMO_SET = {"age", "sex_male", "height_cm", "weight_kg"}

EN_TRACKS: List[str] = ["EN_RAW", "EN_LNH", "GENHPF"]
KO_TRACKS: List[str] = ["KO_EN_RAW", "KO_EN_LNH"]

TRACK_META: Dict[str, Tuple[str, str]] = {
    "EN_RAW": ("EN_RAW (단순 직렬화)", "#2475a5"),
    "EN_LNH": ("EN_LNH (참고치 tag)", "#2e8b57"),
    "GENHPF": ("GenHPF (자릿수 분리)", "#c65856"),
    "KO_EN_RAW": ("KO_EN_RAW (혼용 단순)", "#6c5ce7"),
    "KO_EN_LNH": ("KO_EN_LNH (혼용 tag)", "#d97706"),
}

INK = "#162836"
MUTED = "#4a6070"
GRID_COLOR = "#e2e8f0"


def configure_fonts() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Malgun Gothic", "Segoe UI Symbol", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 220,
            "savefig.dpi": 220,
        }
    )


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor("#ffffff")
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")


def p_stars(p_val: float) -> str:
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return ""


def load_verified_measures() -> Tuple[
    Dict[Tuple[str, str, str], Tuple[np.ndarray, float]],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    singles = pd.read_csv(STATS / "single_model_ci.csv")
    axis1 = pd.read_csv(STATS / "axis1_model_comparison.csv")
    axis2 = pd.read_csv(STATS / "axis2_track_comparison.csv")

    measures: Dict[Tuple[str, str, str], Tuple[np.ndarray, float]] = {}
    for row in singles.itertuples():
        oof_path = RESULTS / row.model_key / f"oof_{row.model_key}_{row.dataset}__{row.track}.csv"
        frame = pd.read_csv(oof_path, usecols=["fold", "y_true", "y_logit"], float_precision="round_trip")
        folds = frame.groupby("fold", sort=True)
        fold_vals = np.asarray([roc_auc_score(g.y_true, g.y_logit) for _, g in folds], dtype=float)
        pooled_val = float(roc_auc_score(frame.y_true, frame.y_logit))
        np.testing.assert_allclose(
            [float(np.mean(fold_vals)), pooled_val],
            [float(row.fold_auroc_mean), float(row.auroc)],
            rtol=0.0,
            atol=1e-10,
        )
        measures[(str(row.dataset), str(row.model_key), str(row.track))] = (fold_vals, pooled_val)
    return measures, singles, axis1, axis2


# ----------------------------------------------------------------------
# Slides 3, 4, 5, 6: Cohort & Design Visuals
# ----------------------------------------------------------------------
def plot_03_p12() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.25})

    # Left: 4 ICU Units
    units = ["내과계 ICU\n(MICU)", "외과계 ICU\n(SICU)", "심장수술회복\n(CSRU)", "심장내과 ICU\n(CCU)"]
    pcts = [36.5, 28.2, 20.7, 14.6]
    counts = [2917, 2260, 1656, 1167]
    colors = ["#1e4e79", "#2475a5", "#3b9ab2", "#68b0ab"]
    y = np.arange(len(units))[::-1]
    style_ax(ax1, "x")
    bars = ax1.barh(y, pcts, height=0.56, color=colors, edgecolor="none", zorder=3)
    for b, pct, cnt in zip(bars, pcts, counts):
        ax1.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{pct:.1f}% ({cnt:,}명)", va="center", fontsize=9.5, fontweight="bold", color=INK)
    ax1.set_yticks(y)
    ax1.set_yticklabels(units, fontsize=9.8, color=INK, fontweight="bold")
    ax1.set_xlim(0, 48)
    ax1.set_xlabel("입실 환자 구성 비율 (%)", fontsize=9.5, color=MUTED)
    ax1.set_title("미국 성인 중환자실 4개 분과 구성 (총 8,000명)", fontsize=11.2, fontweight="bold", color=INK, loc="left", pad=10)

    # Right: Task sample & positivity + time window
    style_ax(ax2, "x")
    tasks = ["원내 사망\n(0–48h 입력 → 원내 사망)", "KDIGO AKI\n(0–24h 입력 → 24–48h AKI)"]
    neg = [8000 - 1122, 7648 - 1037]
    pos = [1122, 1037]
    rates = ["14.03%", "13.56%"]
    yt = np.array([1.0, 0.0])
    ax2.barh(yt, neg, height=0.45, color="#dce7f2", label="음성 사례", zorder=2)
    ax2.barh(yt, pos, left=neg, height=0.45, color="#c65856", label="양성 사례", zorder=3)
    for yi, n_tot, p_cnt, rt in zip(yt, [8000, 7648], pos, rates):
        ax2.text(n_tot + 120, yi, f"총 {n_tot:,}명\n양성 {p_cnt:,}건 ({rt})", va="center", fontsize=9.6, fontweight="bold", color=INK)
    ax2.set_yticks(yt)
    ax2.set_yticklabels(tasks, fontsize=9.6, color=INK, fontweight="bold")
    ax2.set_xlim(0, 10200)
    ax2.set_xlabel("분석 표본 수 (명)", fontsize=9.5, color=MUTED)
    ax2.set_title("과제별 실제 분석 표본 수와 양성 비율", fontsize=11.2, fontweight="bold", color=INK, loc="left", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=9.0)

    fig.subplots_adjust(left=0.11, right=0.98, top=0.87, bottom=0.16)
    fig.savefig(OUT_DIR / "03_p12_visual.png", dpi=220)
    plt.close(fig)


def plot_04_vitaldb() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.1, 1.1], "wspace": 0.24})

    # Left: Visual timeline & leak-free split diagram
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6)
    ax1.axis("off")
    ax1.set_title("수술 시점 기준 입력 차단 및 환자 단위 분할", fontsize=11.2, fontweight="bold", color=INK, loc="left", pad=10)

    boxes = [
        (0.2, 3.5, 4.1, 1.6, "#eef8f8", "#1b6b7b", "수술 전 90일 ~ 마취·수술 중\n(dt <= opend)\n[입력 허용 구간]\n(수술 전 표준 혈액검사 패널)"),
        (4.6, 3.5, 2.2, 1.6, "#fff8eb", "#c26a1b", "수술 종료\n(opend)\n컷오프 기준선"),
        (7.1, 3.5, 2.7, 1.6, "#fef2f2", "#b84442", "수술 후 병동·ICU\n(dt > opend)\n[입력 전면 제외]\n(예측 타겟 판정 구간)"),
        (0.2, 0.7, 9.6, 2.0, "#f0f6fc", "#2475a5", "환자 단위 그룹 분할 (subject_id Group 5-Fold CV)\n동일 환자의 재수술 기록이 학습과 검증 fold에 나뉘지 않도록 묶어 누수 차단"),
    ]
    for bx, by, bw, bh, fc, ec, txt in boxes:
        patch = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.12,rounding_size=0.18", facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax1.add_patch(patch)
        ax1.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=8.9, color=INK, fontweight="bold")

    # Right: VitalDB sample & positivity contrast
    style_ax(ax2, "x")
    tasks = ["원내 사망\n(6,045명 · 6,318건)", "술후 KDIGO AKI\n(4,041명 · 4,224건)"]
    neg = [6318 - 52, 4224 - 287]
    pos = [52, 287]
    rates = ["0.82% (52건 · 희소)", "6.79% (287건)"]
    yt = np.array([1.0, 0.0])
    ax2.barh(yt, neg, height=0.45, color="#dceee9", label="음성 사례", zorder=2)
    ax2.barh(yt, pos, left=neg, height=0.45, color="#d97706", label="양성 사례", zorder=3)
    for yi, n_tot, rt in zip(yt, [6318, 4224], rates):
        ax2.text(n_tot + 110, yi, f"총 {n_tot:,}건\n양성 {rt}", va="center", fontsize=9.5, fontweight="bold", color=INK)
    ax2.set_yticks(yt)
    ax2.set_yticklabels(tasks, fontsize=9.6, color=INK, fontweight="bold")
    ax2.set_xlim(0, 8450)
    ax2.set_xlabel("분석 표본 수 (수술 건수)", fontsize=9.5, color=MUTED)
    ax2.set_title("과제별 실제 분석 표본 수와 양성 비율", fontsize=11.2, fontweight="bold", color=INK, loc="left", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=9.0)

    fig.subplots_adjust(left=0.04, right=0.98, top=0.87, bottom=0.16)
    fig.savefig(OUT_DIR / "04_vitaldb_visual.png", dpi=220)
    plt.close(fig)


def plot_05_why_aki() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.15), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.25})

    labels = ["P12 사망\n(n=8,000)", "P12 AKI\n(n=7,648)", "VitalDB 사망\n(n=6,318)", "VitalDB AKI\n(n=4,224)"]
    per_fold = [1122 / 5.0, 1037 / 5.0, 52 / 5.0, 287 / 5.0]
    rates = [14.03, 13.56, 0.82, 6.79]
    cols = ["#2475a5", "#3b9ab2", "#d97706", "#2e8b57"]

    style_ax(ax1, "y")
    x = np.arange(len(labels))
    bars1 = ax1.bar(x, per_fold, width=0.52, color=cols, zorder=3)
    for b, val, tot in zip(bars1, per_fold, [1122, 1037, 52, 287]):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 5, f"~{val:.0f}건/fold\n(총 {tot:,}건)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.3, fontweight="bold", color=INK)
    ax1.set_ylim(0, 275)
    ax1.set_ylabel("검증 Fold 1개당 평균 양성 건수", fontsize=9.5, color=MUTED)
    ax1.set_title("왜 AKI를 보완 과제로 추가했나? (Fold당 양성 사례 수)", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)
    ax1.annotate("양성 5.5배 확보\n(사망 과제는 유지)", xy=(3, 62), xytext=(2.05, 145),
                 arrowprops={"arrowstyle": "->", "color": "#1b6b7b", "lw": 1.5},
                 fontsize=9.2, fontweight="bold", color="#1b6b7b",
                 bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eef8f8", "edgecolor": "#1b6b7b"})

    style_ax(ax2, "y")
    bars2 = ax2.bar(x, rates, width=0.52, color=cols, zorder=3)
    for b, rt in zip(bars2, rates):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{rt:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.3, fontweight="bold", color=INK)
    ax2.set_ylim(0, 17.5)
    ax2.set_ylabel("실제 분석 표본 기준 양성률 (%)", fontsize=9.5, color=MUTED)
    ax2.set_title("과제별 기저 양성률 (= AP 해석의 무작위 기준선)", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.16)
    fig.savefig(OUT_DIR / "05_why_aki_visual.png", dpi=220)
    plt.close(fig)


def plot_06_common_22() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 4.15))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    groups = [
        ("인구통계 · 신체계측 (4)", "#2475a5", "#f0f6fc", ["Age (세 / yr)", "Sex (성별)", "Height (cm)", "Weight (kg)"]),
        ("일반혈액 CBC (3)", "#1b6b7b", "#eef8f8", ["HCT (%)", "WBC (K/uL)", "PLT (K/uL)"]),
        ("신기능 · 전해질 · 대사 (5)", "#2e8b57", "#eefaf2", ["BUN (mg/dL)", "Creatinine (mg/dL)", "Na (mEq/L)", "K (mEq/L)", "Glucose (mg/dL)"]),
        ("간기능 · 혈장단백 (4)", "#6c5ce7", "#f5f3ff", ["AST (IU/L)", "ALT (IU/L)", "Total Bilirubin (mg/dL)", "Albumin (g/dL)"]),
        ("동맥혈가스 · 젖산 (6)", "#c26a1b", "#fff8eb", ["pH (-)", "PaO2 (mmHg)", "PaCO2 (mmHg)", "HCO3- (mEq/L)", "SaO2 (%)", "Lactate (mmol/L)"]),
    ]
    w = 2.26
    gap = 0.18
    for i, (gtitle, ec, fc, items) in enumerate(groups):
        gx = 0.1 + i * (w + gap)
        card = FancyBboxPatch((gx, 0.95), w, 3.25, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(card)
        hdr = FancyBboxPatch((gx, 3.68), w, 0.52, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor=ec, edgecolor=ec, linewidth=1.0)
        ax.add_patch(hdr)
        ax.text(gx + w / 2, 3.94, gtitle, ha="center", va="center", fontsize=9.3, fontweight="bold", color="white")
        for j, it in enumerate(items):
            iy = 3.26 - j * 0.40
            pill = FancyBboxPatch((gx + 0.12, iy - 0.14), w - 0.24, 0.30, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="white", edgecolor="#cbd5e1", linewidth=0.8)
            ax.add_patch(pill)
            ax.text(gx + w / 2, iy + 0.01, it, ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)

    warn = FancyBboxPatch((0.1, 0.10), 12.0, 0.62, boxstyle="round,pad=0.05,rounding_size=0.12", facecolor="#fff8eb", edgecolor="#d97706", linewidth=1.3)
    ax.add_patch(warn)
    ax.text(6.1, 0.41, "주의: 22개 변수 스키마와 단위를 100% 통일했더라도, 환자 중증도 · 검사 처방 빈도(결측률) · 측정 시점까지 동일해지는 것은 아님",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#7c2d12")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT_DIR / "06_common_22_visual.png", dpi=220)
    plt.close(fig)


# ----------------------------------------------------------------------
# Slides 7, 8, 9, 10: Model Visuals
# ----------------------------------------------------------------------
def plot_07_10_models() -> None:
    # Slide 7: Korean bilingual models + real UNK% on VitalDB AKI KO_EN_LNH
    unk_rates = {}
    for m in ["bi_biobert", "bi_km_bert", "bio_clinicalbert"]:
        p = RESULTS / m / f"metrics_{m}_vitaldb_aki__KO_EN_LNH.json"
        with p.open("r", encoding="utf-8") as fh:
            unk_rates[m] = float(json.load(fh)["tokenization"]["unk_rate_pct"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1.3, 0.95], "wspace": 0.24})
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 5.4)
    ax1.axis("off")
    ax1.set_title("국내 이중언어 모델 2종의 사전학습 경로 (각 120.6M)", fontsize=11.0, fontweight="bold", color=INK, loc="left")

    flow = [
        (0.2, 3.1, 2.7, 1.5, "#f0f6fc", "#2475a5", "영문 BioBERT 기반\n(생물의학 문헌 초기화)"),
        (3.5, 3.1, 2.9, 1.5, "#eef8f8", "#1b6b7b", "한·영 이중언어 어휘 확장\n+ 의학·임상 적응 사전학습"),
        (7.0, 3.1, 2.8, 1.5, "#2475a5", "#2475a5", "bi-BioBERT\n(120.6M · 한·영)"),
        (0.2, 0.7, 2.7, 1.5, "#fff8eb", "#d97706", "국문 KM-BERT 기반\n(한국어 의료 문헌 초기화)"),
        (3.5, 0.7, 2.9, 1.5, "#eef8f8", "#1b6b7b", "한·영 이중언어 어휘 확장\n+ 의학·임상 적응 사전학습"),
        (7.0, 0.7, 2.8, 1.5, "#1b6b7b", "#1b6b7b", "bi-KM-BERT\n(120.6M · 한·영)"),
    ]
    for bx, by, bw, bh, fc, ec, txt in flow:
        is_dark = fc in ("#2475a5", "#1b6b7b")
        ax1.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.08,rounding_size=0.16", facecolor=fc, edgecolor=ec, linewidth=1.4))
        ax1.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=9.1, fontweight="bold", color="white" if is_dark else INK)
    for ay in (3.85, 1.45):
        ax1.annotate("", xy=(3.45, ay), xytext=(2.95, ay), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": MUTED})
        ax1.annotate("", xy=(6.95, ay), xytext=(6.45, ay), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": MUTED})

    style_ax(ax2, "y")
    m_names = ["bi-BioBERT\n(국내 이중언어)", "bi-KM-BERT\n(국내 이중언어)", "Bio_ClinicalBERT\n(영문 전용 탐색참고)"]
    u_vals = [unk_rates["bi_biobert"], unk_rates["bi_km_bert"], unk_rates["bio_clinicalbert"]]
    u_cols = ["#2475a5", "#1b6b7b", "#c65856"]
    xb = np.arange(3)
    bars = ax2.bar(xb, u_vals, width=0.46, color=u_cols, zorder=3)
    for b, v in zip(bars, u_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=INK)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(m_names, fontsize=8.8, fontweight="bold", color=INK)
    ax2.set_ylim(0, max(15.5, max(u_vals) + 3.0))
    ax2.set_ylabel("미등록 토큰 [UNK] 비율 (%)", fontsize=9.3, color=MUTED)
    ax2.set_title("한·영 혼용 입력(KO_EN_LNH) 시 [UNK] 손실률", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    fig.subplots_adjust(left=0.03, right=0.98, top=0.87, bottom=0.16)
    fig.savefig(OUT_DIR / "07_kr_models_visual.png", dpi=220)
    plt.close(fig)

    # Slide 8: Overseas 110M comparison diagram
    fig, ax = plt.subplots(figsize=(12.2, 4.0))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    cards8 = [
        (0.2, 0.5, 5.65, 3.3, "#eefaf2", "#2e8b57", "Bio_ClinicalBERT (110M · 표준 영문 임상 기준군)",
         "• 출발점: 영문 의학 BioBERT (PubMed · PMC)\n"
         "• 임상 적응: 미국 중환자실 MIMIC-III 실제 임상 노트 전체 학습\n"
         "• 비교 역할: 국내 120.6M 모델과 동급 체급에서의 표준 해외 임상 기준선"),
        (6.35, 0.5, 5.65, 3.3, "#fef2f2", "#c65856", "CORe (110M · 임상 결과 예측 특화 비교군)",
         "• 출발점: BioBERT + 입원 노트 · 퇴원 경과 기록\n"
         "• 임상 결과 특화: 질병·증상 개체 지식을 결합한 Outcome 예측 사전학습\n"
         "• 비교 역할: 예후 예측 특화 사전학습이 정형 직렬화에도 유리한지 점검"),
    ]
    for bx, by, bw, bh, fc, ec, hdr_t, body_t in cards8:
        ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.06,rounding_size=0.16", facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.add_patch(FancyBboxPatch((bx, by + bh - 0.62), bw, 0.62, boxstyle="round,pad=0.04,rounding_size=0.14", facecolor=ec, edgecolor=ec))
        ax.text(bx + bw / 2, by + bh - 0.31, hdr_t, ha="center", va="center", fontsize=10.2, fontweight="bold", color="white")
        ax.text(bx + 0.25, by + 1.35, body_t, ha="left", va="center", fontsize=9.8, color=INK, linespacing=1.65, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT_DIR / "08_us_110m_visual.png", dpi=220)
    plt.close(fig)

    # Slide 9: GatorTron scale & confounding visual
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.22})
    style_ax(ax1, "x")
    m5 = ["Bio_ClinicalBERT", "CORe", "bi-BioBERT", "bi-KM-BERT", "GatorTron-base"]
    params = [110.0, 110.0, 120.6, 120.6, 345.0]
    pcols = ["#2e8b57", "#c65856", "#2475a5", "#1b6b7b", "#6c5ce7"]
    ym = np.arange(len(m5))
    bs = ax1.barh(ym, params, height=0.52, color=pcols, zorder=3)
    for b, pval in zip(bs, params):
        ax1.text(pval + 6, b.get_y() + b.get_height() / 2, f"{pval:.1f}M", va="center", fontsize=9.6, fontweight="bold", color=INK)
    ax1.set_yticks(ym)
    ax1.set_yticklabels(m5, fontsize=9.6, fontweight="bold", color=INK)
    ax1.set_xlim(0, 410)
    ax1.set_xlabel("파라미터 수 (백만, Million)", fontsize=9.4, color=MUTED)
    ax1.set_title("동급 모델군(110–120.6M) 대비 약 3배 규모", fontsize=11.0, fontweight="bold", color=INK, loc="left", pad=10)

    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 5.2)
    ax2.axis("off")
    ax2.set_title("함께 달라지는 세 요인 (규모 효과 단독 분리 불가)", fontsize=11.0, fontweight="bold", color=INK, loc="left")
    conf = [
        (0.3, 3.6, 5.2, 1.1, "#f5f3ff", "#6c5ce7", "① 파라미터 규모: 110~120.6M → 345M"),
        (0.3, 2.1, 5.2, 1.1, "#f0f6fc", "#2475a5", "② 사전학습 코퍼스: UF Health 실제 병원 노트 >82B 단어"),
        (0.3, 0.6, 5.2, 1.1, "#eef8f8", "#1b6b7b", "③ 전용 임상 어휘집(Tokenizer) & Megatron 구조"),
    ]
    for bx, by, bw, bh, fc, ec, txt in conf:
        ax2.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.3))
        ax2.text(bx + 0.2, by + bh / 2, txt, ha="left", va="center", fontsize=9.1, fontweight="bold", color=INK)
        ax2.annotate("", xy=(6.35, 2.65), xytext=(bx + bw + 0.08, by + bh / 2), arrowprops={"arrowstyle": "->", "lw": 1.4, "color": MUTED})
    ax2.add_patch(FancyBboxPatch((6.4, 1.35), 3.4, 2.6, boxstyle="round,pad=0.08,rounding_size=0.16", facecolor="#fff8eb", edgecolor="#d97706", linewidth=1.6))
    ax2.text(8.1, 2.65, "관찰된 성능 차이\n=\n규모 + 코퍼스 + 어휘\n복합 효과\n(단독 인과 단정 금지)", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#7c2d12")

    fig.subplots_adjust(left=0.12, right=0.98, top=0.87, bottom=0.16)
    fig.savefig(OUT_DIR / "09_gatortron_scale_visual.png", dpi=220)
    plt.close(fig)

    # Slide 10 compact bar
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    style_ax(ax, "x")
    m_ord = ["GatorTron\n(해외 대형)", "CORe\n(해외 동급)", "Bio_Clinical\n(해외 동급)", "bi-KM-BERT\n(국내 동급)", "bi-BioBERT\n(국내 동급)"]
    p_ord = [345.0, 110.0, 110.0, 120.6, 120.6]
    c_ord = ["#6c5ce7", "#c65856", "#2e8b57", "#1b6b7b", "#2475a5"]
    y10 = np.arange(5)
    b10 = ax.barh(y10, p_ord, height=0.52, color=c_ord, zorder=3)
    for b, pv in zip(b10, p_ord):
        ax.text(pv + 7, b.get_y() + b.get_height() / 2, f"{pv:.1f}M", va="center", fontsize=9.5, fontweight="bold", color=INK)
    ax.set_yticks(y10)
    ax.set_yticklabels(m_ord, fontsize=9.2, fontweight="bold", color=INK)
    ax.set_xlim(0, 420)
    ax.set_xlabel("파라미터 규모 (M)", fontsize=9.2, color=MUTED)
    ax.set_title("실제 비교한 5개 임상 BERT", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=10)
    fig.subplots_adjust(left=0.27, right=0.96, top=0.88, bottom=0.15)
    fig.savefig(OUT_DIR / "10_five_models_bar.png", dpi=220)
    plt.close(fig)


# ----------------------------------------------------------------------
# Slides 13, 14, 15, 16: Serialization, Matrix, Metrics & Bootstrap Visuals
# ----------------------------------------------------------------------
def plot_13_16_methodology() -> None:
    # Slide 13: Real whitespace/token chunk composition of Patient 0 across EN_RAW, EN_LNH, GENHPF
    df_k = pd.read_csv(KAGGLE_DIR / "vitaldb_aki.csv", nrows=1)
    df_g = pd.read_csv(GENHPF_DIR / "vitaldb_aki.csv", nrows=1)
    texts = {
        "EN_RAW\n(단순 직렬화)": str(df_k.iloc[0]["text_en_raw"]),
        "EN_LNH\n(참고치 tag)": str(df_k.iloc[0]["text_en_lnh"]),
        "GenHPF\n(자릿수 분리)": str(df_g.iloc[0]["text_genhpf"]),
    }
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    style_ax(ax, "y")
    labels = list(texts.keys())
    digit_toks, word_toks = [], []
    for t in texts.values():
        toks = t.replace(",", " ").replace(":", " ").split()
        d_cnt = sum(1 for tok in toks if all(ch.isdigit() or ch == "." for ch in tok))
        digit_toks.append(d_cnt)
        word_toks.append(len(toks) - d_cnt)
    x = np.arange(len(labels))
    ax.bar(x, word_toks, width=0.46, color="#2475a5", label="변수명·단위·태그 어절", zorder=3)
    ax.bar(x, digit_toks, bottom=word_toks, width=0.46, color="#c65856", label="숫자·소수점 분리 조각", zorder=3)
    for xi, w_c, d_c in zip(x, word_toks, digit_toks):
        tot = w_c + d_c
        ax.text(xi, tot + 2, f"총 {tot}조각\n(숫자 {d_c / tot * 100:.0f}%)", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0, fontweight="bold", color=INK)
    ax.set_ylim(0, max(w + d for w, d in zip(word_toks, digit_toks)) + 28)
    ax.set_ylabel("동일 환자 1건의 공백 분절 수", fontsize=9.0, color=MUTED)
    ax.set_title("동일 환자 기록의 표현 구조 변화", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=8.3)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.87, bottom=0.16)
    fig.savefig(OUT_DIR / "13_serialization_tokens_visual.png", dpi=220)
    plt.close(fig)

    # Slide 14: Actual Executed Experiment Matrix Grid (68 main runs)
    fig, ax = plt.subplots(figsize=(12.1, 3.35))
    rows_lbl = [
        "P12 사망 (n=8,000)",
        "P12 AKI (n=7,648)",
        "VitalDB 사망 (n=6,318)",
        "VitalDB AKI (n=4,224)",
    ]
    cols_lbl = [
        "EN_RAW\n(5모델)", "EN_LNH\n(5모델)", "GenHPF\n(5모델 비교)",
        "KO_EN_RAW\n(국내 2모델)", "KO_EN_LNH\n(국내 2모델)", "KO-EN 해외모델\n(탐색 참고만)",
    ]
    # Codes: 1=Required 2x2 (blue), 2=GenHPF compare (teal), 3=Required KR KO-EN (purple), 4=Exploratory ref (amber), 0=Not applicable (grey)
    grid = np.array([
        [1, 1, 2, 0, 0, 0],
        [1, 1, 2, 0, 0, 0],
        [1, 1, 2, 3, 3, 4],
        [1, 1, 2, 3, 3, 4],
    ])
    txt_grid = [
        ["5실험 (25 fold)", "5실험 (25 fold)", "5실험 (25 fold)", "해당 없음 (미국)", "해당 없음 (미국)", "해당 없음"],
        ["5실험 (25 fold)", "5실험 (25 fold)", "5실험 (25 fold)", "해당 없음 (미국)", "해당 없음 (미국)", "해당 없음"],
        ["5실험 (25 fold)", "5실험 (25 fold)", "5실험 (25 fold)", "2실험 (10 fold)", "2실험 (10 fold)", "탐색 참고 (부록)"],
        ["5실험 (25 fold)", "5실험 (25 fold)", "5실험 (25 fold)", "2실험 (10 fold)", "2실험 (10 fold)", "탐색 참고 (부록)"],
    ]
    cmap_dict = {0: "#f1f5f9", 1: "#dbeafe", 2: "#d1fae5", 3: "#ede9fe", 4: "#fef3c7"}
    edge_dict = {0: "#cbd5e1", 1: "#2475a5", 2: "#2e8b57", 3: "#6c5ce7", 4: "#d97706"}

    ax.set_xlim(-0.05, 6.05)
    ax.set_ylim(-0.05, 4.05)
    ax.axis("off")
    for r in range(4):
        ry = 3 - r
        for c in range(6):
            code = int(grid[r, c])
            rect = FancyBboxPatch((c + 0.04, ry + 0.06), 0.92, 0.86, boxstyle="round,pad=0.02,rounding_size=0.08",
                                  facecolor=cmap_dict[code], edgecolor=edge_dict[code], linewidth=1.3)
            ax.add_patch(rect)
            ax.text(c + 0.50, ry + 0.49, txt_grid[r][c], ha="center", va="center",
                    fontsize=8.9, fontweight="bold" if code > 0 else "normal",
                    color=INK if code > 0 else "#94a3b8")
    for r, rl in enumerate(rows_lbl):
        ax.text(-0.10, 3 - r + 0.49, rl, ha="right", va="center", fontsize=9.5, fontweight="bold", color=INK)
    for c, cl in enumerate(cols_lbl):
        ax.text(c + 0.50, 4.10, cl, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=INK)

    fig.subplots_adjust(left=0.18, right=0.99, top=0.83, bottom=0.03)
    fig.savefig(OUT_DIR / "14_experiment_matrix.png", dpi=220)
    plt.close(fig)

    # Slide 15: AUROC vs AP Positivity Baseline & Paired vs Cross-Cohort visual
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.24})
    style_ax(ax1, "both")
    recall = np.linspace(0.01, 1.0, 200)
    prec_high = 0.14 + 0.68 * np.exp(-2.3 * recall)
    prec_low = 0.0082 + 0.09 * np.exp(-3.5 * recall)
    ax1.plot(recall, prec_high, color="#2475a5", lw=2.3, label="예시 PR 곡선 (양성률 14.03% 과제)")
    ax1.axhline(0.1403, color="#2475a5", ls="--", lw=1.2, label="P12 사망 무작위 기준선 (0.140)")
    ax1.plot(recall, prec_low, color="#d97706", lw=2.3, label="예시 PR 곡선 (양성률 0.82% 과제)")
    ax1.axhline(0.0082, color="#d97706", ls="--", lw=1.2, label="VitalDB 사망 무작위 기준선 (0.0082)")
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 0.88)
    ax1.set_xlabel("재현율 (Recall / Sensitivity)", fontsize=9.3, color=MUTED)
    ax1.set_ylabel("정밀도 (Precision)", fontsize=9.3, color=MUTED)
    ax1.set_title("AUROC(기준 0.50 고정)와 달리 AP는 양성률 기준선이 필수", fontsize=10.6, fontweight="bold", color=INK, loc="left", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=8.3)

    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 5.2)
    ax2.axis("off")
    ax2.set_title("통계적 쌍대 비교(Paired) vs 코호트 간 기술 비교 구분", fontsize=10.8, fontweight="bold", color=INK, loc="left")
    ax2.add_patch(FancyBboxPatch((0.2, 2.8), 9.6, 2.0, boxstyle="round,pad=0.08,rounding_size=0.16", facecolor="#eef8f8", edgecolor="#1b6b7b", linewidth=1.5))
    ax2.text(5.0, 3.8, "[쌍대 검정 가능] 동일 코호트 · 동일 과제 안의 비교 (Paired Bootstrap)\n동일 환자(1..N)의 OOF 예측값을 1:1로 짝지어 모델 차이 · 입력 표현 차이(Δ, CI, Holm p) 산출",
             ha="center", va="center", fontsize=9.3, fontweight="bold", color=INK, linespacing=1.5)
    ax2.add_patch(FancyBboxPatch((0.2, 0.4), 9.6, 2.0, boxstyle="round,pad=0.08,rounding_size=0.16", facecolor="#fff8eb", edgecolor="#d97706", linewidth=1.5))
    ax2.text(5.0, 1.4, "△ 서로 다른 코호트 간 비교: 미국 P12 환자 vs 한국 VitalDB 환자\n독립된 두 병원 환자군을 1:1로 짝지을 수 없으므로 paired p값을 붙이지 않고 점추정 방향을 기술 비교",
             ha="center", va="center", fontsize=9.3, fontweight="bold", color="#7c2d12", linespacing=1.5)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.15)
    fig.savefig(OUT_DIR / "15_metrics_comparison_visual.png", dpi=220)
    plt.close(fig)

    # Slide 16: Paired Bootstrap + Holm visual & how to read Boxplot vs Diamond
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1.3, 0.9], "wspace": 0.22})
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 5.4)
    ax1.axis("off")
    ax1.set_title("통합 OOF Paired Bootstrap (2,000회) & Holm–Bonferroni 절차", fontsize=10.8, fontweight="bold", color=INK, loc="left")
    steps16 = [
        (0.1, 3.3, 3.0, 1.6, "#f0f6fc", "#2475a5", "1. 5-Fold OOF 통합\n검증 fold 0~4 예측을 모아\n전체 환자 OOF 벡터 구성"),
        (3.5, 3.3, 3.0, 1.6, "#eef8f8", "#1b6b7b", "2. 2,000회 쌍대 재표집\n동일 환자(VitalDB는 subject_id)\n단위로 두 모델 동시 추출"),
        (6.9, 3.3, 3.0, 1.6, "#f5f3ff", "#6c5ce7", "3. 비교군 내 Holm 보정\n사전 정의 비교군 안에서\n다중비교 p값 보정 (p<0.05)"),
        (0.1, 0.6, 9.8, 2.0, "#f8fafc", "#64748b",
         "사전 정의 보정 비교군:  [모델 비교] ① 국내 120.6M vs 해외 110M (8쌍) · ② GatorTron vs 타 4종 (8쌍)\n"
         "[입력 비교] ③ 모델 내 RAW vs LNH · ④ 영문 vs GenHPF · ⑤ 국내 모델 EN vs KO-EN (4쌍)   ※ 비유의 ≠ 동등성 증거"),
    ]
    for bx, by, bw, bh, fc, ec, txt in steps16:
        ax1.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.4))
        ax1.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK, linespacing=1.45)
    ax1.annotate("", xy=(3.45, 4.1), xytext=(3.15, 4.1), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": MUTED})
    ax1.annotate("", xy=(6.85, 4.1), xytext=(6.55, 4.1), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": MUTED})

    # Right: Annotated schematic of boxplot + 5 dots vs pooled OOF diamond
    style_ax(ax2, "y")
    demo_folds = np.array([0.752, 0.771, 0.784, 0.796, 0.811])
    demo_oof = 0.778
    bp = ax2.boxplot([demo_folds], positions=[1.0], widths=0.32, patch_artist=True, showfliers=False, manage_ticks=False)
    for p in bp["boxes"]:
        p.set_facecolor("#2475a5")
        p.set_alpha(0.25)
        p.set_edgecolor("#2475a5")
        p.set_linewidth(1.4)
    for el in ("whiskers", "caps", "medians"):
        for ln in bp[el]:
            ln.set_color("#2475a5")
            ln.set_linewidth(1.4)
    ax2.scatter([0.96, 1.03, 0.98, 1.04, 0.99], demo_folds, s=36, color="#2475a5", edgecolors="white", zorder=4)
    ax2.scatter([1.0], [demo_oof], marker="D", s=65, facecolors="white", edgecolors=INK, linewidths=1.6, zorder=5)
    ax2.annotate("점 5개 + Boxplot\n= 5개 검증 Fold 분포\n(기술적 산포 요약)", xy=(1.04, 0.811), xytext=(1.35, 0.802),
                 arrowprops={"arrowstyle": "->", "color": "#2475a5", "lw": 1.3}, fontsize=8.8, fontweight="bold", color="#2475a5")
    ax2.annotate("빈 마름모 (◇)\n= 통합 OOF 점추정치\n(Paired Bootstrap 검정 단위!)", xy=(1.02, demo_oof), xytext=(1.35, 0.742),
                 arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.4}, fontsize=8.8, fontweight="bold", color=INK)
    ax2.set_xlim(0.6, 2.35)
    ax2.set_ylim(0.72, 0.84)
    ax2.set_xticks([1.0])
    ax2.set_xticklabels(["결과 그래프 읽는 법"], fontsize=9.4, fontweight="bold", color=INK)
    ax2.set_ylabel("AUROC 예시", fontsize=9.0, color=MUTED)
    ax2.set_title("Fold 분포(박스) vs 검정 단위(◇) 구분", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=10)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.14)
    fig.savefig(OUT_DIR / "16_bootstrap_holm_visual.png", dpi=220)
    plt.close(fig)


# ----------------------------------------------------------------------
# Slides 17 & 18: Unified Mortality & AKI Main Result Plots
# ----------------------------------------------------------------------
def draw_bracket(ax: plt.Axes, x1: float, x2: float, y: float, h: float, label: str, color: str = "#334155") -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, linewidth=0.85, clip_on=False)
    ax.text((x1 + x2) / 2.0, y + h + 0.002, label, ha="center", va="bottom", fontsize=7.2, color=color, fontweight="bold", clip_on=False)


def plot_en_panel(
    ax: plt.Axes,
    dataset: str,
    title: str,
    subtitle: str,
    measures: Dict[Tuple[str, str, str], Tuple[np.ndarray, float]],
    axis1: pd.DataFrame,
    axis2: pd.DataFrame,
    y_lim: Tuple[float, float],
    show_ylabel: bool,
) -> None:
    offsets = [-0.25, 0.0, 0.25]
    box_width = 0.20
    rng = np.random.default_rng(42)
    style_ax(ax, "y")

    group_centers = np.arange(1, len(MODEL_ORDER) + 1, dtype=float)
    pos_map: Dict[Tuple[str, str], float] = {}
    group_tops: Dict[str, float] = {}

    for m_idx, model in enumerate(MODEL_ORDER):
        cx = group_centers[m_idx]
        g_max = y_lim[0]
        for t_idx, track in enumerate(EN_TRACKS):
            x = cx + offsets[t_idx]
            pos_map[(model, track)] = x
            folds, pooled = measures[(dataset, model, track)]
            g_max = max(g_max, float(np.max(folds)), pooled)
            color = TRACK_META[track][1]

            bp = ax.boxplot([folds], positions=[x], widths=box_width, patch_artist=True, showfliers=False, manage_ticks=False, zorder=2)
            for patch in bp["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.24)
                patch.set_edgecolor(color)
                patch.set_linewidth(1.15)
            for element in ("whiskers", "caps", "medians"):
                for line in bp[element]:
                    line.set_color(color)
                    line.set_linewidth(1.3 if element == "medians" else 1.0)

            jitter = rng.uniform(-0.045, 0.045, size=len(folds))
            ax.scatter(np.full(len(folds), x) + jitter, folds, s=17, color=color, alpha=0.85, edgecolors="white", linewidths=0.4, zorder=3)
            ax.scatter([x], [pooled], marker="D", s=28, facecolors="white", edgecolors=INK, linewidths=1.15, zorder=4)
        group_tops[model] = g_max
        if m_idx < len(MODEL_ORDER) - 1:
            ax.axvline(cx + 0.5, color="#eef2f6", linewidth=0.9, zorder=1)

    # Key within-model track brackets on pooled OOF
    sub_axis2 = axis2.loc[axis2["dataset"].eq(dataset) & axis2["is_required_scope"].eq(True) & axis2["sig_auroc_holm"].eq(True)]
    for model in MODEL_ORDER:
        m_rows = sub_axis2.loc[sub_axis2["model_a"].eq(model) & sub_axis2["track_a"].isin(EN_TRACKS) & sub_axis2["track_b"].isin(EN_TRACKS)]
        if m_rows.empty:
            continue
        base_y = min(group_tops[model] + 0.014, y_lim[1] - 0.125)
        ordered = []
        for r in m_rows.itertuples():
            xa, xb = pos_map[(model, str(r.track_a))], pos_map[(model, str(r.track_b))]
            ordered.append((min(xa, xb), max(xa, xb), float(r.p_auroc_holm)))
        ordered.sort(key=lambda item: (item[1] - item[0], item[0]))
        for lvl, (x1, x2, pval) in enumerate(ordered):
            draw_bracket(ax, x1, x2, base_y + lvl * 0.024, 0.007, p_stars(pval))

    n_gator = len(axis1.loc[axis1["dataset"].eq(dataset) & axis1["comparison_family"].eq("gatortron_vs_others") & axis1["sig_auroc_holm"].eq(True)])
    n_kr_us = len(axis1.loc[axis1["dataset"].eq(dataset) & axis1["comparison_family"].eq("kr120m_vs_us110m") & axis1["sig_auroc_holm"].eq(True)])
    badge = f"통합 OOF 모델 비교(Holm p<0.05): 국내120M vs 해외110M {n_kr_us}/8쌍 · GatorTron vs 타4종 {n_gator}/8쌍 유의"
    ax.text(0.015, 0.975, badge, transform=ax.transAxes, ha="left", va="top", fontsize=7.4, color="#1e3a5f",
            bbox={"boxstyle": "round,pad=0.26", "facecolor": "#f0f6fc", "edgecolor": "#cbd5e1", "linewidth": 0.8}, zorder=5)

    ax.set_xlim(0.45, len(MODEL_ORDER) + 0.55)
    ax.set_ylim(*y_lim)
    ax.set_yticks([0.40, 0.50, 0.60, 0.70, 0.80, 0.90])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xticks(group_centers)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8.0, color=INK)
    ax.tick_params(axis="y", labelsize=8.2, colors=INK)
    if show_ylabel:
        ax.set_ylabel("5-Fold 분포 / 통합 OOF AUROC", fontsize=9.1, fontweight="bold", color=INK)
    ax.set_title(f"{title}\n", fontsize=10.4, fontweight="bold", color=INK, loc="left", pad=4)
    ax.text(0.0, 1.012, subtitle, transform=ax.transAxes, fontsize=8.0, color=MUTED, va="bottom", ha="left")


def plot_ko_panel(
    ax: plt.Axes,
    dataset: str,
    measures: Dict[Tuple[str, str, str], Tuple[np.ndarray, float]],
    axis2: pd.DataFrame,
    y_lim: Tuple[float, float],
) -> None:
    offsets = [-0.16, 0.16]
    box_width = 0.22
    rng = np.random.default_rng(99)
    style_ax(ax, "y")
    ax.set_facecolor("#fafbfd")

    centers = np.arange(1, len(BILINGUAL_ORDER) + 1, dtype=float)
    for m_idx, model in enumerate(BILINGUAL_ORDER):
        cx = centers[m_idx]
        for t_idx, track in enumerate(KO_TRACKS):
            x = cx + offsets[t_idx]
            folds, pooled = measures[(dataset, model, track)]
            color = TRACK_META[track][1]
            bp = ax.boxplot([folds], positions=[x], widths=box_width, patch_artist=True, showfliers=False, manage_ticks=False, zorder=2)
            for patch in bp["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.24)
                patch.set_edgecolor(color)
                patch.set_linewidth(1.15)
            for element in ("whiskers", "caps", "medians"):
                for line in bp[element]:
                    line.set_color(color)
                    line.set_linewidth(1.3 if element == "medians" else 1.0)
            jitter = rng.uniform(-0.045, 0.045, size=len(folds))
            ax.scatter(np.full(len(folds), x) + jitter, folds, s=17, color=color, alpha=0.85, edgecolors="white", linewidths=0.4, zorder=3)
            ax.scatter([x], [pooled], marker="D", s=28, facecolors="white", edgecolors=INK, linewidths=1.15, zorder=4)
        if m_idx == 0:
            ax.axvline(cx + 0.5, color="#e2e8f0", linewidth=0.9, zorder=1)

    lang_sig = axis2.loc[axis2["dataset"].eq(dataset) & axis2["comparison_family"].eq("lang_en_vs_koen") & axis2["is_required_scope"].eq(True) & axis2["sig_auroc_holm"].eq(True)]
    ax.text(0.04, 0.975, f"EN vs KO-EN: {len(lang_sig)}/4 유의", transform=ax.transAxes, ha="left", va="top", fontsize=7.4, color="#4c1d95",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f5f3ff", "edgecolor": "#ddd6fe", "linewidth": 0.8}, zorder=5)

    ax.set_xlim(0.45, len(BILINGUAL_ORDER) + 0.55)
    ax.set_ylim(*y_lim)
    ax.set_yticks([0.40, 0.50, 0.60, 0.70, 0.80, 0.90])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xticks(centers)
    ax.set_xticklabels(["bi-BioBERT\n(국내)", "bi-KM-BERT\n(국내)"], fontsize=7.9, color=INK)
    ax.tick_params(axis="y", labelsize=7.9, colors=MUTED)
    ax.set_title("VitalDB 혼용 보조\n", fontsize=10.0, fontweight="bold", color=INK, loc="left", pad=4)
    ax.text(0.0, 1.012, "국내 2모델만 수행", transform=ax.transAxes, fontsize=7.9, color=MUTED, va="bottom")


def plot_17_18_outcomes(
    measures: Dict[Tuple[str, str, str], Tuple[np.ndarray, float]],
    axis1: pd.DataFrame,
    axis2: pd.DataFrame,
) -> None:
    y_lim = (0.35, 1.05)
    specs = [
        ("p12_mortality", "n = 8,000 · 양성 1,122건 (14.03%)", "vitaldb_mortality", "n = 6,318 · 양성 52건 (0.82%, 저양성률)", "17_mortality_5model_3track_oof.png"),
        ("p12_aki", "n = 7,648 · 양성 1,037건 (13.56%)", "vitaldb_aki", "n = 4,224 · 양성 287건 (6.79%)", "18_aki_5model_3track_oof.png"),
    ]
    for p12_ds, p12_sub, vdb_ds, vdb_sub, fname in specs:
        fig, (ax_p12, ax_vdb, ax_ko) = plt.subplots(1, 3, figsize=(13.2, 4.25), gridspec_kw={"width_ratios": [5.0, 5.0, 2.15], "wspace": 0.14})
        plot_en_panel(ax_p12, p12_ds, "PhysioNet 2012 (미국 ICU · 영문)", p12_sub, measures, axis1, axis2, y_lim, True)
        plot_en_panel(ax_vdb, vdb_ds, "SNUH VitalDB (한국 수술 · 영문)", vdb_sub, measures, axis1, axis2, y_lim, False)
        plot_ko_panel(ax_ko, vdb_ds, measures, axis2, y_lim)

        legend_handles = [
            Patch(facecolor=TRACK_META[t][1], edgecolor=TRACK_META[t][1], alpha=0.35, label=TRACK_META[t][0])
            for t in EN_TRACKS + KO_TRACKS
        ] + [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748b", markersize=5.5, label="5-Fold 개별 점(기술 분포)"),
            Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.2, markersize=6.0, label="통합 OOF AUROC (검정 단위)"),
        ]
        fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=7, frameon=False, fontsize=7.5, handletextpad=0.4, columnspacing=0.9)
        caption = "박스·점은 5개 검증 fold 기술 분포이며, 빈 마름모(◇)와 브라켓(* p<0.05, ** p<0.01, *** p<0.001, 모델 내 직렬화 비교)은 통합 OOF paired bootstrap(2,000회, Holm 보정) 결과임."
        fig.text(0.01, 0.010, caption, fontsize=7.4, color=MUTED, ha="left", va="bottom")
        fig.subplots_adjust(left=0.055, right=0.992, top=0.805, bottom=0.175)
        fig.savefig(OUT_DIR / fname, dpi=220)
        plt.close(fig)


# ----------------------------------------------------------------------
# NEW Slide 19: VitalDB Korean 2 Models (EN vs KO-EN Boxplot + Paired Delta Forest)
# ----------------------------------------------------------------------
def plot_19_vitaldb_kr_language(
    measures: Dict[Tuple[str, str, str], Tuple[np.ndarray, float]],
    axis2: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=(13.2, 4.35))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 0.26, 1.25], wspace=0.14)
    ax_aki = fig.add_subplot(gs[0, 0])
    ax_mort = fig.add_subplot(gs[0, 1])
    ax_spacer = fig.add_subplot(gs[0, 2])
    ax_spacer.axis("off")
    ax_diff = fig.add_subplot(gs[0, 3])
    lang_tracks = ["EN_RAW", "KO_EN_RAW", "EN_LNH", "KO_EN_LNH"]
    offsets = [-0.27, -0.09, 0.09, 0.27]
    rng = np.random.default_rng(19)

    for ax, ds, title, sub in [
        (ax_aki, "vitaldb_aki", "VitalDB AKI (양성 287/4,224 · 6.79%)", "4개 언어 비교쌍 모두 유의차 미검출 (0/4)"),
        (ax_mort, "vitaldb_mortality", "VitalDB 사망 (양성 52/6,318 · 0.82%)", "AUROC 0/4 비유의 (저양성률 넓은 산포)"),
    ]:
        style_ax(ax, "y")
        centers = np.array([1.0, 2.0])
        for m_idx, model in enumerate(BILINGUAL_ORDER):
            cx = centers[m_idx]
            for t_idx, track in enumerate(lang_tracks):
                x = cx + offsets[t_idx]
                folds, pooled = measures[(ds, model, track)]
                color = TRACK_META[track][1]
                bp = ax.boxplot([folds], positions=[x], widths=0.14, patch_artist=True, showfliers=False, manage_ticks=False, zorder=2)
                for p in bp["boxes"]:
                    p.set_facecolor(color)
                    p.set_alpha(0.26)
                    p.set_edgecolor(color)
                    p.set_linewidth(1.2)
                for el in ("whiskers", "caps", "medians"):
                    for ln in bp[el]:
                        ln.set_color(color)
                        ln.set_linewidth(1.25 if el == "medians" else 1.0)
                jit = rng.uniform(-0.03, 0.03, size=len(folds))
                ax.scatter(np.full(len(folds), x) + jit, folds, s=19, color=color, alpha=0.88, edgecolors="white", linewidths=0.4, zorder=3)
                ax.scatter([x], [pooled], marker="D", s=32, facecolors="white", edgecolors=INK, linewidths=1.2, zorder=4)
            if m_idx == 0:
                ax.axvline(1.5, color="#e2e8f0", lw=1.0, zorder=1)
        ax.set_xlim(0.5, 2.5)
        ax.set_ylim(0.38, 0.92)
        ax.set_yticks([0.40, 0.50, 0.60, 0.70, 0.80, 0.90])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xticks(centers)
        ax.set_xticklabels(["bi-BioBERT\n(국내 120.6M)", "bi-KM-BERT\n(국내 120.6M)"], fontsize=8.8, fontweight="bold", color=INK)
        if ax is ax_aki:
            ax.set_ylabel("5-Fold 분포 / 통합 OOF AUROC", fontsize=9.2, fontweight="bold", color=INK)
        ax.set_title(f"{title}\n", fontsize=10.1, fontweight="bold", color=INK, loc="left", pad=4)
        ax.text(0.0, 1.012, sub, transform=ax.transAxes, fontsize=8.0, color=MUTED, va="bottom")

    # Panel 3: Paired Bootstrap Difference Forest Plot (KO-EN minus EN -> flip sign from EN - KO_EN in CSV)
    style_ax(ax_diff, "x")
    sub_lang = axis2.loc[
        axis2["comparison_family"].eq("lang_en_vs_koen") & axis2["is_required_scope"].eq(True)
    ].copy()
    order_specs = [
        ("vitaldb_aki", "bi_biobert", "EN_RAW", "AKI · bi-BioBERT (RAW)"),
        ("vitaldb_aki", "bi_biobert", "EN_LNH", "AKI · bi-BioBERT (LNH)"),
        ("vitaldb_aki", "bi_km_bert", "EN_RAW", "AKI · bi-KM-BERT (RAW)"),
        ("vitaldb_aki", "bi_km_bert", "EN_LNH", "AKI · bi-KM-BERT (LNH)"),
        ("vitaldb_mortality", "bi_biobert", "EN_RAW", "사망 · bi-BioBERT (RAW)"),
        ("vitaldb_mortality", "bi_biobert", "EN_LNH", "사망 · bi-BioBERT (LNH)"),
        ("vitaldb_mortality", "bi_km_bert", "EN_RAW", "사망 · bi-KM-BERT (RAW)"),
        ("vitaldb_mortality", "bi_km_bert", "EN_LNH", "사망 · bi-KM-BERT (LNH)"),
    ]
    y_pos = np.arange(len(order_specs))[::-1]
    ax_diff.axvline(0.0, color="#64748b", ls="--", lw=1.2, zorder=2)
    ax_diff.axhspan(3.5, 7.6, facecolor="#f0f6fc", alpha=0.55, zorder=0)

    ylabs = []
    for yi, (ds, mk, tr_a, lbl) in zip(y_pos, order_specs):
        ylabs.append(lbl)
        row = sub_lang.loc[sub_lang["dataset"].eq(ds) & sub_lang["model_a"].eq(mk) & sub_lang["track_a"].eq(tr_a)].iloc[0]
        # CSV has delta = EN - KO_EN; plot KO_EN - EN so right of 0 means KO-EN higher
        d_val = -float(row["delta_auroc"])
        ci_lo = -float(row["delta_auroc_ci_high"])
        ci_hi = -float(row["delta_auroc_ci_low"])
        p_h = float(row["p_auroc_holm"])
        col = "#1b6b7b" if ds == "vitaldb_aki" else "#c26a1b"
        ax_diff.errorbar(
            [d_val], [yi], xerr=[[d_val - ci_lo], [ci_hi - d_val]],
            fmt="o", color=col, ecolor=col, elinewidth=1.5, capsize=3.2, markersize=5.5, zorder=4
        )
        ax_diff.text(0.245, yi, f"Δ={d_val:+.3f} (p={p_h:.2f})", va="center", ha="right", fontsize=7.7, color=INK, fontweight="bold")

    ax_diff.set_yticks(y_pos)
    ax_diff.set_yticklabels(ylabs, fontsize=8.0, fontweight="bold", color=INK)
    ax_diff.set_xlim(-0.23, 0.255)
    ax_diff.set_xlabel("통합 OOF ΔAUROC (KO-EN - EN, 95% CI)", fontsize=8.8, fontweight="bold", color=INK)
    ax_diff.set_title("언어 전환 차이 검정 (Paired Bootstrap)\n", fontsize=10.1, fontweight="bold", color=INK, loc="left", pad=4)
    ax_diff.text(0.0, 1.012, "0선 포함 · Holm p ≥ 0.22 (유의차 미검출)", transform=ax_diff.transAxes, fontsize=8.0, color=MUTED, va="bottom")

    handles = [
        Patch(facecolor=TRACK_META[t][1], edgecolor=TRACK_META[t][1], alpha=0.35, label=TRACK_META[t][0]) for t in lang_tracks
    ] + [
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.2, markersize=6.0, label="통합 OOF AUROC (◇)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=5, frameon=False, fontsize=8.0)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.81, bottom=0.14)
    fig.savefig(OUT_DIR / "19_vitaldb_kr_en_vs_koen.png", dpi=220)
    plt.close(fig)


# ----------------------------------------------------------------------
# Slides 20, 22, 23, 24, 25, 26: Post-hoc Exploratory Story Visuals
# ----------------------------------------------------------------------
def plot_20_cohort_contrast_slope(singles: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.25), sharey=True, gridspec_kw={"wspace": 0.16})
    model_cols = {
        "bi_biobert": "#2475a5",
        "bi_km_bert": "#1b6b7b",
        "bio_clinicalbert": "#2e8b57",
        "core_outcome": "#c65856",
        "gatortron_base": "#6c5ce7",
    }

    for ax, p_ds, v_ds, title, sub in [
        (ax1, "p12_mortality", "vitaldb_mortality", "원내 사망: 10/10 조합 모두 P12 > VitalDB", "미국 ICU(양성 14.03%) → 한국 수술(양성 0.82%)"),
        (ax2, "p12_aki", "vitaldb_aki", "KDIGO AKI: 9/10 조합에서 VitalDB > P12", "미국 ICU(양성 13.56%) → 한국 수술(양성 6.79%, CORe RAW만 예외)"),
    ]:
        style_ax(ax, "y")
        for m in MODEL_ORDER:
            for tr, ls in [("EN_RAW", "--"), ("EN_LNH", "-")]:
                v_p = float(singles.loc[singles["dataset"].eq(p_ds) & singles["model_key"].eq(m) & singles["track"].eq(tr), "auroc"].iloc[0])
                v_v = float(singles.loc[singles["dataset"].eq(v_ds) & singles["model_key"].eq(m) & singles["track"].eq(tr), "auroc"].iloc[0])
                ax.plot([0, 1], [v_p, v_v], color=model_cols[m], linestyle=ls, linewidth=1.8, marker="o", markersize=5.5, alpha=0.88)
        ax.set_xlim(-0.22, 1.22)
        ax.set_ylim(0.44, 0.85)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["PhysioNet 2012\n(미국 ICU)", "SNUH VitalDB\n(한국 수술)"], fontsize=9.8, fontweight="bold", color=INK)
        ax.set_title(f"{title}\n", fontsize=10.6, fontweight="bold", color=INK, loc="left", pad=4)
        ax.text(0.0, 1.012, sub, transform=ax.transAxes, fontsize=8.2, color=MUTED, va="bottom")
    ax1.set_ylabel("통합 OOF AUROC (독립 코호트 기술 비교)", fontsize=9.3, fontweight="bold", color=INK)

    handles = [Line2D([0], [0], color=model_cols[m], lw=2.0, marker="o", label=MODEL_SHORT[m]) for m in MODEL_ORDER] + [
        Line2D([0], [0], color="#475569", lw=1.8, ls="-", label="EN_LNH (실선)"),
        Line2D([0], [0], color="#475569", lw=1.8, ls="--", label="EN_RAW (점선)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=7, frameon=False, fontsize=8.1)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.81, bottom=0.14)
    fig.savefig(OUT_DIR / "20_mortality_vs_aki_slope.png", dpi=220)
    plt.close(fig)


def plot_22_25_exploratory() -> None:
    df_v = pd.read_csv(KAGGLE_DIR / "vitaldb_aki.csv")
    df_p = pd.read_csv(KAGGLE_DIR / "p12_aki.csv")

    # 1) Slide 22: Spearman correlation dot plot for VitalDB AKI & P12 AKI
    rho_v, rho_p = {}, {}
    for col in FEATURE_COLS:
        rho_v[col] = float(df_v[col].corr(df_v["label"], method="spearman"))
        rho_p[col] = float(df_p[col].corr(df_p["label"], method="spearman"))

    sorted_cols = sorted(FEATURE_COLS, key=lambda c: abs(rho_v[c]))
    fig, ax = plt.subplots(figsize=(12.0, 4.4))
    style_ax(ax, "both")
    y = np.arange(len(sorted_cols))
    ax.axvspan(-0.30, 0.30, facecolor="#f1f5f9", alpha=0.8, zorder=0, label="|ρ| ≤ 0.30 제한적 단변량 상관 구간")
    ax.axvline(0.0, color="#64748b", lw=1.1, ls="--", zorder=1)
    for yi, c in enumerate(sorted_cols):
        ax.plot([rho_p[c], rho_v[c]], [yi, yi], color="#cbd5e1", lw=1.3, zorder=2)
    ax.scatter([rho_p[c] for c in sorted_cols], y, s=44, color="#2475a5", label="P12 AKI (미국 ICU)", zorder=3)
    ax.scatter([rho_v[c] for c in sorted_cols], y, s=50, color="#d97706", marker="D", label="VitalDB AKI (한국 수술)", zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels([FEATURE_KO[c] for c in sorted_cols], fontsize=8.4, fontweight="bold", color=INK)
    ax.set_xlim(-0.36, 0.38)
    ax.set_xlabel("관측 사례 내 단변량 Spearman 상관계수 (ρ)", fontsize=9.3, fontweight="bold", color=INK)
    ax.set_title("22개 개별 피처와 AKI 라벨의 Spearman 상관 — 대부분 |ρ| <= 0.30 안팎에 분포", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=8.6)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.89, bottom=0.14)
    fig.savefig(OUT_DIR / "22_aki_spearman_dotplot.png", dpi=220)
    plt.close(fig)

    # 2) Load 5-model Feature Ablation summary CSVs (VitalDB AKI EN_LNH)
    ab_paths = sorted(glob.glob(str(RESULTS / "*" / "feature_ablation" / "vitaldb_aki__EN_LNH" / "**" / "summary_folds_0-1-2-3-4_all22.csv"), recursive=True))
    ab_map: Dict[str, Dict[str, float]] = {}
    for p in ab_paths:
        df_a = pd.read_csv(p)
        mk = str(df_a["model"].iloc[0])
        ab_map[mk] = {str(r.removed): float(r.delta_ap) for r in df_a.itertuples()}

    # Slide 23: 5-Model x 22-Feature Delta AP Heatmap + Mean Blood-Lab Drop Bar
    mean_drop = {f: float(np.mean([ab_map[m][f] for m in MODEL_ORDER])) for f in FEATURE_COLS}
    ab_order = sorted(FEATURE_COLS, key=lambda f: mean_drop[f], reverse=True)
    mat = np.array([[ab_map[m][f] for f in ab_order] for m in MODEL_ORDER])

    fig, (ax_hm, ax_bar) = plt.subplots(2, 1, figsize=(12.2, 4.45), gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.12}, sharex=True)
    im = ax_hm.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=max(0.24, float(np.max(mat))))
    ax_hm.set_yticks(np.arange(len(MODEL_ORDER)))
    ax_hm.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=9.0, fontweight="bold", color=INK)
    for r_i in range(len(MODEL_ORDER)):
        for c_i in range(len(ab_order)):
            val = mat[r_i, c_i]
            ax_hm.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", fontsize=7.2,
                       color="white" if val > 0.13 else INK, fontweight="bold" if val > 0.10 else "normal")
    ax_hm.set_title("VitalDB AKI (EN_LNH) 단일 피처 생략 시 성능 하락량 ΔAP (= 원래 AP - 제거 후 AP)", fontsize=10.6, fontweight="bold", color=INK, loc="left", pad=8)

    style_ax(ax_bar, "y")
    bar_cols = ["#64748b" if f in DEMO_SET else "#c65856" for f in ab_order]
    xb = np.arange(len(ab_order))
    ax_bar.bar(xb, [mean_drop[f] for f in ab_order], width=0.62, color=bar_cols, zorder=3)
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels([FEATURE_KO[f].split(" (")[0] for f in ab_order], rotation=32, ha="right", fontsize=8.3, fontweight="bold", color=INK)
    ax_bar.set_ylabel("5모델 평균 ΔAP", fontsize=8.8, fontweight="bold", color=INK)
    ax_bar.legend(
        handles=[Patch(facecolor="#c65856", label="혈액·가스검사 피처 (18개)"), Patch(facecolor="#64748b", label="인구통계·신체 피처 (4개)")],
        loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=8.2
    )
    fig.subplots_adjust(left=0.11, right=0.90, top=0.90, bottom=0.19)
    cax = fig.add_axes([0.915, 0.20, 0.015, 0.69])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=8.0)
    cbar.set_label("ΔAP 감소량", fontsize=8.5, color=INK)
    fig.savefig(OUT_DIR / "23_ablation_delta_ap_heatmap.png", dpi=220)
    plt.close(fig)

    # 3) Slide 24: Feature Missingness Dumbbell + Complete-22 Rate (AKI)
    miss_p = {f: float(df_p[f].isna().mean() * 100.0) for f in FEATURE_COLS}
    miss_v = {f: float(df_v[f].isna().mean() * 100.0) for f in FEATURE_COLS}
    comp_p = float(df_p[FEATURE_COLS].notna().all(axis=1).mean() * 100.0)
    comp_v = float(df_v[FEATURE_COLS].notna().all(axis=1).mean() * 100.0)

    m_sorted = sorted(FEATURE_COLS, key=lambda f: (miss_p[f] - miss_v[f], miss_p[f]))
    fig, (ax_m, ax_c) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.65, 0.75], "wspace": 0.22})
    style_ax(ax_m, "x")
    ym = np.arange(len(m_sorted))
    for yi, f in enumerate(m_sorted):
        ax_m.plot([miss_v[f], miss_p[f]], [yi, yi], color="#94a3b8", lw=1.5, zorder=2)
    ax_m.scatter([miss_v[f] for f in m_sorted], ym, s=46, color="#2e8b57", label="VitalDB AKI (한국 수술 · 기본 패널)", zorder=4)
    ax_m.scatter([miss_p[f] for f in m_sorted], ym, s=46, color="#c65856", label="P12 AKI (미국 ICU · 선택적 처방)", zorder=3)
    ax_m.set_yticks(ym)
    ax_m.set_yticklabels([FEATURE_KO[f] for f in m_sorted], fontsize=8.2, fontweight="bold", color=INK)
    ax_m.set_xlim(-2, 74)
    ax_m.set_xlabel("피처별 결측 비율 (%)", fontsize=9.2, fontweight="bold", color=INK)
    ax_m.set_title("AKI 분석군의 22개 변수별 결측률 비교", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=10)
    ax_m.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=8.4)

    style_ax(ax_c, "y")
    xc = np.array([0, 1])
    c_vals = [comp_p, comp_v]
    c_bars = ax_c.bar(xc, c_vals, width=0.48, color=["#c65856", "#2e8b57"], zorder=3)
    for b, cv, raw_txt in zip(c_bars, c_vals, ["373 / 7,648건", "2,362 / 4,224건"]):
        ax_c.text(b.get_x() + b.get_width() / 2, cv + 1.8, f"{cv:.1f}%\n({raw_txt})", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=INK)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["P12 AKI\n(미국 ICU)", "VitalDB AKI\n(한국 수술)"], fontsize=9.4, fontweight="bold", color=INK)
    ax_c.set_ylim(0, 68)
    ax_c.set_ylabel("22개 변수 완전 관측 비율 (%)", fontsize=9.2, fontweight="bold", color=INK)
    ax_c.set_title("22개 모두 기록된 비율", fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=10)

    fig.subplots_adjust(left=0.13, right=0.98, top=0.89, bottom=0.14)
    fig.savefig(OUT_DIR / "24_aki_missingness_dumbbell.png", dpi=220)
    plt.close(fig)

    # 4) Slide 25: Low univariate correlation (Height/Weight) vs Model-specific ablation sensitivity
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.2), gridspec_kw={"width_ratios": [0.85, 1.35], "wspace": 0.24})
    focus_feats = ["height_cm", "weight_kg", "cr", "tbil", "lac"]
    style_ax(ax_l, "y")
    xf = np.arange(len(focus_feats))
    rhos_abs = [abs(rho_v[f]) for f in focus_feats]
    f_cols = ["#64748b", "#64748b", "#2475a5", "#c65856", "#2e8b57"]
    b_l = ax_l.bar(xf, rhos_abs, width=0.50, color=f_cols, zorder=3)
    for b, rv in zip(b_l, rhos_abs):
        ax_l.text(b.get_x() + b.get_width() / 2, rv + 0.008, f"{rv:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)
    ax_l.set_xticks(xf)
    ax_l.set_xticklabels(["키\n(Ht)", "몸무게\n(Wt)", "Cr\n(혈액)", "TBil\n(혈액)", "Lactate\n(혈액)"], fontsize=9.0, fontweight="bold", color=INK)
    ax_l.set_ylim(0, 0.31)
    ax_l.set_ylabel("|Spearman ρ| (VitalDB AKI)", fontsize=9.2, fontweight="bold", color=INK)
    ax_l.set_title("키·몸무게의 단변량 상관은 매우 작음", fontsize=10.6, fontweight="bold", color=INK, loc="left", pad=10)

    style_ax(ax_r, "y")
    xm = np.arange(len(MODEL_ORDER))
    ht_d = [ab_map[m]["height_cm"] for m in MODEL_ORDER]
    wt_d = [ab_map[m]["weight_kg"] for m in MODEL_ORDER]
    tb_d = [ab_map[m]["tbil"] for m in MODEL_ORDER]
    w_b = 0.25
    ax_r.bar(xm - w_b, ht_d, width=w_b, color="#3b82f6", label="키(Height) 생략 ΔAP", zorder=3)
    ax_r.bar(xm, wt_d, width=w_b, color="#f59e0b", label="몸무게(Weight) 생략 ΔAP", zorder=3)
    ax_r.bar(xm + w_b, tb_d, width=w_b, color="#c65856", label="총빌리루빈(TBil) 생략 ΔAP", zorder=3)
    ax_r.set_xticks(xm)
    ax_r.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8.4, fontweight="bold", color=INK)
    ax_r.set_ylim(0, 0.28)
    ax_r.set_ylabel("단일 피처 생략 시 ΔAP 하락량", fontsize=9.2, fontweight="bold", color=INK)
    ax_r.set_title("모델별 제거 민감도 차이: 110–120M 모델의 키·몸무게 하락 vs GatorTron 둔감", fontsize=10.4, fontweight="bold", color=INK, loc="left", pad=10)
    ax_r.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=8.4)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.17)
    fig.savefig(OUT_DIR / "25_ht_wt_model_sensitivity.png", dpi=220)
    plt.close(fig)


def plot_26_lnh_forest(axis2: pd.DataFrame) -> None:
    sub = axis2.loc[
        axis2["comparison_family"].eq("tag_raw_vs_lnh")
        & axis2["is_required_scope"].eq(True)
        & axis2["track_a"].eq("EN_RAW")
        & axis2["track_b"].eq("EN_LNH")
    ].copy()

    ds_order = [
        ("vitaldb_aki", "VitalDB AKI", "#1b6b7b"),
        ("p12_aki", "P12 AKI", "#2475a5"),
        ("p12_mortality", "P12 사망", "#6c5ce7"),
        ("vitaldb_mortality", "VitalDB 사망(0.82%)", "#c26a1b"),
    ]
    rows_plot = []
    for ds, ds_lbl, col in ds_order:
        for m in MODEL_ORDER:
            r = sub.loc[sub["dataset"].eq(ds) & sub["model_a"].eq(m)].iloc[0]
            rows_plot.append((f"{ds_lbl} · {MODEL_SHORT[m]}", col, r))

    fig, (ax_auc, ax_ap) = plt.subplots(1, 2, figsize=(12.4, 4.55), sharey=True, gridspec_kw={"wspace": 0.14})
    y = np.arange(len(rows_plot))[::-1]

    for ax, metric_col, ci_l, ci_h, p_col, xlabel, title, xlim in [
        (ax_auc, "delta_auroc", "delta_auroc_ci_low", "delta_auroc_ci_high", "p_auroc_holm", "ΔAUROC (EN_LNH - EN_RAW)", "통합 OOF ΔAUROC (우측 = LNH 개선)", (-0.21, 0.25)),
        (ax_ap, "delta_ap", "delta_ap_ci_low", "delta_ap_ci_high", "p_ap_holm", "ΔAP (EN_LNH - EN_RAW)", "통합 OOF ΔAP (우측 = LNH 개선)", (-0.085, 0.148)),
    ]:
        style_ax(ax, "x")
        ax.axvline(0.0, color="#64748b", ls="--", lw=1.2, zorder=1)
        for band_y in (4.5, 9.5, 14.5):
            ax.axhline(band_y, color="#cbd5e1", lw=0.8, zorder=1)

        for yi, (_, col, r) in zip(y, rows_plot):
            # CSV has EN_RAW - EN_LNH; invert so positive = LNH improvement!
            d = -float(r[metric_col])
            lo = -float(r[ci_h])
            hi = -float(r[ci_l])
            pv = float(r[p_col])
            sig = pv < 0.05
            ax.errorbar([d], [yi], xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                        fmt="D" if sig else "o", color=col, ecolor=col, alpha=1.0 if sig else 0.55,
                        elinewidth=1.4 if sig else 1.0, capsize=2.6, markersize=5.0 if sig else 4.0, zorder=3)
            if sig:
                ax.text(hi + (0.006 if ax is ax_auc else 0.003), yi, f"{d:+.3f} ({p_stars(pv)} p={pv:.3f})",
                        va="center", ha="left", fontsize=7.2, fontweight="bold", color=col)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, fontsize=9.0, fontweight="bold", color=INK)
        ax.set_title(title, fontsize=10.3, fontweight="bold", color=INK, loc="left", pad=8)

    ax_auc.set_yticks(y)
    ax_auc.set_yticklabels([item[0] for item in rows_plot], fontsize=7.6, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.19, right=0.985, top=0.91, bottom=0.13)
    fig.savefig(OUT_DIR / "26_lnh_vs_raw_forest.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_fonts()
    measures, singles, axis1, axis2 = load_verified_measures()

    plot_03_p12()
    plot_04_vitaldb()
    plot_05_why_aki()
    plot_06_common_22()
    plot_07_10_models()
    plot_13_16_methodology()
    plot_17_18_outcomes(measures, axis1, axis2)
    plot_19_vitaldb_kr_language(measures, axis2)
    plot_20_cohort_contrast_slope(singles)
    plot_22_25_exploratory()
    plot_26_lnh_forest(axis2)
    print("Generated all 18 visual figures successfully.")


if __name__ == "__main__":
    main()
