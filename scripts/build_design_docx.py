"""Build a readable, visual Korean research design DOCX for 22-feature bi-BERT EHR validation.

Generates three 300-DPI Korean figures (pipeline overview, US-vs-Korea 22-feature distribution &
tokenization comparison, and model architecture comparison) and assembles them into a formatted
Word document (`해외_의료AI_한국인_일반화검증_연구설계서.docx`).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

# Palette (modern clinical navy + teal)
HEX_NAVY = "1B365D"
HEX_TEAL = "007A87"
HEX_SLATE = "334155"
HEX_MUTED = "64748B"
HEX_ICE = "EEF4F8"
HEX_LIGHT_ROW = "F8FAFC"
HEX_BORDER = "CBD5E1"
HEX_AMBER_BG = "FEF3C7"
HEX_AMBER_BORDER = "D97706"
HEX_GREEN_BG = "ECFDF5"
HEX_GREEN_BORDER = "059669"
HEX_BLUE_BG = "EFF6FF"
HEX_BLUE_BORDER = "2563EB"

RGB_NAVY = RGBColor(0x1B, 0x36, 0x5D)
RGB_TEAL = RGBColor(0x00, 0x7A, 0x87)
RGB_BODY = RGBColor(0x1E, 0x29, 0x3B)
RGB_MUTED = RGBColor(0x64, 0x74, 0x8B)
RGB_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RGB_AMBER = RGBColor(0x92, 0x40, 0x0E)
RGB_GREEN = RGBColor(0x06, 0x5F, 0x46)


def configure_korean_matplotlib_font() -> str:
    """Register Malgun Gothic (or fallback Korean font) for matplotlib rendering."""
    candidates = [
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\malgunbd.ttf",
        r"C:\Windows\Fonts\NanumGothic.ttf",
    ]
    font_name = "DejaVu Sans"
    for path in candidates:
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            if path.lower().endswith("malgun.ttf"):
                font_name = fm.FontProperties(fname=path).get_name()
            elif font_name == "DejaVu Sans":
                font_name = fm.FontProperties(fname=path).get_name()
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False
    return font_name


def draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#1B365D",
    body_color: str = "#1E293B",
    title_size: float = 9.5,
    body_size: float = 8.0,
) -> None:
    """Draw a clean rounded card with title and body text."""
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h - 0.032,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2,
        y + (h - 0.055) / 2,
        body,
        ha="center",
        va="center",
        fontsize=body_size,
        color=body_color,
        linespacing=1.35,
    )


def create_fig1_pipeline(out_path: Path) -> Path:
    """Figure 1: End-to-end research pipeline overview (22 common features, bi-BERT, 3 tracks)."""
    fig, ax = plt.subplots(figsize=(11.5, 5.5), dpi=300)
    try:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        ax.text(
            0.5,
            0.965,
            "전체 연구 파이프라인: 공통 22개 속성 기반 한·미 임상 BERT 및 이중언어 bi-BERT 원내 사망 예측 비교",
            ha="center",
            va="top",
            fontsize=12.0,
            fontweight="bold",
            color="#1B365D",
        )

        stages = [
            (0.115, "STEP 1. 공통 22속성 추출"),
            (0.365, "STEP 2. 수치 보완 직렬화"),
            (0.640, "STEP 3. 3대 비교 모델군"),
            (0.895, "STEP 4. 독립 Train-Test"),
        ]
        for sx, label in stages:
            ax.text(
                sx,
                0.885,
                label,
                ha="center",
                va="center",
                fontsize=9.3,
                fontweight="bold",
                color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#1B365D", edgecolor="none"),
            )

        # Step 1 boxes
        draw_rounded_box(
            ax,
            0.02,
            0.48,
            0.19,
            0.33,
            "미국 PhysioNet 2012",
            "• 성인 ICU 8,000명\n• 공통 22개 속성 추출\n  (인구학 4 + 혈액검사 18)\n• 원내 사망: 14.03% (1,122명)\n→ [트랙 1: 미국 Train/Test]",
            "#EFF6FF",
            "#2563EB",
            title_color="#1D4ED8",
        )
        draw_rounded_box(
            ax,
            0.02,
            0.08,
            0.19,
            0.33,
            "한국 VitalDB (서울대병원)",
            "• 수술·중환자 6,388건 (6,090명)\n• 동일 22개 속성 (단위 100% 일치)\n• 수술 종료 전(dt≤opend) 컷오프\n• 원내 사망: 0.89% (57명)\n→ [트랙 2: 한국 Train/Test]",
            "#ECFDF5",
            "#059669",
            title_color="#047857",
        )

        # Step 2 boxes
        draw_rounded_box(
            ax,
            0.26,
            0.60,
            0.21,
            0.21,
            "표현 A: 영문 텍스트 (EN)",
            "• 미국 & 한국(영문 버전) 공통\n• 최근값 + [Low/Normal/High]\n• 'Cr 1.8 mg/dL [High]' (~120토큰)",
            "#EFF6FF",
            "#2563EB",
            title_color="#1D4ED8",
        )
        draw_rounded_box(
            ax,
            0.26,
            0.34,
            0.21,
            0.21,
            "표현 B: 한·영 혼용 (KO-EN)",
            "• 한국 병원 실제 차트 스타일\n• 한국어 서술 + 영문 약어/수치\n• '59세 남환, Cr 0.78 [정상]'",
            "#FEF3C7",
            "#D97706",
            title_color="#B45309",
        )
        draw_rounded_box(
            ax,
            0.26,
            0.08,
            0.21,
            0.21,
            "표현 C: 정형 표 / Key-Value",
            "• XGBoost용 22개 수치 벡터\n• GenHPF용 이벤트 + 자리수 분해\n• 'lab | cr | 0 . 7 8'",
            "#F8FAFC",
            "#475569",
        )

        # Step 3 boxes
        draw_rounded_box(
            ax,
            0.52,
            0.60,
            0.24,
            0.21,
            "군집 1. 해외 임상/범용 BERT",
            "• BioBERT (PubMed 영문)\n• ClinicalBERT (MIMIC-III 영문)\n• M-BERT (104개국 위키백과)\n※ 한글 입력 시 [UNK] 손실 발생",
            "#EFF6FF",
            "#2563EB",
            title_color="#1D4ED8",
            body_size=7.8,
        )
        draw_rounded_box(
            ax,
            0.52,
            0.34,
            0.24,
            0.21,
            "군집 2. 한국 & 이중언어 bi-BERT",
            "• KM-BERT (한국어 의료 1.16억 단어)\n• bi-KM-BERT / bi-BioBERT / bi-M-BERT\n  (45,000 한·영 어휘 + MIMIC-IV 적응)\n★ 256토큰 내 22개 속성 100% 보존!",
            "#ECFDF5",
            "#059669",
            title_color="#047857",
            body_size=7.8,
        )
        draw_rounded_box(
            ax,
            0.52,
            0.08,
            0.24,
            0.21,
            "군집 3. 정형 베이스라인",
            "• XGBoost / LightGBM (수치 분기)\n• GenHPF (계층형 경량 Transformer)\n→ BERT 수치 해석력 검증 기준선",
            "#F8FAFC",
            "#334155",
            body_size=7.8,
        )

        # Step 4 box
        draw_rounded_box(
            ax,
            0.80,
            0.08,
            0.185,
            0.73,
            "원내 사망 예측 비교",
            "1. 트랙 1 (미국 내부)\n   미국 Train → 미국 Test\n   (영문 22속성)\n\n2. 트랙 2-A (한국 영문)\n   한국 Train → 한국 Test\n   (영문 22속성)\n\n3. 트랙 2-B (한국 혼용)\n   한국 Train → 한국 Test\n   (한·영 혼용 22속성)\n\n• AUROC / AUPRC\n• [UNK] 비율 & 중요도",
            "#EEF4F8",
            "#1B365D",
            body_size=7.8,
        )

        arrow_kw = dict(arrowstyle="-|>", color="#64748B", lw=1.4, mutation_scale=12)
        for sy in (0.64, 0.25):
            for ty in (0.70, 0.44, 0.18):
                ax.annotate(
                    "",
                    xy=(0.255, ty),
                    xytext=(0.215, sy),
                    arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.0, mutation_scale=10),
                )
        for ty in (0.70, 0.44):
            ax.annotate("", xy=(0.515, ty), xytext=(0.475, 0.70), arrowprops=arrow_kw)
            ax.annotate("", xy=(0.515, ty), xytext=(0.475, 0.44), arrowprops=arrow_kw)
        ax.annotate("", xy=(0.515, 0.18), xytext=(0.475, 0.18), arrowprops=arrow_kw)
        for sy in (0.70, 0.44, 0.18):
            ax.annotate("", xy=(0.795, sy), xytext=(0.765, sy), arrowprops=arrow_kw)

        fig.tight_layout(pad=0.3)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return out_path


def create_fig2_domain_shift(out_path: Path) -> Path:
    """Figure 2: Real US vs Korea 22-feature distribution & bi-BERT tokenization comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8), dpi=300)
    try:
        fig.suptitle(
            "공통 22개 속성 데이터 분포 및 bi-BERT 토크나이저 적합성 분석 (PhysioNet 2012 vs VitalDB)",
            fontsize=12.2,
            fontweight="bold",
            color="#1B365D",
            y=0.98,
        )

        c_us = "#2563EB"
        c_kr = "#059669"

        # Panel A: Demographics & Anthropometrics
        ax = axes[0, 0]
        labels_a = ["연령 (세)", "체중 (kg)", "신장 (cm)"]
        us_a = [67.0, 80.0, 170.2]
        kr_a = [59.0, 60.5, 162.2]
        y = np.arange(len(labels_a))
        h = 0.34
        bars1 = ax.barh(y + h / 2, us_a, h, label="미국 P12 (n=8,000)", color=c_us, alpha=0.88)
        bars2 = ax.barh(y - h / 2, kr_a, h, label="한국 VitalDB (n=6,388)", color=c_kr, alpha=0.88)
        ax.set_yticks(y)
        ax.set_yticklabels(labels_a, fontsize=9.5)
        ax.set_xlim(0, 205)
        ax.set_title("A. 공통 신체·인구학 변수 중앙값 비교", fontsize=10.5, fontweight="bold", color="#1B365D")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)
        for b in bars1:
            ax.text(
                b.get_width() + 2.5,
                b.get_y() + b.get_height() / 2,
                f"{b.get_width():.1f}",
                va="center",
                fontsize=8.5,
                color="#1D4ED8",
                fontweight="bold",
            )
        for b in bars2:
            ax.text(
                b.get_width() + 2.5,
                b.get_y() + b.get_height() / 2,
                f"{b.get_width():.1f}",
                va="center",
                fontsize=8.5,
                color="#047857",
                fontweight="bold",
            )
        ax.legend(loc="lower right", fontsize=8, frameon=True)

        # Panel B: Key Lab Value Shift
        ax = axes[0, 1]
        labels_b = ["AST (IU/L)", "Lactate (mmol/L)", "WBC (10³/μL)", "BUN (mg/dL)", "Creatinine (mg/dL)"]
        us_b = [62.0, 2.10, 11.40, 20.0, 1.00]
        kr_b = [26.0, 1.20, 8.20, 15.0, 0.78]
        ratios = [u / k for u, k in zip(us_b, kr_b)]
        y_b = np.arange(len(labels_b))
        bars = ax.barh(y_b, ratios, height=0.52, color="#007A87", alpha=0.88)
        ax.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.3, label="한·미 동일 기준선 (1.0배)")
        ax.set_yticks(y_b)
        ax.set_yticklabels(labels_b, fontsize=9)
        ax.set_xlim(0, 3.85)
        ax.set_ylim(-0.75, 4.6)
        ax.set_xlabel("미국 중앙값 / 한국 중앙값 (배수)", fontsize=8.5)
        ax.set_title("B. 주요 혈액검사 중앙값 비율 (미국/한국)", fontsize=10.5, fontweight="bold", color="#1B365D")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)
        for idx, b in enumerate(bars):
            ax.text(
                b.get_width() + 0.06,
                b.get_y() + b.get_height() / 2,
                f"{ratios[idx]:.2f}x ({us_b[idx]} vs {kr_b[idx]})",
                va="center",
                fontsize=8,
                color="#1E293B",
                fontweight="bold",
            )
        ax.legend(loc="lower right", fontsize=8, frameon=True)

        # Panel C: In-hospital Mortality Prevalence across cohorts
        ax = axes[1, 0]
        groups = ["미국 P12\n전체 ICU", "미국 P12\nCSRU(심장수술)", "한국 VitalDB\n응급수술군", "한국 VitalDB\nICU 입실군", "한국 VitalDB\n전체 수술"]
        mort_rates = [14.03, 4.65, 3.71, 2.99, 0.89]
        colors_c = [c_us, "#60A5FA", "#F59E0B", "#0D9488", c_kr]
        x_c = np.arange(len(groups))
        bars_c = ax.bar(x_c, mort_rates, width=0.52, color=colors_c, alpha=0.9)
        ax.set_xticks(x_c)
        ax.set_xticklabels(groups, fontsize=8.3)
        ax.set_ylim(0, 17.5)
        ax.set_ylabel("원내 사망률 (%)", fontsize=8.5)
        ax.set_title("C. 단일 타겟(원내 사망률) 분포 및 불균형 특성", fontsize=10.5, fontweight="bold", color="#1B365D")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)
        for b in bars_c:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.35,
                f"{b.get_height():.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#1E293B",
            )

        # Panel D: Token Length & Vocabulary Fit for 22 Common Features
        ax = axes[1, 1]
        models_d = ["BioBERT\n(영문 전용)", "KM-BERT\n(한글 중심)", "M-BERT\n(범용 다국어)", "bi-BERT 3종\n(한·영 45K 어휘)"]
        avg_tokens = [134.5, 250.8, 153.6, 110.2]
        unk_rates = [10.39, 0.003, 0.002, 0.0001]
        y_d = np.arange(len(models_d))
        bars_d = ax.barh(y_d, avg_tokens, height=0.48, color=["#94A3B8", "#F59E0B", "#3B82F6", "#059669"], alpha=0.9)
        ax.axvline(256, color="#DC2626", linestyle="--", linewidth=1.4, label="bi-BERT 최대 허용 길이 (256 토큰)")
        ax.set_yticks(y_d)
        ax.set_yticklabels(models_d, fontsize=8.5)
        ax.set_xlim(0, 345)
        ax.set_ylim(-0.95, 3.6)
        ax.set_xlabel("평균 토큰 수 (한·영 혼용 임상 텍스트 기준)", fontsize=8.5)
        ax.set_title("D. 한·영 혼용 텍스트 토큰 길이 & [UNK] 손실률 (Jo et al., 2025)", fontsize=10.2, fontweight="bold", color="#1B365D")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)
        for idx, b in enumerate(bars_d):
            ax.text(
                b.get_width() + 4.0,
                b.get_y() + b.get_height() / 2,
                f"{avg_tokens[idx]:.1f}토큰 ([UNK] {unk_rates[idx]}%)",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color="#1E293B",
            )
        ax.legend(loc="lower right", fontsize=7.8, frameon=True)

        fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=1.6, w_pad=1.5)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return out_path


def create_fig3_architectures(out_path: Path) -> Path:
    """Figure 3: How the 22 common features enter the 4 model groups for mortality prediction."""
    fig, ax = plt.subplots(figsize=(11.4, 6.0), dpi=300)
    try:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        ax.text(
            0.5,
            0.965,
            "공통 22개 속성이 각 모델군에 어떻게 변환·입력되어 원내 사망을 예측하는가?",
            ha="center",
            va="top",
            fontsize=12.5,
            fontweight="bold",
            color="#1B365D",
        )

        rows = [
            {
                "y": 0.69,
                "name": "군집 1. 해외 임상 BERT\n(BioBERT · ClinicalBERT)",
                "inp_title": "영문 or 한·영 혼용 텍스트 (≤256토큰)",
                "inp": "[EN] '59yo M, Wt 60.5kg. Cr 0.78 [Normal]'\n[KO-EN] '59세 남환... Cr 0.78 [정상]'\n※ 한글 어절은 [UNK]로 손실 (10.4%)",
                "arch_title": "영문 전용 WordPiece (29K) + 12L BERT",
                "arch": "PubMed / MIMIC-III 영문 사전학습\n[CLS] 벡터 → Linear(768→1) + Sigmoid",
                "out": "원내 사망 확률\n(Mortality)",
                "bg": "#EFF6FF",
                "edge": "#2563EB",
            },
            {
                "y": 0.47,
                "name": "군집 2-A. 한국어 의료 BERT\n(KM-BERT · M-BERT)",
                "inp_title": "영문 or 한·영 혼용 텍스트",
                "inp": "[EN] 영문 의학용어가 잘게 쪼개짐\n[KO-EN] 한국어 어절은 잘 읽으나\n영어 서브워드 393개뿐 (토큰 수 급증)",
                "arch_title": "KR-BERT 음절/어휘(27K) + 12L BERT",
                "arch": "한국어 의학교과서·뉴스 1.16억 단어 학습\n(실제 영문 EHR 임상노트 경험 부족)",
                "out": "원내 사망 확률\n(Mortality)",
                "bg": "#FEF3C7",
                "edge": "#D97706",
            },
            {
                "y": 0.25,
                "name": "군집 2-B. 이중언어 bi-BERT\n(bi-KM / bi-Bio / bi-M)",
                "inp_title": "영문 & 한·영 혼용 완벽 호환 (~110토큰)",
                "inp": "최근값 + 임상 참고치 태그 결합:\n'59세 남환, Cr 0.78 [정상], WBC 11.4 [높음]'\n★ [UNK] 0.0001% · 256토큰 내 100% 보존",
                "arch_title": "45,000 한·영 WordPiece + 12L BERT",
                "arch": "한국 의료 텍스트(49.6%) + 영문 의학 &\n미국 MIMIC-IV EHR(1.77억 토큰) 적응 학습\n[CLS] 벡터 → 이진 분류 헤드",
                "out": "원내 사망 확률\n(Mortality)",
                "bg": "#ECFDF5",
                "edge": "#059669",
            },
            {
                "y": 0.03,
                "name": "군집 3. 정형 베이스라인\n(XGBoost · GenHPF)",
                "inp_title": "22개 수치 벡터 / 자리수 분해 토큰",
                "inp": "• XGBoost: [59, 1, 162.2, 60.5, 0.78, ...]\n• GenHPF: 'lab | cr | 0 . 7 8'\n(동일 22개 공통 속성만 사용)",
                "arch_title": "트리 앙상블 / 계층형 경량 Transformer",
                "arch": "연속형 수치 분기(XGBoost) 및\nDigit Place Embedding(GenHPF)으로\nBERT 계열의 수치 해석력 검증 기준선 역할",
                "out": "원내 사망 확률\n(Mortality)",
                "bg": "#F8FAFC",
                "edge": "#334155",
            },
        ]

        for cx, label in [
            (0.095, "비교 모델군"),
            (0.325, "① 22개 공통 속성 입력 형태"),
            (0.625, "② 토크나이저 & 인코더 구조"),
            (0.895, "③ 단일 타겟 출력"),
        ]:
            ax.text(
                cx,
                0.91,
                label,
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#1B365D", edgecolor="none"),
            )

        arrow_kw = dict(arrowstyle="-|>", color="#475569", lw=1.4, mutation_scale=12)
        for r in rows:
            y = r["y"]
            h = 0.165
            patch = mpatches.FancyBboxPatch(
                (0.015, y),
                0.16,
                h,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                facecolor=r["edge"],
                edgecolor="none",
            )
            ax.add_patch(patch)
            ax.text(
                0.095,
                y + h / 2,
                r["name"],
                ha="center",
                va="center",
                fontsize=8.4,
                fontweight="bold",
                color="#FFFFFF",
                linespacing=1.3,
            )

            draw_rounded_box(
                ax,
                0.20,
                y,
                0.25,
                h,
                r["inp_title"],
                r["inp"],
                r["bg"],
                r["edge"],
                title_color=r["edge"],
                title_size=8.2,
                body_size=7.5,
            )
            draw_rounded_box(
                ax,
                0.49,
                y,
                0.27,
                h,
                r["arch_title"],
                r["arch"],
                r["bg"],
                r["edge"],
                title_color=r["edge"],
                title_size=8.2,
                body_size=7.5,
            )
            patch_out = mpatches.FancyBboxPatch(
                (0.81, y + 0.015),
                0.17,
                h - 0.03,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                facecolor="#EEF4F8",
                edgecolor="#1B365D",
                linewidth=1.3,
            )
            ax.add_patch(patch_out)
            ax.text(
                0.895,
                y + h / 2,
                r["out"],
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#1B365D",
                linespacing=1.3,
            )

            ax.annotate("", xy=(0.195, y + h / 2), xytext=(0.178, y + h / 2), arrowprops=arrow_kw)
            ax.annotate("", xy=(0.485, y + h / 2), xytext=(0.455, y + h / 2), arrowprops=arrow_kw)
            ax.annotate("", xy=(0.805, y + h / 2), xytext=(0.765, y + h / 2), arrowprops=arrow_kw)

        fig.tight_layout(pad=0.3)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return out_path


# ==================== DOCX XML STYLING HELPERS ====================


def set_run_font(
    run,
    font_name: str = "맑은 고딕",
    size_pt: float = 10.0,
    bold: bool = False,
    color: RGBColor = RGB_BODY,
) -> None:
    """Apply consistent East Asian + Latin font styling to a python-docx run."""
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    east_asia_font = "맑은 고딕" if font_name == "Consolas" else font_name
    rfonts.set(qn("w:ascii"), font_name)
    rfonts.set(qn("w:hAnsi"), font_name)
    rfonts.set(qn("w:eastAsia"), east_asia_font)
    rfonts.set(qn("w:cs"), font_name)


def set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def set_cell_margins(cell, top: int = 90, bottom: int = 90, left: int = 130, right: int = 130) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def set_table_borders(table, border_hex: str = HEX_BORDER) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="8" w:space="0" w:color="{HEX_NAVY}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_NAVY}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("- ")
    set_run_font(r1, size_pt=9, color=RGB_MUTED)
    fld = parse_xml(
        f'<w:fldSimple {nsdecls("w")} w:instr="PAGE">'
        f'  <w:r><w:rPr><w:rFonts w:ascii="맑은 고딕" w:hAnsi="맑은 고딕" w:eastAsia="맑은 고딕"/>'
        f'  <w:color w:val="{HEX_MUTED}"/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr><w:t>1</w:t></w:r>'
        f"</w:fldSimple>"
    )
    p._p.append(fld)
    r2 = p.add_run(" -")
    set_run_font(r2, size_pt=9, color=RGB_MUTED)


def add_running_header(section, text: str) -> None:
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run(text)
    set_run_font(r, size_pt=8.5, color=RGB_MUTED)


def add_h1(doc: Document, number_str: str, title: str) -> None:
    """Styled chapter heading with bottom accent border and outline level 0 for Navigation Pane."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r_num = p.add_run(f"{number_str}  ")
    set_run_font(r_num, size_pt=14, bold=True, color=RGB_TEAL)
    r_txt = p.add_run(title)
    set_run_font(r_txt, size_pt=14, bold=True, color=RGB_NAVY)
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:outlineLvl {nsdecls("w")} w:val="0"/>'))
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="12" w:space="4" w:color="{HEX_NAVY}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


def add_h2(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"▸ {title}")
    set_run_font(r, size_pt=11.5, bold=True, color=RGB_TEAL)
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:outlineLvl {nsdecls("w")} w:val="1"/>'))


def add_body(doc: Document, text: str, space_after: float = 5.0, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.32
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        set_run_font(rb, size_pt=10, bold=True, color=RGB_NAVY)
    r = p.add_run(text)
    set_run_font(r, size_pt=10, color=RGB_BODY)


def add_bullet(doc: Document, bold_lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.35)
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.3
    r_dot = p.add_run("• ")
    set_run_font(r_dot, size_pt=10, bold=True, color=RGB_TEAL)
    if bold_lead:
        r_lead = p.add_run(bold_lead)
        set_run_font(r_lead, size_pt=10, bold=True, color=RGB_NAVY)
    r_txt = p.add_run(text)
    set_run_font(r_txt, size_pt=10, color=RGB_BODY)


def add_callout(
    doc: Document,
    title: str,
    lines: Sequence[str],
    bg_hex: str = HEX_ICE,
    border_hex: str = HEX_TEAL,
    title_rgb: RGBColor = RGB_NAVY,
) -> None:
    """Create a 1x1 shaded callout box with a thick left accent border."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Cm(16.6)
    set_cell_shading(cell, bg_hex)
    set_cell_margins(cell, top=110, bottom=110, left=180, right=160)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_pr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'  <w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
            f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f"</w:tcBorders>"
        )
    )
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(4)
    rt = p0.add_run(title)
    set_run_font(rt, size_pt=10.5, bold=True, color=title_rgb)
    for idx, line in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2 if idx < len(lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.28
        r = p.add_run(line)
        set_run_font(r, size_pt=9.5, color=RGB_BODY)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_code_example_box(doc: Document, title: str, code_lines: Sequence[str]) -> None:
    """Monospace-like example box for concrete serialization / preprocessing examples."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Cm(16.6)
    set_cell_shading(cell, "F1F5F9")
    set_cell_margins(cell, top=90, bottom=90, left=160, right=160)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_pr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'  <w:left w:val="single" w:sz="16" w:space="0" w:color="{HEX_NAVY}"/>'
            f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f"</w:tcBorders>"
        )
    )
    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(3)
    rt = p0.add_run(title)
    set_run_font(rt, size_pt=9.5, bold=True, color=RGB_NAVY)
    for idx, line in enumerate(code_lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.5 if idx < len(code_lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.2
        r = p.add_run(line)
        set_run_font(r, font_name="Consolas", size_pt=8.8, color=RGB_BODY)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_cm: Sequence[float] | None = None,
    font_pt: float = 9.0,
) -> None:
    """Create a clean publication-styled table with navy header and alternating zebra rows."""
    if not headers:
        raise ValueError("headers must contain at least one column.")
    if col_widths_cm is not None and len(col_widths_cm) != len(headers):
        raise ValueError(
            f"col_widths_cm length ({len(col_widths_cm)}) must match headers length ({len(headers)})."
        )
    for idx, row_vals in enumerate(rows):
        if len(row_vals) != len(headers):
            raise ValueError(f"Row {idx} length ({len(row_vals)}) must match headers length ({len(headers)}).")
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    tr_pr = tbl.rows[0]._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))

    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        if col_widths_cm:
            cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, HEX_NAVY)
        set_cell_margins(cell, top=90, bottom=90, left=100, right=100)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        set_run_font(r, size_pt=font_pt, bold=True, color=RGB_WHITE)

    for r_idx, row_vals in enumerate(rows):
        tr_pr_row = tbl.rows[r_idx + 1]._tr.get_or_add_trPr()
        tr_pr_row.append(OxmlElement("w:cantSplit"))
        bg = HEX_LIGHT_ROW if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c_idx)
            if col_widths_cm:
                cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=75, bottom=75, left=100, right=100)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.24
            r = p.add_run(str(val))
            set_run_font(r, size_pt=font_pt, bold=(c_idx == 0), color=RGB_NAVY if c_idx == 0 else RGB_BODY)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 16.2) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    set_run_font(rc, size_pt=8.8, color=RGB_MUTED)


def add_model_card(
    doc: Document,
    badge: str,
    title: str,
    subtitle: str,
    rows: Sequence[tuple[str, str]],
) -> None:
    """Structured easy-to-read specification card for each model family."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    rb = p.add_run(f"[{badge}] ")
    set_run_font(rb, size_pt=11, bold=True, color=RGB_TEAL)
    rt = p.add_run(title)
    set_run_font(rt, size_pt=11, bold=True, color=RGB_NAVY)
    if subtitle:
        rs = p.add_run(f"  —  {subtitle}")
        set_run_font(rs, size_pt=9.5, color=RGB_MUTED)

    add_styled_table(
        doc,
        headers=["구분", "상세 내용"],
        rows=rows,
        col_widths_cm=[3.5, 13.1],
        font_pt=9.2,
    )


def build_document(output_dir: Path) -> tuple[Path, list[Path]]:
    """Generate figures and assemble the full DOCX report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    configure_korean_matplotlib_font()
    fig1 = create_fig1_pipeline(fig_dir / "fig1_pipeline_overview.png")
    fig2 = create_fig2_domain_shift(fig_dir / "fig2_domain_shift.png")
    fig3 = create_fig3_architectures(fig_dir / "fig3_model_architectures.png")

    doc = Document()

    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.1)
    section.bottom_margin = Cm(2.1)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.different_first_page_header_footer = True
    add_running_header(section, "공통 22개 속성 기반 해외 임상 BERT vs 한국/이중언어 bi-BERT 비교 연구 설계서")
    add_page_number_footer(section)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "맑은 고딕"
    normal_style.font.size = Pt(10)

    # ==================== COVER / TITLE BANNER ====================
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    bcell = banner.cell(0, 0)
    bcell.width = Cm(16.6)
    set_cell_shading(bcell, HEX_NAVY)
    set_cell_margins(bcell, top=260, bottom=260, left=240, right=240)
    bp1 = bcell.paragraphs[0]
    bp1.paragraph_format.space_after = Pt(6)
    r_tag = bp1.add_run("RESEARCH DESIGN REPORT  |  22 COMMON EHR FEATURES & BILINGUAL bi-BERT")
    set_run_font(r_tag, size_pt=9, bold=True, color=RGBColor(0x7D, 0xD3, 0xFC))

    bp2 = bcell.add_paragraph()
    bp2.paragraph_format.space_after = Pt(6)
    r_title = bp2.add_run("공통 22개 임상 속성 기반 해외 임상 BERT 및\n한국·이중언어 bi-BERT 원내 사망 예측 연구 설계서")
    set_run_font(r_title, size_pt=18.5, bold=True, color=RGB_WHITE)

    bp3 = bcell.add_paragraph()
    bp3.paragraph_format.space_after = Pt(0)
    r_sub = bp3.add_run(
        "미국 PhysioNet 2012 & 한국 서울대병원 VitalDB 독립 Train-Test | 영문 vs 한국 병원식 한·영 혼용 텍스트 비교"
    )
    set_run_font(r_sub, size_pt=10.2, color=RGBColor(0xE2, 0xE8, 0xF0))

    sp0 = doc.add_paragraph()
    sp0.paragraph_format.space_after = Pt(6)

    # Metadata summary grid
    add_styled_table(
        doc,
        headers=["항목", "확정된 연구 설계 내용"],
        rows=[
            (
                "핵심 연구 목표",
                "미국(PhysioNet 2012)과 한국(VitalDB)이 1:1로 공통 보유한 22개 정형 속성을 텍스트(수치 + 임상 정상/비정상 태그)로 변환한 뒤, "
                "미국 내부 Train-Test와 한국 내부 Train-Test(영문 버전 vs 한·영 혼용 버전)에서 해외 임상 BERT와 한국/이중언어 bi-BERT의 원내 사망 예측력을 비교 검증함.",
            ),
            (
                "입력 데이터 및 변수 고정",
                "• 미국 PhysioNet Challenge 2012 (8,000명 ICU) & 한국 서울대병원 VitalDB (6,388건 / 고유 6,090명)\n"
                "• 전 모델 100% 동일하게 '공통 22개 속성'(인구학/신체 4개 + 혈액·가스검사 18개, 측정 단위 완전 일치)만 사용",
            ),
            (
                "단일 예측 타겟",
                "• 원내 사망 여부 (In-hospital Mortality: 미국 In-hospital_death 14.03% / 한국 death_inhosp 0.89%)\n"
                "※ 한국의 낮은 사망률(57명, 0.89%)로 인한 클래스 불균형 해소 기법은 추후 별도 전략으로 고안·적용",
            ),
            (
                "비교 모델 라인업 (9종)",
                "① 해외 임상/다국어 BERT: BioBERT, ClinicalBERT (Bio_ClinicalBERT), M-BERT\n"
                "② 한국/이중언어 의료 BERT: KM-BERT, bi-KM-BERT, bi-BioBERT, bi-M-BERT (KU-RIAS/bi-medical-bert)\n"
                "③ 정형 & EHR-to-Text 베이스라인: XGBoost (수치 테이블), GenHPF (Key-Value + 숫자 자리수 분해)",
            ),
        ],
        col_widths_cm=[3.8, 12.8],
        font_pt=9.1,
    )

    add_callout(
        doc,
        "💡 확정된 연구 설계의 4대 핵심 포인트",
        [
            "1. [공정성 100% 확보] 비공통 변수를 모두 배제하고 미국과 한국 데이터셋이 완벽히 똑같은 단위로 공유하는 '22개 공통 속성'만 모든 모델에 동일하게 투입합니다.",
            "2. [bi-BERT 256토큰 제약과 완벽한 조화] bi-BERT 3종(bi-KM-BERT, bi-BioBERT, bi-M-BERT)의 최대 입력 길이는 256토큰입니다. 22개 공통 속성 요약값은 약 100~140토큰이므로 잘림(Truncation) 없이 100% 들어갑니다.",
            "3. [수치 불감증 보완] BERT가 연속형 숫자 크기에 둔감한 한계를 보완하기 위해 '최근값 + 임상 정상/비정상 태그(예: Cr 1.8 [High/높음])'를 함께 직렬화합니다.",
            "4. [한·영 혼용(Code-switching) 킬러 비교] 한국 내부 Train-Test를 '영문 버전'과 '한국 병원식 한·영 혼용 버전(59세 남환, Cr 0.78 [정상])' 두 가지로 수행해, 해외 BERT가 [UNK]로 무너질 때 이중언어 bi-BERT가 어떻게 방어하는지 증명합니다.",
        ],
        bg_hex=HEX_GREEN_BG,
        border_hex=HEX_GREEN_BORDER,
        title_rgb=RGB_GREEN,
    )

    # ==================== CHAPTER 1 ====================
    add_h1(doc, "01", "연구 배경 및 왜 '22개 공통 속성 + bi-BERT'인가?")
    add_body(
        doc,
        "한국 실제 병원의 전자의무기록(EMR)은 한국어 임상 서술('59세 남환, 수술 전 혈액검사 소견')과 영문 의학 약어('WBC', 'Cr', 'AST', 'Lactate')가 한 문장 안에 섞여 있는 한·영 혼용(Code-switching) 구조를 갖습니다. "
        "기존 해외 의학 언어모델(BioBERT, ClinicalBERT)은 영어 단일언어로만 학습되어 한국어가 들어오면 알 수 없는 토큰([UNK])으로 깨지고, 반대로 순수 한국어 의료 모델(KM-BERT)은 영어 서브워드 어휘가 393개(1.46%)뿐이어서 영문 약어와 수치 표기가 과도하게 쪼개지는 한계가 있었습니다.",
    )
    add_body(
        doc,
        "최근 고려대·국립보건연구원 연구진(Jo et al., BMC Med Inform Decis Mak 2025)이 공개한 한·영 이중언어 의료 언어모델 'bi-BERT 3종(bi-KM-BERT, bi-BioBERT, bi-M-BERT)'은 45,000개 한·영 통합 WordPiece 어휘와 한국 의료 텍스트 + 미국 MIMIC-IV EHR(1.77억 토큰)을 결합해 적응 사전학습을 수행했습니다. "
        "본 연구는 미국 ICU 데이터(PhysioNet 2012)와 한국 서울대병원 데이터(VitalDB)가 공통으로 가진 22개 핵심 임상 속성을 활용해, 이 모델들이 실제 환자 원내 사망 예측에서 얼마나 효과적으로 작동하는지 검증합니다.",
    )

    add_figure(
        doc,
        fig1,
        "[그림 1] 공통 22개 속성 기반 미국 내부 Train-Test 및 한국 내부 Train-Test(영문 vs 한·영 혼용) 연구 파이프라인",
    )

    # ==================== CHAPTER 2 ====================
    add_h1(doc, "02", "데이터셋 구조 및 1:1 매칭된 공통 22개 속성")
    add_body(
        doc,
        "로컬에 확보된 미국 PhysioNet Challenge 2012(8,000명)와 한국 VitalDB(6,388건 / 고유 환자 6,090명)에서 정확히 1:1로 대응되는 22개 공통 속성만 추출합니다. "
        "전수 확인 결과 22개 변수 모두 양국 데이터셋에서 측정 단위가 100% 동일하여 별도의 단위 환산 오차가 전혀 발생하지 않습니다.",
    )

    add_styled_table(
        doc,
        headers=["구분", "미국 PhysioNet 2012 (트랙 1)", "한국 VitalDB · 서울대병원 (트랙 2-A / 2-B)"],
        rows=[
            ("코호트 규모", "성인 ICU 8,000명 (set-a 4,000 + set-b 4,000)", "수술·중환자 6,388건 (고유 환자 6,090명, 성인 필터링 적용)"),
            ("입력 변수", "공통 22개 속성 (인구학/신체 4개 + 혈액·가스검사 18개)", "공통 22개 속성 (100% 동일 변수 및 동일 단위)"),
            ("관측 시간 윈도우", "ICU 입실 후 00:00 ~ 48:00 내 측정 기록", "수술 종료 시점 이전(dt ≤ opend) 측정 기록 (수술 후 누수 차단)"),
            ("단일 예측 타겟", "원내 사망 (In-hospital_death)\n→ 사망 1,122명 (14.03%) / 생존 6,878명", "원내 사망 (death_inhosp)\n→ 전체 사망 57명 (0.89%), ICU군 사망 36명 (2.99%)"),
            ("텍스트 직렬화", "영문 버전 (EN): 영문 서술 + 수치 + [Low/Normal/High]", "① 영문 버전 (EN): 미국과 동일한 영문 템플릿\n② 한·영 혼용 버전 (KO-EN): 한국 병원식 서술 + 영문 약어 + [낮음/정상/높음]"),
            ("학습·평가 분할", "미국 데이터 내부 Train / Val / Test 분할", "한국 데이터 내부 Train / Val / Test 분할 (subjectid 환자 단위 그룹 분할)"),
        ],
        col_widths_cm=[3.2, 6.7, 6.7],
        font_pt=8.9,
    )

    add_h2(doc, "공통 22개 속성 전체 목록 및 임상 정상 참고치(Reference Range) 기준")
    add_styled_table(
        doc,
        headers=["분류", "공통 속성 (미국 ↔ 한국 컬럼명)", "측정 단위", "임상 정상 참고치 (태그 부여 기준)", "한·미 중앙값 비교 (US vs KR)"],
        rows=[
            ("인구학·신체\n(4개)", "1. Age ↔ age\n2. Gender ↔ sex\n3. Height ↔ height\n4. Weight ↔ weight", "years\nM / F\ncm\nkg", "성인 (≥65세 Elderly/고령 표기)\nMale/남환 vs Female/여환\n신체 계측치\n신체 계측치", "67.0세 vs 59.0세\n남 56.3% vs 남 50.8%\n170.2 cm vs 162.2 cm\n80.0 kg vs 60.5 kg"),
            ("일반혈액·신장·\n전해질·혈당\n(9개)", "5. HCT ↔ hct\n6. WBC ↔ wbc\n7. Platelets ↔ plt\n8. BUN ↔ bun\n9. Creatinine ↔ cr\n10. Na ↔ na\n11. K ↔ k\n12. Glucose ↔ gluc\n13. HCO3 ↔ hco3", "%\n10³/μL\n10³/μL\nmg/dL\nmg/dL\nmEq/L\nmEq/L\nmg/dL\nmEq/L", "36.0 – 50.0%\n4.0 – 10.0\n150 – 400\n7.0 – 20.0\n0.60 – 1.20\n135 – 145\n3.5 – 5.0\n70 – 140\n22.0 – 28.0", "30.3% vs 33.0%\n11.40 vs 8.20\n172.0 vs 199.0\n20.0 vs 15.0\n1.00 vs 0.78\n139.0 vs 138.0\n4.10 vs 4.00\n127.0 vs 121.0\n23.0 vs 25.4"),
            ("동맥혈가스·젖산·\n간기능·알부민\n(9개)", "14. pH ↔ ph\n15. PaO2 ↔ po2\n16. PaCO2 ↔ pco2\n17. Lactate ↔ lac\n18. SaO2 ↔ sao2\n19. AST ↔ ast\n20. ALT ↔ alt\n21. Bilirubin ↔ tbil\n22. Albumin ↔ alb", "pH\nmmHg\nmmHg\nmmol/L\n%\nIU/L\nIU/L\nmg/dL\ng/dL", "7.35 – 7.45\n80 – 100\n35 – 45\n0.5 – 2.0\n95 – 100%\n10 – 40\n7 – 40\n0.2 – 1.2\n3.5 – 5.0", "7.38 vs 7.40\n121.0 vs 150.0\n39.0 vs 41.0\n2.10 vs 1.20\n97.0% vs 99.0%\n62.0 vs 26.0\n43.0 vs 24.0\n0.90 vs 0.80\n2.90 vs 3.30"),
        ],
        col_widths_cm=[2.6, 3.8, 2.0, 4.2, 4.0],
        font_pt=8.7,
    )

    add_figure(
        doc,
        fig2,
        "[그림 2] 공통 22개 속성의 한·미 분포 비교, 원내 사망률 특성 및 bi-BERT 토크나이저 효율성([UNK] 비율 0.0001%)",
    )

    # ==================== CHAPTER 3 ====================
    add_h1(doc, "03", "22개 공통 속성의 텍스트 직렬화(Serialization) 설계")
    add_body(
        doc,
        "BERT 계열 언어모델에 22개 정형 변수를 넣을 때 가장 중요한 두 가지 기술적 요구사항은 "
        "① bi-BERT의 최대 시퀀스 길이(256 토큰, KM-BERT는 128 토큰)를 절대 초과하지 않을 것, "
        "② WordPiece 토크나이저가 연속형 숫자의 높고 낮음을 잘 구분하지 못하는 한계(Numeracy 문제)를 보완할 것입니다.",
    )

    add_h2(doc, "3.1 최근값(대표값) + 임상 정상/비정상 태그 결합 방식")
    add_bullet(
        doc,
        "시계열 요약 기준: ",
        "관측 구간 내 여러 번 측정된 혈액검사는 환자의 가장 최신 상태를 반영하는 '최근값(Last value, 또는 최악값)' 1개로 요약합니다. 측정되지 않은 검사는 'Not measured(미측정)'로 표기하거나 생략합니다.",
    )
    add_bullet(
        doc,
        "임상 참고치 태그 부착: ",
        "각 수치 바로 뒤에 임상 정상 참고치 기준에 따른 판정 태그([Low] / [Normal] / [High], 한국어 [낮음] / [정상] / [높음])를 명시하여, BERT의 Self-Attention이 숫자 조각뿐 아니라 임상적 위험 상태 토큰에 직접 주의를 집중할 수 있도록 설계합니다.",
    )

    add_code_example_box(
        doc,
        "▶ 동일 환자(22개 공통 속성)의 3가지 모델 입력 변환 실제 예시",
        [
            "[1. 영문 텍스트 버전 (EN) — 미국 트랙 1 & 한국 트랙 2-A 공통 포맷 (~115 토큰)]",
            "Patient: 59-year-old male, height 162.2 cm, weight 60.5 kg.",
            "Laboratory results: HCT 33.0% [Low], WBC 11.4 10^3/uL [High], Platelets 199 10^3/uL [Normal],",
            "BUN 24.0 mg/dL [High], Creatinine 1.45 mg/dL [High], Na 138 mEq/L [Normal], K 4.1 mEq/L [Normal],",
            "Glucose 152 mg/dL [High], HCO3 21.0 mEq/L [Low], pH 7.33 [Low], PaO2 92 mmHg [Normal],",
            "PaCO2 38 mmHg [Normal], Lactate 2.8 mmol/L [High], SaO2 97% [Normal], AST 54 IU/L [High],",
            "ALT 45 IU/L [High], Bilirubin 1.1 mg/dL [Normal], Albumin 2.9 g/dL [Low].",
            "",
            "[2. 한국 병원식 한·영 혼용 버전 (KO-EN) — 한국 트랙 2-B 포맷 (~110 토큰)]",
            "환자 정보: 59세 남환, 신장 162.2 cm, 체중 60.5 kg.",
            "혈액검사 소견: HCT 33.0% [낮음], WBC 11.4 10^3/uL [높음], Platelets 199 10^3/uL [정상],",
            "BUN 24.0 mg/dL [높음], Creatinine 1.45 mg/dL [높음], Na 138 mEq/L [정상], K 4.1 mEq/L [정상],",
            "Glucose 152 mg/dL [높음], HCO3 21.0 mEq/L [낮음], pH 7.33 [낮음], PaO2 92 mmHg [정상],",
            "PaCO2 38 mmHg [정상], Lactate 2.8 mmol/L [높음], SaO2 97% [정상], AST 54 IU/L [높음],",
            "ALT 45 IU/L [높음], Bilirubin 1.1 mg/dL [정상], Albumin 2.9 g/dL [낮음].",
            "",
            "[3. 정형 베이스라인 포맷 — XGBoost & GenHPF]",
            "• XGBoost: 길이 22 숫자 벡터 [59.0, 1.0, 162.2, 60.5, 33.0, 11.4, 199.0, 24.0, 1.45, ...]",
            "• GenHPF:  'demo | age 5 9 | sex M | height 1 6 2 . 2 | weight 6 0 . 5' + 'lab | cr | 1 . 4 5' ...",
        ],
    )

    # ==================== CHAPTER 4 ====================
    add_h1(doc, "04", "비교 모델 라인업 상세 해부 (해외 BERT vs 한국/이중언어 bi-BERT)")
    add_body(
        doc,
        "22개 공통 속성 위에서 공정하게 원내 사망 예측력을 겨룰 3개 모델 군집(총 9종 모델)의 구조와 핵심 검증 포인트입니다.",
    )

    add_figure(
        doc,
        fig3,
        "[그림 3] 공통 22개 속성이 해외 BERT, 한국 KM-BERT, 이중언어 bi-BERT, 정형 베이스라인에 처리되는 구조",
    )

    add_model_card(
        doc,
        "군집 1",
        "해외 임상 및 다국어 BERT (BioBERT · ClinicalBERT · M-BERT)",
        "HuggingFace 공개 가중치 (영문 임상/의학 표준 모델)",
        [
            ("모델 구성", "• BioBERT (dmis-lab/biobert-base-cased-v1.1): PubMed/PMC 영문 의학논문 사전학습 (어휘 28,996개)\n• ClinicalBERT (emilyalsentzer/Bio_ClinicalBERT): 미국 MIMIC-III 영문 중환자실 임상노트 사전학습\n• M-BERT (bert-base-multilingual-cased): 104개 언어 일반 Wikipedia 사전학습 (어휘 119,547개)"),
            ("입력 & 예측", "입력: 22개 공통 속성 텍스트(EN 또는 KO-EN) → 출력: [CLS] 벡터 + 이진 분류 헤드로 원내 사망 확률 예측"),
            ("강점 및 한계\n(검증 포인트)", "• 미국 트랙 1(EN)과 한국 트랙 2-A(EN)에서는 탄탄한 영문 의학 표현력을 발휘함.\n• 하지만 한국 트랙 2-B(한·영 혼용 KO-EN)에서는 BioBERT 어휘 내 한국어 토큰이 10개(0.03%)뿐이어서 한국어 임상 서술('남환', '혈액검사', '[높음]')이 전부 [UNK]로 손실되는 치명적 한계가 발생함."),
        ],
    )

    add_model_card(
        doc,
        "군집 2",
        "한국어 의료 & 한·영 이중언어 임상 BERT (KM-BERT · bi-KM-BERT · bi-BioBERT · bi-M-BERT)",
        "참고 논문: Kim et al. (Sci Rep 2022) & Jo et al. (BMC Med Inform Decis Mak 2025) · KU-RIAS 공개 가중치",
        [
            ("모델 구성", "• KM-BERT (madatnlp/km-bert): 서울대 KR-BERT 기반, 한국어 의학교과서·건강뉴스·논문 1.16억 단어 학습 (어휘 26,986개: 한글 80.0%, 영어 1.46%[393개])\n• bi-KM-BERT / bi-BioBERT / bi-M-BERT (github.com/KU-RIAS/bi-medical-bert): 위 3개 기반 모델(KM-BERT, BioBERT, M-BERT)의 임베딩 층을 새로 구축한 '45,000개 한·영 이중언어 WordPiece 어휘(한글 54.4% + 영어 33.8%)'로 확장한 뒤, 한국 의료 코퍼스(49.6%) + 영어 의학 및 미국 MIMIC-IV EHR(50.4%, 총 4.87억 토큰)로 5 에폭 MLM 적응 사전학습한 모델."),
            ("입력 & 예측", "입력: 22개 공통 속성 텍스트(EN 및 KO-EN, 최대 256토큰) → 출력: [CLS] 벡터 + 이진 분류 헤드로 원내 사망 확률 예측"),
            ("강점 및 핵심\n검증 가설", "• [가설 1] 한·영 혼용(트랙 2-B)에서 bi-BERT 3종은 [UNK] 비율 0.0001%와 가장 짧은 토큰 길이(~110토큰)로 해외 단일언어 BERT 및 순수 한글 KM-BERT를 모두 능가할 것이다.\n• [가설 2] 영문 전용(트랙 1 & 트랙 2-A)에서도 bi-BERT는 MIMIC-IV 703만 문장 사전학습 덕분에 원본 KM-BERT 대비 영문 임상 수치·약어 이해도가 크게 향상되었을 것이다.\n• [가설 3] 3종의 bi-BERT 중 한국어 의료 지식을 기저에 둔 bi-KM-BERT와 영문 의학 지식을 기저에 둔 bi-BioBERT 중 어느 쪽이 22개 속성 사망 예측에서 더 우수한지 규명한다."),
        ],
    )

    add_model_card(
        doc,
        "군집 3",
        "정형 ML 및 EHR-to-Text 베이스라인 (XGBoost · GenHPF)",
        "수치형 테이블 기준선 & 계층형 텍스트 직렬화 기준선",
        [
            ("모델 구성", "• XGBoost / LightGBM: 22개 공통 속성을 숫자 벡터 그대로 입력받는 정형 데이터 최강 트리 앙상블\n• GenHPF (github.com/hoon9405/GenHPF): 22개 공통 속성을 Key-Value 텍스트로 바꾸고 숫자를 한 자리씩 쪼개는 자리수 임베딩(Digit Place Embedding)을 적용한 계층형 경량 Transformer"),
            ("비교 역할", "자연어 문장 형태로 22개 속성을 읽는 BERT/bi-BERT 계열이 전통적인 정형 수치 모델(XGBoost)이나 자리수 분해 모델(GenHPF) 대비 원내 사망 예측에서 얼마나 대등하거나 보완적인 성능을 내는지 평가하는 객관적 기준선."),
        ],
    )

    # ==================== CHAPTER 5 ====================
    add_h1(doc, "05", "실험 프로토콜 및 향후 핵심 과제 (클래스 불균형)")
    add_h2(doc, "5.1 3대 독립 Train-Test 비교 매트릭스 (교차 평가 배제)")
    add_body(
        doc,
        "미국 데이터와 한국 데이터의 모집단 특성(ICU 전체 vs 수술 환자)을 존중하여 억지 교차 평가를 배제하고, 각 데이터셋 내부에서 공정하게 Train / Test를 나누어 9종 모델의 원내 사망 예측 성능을 비교합니다.",
    )

    add_styled_table(
        doc,
        headers=["실험 트랙", "데이터셋 (코호트)", "입력 텍스트 언어 포맷", "비교 모델 (동일 22개 속성)", "핵심 평가 지표"],
        rows=[
            (
                "트랙 1\n(미국 내부)",
                "미국 PhysioNet 2012\n(n=8,000, 사망 14.03%)\nTrain / Val / Test",
                "영문 버전 (EN)\n최근값 + [Low/Normal/High]",
                "• 해외: BioBERT, ClinicalBERT, M-BERT\n• 한국/이중: KM-BERT, bi-KM, bi-Bio, bi-M\n• 정형: XGBoost, GenHPF",
                "AUROC, AUPRC,\nF1-score, Brier Score",
            ),
            (
                "트랙 2-A\n(한국 영문)",
                "한국 VitalDB 성인\n(고유 6,090명, 사망 0.89%)\nsubjectid 기준 Train / Test",
                "영문 버전 (EN)\n최근값 + [Low/Normal/High]",
                "상동 (9종 모델 전원 동일 분할에서 학습·평가)",
                "AUROC, AUPRC,\nF1-score, Recall@Precision",
            ),
            (
                "트랙 2-B\n(한국 한·영 혼용)",
                "한국 VitalDB 성인\n(트랙 2-A와 100% 동일 분할)",
                "한국 병원식 한·영 혼용 (KO-EN)\n최근값 + [낮음/정상/높음]",
                "상동 (BERT 계열 7종 모델의 EN 대비 성능 변화 및 [UNK] 영향 집중 비교)",
                "AUROC, AUPRC,\n[UNK] 비율, 토큰 중요도",
            ),
        ],
        col_widths_cm=[2.4, 3.8, 3.6, 4.2, 2.6],
        font_pt=8.7,
    )

    add_callout(
        doc,
        "📌 추후 집중 고안 과제: 한국 VitalDB 원내 사망 라벨의 극심한 불균형(0.89%) 해결",
        [
            "• 현황: 미국 PhysioNet 2012는 사망자가 1,122명(14.03%)으로 충분한 반면, 한국 VitalDB는 전체 6,388건 중 원내 사망이 57건(0.89%)으로 심각한 클래스 불균형(Class Imbalance)을 보입니다.",
            "• 향후 설계 방향: 기본 데이터 파이프라인과 모델 학습 코드를 먼저 구축한 뒤, 한국 트랙(2-A/2-B) 학습 시 ① 손실함수 가중치 조정(Class-weighted BCE / Focal Loss), ② 텍스트/특징 공간 오버샘플링 및 데이터 증강, ③ 중증 코호트 층화 전략 등 불균형 해소 기법을 별도로 고안하여 실험할 예정입니다.",
        ],
        bg_hex=HEX_AMBER_BG,
        border_hex=HEX_AMBER_BORDER,
        title_rgb=RGB_AMBER,
    )

    add_h2(doc, "5.2 단계별 코드 구현 및 실험 로드맵")
    add_styled_table(
        doc,
        headers=["단계", "핵심 작업", "세부 구현 내용", "산출물"],
        rows=[
            (
                "STEP 1",
                "공통 22개 속성 추출 &\n정제 파이프라인",
                "• PhysioNet 2012(-1 결측 치환, 48h 내 최근값 추출) 및 VitalDB(age≥18, dt≤opend 컷오프, subjectid 그룹 분할)\n• 22개 공통 속성 수치 테이블(Parquet/CSV) 생성",
                "정제된 22속성 수치 데이터셋\n(US / KR)",
            ),
            (
                "STEP 2",
                "수치 보완 텍스트 직렬화\n(EN & KO-EN)",
                "• 18개 혈액검사별 임상 정상 참고치 판정 함수([Low/Normal/High], [낮음/정상/높음]) 구현\n• 미국 EN, 한국 EN, 한국 KO-EN 텍스트 및 토크나이저별 토큰 길이/[UNK] 통계 검증",
                "직렬화 텍스트 데이터셋 3종\n& 토크나이저 분석표",
            ),
            (
                "STEP 3",
                "모델 학습 및 평가\n(트랙 1 → 트랙 2-A/2-B)",
                "• 정형 베이스라인(XGBoost, GenHPF) 학습·평가\n• 해외 BERT 3종(BioBERT, ClinicalBERT, M-BERT) vs 한국/이중언어 BERT 4종(KM-BERT, bi-KM, bi-Bio, bi-M) 파인튜닝 및 성능 비교",
                "3대 트랙 × 9종 모델\n성능 비교표 & 시각화",
            ),
            (
                "STEP 4",
                "불균형 해소 실험 &\n토큰 중요도 해석",
                "• 한국 VitalDB 사망 예측 불균형 해소 전략 적용 전후 비교\n• bi-BERT가 한·영 혼용 차트에서 어떤 임상 변수/태그에 집중했는지 Attention/Gradient 히트맵 시각화",
                "최종 분석 리포트 &\n논문/발표용 그래프",
            ),
        ],
        col_widths_cm=[1.8, 3.4, 8.0, 3.4],
        font_pt=8.8,
    )

    out_docx = output_dir / "해외_의료AI_한국인_일반화검증_연구설계서.docx"
    doc.save(str(out_docx))
    return out_docx, [fig1, fig2, fig3]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 22-feature bi-BERT clinical AI validation design DOCX.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Directory where the DOCX and figures/ subfolder will be written.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    out_docx, figs = build_document(args.output_dir)
    print(f"DOCX generated: {out_docx} ({out_docx.stat().st_size:,} bytes)")
    for fig in figs:
        print(f"Figure generated: {fig} ({fig.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
