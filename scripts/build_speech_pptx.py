"""Build visual-first 28-slide (+ 4 appendix) PPTX following updated Suggestion.md.

Output:
  ehr-serialization-benchmark/ppt_for_speech/한미_EHR_임상BERT_발표_수정본.pptx
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
PPT_DIR = ROOT / "ppt_for_speech"
FIG_DIR = PPT_DIR / "figures"
STATS_DIR = ROOT / "results" / "stats_paired_bootstrap"
OUT_PPTX = PPT_DIR / "한미_EHR_임상BERT_발표_수정본.pptx"

FONT_MAIN = "맑은 고딕"
FONT_MONO = "Consolas"
TOTAL_MAIN = 28

C_NAVY = RGBColor(0x16, 0x28, 0x36)
C_TEAL = RGBColor(0x1B, 0x6B, 0x7B)
C_BLUE = RGBColor(0x24, 0x75, 0xA5)
C_GREEN = RGBColor(0x2E, 0x8B, 0x57)
C_AMBER = RGBColor(0xC2, 0x6A, 0x1B)
C_RED = RGBColor(0xB8, 0x44, 0x42)
C_PURPLE = RGBColor(0x5B, 0x4B, 0x9E)
C_INK = RGBColor(0x1E, 0x29, 0x3B)
C_BODY = RGBColor(0x33, 0x41, 0x55)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_LINE = RGBColor(0xE2, 0xE8, 0xF0)
C_BG_SOFT = RGBColor(0xF8, 0xFA, 0xFC)
C_BG_BLUE = RGBColor(0xF0, 0xF6, 0xFC)
C_BG_TEAL = RGBColor(0xEE, 0xF8, 0xF8)
C_BG_WARN = RGBColor(0xFF, 0xF8, 0xEB)
C_BG_PURPLE = RGBColor(0xF5, 0xF3, 0xFF)
C_TBL_HDR = RGBColor(0x1E, 0x3A, 0x52)
C_TBL_ALT = RGBColor(0xF4, 0xF7, 0xFA)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def load_stats_lookup() -> Dict[Tuple[str, str, str], Dict[str, float]]:
    df = pd.read_csv(STATS_DIR / "single_model_ci.csv")
    lookup: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    for row in df.itertuples():
        lookup[(str(row.dataset), str(row.model_key), str(row.track))] = {
            "auroc": float(row.auroc),
            "fold_auroc_mean": float(row.fold_auroc_mean),
            "ap": float(row.ap),
        }
    return lookup


def set_run_style(run, size_pt: float, color: RGBColor = C_INK, bold: bool = False, font_name: str = FONT_MAIN) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color
    run.font.bold = bold


def add_textbox(
    slide, x: float, y: float, w: float, h: float, text: str,
    size_pt: float = 12.0, color: RGBColor = C_INK, bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT, font_name: str = FONT_MAIN, line_spacing: float = 1.20,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        set_run_style(r, size_pt=size_pt, color=color, bold=bold, font_name=font_name)
    return tb


def add_header_and_footer(
    slide, section_label: str, title: str, subtitle: str, source_note: str, slide_num: int,
) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.07))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    add_textbox(slide, 0.58, 0.19, 10.5, 0.26, section_label, size_pt=10.2, color=C_TEAL, bold=True)
    add_textbox(slide, 0.58, 0.45, 12.15, 0.48, title, size_pt=21.0, color=C_NAVY, bold=True)
    add_textbox(slide, 0.58, 0.96, 12.15, 0.36, subtitle, size_pt=12.0, color=C_BODY, bold=False)

    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.58), Inches(1.37), Inches(12.15), Inches(0.015))
    div.fill.solid()
    div.fill.fore_color.rgb = C_LINE
    div.line.fill.background()

    add_textbox(slide, 0.58, 7.10, 10.6, 0.26, f"근거 · {source_note}", size_pt=8.8, color=C_MUTED)
    num_str = f"{slide_num} / {TOTAL_MAIN}" if slide_num <= TOTAL_MAIN else f"부록 A{slide_num - TOTAL_MAIN}"
    add_textbox(slide, 11.40, 7.08, 1.33, 0.28, num_str, size_pt=9.5, color=C_MUTED, bold=True, align=PP_ALIGN.RIGHT)


def add_banner(
    slide, x: float, y: float, w: float, h: float, label: str, text: str,
    fill_rgb: RGBColor = C_BG_SOFT, accent_rgb: RGBColor = C_BLUE, text_size: float = 10.4,
) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.adjustments[0] = 0.06
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill_rgb
    rect.line.color.rgb = C_BORDER
    rect.line.width = Pt(0.9)

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + 0.12), Inches(y + (h - 0.30) / 2), Inches(1.65), Inches(0.30))
    pill.adjustments[0] = 0.25
    pill.fill.solid()
    pill.fill.fore_color.rgb = accent_rgb
    pill.line.fill.background()
    tf = pill.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    set_run_style(r, size_pt=9.2, color=C_WHITE, bold=True)

    add_textbox(slide, x + 1.90, y + 0.08, w - 2.02, h - 0.16, text, size_pt=text_size, color=C_INK, bold=False, line_spacing=1.18)


def add_card(
    slide, x: float, y: float, w: float, h: float, title: str, bullets: Sequence[str],
    fill_rgb: RGBColor = C_BG_SOFT, border_rgb: RGBColor = C_BORDER, accent_rgb: Optional[RGBColor] = C_BLUE,
    title_size: float = 12.5, body_size: float = 10.4,
) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.adjustments[0] = 0.03
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill_rgb
    rect.line.color.rgb = border_rgb
    rect.line.width = Pt(1.0)

    inner_x = x + 0.18
    inner_w = w - 0.32
    if accent_rgb is not None:
        stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.08), Inches(0.07), Inches(h - 0.16))
        stripe.fill.solid()
        stripe.fill.fore_color.rgb = accent_rgb
        stripe.line.fill.background()

    cur_y = y + 0.10
    if title:
        add_textbox(slide, inner_x, cur_y, inner_w, 0.32, title, size_pt=title_size,
                    color=accent_rgb if accent_rgb is not None else C_NAVY, bold=True)
        cur_y += 0.34

    if bullets:
        tb = slide.shapes.add_textbox(Inches(inner_x), Inches(cur_y), Inches(inner_w), Inches(max(0.22, y + h - cur_y - 0.08)))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.01)
        tf.margin_right = Inches(0.01)
        tf.margin_top = Inches(0.01)
        tf.margin_bottom = Inches(0.01)
        for idx, b in enumerate(bullets):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.line_spacing = 1.20
            p.space_after = Pt(4)
            r = p.add_run()
            r.text = f"•  {b}" if not b.startswith(("•", "▸", "—", "①", "②", "③", "④")) else b
            set_run_style(r, size_pt=body_size, color=C_BODY, bold=False)


def add_code_card(
    slide, x: float, y: float, w: float, h: float, badge: str, code_text: str,
    badge_rgb: RGBColor, fill_rgb: RGBColor = C_WHITE, code_size: float = 10.5,
) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.adjustments[0] = 0.03
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill_rgb
    rect.line.color.rgb = C_BORDER
    rect.line.width = Pt(1.0)

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + 0.14), Inches(y + 0.10), Inches(2.35), Inches(0.28))
    pill.adjustments[0] = 0.25
    pill.fill.solid()
    pill.fill.fore_color.rgb = badge_rgb
    pill.line.fill.background()
    tf_p = pill.text_frame
    tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
    p0 = tf_p.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    r0 = p0.add_run()
    r0.text = badge
    set_run_style(r0, size_pt=9.3, color=C_WHITE, bold=True)

    add_textbox(slide, x + 0.16, y + 0.43, w - 0.32, h - 0.48, code_text,
                size_pt=code_size, color=C_INK, font_name=FONT_MONO, line_spacing=1.22)


def add_styled_table(
    slide, x: float, y: float, w: float, h: float,
    headers: Sequence[str], rows: Sequence[Sequence[str]],
    col_widths: Optional[Sequence[float]] = None,
    right_align_cols: Sequence[int] = (), center_align_cols: Sequence[int] = (),
    bold_cols: Sequence[int] = (0,), font_size: float = 10.0, header_size: float = 10.0,
    highlight_rows: Sequence[int] = (),
) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths is not None:
        for idx, cw in enumerate(col_widths):
            tbl.columns[idx].width = Inches(cw)

    for c_idx, hdr in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_TBL_HDR
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if c_idx in right_align_cols else (PP_ALIGN.CENTER if c_idx in center_align_cols else PP_ALIGN.LEFT)
        r = p.add_run()
        r.text = hdr
        set_run_style(r, size_pt=header_size, color=C_WHITE, bold=True)

    for r_idx, row_vals in enumerate(rows):
        is_hi = r_idx in highlight_rows
        bg = C_BG_WARN if is_hi else (C_WHITE if r_idx % 2 == 0 else C_TBL_ALT)
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if c_idx in right_align_cols else (PP_ALIGN.CENTER if c_idx in center_align_cols else PP_ALIGN.LEFT)
            r = p.add_run()
            r.text = val
            set_run_style(r, size_pt=font_size, color=C_NAVY if (c_idx in bold_cols or is_hi) else C_BODY, bold=(c_idx in bold_cols or is_hi))


def build_deck() -> Path:
    stats = load_stats_lookup()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.500)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # 01. 제목과 화두 (Non-spoiler visual opening)
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    top_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    top_band.fill.solid()
    top_band.fill.fore_color.rgb = C_NAVY
    top_band.line.fill.background()

    stripe1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.82), Inches(1.35), Inches(0.10), Inches(3.25))
    stripe1.fill.solid()
    stripe1.fill.fore_color.rgb = C_TEAL
    stripe1.line.fill.background()

    add_textbox(s1, 1.15, 1.32, 11.2, 0.36, "한·미 정형 전자의무기록(EHR) 임상 언어모델 비교 검증 연구", size_pt=13.5, color=C_TEAL, bold=True)
    add_textbox(s1, 1.15, 1.80, 11.3, 1.55, "한국 임상 데이터를 학습한 BERT는\n실제 EHR 예측에서 어떤 성능을 보일까?", size_pt=34.0, color=C_NAVY, bold=True, line_spacing=1.22)
    add_textbox(s1, 1.15, 3.55, 10.8, 0.65, "연구 동기와 실험 설계를 먼저 확인한 뒤, 관찰된 결과와 사후 원인 탐색을 단계적으로 추적한다.", size_pt=14.0, color=C_BODY)

    # Visual 3-stage story flow at bottom
    story_boxes = [
        ("1부 · 실험 설계 (2–15장)", "두 코호트 · 사망/AKI 과제\n공통 22개 변수 · 5개 모델 · 3종 직렬화", C_BLUE, C_BG_BLUE),
        ("2부 · 주요 결과 (16–20장)", "통합 OOF Paired Bootstrap\n사망·AKI 비교 · 한·영 혼용 검정", C_TEAL, C_BG_TEAL),
        ("3부 · 원인 탐색과 가설 (21–28장)", "상관 → 변수 제거 → 결측률\n모델별 민감도·tag → 후속 검증 제안", C_PURPLE, C_BG_PURPLE),
    ]
    for idx, (st, sb, sc, sf) in enumerate(story_boxes):
        bx = 0.82 + idx * 4.02
        add_card(s1, bx, 4.75, 3.68, 1.72, st, sb.split("\n"), fill_rgb=sf, accent_rgb=sc, title_size=12.4, body_size=10.8)
        if idx < 2:
            arr = s1.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(bx + 3.74), Inches(5.48), Inches(0.22), Inches(0.24))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_MUTED
            arr.line.fill.background()

    # ------------------------------------------------------------------
    # 02. 연구 질문과 비교 축 (4 visual quadrant tiles, low text)
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header_and_footer(s2, "1. 연구 질문과 실험 설계", "정형 임상 기록을 텍스트로 변환해 네 가지 비교 축을 점검한다",
                          "성능 결과를 보기 전에 코호트 · 예측 과제 · 비교 모델 · 입력 표현의 네 축을 정의한다.",
                          "Suggestion.md · PROGRESS.md", 2)
    quads = [
        ("축 1 · 두 임상 코호트", C_BLUE, C_BG_BLUE, ["미국 성인 ICU: PhysioNet 2012", "한국 비심장 수술: SNUH VitalDB"]),
        ("축 2 · 두 예측 과제", C_TEAL, C_BG_TEAL, ["원내 사망 (In-hospital Mortality)", "급성신손상 (KDIGO AKI · 보완 과제)"]),
        ("축 3 · 다섯 임상 BERT 모델", C_PURPLE, C_BG_PURPLE, ["국내 이중언어 2종 (120.6M) vs 해외 동급 2종 (110M)", "대형 영문 EHR 참조 모델 1종 (GatorTron 345M)"]),
        ("축 4 · 세 계열 입력 표현", C_AMBER, C_BG_WARN, ["단순 직렬화(RAW) · 참고치 태그(LNH) [EN / KO-EN]", "자릿수 분리 직렬화 (GenHPF 비교 트랙)"]),
    ]
    for (qx, qy), (qt, qa, qf, qb) in zip([(0.58, 1.62), (6.76, 1.62), (0.58, 4.25), (6.76, 4.25)], quads):
        add_card(s2, qx, qy, 5.97, 2.38, qt, qb, fill_rgb=qf, accent_rgb=qa, title_size=14.0, body_size=12.0)

    # ------------------------------------------------------------------
    # 03. 데이터셋 1 — PhysioNet 2012 (Visual chart dominant!)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header_and_footer(s3, "1. 연구 질문과 실험 설계 — 코호트 1", "데이터셋 1 — PhysioNet 2012 (미국 성인 ICU)",
                          "미국 보스턴 BIDMC 중환자실 4개 분과 환자로, 사망(14.03%)과 AKI(13.56%) 모두 양성 사례가 충분하다.",
                          "kaggle_dataset/p12_mortality.csv · p12_aki.csv · DATASET_ANALYSIS.md", 3)
    s3.shapes.add_picture(str(FIG_DIR / "03_p12_visual.png"), Inches(0.58), Inches(1.50), width=Inches(12.15))
    add_banner(s3, 0.58, 6.08, 12.15, 0.80, "임상·측정 맥락",
               "중증 ICU 환자군이나 임상적 필요에 따라 검사를 선택 처방하는 환경이며, AKI는 초기 0–24h 기록만으로 24–48h 발생을 예측해 시간 누수를 차단함.",
               fill_rgb=C_BG_BLUE, accent_rgb=C_BLUE)

    # ------------------------------------------------------------------
    # 04. 데이터셋 2 — SNUH VitalDB (Visual chart dominant!)
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header_and_footer(s4, "1. 연구 질문과 실험 설계 — 코호트 2", "데이터셋 2 — SNUH VitalDB (한국 비심장 수술 코호트)",
                          "서울대병원 비심장 수술 코호트로 계획 수술 비중이 높고 수술 전 기본 혈액검사 패널이 시행된다.",
                          "kaggle_dataset/vitaldb_mortality.csv · vitaldb_aki.csv · DATASET_ANALYSIS.md", 4)
    s4.shapes.add_picture(str(FIG_DIR / "04_vitaldb_visual.png"), Inches(0.58), Inches(1.50), width=Inches(12.15))
    add_banner(s4, 0.58, 6.08, 12.15, 0.80, "미국 ICU와 차이",
               "환자 선별(계획 수술 포함)과 검사 프로토콜(수술 전 기본 패널)이 미국 ICU와 다르며, 수술 종료(dt ≤ opend) 컷오프와 subject_id 그룹 분할을 적용함.",
               fill_rgb=C_BG_TEAL, accent_rgb=C_TEAL)

    # ------------------------------------------------------------------
    # 05. 사망 과제에 AKI를 추가한 이유 (Visual chart dominant!)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header_and_footer(s5, "1. 연구 질문과 실험 설계 — 예측 과제 확장", "사망 과제를 유지하면서 AKI를 보완 과제로 추가한 이유",
                          "VitalDB 사망이 6,318건 중 52건(0.82%)뿐이어서, 더 많은 양성 사례(287건, 6.79%)를 확보할 수 있는 AKI를 추가했다.",
                          "DATASET_ANALYSIS.md · summary_report.md", 5)
    s5.shapes.add_picture(str(FIG_DIR / "05_why_aki_visual.png"), Inches(0.58), Inches(1.52), width=Inches(12.15))
    add_banner(s5, 0.58, 6.02, 12.15, 0.85, "해석 주의점",
               "희귀 양성률(0.82%)은 추정 불확실성(신뢰구간 폭)을 키우지만, 낮은 양성률 자체가 곧바로 낮은 AUROC를 당연하게 만든다고 단정하지 않음.",
               fill_rgb=C_BG_WARN, accent_rgb=C_AMBER)

    # ------------------------------------------------------------------
    # 06. 두 코호트에서 맞춘 공통 22개 변수 (Visual 5-column block map!)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header_and_footer(s6, "1. 연구 질문과 실험 설계 — 입력 변수 정합화", "두 코호트에서 맞춘 공통 22개 임상 변수",
                          "인구통계·신체계측 4개와 혈액·가스검사 18개의 항목 및 측정 단위를 1:1로 통일했다.",
                          "DATASET_ANALYSIS.md · CLINICAL_REFERENCE_RANGES.md", 6)
    s6.shapes.add_picture(str(FIG_DIR / "06_common_22_visual.png"), Inches(0.58), Inches(1.52), width=Inches(12.15))
    add_banner(s6, 0.58, 6.05, 12.15, 0.82, "공통 변수 범위",
               "각 코호트 고유 파형·중증도 점수는 제외하고 양쪽이 공통 보유한 22개 정형 항목만 동일 단위로 직렬화함 (전 모델 256 토큰 이내 수록 확인).",
               fill_rgb=C_BG_SOFT, accent_rgb=C_NAVY)

    # ------------------------------------------------------------------
    # 07. 국내 한·영 이중언어 모델 (Visual flow + UNK% chart!)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header_and_footer(s7, "1. 연구 질문과 실험 설계 — 비교 모델군 (1/4)", "국내 한·영 이중언어 모델 — bi-BioBERT와 bi-KM-BERT",
                          "이중언어 어휘 확장과 한·영 의학 적응 사전학습을 거친 120.6M 규모 모델 두 종을 검증한다.",
                          "silber2258/bi-BioBERT · silber2258/bi-KM-BERT · Bilingual DAPT/LAPT 논문", 7)
    s7.shapes.add_picture(str(FIG_DIR / "07_kr_models_visual.png"), Inches(0.58), Inches(1.52), width=Inches(12.15))
    add_banner(s7, 0.58, 6.04, 12.15, 0.82, "검증 포인트",
               "국내 의무기록의 한·영 혼용 표기를 [UNK] 토큰 손실(0.0%) 없이 처리하며, 본 실험에서 영문(EN)과 한·영 혼용(KO-EN) 양쪽을 필수 평가함.",
               fill_rgb=C_BG_BLUE, accent_rgb=C_BLUE)

    # ------------------------------------------------------------------
    # 08. 비슷한 규모의 해외 임상 모델 (Visual dual architecture card!)
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header_and_footer(s8, "1. 연구 질문과 실험 설계 — 비교 모델군 (2/4)", "비슷한 규모의 해외 임상 모델 — Bio_ClinicalBERT와 CORe",
                          "국내 모델(120.6M)과 체급이 비슷한 110M 해외 영문 임상 모델 두 종을 동급 비교군으로 두었다.",
                          "Alsentzer et al. (2019) ClinicalBERT · van Aken et al. (2021) CORe", 8)
    s8.shapes.add_picture(str(FIG_DIR / "08_us_110m_visual.png"), Inches(0.58), Inches(1.56), width=Inches(12.15))
    add_banner(s8, 0.58, 6.02, 12.15, 0.84, "동급 비교 이유",
               "대형 모델과 바로 비교하면 모델 크기와 언어·코퍼스 차이가 섞이므로, 먼저 110~120.6M 동급 규모 안에서 국내외 임상 BERT의 경쟁력을 검증함.",
               fill_rgb=C_BG_TEAL, accent_rgb=C_GREEN)

    # ------------------------------------------------------------------
    # 09. 대형 모델 — GatorTron (Visual scale bar + confounding diagram!)
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header_and_footer(s9, "1. 연구 질문과 실험 설계 — 비교 모델군 (3/4)", "대형 임상 모델 — GatorTron (345M)",
                          "대규모 실제 병원 EHR 코퍼스로 사전학습된 345M 참조 모델이며, 규모·코퍼스·어휘가 함께 달라진다.",
                          "Yang et al. (2022) GatorTron (UFNLP/gatortron-base)", 9)
    s9.shapes.add_picture(str(FIG_DIR / "09_gatortron_scale_visual.png"), Inches(0.58), Inches(1.52), width=Inches(12.15))
    add_banner(s9, 0.58, 6.04, 12.15, 0.82, "해석 한계 명시",
               "파라미터 수·사전학습 자료·토크나이저가 동시에 달라지므로, GatorTron 하나와의 비교만으로 모델 규모의 순수 효과를 분리해 단정할 수 없음.",
               fill_rgb=C_BG_WARN, accent_rgb=C_AMBER)

    # ------------------------------------------------------------------
    # 10. 실제 비교한 다섯 모델 (Visual scale chart + compact 5-row table)
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header_and_footer(s10, "1. 연구 질문과 실험 설계 — 비교 모델군 요약 (4/4)", "실제 비교한 다섯 임상 BERT 모델",
                          "실험에서 실제 학습·평가한 다섯 모델만 정리했으며, 모두 동일한 5-fold 분할과 max_length=256을 적용했다.",
                          "AGENTS.md · PROGRESS.md (사용하지 않은 XGBoost 등 미포함)", 10)
    s10.shapes.add_picture(str(FIG_DIR / "10_five_models_bar.png"), Inches(0.55), Inches(1.55), width=Inches(4.55))
    add_styled_table(
        s10, 5.25, 1.62, 7.48, 4.18,
        ["모델명", "구분·규모", "언어 및 사전학습 특성", "비교군 역할"],
        [
            ["bi-BioBERT", "국내 120.6M", "한·영 이중언어 · BioBERT 기반 적응 사전학습", "국내 이중언어 (EN·KO-EN)"],
            ["bi-KM-BERT", "국내 120.6M", "한·영 이중언어 · KM-BERT 기반 적응 사전학습", "국내 이중언어 (EN·KO-EN)"],
            ["Bio_ClinicalBERT", "해외 110M", "영문 · MIMIC-III 중환자실 임상 노트 학습", "동급 해외 표준 기준군"],
            ["CORe", "해외 110M", "영문 · 입원 노트 + 임상 결과(Outcome) 특화", "동급 해외 예후 특화군"],
            ["GatorTron-base", "해외 345M", "영문 · UF Health 실제 병원 EHR (>82B 단어)", "대형 EHR 참조 기준군"],
        ],
        col_widths=[1.55, 1.15, 2.88, 1.90],
        font_size=9.7, header_size=9.8,
    )
    add_banner(s10, 0.58, 6.08, 12.15, 0.78, "공통 학습 규격",
               "전 모델 동일 5-fold 분할 · max_length=256 · 5 epochs · 불균형 가중치(pos_weight) 적용 후 검증 fold 최적 AUROC 체크포인트의 OOF 로짓 수집.",
               fill_rgb=C_BG_SOFT, accent_rgb=C_TEAL)

    # ------------------------------------------------------------------
    # 11. 입력 표현 1 — 단순 텍스트 직렬화
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header_and_footer(s11, "1. 연구 질문과 실험 설계 — 입력 표현 (1/3)", "입력 표현 1 — 단순 텍스트 직렬화 (EN_RAW · KO_EN_RAW)",
                          "동일한 77세 남성 환자 기록에서 변수명·수치·단위를 이어 붙이며, 두 트랙은 표현 언어만 다르다.",
                          "kaggle_dataset/vitaldb_aki.csv 실제 동일 환자 기록", 11)
    add_code_card(s11, 0.58, 1.62, 12.15, 1.78, "영문 단순 직렬화 (EN_RAW)",
                  "DEMOGRAPHICS: 77yo male, Ht 160.2cm, Wt 67.5kg.\n"
                  "LABS: HCT 37.0 %, PLT 189 K/uL, BUN 10.0 mg/dL, Cr 0.82 mg/dL, Na 132 mEq/L, K 2.9 mEq/L, Gluc 210 mg/dL ...",
                  badge_rgb=C_BLUE, fill_rgb=C_BG_BLUE, code_size=11.3)
    add_code_card(s11, 0.58, 3.62, 12.15, 1.78, "한·영 혼용 단순 직렬화 (KO_EN_RAW)",
                  "환자정보: 77세 남환, 신장 160.2cm, 체중 67.5kg.\n"
                  "혈액검사: HCT 37.0 %, PLT 189 K/uL, BUN 10.0 mg/dL, Cr 0.82 mg/dL, Na 132 mEq/L, K 2.9 mEq/L, Gluc 210 mg/dL ...",
                  badge_rgb=C_PURPLE, fill_rgb=C_BG_PURPLE, code_size=11.3)
    add_banner(s11, 0.58, 5.72, 12.15, 1.05, "핵심 대조 포인트",
               "수치(37.0, 132, 210), 검사 약어(HCT, Cr, Na, Gluc), 측정 단위(%, mg/dL, mEq/L)는 100% 동일하며 인구통계·섹션의 표현 언어만 다름.",
               fill_rgb=C_BG_SOFT, accent_rgb=C_NAVY)

    # ------------------------------------------------------------------
    # 12. 입력 표현 2 — 참고치 tag
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_header_and_footer(s12, "1. 연구 질문과 실험 설계 — 입력 표현 (2/3)", "입력 표현 2 — 공적 참고치 기반 상태 tag (EN_LNH · KO_EN_LNH)",
                          "같은 환자의 수치 뒤에 공인 참고치 기준 낮음·정상·높음 tag를 붙여 임상적 경계 정보를 함께 제공한다.",
                          "Wallace et al. (EMNLP 2019) · Zhang et al. (2020) · CLINICAL_REFERENCE_RANGES.md", 12)
    add_code_card(s12, 0.58, 1.56, 12.15, 1.52, "영문 참고치 tag (EN_LNH)",
                  "DEMOGRAPHICS: 77yo male, Ht 160.2cm, Wt 67.5kg.  LABS: HCT 37.0 % [Low], PLT 189 K/uL [Normal],\n"
                  "BUN 10.0 mg/dL [Normal], Cr 0.82 mg/dL [Normal], Na 132 mEq/L [Low], K 2.9 mEq/L [Low], Gluc 210 mg/dL [High] ...",
                  badge_rgb=C_GREEN, fill_rgb=C_BG_TEAL, code_size=10.8)
    add_code_card(s12, 0.58, 3.24, 12.15, 1.52, "한·영 혼용 참고치 tag (KO_EN_LNH)",
                  "환자정보: 77세 남환, 신장 160.2cm, 체중 67.5kg.  혈액검사: HCT 37.0 % [낮음], PLT 189 K/uL [정상],\n"
                  "BUN 10.0 mg/dL [정상], Cr 0.82 mg/dL [정상], Na 132 mEq/L [낮음], K 2.9 mEq/L [낮음], Gluc 210 mg/dL [높음] ...",
                  badge_rgb=C_AMBER, fill_rgb=C_BG_WARN, code_size=10.8)
    add_card(s12, 0.58, 4.96, 7.25, 1.88, "설계 동기 (선행 문헌 근거 — 사전 우위 전제 아님)",
             [
                 "BERT류 임베딩이 숫자 서브워드만으로 스칼라 값의 크기·경계를 충분히 포착하지 못할 수 있다는 보고(Wallace et al., 2019; Zhang et al., 2020)",
                 "이는 실험의 설계 동기일 뿐, tag가 반드시 더 낫다고 미리 전제하지 않고 동일 분할에서 직접 검정함",
             ],
             fill_rgb=C_BG_SOFT, accent_rgb=C_TEAL, title_size=11.8, body_size=10.1)
    add_card(s12, 8.03, 4.96, 4.70, 1.88, "공적 성인 참고치 원전",
             [
                 "미국 P12: 미국내과학회(ABIM) 공식 기준",
                 "한국 VitalDB: 서울대병원 진단검사의학과 · 대한진단검사의학회(KSLM) · 질병관리청 기준",
             ],
             fill_rgb=C_BG_BLUE, accent_rgb=C_BLUE, title_size=11.8, body_size=10.1)

    # ------------------------------------------------------------------
    # 13. 입력 표현 3 — GenHPF (Visual token split chart + 3-way table!)
    # ------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    add_header_and_footer(s13, "1. 연구 질문과 실험 설계 — 입력 표현 (3/3)", "입력 표현 3 — GenHPF 직렬화 및 세 방식 비교",
                          "같은 환자 기록을 자릿수 분리·단위 생략 소문자 평문으로 바꾸는 별도 비교 트랙이다.",
                          "genhpf_dataset/vitaldb_aki.csv · Hur et al. (IEEE JBHI 2023)", 13)
    add_code_card(s13, 0.58, 1.54, 6.70, 1.85, "GenHPF 직렬화 (동일 77세 남성)",
                  "surgical icu record acute kidney injury age 7 7\n"
                  "sex male 1 height cm 1 6 0 . 2 weight kg 6 7 . 5\n"
                  "hct 3 7 plt 1 8 9 bun 1 0 cr 0 . 8 2 na 1 3 2\n"
                  "k 2 . 9 gluc 2 1 0 hco3 2 5 . 4 ph 7 . 4 ...",
                  badge_rgb=C_RED, fill_rgb=C_BG_SOFT, code_size=10.2)
    s13.shapes.add_picture(str(FIG_DIR / "13_serialization_tokens_visual.png"), Inches(7.45), Inches(1.50), width=Inches(5.28))
    add_styled_table(
        s13, 0.58, 3.60, 6.70, 1.98,
        ["방식", "동일 값(Na=132, Gluc=210) 표기", "단위 · 태그"],
        [
            ["RAW", "Na 132 mEq/L, Gluc 210 mg/dL", "단위 O · 태그 X"],
            ["LNH", "Na 132 mEq/L [Low], Gluc 210 mg/dL [High]", "단위 O · 태그 O"],
            ["GenHPF", "na 1 3 2 ... gluc 2 1 0", "단위 X · 자릿수 분리"],
        ],
        col_widths=[1.15, 3.65, 1.90], font_size=9.5, header_size=9.5,
    )
    add_banner(s13, 0.58, 5.95, 12.15, 0.90, "해석 범위 제한",
               "자릿수 공백 분리 · 임상 단위 생략 · 소문자 평문 구조가 동시에 달라지므로, 결과를 단일 요인이나 GenHPF 프레임워크 일반의 효과로 과도하게 해석하지 않음.",
               fill_rgb=C_BG_WARN, accent_rgb=C_AMBER)

    # ------------------------------------------------------------------
    # 14. 전체 실험 파이프라인 (7-stage diagram + Experiment Matrix Heatmap!)
    # ------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    add_header_and_footer(s14, "1. 연구 질문과 실험 설계 — 전체 파이프라인", "전체 실험 파이프라인과 실제 수행한 실험 범위",
                          "독립 테스트셋이 아닌 코호트 내부 5-fold OOF 검증이며, 실제 수행한 68개 본 실험 범위를 격자로 명시한다.",
                          "AGENTS.md · PROGRESS.md (필수 2×2 48실험 + GenHPF 20실험 = 68실험, 340 fold)", 14)
    stages = [
        ("1. 두 코호트", "미국 P12 ICU\n한국 VitalDB 수술", C_BLUE),
        ("2. 공통 변수", "인구통계 4개\n혈액·가스 18개", C_TEAL),
        ("3. 예측 과제", "원내 사망\nKDIGO AKI", C_NAVY),
        ("4. 직렬화", "RAW · LNH\n+ GenHPF", C_AMBER),
        ("5. 모델 5종", "국내 2 · 해외 2\n대형 1 (256토큰)", C_PURPLE),
        ("6. 5-Fold OOF", "코호트 내 CV\n통합 OOF 예측", C_GREEN),
        ("7. 평가·비교", "AUROC · AP\nPaired Bootstrap", C_RED),
    ]
    for idx, (st_t, st_b, st_c) in enumerate(stages):
        bx = 0.58 + idx * 1.755
        box = s14.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(1.52), Inches(1.58), Inches(1.18))
        box.adjustments[0] = 0.06
        box.fill.solid()
        box.fill.fore_color.rgb = C_BG_SOFT
        box.line.color.rgb = st_c
        box.line.width = Pt(1.4)
        hb = s14.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(bx), Inches(1.52), Inches(1.58), Inches(0.32))
        hb.fill.solid()
        hb.fill.fore_color.rgb = st_c
        hb.line.fill.background()
        add_textbox(s14, bx + 0.03, 1.54, 1.52, 0.28, st_t, size_pt=9.2, color=C_WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(s14, bx + 0.04, 1.90, 1.50, 0.72, st_b, size_pt=8.9, color=C_INK, align=PP_ALIGN.CENTER, line_spacing=1.18)
        if idx < 6:
            arr = s14.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(bx + 1.605), Inches(2.00), Inches(0.12), Inches(0.20))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_MUTED
            arr.line.fill.background()

    s14.shapes.add_picture(str(FIG_DIR / "14_experiment_matrix.png"), Inches(0.58), Inches(2.85), width=Inches(12.15))
    add_banner(s14, 0.58, 6.22, 12.15, 0.70, "검증 범위 명확화",
               "모든 조합을 채운 직교 실험이 아니라 필수 2×2(48개) · GenHPF 비교(20개)를 본 실험으로 수행했으며, 영문 모델의 KO-EN은 부록 탐색 실험으로 분리함.",
               fill_rgb=C_BG_BLUE, accent_rgb=C_BLUE, text_size=10.0)

    # ------------------------------------------------------------------
    # 15. 평가 지표와 비교 기준 (Visual PR baseline curve + comparison diagram!)
    # ------------------------------------------------------------------
    s15 = prs.slides.add_slide(blank)
    add_header_and_footer(s15, "1. 연구 질문과 실험 설계 — 평가 설계", "평가 지표(AUROC · AP)와 비교 기준",
                          "AP는 각 과제의 양성률 기준선과 함께 읽어야 하며, 동일 환자 내 검정과 코호트 간 기술 비교를 구분한다.",
                          "summary_report.md", 15)
    s15.shapes.add_picture(str(FIG_DIR / "15_metrics_comparison_visual.png"), Inches(0.58), Inches(1.52), width=Inches(12.15))
    add_banner(s15, 0.58, 6.06, 12.15, 0.80, "핵심 원칙",
               "동일 과제 안에서는 모델을 바꿀 때 입력을 고정하고 입력을 바꿀 때 모델을 고정해 검정하며, 코호트 간 차이는 독립 환자군 사이의 기술적 비교로만 해석함.",
               fill_rgb=C_BG_SOFT, accent_rgb=C_NAVY)

    # ------------------------------------------------------------------
    # 16. 통계 비교 방법 — paired bootstrap & Holm–Bonferroni (Visual diagram!)
    # ------------------------------------------------------------------
    s16 = prs.slides.add_slide(blank)
    add_header_and_footer(s16, "2. 주요 예측 결과 — 통계 비교 방법", "통계 비교 방법 — Paired Bootstrap(2,000회)과 Holm–Bonferroni",
                          "다섯 fold의 boxplot(기술적 분포)과 통합 OOF 기반 paired bootstrap 검정 단위(◇ · 브라켓)를 명확히 구분한다.",
                          "notebooks/paired_bootstrap_oof.ipynb · plot_paired_bootstrap_annotations.py", 16)
    s16.shapes.add_picture(str(FIG_DIR / "16_bootstrap_holm_visual.png"), Inches(0.58), Inches(1.52), width=Inches(12.15))
    add_banner(s16, 0.58, 6.02, 12.15, 0.84, "표시 원칙",
               "그래프에는 핵심 비교만 간결히 표시하고, 대표 OOF 점추정치 차이(Δ) · 95% 신뢰구간 · Holm 보정 p값을 결과 슬라이드 하단 보조 표로 함께 제시함.",
               fill_rgb=C_BG_TEAL, accent_rgb=C_TEAL)

    def ap_row(ds: str, track: str, label: str, ko_only: bool = False) -> List[str]:
        models = ["bi_biobert", "bi_km_bert", "bio_clinicalbert", "core_outcome", "gatortron_base"]
        out = [label]
        for m in models:
            if ko_only and m not in ("bi_biobert", "bi_km_bert"):
                out.append("—")
            else:
                v = stats[(ds, m, track)]["ap"]
                out.append(f"{v:.3f}" if v >= 0.05 else f"{v:.4f}")
        return out

    # ------------------------------------------------------------------
    # 17. 사망 예측 결과 (Identical layout to Slide 18 + AP table + Key Delta CI table!)
    # ------------------------------------------------------------------
    s17 = prs.slides.add_slide(blank)
    add_header_and_footer(s17, "2. 주요 예측 결과 — 과제 1 (원내 사망)", "사망 예측 결과 — 코호트별 5-Fold 분포와 통합 OOF 비교",
                          "P12 사망에서는 GatorTron이 유의하게 앞섰고, 양성 52건(0.82%)인 VitalDB 사망은 큰 불확실성이 관찰됐다.",
                          "single_model_ci.csv · axis1_model_comparison.csv · axis2_track_comparison.csv", 17)
    s17.shapes.add_picture(str(FIG_DIR / "17_mortality_5model_3track_oof.png"), Inches(0.55), Inches(1.43), width=Inches(12.23))
    add_styled_table(
        s17, 0.58, 5.56, 6.82, 1.40,
        ["통합 OOF AP (기저 양성률)", "bi-Bio", "bi-KM", "Bio_Clin", "CORe", "GatorTron"],
        [
            ap_row("p12_mortality", "EN_RAW", "P12 EN_RAW (14.03%)"),
            ap_row("p12_mortality", "EN_LNH", "P12 EN_LNH (14.03%)"),
            ap_row("vitaldb_mortality", "EN_LNH", "VitalDB EN_LNH (0.82%)"),
            ap_row("vitaldb_mortality", "KO_EN_LNH", "VitalDB KO_EN_LNH", ko_only=True),
        ],
        col_widths=[2.12, 0.94, 0.94, 0.94, 0.94, 0.94], right_align_cols=(1, 2, 3, 4, 5), font_size=8.4, header_size=8.4,
    )
    add_styled_table(
        s17, 7.52, 5.56, 5.21, 1.40,
        ["핵심 통합 OOF 비교 (사망)", "ΔAUROC [95% CI]", "Holm p"],
        [
            ["P12 EN_RAW: GatorTron − CORe", "+0.043 [+0.031, +0.055]", "0.004**"],
            ["P12 EN_LNH: GatorTron − bi-BioBERT", "+0.022 [+0.014, +0.030]", "0.004**"],
            ["P12 EN_RAW: bi-BioBERT − CORe", "+0.032 [+0.021, +0.043]", "0.004**"],
            ["VitalDB EN_LNH: bi-KM − Bio_Clin", "+0.122 [-0.005, +0.238]", "0.240 (넓은 CI)"],
        ],
        col_widths=[2.45, 1.76, 1.00], right_align_cols=(1, 2), font_size=8.2, header_size=8.4,
    )

    # ------------------------------------------------------------------
    # 18. AKI 예측 결과 (100% Identical visual layout to Slide 17!)
    # ------------------------------------------------------------------
    s18 = prs.slides.add_slide(blank)
    add_header_and_footer(s18, "2. 주요 예측 결과 — 과제 2 (급성신손상 · KDIGO AKI)", "AKI 예측 결과 — 사망 슬라이드와 동일한 시각 규격 비교",
                          "사망에서 보인 코호트 순서가 반복되지 않았으며, 영문 트랙 9/10 조합에서 VitalDB 점추정치가 더 높게 관찰됐다.",
                          "single_model_ci.csv · axis1_model_comparison.csv · axis2_track_comparison.csv", 18)
    s18.shapes.add_picture(str(FIG_DIR / "18_aki_5model_3track_oof.png"), Inches(0.55), Inches(1.43), width=Inches(12.23))
    add_styled_table(
        s18, 0.58, 5.56, 6.82, 1.40,
        ["통합 OOF AP (기저 양성률)", "bi-Bio", "bi-KM", "Bio_Clin", "CORe", "GatorTron"],
        [
            ap_row("p12_aki", "EN_RAW", "P12 EN_RAW (13.56%)"),
            ap_row("p12_aki", "EN_LNH", "P12 EN_LNH (13.56%)"),
            ap_row("vitaldb_aki", "EN_LNH", "VitalDB EN_LNH (6.79%)"),
            ap_row("vitaldb_aki", "KO_EN_LNH", "VitalDB KO_EN_LNH", ko_only=True),
        ],
        col_widths=[2.12, 0.94, 0.94, 0.94, 0.94, 0.94], right_align_cols=(1, 2, 3, 4, 5), font_size=8.4, header_size=8.4,
    )
    add_styled_table(
        s18, 7.52, 5.56, 5.21, 1.40,
        ["핵심 통합 OOF 비교 (AKI)", "ΔAUROC [95% CI]", "Holm p"],
        [
            ["P12 EN_LNH: GatorTron − bi-KM-BERT", "+0.019 [+0.011, +0.027]", "0.004**"],
            ["P12 EN_LNH: bi-BioBERT − Bio_Clin", "+0.010 [+0.004, +0.016]", "0.024*"],
            ["VitalDB EN_LNH: GatorTron − Bio_Clin", "+0.042 [+0.018, +0.066]", "0.004**"],
            ["VitalDB EN_RAW: bi-BioBERT − CORe", "+0.052 [+0.019, +0.083]", "0.009**"],
        ],
        col_widths=[2.45, 1.76, 1.00], right_align_cols=(1, 2), font_size=8.2, header_size=8.4,
    )

    # ------------------------------------------------------------------
    # 19. [NEW!] VitalDB 국내 2개 모델의 영문 vs 한·영 혼용 통계 비교
    # ------------------------------------------------------------------
    s19 = prs.slides.add_slide(blank)
    add_header_and_footer(s19, "2. 주요 예측 결과 — 국내 이중언어 모델의 언어 전환 검증", "VitalDB에서 국내 두 모델의 영문(EN) vs 한·영 혼용(KO-EN) 비교",
                          "VitalDB AKI와 사망 모두 통합 OOF AUROC에서 영문과 한·영 혼용 사이의 유의한 차이를 검출하지 못했다.",
                          "axis2_track_comparison.csv (lang_en_vs_koen · bilingual_models Holm 보정 비교군)", 19)
    s19.shapes.add_picture(str(FIG_DIR / "19_vitaldb_kr_en_vs_koen.png"), Inches(0.55), Inches(1.44), width=Inches(12.23))
    add_styled_table(
        s19, 0.58, 5.62, 7.45, 1.32,
        ["VitalDB AKI 언어 비교 (KO-EN − EN)", "EN OOF", "KO-EN OOF", "ΔAUROC [95% CI]", "AUROC Holm p", "AP Holm p"],
        [
            ["bi-BioBERT · RAW", "0.7931", "0.7959", "+0.0027 [-0.0212, +0.0255]", "0.945 (비유의)", "0.867 (비유의)"],
            ["bi-BioBERT · LNH", "0.7783", "0.7912", "+0.0129 [-0.0046, +0.0322]", "0.612 (비유의)", "0.345 (비유의)"],
            ["bi-KM-BERT · RAW", "0.7830", "0.7776", "-0.0054 [-0.0192, +0.0081]", "0.945 (비유의)", "0.345 (비유의)"],
            ["bi-KM-BERT · LNH", "0.7849", "0.7945", "+0.0097 [-0.0100, +0.0272]", "0.945 (비유의)", "0.252 (비유의)"],
        ],
        col_widths=[1.95, 0.80, 0.85, 1.85, 1.00, 1.00], right_align_cols=(1, 2, 3, 4, 5), font_size=8.1, header_size=8.2,
    )
    add_card(
        s19, 8.18, 5.62, 4.55, 1.32, "통계적 해석 주의 (비유의 ≠ 동등성 입증)",
        [
            "AKI 4쌍 모두 AUROC·AP에서 보정 후 비유의(0/4) → '손실이 없다'가 아니라 '현재 비교에서 유의한 차이를 검출하지 못했다'고 해석",
            "사망(52건)도 AUROC 0/4 비유의(AP는 bi-KM LNH 1쌍만 p=0.016)",
        ],
        fill_rgb=C_BG_PURPLE, accent_rgb=C_PURPLE, title_size=9.8, body_size=8.4,
    )

    # ------------------------------------------------------------------
    # 20. 사망과 AKI의 대비 (Slope visual + bridge question!)
    # ------------------------------------------------------------------
    s20 = prs.slides.add_slide(blank)
    add_header_and_footer(s20, "2. 주요 예측 결과 — 두 과제 종합 대비", "사망과 AKI의 대비 — 코호트 간 점추정치 순서가 뒤바뀌었다",
                          "사망에서는 P12가 높았으나 AKI에서는 VitalDB가 더 높은 방향이 자주 관찰됐다 (독립 환자군 간 기술적 대비).",
                          "single_model_ci.csv · summary_report.md", 20)
    s20.shapes.add_picture(str(FIG_DIR / "20_mortality_vs_aki_slope.png"), Inches(0.58), Inches(1.48), width=Inches(12.15))
    add_banner(s20, 0.58, 5.95, 12.15, 0.94, "다음 핵심 질문",
               "참고치 tag 효과 역시 모델·과제·지표별로 달랐으며 일관된 우위는 아니었다. 그렇다면 공통 22개 변수를 썼는데도 '왜 AKI에서는 VitalDB의 성능이 더 높았을까?'",
               fill_rgb=C_BG_WARN, accent_rgb=C_AMBER, text_size=10.6)

    # ------------------------------------------------------------------
    # 21. 추가 분석의 질문 — 왜 VitalDB에서 AKI 예측이 더 높았을까? (Visual roadmap!)
    # ------------------------------------------------------------------
    s21 = prs.slides.add_slide(blank)
    add_header_and_footer(s21, "3. 추가 분석의 스토리 — 탐색 프레임워크", "추가 분석의 질문 — 왜 VitalDB에서 AKI 예측이 더 높았을까?",
                          "원인을 확정하는 인과 증명이 아니라, 가능한 설명 후보를 단계적으로 좁혀 가는 사후 탐색(Post-hoc Exploration)이다.",
                          "Suggestion.md (관찰된 결과 · 가능한 설명 · 다음에 검증할 가설의 구분)", 21)
    # 3-tier evidence classification + 4-step visual pipeline
    tiers = [
        ("구분 1 · 관찰된 결과", "사망은 P12 점추정치가 높았고,\nAKI는 VitalDB가 높은 방향(9/10)이 관찰됨", C_BLUE, C_BG_BLUE),
        ("구분 2 · 가능한 설명 탐색", "단변량 상관 · 변수 제거 · 결측률 · 모델 민감도로\n데이터 및 입력 활용 패턴을 사후 점검", C_TEAL, C_BG_TEAL),
        ("구분 3 · 다음에 검증할 가설", "통제 실험(규모 분리 · 결측 모사 · 외부 검증)으로\n직접 확인해야 할 후속 연구 과제", C_PURPLE, C_BG_PURPLE),
    ]
    for i, (tt, tb, tc, tf) in enumerate(tiers):
        add_card(s21, 0.58 + i * 4.12, 1.62, 3.90, 1.75, tt, tb.split("\n"), fill_rgb=tf, accent_rgb=tc, title_size=12.6, body_size=10.6)

    chain21 = [
        ("Step 1 (22장)\n단변량 상관 분석", "개별 피처–AKI 상관은\nρ ≈ ±0.3 전후로 제한적", C_NAVY),
        ("Step 2 (23장)\n단일 변수 제거", "혈액검사 피처 생략 시\n모델 ΔAP 크게 하락", C_RED),
        ("Step 3 (24장)\n코호트 결측률 비교", "VitalDB에서 혈액검사\n완전 관측률 훨씬 높음", C_GREEN),
        ("Step 4 (25–26장)\n모델 민감도 & Tag", "키·몸무게 민감도 차이\n및 참고치 tag 보완 점검", C_AMBER),
    ]
    for i, (ct, cb, cc) in enumerate(chain21):
        bx = 0.58 + i * 3.10
        box = s21.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(3.82), Inches(2.82), Inches(2.65))
        box.adjustments[0] = 0.05
        box.fill.solid()
        box.fill.fore_color.rgb = C_BG_SOFT
        box.line.color.rgb = cc
        box.line.width = Pt(1.6)
        hb = s21.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(bx), Inches(3.82), Inches(2.82), Inches(0.68))
        hb.fill.solid()
        hb.fill.fore_color.rgb = cc
        hb.line.fill.background()
        add_textbox(s21, bx + 0.08, 3.88, 2.66, 0.56, ct, size_pt=10.5, color=C_WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(s21, bx + 0.12, 4.78, 2.58, 1.35, cb, size_pt=11.0, color=C_INK, bold=True, align=PP_ALIGN.CENTER, line_spacing=1.35)
        if i < 3:
            arr = s21.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(bx + 2.86), Inches(5.02), Inches(0.20), Inches(0.26))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_MUTED
            arr.line.fill.background()

    # ------------------------------------------------------------------
    # 22. 개별 지표와 AKI 라벨의 상관은 제한적이었다 (Spearman dot plot!)
    # ------------------------------------------------------------------
    s22 = prs.slides.add_slide(blank)
    add_header_and_footer(s22, "3. 추가 분석의 스토리 — Step 1 (단변량 상관)", "개별 지표와 AKI 라벨의 단변량 상관은 제한적이었다",
                          "피처별 Spearman 상관은 대체로 ρ ≈ ±0.3 안팎이어서 단일 피처 상관만으로 성능 차이를 설명하기 어렵다.",
                          "kaggle_dataset/p12_aki.csv · vitaldb_aki.csv (관측치 기준 Spearman ρ)", 22)
    s22.shapes.add_picture(str(FIG_DIR / "22_aki_spearman_dotplot.png"), Inches(0.58), Inches(1.46), width=Inches(12.15))
    add_banner(s22, 0.58, 6.02, 12.15, 0.86, "해석 및 다음 질문",
               "단변량 상관이 약하다고 예측에 무용한 피처라고 결론 내릴 수 없다(다변량 기여·인과와 다름). 그렇다면 모델은 여러 입력 중 어떤 정보를 활용하고 있을까?",
               fill_rgb=C_BG_BLUE, accent_rgb=C_BLUE, text_size=10.2)

    # ------------------------------------------------------------------
    # 23. 변수 제거에서는 혈액검사 피처를 뺐을 때 성능이 크게 떨어졌다 (5-model Heatmap!)
    # ------------------------------------------------------------------
    s23 = prs.slides.add_slide(blank)
    add_header_and_footer(s23, "3. 추가 분석의 스토리 — Step 2 (단일 변수 제거)", "변수 제거에서는 혈액검사 피처를 뺐을 때 성능이 크게 떨어졌다",
                          "단일 피처 상관이 크지 않아도, 혈액검사 피처들을 생략하면 다섯 모델 모두에서 뚜렷한 ΔAP 하락이 나타났다.",
                          "results/<model_key>/feature_ablation/vitaldb_aki__EN_LNH/summary_folds_0-1-2-3-4_all22.csv", 23)
    s23.shapes.add_picture(str(FIG_DIR / "23_ablation_delta_ap_heatmap.png"), Inches(0.58), Inches(1.45), width=Inches(12.15))
    add_banner(s23, 0.58, 6.04, 12.15, 0.84, "해석 경계",
               "여러 혈액검사가 함께 예측에 기여함을 시사하나, 학습 완료 모델의 입력을 바꾼 결과이므로 정보 손실과 익숙한 입력 형식 변화 영향이 함께 포함될 수 있음.",
               fill_rgb=C_BG_WARN, accent_rgb=C_RED, text_size=10.1)

    # ------------------------------------------------------------------
    # 24. VitalDB에서는 혈액검사 정보가 더 자주 관측됐다 (Missingness Dumbbell + 4.9% vs 55.9%)
    # ------------------------------------------------------------------
    s24 = prs.slides.add_slide(blank)
    add_header_and_footer(s24, "3. 추가 분석의 스토리 — Step 3 (결측률과 완전 관측 비율)", "VitalDB에서는 혈액검사 정보가 더 자주 관측됐다",
                          "22개 변수가 모두 기록된 비율은 P12 AKI 4.9% 대비 VitalDB AKI 55.9%로, 혈액검사 관측 밀도가 훨씬 높다.",
                          "kaggle_dataset/p12_aki.csv · vitaldb_aki.csv · docs/missingness_20261207/", 24)
    s24.shapes.add_picture(str(FIG_DIR / "24_aki_missingness_dumbbell.png"), Inches(0.58), Inches(1.46), width=Inches(12.15))
    add_banner(s24, 0.58, 6.04, 12.15, 0.84, "가능한 설명과 한계",
               "혈액검사 정보가 VitalDB에서 더 완전하게 기록된 점은 AKI 성능 차이에 대한 가능한 설명과 일치함 (단, 코호트·환자 구성·측정 시점도 함께 달라 인과로 확정하진 않음).",
               fill_rgb=C_BG_TEAL, accent_rgb=C_GREEN, text_size=10.0)

    # ------------------------------------------------------------------
    # 25. 상관이 작아도 모델에 기여할 수 있고, 모델별 민감도도 달랐다
    # ------------------------------------------------------------------
    s25 = prs.slides.add_slide(blank)
    add_header_and_footer(s25, "3. 추가 분석의 스토리 — Step 4a (모델별 피처 누락 민감도)", "상관이 작아도 모델에 기여할 수 있고, 모델별 민감도도 달랐다",
                          "키·몸무게는 단변량 상관이 작아도 제거 시 110–120M 모델에서 하락이 컸고, GatorTron은 상대적으로 덜 민감했다.",
                          "results/<model_key>/feature_ablation/vitaldb_aki__EN_LNH/summary_folds_0-1-2-3-4_all22.csv", 25)
    s25.shapes.add_picture(str(FIG_DIR / "25_ht_wt_model_sensitivity.png"), Inches(0.58), Inches(1.48), width=Inches(12.15))
    add_banner(s25, 0.58, 6.02, 12.15, 0.86, "후속 가설 연결",
               "GatorTron 하나의 결과만으로 규모가 원인이라 입증할 수는 없으나, '국내 모델의 규모를 키워 성능과 입력 누락 강건성을 직접 비교할 가치가 있다'는 가설로 연결됨.",
               fill_rgb=C_BG_PURPLE, accent_rgb=C_PURPLE, text_size=10.1)

    # ------------------------------------------------------------------
    # 26. 혈액검사와 참고치 tag — 개선 가능성을 추가로 점검하다 (Forest plot!)
    # ------------------------------------------------------------------
    s26 = prs.slides.add_slide(blank)
    add_header_and_footer(s26, "3. 추가 분석의 스토리 — Step 4b (참고치 tag 효과 점검)", "혈액검사와 참고치 tag — 개선 가능성을 추가로 점검하다",
                          "혈액검사 수치에 낮음·정상·높음 tag를 붙인 EN_LNH와 EN_RAW를 동일 조건에서 비교한 통합 OOF 차이 분포다.",
                          "axis2_track_comparison.csv (tag_raw_vs_lnh · Holm 보정 p값)", 26)
    s26.shapes.add_picture(str(FIG_DIR / "26_lnh_vs_raw_forest.png"), Inches(0.55), Inches(1.44), width=Inches(12.20))
    add_banner(s26, 0.58, 6.08, 12.15, 0.80, "조건부 개선 요약",
               "VitalDB AKI의 GatorTron·CORe나 P12 AKI의 bi-BioBERT 등 일부 조합에서 개선이 관찰되나 일관된 우위는 아니므로, 불균형 클래스 보조 표현 후보로 제시함.",
               fill_rgb=C_BG_WARN, accent_rgb=C_AMBER, text_size=10.1)

    # ------------------------------------------------------------------
    # 27. 추가 분석을 하나의 근거 사슬로 묶기 (Full visual chain diagram!)
    # ------------------------------------------------------------------
    s27 = prs.slides.add_slide(blank)
    add_header_and_footer(s27, "3. 추가 분석의 스토리 — 종합 연결", "추가 분석을 하나의 근거 사슬로 묶기",
                          "주된 설명 후보 사슬과 세 가지 보조 관찰 가지를 구분해 지금까지의 탐색 결과를 한 장으로 연결한다.",
                          "Suggestion.md 종합 근거 사슬", 27)
    main_nodes = [
        ("1. 출발 관찰", "VitalDB AKI 예측\n점추정치가 높게 관찰됨", C_BLUE, C_BG_BLUE),
        ("2. 단변량 상관", "단일 피처 상관(ρ≈±0.3)\n만으로는 설명 어려움", C_NAVY, C_BG_SOFT),
        ("3. 변수 제거", "혈액검사 피처 제거 시\n모델 ΔAP 크게 저하", C_RED, C_BG_WARN),
        ("4. 관측률 비교", "VitalDB에서 혈액검사\n관측률이 훨씬 높음(55.9%)", C_GREEN, C_BG_TEAL),
        ("5. 핵심 설명 후보", "입력 정보의 다변량 활용과\n누락 대응이 중요 후보", C_TEAL, C_BG_BLUE),
    ]
    for i, (nt, nb, nc, nf) in enumerate(main_nodes):
        bx = 0.58 + i * 2.46
        box = s27.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(1.68), Inches(2.26), Inches(2.18))
        box.adjustments[0] = 0.06
        box.fill.solid()
        box.fill.fore_color.rgb = nf
        box.line.color.rgb = nc
        box.line.width = Pt(1.6)
        hb = s27.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(bx), Inches(1.68), Inches(2.26), Inches(0.46))
        hb.fill.solid()
        hb.fill.fore_color.rgb = nc
        hb.line.fill.background()
        add_textbox(s27, bx + 0.06, 1.73, 2.14, 0.36, nt, size_pt=10.2, color=C_WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(s27, bx + 0.08, 2.38, 2.10, 1.25, nb, size_pt=10.3, color=C_INK, bold=True, align=PP_ALIGN.CENTER, line_spacing=1.32)
        if i < 4:
            arr = s27.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(bx + 2.29), Inches(2.65), Inches(0.14), Inches(0.24))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_MUTED
            arr.line.fill.background()

    branches = [
        ("보조 관찰 1 · 모델별 민감도", ["키·몸무게처럼 단변량 상관이 낮은 피처도 제거 민감도가 모델별로 다르게 나타남"], C_PURPLE, C_BG_PURPLE),
        ("보조 관찰 2 · 대형 모델 패턴", ["345M GatorTron은 키·몸무게 제거에 상대적으로 덜 민감해 규모 효과 검증 동기를 제공함"], C_BLUE, C_BG_BLUE),
        ("보조 관찰 3 · 참고치 tag", ["일부 모델·과제에서 보완 가능성을 보였으나 모든 조건의 일관된 해법으로 확인되지는 않음"], C_AMBER, C_BG_WARN),
    ]
    for i, (bt, bb, bc, bf) in enumerate(branches):
        add_card(s27, 0.58 + i * 4.12, 4.30, 3.90, 2.42, bt, bb, fill_rgb=bf, accent_rgb=bc, title_size=12.0, body_size=10.5)

    # ------------------------------------------------------------------
    # 28. 결론과 다음 검증 (Central conclusion + 4 visual experiment cards!)
    # ------------------------------------------------------------------
    s28 = prs.slides.add_slide(blank)
    add_header_and_footer(s28, "3. 결론과 후속 검증 로드맵", "결론과 다음 검증 — 국내 임상 모델의 규모 확장 및 통제 검증 제안",
                          "스케일 효과를 이미 입증했다는 뜻이 아니라, GatorTron 결과에서 도출한 우선 검증 가설로 네 가지 실험을 제안한다.",
                          "Suggestion.md 결론 및 후속 연구 제안", 28)
    add_banner(s28, 0.58, 1.56, 12.15, 0.96, "중심 후속 가설",
               "국내 임상 모델은 동급·혼용 조건에서 경쟁력을 보였으나 대형 모델과의 격차가 존재했다. 따라서 국내 임상 모델의 성능을 보완하기 위해 '국내 모델의 규모를 키우는 방향'을 우선 검증할 가치가 있다.",
               fill_rgb=C_BG_PURPLE, accent_rgb=C_PURPLE, text_size=11.0)

    next4 = [
        ("검증 1 · 국내 모델 규모(Scale) 분리 비교", C_PURPLE, C_BG_PURPLE,
         ["학습 코퍼스 · 토크나이저 · 실험 조건을 고정한 채 국내 임상 모델의 파라미터 규모만 달리해 평균 성능과 필드 누락 강건성을 직접 검증"]),
        ("검증 2 · 결측 패턴 통제 · 모사 실험", C_BLUE, C_BG_BLUE,
         ["동일 코호트 안에서 결측 패턴을 인위적으로 통제·모사하거나 훈련 중 필드 생략을 적용해 혈액검사 관측률의 순수 영향을 분리"]),
        ("검증 3 · 참고치 tag · 불균형 유용성 검증", C_AMBER, C_BG_WARN,
         ["동일 모델 · 코호트 · 분할에서 RAW와 LNH 및 직렬화 구성요소를 분리 비교해 저양성률 불균형 클래스에서의 실질적 유용성 재검증"]),
        ("검증 4 · 다기관 외부 코호트 일반화 검증", C_TEAL, C_BG_TEAL,
         ["코호트 내부 5-fold OOF를 넘어 독립된 타 병원 외부 코호트에서 교차 적용 성능과 확률 보정(calibration)을 검증"]),
    ]
    for (nx, ny), (nt, nc, nf, nb) in zip([(0.58, 2.74), (6.76, 2.74), (0.58, 4.86), (6.76, 4.86)], next4):
        add_card(s28, nx, ny, 5.97, 1.94, nt, nb, fill_rgb=nf, accent_rgb=nc, title_size=12.4, body_size=10.5)

    # ------------------------------------------------------------------
    # 부록 A1–A4 (Slides 29–32: Detailed Reference Visuals & Tables)
    # ------------------------------------------------------------------
    # Slide 29: Appendix A1 — Original AKI feature missingness bar chart + mortality/AKI comparison
    s29 = prs.slides.add_slide(blank)
    add_header_and_footer(s29, "부록 A1 · 세부 분석 그림 (24장 연계)", "AKI 기준 피처별 결측률 원본 상세 그림 및 코호트 전체 결측률",
                          "사망과 AKI 두 과제에서의 전체 22개 변수 및 혈액검사 18개 결측률을 함께 대조한다.",
                          "docs/missingness_20261207/bar_plots/03_aki_by_feature.png", 29)
    s29.shapes.add_picture(str(FIG_DIR / "17_03_aki_by_feature.png"), Inches(0.58), Inches(1.56), width=Inches(7.45))
    add_styled_table(
        s29, 8.22, 1.62, 4.51, 2.30,
        ["구분", "P12 사망", "VitalDB 사망", "P12 AKI", "VitalDB AKI"],
        [
            ["22개 전체 결측", "21.6%", "16.6%", "23.3%", "9.8%"],
            ["혈액 18개 결측", "23.3%", "20.3%", "25.5%", "12.0%"],
            ["22개 완전 관측", "8.1%", "39.4%", "4.9%", "55.9%"],
        ],
        col_widths=[1.31, 0.80, 0.85, 0.75, 0.80], right_align_cols=(1, 2, 3, 4), font_size=8.8, header_size=8.6,
    )
    add_card(s29, 8.22, 4.15, 4.51, 2.60, "참고 해석",
             ["사망 과제에서도 VitalDB 결측률이 더 낮지만 예측 성능은 P12가 높았으므로, 전체 결측률 숫자 하나만으로 코호트 간 차이를 단정하지 않음."],
             fill_rgb=C_BG_SOFT, accent_rgb=C_BLUE, title_size=11.5, body_size=9.8)

    # Slide 30: Appendix A2 — Full 4-dataset correlation plot (Pearson & Spearman markers)
    s30 = prs.slides.add_slide(blank)
    add_header_and_footer(s30, "부록 A2 · 세부 분석 그림 (22장 연계)", "4개 데이터셋 전체 22개 피처–라벨 상관 상세 그림",
                          "각 피처가 관측된 사례(pairwise complete)에서 계산한 Pearson 막대와 Spearman 마커 원본이다.",
                          "figure/eda/feature_label_correlation_bar.jpg", 30)
    s30.shapes.add_picture(str(FIG_DIR / "18_feature_label_correlation_bar.jpg"), Inches(0.58), Inches(1.52), height=Inches(5.32))
    add_card(s30, 8.30, 1.62, 4.43, 5.15, "계산 대상 및 주의점",
             [
                 "계산 대상: 각 변수가 실제 측정된 pairwise complete 관측치",
                 "검사 시행 자체가 중증도에 따라 선택되므로(MNAR), 관측 사례 내 단변량 상관은 전체 모집단 인과 효과와 다름",
                 "표본 수(4,224~8,000)가 커서 작은 상관계수도 p < 0.001이 되므로 효과 크기(|ρ|, |r|) 중심으로 해석함",
             ],
             fill_rgb=C_BG_SOFT, accent_rgb=C_TEAL, title_size=12.0, body_size=10.1)

    # Slide 31: Appendix A3 — GatorTron ablation detail figure
    s31 = prs.slides.add_slide(blank)
    add_header_and_footer(s31, "부록 A3 · 세부 분석 그림 (23·25장 연계)", "GatorTron 단일 변수 제거 상세 그림 (VitalDB AKI · EN_LNH)",
                          "총빌리루빈(TBil) 제거 시 AP가 약 0.384에서 0.144로 급락하는 반면 키·체중 생략 변화는 작다.",
                          "figures/20_gatortron_ablation.png · notebooks/변수별_제거_검증.ipynb", 31)
    s31.shapes.add_picture(str(FIG_DIR / "20_gatortron_ablation.png"), Inches(0.58), Inches(1.56), width=Inches(7.30))
    add_card(s31, 8.08, 1.62, 4.65, 5.15, "Ablation 상세 해석",
             [
                 "ΔAP = 원래 모델 OOF AP − 특정 피처 문구를 생략한 입력의 OOF AP",
                 "재학습 없이 추론 입력만 바꾼 실험이므로 ① 해당 변수의 임상 정보 가치와 ② 고정 문장 포맷 교란 민감도가 함께 포함됨",
                 "따라서 이 수치만으로 코호트 간 격차의 변수별 인과 기여율(%)을 산출하지 않음",
             ],
             fill_rgb=C_BG_WARN, accent_rgb=C_AMBER, title_size=12.0, body_size=10.1)

    # Slide 32: Appendix A4 — Exploratory KO-EN English model + Low-prevalence Mortality RAW/LNH detail
    s32 = prs.slides.add_slide(blank)
    add_header_and_footer(s32, "부록 A4 · 탐색 비교 및 저양성률 세부 지표 (19·26장 연계)", "영문 모델 KO-EN 탐색 결과 및 VitalDB 사망(52건) RAW vs LNH 세부표",
                          "필수 실험 밖의 탐색 비교와 저양성률 과제의 fold 평균 대 통합 OOF 차이를 투명하게 분리해 기록한다.",
                          "axis1_model_comparison.csv · single_model_ci.csv · axis2_track_comparison.csv", 32)
    s32.shapes.add_picture(str(FIG_DIR / "10_VitalDB_KO_EN_AKI_LNH_with_BioClinicalBERT_fold_auroc_holm.png"),
                           Inches(0.58), Inches(1.55), width=Inches(5.55))
    mort_detail = []
    for mk, mname, p_auc, p_ap in [
        ("bi_biobert", "bi-BioBERT", "0.086", "0.532"),
        ("bi_km_bert", "bi-KM-BERT", "0.082", "0.022*"),
        ("bio_clinicalbert", "Bio_Clinical", "0.228", "0.304"),
        ("core_outcome", "CORe", "0.168", "0.033*"),
        ("gatortron_base", "GatorTron", "0.424", "0.371"),
    ]:
        r0 = stats[("vitaldb_mortality", mk, "EN_RAW")]
        r1 = stats[("vitaldb_mortality", mk, "EN_LNH")]
        mort_detail.append([
            mname,
            f"{r0['fold_auroc_mean']:.3f}→{r1['fold_auroc_mean']:.3f}",
            f"{r0['auroc']:.3f}→{r1['auroc']:.3f} (p={p_auc})",
            f"{r0['ap']:.4f}→{r1['ap']:.4f} (p={p_ap})",
        ])
    add_styled_table(
        s32, 6.32, 1.60, 6.41, 3.15,
        ["VitalDB 사망(0.82%)", "Fold평균 AUROC", "통합 OOF AUROC", "통합 OOF AP"],
        mort_detail,
        col_widths=[1.35, 1.46, 1.80, 1.80], right_align_cols=(1, 2, 3), font_size=8.6, header_size=8.6,
    )
    add_card(s32, 6.32, 4.95, 6.41, 1.85, "탐색 비교 및 저양성률 구분 요약",
             [
                 "좌측: 영문 모델(Bio_ClinicalBERT)의 KO-EN 입력은 한글 [UNK](12.3%) 손실이 발생하는 탐색 실험임",
                 "우측: VitalDB 사망(52건)은 Fold 평균은 5종 모두 오르나 통합 OOF AUROC 유의 건수는 0/5건임",
             ],
             fill_rgb=C_BG_SOFT, accent_rgb=C_PURPLE, title_size=11.0, body_size=9.4)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    target_path = OUT_PPTX
    try:
        prs.save(str(target_path))
    except PermissionError:
        target_path = PPT_DIR / "한미_EHR_임상BERT_발표_수정본_v2.pptx"
        prs.save(str(target_path))
    print(f"Successfully generated {target_path} with {len(prs.slides)} slides ({TOTAL_MAIN} main + {len(prs.slides) - TOTAL_MAIN} appendix).")
    return target_path


if __name__ == "__main__":
    build_deck()
