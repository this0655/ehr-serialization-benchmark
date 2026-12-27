"""Add Holm-adjusted paired OOF AUROC tests to the by-model and by-track figures."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from plot_by_model_tracks import MODEL_LABELS, MODEL_ORDER, TASKS, tracks_for

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURE = ROOT / "figure"
STATS = RESULTS / "stats_paired_bootstrap"
TRACKS = ["EN_RAW", "EN_LNH", "KO_EN_RAW", "KO_EN_LNH", "GENHPF"]
MODEL_COLOR = dict(zip(MODEL_ORDER, ["#2475a5", "#da862c", "#398756", "#c65856", "#8970ac"]))
TRACK_COLOR = dict(zip(TRACKS, ["#2475a5", "#398756", "#8970ac", "#da862c", "#c65856"]))
INK, MUTED, ACCENT = "#182c3b", "#405864", "#215768"
FONT = {"font.family": "DejaVu Sans", "svg.fonttype": "none", "axes.unicode_minus": False}
LOW = "vitaldb_mortality"


def load_data():
    singles = pd.read_csv(STATS / "single_model_ci.csv")
    tests1 = pd.read_csv(STATS / "axis1_model_comparison.csv")
    tests2 = pd.read_csv(STATS / "axis2_track_comparison.csv")
    n_boot = singles["n_boot"].unique()
    assert len(n_boot) == 1
    for table in (tests1, tests2):
        assert table["n_boot"].eq(n_boot[0]).all()
        assert table["p_auroc_holm"].between(0, 1).all()
        assert table["sig_auroc_holm"].eq(table["p_auroc_holm"] < 0.05).all()
    measures = {}
    for row in singles.itertuples():
        path = RESULTS / row.model_key / f"oof_{row.model_key}_{row.dataset}__{row.track}.csv"
        frame = pd.read_csv(path, usecols=["fold", "y_true", "y_logit"], float_precision="round_trip")
        folds = frame.groupby("fold", sort=True)
        assert list(folds.groups) == list(range(5)) and len(frame) == row.n_rows, path
        values = [roc_auc_score(g.y_true, g.y_logit) for _, g in folds]
        pooled = roc_auc_score(frame.y_true, frame.y_logit)
        np.testing.assert_allclose([np.mean(values), pooled], [row.fold_auroc_mean, row.auroc], rtol=0, atol=1e-10)
        key = (row.dataset, row.model_key, row.track)
        assert key not in measures
        measures[key] = (np.asarray(values), pooled)
    return measures, tests1.loc[tests1.comparison_family.eq("all_model_pairs")], tests2, int(n_boot[0])


@dataclass
class Panel:
    dataset: str
    title: str
    items: list
    values: list
    labels: list
    colors: list
    tests: int
    levels: list
    fixed_ylim: bool


def prepare_panel(dataset, title, items, values, labels, colors, selected, columns, expected, fixed_ylim=False):
    positions = {k: i + 1 for i, k in enumerate(items)}
    col_a, col_b = columns
    seen, significant = set(), []
    for row in selected.to_dict("records"):
        a, b = row[col_a], row[col_b]
        if a not in positions or b not in positions:
            continue
        pair = frozenset((a, b))
        assert pair not in seen and a != b
        seen.add(pair)
        i, j = positions[a], positions[b]
        np.testing.assert_allclose([row["auroc_a"], row["auroc_b"]],
                                   [values[i - 1][1], values[j - 1][1]], rtol=0, atol=1e-10)
        if row["sig_auroc_holm"]:
            significant.append((min(i, j), max(i, j), row["p_auroc_holm"]))
    assert seen == {frozenset(pair) for pair in expected}, (dataset, title, seen, expected)
    levels = []
    for a, b, p in sorted(significant, key=lambda x: (x[1] - x[0], x[0])):
        for level in levels:
            if all(b < start or a > end for start, end, _ in level):
                break
        else:
            level = []
            levels.append(level)
        level.append((a, b, p))
    return Panel(dataset, title, items, values, labels, colors, len(seen), levels, fixed_ylim)


def make_model_panel(dataset, title, cohort, model, measures, tests):
    items = tracks_for(model, cohort)
    values = [measures[dataset, model, t] for t in items]
    selected = tests.loc[tests.dataset.eq(dataset) & tests.model_a.eq(model)]
    planned = [("EN_RAW", "EN_LNH"), ("EN_RAW", "GENHPF"), ("EN_LNH", "GENHPF"),
               ("EN_RAW", "KO_EN_RAW"), ("EN_LNH", "KO_EN_LNH"), ("KO_EN_RAW", "KO_EN_LNH")]
    return prepare_panel(dataset, title, items, values, items, [TRACK_COLOR[t] for t in items],
                         selected, ("track_a", "track_b"), [(a, b) for a, b in planned if a in items and b in items])


def make_track_panel(dataset, track, items, measures, tests, fixed):
    values = [measures[dataset, m, track] for m in items]
    selected = tests.loc[tests.dataset.eq(dataset) & tests.track_a.eq(track)]
    labels = [MODEL_LABELS[m] + (" †" if track.startswith("KO_") and m == "bio_clinicalbert" else "")
              for m in items]
    return prepare_panel(dataset, track, items, values, labels, [MODEL_COLOR[m] for m in items],
                         selected, ("model_a", "model_b"), combinations(items, 2), fixed)


def draw_panel(plot, bar, panel, show_summary):
    xlim = (0.45, len(panel.items) + 0.55)
    for ax in (plot, bar):
        ax.set_xlim(*xlim)
    plot.grid(axis="y", color="#dee5e8", linewidth=0.7)
    plot.set_axisbelow(True)
    minimum = min(min(folds.min(), pooled) for folds, pooled in panel.values)
    maximum = max(max(folds.max(), pooled) for folds, pooled in panel.values)
    if panel.fixed_ylim:
        assert 0.4 <= minimum and maximum <= 0.9
        lo, hi = 0.4, 0.9
    else:
        lo = min(0.4 if panel.dataset == LOW else 0.7, np.floor((minimum - 0.008) * 10) / 10)
        hi = max(0.9, np.ceil((maximum + 0.008) * 10) / 10)
    plot.set_ylim(lo, hi)
    plot.yaxis.set_major_locator(MultipleLocator(0.1 if hi - lo > 0.32 else 0.05))
    plot.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    plot.set_ylabel("AUROC", fontsize=9, color=INK)
    plot.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        plot.spines[side].set_color("#9dabaf")
    plot.tick_params(length=0, pad=5, labelsize=8.5, colors=INK)
    xlabels = []
    for i, (label, color, (folds, pooled)) in enumerate(zip(panel.labels, panel.colors, panel.values), 1):
        plot.boxplot([folds], positions=[i], widths=0.48, patch_artist=True, showfliers=False,
                     manage_ticks=False, boxprops=dict(facecolor=matplotlib.colors.to_rgba(color, 0.20),
                     edgecolor=color, linewidth=1.1), medianprops=dict(color=color, linewidth=1.5),
                     whiskerprops=dict(color=color), capprops=dict(color=color))
        plot.scatter(i + np.linspace(-0.10, 0.10, 5), folds, s=19, color=color,
                     edgecolors="white", linewidths=0.55, zorder=4)
        plot.scatter(i + 0.17, pooled, marker="D", s=32, facecolor="white",
                     edgecolor=INK, linewidth=1.15, zorder=5)
        xlabels.append(label + (f"\nμ {folds.mean():.3f}\nOOF {pooled:.3f}" if show_summary else ""))
    plot.set_xticks(range(1, len(xlabels) + 1), xlabels)
    if show_summary:
        plot.tick_params(axis="x", labelsize=8)
    bar.set_ylim(0, 1)
    bar.axis("off")
    physical_height = bar.get_position().height * bar.figure.get_figheight()
    if not panel.levels:
        bar.text(0.02, 0.42, f"No significant pairs  ·  0/{panel.tests} at Holm p < 0.05",
                 transform=bar.transAxes, fontsize=8.5, color=MUTED, va="center")
    for level_index, level in enumerate(panel.levels):
        y = (0.11 + level_index * 0.24) / physical_height
        for a, b, p in level:
            ticks = 0.05 / physical_height
            line, = bar.plot([a, a, b, b], [y - ticks, y, y, y - ticks], lw=0.9, color=ACCENT)
            line.set_gid(f"significant-{panel.dataset}-{panel.items[a-1]}-{panel.items[b-1]}")
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*"
            p_label = "<0.001" if p < 0.001 else f"{p:.5g}"
            bar.text((a + b) / 2, y + 0.014 / physical_height, f"{stars}  {p_label}",
                     color=ACCENT, ha="center", va="bottom", fontsize=8, fontweight="bold")


def save_figure(dest, panels, title, n_boot, *, by_model=False, reference=False):
    columns = 2 if by_model else 1
    rows = [panels[i:i + columns] for i in range(0, len(panels), columns)]
    widths = (12.7, 0.67, 0.22, 0.74) if by_model else (7.8, 0.70, 0.26, 0)
    width, left, right, gutter = widths
    panel_width = (width - left - right - gutter) / columns
    plot_height = 2.34 if by_model else 2.75
    bands = [max(0.24, max(len(p.levels) for p in row) * 0.24 + 0.10) for row in rows]
    head, row_title, ticks = 0.54, (0.33 if by_model else 0.10), (0.68 if by_model else 0.33)
    footer = 0.94 if (by_model or reference) else 0.74
    height = head + sum(row_title + b + plot_height + ticks for b in bands) + footer
    fig = plt.figure(figsize=(width, height), facecolor="white")
    fig.text(left / width, 1 - 0.18 / height, title, fontsize=15.2, weight="bold", color=INK, va="top")
    cursor = height - head
    for row, band in zip(rows, bands):
        for j, panel in enumerate(row):
            x = left + j * (panel_width + gutter)
            if by_model:
                suffix = "   ·   52/6,318 events (0.82%)" if panel.dataset == LOW else ""
                fig.text(x / width, (cursor - 0.03) / height, panel.title.replace(" | ", " · ") + suffix,
                         fontsize=10.8, color=INK, weight="bold", va="top")
            bar_bottom = cursor - row_title - band
            area = fig.add_axes([x / width, (bar_bottom - plot_height) / height, panel_width / width, plot_height / height])
            bar = fig.add_axes([x / width, bar_bottom / height, panel_width / width, band / height])
            draw_panel(area, bar, panel, by_model)
        cursor -= row_title + band + plot_height + ticks

    if by_model:
        method = (f"Holm p for paired pooled OOF AUROC · {n_boot:,} resamples · P12 patients / VitalDB patient clusters.")
    else:
        unit = "patient clusters" if panels[0].dataset.startswith("vitaldb") else "patients"
        method = f"Holm p for paired pooled OOF AUROC · {n_boot:,} resamples of {unit} · all-model-pairs family."
    notes = ["Dots show 5 validation folds. The open diamond marks pooled OOF AUROC.",
             method, "* p < 0.05     ** p < 0.01     *** p < 0.001"]
    if by_model:
        notes.append("Planned comparisons cover RAW vs LNH, EN vs KO_EN, and EN vs GenHPF. Holm adjustment follows each comparison family.")
    elif reference:
        notes.append("† Exploratory English-model KO_EN track. Holm adjustment uses the original required and exploratory scopes.")
    for k, note in enumerate(notes):
        fig.text(left / width, (footer - 0.10 - k * 0.185) / height, note,
                 fontsize=8, color=MUTED, va="top")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(dest.with_suffix("." + ext), dpi=190, facecolor="white")
    plt.close(fig)


def main():
    measures, tests1, tests2, n_boot = load_data()
    sources = []
    for model in MODEL_ORDER:
        panels = [make_model_panel(ds, title, cohort, model, measures, tests2) for ds, title, cohort, _ in TASKS]
        source = FIGURE / "by_model" / f"by_model_{model}_fold_auroc.svg"
        sources.append(source)
        save_figure(source.parent / "paired_bootstrap" / (source.stem + "_holm"), panels,
                    f"{MODEL_LABELS[model]}  ·  serialization tracks", n_boot, by_model=True)

    for ds, _, cohort, outcome in TASKS:
        tracks = TRACKS if cohort == "VitalDB" else ["EN_RAW", "EN_LNH", "GENHPF"]
        for track in tracks:
            lang, _, suffix = track.rpartition("_")
            stem = f"{cohort}_{lang or 'EN'}_{outcome}_{suffix}"
            versions = [("genhpf", MODEL_ORDER)] if track == "GENHPF" else [
                ("original_2x2", MODEL_ORDER if lang == "EN" else MODEL_ORDER[:2]),
                ("original_2x2_ylim_04_09", MODEL_ORDER if lang == "EN" else MODEL_ORDER[:2])]
            if lang == "KO_EN":
                versions.append(("ko_en_with_bioclinicalbert", MODEL_ORDER[:3]))
            for folder, models in versions:
                optional = folder == "ko_en_with_bioclinicalbert"
                name = stem + ("_with_BioClinicalBERT" if optional else "") + "_fold_auroc"
                source = FIGURE / "by_track" / folder / (name + ".svg")
                sources.append(source)
                panel = make_track_panel(ds, track, models, measures, tests1, folder.endswith("04_09"))
                title = f"{cohort} {outcome}  ·  {track}"
                if ds == LOW:
                    title += "  ·  52/6,318 events (0.82%)"
                dest = FIGURE / "by_track" / "paired_bootstrap" / folder / (name + "_holm")
                save_figure(dest, [panel], title, n_boot, reference=optional)
    assert len(sources) == 37 and all(p.is_file() for p in sources)
    print(f"{len(sources)} figures saved in PNG and SVG formats.")


if __name__ == "__main__":
    with plt.rc_context(FONT):
        main()
