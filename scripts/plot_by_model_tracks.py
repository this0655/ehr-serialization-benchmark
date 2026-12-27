"""Generate per-model serialization-track comparison plots (boxplots + OOF barplot).

For each of the 5 clinical BERT models, compares all required serialization tracks:
- P12 (US ICU): ``EN_RAW``, ``EN_LNH``, ``GENHPF`` (all 5 models)
- VitalDB (KR Surgical):
  - Bilingual models (``bi_biobert``, ``bi_km_bert``):
    ``EN_RAW``, ``EN_LNH``, ``KO_EN_RAW``, ``KO_EN_LNH``, ``GENHPF``
  - English-only models (``bio_clinicalbert``, ``core_outcome``, ``gatortron_base``):
    ``EN_RAW``, ``EN_LNH``, ``GENHPF``

Outputs saved to ``ehr-serialization-benchmark/figure/`` (both ``.svg`` and ``.png``):
1. Five per-model 2x2 boxplot + fold-scatter figures:
   ``by_model_<model_key>_fold_auroc.{svg,png}``
2. One 2x2 grouped OOF AUROC barplot (with 95% bootstrap CI) across all 5 models:
   ``by_model_all_tracks_oof_barplot.{svg,png}``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_ORDER: List[str] = [
    "bi_biobert",
    "bi_km_bert",
    "bio_clinicalbert",
    "core_outcome",
    "gatortron_base",
]

BILINGUAL_MODELS = {"bi_biobert", "bi_km_bert"}

MODEL_LABELS: Dict[str, str] = {
    "bi_biobert": "bi-BioBERT",
    "bi_km_bert": "bi-KM-BERT",
    "bio_clinicalbert": "BioClinicalBERT",
    "core_outcome": "CORe",
    "gatortron_base": "GatorTron",
}

TASKS: List[Tuple[str, str, str, str]] = [
    ("p12_aki", "P12 | AKI", "P12", "AKI"),
    ("vitaldb_aki", "VitalDB | AKI", "VitalDB", "AKI"),
    ("p12_mortality", "P12 | Mortality", "P12", "Mortality"),
    ("vitaldb_mortality", "VitalDB | Mortality", "VitalDB", "Mortality"),
]

TRACK_STYLE: Dict[str, Tuple[str, str]] = {
    "EN_RAW": ("EN_RAW", "#1f77b4"),
    "EN_LNH": ("EN_LNH", "#2ca02c"),
    "KO_EN_RAW": ("KO_EN_RAW", "#9467bd"),
    "KO_EN_LNH": ("KO_EN_LNH", "#ff7f0e"),
    "GENHPF": ("GENHPF", "#d62728"),
}

ALL_TRACKS_ORDER: List[str] = ["EN_RAW", "EN_LNH", "KO_EN_RAW", "KO_EN_LNH", "GENHPF"]


def tracks_for(model: str, cohort: str) -> List[str]:
    """Return the required tracks + GENHPF for a given model and cohort."""
    if cohort == "VitalDB" and model in BILINGUAL_MODELS:
        return ["EN_RAW", "EN_LNH", "KO_EN_RAW", "KO_EN_LNH", "GENHPF"]
    return ["EN_RAW", "EN_LNH", "GENHPF"]


def load_model_track_metrics(results_dir: Path) -> Dict[Tuple[str, str, str], Dict[str, object]]:
    """Load per-fold AUROC, pooled OOF AUROC, and 95% CI from metrics JSON files."""
    records: Dict[Tuple[str, str, str], Dict[str, object]] = {}
    for model in MODEL_ORDER:
        for dataset, _, cohort, _ in TASKS:
            for track in tracks_for(model, cohort):
                path = results_dir / model / f"metrics_{model}_{dataset}__{track}.json"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing metrics JSON: {path}")
                with path.open("r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                per_fold = payload.get("per_fold")
                if not isinstance(per_fold, list) or len(per_fold) != 5:
                    raise ValueError(f"Expected 5 folds in {path}")
                sorted_folds = sorted(per_fold, key=lambda item: int(item["fold"]))
                if [int(item["fold"]) for item in sorted_folds] != [0, 1, 2, 3, 4]:
                    raise ValueError(f"Unexpected fold IDs in {path}")
                fold_aurocs = np.array(
                    [float(item["metrics"]["auroc"]) for item in sorted_folds], dtype=float
                )
                oof_auroc = float(payload["oof_metrics_raw"]["auroc"])
                ci95 = payload["oof_bootstrap_ci95"]["auroc_ci95"]
                ci_low, ci_high = float(ci95[0]), float(ci95[1])
                if not (np.all(np.isfinite(fold_aurocs)) and np.isfinite(oof_auroc)):
                    raise ValueError(f"Non-finite AUROC in {path}")
                records[(model, dataset, track)] = {
                    "fold_aurocs": fold_aurocs,
                    "fold_mean": float(np.mean(fold_aurocs)),
                    "fold_sd": float(np.std(fold_aurocs, ddof=1)),
                    "oof_auroc": oof_auroc,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
    return records


def _choose_ylim(cohort: str, outcome: str, min_val: float, max_val: float, pad_top: float = 0.03) -> Tuple[float, float]:
    """Choose clean y-axis bounds without clipping boxes, error bars, or text labels."""
    y_min = 0.4 if (cohort == "VitalDB" and outcome == "Mortality") else 0.7
    y_max = 0.9
    if min_val < y_min:
        y_min = max(0.0, float(np.floor(min_val * 10.0) / 10.0))
    if max_val + pad_top > y_max:
        y_max = min(1.0, float(np.ceil((max_val + pad_top) * 10.0) / 10.0))
    return y_min, y_max


def plot_per_model_boxplots(
    records: Dict[Tuple[str, str, str], Dict[str, object]],
    figure_dir: Path,
) -> List[Path]:
    """Generate one 2x2 boxplot figure per model comparing its serialization tracks."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    for model in MODEL_ORDER:
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
        model_label = MODEL_LABELS[model]

        for ax, (dataset, task_title, cohort, outcome) in zip(axes.flat, TASKS):
            t_list = tracks_for(model, cohort)
            positions = np.arange(1, len(t_list) + 1)
            all_vals: List[float] = []
            x_labels: List[str] = []

            for pos, track in zip(positions, t_list):
                rec = records[(model, dataset, track)]
                values: np.ndarray = rec["fold_aurocs"]  # type: ignore[assignment]
                oof_val: float = rec["oof_auroc"]  # type: ignore[assignment]
                mean_val: float = rec["fold_mean"]  # type: ignore[assignment]
                label_txt, color = TRACK_STYLE[track]
                all_vals.extend(values.tolist())

                box = ax.boxplot(
                    [values],
                    positions=[pos],
                    widths=0.52,
                    patch_artist=True,
                    showmeans=True,
                    showfliers=False,
                    meanprops={
                        "marker": "D",
                        "markerfacecolor": "white",
                        "markeredgecolor": color,
                        "markersize": 4.5,
                    },
                    medianprops={"color": color, "linewidth": 1.6},
                    whiskerprops={"color": color, "linewidth": 1.2},
                    capprops={"color": color, "linewidth": 1.2},
                )
                box["boxes"][0].set_facecolor(color)
                box["boxes"][0].set_alpha(0.28)

                jitter = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else np.array([0.0])
                ax.scatter(
                    pos + jitter,
                    values,
                    color=color,
                    edgecolors="white",
                    linewidths=0.5,
                    s=32,
                    zorder=3,
                )
                ax.text(
                    pos,
                    float(np.max(values)) + 0.008,
                    f"μ={mean_val:.3f}\nOOF={oof_val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color="#222222",
                )
                x_labels.append(label_txt)

            y_min, y_max = _choose_ylim(cohort, outcome, min(all_vals), max(all_vals), pad_top=0.045)
            ax.set_title(task_title, fontsize=11.5, fontweight="bold")
            ax.set_xticks(positions, x_labels, rotation=12, ha="right", fontsize=9.2)
            ax.set_xlim(0.4, len(t_list) + 0.6)
            ax.set_yticks(np.round(np.arange(y_min, y_max + 0.05, 0.1), 1))
            ax.set_ylim(y_min, y_max)
            ax.set_ylabel("Validation AUROC (5-Fold)")
            ax.grid(axis="y", alpha=0.25)

        fig.suptitle(
            f"{model_label} — Serialization Track Comparison (5-Fold Validation AUROC)",
            fontsize=13.5,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

        stem = f"by_model_{model}_fold_auroc"
        for ext in ("svg", "png"):
            out_path = figure_dir / f"{stem}.{ext}"
            kwargs = {"format": ext, "bbox_inches": "tight"}
            if ext == "png":
                kwargs["dpi"] = 200
            fig.savefig(out_path, **kwargs)
            saved.append(out_path)
        plt.close(fig)

    return saved


def plot_oof_barplot_by_model(
    records: Dict[Tuple[str, str, str], Dict[str, object]],
    figure_dir: Path,
) -> List[Path]:
    """Generate a 2x2 grouped barplot of pooled 5-fold OOF AUROC (±95% CI) by model."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.8))
    base_x = np.arange(len(MODEL_ORDER), dtype=float)
    legend_handles: Dict[str, object] = {}

    for ax, (dataset, task_title, cohort, outcome) in zip(axes.flat, TASKS):
        all_highs: List[float] = []
        all_lows: List[float] = []

        for m_idx, model in enumerate(MODEL_ORDER):
            t_list = tracks_for(model, cohort)
            n_t = len(t_list)
            bar_w = 0.145 if cohort == "VitalDB" else 0.22
            offsets = (np.arange(n_t) - (n_t - 1) / 2.0) * (bar_w + 0.015)

            for offset, track in zip(offsets, t_list):
                rec = records[(model, dataset, track)]
                oof_val: float = rec["oof_auroc"]  # type: ignore[assignment]
                ci_low: float = rec["ci_low"]  # type: ignore[assignment]
                ci_high: float = rec["ci_high"]  # type: ignore[assignment]
                label_txt, color = TRACK_STYLE[track]

                err_low = max(0.0, oof_val - ci_low)
                err_high = max(0.0, ci_high - oof_val)
                all_lows.append(ci_low)
                all_highs.append(ci_high)

                pos = base_x[m_idx] + offset
                bar = ax.bar(
                    pos,
                    oof_val,
                    width=bar_w,
                    color=color,
                    alpha=0.82,
                    edgecolor="white",
                    linewidth=0.6,
                    yerr=[[err_low], [err_high]],
                    error_kw={"ecolor": "#333333", "elinewidth": 0.9, "capsize": 2.2},
                    zorder=3,
                )
                if track not in legend_handles:
                    legend_handles[track] = bar[0]

                ax.text(
                    pos,
                    ci_high + 0.006,
                    f"{oof_val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8 if n_t == 5 else 7.6,
                    rotation=90 if n_t == 5 else 0,
                    color="#222222",
                )

        y_min = 0.35 if (cohort == "VitalDB" and outcome == "Mortality") else 0.60
        y_max = 0.90 if (cohort == "VitalDB" and outcome == "AKI") else (0.85 if outcome != "Mortality" or cohort == "P12" else 0.78)
        if min(all_lows) < y_min:
            y_min = max(0.0, float(np.floor(min(all_lows) * 20.0) / 20.0))
        pad = 0.055 if cohort == "VitalDB" else 0.035
        if max(all_highs) + pad > y_max:
            y_max = min(1.0, float(np.ceil((max(all_highs) + pad) * 20.0) / 20.0))

        ax.set_title(task_title, fontsize=12, fontweight="bold")
        ax.set_xticks(base_x, [MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=10)
        ax.set_xlim(-0.55, len(MODEL_ORDER) - 0.45)
        ax.set_ylim(y_min, y_max)
        ax.set_ylabel("Pooled 5-Fold OOF AUROC (95% CI)")
        ax.grid(axis="y", alpha=0.25, zorder=0)

    ordered_handles = [legend_handles[t] for t in ALL_TRACKS_ORDER if t in legend_handles]
    ordered_labels = [TRACK_STYLE[t][0] for t in ALL_TRACKS_ORDER if t in legend_handles]
    fig.legend(
        ordered_handles,
        ordered_labels,
        loc="upper center",
        ncol=len(ordered_labels),
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.985),
    )
    fig.suptitle(
        "Model-Wise Track Comparison — Pooled 5-Fold OOF AUROC (with 95% Bootstrap CI)",
        fontsize=13.5,
        fontweight="bold",
        y=1.015,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))

    saved: List[Path] = []
    stem = "by_model_all_tracks_oof_barplot"
    for ext in ("svg", "png"):
        out_path = figure_dir / f"{stem}.{ext}"
        kwargs = {"format": ext, "bbox_inches": "tight"}
        if ext == "png":
            kwargs["dpi"] = 200
        fig.savefig(out_path, **kwargs)
        saved.append(out_path)
    plt.close(fig)
    return saved


def compute_spread_summary(
    records: Dict[Tuple[str, str, str], Dict[str, object]],
) -> List[Dict[str, object]]:
    """Compute per-model, per-task OOF AUROC range and GenHPF delta vs best track."""
    rows: List[Dict[str, object]] = []
    for model in MODEL_ORDER:
        for dataset, _, cohort, _ in TASKS:
            t_list = tracks_for(model, cohort)
            oofs = {t: float(records[(model, dataset, t)]["oof_auroc"]) for t in t_list}  # type: ignore[arg-type]
            best_t = max(oofs, key=oofs.get)  # type: ignore[arg-type]
            worst_t = min(oofs, key=oofs.get)  # type: ignore[arg-type]
            rows.append(
                {
                    "model": MODEL_LABELS[model],
                    "dataset": dataset,
                    "n_tracks": len(t_list),
                    "best_track": best_t,
                    "best_oof": round(oofs[best_t], 4),
                    "worst_track": worst_t,
                    "worst_oof": round(oofs[worst_t], 4),
                    "spread_max_minus_min": round(oofs[best_t] - oofs[worst_t], 4),
                    "genhpf_minus_best": round(oofs["GENHPF"] - oofs[best_t], 4),
                }
            )
    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot per-model serialization track comparisons.")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--figure-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    results_dir = (args.results_dir or (project_root / "results")).resolve()
    figure_dir = (args.figure_dir or (project_root / "figure")).resolve()

    records = load_model_track_metrics(results_dir)
    saved_box = plot_per_model_boxplots(records, figure_dir)
    saved_bar = plot_oof_barplot_by_model(records, figure_dir)
    spread = compute_spread_summary(records)

    print(
        json.dumps(
            {
                "figure_dir": str(figure_dir),
                "per_model_boxplots": [p.name for p in saved_box],
                "oof_barplot": [p.name for p in saved_bar],
                "spread_summary": spread,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
