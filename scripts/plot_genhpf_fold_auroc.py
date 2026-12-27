"""Generate GenHPF 5-fold validation AUROC plots matching figure/ conventions.

Produces:
1. Four per-task 5-fold AUROC boxplot + jittered scatter figures (SVG & PNG)
   matching ``notebooks/validation_auroc_visualization.ipynb``:
   - ``P12_EN_AKI_GENHPF_fold_auroc.{svg,png}``
   - ``P12_EN_Mortality_GENHPF_fold_auroc.{svg,png}``
   - ``VitalDB_EN_AKI_GENHPF_fold_auroc.{svg,png}``
   - ``VitalDB_EN_Mortality_GENHPF_fold_auroc.{svg,png}``
2. One 2x2 side-by-side comparison figure (SVG & PNG) contrasting
   ``EN_RAW``, ``EN_LNH``, and ``GENHPF`` across all 5 models and 4 tasks:
   - ``GENHPF_vs_EN_RAW_EN_LNH_fold_auroc.{svg,png}``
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

MODEL_LABELS: Dict[str, str] = {
    "bi_biobert": "bi-BioBERT",
    "bi_km_bert": "bi-KM-BERT",
    "bio_clinicalbert": "BioClinicalBERT",
    "core_outcome": "CORe",
    "gatortron_base": "GatorTron",
}

TASKS: List[Tuple[str, str, str, str]] = [
    ("p12_aki", "P12_EN", "P12", "AKI"),
    ("p12_mortality", "P12_EN", "P12", "Mortality"),
    ("vitaldb_aki", "VitalDB_EN", "VitalDB", "AKI"),
    ("vitaldb_mortality", "VitalDB_EN", "VitalDB", "Mortality"),
]

TRACKS_COMPARE: List[Tuple[str, str, str]] = [
    ("EN_RAW", "EN_RAW (Original)", "#1f77b4"),
    ("EN_LNH", "EN_LNH (Ref. Tags)", "#2ca02c"),
    ("GENHPF", "GENHPF (Digit-Split)", "#d62728"),
]


def load_fold_aurocs(
    results_dir: Path,
    track: str,
) -> Dict[Tuple[str, str], np.ndarray]:
    """Load sorted per-fold AUROC arrays keyed by (dataset, model_key)."""
    data: Dict[Tuple[str, str], np.ndarray] = {}
    for dataset, _, _, _ in TASKS:
        for model in MODEL_ORDER:
            metrics_path = results_dir / model / f"metrics_{model}_{dataset}__{track}.json"
            if not metrics_path.is_file():
                raise FileNotFoundError(f"Missing metrics JSON: {metrics_path}")
            with metrics_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            per_fold = payload.get("per_fold")
            if not isinstance(per_fold, list) or len(per_fold) != 5:
                raise ValueError(f"Expected 5 folds in {metrics_path}, got {len(per_fold) if isinstance(per_fold, list) else type(per_fold)}")
            sorted_folds = sorted(per_fold, key=lambda item: int(item["fold"]))
            fold_ids = [int(item["fold"]) for item in sorted_folds]
            if fold_ids != [0, 1, 2, 3, 4]:
                raise ValueError(f"Unexpected fold IDs {fold_ids} in {metrics_path}")
            scores = np.array([float(item["metrics"]["auroc"]) for item in sorted_folds], dtype=float)
            if not np.all(np.isfinite(scores)) or np.any((scores < 0.0) | (scores > 1.0)):
                raise ValueError(f"Invalid AUROC values {scores} in {metrics_path}")
            data[(dataset, model)] = scores
    return data


def _choose_ylim(cohort: str, outcome: str, min_val: float, max_val: float) -> Tuple[float, float]:
    """Match existing figure/ y-axis limits while preventing clipping of lower folds."""
    y_min = 0.4 if (cohort == "VitalDB" and outcome == "Mortality") else 0.7
    y_max = 0.9
    if min_val < y_min:
        y_min = max(0.0, float(np.floor(min_val * 10.0) / 10.0))
    if max_val > y_max:
        y_max = min(1.0, float(np.ceil(max_val * 10.0) / 10.0))
    return y_min, y_max


def plot_single_genhpf_panels(
    genhpf_data: Dict[Tuple[str, str], np.ndarray],
    figure_dir: Path,
) -> List[Path]:
    """Generate the 4 individual GenHPF fold AUROC plots matching figure/ style."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(MODEL_ORDER, plt.get_cmap("tab10").colors[: len(MODEL_ORDER)]))
    positions = np.arange(1, len(MODEL_ORDER) + 1)
    saved: List[Path] = []

    for dataset, condition, cohort, outcome in TASKS:
        fig, ax = plt.subplots(figsize=(8, 5))
        labels: List[str] = []
        all_vals: List[float] = []

        for position, model in zip(positions, MODEL_ORDER):
            values = genhpf_data[(dataset, model)]
            all_vals.extend(values.tolist())
            color = colors[model]
            box = ax.boxplot(
                [values],
                positions=[position],
                widths=0.58,
                patch_artist=True,
                showmeans=True,
                showfliers=False,
                meanprops={
                    "marker": "D",
                    "markerfacecolor": "white",
                    "markeredgecolor": color,
                    "markersize": 4,
                },
                medianprops={"color": color, "linewidth": 1.6},
                whiskerprops={"color": color},
                capprops={"color": color},
            )
            box["boxes"][0].set_facecolor(color)
            box["boxes"][0].set_alpha(0.28)
            jitter = np.linspace(-0.08, 0.08, len(values))
            ax.scatter(
                position + jitter,
                values,
                color=color,
                edgecolors="white",
                linewidths=0.5,
                s=30,
                zorder=3,
            )
            labels.append(f"{MODEL_LABELS[model]}\n(n={len(values)})")

        y_min, y_max = _choose_ylim(cohort, outcome, min(all_vals), max(all_vals))
        ax.set_title(f"{condition} | {outcome} | GENHPF", fontsize=12)
        ax.set_xticks(positions, labels, rotation=15, ha="right", fontsize=9)
        ax.set_xlim(0.4, len(MODEL_ORDER) + 0.6)
        ax.set_yticks(np.round(np.arange(y_min, y_max + 0.05, 0.1), 1))
        ax.set_ylim(y_min, y_max)
        ax.set_ylabel("Validation AUROC")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()

        stem = f"{condition}_{outcome}_GENHPF_fold_auroc"
        for ext in ("svg", "png"):
            out_path = figure_dir / f"{stem}.{ext}"
            kwargs = {"format": ext, "bbox_inches": "tight"}
            if ext == "png":
                kwargs["dpi"] = 200
            fig.savefig(out_path, **kwargs)
            saved.append(out_path)
        plt.close(fig)

    return saved


def plot_comparison_panel(
    track_data: Dict[str, Dict[Tuple[str, str], np.ndarray]],
    figure_dir: Path,
) -> List[Path]:
    """Generate a 2x2 grouped comparison plot: EN_RAW vs EN_LNH vs GENHPF."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    panel_layout = [
        ("p12_aki", "P12_EN | AKI", "P12", "AKI"),
        ("vitaldb_aki", "VitalDB_EN | AKI", "VitalDB", "AKI"),
        ("p12_mortality", "P12_EN | Mortality", "P12", "Mortality"),
        ("vitaldb_mortality", "VitalDB_EN | Mortality", "VitalDB", "Mortality"),
    ]
    offsets = [-0.25, 0.0, 0.25]
    base_positions = np.arange(len(MODEL_ORDER), dtype=float)

    for ax, (dataset, title, cohort, outcome) in zip(axes.flat, panel_layout):
        all_vals: List[float] = []
        for offset, (track_key, track_label, color) in zip(offsets, TRACKS_COMPARE):
            for idx, model in enumerate(MODEL_ORDER):
                values = track_data[track_key][(dataset, model)]
                all_vals.extend(values.tolist())
                pos = base_positions[idx] + offset
                box = ax.boxplot(
                    [values],
                    positions=[pos],
                    widths=0.21,
                    patch_artist=True,
                    showmeans=True,
                    showfliers=False,
                    meanprops={
                        "marker": "D",
                        "markerfacecolor": "white",
                        "markeredgecolor": color,
                        "markersize": 3.5,
                    },
                    medianprops={"color": color, "linewidth": 1.4},
                    whiskerprops={"color": color, "linewidth": 1.0},
                    capprops={"color": color, "linewidth": 1.0},
                )
                box["boxes"][0].set_facecolor(color)
                box["boxes"][0].set_alpha(0.28)
                jitter = np.linspace(-0.04, 0.04, len(values))
                ax.scatter(
                    pos + jitter,
                    values,
                    color=color,
                    edgecolors="white",
                    linewidths=0.4,
                    s=18,
                    zorder=3,
                    label=track_label if idx == 0 else None,
                )

        y_min, y_max = _choose_ylim(cohort, outcome, min(all_vals), max(all_vals))
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(base_positions, [MODEL_LABELS[m] for m in MODEL_ORDER], rotation=12, ha="right", fontsize=9.5)
        ax.set_xlim(-0.55, len(MODEL_ORDER) - 0.45)
        ax.set_yticks(np.round(np.arange(y_min, y_max + 0.05, 0.1), 1))
        ax.set_ylim(y_min, y_max)
        ax.set_ylabel("Validation AUROC (5-Fold)")
        ax.grid(axis="y", alpha=0.25)

    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        "5-Fold Validation AUROC: Original Serialization (EN_RAW / EN_LNH) vs. GenHPF",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    saved: List[Path] = []
    stem = "GENHPF_vs_EN_RAW_EN_LNH_fold_auroc"
    for ext in ("svg", "png"):
        out_path = figure_dir / f"{stem}.{ext}"
        kwargs = {"format": ext, "bbox_inches": "tight"}
        if ext == "png":
            kwargs["dpi"] = 200
        fig.savefig(out_path, **kwargs)
        saved.append(out_path)
    plt.close(fig)
    return saved


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot 5-fold validation AUROC figures for GenHPF.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Path to ehr-serialization-benchmark/results (default: ../results).",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=None,
        help="Destination directory for plots (default: ../figure).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    results_dir = (args.results_dir or (project_root / "results")).resolve()
    figure_dir = (args.figure_dir or (project_root / "figure")).resolve()

    track_data = {
        track_key: load_fold_aurocs(results_dir, track_key)
        for track_key, _, _ in TRACKS_COMPARE
    }
    saved_single = plot_single_genhpf_panels(track_data["GENHPF"], figure_dir)
    saved_compare = plot_comparison_panel(track_data, figure_dir)

    print(
        json.dumps(
            {
                "figure_dir": str(figure_dir),
                "single_panel_files": [p.name for p in saved_single],
                "comparison_files": [p.name for p in saved_compare],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
