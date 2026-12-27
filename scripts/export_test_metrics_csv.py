"""Export comprehensive 5-Fold holdout (OOF) test metrics & confusion tables to CSV.

Zero-dependency pure Python 3 standard-library implementation (requires no external
packages such as numpy/pandas/scikit-learn, while cross-verifying every computed
AUROC, AUPRC, Brier, ECE, and Best-F1 score against the scikit-learn ground-truth
JSON artifacts in ``ehr-serialization-benchmark/results/``).

Reads checkpoint-verified holdout predictions under ``ehr-serialization-benchmark/results/``
(anchored by ``results/CHECKPOINTS.json``) without re-running ``.pt`` GPU inference,
verifies SHA-256 integrity of every fold CSV/JSON, and generates two master CSV tables:

1. ``results/master_experiment_metrics.csv`` (56 rows = 48 required + 8 optional runs):
   - Curve & calibration metrics on raw probabilities (``oof_auroc``, ``oof_auprc``,
     numeric 95% bootstrap CI bounds, ``fold_auroc_mean/sd``, ``brier_raw``, ``ece_raw``)
     matching ``results/PROGRESS.md`` 100%.
   - Leak-free out-of-fold ``Best-F1`` primary Confusion Matrix (``tp, fp, tn, fn``)
     plus derived classification metrics (``sensitivity``, ``specificity``, ``ppv``,
     ``npv``, ``f1``, ``accuracy``, ``balanced_accuracy``, ``mcc``, ``youdens_j``).
   - Auxiliary Confusion Matrix counts for out-of-fold ``Youden's J`` and fixed ``0.5``
     cutoffs, plus Platt-calibrated metrics & counts (``y_prob_platt``).
   - Korean SNUH VitalDB ICU subgroup (``icu_flag == 1``) metrics & confusion counts,
     plus tokenizer diagnostics (``unk_rate_pct``, ``max_tokens``).

2. ``results/master_fold_metrics.csv`` (278 rows = every ``.pt``-matched fold):
   - Per-checkpoint provenance (archive, entry, bytes, CRC32, ``best_epoch``, ``pos_weight``),
     curve/calibration scores, leak-free out-of-fold ``Best-F1`` Confusion Matrix &
     derived metrics, auxiliary ``Youden's J`` / ``0.5`` counts, and ICU subgroup metrics.
   - Exact additivity guarantee: summing ``tp, fp, tn, fn`` across an experiment's folds
     in ``master_fold_metrics.csv`` equals ``tp, fp, tn, fn`` in ``master_experiment_metrics.csv``.

For new GenHPF runs, use `--genhpf --results-dir outputs` to read completed five-fold
predictions directly. A checkpoint manifest is not needed for those runs.

Original dataset and per-model result files are read-only and never modified.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "bi_biobert": "bi-BioBERT",
    "bi_km_bert": "bi-KM-BERT",
    "core_outcome": "CORe",
    "bio_clinicalbert": "Bio_ClinicalBERT",
    "gatortron_base": "GatorTron",
}

MODEL_ORDER: Dict[str, int] = {
    "bi_biobert": 0,
    "bi_km_bert": 1,
    "core_outcome": 2,
    "bio_clinicalbert": 3,
    "gatortron_base": 4,
}

DATASET_ORDER: Dict[str, int] = {
    "p12_mortality": 0,
    "p12_aki": 1,
    "vitaldb_mortality": 2,
    "vitaldb_aki": 3,
}

TRACK_ORDER: Dict[str, int] = {
    "EN_RAW": 0,
    "EN_LNH": 1,
    "KO_EN_RAW": 2,
    "KO_EN_LNH": 3,
    "GENHPF": 4,
}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using chunked reads."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _format_csv_cell(val: Any) -> str:
    """Format a Python scalar cleanly for CSV output (None/NaN -> empty string)."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, float):
        if math.isnan(val):
            return ""
        return repr(val)
    return str(val)


def atomic_write_rows_csv(rows: Sequence[Mapping[str, Any]], dest_path: Path) -> int:
    """Atomically write a sequence of row dicts as UTF-8 CSV and return file byte size."""
    if not rows:
        raise ValueError(f"Cannot write empty rows to {dest_path}")
    fieldnames = list(rows[0].keys())
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fieldnames)
        for row in rows:
            writer.writerow([_format_csv_cell(row.get(col)) for col in fieldnames])
    os.replace(tmp_path, dest_path)
    return dest_path.stat().st_size


def read_oof_csv(path: Path, has_platt: bool) -> List[Dict[str, Any]]:
    """Read an OOF CSV file into typed row dicts."""
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {path}")
        required = {"patient_id", "subject_id", "icu_flag", "fold", "y_true", "y_logit", "y_prob"}
        if has_platt:
            required.add("y_prob_platt")
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise KeyError(f"Missing columns {missing} in {path}")
        for raw in reader:
            rec: Dict[str, Any] = {
                "patient_id": raw["patient_id"],
                "subject_id": raw["subject_id"],
                "icu_flag": int(float(raw["icu_flag"])),
                "fold": int(float(raw["fold"])),
                "y_true": int(float(raw["y_true"])),
                "y_logit": float(raw["y_logit"]),
                "y_prob": float(raw["y_prob"]),
            }
            if has_platt:
                rec["y_prob_platt"] = float(raw["y_prob_platt"])
            records.append(rec)
    return records


def _clip_prob(p: float) -> float:
    if p < 1e-7:
        return 1e-7
    if p > 1.0 - 1e-7:
        return 1.0 - 1e-7
    return p


def _binary_clf_curve(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> Tuple[List[int], List[int], List[float]]:
    """Exact tie-aware binary classification curve matching ``sklearn.metrics._ranking._binary_clf_curve``."""
    n = len(y_true)
    if n != len(y_score):
        raise ValueError(f"Length mismatch: len(y_true)={n} vs len(y_score)={len(y_score)}")
    if n == 0:
        return [], [], []

    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0], reverse=True)
    fps: List[int] = []
    tps: List[int] = []
    thresholds: List[float] = []

    tp = 0
    fp = 0
    for idx, (score, label) in enumerate(pairs):
        if label == 1:
            tp += 1
        elif label == 0:
            fp += 1
        else:
            raise ValueError(f"Binary label must be 0 or 1, got {label!r}")
        if idx == n - 1 or score != pairs[idx + 1][0]:
            fps.append(fp)
            tps.append(tp)
            thresholds.append(score)
    return fps, tps, thresholds


def compute_ece(y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) with 10 uniform bins (matches training notebooks)."""
    n = len(y_true)
    if n != len(y_prob):
        raise ValueError(f"Length mismatch: len(y_true)={n} vs len(y_prob)={len(y_prob)}")
    if n == 0 or not all(math.isfinite(p) for p in y_prob):
        return float("nan")

    # Matches np.linspace(0.0, 1.0, n_bins + 1)[1:-1] + np.digitize(..., right=True)
    edges = [0.0 + i * (1.0 / n_bins) for i in range(1, n_bins)]
    bin_counts = [0] * n_bins
    bin_label_sums = [0.0] * n_bins
    bin_prob_sums = [0.0] * n_bins

    for yt, yp in zip(y_true, y_prob):
        b = bisect.bisect_left(edges, yp)
        bin_counts[b] += 1
        bin_label_sums[b] += float(yt)
        bin_prob_sums[b] += float(yp)

    ece = 0.0
    for b in range(n_bins):
        cnt = bin_counts[b]
        if cnt == 0:
            continue
        acc = bin_label_sums[b] / cnt
        conf = bin_prob_sums[b] / cnt
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_curve_and_cal_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    clip_extremes: bool = True,
) -> Dict[str, float]:
    """Compute AUROC, AUPRC (Average Precision), Brier score, and ECE safely."""
    n = len(y_true)
    if n != len(y_prob):
        raise ValueError(f"Length mismatch: len(y_true)={n} vs len(y_prob)={len(y_prob)}")
    if n == 0 or not all(math.isfinite(p) for p in y_prob):
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "brier": float("nan"),
            "ece": float("nan"),
        }

    yp_clipped = [_clip_prob(float(p)) for p in y_prob] if clip_extremes else y_prob
    brier_raw = sum((float(yt) - yp) ** 2 for yt, yp in zip(y_true, yp_clipped)) / n
    brier = round(float(brier_raw), 5)
    ece = round(compute_ece(y_true, yp_clipped), 5)

    fps, tps, _ = _binary_clf_curve(y_true, yp_clipped)
    total_pos = tps[-1]
    total_neg = fps[-1]
    if total_pos == 0 or total_neg == 0:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "brier": brier,
            "ece": ece,
        }

    # Exact trapezoidal AUROC
    auroc = 0.0
    prev_fpr = 0.0
    prev_tpr = 0.0
    for fp, tp in zip(fps, tps):
        fpr = fp / total_neg
        tpr = tp / total_pos
        auroc += 0.5 * (tpr + prev_tpr) * (fpr - prev_fpr)
        prev_fpr = fpr
        prev_tpr = tpr

    # Exact scikit-learn Average Precision (AUPRC)
    last_ind = len(tps) - 1
    for i, tp in enumerate(tps):
        if tp == total_pos:
            last_ind = i
            break

    auprc = 0.0
    prev_rec = 0.0
    for k in range(last_ind + 1):
        tp = tps[k]
        fp = fps[k]
        rec = tp / total_pos
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        auprc += (rec - prev_rec) * prec
        prev_rec = rec

    return {
        "auroc": round(float(auroc), 4),
        "auprc": round(float(auprc), 4),
        "brier": brier,
        "ece": ece,
    }


def find_best_f1_threshold(y_true: Sequence[int], y_prob: Sequence[float], clip_extremes: bool = True) -> Tuple[float, float]:
    """Return ``(best_threshold, best_f1)`` matching ``precision_recall_curve`` in notebooks."""
    n = len(y_true)
    if n == 0 or not all(math.isfinite(p) for p in y_prob):
        return 0.5, float("nan")
    yp_clipped = [_clip_prob(float(p)) for p in y_prob] if clip_extremes else y_prob
    fps, tps, thresholds = _binary_clf_curve(y_true, yp_clipped)
    total_pos = tps[-1]
    total_neg = fps[-1]
    if total_pos == 0 or total_neg == 0:
        return 0.5, float("nan")

    last_ind = len(tps) - 1
    for i, tp in enumerate(tps):
        if tp == total_pos:
            last_ind = i
            break

    best_f1 = -1.0
    best_thr = 0.5
    # Iterate in ascending threshold order (matching sklearn precision_recall_curve slice(last_ind, None, -1))
    for k in range(last_ind, -1, -1):
        tp = tps[k]
        fp = fps[k]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / total_pos
        denom = max(prec + rec, 1e-12)
        f1 = (2.0 * prec * rec) / denom
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thresholds[k]

    if best_f1 < 0.0:
        return 0.5, 0.0
    return float(best_thr), float(best_f1)


def find_youdens_j_threshold(y_true: Sequence[int], y_prob: Sequence[float], clip_extremes: bool = True) -> float:
    """Find probability cutoff maximizing Youden's J (Sensitivity + Specificity - 1)."""
    n = len(y_true)
    if n == 0 or not all(math.isfinite(p) for p in y_prob):
        return 0.5
    yp_clipped = [_clip_prob(float(p)) for p in y_prob] if clip_extremes else y_prob
    fps, tps, thresholds = _binary_clf_curve(y_true, yp_clipped)
    total_pos = tps[-1]
    total_neg = fps[-1]
    if total_pos == 0 or total_neg == 0:
        return 0.5

    best_j = -2.0
    best_thr = 0.5
    for fp, tp, thr in zip(fps, tps, thresholds):
        if not math.isfinite(thr):
            continue
        tpr = tp / total_pos
        fpr = fp / total_neg
        j_val = tpr - fpr
        if j_val > best_j:
            best_j = j_val
            best_thr = thr
    return float(best_thr)


def compute_confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    """Compute integer TP, FP, TN, FN counts with exact length & binary domain check."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch between y_true ({len(y_true)}) and y_pred ({len(y_pred)}).")
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1:
            if yp == 1:
                tp += 1
            else:
                fn += 1
        elif yt == 0:
            if yp == 1:
                fp += 1
            else:
                tn += 1
        else:
            raise ValueError(f"y_true must be 0 or 1, got {yt!r}")
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def compute_derived_from_counts(tp: int, fp: int, tn: int, fn: int) -> Dict[str, float]:
    """Compute standard clinical/ML binary metrics safely from integer TP, FP, TN, FN.

    Uses Python arbitrary-precision ints / 64-bit floats so MCC never overflows.
    """
    tp_i, fp_i, tn_i, fn_i = int(tp), int(fp), int(tn), int(fn)
    if min(tp_i, fp_i, tn_i, fn_i) < 0:
        raise ValueError(f"Confusion matrix counts must be non-negative: {(tp_i, fp_i, tn_i, fn_i)}")

    total = tp_i + fp_i + tn_i + fn_i
    if total == 0:
        return {
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "ppv": float("nan"),
            "npv": float("nan"),
            "f1": float("nan"),
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "mcc": float("nan"),
            "youdens_j": float("nan"),
        }

    pos = tp_i + fn_i
    neg = tn_i + fp_i
    pred_pos = tp_i + fp_i
    pred_neg = tn_i + fn_i

    sens = (tp_i / pos) if pos > 0 else float("nan")
    spec = (tn_i / neg) if neg > 0 else float("nan")
    ppv = (tp_i / pred_pos) if pred_pos > 0 else 0.0
    npv = (tn_i / pred_neg) if pred_neg > 0 else 0.0
    f1 = (2.0 * tp_i / (2 * tp_i + fp_i + fn_i)) if (2 * tp_i + fp_i + fn_i) > 0 else 0.0
    acc = (tp_i + tn_i) / total

    if not math.isnan(sens) and not math.isnan(spec):
        bal_acc = 0.5 * (sens + spec)
        youdens_j = sens + spec - 1.0
    else:
        bal_acc = float("nan")
        youdens_j = float("nan")

    mcc_denom_sq = float(pred_pos) * float(pos) * float(neg) * float(pred_neg)
    if mcc_denom_sq > 0.0:
        mcc = float(tp_i * tn_i - fp_i * fn_i) / math.sqrt(mcc_denom_sq)
    else:
        mcc = 0.0

    def _r(val: float, ndigits: int = 4) -> float:
        return round(float(val), ndigits) if not math.isnan(val) else float("nan")

    return {
        "sensitivity": _r(sens),
        "specificity": _r(spec),
        "ppv": _r(ppv),
        "npv": _r(npv),
        "f1": _r(f1),
        "accuracy": _r(acc),
        "balanced_accuracy": _r(bal_acc),
        "mcc": _r(mcc),
        "youdens_j": _r(youdens_j),
    }


def compute_oof_thresholds_by_fold(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    folds: Sequence[int],
    mode: str = "best_f1",
    clip_extremes: bool = True,
) -> Dict[int, float]:
    """Compute leak-free out-of-fold thresholds: fit on ``folds != f``, apply to ``folds == f``."""
    if mode not in ("best_f1", "youdens_j"):
        raise ValueError(f"Unsupported threshold mode: {mode!r}")

    unique_folds = sorted(set(int(f) for f in folds))
    thresholds: Dict[int, float] = {}
    for f in unique_folds:
        yt_tr = [yt for yt, fl in zip(y_true, folds) if fl != f]
        yp_tr = [yp for yp, fl in zip(y_prob, folds) if fl != f]
        if not yt_tr:
            yt_tr = list(y_true)
            yp_tr = list(y_prob)
        if mode == "best_f1":
            thr, _ = find_best_f1_threshold(yt_tr, yp_tr, clip_extremes)
            thresholds[f] = thr
        else:
            thresholds[f] = find_youdens_j_threshold(yt_tr, yp_tr, clip_extremes)
    return thresholds


def parse_experiment_name(experiment: str) -> Dict[str, str]:
    """Parse ``<dataset>__<TRACK>`` into structured cohort/task/language/reference metadata."""
    if "__" not in experiment:
        raise ValueError(f"Invalid experiment identifier (missing '__'): {experiment!r}")
    dataset, track = experiment.split("__", 1)

    if dataset.startswith("p12_"):
        cohort = "US_PhysioNet2012"
        task = dataset.replace("p12_", "", 1)
    elif dataset.startswith("vitaldb_"):
        cohort = "KR_SNUH_VitalDB"
        task = dataset.replace("vitaldb_", "", 1)
    else:
        cohort = "UNKNOWN"
        task = dataset

    if track == "GENHPF":
        lang_axis = "EN"
        ref_axis = "GENHPF"
    elif track.startswith("KO_EN_"):
        lang_axis = "KO_EN"
        ref_axis = track.replace("KO_EN_", "", 1)
    elif track.startswith("EN_"):
        lang_axis = "EN"
        ref_axis = track.replace("EN_", "", 1)
    else:
        lang_axis = "UNKNOWN"
        ref_axis = track

    return {
        "dataset": dataset,
        "cohort": cohort,
        "task": task,
        "track": track,
        "lang_axis": lang_axis,
        "ref_axis": ref_axis,
    }


def _mean(vals: Sequence[float]) -> float:
    return statistics.fmean(vals) if vals else float("nan")


def _sd(vals: Sequence[float]) -> float:
    return statistics.stdev(vals) if len(vals) > 1 else 0.0


def load_experiment_entries(results_dir: Path, genhpf: bool) -> List[Dict[str, Any]]:
    if genhpf:
        entries = []
        for model in MODEL_ORDER:
            for dataset in DATASET_ORDER:
                experiment = f"{dataset}__GENHPF"
                run_dir = Path(model) / experiment
                if not (results_dir / model / f"metrics_{model}_{experiment}.json").is_file():
                    continue
                for fold in range(5):
                    entries.append({
                        "model": model, "experiment": experiment, "required": False, "fold": fold,
                        "oof": run_dir / f"oof_fold{fold}.csv", "meta": run_dir / f"meta_fold{fold}.json",
                    })
        if not entries:
            raise FileNotFoundError(f"No completed five-fold GenHPF metrics found under {results_dir}")
        return entries

    manifest_path = results_dir / "CHECKPOINTS.json"
    with manifest_path.open(encoding="utf-8") as stream:
        entries = json.load(stream).get("matched", [])
    if not entries:
        raise ValueError(f"No matched entries found in {manifest_path}")
    return entries


def build_master_tables(
    results_dir: Path, verify_hashes: bool = True, genhpf: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build experiment and fold tables from either the archive manifest or GenHPF OOFs."""
    matched_entries = load_experiment_entries(results_dir, genhpf)
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for entry in matched_entries:
        key = (str(entry["model"]), str(entry["experiment"]))
        grouped.setdefault(key, []).append(entry)

    sorted_keys = sorted(
        grouped.keys(),
        key=lambda k: (
            MODEL_ORDER.get(k[0], 99),
            DATASET_ORDER.get(k[1].split("__")[0], 99),
            TRACK_ORDER.get(k[1].split("__")[1], 99),
            k[0],
            k[1],
        ),
    )

    experiment_rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []

    for model_key, experiment in sorted_keys:
        entries = sorted(grouped[(model_key, experiment)], key=lambda x: int(x["fold"]))
        exp_info = parse_experiment_name(experiment)
        dataset = exp_info["dataset"]
        track = exp_info["track"]
        is_required = bool(entries[0]["required"])
        folds_list = [int(e["fold"]) for e in entries]

        metrics_json_path = results_dir / model_key / f"metrics_{model_key}_{experiment}.json"
        pooled_oof_path = results_dir / model_key / f"oof_{model_key}_{experiment}.csv"
        if not metrics_json_path.is_file():
            raise FileNotFoundError(f"Missing metrics JSON: {metrics_json_path}")
        if not pooled_oof_path.is_file():
            raise FileNotFoundError(f"Missing pooled OOF CSV: {pooled_oof_path}")

        with metrics_json_path.open("r", encoding="utf-8") as f:
            metrics_meta = json.load(f)
        if genhpf and (
            metrics_meta["model_key"] != model_key or metrics_meta["dataset"] != dataset
            or metrics_meta["track"] != track or metrics_meta["text_col"] != "text_genhpf"
            or sorted(metrics_meta["folds_run"]) != list(range(5)) or not metrics_meta["platt_applied"]
        ):
            raise ValueError(f"Unexpected GenHPF experiment metadata: {metrics_json_path}")
        pooled_records = read_oof_csv(pooled_oof_path, has_platt=True)

        fold_records_map: Dict[int, List[Dict[str, Any]]] = {}
        fold_metas: Dict[int, Dict[str, Any]] = {}
        for entry in entries:
            fold_id = int(entry["fold"])
            fold_oof_path = results_dir / Path(entry["oof"])
            fold_meta_path = results_dir / Path(entry["meta"])
            if not fold_oof_path.is_file():
                raise FileNotFoundError(f"Missing fold OOF CSV: {fold_oof_path}")
            if not fold_meta_path.is_file():
                raise FileNotFoundError(f"Missing fold meta JSON: {fold_meta_path}")

            if verify_hashes and not genhpf:
                actual_oof_sha = sha256_file(fold_oof_path)
                if actual_oof_sha != entry["oof_sha256"]:
                    raise ValueError(
                        f"SHA-256 mismatch for {fold_oof_path}: "
                        f"expected {entry['oof_sha256']}, got {actual_oof_sha}"
                    )
                actual_meta_sha = sha256_file(fold_meta_path)
                if actual_meta_sha != entry["meta_sha256"]:
                    raise ValueError(
                        f"SHA-256 mismatch for {fold_meta_path}: "
                        f"expected {entry['meta_sha256']}, got {actual_meta_sha}"
                    )

            fold_records_map[fold_id] = read_oof_csv(fold_oof_path, has_platt=False)
            with fold_meta_path.open("r", encoding="utf-8") as mf:
                fold_metas[fold_id] = json.load(mf)
            if genhpf and verify_hashes:
                expected_hash = fold_metas[fold_id].get("oof_sha256")
                if expected_hash and expected_hash != sha256_file(fold_oof_path):
                    raise ValueError(f"Fold OOF checksum mismatch: {fold_oof_path}")

        pooled_folds = sorted(set(r["fold"] for r in pooled_records))
        if pooled_folds != folds_list:
            raise ValueError(
                f"Fold mismatch in {pooled_oof_path}: pooled has {pooled_folds}, "
                f"expected folds {folds_list}"
            )
        expected_rows = sum(len(recs) for recs in fold_records_map.values())
        if len(pooled_records) != expected_rows:
            raise ValueError(
                f"Row count mismatch in {pooled_oof_path}: pooled={len(pooled_records)}, "
                f"sum(folds)={expected_rows}"
            )

        if genhpf:
            by_patient = {row["patient_id"]: row for rows in fold_records_map.values() for row in rows}
            if len(by_patient) != expected_rows or len({r["patient_id"] for r in pooled_records}) != expected_rows:
                raise ValueError(f"Duplicate patient identifiers in {experiment}")
            for row in pooled_records:
                fold_row = by_patient.get(row["patient_id"])
                if fold_row is None or any(row[k] != v for k, v in fold_row.items()):
                    raise ValueError(f"Pooled predictions differ from their saved fold: {pooled_oof_path}")

        y_true_all = [r["y_true"] for r in pooled_records]
        y_prob_all = [r["y_prob"] for r in pooled_records]
        y_platt_all = [r["y_prob_platt"] for r in pooled_records]
        folds_all = [r["fold"] for r in pooled_records]
        icu_all = [r["icu_flag"] for r in pooled_records]

        thr_raw_f1_map = compute_oof_thresholds_by_fold(y_true_all, y_prob_all, folds_all, mode="best_f1", clip_extremes=not genhpf)
        thr_raw_youden_map = compute_oof_thresholds_by_fold(y_true_all, y_prob_all, folds_all, mode="youdens_j", clip_extremes=not genhpf)
        thr_platt_f1_map = compute_oof_thresholds_by_fold(y_true_all, y_platt_all, folds_all, mode="best_f1", clip_extremes=not genhpf)

        pred_raw_f1_all = [1 if yp >= thr_raw_f1_map[fl] else 0 for yp, fl in zip(y_prob_all, folds_all)]
        pred_raw_youden_all = [1 if yp >= thr_raw_youden_map[fl] else 0 for yp, fl in zip(y_prob_all, folds_all)]
        pred_platt_f1_all = [1 if ypl >= thr_platt_f1_map[fl] else 0 for ypl, fl in zip(y_platt_all, folds_all)]
        pred_raw_05_all = [1 if yp >= 0.5 else 0 for yp in y_prob_all]
        pred_platt_05_all = [1 if ypl >= 0.5 else 0 for ypl in y_platt_all]

        exp_fold_aurocs: List[float] = []
        exp_fold_auprcs: List[float] = []
        sum_tp_check = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}

        for entry in entries:
            f_id = int(entry["fold"])
            idxs_f = [i for i, fl in enumerate(folds_all) if fl == f_id]
            yt_f = [y_true_all[i] for i in idxs_f]
            yp_f = [y_prob_all[i] for i in idxs_f]
            ypl_f = [y_platt_all[i] for i in idxs_f]
            icu_f = [icu_all[i] for i in idxs_f]
            f_meta = fold_metas[f_id]

            f_csv_recs = fold_records_map[f_id]
            if len(yt_f) != len(f_csv_recs) or sum(yt_f) != sum(r["y_true"] for r in f_csv_recs):
                raise ValueError(f"Fold {f_id} slice mismatch for {model_key}/{experiment}")

            curve_raw_f = compute_curve_and_cal_metrics(yt_f, yp_f, clip_extremes=not genhpf)
            curve_platt_f = compute_curve_and_cal_metrics(yt_f, ypl_f, clip_extremes=not genhpf)
            in_fold_thr_calc, in_fold_f1_calc = find_best_f1_threshold(yt_f, yp_f, clip_extremes=not genhpf)

            # Cross-verify stdlib curve/F1 formulas against sklearn meta_fold{k}.json
            m_stored = f_meta["metrics"]
            if (
                abs(curve_raw_f["auroc"] - float(m_stored["auroc"])) > 1e-4
                or abs(curve_raw_f["auprc"] - float(m_stored["auprc"])) > 1e-4
                or abs(curve_raw_f["brier"] - float(m_stored["brier"])) > 1e-4
                or abs(curve_raw_f["ece"] - float(m_stored["ece"])) > 1e-4
                or abs(round(in_fold_f1_calc, 4) - float(m_stored["best_f1"])) > 1e-4
                or abs(round(in_fold_thr_calc, 4) - float(m_stored["best_threshold"])) > 1e-4
            ):
                raise ValueError(
                    f"Fold {f_id} metric verification failed vs meta JSON for {model_key}/{experiment}: "
                    f"computed={curve_raw_f}, f1={round(in_fold_f1_calc, 4)}@{round(in_fold_thr_calc, 4)} "
                    f"vs stored={m_stored}"
                )

            if not math.isnan(curve_raw_f["auroc"]):
                exp_fold_aurocs.append(curve_raw_f["auroc"])
            if not math.isnan(curve_raw_f["auprc"]):
                exp_fold_auprcs.append(curve_raw_f["auprc"])

            pred_f1_f = [pred_raw_f1_all[i] for i in idxs_f]
            pred_youden_f = [pred_raw_youden_all[i] for i in idxs_f]
            pred_raw05_f = [pred_raw_05_all[i] for i in idxs_f]
            pred_platt05_f = [pred_platt_05_all[i] for i in idxs_f]

            cm_f1 = compute_confusion_counts(yt_f, pred_f1_f)
            der_f1 = compute_derived_from_counts(**cm_f1)
            cm_youden = compute_confusion_counts(yt_f, pred_youden_f)
            cm_raw05 = compute_confusion_counts(yt_f, pred_raw05_f)
            cm_platt05 = compute_confusion_counts(yt_f, pred_platt05_f)

            for k_cm in ("tp", "fp", "tn", "fn"):
                sum_tp_check[k_cm] += cm_f1[k_cm]

            icu_idxs_f = [j for j, flag in enumerate(icu_f) if flag == 1]
            has_icu_sub_f = 0 < len(icu_idxs_f) < len(yt_f)
            if has_icu_sub_f:
                yt_icu_f = [yt_f[j] for j in icu_idxs_f]
                yp_icu_f = [yp_f[j] for j in icu_idxs_f]
                pr_icu_f = [pred_f1_f[j] for j in icu_idxs_f]
                icu_curve_f = compute_curve_and_cal_metrics(yt_icu_f, yp_icu_f, clip_extremes=not genhpf)
                icu_cm_f = compute_confusion_counts(yt_icu_f, pr_icu_f)
                icu_n_f: Optional[int] = len(yt_icu_f)
                icu_pos_f: Optional[int] = sum(yt_icu_f)
                icu_auroc_f: Optional[float] = icu_curve_f["auroc"]
                icu_auprc_f: Optional[float] = icu_curve_f["auprc"]
                icu_tp_f: Optional[int] = icu_cm_f["tp"]
                icu_fp_f: Optional[int] = icu_cm_f["fp"]
                icu_tn_f: Optional[int] = icu_cm_f["tn"]
                icu_fn_f: Optional[int] = icu_cm_f["fn"]
            else:
                icu_n_f = None
                icu_pos_f = None
                icu_auroc_f = None
                icu_auprc_f = None
                icu_tp_f = None
                icu_fp_f = None
                icu_tn_f = None
                icu_fn_f = None

            n_f = len(yt_f)
            pos_f = sum(yt_f)
            neg_f = n_f - pos_f

            fold_rows.append(
                {
                    "model": model_key,
                    "model_display": MODEL_DISPLAY_NAMES.get(model_key, model_key),
                    "hf_model_id": metrics_meta.get("hf_model_id", ""),
                    "experiment": experiment,
                    "cohort": exp_info["cohort"],
                    "dataset": dataset,
                    "task": exp_info["task"],
                    "track": track,
                    "lang_axis": exp_info["lang_axis"],
                    "ref_axis": exp_info["ref_axis"],
                    "text_col": metrics_meta.get("text_col", ""),
                    "fold": f_id,
                    "is_required": is_required,
                    "has_checkpoint": not genhpf,
                    "checkpoint_archive": entry.get("archive"),
                    "checkpoint_entry": entry.get("checkpoint_entry"),
                    "checkpoint_bytes": int(entry["checkpoint_bytes"]) if not genhpf else None,
                    "checkpoint_zip_crc32": entry.get("checkpoint_zip_crc32"),
                    "best_epoch": int(f_meta["best_epoch"]),
                    "pos_weight": float(f_meta["pos_weight"]),
                    "elapsed_sec": float(f_meta["elapsed_sec"]),
                    "n": n_f,
                    "pos": pos_f,
                    "neg": neg_f,
                    "pos_rate_pct": round(100.0 * pos_f / n_f, 4) if n_f > 0 else float("nan"),
                    "auroc": curve_raw_f["auroc"],
                    "auprc": curve_raw_f["auprc"],
                    "brier_raw": curve_raw_f["brier"],
                    "ece_raw": curve_raw_f["ece"],
                    "brier_platt": curve_platt_f["brier"],
                    "ece_platt": curve_platt_f["ece"],
                    "thr_oof_best_f1": round(thr_raw_f1_map[f_id], 4),
                    "tp": cm_f1["tp"],
                    "fp": cm_f1["fp"],
                    "tn": cm_f1["tn"],
                    "fn": cm_f1["fn"],
                    **der_f1,
                    "in_fold_best_f1": float(m_stored["best_f1"]),
                    "in_fold_best_threshold": float(m_stored["best_threshold"]),
                    "thr_oof_youden": round(thr_raw_youden_map[f_id], 4),
                    "tp_youden": cm_youden["tp"],
                    "fp_youden": cm_youden["fp"],
                    "tn_youden": cm_youden["tn"],
                    "fn_youden": cm_youden["fn"],
                    "tp_raw_05": cm_raw05["tp"],
                    "fp_raw_05": cm_raw05["fp"],
                    "tn_raw_05": cm_raw05["tn"],
                    "fn_raw_05": cm_raw05["fn"],
                    "tp_platt_05": cm_platt05["tp"],
                    "fp_platt_05": cm_platt05["fp"],
                    "tn_platt_05": cm_platt05["tn"],
                    "fn_platt_05": cm_platt05["fn"],
                    "icu_n": icu_n_f,
                    "icu_pos": icu_pos_f,
                    "icu_auroc": icu_auroc_f,
                    "icu_auprc": icu_auprc_f,
                    "icu_tp": icu_tp_f,
                    "icu_fp": icu_fp_f,
                    "icu_tn": icu_tn_f,
                    "icu_fn": icu_fn_f,
                }
            )

        oof_curve_raw = compute_curve_and_cal_metrics(y_true_all, y_prob_all, clip_extremes=not genhpf)
        oof_curve_platt = compute_curve_and_cal_metrics(y_true_all, y_platt_all, clip_extremes=not genhpf)

        # Cross-verify experiment OOF metrics (both raw and Platt) against metrics_*.json
        stored_raw = metrics_meta["oof_metrics_raw"]
        stored_platt = metrics_meta["oof_metrics_platt"]
        for label_chk, calc_d, ref_d in (
            ("raw", oof_curve_raw, stored_raw),
            ("platt", oof_curve_platt, stored_platt),
        ):
            for m_key in ("auroc", "auprc", "brier", "ece"):
                if abs(calc_d[m_key] - float(ref_d[m_key])) > 1e-4:
                    raise ValueError(
                        f"OOF {label_chk}.{m_key} mismatch vs {metrics_json_path.name}: "
                        f"computed={calc_d[m_key]} vs stored={ref_d[m_key]}"
                    )

        exp_cm_f1 = compute_confusion_counts(y_true_all, pred_raw_f1_all)
        if exp_cm_f1 != sum_tp_check:
            raise AssertionError(
                f"Additivity check failed for {model_key}/{experiment}: {exp_cm_f1} != {sum_tp_check}"
            )
        exp_der_f1 = compute_derived_from_counts(**exp_cm_f1)

        exp_cm_youden = compute_confusion_counts(y_true_all, pred_raw_youden_all)
        exp_der_youden = compute_derived_from_counts(**exp_cm_youden)
        exp_cm_raw05 = compute_confusion_counts(y_true_all, pred_raw_05_all)
        exp_cm_platt05 = compute_confusion_counts(y_true_all, pred_platt_05_all)
        exp_cm_platt_f1 = compute_confusion_counts(y_true_all, pred_platt_f1_all)

        ci_meta: Mapping[str, Sequence[float]] = metrics_meta.get("oof_bootstrap_ci95", {})
        auroc_ci = ci_meta.get("auroc_ci95", [float("nan"), float("nan")])
        auprc_ci = ci_meta.get("auprc_ci95", [float("nan"), float("nan")])

        icu_idxs_all = [i for i, flag in enumerate(icu_all) if flag == 1]
        has_icu_sub = 0 < len(icu_idxs_all) < len(y_true_all)
        if has_icu_sub:
            yt_icu_all = [y_true_all[i] for i in icu_idxs_all]
            yp_icu_all = [y_prob_all[i] for i in icu_idxs_all]
            pr_icu_all = [pred_raw_f1_all[i] for i in icu_idxs_all]
            icu_curve_all = compute_curve_and_cal_metrics(yt_icu_all, yp_icu_all, clip_extremes=not genhpf)
            icu_cm_all = compute_confusion_counts(yt_icu_all, pr_icu_all)
            icu_n_all: Optional[int] = len(yt_icu_all)
            icu_pos_all: Optional[int] = sum(yt_icu_all)
            icu_neg_all: Optional[int] = icu_n_all - icu_pos_all
            icu_auroc_all: Optional[float] = icu_curve_all["auroc"]
            icu_auprc_all: Optional[float] = icu_curve_all["auprc"]
            icu_tp_all: Optional[int] = icu_cm_all["tp"]
            icu_fp_all: Optional[int] = icu_cm_all["fp"]
            icu_tn_all: Optional[int] = icu_cm_all["tn"]
            icu_fn_all: Optional[int] = icu_cm_all["fn"]
        else:
            icu_n_all = None
            icu_pos_all = None
            icu_neg_all = None
            icu_auroc_all = None
            icu_auprc_all = None
            icu_tp_all = None
            icu_fp_all = None
            icu_tn_all = None
            icu_fn_all = None

        tok_meta: Mapping[str, Any] = metrics_meta.get("tokenization", {})
        n_total = len(y_true_all)
        pos_total = sum(y_true_all)
        neg_total = n_total - pos_total

        thr_f1_vals = [thr_raw_f1_map[f] for f in folds_list]
        thr_youden_vals = [thr_raw_youden_map[f] for f in folds_list]

        experiment_rows.append(
            {
                "model": model_key,
                "model_display": MODEL_DISPLAY_NAMES.get(model_key, model_key),
                "hf_model_id": metrics_meta.get("hf_model_id", ""),
                "experiment": experiment,
                "cohort": exp_info["cohort"],
                "dataset": dataset,
                "task": exp_info["task"],
                "track": track,
                "lang_axis": exp_info["lang_axis"],
                "ref_axis": exp_info["ref_axis"],
                "text_col": metrics_meta.get("text_col", ""),
                "is_required": is_required,
                "has_all_checkpoints": not genhpf,
                "n_folds": len(folds_list),
                "folds_included": ",".join(str(f) for f in folds_list),
                "n": n_total,
                "pos": pos_total,
                "neg": neg_total,
                "pos_rate_pct": round(100.0 * pos_total / n_total, 4) if n_total > 0 else float("nan"),
                "oof_auroc": oof_curve_raw["auroc"],
                "auroc_ci95_low": float(auroc_ci[0]),
                "auroc_ci95_high": float(auroc_ci[1]),
                "oof_auprc": oof_curve_raw["auprc"],
                "auprc_ci95_low": float(auprc_ci[0]),
                "auprc_ci95_high": float(auprc_ci[1]),
                "fold_auroc_mean": round(_mean(exp_fold_aurocs), 4) if exp_fold_aurocs else float("nan"),
                "fold_auroc_sd": round(_sd(exp_fold_aurocs), 4),
                "fold_auprc_mean": round(_mean(exp_fold_auprcs), 4) if exp_fold_auprcs else float("nan"),
                "fold_auprc_sd": round(_sd(exp_fold_auprcs), 4),
                "brier_raw": oof_curve_raw["brier"],
                "ece_raw": oof_curve_raw["ece"],
                "thr_oof_best_f1_mean": round(_mean(thr_f1_vals), 4),
                "thr_oof_best_f1_sd": round(_sd(thr_f1_vals), 4),
                "tp": exp_cm_f1["tp"],
                "fp": exp_cm_f1["fp"],
                "tn": exp_cm_f1["tn"],
                "fn": exp_cm_f1["fn"],
                **exp_der_f1,
                "thr_oof_youden_mean": round(_mean(thr_youden_vals), 4),
                "tp_youden": exp_cm_youden["tp"],
                "fp_youden": exp_cm_youden["fp"],
                "tn_youden": exp_cm_youden["tn"],
                "fn_youden": exp_cm_youden["fn"],
                "f1_youden": exp_der_youden["f1"],
                "youdens_j_at_youden": exp_der_youden["youdens_j"],
                "tp_raw_05": exp_cm_raw05["tp"],
                "fp_raw_05": exp_cm_raw05["fp"],
                "tn_raw_05": exp_cm_raw05["tn"],
                "fn_raw_05": exp_cm_raw05["fn"],
                "platt_applied": bool(metrics_meta.get("platt_applied", True)),
                "oof_auroc_platt": oof_curve_platt["auroc"],
                "oof_auprc_platt": oof_curve_platt["auprc"],
                "brier_platt": oof_curve_platt["brier"],
                "ece_platt": oof_curve_platt["ece"],
                "tp_platt_05": exp_cm_platt05["tp"],
                "fp_platt_05": exp_cm_platt05["fp"],
                "tn_platt_05": exp_cm_platt05["tn"],
                "fn_platt_05": exp_cm_platt05["fn"],
                "tp_platt_best_f1": exp_cm_platt_f1["tp"],
                "fp_platt_best_f1": exp_cm_platt_f1["fp"],
                "tn_platt_best_f1": exp_cm_platt_f1["tn"],
                "fn_platt_best_f1": exp_cm_platt_f1["fn"],
                "icu_n": icu_n_all,
                "icu_pos": icu_pos_all,
                "icu_neg": icu_neg_all,
                "icu_auroc": icu_auroc_all,
                "icu_auprc": icu_auprc_all,
                "icu_tp": icu_tp_all,
                "icu_fp": icu_fp_all,
                "icu_tn": icu_tn_all,
                "icu_fn": icu_fn_all,
                "mean_tokens": tok_meta.get("mean_tokens"),
                "p95_tokens": tok_meta.get("p95_tokens"),
                "max_tokens": tok_meta.get("max_tokens"),
                "truncated_pct": tok_meta.get("truncated_pct"),
                "unk_rate_pct": tok_meta.get("unk_rate_pct"),
            }
        )

    return experiment_rows, fold_rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export 5-Fold OOF test metrics & confusion tables to master CSV files."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Path to ehr-serialization-benchmark/results directory (default: ../results).",
    )
    parser.add_argument(
        "--experiment-csv",
        type=Path,
        default=None,
        help="Destination path for experiment summary CSV (default: <results-dir>/master_experiment_metrics.csv).",
    )
    parser.add_argument(
        "--fold-csv",
        type=Path,
        default=None,
        help="Destination path for fold-level CSV (default: <results-dir>/master_fold_metrics.csv).",
    )
    parser.add_argument(
        "--genhpf", action="store_true",
        help="Read completed GenHPF OOF predictions directly from --results-dir (default: ../outputs).",
    )
    parser.add_argument(
        "--skip-hash-verify",
        action="store_true",
        help="Skip SHA-256 verification against CHECKPOINTS.json.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    results_dir = (args.results_dir or root / ("outputs" if args.genhpf else "results")).resolve()
    suffix = "_genhpf" if args.genhpf else ""
    exp_csv = (args.experiment_csv or (results_dir / f"master_experiment_metrics{suffix}.csv")).resolve()
    fold_csv = (args.fold_csv or (results_dir / f"master_fold_metrics{suffix}.csv")).resolve()

    exp_rows, fold_rows = build_master_tables(
        results_dir=results_dir,
        verify_hashes=not args.skip_hash_verify,
        genhpf=args.genhpf,
    )

    exp_bytes = atomic_write_rows_csv(exp_rows, exp_csv)
    fold_bytes = atomic_write_rows_csv(fold_rows, fold_csv)

    req_exp = sum(1 for r in exp_rows if r["is_required"])
    opt_exp = len(exp_rows) - req_exp
    req_folds = sum(1 for r in fold_rows if r["is_required"])
    opt_folds = len(fold_rows) - req_folds

    summary = {
        "experiment_csv": str(exp_csv),
        "experiment_rows": len(exp_rows),
        "experiment_cols": len(exp_rows[0]) if exp_rows else 0,
        "experiment_bytes": exp_bytes,
        "required_experiments": req_exp,
        "optional_experiments": opt_exp,
        "fold_csv": str(fold_csv),
        "fold_rows": len(fold_rows),
        "fold_cols": len(fold_rows[0]) if fold_rows else 0,
        "fold_bytes": fold_bytes,
        "required_folds": req_folds,
        "optional_folds": opt_folds,
        "sha256_verified": not args.skip_hash_verify and not args.genhpf,  # archive manifest
        "input_mode": "genhpf_oof" if args.genhpf else "checkpoint_manifest",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
