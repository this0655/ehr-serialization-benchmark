"""Merge PhysioNet/CinC Challenge 2012 tar.gz archives into clean CSV datasets.

Reads ``set-a.tar.gz``, ``set-b.tar.gz``, ``Outcomes-a.txt``, and ``Outcomes-b.txt``
directly from disk without extracting 8,000 individual ``.txt`` files, and writes
three structured CSV files into ``data/physionet2012/processed/``:

1. ``patients.csv`` (8,000 rows):
   Static admission descriptors (00:00) + ``split`` + outcome labels.
2. ``timeseries.csv`` (~3.5M rows):
   Full 48-hour time-series measurements for all 37 dynamic variables
   (long format: ``RecordID,split,Time,Time_min,Parameter,Value``).
3. ``summary_wide.csv`` (8,000 rows):
   One row per patient combining ``patients.csv`` with per-variable summary
   statistics (``first``, ``last``, ``mean``, ``min``, ``max``, ``count``)
   across all time-series parameters.

Missing-value policy:
- Replaces the PhysioNet ``-1`` sentinel with empty CSV cells (``NaN``) for all
  clinical measurements (static descriptors + time-series values) and for
  ``SAPS-I``, ``SOFA``, and ``Length_of_stay`` in outcomes.
- Preserves ``Survival == -1`` as-is because PhysioNet 2012 defines ``-1`` as
  "survived beyond observation window" rather than missing.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


WRITE_BUFFER_BYTES = 4 * 1024 * 1024


STATIC_ONLY_PARAMS = frozenset({"RecordID", "Age", "Gender", "Height", "ICUType"})
STATIC_DESCRIPTOR_COLS = ("Age", "Gender", "Height", "Weight", "ICUType")
OUTCOME_COLS = (
    "SAPS-I",
    "SOFA",
    "Length_of_stay",
    "Survival",
    "In-hospital_death",
)
OUTCOME_MINUS_ONE_IS_NAN = frozenset({"SAPS-I", "SOFA", "Length_of_stay"})

# Canonical 37 time-series variables in PhysioNet Challenge 2012
KNOWN_TIMESERIES_PARAMS = (
    "ALP",
    "ALT",
    "AST",
    "Albumin",
    "BUN",
    "Bilirubin",
    "Cholesterol",
    "Creatinine",
    "DiasABP",
    "FiO2",
    "GCS",
    "Glucose",
    "HCO3",
    "HCT",
    "HR",
    "K",
    "Lactate",
    "MAP",
    "MechVent",
    "Mg",
    "NIDiasABP",
    "NIMAP",
    "NISysABP",
    "Na",
    "PaCO2",
    "PaO2",
    "Platelets",
    "RespRate",
    "SaO2",
    "SysABP",
    "Temp",
    "TroponinI",
    "TroponinT",
    "Urine",
    "WBC",
    "Weight",
    "pH",
)


@dataclass
class RunningStats:
    """Online summary accumulator for one (patient, parameter) pair."""

    first_key: Tuple[int, int]
    first_val: float
    last_key: Tuple[int, int]
    last_val: float
    total: float
    min_val: float
    max_val: float
    count: int

    @classmethod
    def create(cls, time_min: int, row_idx: int, val: float) -> "RunningStats":
        key = (time_min, row_idx)
        return cls(
            first_key=key,
            first_val=val,
            last_key=key,
            last_val=val,
            total=val,
            min_val=val,
            max_val=val,
            count=1,
        )

    def update(self, time_min: int, row_idx: int, val: float) -> None:
        key = (time_min, row_idx)
        if key < self.first_key:
            self.first_key = key
            self.first_val = val
        if key >= self.last_key:
            self.last_key = key
            self.last_val = val
        self.total += val
        if val < self.min_val:
            self.min_val = val
        if val > self.max_val:
            self.max_val = val
        self.count += 1

    @property
    def mean(self) -> float:
        return self.total / self.count


def parse_time_to_minutes(time_str: str) -> int:
    """Convert ``HH:MM`` elapsed ICU timestamp to integer minutes."""
    parts = time_str.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Unexpected Time format: {time_str!r}")
    return int(parts[0]) * 60 + int(parts[1])


def parse_clinical_value(raw: str) -> Optional[float]:
    """Parse clinical numeric string and map ``-1`` sentinel to ``None`` (NaN)."""
    text = raw.strip()
    if not text:
        return None
    val = float(text)
    if math.isnan(val) or val == -1.0:
        return None
    return val


def fmt_num(val: Optional[float]) -> str:
    """Format optional float cleanly for CSV output (empty string for NaN)."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    if isinstance(val, int):
        return str(val)
    if val.is_integer():
        return str(int(val))
    return f"{val:.6g}"


def fmt_mean(val: Optional[float]) -> str:
    """Format mean value with 4 decimal precision (trimmed)."""
    if val is None or math.isnan(val):
        return ""
    return f"{val:.4f}".rstrip("0").rstrip(".")


def load_outcomes(outcomes_path: Path) -> Dict[int, Dict[str, str]]:
    """Load Outcomes-{a,b}.txt keyed by RecordID, mapping -1->'' on score/LOS cols."""
    outcomes: Dict[int, Dict[str, str]] = {}
    with outcomes_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = int(row["RecordID"].strip())
            cleaned: Dict[str, str] = {}
            for col in OUTCOME_COLS:
                val_str = row[col].strip()
                if col in OUTCOME_MINUS_ONE_IS_NAN and val_str in ("-1", "-1.0"):
                    cleaned[col] = ""
                else:
                    cleaned[col] = val_str
            outcomes[rid] = cleaned
    return outcomes


def process_split(
    tar_path: Path,
    outcomes_path: Path,
    split_name: str,
    ts_writer: csv.writer,
    patient_rows: List[Dict[str, str]],
    patient_stats: Dict[int, Dict[str, RunningStats]],
    discovered_ts_params: set[str],
    counters: Dict[str, int],
) -> None:
    """Stream one tar.gz archive (set-a or set-b) into timeseries.csv & memory stats."""
    outcomes = load_outcomes(outcomes_path)
    seen_in_split: set[int] = set()

    # Decompress the ~6 MB .tar.gz once into memory so sorted member extraction
    # uses O(1) random seeks instead of O(N^2) gzip stream rewinds.
    raw_tar_bytes = gzip.decompress(tar_path.read_bytes())
    with tarfile.open(fileobj=io.BytesIO(raw_tar_bytes), mode="r:") as tar:
        members = [
            m for m in tar.getmembers() if m.isfile() and m.name.endswith(".txt")
        ]
        members.sort(key=lambda m: int(Path(m.name).stem))

        for member in members:
            rid = int(Path(member.name).stem)
            if rid in seen_in_split:
                raise ValueError(f"Duplicate RecordID {rid} in {tar_path}")
            seen_in_split.add(rid)

            extracted = tar.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Failed to extract {member.name} from {tar_path}")

            static_vals: Dict[str, Optional[float]] = {
                k: None for k in STATIC_DESCRIPTOR_COLS
            }
            stats_for_patient: Dict[str, RunningStats] = {}

            text_stream = io.TextIOWrapper(extracted, encoding="utf-8", newline="")
            reader = csv.reader(text_stream)
            header = next(reader, None)
            if header != ["Time", "Parameter", "Value"]:
                raise ValueError(
                    f"Unexpected header {header!r} in {member.name} ({tar_path})"
                )

            for row_idx, row in enumerate(reader):
                if not row:
                    continue
                if len(row) != 3:
                    raise ValueError(
                        f"Malformed row {row!r} in {member.name} at line {row_idx + 2}"
                    )
                time_str, param, raw_val = row[0].strip(), row[1].strip(), row[2].strip()
                time_min = parse_time_to_minutes(time_str)
                counters["raw_rows"] += 1

                if param == "RecordID":
                    embedded_rid = int(float(raw_val))
                    if embedded_rid != rid:
                        raise ValueError(
                            f"RecordID mismatch: file={rid}, content={embedded_rid}"
                        )
                    continue

                val = parse_clinical_value(raw_val)
                if raw_val in ("-1", "-1.0"):
                    counters["minus_one_replaced"] += 1

                # Static descriptors at admission (00:00)
                if param in STATIC_ONLY_PARAMS:
                    if static_vals[param] is None and val is not None:
                        static_vals[param] = val
                    continue

                # Weight can appear both at 00:00 and dynamically during the 48h stay
                if param == "Weight" and time_min == 0 and static_vals["Weight"] is None:
                    if val is not None:
                        static_vals["Weight"] = val

                # Record dynamic measurement in timeseries.csv
                discovered_ts_params.add(param)
                ts_writer.writerow(
                    [
                        rid,
                        split_name,
                        time_str,
                        time_min,
                        param,
                        "" if val is None else raw_val,
                    ]
                )
                counters["ts_rows"] += 1

                if val is not None:
                    existing = stats_for_patient.get(param)
                    if existing is None:
                        stats_for_patient[param] = RunningStats.create(
                            time_min, row_idx, val
                        )
                    else:
                        existing.update(time_min, row_idx, val)

            if rid not in outcomes:
                raise KeyError(f"RecordID {rid} not found in {outcomes_path}")

            p_row: Dict[str, str] = {
                "RecordID": str(rid),
                "split": split_name,
                "Age": fmt_num(static_vals["Age"]),
                "Gender": fmt_num(static_vals["Gender"]),
                "Height": fmt_num(static_vals["Height"]),
                "Weight": fmt_num(static_vals["Weight"]),
                "ICUType": fmt_num(static_vals["ICUType"]),
            }
            p_row.update(outcomes[rid])
            patient_rows.append(p_row)
            patient_stats[rid] = stats_for_patient
            counters["patients"] += 1

    missing_from_tar = set(outcomes.keys()) - seen_in_split
    if missing_from_tar:
        raise ValueError(
            f"{len(missing_from_tar)} RecordIDs in {outcomes_path} missing from {tar_path}"
        )


def atomic_write_csv(
    dest_path: Path, fieldnames: Iterable[str], rows: Iterable[Dict[str, str]]
) -> None:
    """Write a CSV file atomically via a temporary sibling file."""
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with tmp_path.open(
        "w", encoding="utf-8", newline="", buffering=WRITE_BUFFER_BYTES
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, dest_path)


def merge_physionet2012(input_dir: Path, output_dir: Path) -> Dict[str, object]:
    """Run the full PhysioNet 2012 merge pipeline and return summary metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = [
        ("set-a", input_dir / "set-a.tar.gz", input_dir / "Outcomes-a.txt"),
        ("set-b", input_dir / "set-b.tar.gz", input_dir / "Outcomes-b.txt"),
    ]
    for _, tar_path, outcomes_path in splits:
        if not tar_path.exists():
            raise FileNotFoundError(f"Missing archive: {tar_path}")
        if not outcomes_path.exists():
            raise FileNotFoundError(f"Missing outcomes file: {outcomes_path}")

    patient_rows: List[Dict[str, str]] = []
    patient_stats: Dict[int, Dict[str, RunningStats]] = {}
    discovered_ts_params: set[str] = set()
    counters: Dict[str, int] = defaultdict(int)

    ts_path = output_dir / "timeseries.csv"
    ts_tmp_path = output_dir / "timeseries.csv.tmp"

    with ts_tmp_path.open(
        "w", encoding="utf-8", newline="", buffering=WRITE_BUFFER_BYTES
    ) as ts_file:
        ts_writer = csv.writer(ts_file)
        ts_writer.writerow(
            ["RecordID", "split", "Time", "Time_min", "Parameter", "Value"]
        )
        for split_name, tar_path, outcomes_path in splits:
            process_split(
                tar_path=tar_path,
                outcomes_path=outcomes_path,
                split_name=split_name,
                ts_writer=ts_writer,
                patient_rows=patient_rows,
                patient_stats=patient_stats,
                discovered_ts_params=discovered_ts_params,
                counters=counters,
            )
    os.replace(ts_tmp_path, ts_path)

    # Sort patient rows deterministically by (split, RecordID)
    patient_rows.sort(key=lambda r: (r["split"], int(r["RecordID"])))

    # 1. Write patients.csv
    patient_fieldnames = (
        ["RecordID", "split"] + list(STATIC_DESCRIPTOR_COLS) + list(OUTCOME_COLS)
    )
    patients_path = output_dir / "patients.csv"
    atomic_write_csv(patients_path, patient_fieldnames, patient_rows)

    # 2. Write summary_wide.csv
    ordered_ts_params = sorted(discovered_ts_params | set(KNOWN_TIMESERIES_PARAMS))
    stat_suffixes = ("first", "last", "mean", "min", "max", "count")
    summary_fieldnames = list(patient_fieldnames)
    for param in ordered_ts_params:
        for suffix in stat_suffixes:
            summary_fieldnames.append(f"{param}_{suffix}")

    summary_rows: List[Dict[str, str]] = []
    for p_row in patient_rows:
        rid = int(p_row["RecordID"])
        s_row = dict(p_row)
        stats_map = patient_stats[rid]
        for param in ordered_ts_params:
            st = stats_map.get(param)
            if st is None:
                s_row[f"{param}_first"] = ""
                s_row[f"{param}_last"] = ""
                s_row[f"{param}_mean"] = ""
                s_row[f"{param}_min"] = ""
                s_row[f"{param}_max"] = ""
                s_row[f"{param}_count"] = "0"
            else:
                s_row[f"{param}_first"] = fmt_num(st.first_val)
                s_row[f"{param}_last"] = fmt_num(st.last_val)
                s_row[f"{param}_mean"] = fmt_mean(st.mean)
                s_row[f"{param}_min"] = fmt_num(st.min_val)
                s_row[f"{param}_max"] = fmt_num(st.max_val)
                s_row[f"{param}_count"] = str(st.count)
        summary_rows.append(s_row)

    summary_path = output_dir / "summary_wide.csv"
    atomic_write_csv(summary_path, summary_fieldnames, summary_rows)

    deaths = sum(1 for r in patient_rows if r["In-hospital_death"] == "1")
    metadata = {
        "patients": counters["patients"],
        "deaths_inhosp": deaths,
        "death_rate_pct": round(100.0 * deaths / counters["patients"], 2)
        if counters["patients"]
        else 0.0,
        "raw_rows_read": counters["raw_rows"],
        "timeseries_rows": counters["ts_rows"],
        "minus_one_sentinels_replaced": counters["minus_one_replaced"],
        "static_descriptor_cols": list(STATIC_DESCRIPTOR_COLS),
        "outcome_cols": list(OUTCOME_COLS),
        "timeseries_param_count": len(ordered_ts_params),
        "timeseries_params": ordered_ts_params,
        "summary_wide_col_count": len(summary_fieldnames),
        "files": {
            "patients.csv": patients_path.stat().st_size,
            "timeseries.csv": ts_path.stat().st_size,
            "summary_wide.csv": summary_path.stat().st_size,
        },
    }

    # 3. Write processed/README.md for human & agent documentation
    readme_text = f"""# PhysioNet Challenge 2012 Processed CSVs

Generated from `set-a.tar.gz`, `set-b.tar.gz`, `Outcomes-a.txt`, and `Outcomes-b.txt`
(original archives remain untouched).

## Files

| File | Rows | Columns | Size | Purpose |
|---|---:|---:|---:|---|
| `patients.csv` | {metadata['patients']:,} | {len(patient_fieldnames)} | {metadata['files']['patients.csv'] / (1024**2):.2f} MB | Static admission descriptors (`00:00`) + `split` + outcomes (`In-hospital_death`) |
| `timeseries.csv` | {metadata['timeseries_rows']:,} | 6 | {metadata['files']['timeseries.csv'] / (1024**2):.2f} MB | Full 48h long-format time series (`RecordID,split,Time,Time_min,Parameter,Value`) for sequence models (`GenHPF`) |
| `summary_wide.csv` | {metadata['patients']:,} | {metadata['summary_wide_col_count']} | {metadata['files']['summary_wide.csv'] / (1024**2):.2f} MB | Patient-level wide table (`first/last/mean/min/max/count` per variable) for tabular (`XGBoost`) & text serialization (`bi-BERT`) |

## Cleaning & Notes

- **Missing sentinel (`-1`)**: Replaced `{metadata['minus_one_sentinels_replaced']:,}` occurrences of `-1` in clinical measurements (static + time-series) with empty cells (`NaN`), and mapped `-1` to `NaN` in `SAPS-I`, `SOFA`, and `Length_of_stay`.
- **`Survival` column**: `-1` is preserved as-is because PhysioNet 2012 defines `Survival == -1` as "no death recorded (survived)".
- **Cohort mortality**: {metadata['deaths_inhosp']:,} / {metadata['patients']:,} ({metadata['death_rate_pct']}%) in-hospital deaths.
- **Time-series parameters ({metadata['timeseries_param_count']})**: {", ".join(ordered_ts_params)}
"""
    readme_path = output_dir / "README.md"
    readme_tmp = output_dir / "README.md.tmp"
    readme_tmp.write_text(readme_text, encoding="utf-8")
    os.replace(readme_tmp, readme_path)

    return metadata


def main() -> None:
    default_input = (
        Path(__file__).resolve().parents[1] / "data" / "physionet2012"
    )
    parser = argparse.ArgumentParser(
        description="Merge PhysioNet 2012 tar.gz archives into processed CSVs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=default_input,
        help="Directory containing set-a.tar.gz, set-b.tar.gz, Outcomes-*.txt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to <input-dir>/processed)",
    )
    args = parser.parse_args()
    output_dir = args.output_dir or (args.input_dir / "processed")

    metadata = merge_physionet2012(args.input_dir, output_dir)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
