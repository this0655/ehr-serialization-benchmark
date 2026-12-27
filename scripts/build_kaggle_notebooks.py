"""Generate 10 independent clinical BERT fine-tuning Jupyter notebooks (5 models x 2 editions).

Creates 10 ready-to-share `.ipynb` notebooks under ``ehr-serialization-benchmark/notebooks/``
using the four CSVs from ``genhpf_dataset/``:

1. **Kaggle Edition** (``notebooks/kaggle/``, 5 notebooks):
   - ``kaggle_bi_biobert.ipynb``       — ``silber2258/bi-BioBERT`` (120.6M, KO-EN bilingual)
   - ``kaggle_bi_km_bert.ipynb``       — ``silber2258/bi-KM-BERT`` (120.6M, KO-EN bilingual)
   - ``kaggle_bio_clinicalbert.ipynb`` — ``emilyalsentzer/Bio_ClinicalBERT`` (110M, EN clinical)
   - ``kaggle_core_outcome.ipynb``     — ``bvanaken/CORe-clinical-outcome-biobert-v1`` (110M, EN outcome)
   - ``kaggle_gatortron_base.ipynb``   — ``UFNLP/gatortron-base`` (345M, Megatron-BERT EN clinical)

2. **General / Colab `.ipynb` Edition** (``notebooks/ipynb/``, 5 notebooks):
   - ``ipynb_bi_biobert.ipynb``
   - ``ipynb_bi_km_bert.ipynb``
   - ``ipynb_bio_clinicalbert.ipynb``
   - ``ipynb_core_outcome.ipynb``
   - ``ipynb_gatortron_base.ipynb``

Design guarantees:
- Default to the GenHPF text column for all four datasets. The four original text tracks
  remain selectable through the same interface, including on their original CSVs.
- Discover the dataset under Kaggle Input or the local project / mounted Colab Drive.
  An explicit DATA_DIR always takes precedence.
- **Default folds**: ``TARGET_FOLDS = [0, 1, 2, 3, 4]`` runs all five folds. Pass
  ``folds=[0]`` for a single-fold run.
- **Flexible argument selection** via Cell 2 variables, ``run_experiment(...)`` function
  arguments, or comma-separated environment variables.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


# ==================== 5 MODEL PRESETS ====================

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "bi_biobert": {
        "short_name": "bi-BioBERT",
        "title": "bi-BioBERT (120.6M) — US/KR Fine-Tuning (GenHPF)",
        "hf_id": "silber2258/bi-BioBERT",
        "batch_size": 32,
        "grad_accum": 1,
        "lr": 2e-5,
        "epochs": 5,
        "gradient_checkpointing": False,
        "notes": (
            "Korean-English bilingual medical BERT initialized from BioBERT "
            "(45k shared KO-EN vocab, pre-trained max_length=256)."
        ),
    },
    "bi_km_bert": {
        "short_name": "bi-KM-BERT",
        "title": "bi-KM-BERT (120.6M) — US/KR Fine-Tuning (GenHPF)",
        "hf_id": "silber2258/bi-KM-BERT",
        "batch_size": 32,
        "grad_accum": 1,
        "lr": 2e-5,
        "epochs": 5,
        "gradient_checkpointing": False,
        "notes": (
            "Korean-English bilingual medical BERT initialized from KM-BERT "
            "(45k shared KO-EN vocab, pre-trained max_length=256)."
        ),
    },
    "bio_clinicalbert": {
        "short_name": "Bio_ClinicalBERT",
        "title": "Bio_ClinicalBERT (110M) — US/KR Fine-Tuning (GenHPF)",
        "hf_id": "emilyalsentzer/Bio_ClinicalBERT",
        "batch_size": 32,
        "grad_accum": 1,
        "lr": 2e-5,
        "epochs": 5,
        "gradient_checkpointing": False,
        "notes": (
            "English clinical BERT initialized from BioBERT and further pre-trained on "
            "MIMIC-III clinical notes (Alsentzer et al., 2019; 110M params)."
        ),
    },
    "core_outcome": {
        "short_name": "CORe",
        "title": "CORe Clinical Outcome BioBERT (110M) — US/KR Fine-Tuning (GenHPF)",
        "hf_id": "bvanaken/CORe-clinical-outcome-biobert-v1",
        "batch_size": 32,
        "grad_accum": 1,
        "lr": 2e-5,
        "epochs": 5,
        "gradient_checkpointing": False,
        "notes": (
            "BioBERT enhanced with self-supervised Clinical Outcome Pre-Training on "
            "MIMIC-III, MTSamples, i2b2, and PMC case reports (van Aken et al., EACL 2021)."
        ),
    },
    "gatortron_base": {
        "short_name": "GatorTron-base",
        "title": "GatorTron-base (345M) — US/KR Fine-Tuning (GenHPF)",
        "hf_id": "UFNLP/gatortron-base",
        "batch_size": 16,
        "grad_accum": 2,
        "lr": 1.5e-5,
        "epochs": 5,
        "gradient_checkpointing": True,
        "notes": (
            "345M Megatron-BERT clinical encoder (Yang et al., npj Digital Medicine 2022). "
            "Tuned for 16GB VRAM (Tesla T4) with FP16 AMP + gradient checkpointing (eff. BS=32)."
        ),
    },
}


# ==================== 2 ENVIRONMENT EDITIONS ====================

EDITION_SPECS: Dict[str, Dict[str, Any]] = {
    "kaggle": {
        "subdir": "kaggle",
        "file_prefix": "kaggle_",
        "label": "Kaggle 전용",
    },
    "ipynb": {
        "subdir": "ipynb",
        "file_prefix": "ipynb_",
        "label": "일반 ipynb / Google Colab (Drive) 전용",
    },
}


# ==================== NOTEBOOK CELL BUILDERS ====================

def _lines(src: str) -> List[str]:
    """Convert raw multi-line string into nbformat source line list."""
    text = src.strip("\n")
    if not text:
        return []
    parts = text.split("\n")
    return [line + "\n" for line in parts[:-1]] + [parts[-1]]


def make_markdown_cell(text: str, cell_id: str) -> Dict[str, Any]:
    return {
        "id": cell_id,
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(text),
    }


def make_code_cell(code: str, cell_id: str) -> Dict[str, Any]:
    return {
        "id": cell_id,
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(code),
    }


def _build_intro_markdown(model_key: str, edition: str) -> str:
    spec = MODEL_SPECS[model_key]
    ed = EDITION_SPECS[edition]

    if edition == "kaggle":
        setup_block = """Kaggle에서 **Add Input**으로 `genhpf_dataset`의 CSV 4개를 연결하세요. **Settings**에서 GPU와 Internet을 켜면 사전학습 가중치를 받을 수 있습니다. CSV는 업로드 루트 또는 하위 폴더에 있어도 됩니다."""
    else:
        setup_block = """프로젝트 폴더나 그 아래에서 Jupyter를 실행하세요. Colab은 Cell 0에서 Drive를 마운트하면 `MyDrive/ehr-serialization-benchmark/genhpf_dataset` 또는 `ehr-serialization-benchmark/genhpf_dataset`을 찾습니다."""

    return f"""# [{ed['label']}] {spec['title']}

**모델** `{spec['hf_id']}`  
{spec['notes']}

{setup_block}
다른 위치에 두었거나 후보가 여러 개라면 설정 셀의 `DATA_DIR`에 CSV가 들어 있는 폴더를 지정하세요.

**기본 실행**은 PhysioNet과 VitalDB의 사망·AKI 데이터셋 4개에서 각각 `text_genhpf`만 사용합니다. 각 모델은 CSV에 기록된 fold 0–4로 학습합니다. GenHPF 결과는 데이터셋별 `__GENHPF` 이름으로 저장하며 재실행 시 완료한 GenHPF fold는 건너뜁니다.

**예측 결과**는 `outputs/{model_key}/`에 저장합니다. 각 fold가 끝나면 최고 검증 AUROC 에폭의 환자별 로짓·확률과 메타데이터를 기록합니다. 같은 출력 폴더에 fold 0–4가 모이면 나머지 네 fold로 각각 Platt 보정한 5-fold 통합 CSV와 지표 JSON을 생성합니다. 기본 설정에서는 모델 가중치 파일을 저장하지 않습니다.

기존 텍스트로 학습하려면 설정 셀의 `TARGET_TRACKS` 또는 마지막 `run_experiment(tracks=[...])` 호출에서 `text_en_raw`, `text_en_lnh`, `text_ko_en_raw`, `text_ko_en_lnh` 중 원하는 열을 선택하세요. 같은 CSV에서 선택할 수 있고, 원본 CSV를 쓰려면 `DATA_DIR`에 `kaggle_dataset` 경로를 지정하세요.
"""


def _build_path_config_block(edition: str) -> str:
    if edition == "kaggle":
        return '''# Kaggle Input에서 CSV 열을 확인해 데이터 폴더를 찾습니다.
# 직접 지정할 때는 Input 패널에서 복사한 CSV 폴더 경로를 입력하세요.
DATA_DIR = None
OUTPUT_ROOT = "/kaggle/working/outputs"'''
    return '''# 프로젝트의 genhpf_dataset 또는 마운트한 Colab Drive에서 찾습니다.
# 직접 지정할 때는 DATA_DIR에 CSV 폴더 경로를 입력하세요.
DATA_DIR = None
OUTPUT_ROOT = None  # 기본값은 데이터 폴더와 같은 상위 폴더의 outputs'''


def build_notebook_dict(model_key: str, edition: str) -> Dict[str, Any]:
    """Assemble a complete nbformat 4.5 notebook dictionary for (model_key, edition)."""
    if model_key not in MODEL_SPECS:
        raise KeyError(f"Unknown model_key={model_key!r}. Expected one of {list(MODEL_SPECS)}")
    if edition not in EDITION_SPECS:
        raise KeyError(f"Unknown edition={edition!r}. Expected one of {list(EDITION_SPECS)}")

    spec = MODEL_SPECS[model_key]
    id_prefix = f"{edition}-{model_key}"
    cells: List[Dict[str, Any]] = []

    # --- Cell 1: Title & Edition-Specific Quick Guide ---
    cells.append(
        make_markdown_cell(
            _build_intro_markdown(model_key, edition),
            cell_id=f"{id_prefix}-cell-01-intro",
        )
    )

    # --- Optional Cell 0 (ipynb/Colab edition only): Package Install & Google Drive Mount Example ---
    if edition == "ipynb":
        cells.append(
            make_code_cell(
                '''# ==================== 0. (선택) Colab 패키지 설치 & Google Drive 마운트 예시 ====================
# Google Colab에서 Google Drive에 데이터셋을 올려 사용하시는 경우 아래 주석을 해제하고 실행하세요.
# (이미 패키지가 설치된 로컬 Jupyter 환경이라면 이 셀은 그대로 건너뛰셔도 됩니다.)

# !pip install -q transformers accelerate scikit-learn scipy tqdm matplotlib pandas

# from google.colab import drive
# drive.mount("/content/drive")

print("Colab/Drive 준비 셀 확인 완료 (필요 시 위 주석을 해제한 뒤 실행하세요).")
''',
                cell_id=f"{id_prefix}-cell-01b-colab-setup",
            )
        )

    # --- Cell 2: User Configuration & Flexible Selector ---
    path_block = _build_path_config_block(edition)
    cells.append(
        make_code_cell(
            f'''# ==================== 1. EXPERIMENT CONFIGURATION & SELECTOR ====================
import os
from pathlib import Path

EDITION = "{edition}"

{path_block}

# [2] 모델 선택 (전체 5종 모델 레지스트리 내장 — 현재 노트북은 {spec['short_name']}로 고정)
MODEL_KEY = "{model_key}"

MODEL_REGISTRY = {{
    "bi_biobert": {{
        "hf_id": "silber2258/bi-BioBERT",
        "batch_size": 32,
        "grad_accum": 1,
        "lr": 2e-5,
        "gradient_checkpointing": False,
    }},
    "bi_km_bert": {{
        "hf_id": "silber2258/bi-KM-BERT",
        "batch_size": 32,
        "grad_accum": 1,
        "lr": 2e-5,
        "gradient_checkpointing": False,
    }},
    "bio_clinicalbert": {{
        "hf_id": "emilyalsentzer/Bio_ClinicalBERT",
        "batch_size": 32,
        "grad_accum": 1,
        "lr": 2e-5,
        "gradient_checkpointing": False,
    }},
    "core_outcome": {{
        "hf_id": "bvanaken/CORe-clinical-outcome-biobert-v1",
        "batch_size": 32,
        "grad_accum": 1,
        "lr": 2e-5,
        "gradient_checkpointing": False,
    }},
    "gatortron_base": {{
        "hf_id": "UFNLP/gatortron-base",
        "batch_size": 16,
        "grad_accum": 2,          # 유효 배치 크기 = 32
        "lr": 1.5e-5,
        "gradient_checkpointing": True,
    }},
}}

# [3] 사용 가능한 데이터셋 및 텍스트 트랙 카탈로그 (오타 방지용 고정 맵)
DATASET_FILES = {{
    "p12_mortality":     "p12_mortality.csv",      # 해외 미국 PhysioNet 2012 · 원내 사망 (n=8,000)
    "vitaldb_mortality": "vitaldb_mortality.csv",  # 한국 SNUH VitalDB · 원내 사망 (n=6,318)
    "p12_aki":           "p12_aki.csv",            # 해외 미국 PhysioNet 2012 · AKI (n=7,648)
    "vitaldb_aki":       "vitaldb_aki.csv",        # 한국 SNUH VitalDB · AKI (n=4,224)
}}

TRACK_TAGS = {{
    "text_genhpf":    "GENHPF",     # 변수명과 자릿수 단위 수치로 직렬화한 입력
    "text_en_raw":    "EN_RAW",     # 영문 · 순수 수치만 (태그 없음)
    "text_en_lnh":    "EN_LNH",     # 영문 · 수치 + 공적 [Low/Normal/High]
    "text_ko_en_raw": "KO_EN_RAW",  # 한·영 혼용 · 순수 수치만 (태그 없음)
    "text_ko_en_lnh": "KO_EN_LNH",  # 한·영 혼용 · 수치 + 공적 [낮음/정상/높음]
}}

# ==============================================================================
# [4] ★ 학습할 데이터셋 / 트랙 / Fold 기본 설정 ★
# ==============================================================================
# 각 데이터셋에서 text_genhpf만 학습합니다. 기존 텍스트 열은 TRACK_TAGS에서 선택하세요.
# 환경변수 DATA_DIR, OUTPUT_ROOT, TARGET_DATASETS, TARGET_TRACKS, TARGET_FOLDS로도 설정할 수 있습니다.
TARGET_DATASETS = ["p12_mortality", "vitaldb_mortality", "p12_aki", "vitaldb_aki"]
TARGET_TRACKS   = ["text_genhpf"]
TARGET_FOLDS    = [0, 1, 2, 3, 4]
DATASET_TRACKS_OVERRIDE = None  # 필요할 때만 데이터셋 키별로 트랙 목록을 지정

# 환경변수가 설정된 경우 자동 덮어쓰기 (배치 스크립트/Papermill 실행 대응)
if os.getenv("DATA_DIR"):
    DATA_DIR = os.environ["DATA_DIR"].strip()
if os.getenv("OUTPUT_ROOT"):
    OUTPUT_ROOT = os.environ["OUTPUT_ROOT"].strip()
if os.getenv("TARGET_DATASETS"):
    TARGET_DATASETS = [x.strip() for x in os.environ["TARGET_DATASETS"].split(",") if x.strip()]
if os.getenv("TARGET_TRACKS"):
    TARGET_TRACKS = [x.strip() for x in os.environ["TARGET_TRACKS"].split(",") if x.strip()]
    DATASET_TRACKS_OVERRIDE = None
if os.getenv("TARGET_FOLDS"):
    TARGET_FOLDS = [int(x.strip()) for x in os.environ["TARGET_FOLDS"].split(",") if x.strip()]

# [5] 학습 하이퍼파라미터 (Tesla T4 16GB 최적화)
CONFIG = {{
    "seed": 42,
    "n_folds": 5,
    "max_length": 256,              # 기존 실험과 동일한 입력 길이
    "epochs": {spec['epochs']},
    "weight_decay": 0.01,
    "warmup_ratio": 0.10,
    "max_grad_norm": 1.0,
    "early_stopping_patience": 2,   # 검증 AUROC 개선 없을 시 조기 종료
    "use_pos_weight": True,         # 클래스 불균형 보정 (VitalDB 사망률 0.82% 대응)
    "max_pos_weight": 15.0,         # FP16 기울기 폭발 방지 상한선
    "use_fp16": True,
    "num_workers": 0 if os.name == "nt" else 2,
    "bootstrap_iters": 1000,        # OOF 95% 신뢰구간 부트스트랩 횟수
    "save_model_weights": False,    # 기본 저장물은 best_epoch의 연속 예측값과 메타데이터
    "skip_existing_folds": True,    # 재실행 시 이미 끝난 Fold 자동 스킵(이어하기)
    "output_root": OUTPUT_ROOT,
}}

MODEL_CFG = MODEL_REGISTRY[MODEL_KEY]
print(f"Edition         : {{EDITION}}")
print(f"Selected Model  : {{MODEL_KEY}} -> {{MODEL_CFG['hf_id']}}")
print(f"Batch / Accum   : {{MODEL_CFG['batch_size']}} x {{MODEL_CFG['grad_accum']}} (effective={{MODEL_CFG['batch_size']*MODEL_CFG['grad_accum']}})")
print(f"LR / GradCkpt   : {{MODEL_CFG['lr']}} / {{MODEL_CFG['gradient_checkpointing']}}")
print(f"DATA_DIR        : {{DATA_DIR or '자동 탐색'}}")
print(f"OUTPUT_ROOT     : {{CONFIG['output_root'] or '데이터 폴더 옆 outputs'}}")
print(f"Target Datasets : {{TARGET_DATASETS}}")
print(f"Target Tracks   : {{TARGET_TRACKS}} (override={{DATASET_TRACKS_OVERRIDE}})")
print(f"Target Folds    : {{TARGET_FOLDS}}")
''',
            cell_id=f"{id_prefix}-cell-02-config",
        )
    )

    # --- Cell 3: Imports, Environment Check & Explicit Dataset Loading Example Helper ---
    cells.append(
        make_code_cell(
            '''# ==================== 2. ENVIRONMENT CHECK & DATASET PATH VALIDATION ====================
import gc
import hashlib
import json
import math
import random
import time
import warnings
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

warnings.filterwarnings("ignore", category=UserWarning)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_data_dir(data_dir: Optional[str], plan: Sequence[Tuple[str, str, List[str]]]) -> Path:
    """Resolve one folder for the selected CSVs; auto-discovery looks for the GenHPF schema."""
    if data_dir is not None:
        if not str(data_dir).strip():
            raise ValueError("DATA_DIR에 CSV 폴더를 지정하거나 자동 탐색을 위해 None을 사용하세요.")
        folder = Path(data_dir).expanduser()
        if not folder.is_dir():
            raise FileNotFoundError(f"데이터 폴더를 찾을 수 없습니다: {folder}")
        return folder

    if EDITION == "kaggle":
        candidates = (p.parent for p in Path("/kaggle/input").rglob(plan[0][1]))
    else:
        cwd = Path.cwd()
        drive = Path("/content/drive/MyDrive")
        roots = [cwd, *cwd.parents, cwd / "ehr-serialization-benchmark",
                 drive / "ehr-serialization-benchmark"]
        candidates = (root / "genhpf_dataset" for root in roots)

    matches = set()
    for folder in candidates:
        if not all((folder / filename).is_file() for _, filename, _ in plan):
            continue
        if all("text_genhpf" in pd.read_csv(folder / filename, nrows=0).columns
               for _, filename, _ in plan):
            matches.add(folder.resolve())
    if not matches:
        raise FileNotFoundError(
            "선택한 CSV와 text_genhpf 열을 가진 데이터 폴더를 찾을 수 없습니다. "
            "genhpf_dataset을 연결하거나 DATA_DIR에 CSV 폴더를 지정하세요."
        )
    if len(matches) > 1:
        raise ValueError(f"GenHPF 데이터 폴더가 여러 개입니다. DATA_DIR에 하나를 지정하세요: {sorted(matches)}")
    return matches.pop()


def load_dataset_csv(data_dir: Path, ds_key: str, tracks: Sequence[str] = ()) -> pd.DataFrame:
    """Read labels, folds and the requested text columns from the same CSV."""
    if ds_key not in DATASET_FILES:
        raise ValueError(f"Invalid dataset key: {ds_key!r}. Valid options: {list(DATASET_FILES)}")
    csv_path = data_dir / DATASET_FILES[ds_key]
    df = pd.read_csv(csv_path, dtype={"patient_id": str, "subject_id": str})
    required_cols = {"patient_id", "subject_id", "icu_flag", "label", "fold", *tracks}
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise KeyError(f"{csv_path}에 필요한 열이 없습니다: {missing}. 선택한 트랙과 DATA_DIR을 확인하세요.")
    if df["patient_id"].isna().any() or df["patient_id"].duplicated().any() or df["subject_id"].isna().any():
        raise ValueError(f"{csv_path.name}: 환자별 OOF 결합에 필요한 식별자가 비어 있거나 patient_id가 중복됩니다.")
    if set(df["fold"]) != set(range(5)) or not df["label"].isin([0, 1]).all():
        raise ValueError(f"{csv_path.name}: fold 0–4와 이진 label을 확인하세요.")
    for col in tracks:
        if df[col].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError(f"{csv_path.name}의 {col} 열에 비어 있는 학습 텍스트가 있습니다.")
    return df


def build_run_plan(
    datasets: Sequence[str],
    tracks: Sequence[str],
    dataset_tracks_override: Optional[Dict[str, Sequence[str]]] = None,
) -> List[Tuple[str, str, List[str]]]:
    """Validate selected datasets and text tracks and build the execution plan."""
    if not datasets:
        raise ValueError(f"datasets must not be empty. Valid options: {list(DATASET_FILES.keys())}")
    if not tracks:
        raise ValueError(f"tracks must not be empty. Valid options: {list(TRACK_TAGS.keys())}")

    invalid_tracks = [t for t in tracks if t not in TRACK_TAGS]
    if invalid_tracks:
        raise ValueError(f"Invalid tracks: {invalid_tracks}. Valid options: {list(TRACK_TAGS.keys())}")

    plan: List[Tuple[str, str, List[str]]] = []
    for ds_key in datasets:
        if ds_key not in DATASET_FILES:
            raise ValueError(f"Invalid dataset key: {ds_key!r}. Valid options: {list(DATASET_FILES.keys())}")
        ds_tracks = list(
            dataset_tracks_override[ds_key]
            if (dataset_tracks_override is not None and ds_key in dataset_tracks_override)
            else tracks
        )
        bad_override = [t for t in ds_tracks if t not in TRACK_TAGS]
        if bad_override or not ds_tracks:
            raise ValueError(
                f"Invalid track override for {ds_key!r}: {ds_tracks}. Valid options: {list(TRACK_TAGS.keys())}"
            )
        plan.append((ds_key, DATASET_FILES[ds_key], ds_tracks))
    return plan


seed_everything(CONFIG["seed"])
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
USE_AMP = bool(CONFIG["use_fp16"] and DEVICE.type == "cuda")

print(f"PyTorch      : {torch.__version__}")
print(f"Device       : {DEVICE}")
if DEVICE.type == "cuda":
    props = torch.cuda.get_device_properties(0)
    print(f"GPU Name     : {props.name} ({props.total_memory / 1024**3:.1f} GB VRAM, count={torch.cuda.device_count()})")
print(f"FP16 AMP     : {USE_AMP}")

# 최종 데이터 경로는 run_experiment의 데이터셋·트랙 선택에 맞춰 확인합니다.
PREVIEW_PLAN = build_run_plan(TARGET_DATASETS, TARGET_TRACKS, DATASET_TRACKS_OVERRIDE)
for ds_key, filename, ds_tracks in PREVIEW_PLAN:
    print(f"  {ds_key:18s} -> {filename:22s} | tracks={ds_tracks}")
''',
            cell_id=f"{id_prefix}-cell-03-env",
        )
    )

    # --- Cell 4: Tokenizer Load & Token-Length / [UNK] Diagnostics ---
    cells.append(
        make_code_cell(
            '''# ==================== 3. TOKENIZER LOAD & LENGTH/[UNK] DIAGNOSTICS ====================
HF_MODEL_ID = MODEL_CFG["hf_id"]
tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)

# Safeguard: silber2258/bi-* tokenizer_config has model_max_length=1e30 -> enforce explicit max_length
MAX_LENGTH = int(CONFIG["max_length"])
print(f"Loaded tokenizer: {HF_MODEL_ID} (vocab_size={tokenizer.vocab_size}, enforced max_length={MAX_LENGTH})")


def analyze_tokenization(texts: List[str], tok: Any, max_len: int) -> Dict[str, float]:
    """Measure exact token lengths, truncation rate, and [UNK] rate across the dataset."""
    if not texts:
        return {
            "mean_tokens": 0.0,
            "p95_tokens": 0,
            "max_tokens": 0,
            "truncated_pct": 0.0,
            "unk_rate_pct": 0.0,
        }

    lengths: List[int] = []
    total_tokens = 0
    unk_tokens = 0
    unk_id = tok.unk_token_id

    chunk_size = 1024
    for start in range(0, len(texts), chunk_size):
        enc = tok(
            texts[start : start + chunk_size],
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        for ids in enc["input_ids"]:
            lengths.append(len(ids))
            inner = ids[1:-1] if len(ids) >= 2 else ids
            total_tokens += len(inner)
            if unk_id is not None:
                unk_tokens += sum(1 for x in inner if x == unk_id)

    arr = np.asarray(lengths, dtype=int)
    return {
        "mean_tokens": round(float(arr.mean()), 2),
        "p95_tokens": int(np.percentile(arr, 95)),
        "max_tokens": int(arr.max()),
        "truncated_pct": round(100.0 * float((arr > max_len).mean()), 3),
        "unk_rate_pct": round(100.0 * unk_tokens / max(total_tokens, 1), 4),
    }
''',
            cell_id=f"{id_prefix}-cell-04-tokenizer",
        )
    )

    # --- Cell 5: Dataset, Dynamic Collator & Metrics Utilities ---
    cells.append(
        make_code_cell(
            '''# ==================== 4. DATASET, COLLATOR, METRICS & CALIBRATION ====================
class ClinicalTextDataset(Dataset):
    """Pre-tokenized clinical text dataset for fast GPU feeding."""

    def __init__(self, texts: List[str], labels: np.ndarray, tok: Any, max_length: int) -> None:
        enc = tok(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "label": self.labels[idx],
        }


class DynamicPadCollator:
    """Dynamic batch padding aligned to multiples of 8 for GPU Tensor Core speedup."""

    def __init__(self, tok: Any, pad_to_multiple_of: int = 8) -> None:
        self.tok = tok
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        features = [
            {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]}
            for x in batch
        ]
        padded = self.tok.pad(
            features,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        padded["labels"] = torch.tensor([x["label"] for x in batch], dtype=torch.float32)
        return padded


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) with uniform probability bins."""
    n = len(y_true)
    if n == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (float(mask.sum()) / n) * abs(acc - conf)
    return float(ece)


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute AUROC, AUPRC, Brier, ECE, and optimal-F1 safely (handles NaN/empty/single-class)."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob_raw = np.asarray(y_prob, dtype=float)
    if len(y_true) == 0 or not np.all(np.isfinite(y_prob_raw)):
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "brier": float("nan"),
            "ece": float("nan"),
            "best_f1": float("nan"),
            "best_threshold": float("nan"),
        }

    y_prob = y_prob_raw
    if len(np.unique(y_true)) < 2:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "brier": round(float(brier_score_loss(y_true, y_prob, pos_label=1)), 5),
            "ece": round(compute_ece(y_true, y_prob), 5),
            "best_f1": float("nan"),
            "best_threshold": float("nan"),
        }

    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob, pos_label=1))
    ece = compute_ece(y_true, y_prob)

    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    f1_arr = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    if len(f1_arr) > 0:
        best_idx = int(np.argmax(f1_arr))
        best_f1 = float(f1_arr[best_idx])
        best_thr = float(thresh[best_idx])
    else:
        best_f1 = 0.0
        best_thr = 0.5

    return {
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "brier": round(brier, 5),
        "ece": round(ece, 5),
        "best_f1": round(best_f1, 4),
        "best_threshold": best_thr,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_iters: int = 1000,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Non-parametric bootstrap 95% CI for AUROC and AUPRC."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    if n == 0 or not np.all(np.isfinite(y_prob)):
        return {"auroc_ci95": [float("nan"), float("nan")], "auprc_ci95": [float("nan"), float("nan")]}

    rng = np.random.default_rng(seed)
    aurocs: List[float] = []
    auprcs: List[float] = []
    for _ in range(n_iters):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = y_prob[idx]
        aurocs.append(float(roc_auc_score(yt, yp)))
        auprcs.append(float(average_precision_score(yt, yp)))
    if not aurocs:
        return {"auroc_ci95": [float("nan"), float("nan")], "auprc_ci95": [float("nan"), float("nan")]}
    return {
        "auroc_ci95": [round(float(np.percentile(aurocs, 2.5)), 4), round(float(np.percentile(aurocs, 97.5)), 4)],
        "auprc_ci95": [round(float(np.percentile(auprcs, 2.5)), 4), round(float(np.percentile(auprcs, 97.5)), 4)],
    }


def nested_oof_platt_calibration(
    y_true: np.ndarray,
    y_logit: np.ndarray,
    folds: np.ndarray,
) -> np.ndarray:
    """Fit five Platt models, always holding out the fold being calibrated."""
    y_true = np.asarray(y_true, dtype=int)
    y_logit = np.asarray(y_logit, dtype=float)
    folds = np.asarray(folds)
    if set(folds) != set(range(5)) or not np.all(np.isfinite(y_logit)):
        raise ValueError("Platt 보정에는 다섯 fold의 유한한 OOF 로짓이 필요합니다.")

    cal_probs = np.zeros_like(y_logit, dtype=float)
    for f in np.unique(folds):
        tr = folds != f
        va = folds == f
        if len(np.unique(y_true[tr])) < 2:
            raise ValueError(f"Fold {f}: 보정에 사용할 나머지 네 fold에 두 라벨이 모두 필요합니다.")
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(y_logit[tr].reshape(-1, 1), y_true[tr])
        cal_probs[va] = lr.predict_proba(y_logit[va].reshape(-1, 1))[:, 1]
    return cal_probs
''',
            cell_id=f"{id_prefix}-cell-05-utils",
        )
    )

    # --- Cell 6: Single-Fold AMP Training Engine ---
    cells.append(
        make_code_cell(
            '''# ==================== 5. SINGLE-FOLD FINE-TUNING ENGINE ====================
def _autocast_ctx():
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP)
    return torch.cuda.amp.autocast(enabled=USE_AMP)


def _make_scaler():
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=USE_AMP)
    return torch.cuda.amp.GradScaler(enabled=USE_AMP)


def build_classifier(hf_model_id: str, use_grad_ckpt: bool) -> nn.Module:
    """Load pre-trained encoder with a fresh binary classification head (num_labels=1)."""
    cfg = AutoConfig.from_pretrained(hf_model_id, num_labels=1)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_model_id,
        config=cfg,
        ignore_mismatched_sizes=True,
    )
    if use_grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    return model.to(device=DEVICE, dtype=torch.float32)


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader) -> np.ndarray:
    """Run inference and return raw 1D logits."""
    model.eval()
    logits_all: List[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        with _autocast_ctx():
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = out.logits.reshape(-1)
        logits_all.append(logits.float().cpu().numpy())
    return np.concatenate(logits_all, axis=0) if logits_all else np.empty(0, dtype=np.float32)


def train_one_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    text_col: str,
    fold_id: int,
    run_tag: str,
    save_weight_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train one fold with AdamW + cosine warmup + FP16 AMP + best-AUROC early stopping."""
    t0 = time.time()
    seed_everything(CONFIG["seed"] + fold_id)

    tr_ds = ClinicalTextDataset(
        train_df[text_col].astype(str).tolist(),
        train_df["label"].to_numpy(),
        tokenizer,
        MAX_LENGTH,
    )
    va_ds = ClinicalTextDataset(
        val_df[text_col].astype(str).tolist(),
        val_df["label"].to_numpy(),
        tokenizer,
        MAX_LENGTH,
    )

    collator = DynamicPadCollator(tokenizer, pad_to_multiple_of=8)
    bs = int(MODEL_CFG["batch_size"])
    grad_accum = int(MODEL_CFG["grad_accum"])

    tr_loader = DataLoader(
        tr_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collator,
        drop_last=False,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=bs * 2,
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collator,
        drop_last=False,
    )

    model = build_classifier(HF_MODEL_ID, bool(MODEL_CFG["gradient_checkpointing"]))

    if CONFIG["use_pos_weight"]:
        n_pos = float(train_df["label"].sum())
        n_neg = float(len(train_df) - n_pos)
        raw_pw = n_neg / max(n_pos, 1.0)
        pw_val = min(raw_pw, float(CONFIG["max_pos_weight"]))
        pos_weight = torch.tensor([pw_val], dtype=torch.float32, device=DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        pw_val = 1.0
        criterion = nn.BCEWithLogitsLoss()

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", ".ln.weight", ".ln.bias")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": CONFIG["weight_decay"],
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=float(MODEL_CFG["lr"]))

    steps_per_epoch = math.ceil(len(tr_loader) / grad_accum)
    total_steps = steps_per_epoch * int(CONFIG["epochs"])
    warmup_steps = int(total_steps * float(CONFIG["warmup_ratio"]))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = _make_scaler()

    best_auroc = -np.inf
    best_epoch = -1
    best_logits: Optional[np.ndarray] = None
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []

    y_val = val_df["label"].to_numpy(dtype=int)

    for epoch in range(1, int(CONFIG["epochs"]) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = len(tr_loader)

        pbar = tqdm(tr_loader, desc=f"[{run_tag} | F{fold_id} | Ep {epoch}/{CONFIG['epochs']}]", leave=False)
        for step, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
            attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
            labels = batch["labels"].to(DEVICE, non_blocking=True)

            with _autocast_ctx():
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.reshape(-1)
                loss = criterion(logits, labels) / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * grad_accum

            if (step % grad_accum == 0) or (step == n_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(CONFIG["max_grad_norm"]))
                scale_before = scaler.get_scale() if USE_AMP else 1.0
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if (not USE_AMP) or (scaler.get_scale() >= scale_before):
                    scheduler.step()

        train_loss = running_loss / max(n_batches, 1)
        val_logits = predict_logits(model, va_loader)
        val_probs = expit(val_logits.astype(np.float64))
        val_metrics = compute_binary_metrics(y_val, val_probs)
        if not np.isfinite(val_logits).all() or np.unique(y_val).size != 2:
            raise ValueError(f"{run_tag}, fold {fold_id}, epoch {epoch}: AUROC requires finite logits and both labels.")
        val_auroc = float(roc_auc_score(y_val, val_probs))
        val_metrics["auroc"] = val_auroc

        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), **val_metrics})
        print(
            f"  [{run_tag} | Fold {fold_id} | Ep {epoch}] "
            f"loss={train_loss:.4f} | AUROC={val_auroc:.4f} | AUPRC={val_metrics['auprc']:.4f} | "
            f"ECE={val_metrics['ece']:.4f} (pos_w={pw_val:.1f})"
        )

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_epoch = epoch
            best_logits = val_logits.copy()
            epochs_no_improve = 0
            if save_weight_path is not None:
                best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= int(CONFIG["early_stopping_patience"]):
                print(f"  -> Early stopping at epoch {epoch} (best epoch={best_epoch}, AUROC={best_auroc:.4f})")
                break

    if best_logits is None:
        raise RuntimeError(f"{run_tag}, fold {fold_id}: no best-epoch predictions were recorded.")

    if save_weight_path is not None and best_state_cpu is not None:
        save_weight_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state_cpu, save_weight_path)

    best_probs = expit(best_logits.astype(np.float64))
    best_metrics = compute_binary_metrics(y_val, best_probs)
    best_metrics["auroc"] = best_auroc
    elapsed_sec = round(time.time() - t0, 1)

    del model, optimizer, scheduler, scaler, tr_loader, va_loader, tr_ds, va_ds
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    oof_fold_df = pd.DataFrame(
        {
            "patient_id": val_df["patient_id"].to_numpy(),
            "subject_id": val_df["subject_id"].to_numpy(),
            "icu_flag": val_df["icu_flag"].to_numpy(dtype=int),
            "fold": int(fold_id),
            "y_true": y_val,
            "y_logit": best_logits.astype(np.float64),
            "y_prob": best_probs.astype(np.float64),
        }
    )

    return {
        "fold": int(fold_id),
        "best_epoch": int(best_epoch),
        "pos_weight": round(pw_val, 3),
        "elapsed_sec": elapsed_sec,
        "metrics": best_metrics,
        "history": history,
        "oof_df": oof_fold_df,
    }
''',
            cell_id=f"{id_prefix}-cell-06-trainer",
        )
    )

    # --- Cell 7: Parameterized run_experiment() Orchestrator ---
    cells.append(
        make_code_cell(
            '''# ==================== 6. RUN INDEPENDENT US & KR FINE-TUNING ====================
OOF_COLUMNS = ["patient_id", "subject_id", "icu_flag", "fold", "y_true", "y_logit", "y_prob"]


def write_result(path: Path, content: str) -> None:
    """Publish a complete UTF-8 CSV or JSON even if a run is interrupted."""
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            temp.write(content.encode("utf-8"))
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def read_saved_fold(csv_path: Path, meta_path: Path, expected: pd.DataFrame, fold_id: int):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("oof_sha256") and hashlib.sha256(csv_path.read_bytes()).hexdigest() != meta["oof_sha256"]:
        raise ValueError(f"Fold CSV와 메타데이터가 일치하지 않습니다: {csv_path}")
    oof = pd.read_csv(csv_path, dtype={"patient_id": str, "subject_id": str}, float_precision="round_trip")
    if list(oof.columns) != OOF_COLUMNS or meta["fold"] != fold_id or meta["best_epoch"] < 1:
        raise ValueError(f"OOF 열 또는 best_epoch 메타데이터 오류: {csv_path}")
    id_cols = ["patient_id", "subject_id", "icu_flag", "fold", "y_true"]
    reference = expected.rename(columns={"label": "y_true"})
    if not oof[id_cols].sort_values("patient_id").reset_index(drop=True).equals(
        reference[id_cols].sort_values("patient_id").reset_index(drop=True)
    ):
        raise ValueError(f"저장된 환자, 정답 또는 fold가 현재 데이터와 다릅니다: {csv_path}")
    if not np.isfinite(oof["y_logit"]).all() or not np.allclose(
        oof["y_prob"], expit(oof["y_logit"]), rtol=1e-6, atol=1e-10
    ):
        raise ValueError(f"로짓과 예측 확률이 일치하지 않습니다: {csv_path}")
    return oof, meta


def run_experiment(
    datasets: Optional[Sequence[str]] = None,
    tracks: Optional[Sequence[str]] = None,
    folds: Optional[Sequence[int]] = None,
    dataset_tracks_override: Optional[Dict[str, Sequence[str]]] = None,
    data_dir: Optional[str] = None,
    output_root: Optional[str] = None,
) -> pd.DataFrame:
    """Run each selected dataset, text track and fold independently.

    Arguments
    ---------
    datasets : list[str] or None
        Subset of ["p12_mortality", "vitaldb_mortality", "p12_aki", "vitaldb_aki"].
        Defaults to Cell 2's TARGET_DATASETS.
    tracks : list[str] or None
        Subset of TRACK_TAGS, for example ["text_genhpf"] or ["text_en_raw", "text_en_lnh"].
        Defaults to Cell 2's TARGET_TRACKS.
    folds : list[int] or None
        Subset of [0, 1, 2, 3, 4]. Defaults to Cell 2's TARGET_FOLDS (all five folds by default).
    dataset_tracks_override : dict[str, list[str]] or None
        Per-dataset track override. When ``tracks`` is explicitly passed and
        ``dataset_tracks_override`` is None, ``tracks`` applies to all selected datasets.
    data_dir : str or None
        Optional override for dataset folder path (defaults to Cell 2's DATA_DIR).
    output_root : str or None
        Optional override for output root path (defaults to Cell 2's OUTPUT_ROOT).
    """
    sel_datasets = list(TARGET_DATASETS if datasets is None else datasets)
    sel_tracks = list(TARGET_TRACKS if tracks is None else tracks)
    sel_folds = [int(f) for f in (TARGET_FOLDS if folds is None else folds)]
    if not sel_folds or len(set(sel_folds)) != len(sel_folds) or any(f not in range(5) for f in sel_folds):
        raise ValueError(f"Invalid folds={sel_folds}. Expected non-empty subset of [0, 1, 2, 3, 4].")

    effective_override = (
        DATASET_TRACKS_OVERRIDE
        if (tracks is None and dataset_tracks_override is None)
        else dataset_tracks_override
    )
    run_plan = build_run_plan(sel_datasets, sel_tracks, effective_override)
    active_data_dir = resolve_data_dir(DATA_DIR if data_dir is None else data_dir, run_plan)
    output_base = CONFIG["output_root"] if output_root is None else output_root
    if output_base is None:
        output_base = active_data_dir.parent / "outputs"
    active_out_dir = Path(output_base) / MODEL_KEY
    active_out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Data directory: {active_data_dir} | Output directory: {active_out_dir}")

    summary_rows: List[Dict[str, Any]] = []

    for ds_key, filename, text_tracks in run_plan:
        df = load_dataset_csv(active_data_dir, ds_key, text_tracks)
        print(f"\\n{'='*78}")
        print(
            f"DATASET: {ds_key} ({filename}) | n={len(df):,}, "
            f"pos={int(df['label'].sum()):,} ({df['label'].mean()*100:.2f}%) | tracks={text_tracks}"
        )
        print(f"{'='*78}")

        for text_col in text_tracks:
            track_tag = TRACK_TAGS[text_col]
            run_tag = f"{ds_key}__{track_tag}"
            run_dir = active_out_dir / run_tag
            run_dir.mkdir(parents=True, exist_ok=True)

            tok_stats = analyze_tokenization(df[text_col].astype(str).tolist(), tokenizer, MAX_LENGTH)
            print(
                f"\\n--- [{MODEL_KEY} | {run_tag}] "
                f"tokens: mean={tok_stats['mean_tokens']}, p95={tok_stats['p95_tokens']}, "
                f"max={tok_stats['max_tokens']}, trunc={tok_stats['truncated_pct']}%, "
                f"UNK={tok_stats['unk_rate_pct']}% ---"
            )

            for fold_id in sel_folds:
                fold_oof_path = run_dir / f"oof_fold{fold_id}.csv"
                fold_meta_path = run_dir / f"meta_fold{fold_id}.json"
                if CONFIG["skip_existing_folds"] and fold_oof_path.is_file() and fold_meta_path.is_file():
                    continue

                train_df = df[df["fold"] != fold_id].reset_index(drop=True)
                val_df = df[df["fold"] == fold_id].reset_index(drop=True)

                weight_path = (run_dir / f"best_fold{fold_id}.pt") if CONFIG["save_model_weights"] else None
                res = train_one_fold(
                    train_df=train_df,
                    val_df=val_df,
                    text_col=text_col,
                    fold_id=fold_id,
                    run_tag=run_tag,
                    save_weight_path=weight_path,
                )

                oof_fold = res.pop("oof_df")
                csv_text = oof_fold[OOF_COLUMNS].to_csv(index=False)
                res["oof_sha256"] = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
                write_result(fold_oof_path, csv_text)
                write_result(fold_meta_path, json.dumps(res, indent=2, ensure_ascii=False))

            # Read all saved folds after training, including folds completed by another session.
            fold_results: List[Dict[str, Any]] = []
            oof_parts: List[pd.DataFrame] = []
            for fold_id in range(5):
                fold_oof_path = run_dir / f"oof_fold{fold_id}.csv"
                fold_meta_path = run_dir / f"meta_fold{fold_id}.json"
                if fold_oof_path.is_file() and fold_meta_path.is_file():
                    oof_fold, meta_fold = read_saved_fold(
                        fold_oof_path, fold_meta_path, df[df["fold"] == fold_id], fold_id
                    )
                    oof_parts.append(oof_fold)
                    fold_results.append(meta_fold)

            if len(fold_results) < 5:
                print(f"{run_tag}: {len(fold_results)}/5 folds saved. 통합 OOF는 다섯 fold 완료 후 생성합니다.")
                continue
            oof_all = pd.concat(oof_parts, ignore_index=True)
            completed_folds = [r["fold"] for r in fold_results]
            platt_applied = True
            oof_all["y_prob_platt"] = nested_oof_platt_calibration(
                oof_all["y_true"].to_numpy(dtype=int),
                oof_all["y_logit"].to_numpy(dtype=float),
                oof_all["fold"].to_numpy(dtype=int),
            )
            oof_csv_path = active_out_dir / f"oof_{MODEL_KEY}_{run_tag}.csv"
            write_result(oof_csv_path, oof_all.to_csv(index=False))

            y_true_all = oof_all["y_true"].to_numpy(dtype=int)
            y_prob_all = oof_all["y_prob"].to_numpy(dtype=float)
            y_platt_all = oof_all["y_prob_platt"].to_numpy(dtype=float)

            oof_metrics = compute_binary_metrics(y_true_all, y_prob_all)
            platt_metrics = compute_binary_metrics(y_true_all, y_platt_all)
            ci95 = bootstrap_ci(y_true_all, y_prob_all, n_iters=int(CONFIG["bootstrap_iters"]), seed=CONFIG["seed"])

            fold_aurocs = [r["metrics"]["auroc"] for r in fold_results if not math.isnan(r["metrics"]["auroc"])]
            fold_auprcs = [r["metrics"]["auprc"] for r in fold_results if not math.isnan(r["metrics"]["auprc"])]

            icu_mask = oof_all["icu_flag"].to_numpy(dtype=int) == 1
            icu_metrics = None
            if ds_key.startswith("vitaldb_") and icu_mask.any():
                icu_metrics = compute_binary_metrics(y_true_all[icu_mask], y_prob_all[icu_mask])

            metrics_payload = {
                "edition": EDITION,
                "model_key": MODEL_KEY,
                "hf_model_id": HF_MODEL_ID,
                "dataset": ds_key,
                "text_col": text_col,
                "track": track_tag,
                "folds_run": completed_folds,
                "platt_applied": platt_applied,
                "n_rows": int(len(oof_all)),
                "n_pos": int(y_true_all.sum()),
                "tokenization": tok_stats,
                "fold_mean_auroc": round(float(np.mean(fold_aurocs)), 4) if fold_aurocs else float("nan"),
                "fold_std_auroc": round(float(np.std(fold_aurocs, ddof=1)), 4) if len(fold_aurocs) > 1 else 0.0,
                "fold_mean_auprc": round(float(np.mean(fold_auprcs)), 4) if fold_auprcs else float("nan"),
                "fold_std_auprc": round(float(np.std(fold_auprcs, ddof=1)), 4) if len(fold_auprcs) > 1 else 0.0,
                "oof_metrics_raw": oof_metrics,
                "oof_metrics_platt": platt_metrics,
                "oof_bootstrap_ci95": ci95,
                "icu_subgroup_metrics": icu_metrics,
                "per_fold": fold_results,
            }
            metrics_json_path = active_out_dir / f"metrics_{MODEL_KEY}_{run_tag}.json"
            write_result(metrics_json_path, json.dumps(metrics_payload, indent=2, ensure_ascii=False))

            row = {
                "model": MODEL_KEY,
                "dataset": ds_key,
                "track": track_tag,
                "text_col": text_col,
                "folds_run": str(completed_folds),
                "n": int(len(oof_all)),
                "pos": int(y_true_all.sum()),
                "fold_auroc_mean": metrics_payload["fold_mean_auroc"],
                "fold_auroc_sd": metrics_payload["fold_std_auroc"],
                "oof_auroc": oof_metrics["auroc"],
                "oof_auroc_ci95": str(ci95["auroc_ci95"]),
                "oof_auprc": oof_metrics["auprc"],
                "oof_auprc_ci95": str(ci95["auprc_ci95"]),
                "brier_raw": oof_metrics["brier"],
                "brier_platt": platt_metrics["brier"],
                "ece_raw": oof_metrics["ece"],
                "ece_platt": platt_metrics["ece"],
                "platt_applied": platt_applied,
                "icu_auroc": icu_metrics["auroc"] if icu_metrics else None,
                "icu_auprc": icu_metrics["auprc"] if icu_metrics else None,
                "unk_rate_pct": tok_stats["unk_rate_pct"],
                "max_tokens": tok_stats["max_tokens"],
            }
            summary_rows.append(row)

            cal_note = f"-> {row['ece_platt']:.4f} (Platt)" if platt_applied else "(single-fold raw)"
            print(
                f"==> DONE [{run_tag}] Fold AUROC={row['fold_auroc_mean']:.4f}±{row['fold_auroc_sd']:.4f} | "
                f"OOF AUROC={row['oof_auroc']:.4f} {row['oof_auroc_ci95']} | "
                f"OOF AUPRC={row['oof_auprc']:.4f} | ECE={row['ece_raw']:.4f} {cal_note}"
            )

    out_df = pd.DataFrame(summary_rows)
    report_key = MODEL_KEY
    tracks_run = {track for _, _, tracks in run_plan for track in tracks}
    if "text_genhpf" in tracks_run:
        report_key += "_GENHPF" if len(tracks_run) == 1 else "_MIXED"
    out_df.attrs.update(output_dir=active_out_dir, report_key=report_key)
    summary_csv_path = active_out_dir / f"results_summary_{report_key}.csv"
    if not out_df.empty:
        write_result(summary_csv_path, out_df.to_csv(index=False))
        print(f"\\nSaved master summary -> {summary_csv_path}")
    return out_df


# ==============================================================================
# ★ 실행 호출부 (인자로 원하는 데이터셋 / 트랙 / Fold만 골라서 실행 가능) ★
#
#   [1] 기본 실행 — 4개 데이터셋 × text_genhpf × 5개 fold:
#       summary_df = run_experiment()
#
#   [2] 기존 텍스트 선택 예시: 한국 VitalDB의 원본 4트랙 (Fold 0)
#       summary_df = run_experiment(
#           datasets=["vitaldb_mortality", "vitaldb_aki"],
#           tracks=["text_en_raw", "text_en_lnh", "text_ko_en_raw", "text_ko_en_lnh"],
#           folds=[0],
#       )
#
#   [3] 기존 텍스트 선택 예시: 해외 PhysioNet의 원본 영문 2트랙 (Fold 0)
#       summary_df = run_experiment(
#           datasets=["p12_mortality", "p12_aki"],
#           tracks=["text_en_raw", "text_en_lnh"],
#           folds=[0],
#       )
#
#   [4] 초고속 1개 조합 테스트 (예: VitalDB AKI × EN_LNH × Fold 0):
#       summary_df = run_experiment(datasets=["vitaldb_aki"], tracks=["text_en_lnh"], folds=[0])
#
#   [5] 전체 5-fold를 명시해서 실행:
#       summary_df = run_experiment(folds=[0, 1, 2, 3, 4])
# ==============================================================================
summary_df = run_experiment()
summary_df
''',
            cell_id=f"{id_prefix}-cell-07-runner",
        )
    )

    # --- Cell 8: ROC & PR Curve Visualization ---
    cells.append(
        make_code_cell(
            '''# ==================== 7. VISUALIZE OOF ROC & PR CURVES ====================
output_dir = summary_df.attrs["output_dir"]
oof_files = [
    output_dir / f"oof_{MODEL_KEY}_{row.dataset}__{row.track}.csv"
    for row in summary_df.itertuples(index=False)
]
if oof_files:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
    for fpath in oof_files:
        tag = fpath.stem.replace(f"oof_{MODEL_KEY}_", "")
        odf = pd.read_csv(fpath)
        yt = odf["y_true"].to_numpy(dtype=int)
        yp = odf["y_prob"].to_numpy(dtype=float)
        if len(np.unique(yt)) < 2 or not np.all(np.isfinite(yp)):
            continue
        fpr, tpr, _ = roc_curve(yt, yp)
        prec, rec, _ = precision_recall_curve(yt, yp)
        auroc = roc_auc_score(yt, yp)
        auprc = average_precision_score(yt, yp)
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{tag} (AUC={auroc:.3f})")
        axes[1].plot(rec, prec, lw=1.8, label=f"{tag} (AP={auprc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_title(f"{MODEL_KEY} — ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].set_title(f"{MODEL_KEY} — Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    plot_path = output_dir / f"roc_pr_curves_{summary_df.attrs['report_key']}.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.show()
    print(f"Saved plot -> {plot_path}")
else:
    print("No OOF CSV files found to plot.")
''',
            cell_id=f"{id_prefix}-cell-08-plots",
        )
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "cells": cells,
    }


def validate_notebook_syntax(nb: Dict[str, Any], label: str) -> None:
    """Parse every code cell in the notebook with ast.parse to guarantee valid Python syntax."""
    seen_ids = set()
    for idx, cell in enumerate(nb["cells"]):
        cid = cell.get("id")
        if not cid or cid in seen_ids:
            raise ValueError(f"Missing or duplicate cell id {cid!r} in {label} cell {idx}")
        seen_ids.add(cid)
        if cell.get("cell_type") != "code":
            continue
        code = "".join(cell.get("source", []))
        try:
            ast.parse(code, filename=f"{label}:cell_{idx}")
        except SyntaxError as exc:
            raise SyntaxError(f"Syntax error in {label} code cell {idx}: {exc}") from exc


def atomic_write_notebook(nb: Dict[str, Any], dest_path: Path) -> int:
    """Write nbformat JSON atomically and return size in bytes."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, dest_path)
    return dest_path.stat().st_size


def generate_notebooks(
    output_dir: Path,
    model_keys: Sequence[str] = tuple(MODEL_SPECS.keys()),
    editions: Sequence[str] = tuple(EDITION_SPECS.keys()),
) -> Dict[str, Dict[str, Any]]:
    """Build, syntax-validate, and write the requested model x edition notebooks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Dict[str, Any]] = {}

    for edition in editions:
        if edition not in EDITION_SPECS:
            raise ValueError(f"Unsupported edition: {edition!r}")
        ed = EDITION_SPECS[edition]
        ed_dir = output_dir / ed["subdir"]
        for key in model_keys:
            if key not in MODEL_SPECS:
                raise ValueError(f"Unsupported model key: {key!r}")
            nb = build_notebook_dict(key, edition)
            filename = f"{ed['file_prefix']}{key}.ipynb"
            validate_notebook_syntax(nb, filename)
            dest = ed_dir / filename
            size_bytes = atomic_write_notebook(nb, dest)
            report[f"{edition}/{key}"] = {
                "file": str(dest),
                "edition": edition,
                "model_key": key,
                "hf_id": MODEL_SPECS[key]["hf_id"],
                "n_cells": len(nb["cells"]),
                "size_bytes": size_bytes,
            }

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Generate 10 clinical BERT fine-tuning notebooks (5 models x Kaggle/ipynb editions)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "notebooks",
        help="Root output directory containing kaggle/ and ipynb/ folders (default: ehr-serialization-benchmark/notebooks/).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_SPECS.keys()),
        choices=list(MODEL_SPECS.keys()),
        help="Model presets to generate (default: all 5 models).",
    )
    parser.add_argument(
        "--editions",
        nargs="+",
        default=list(EDITION_SPECS.keys()),
        choices=list(EDITION_SPECS.keys()),
        help="Notebook editions to generate (default: kaggle and ipynb).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    report = generate_notebooks(
        output_dir=args.output_dir,
        model_keys=args.models,
        editions=args.editions,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
