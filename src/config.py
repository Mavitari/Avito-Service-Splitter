import os
from pathlib import Path

import numpy as np

try:
    ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    _cwd = Path.cwd().resolve()
    if (_cwd / "experiments" / "rnc_dataset_markup.csv").exists():
        ROOT_DIR = _cwd
    elif (_cwd.parent / "experiments" / "rnc_dataset_markup.csv").exists():
        ROOT_DIR = _cwd.parent
    else:
        ROOT_DIR = _cwd

DATA_DIR = ROOT_DIR / "experiments"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATASET_PATH = DATA_DIR / "rnc_dataset_markup.csv"
SPLIT_RANDOM_STATE = 42
DICT_PATH = DATA_DIR / "rnc_mic_key_phrases.csv"
EMBED_CACHE_PATH = ARTIFACTS_DIR / "embeddings.npy"
MODEL_PATH = ARTIFACTS_DIR / "split_classifier.pkl"
SHOULD_SPLIT_HEAD_PATH = ARTIFACTS_DIR / "should_split_head.pkl"
SHOULD_SPLIT_HEAD_LR_C = 1.0
# True: перебор C по LOGREG_C_GRID (CV-F1 по строке). False: только SHOULD_SPLIT_HEAD_LR_C.
SHOULD_SPLIT_HEAD_USE_C_GRID = True
SHOULD_SPLIT_HEAD_CV_FOLDS = 5
# PCA только над эмбеддингом (после StandardScaler; скаляры и HEAD ctx без PCA). None/0 — выкл.
SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS: int | None = 0
# False: LogisticRegression; True: PyTorch MLP (см. TORCH_* / OPTUNA_*).
SHOULD_SPLIT_HEAD_USE_TORCH_MLP = True
SHOULD_SPLIT_HEAD_TORCH_HIDDEN = 64
SHOULD_SPLIT_HEAD_TORCH_DROPOUT = 0.5
SHOULD_SPLIT_HEAD_TORCH_LR = 1e-3
# weight_decay AdamW; при SHOULD_SPLIT_HEAD_USE_C_GRID=True — перебор по сетке по val (torch: balanced acc.).
SHOULD_SPLIT_HEAD_TORCH_WEIGHT_DECAY = 1e-2
# Лог-сетка 1e-5 … 1e-1 (×1 и ×3 на декаду).
SHOULD_SPLIT_HEAD_TORCH_WEIGHT_DECAY_GRID: tuple[float, ...] = (
    1e-5,
    3e-5,
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
    3e-2,
    1e-1,
)
SHOULD_SPLIT_HEAD_TORCH_EPOCHS = 300
SHOULD_SPLIT_HEAD_TORCH_BATCH_SIZE = 64
SHOULD_SPLIT_HEAD_TORCH_PATIENCE = 30
# ReduceLROnPlateau по val F1@0.5 (mode=max).
SHOULD_SPLIT_HEAD_TORCH_PLATEAU_SCHEDULER = False
SHOULD_SPLIT_HEAD_TORCH_PLATEAU_FACTOR = 0.5
SHOULD_SPLIT_HEAD_TORCH_PLATEAU_PATIENCE = 8
# >0: множитель focal на BCE (pos_weight сохраняется). 0 — обычный BCE.
#0 / 0.85
SHOULD_SPLIT_HEAD_TORCH_FOCAL_GAMMA = 0
R = 0.5
# PyTorch-голова: подбор гиперпараметров через Optuna (максимизация mean F1@0.5 по StratifiedKFold на train).
# 0 — без Optuna: одна PCA из SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS, гиперы из TORCH_* / одна точка wd.
SHOULD_SPLIT_HEAD_TORCH_OPTUNA_TRIALS = 0
SHOULD_SPLIT_HEAD_TORCH_OPTUNA_CV_FOLDS = 5
# Параллельные trials Optuna (на CPU; на одной CUDA принудительно 1).
SHOULD_SPLIT_HEAD_TORCH_OPTUNA_N_JOBS = 1
SHOULD_SPLIT_HEAD_TORCH_OPTUNA_SEED = 42
# Категориальное пространство поиска (как раньше в сетке).
SHOULD_SPLIT_HEAD_TORCH_HPO_PCA_GRID: tuple[int, ...] = (0, 128, 256)
SHOULD_SPLIT_HEAD_TORCH_HPO_HIDDEN_GRID: tuple[int, ...] = (32, 64, 128)
SHOULD_SPLIT_HEAD_TORCH_HPO_DROPOUT_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)
SHOULD_SPLIT_HEAD_TORCH_HPO_LR_GRID: tuple[float, ...] = (3e-4, 1e-3, 3e-3)
# Диапазон weight_decay для suggest_float(log) — совпадает по охвату с TORCH_WEIGHT_DECAY_GRID.
SHOULD_SPLIT_HEAD_TORCH_OPTUNA_WD_LOW = 1e-5
SHOULD_SPLIT_HEAD_TORCH_OPTUNA_WD_HIGH = 1e-1

EMBED_MODEL = "ai-forever/sbert_large_nlu_ru"
EMBED_BATCH_SIZE = 32
# 1/true: только кэш HuggingFace (~/.cache/huggingface), без сети. export EMBED_HF_LOCAL_FILES_ONLY=1
EMBED_HF_LOCAL_FILES_ONLY = os.environ.get("EMBED_HF_LOCAL_FILES_ONLY", "").lower() in (
    "1",
    "true",
    "yes",
)
# Для e5 *-instruct: задать задачу; для обычных SBERT — None и при необходимости EMBED_PREFIX.
EMBED_INSTRUCT_TASK: str | None = None
EMBED_PREFIX = ""

CV_RANDOM_STATE = 42
LOGREG_MAX_ITER = 10_000
# Логарифмическая сетка C для LogReg (SplitClassifier; и ShouldSplitHead при SHOULD_SPLIT_HEAD_USE_C_GRID).
LOGREG_C_GRID: tuple[float, ...] = tuple(map(float, np.logspace(-4, 3, 20)))
# Порог вероятности класса «в split» для SplitClassifier в зоне между порогами гейта.
SPLIT_PROBA_THRESHOLD = 0.5
# ShouldSplitHead: >= HIGH — весь детект; <= LOW — []; между — классификатор (нужно LOW < HIGH).
SPLIT_GATE_HIGH_THRESHOLD = 0.50001
SPLIT_GATE_LOW_THRESHOLD = 0.5
# True: только эмбеддинг описания (без one-hot кандидата и без CTX_COLS).
SPLIT_CLASSIFIER_EMBED_ONLY = False
# PCA только над блоком эмбеддинга (после StandardScaler). None или 0 = выключено.
SPLIT_EMBED_PCA_N_COMPONENTS: int | None = 164
# Параллельные фолды в cross_val_score при переборе C (-1 = все доступные ядра).
CV_N_JOBS = -1

LLM_MODEL = "google/gemini-2.5-flash"
LLM_MAX_TOKENS = 1000
LLM_TEMPERATURE = 0

API_HOST = "0.0.0.0"
API_PORT = 8000
