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
LOGREG_C_GRID: tuple[float, ...] = tuple(map(float, np.logspace(-3, 2, 13)))
# Порог вероятности класса «в split» для SplitClassifier в зоне между порогами гейта.
SPLIT_PROBA_THRESHOLD = 0.5
# ShouldSplitHead: >= HIGH — весь детект; <= LOW — []; между — классификатор (нужно LOW < HIGH).
SPLIT_GATE_HIGH_THRESHOLD = 0.78
SPLIT_GATE_LOW_THRESHOLD = 0.32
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
