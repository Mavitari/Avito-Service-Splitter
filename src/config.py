import os
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent

DATA_DIR = ROOT_DIR / "experiments"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATASET_PATH = DATA_DIR / "rnc_dataset_markup.csv"
SPLIT_RANDOM_STATE = 42
DICT_PATH = DATA_DIR / "rnc_mic_key_phrases.csv"
EMBED_CACHE_PATH = ARTIFACTS_DIR / "embeddings.npy"
MODEL_PATH = ARTIFACTS_DIR / "split_classifier.pkl"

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

OPTUNA_N_TRIALS = 50
OPTUNA_SEED = 42
LOGREG_MAX_ITER = 10_000
# Порог вероятности класса «в split» для predict. Ниже порог → выше recall, ниже precision.
SPLIT_PROBA_THRESHOLD = 0.5
# classifier | detector_only | classifier_fallback_detector
SPLIT_INFERENCE_MODE: str = "classifier"
# Только для classifier_fallback_detector: подставлять весь детект, если clf дал [], только при
# числе кандидатов <= N (иначе слишком много FP). None = без ограничения (макс. recall, низкий precision).
SPLIT_FALLBACK_MAX_CANDIDATES: int | None = 3
# True: только эмбеддинг описания (без one-hot кандидата и без CTX_COLS).
SPLIT_CLASSIFIER_EMBED_ONLY = True
# PCA только над блоком эмбеддинга (после StandardScaler). None или 0 = выключено.
SPLIT_EMBED_PCA_N_COMPONENTS: int | None = 164
# Параллельные trials Optuna (-1 = все доступные ядра).
OPTUNA_N_JOBS = -1
# Параллельные фолды в cross_val_score внутри каждого trial (-1 = все ядра).
OPTUNA_CV_N_JOBS = -1

LLM_MODEL = "google/gemini-2.5-flash"
LLM_MAX_TOKENS = 1000
LLM_TEMPERATURE = 0

API_HOST = "0.0.0.0"
API_PORT = 8000