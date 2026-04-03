from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent

DATA_DIR = ROOT_DIR / "experiments"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATASET_PATH = DATA_DIR / "rnc_dataset.csv"
DICT_PATH = DATA_DIR / "rnc_mic_key_phrases.csv"
EMBED_CACHE_PATH = ARTIFACTS_DIR / "embeddings.npy"
MODEL_PATH = ARTIFACTS_DIR / "split_classifier.pkl"

EMBED_MODEL = "intfloat/multilingual-e5-small"
EMBED_BATCH_SIZE = 128
EMBED_PREFIX = "query: "

OPTUNA_N_TRIALS = 50

LLM_MODEL = "google/gemini-2.5-flash"
LLM_MAX_TOKENS = 1000
LLM_TEMPERATURE = 0

API_HOST = "0.0.0.0"
API_PORT = 8000