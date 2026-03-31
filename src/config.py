from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent

DATA_DIR = ROOT_DIR / "experiments"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATASET_PATH = DATA_DIR / "rnc_dataset.csv"
DICT_PATH = DATA_DIR / "rnc_mic_key_phrases.csv"
EMBED_CACHE_PATH = DATA_DIR / "embeddings.npy"
MODEL_PATH = ARTIFACTS_DIR / "split_classifier.pkl"

EMBED_MODEL = "intfloat/multilingual-e5-large-instruct"
EMBED_BATCH_SIZE = 128
EMBED_PREFIX = "query: "

CLASSIFIER_C_VALUES = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 40.0, 50.0, 60.0, 65.0, 70.0]

LLM_MODEL = "google/gemini-2.5-flash"
LLM_MAX_TOKENS = 200
LLM_TEMPERATURE = 0

API_HOST = "0.0.0.0"
API_PORT = 8000