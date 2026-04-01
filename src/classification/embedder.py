import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBED_BATCH_SIZE, EMBED_CACHE_PATH, EMBED_MODEL, EMBED_PREFIX


class Embedder:
    def __init__(self) -> None:
        import torch

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.model = SentenceTransformer(
            EMBED_MODEL,
            device=self.device
        )
        self.dim = self.model.get_sentence_embedding_dimension()

        self._cache: dict[str, np.ndarray] = {}

    def load_cache(self, texts: list[str]) -> None:
        if EMBED_CACHE_PATH.exists():
            all_embs = np.load(EMBED_CACHE_PATH)
            for i, text in enumerate(texts):
                self._cache[text] = all_embs[i]
            print(f"Кэш загружен: {all_embs.shape}")
        else:
            self.encode_and_cache(texts)

    def encode_and_cache(self, texts: list[str]) -> None:
        all_embs = self.model.encode(
            [EMBED_PREFIX + t for t in texts],
            batch_size=EMBED_BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        np.save(EMBED_CACHE_PATH, all_embs)
        for i, text in enumerate(texts):
            self._cache[text] = all_embs[i]
        print(f"Эмбеддинги сохранены: {all_embs.shape}")

    def encode(self, text: str) -> np.ndarray:
        if text in self._cache:
            return self._cache[text]
        emb = self.model.encode(
            [EMBED_PREFIX + text],
            normalize_embeddings=True,
        )[0]
        self._cache[text] = emb
        return emb