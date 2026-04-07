import time
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBED_BATCH_SIZE,
    EMBED_CACHE_PATH,
    EMBED_HF_LOCAL_FILES_ONLY,
    EMBED_INSTRUCT_TASK,
    EMBED_MODEL,
    EMBED_PREFIX,
)


def _format_embed_text(text: str) -> str:
    if EMBED_INSTRUCT_TASK:
        return f"Instruct: {EMBED_INSTRUCT_TASK}\nQuery: {text}"
    return f"{EMBED_PREFIX}{text}"


def _is_transient_hub_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "remoteprotocol" in name or "remote protocol" in msg:
        return True
    if "disconnected" in msg or "connection reset" in msg or "connection aborted" in msg:
        return True
    if "timeout" in name or "timed out" in msg:
        return True
    if "temporar" in msg or "rate limit" in msg or "503" in msg or "502" in msg:
        return True
    return False


def _load_sentence_transformer(model_id: str, *, device: str, local_files_only: bool) -> SentenceTransformer:
    """Несколько попыток при обрыве Hugging Face Hub (RemoteProtocolError и т.п.)."""
    delays_sec = (0, 4, 12, 30, 60)
    last: BaseException | None = None
    for attempt, delay in enumerate(delays_sec):
        if delay:
            time.sleep(delay)
        try:
            kwargs: dict[str, Any] = {"device": device}
            if local_files_only:
                kwargs["local_files_only"] = True
            try:
                return SentenceTransformer(model_id, **kwargs)
            except TypeError:
                kwargs.pop("local_files_only", None)
                return SentenceTransformer(model_id, **kwargs)
        except Exception as e:
            last = e
            if local_files_only or attempt == len(delays_sec) - 1:
                raise
            if not _is_transient_hub_error(e):
                raise
    assert last is not None
    raise last


class Embedder:
    def __init__(self) -> None:
        import torch

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        if EMBED_HF_LOCAL_FILES_ONLY:
            print("EMBED_HF_LOCAL_FILES_ONLY: загрузка модели только из локального кэша HF.")
        self.model = _load_sentence_transformer(
            EMBED_MODEL,
            device=self.device,
            local_files_only=EMBED_HF_LOCAL_FILES_ONLY,
        )
        self.dim = self.model.get_sentence_embedding_dimension()

        self._cache: dict[str, np.ndarray] = {}

    def load_cache(self, texts: list[str]) -> None:
        if EMBED_CACHE_PATH.exists():
            all_embs = np.load(EMBED_CACHE_PATH)
            bad_shape = all_embs.shape[0] != len(texts) or (
                all_embs.ndim == 2 and all_embs.shape[1] != self.dim
            )
            if bad_shape:
                print(
                    f"Кэш эмбеддингов {all_embs.shape} не совпадает с ожиданием "
                    f"({len(texts)} текстов, dim={self.dim}), пересчитываю."
                )
                self.encode_and_cache(texts)
                return
            for i, text in enumerate(texts):
                self._cache[text] = all_embs[i]
            print(f"Кэш загружен: {all_embs.shape}")
        else:
            self.encode_and_cache(texts)

    def encode_and_cache(self, texts: list[str]) -> None:
        all_embs = self.model.encode(
            [_format_embed_text(t) for t in texts],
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
            [_format_embed_text(text)],
            normalize_embeddings=True,
        )[0]
        self._cache[text] = emb
        return emb