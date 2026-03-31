import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score

from src.classification.embedder import Embedder
from src.classification.features import CTX_COLS, extract_ctx
from src.config import CLASSIFIER_C_VALUES
from src.data.schemas_data import McCategory


class SplitClassifier:
    def __init__(self, mc_dict: dict[int, McCategory], embedder: Embedder) -> None:
        self.mc_dict = mc_dict
        self.embedder = embedder
        self.all_mcs = sorted(mc_dict.keys())
        self.mc_idx = {mc: i for i, mc in enumerate(self.all_mcs)}
        self.clf: LogisticRegression | None = None

    def _build_x(
        self,
        description: str,
        mc_id: int,
        source_mc_id: int,
        n_total_categories: int,
    ) -> np.ndarray:
        emb = self.embedder.encode(description)

        oh = np.zeros(len(self.all_mcs), dtype=np.float32)
        oh[self.mc_idx[mc_id]] = 1.0

        ctx = extract_ctx(description, mc_id, self.mc_dict, source_mc_id)
        ctx["n_total_categories"] = n_total_categories
        ctx_arr = np.array([ctx[c] for c in CTX_COLS], dtype=np.float32)

        return np.concatenate([emb, oh, ctx_arr])

    def build_dataset(self, df) -> tuple[np.ndarray, np.ndarray]:
        rows_x = []
        rows_y = []
        for _, row in df.iterrows():
            candidates = set(row.targetDetectedMcIds) - {row.sourceMcId}
            split_set = set(row.targetSplitMcIds)
            n_total = len(row.targetDetectedMcIds)
            for mc_id in candidates:
                x = self._build_x(row.description, mc_id, row.sourceMcId, n_total)
                rows_x.append(x)
                rows_y.append(int(mc_id in split_set))
        return np.array(rows_x), np.array(rows_y)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> None:
        best_C, best_f1 = 1.0, -1.0
        for C in CLASSIFIER_C_VALUES:
            clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
            clf.fit(X_train, y_train)
            f1 = f1_score(y_val, clf.predict(X_val))
            prec = precision_score(y_val, clf.predict(X_val), zero_division=0)
            rec = recall_score(y_val, clf.predict(X_val), zero_division=0)
            print(f"C={C:<5}: f1={f1:.4f}  prec={prec:.4f}  rec={rec:.4f}")
            if f1 > best_f1:
                best_f1, best_C = f1, C

        print(f"\nЛучший C: {best_C} (val f1={best_f1:.4f})")
        self.clf = LogisticRegression(C=best_C, max_iter=1000, solver="lbfgs")
        self.clf.fit(X_train, y_train)

    def predict(
        self,
        description: str,
        candidates: list[int],
        source_mc_id: int,
        n_total_categories: int,
    ) -> list[int]:
        if self.clf is None:
            raise RuntimeError("Классификатор не обучен. Запустите fit() или load().")
        result = []
        for mc_id in candidates:
            x = self._build_x(description, mc_id, source_mc_id, n_total_categories).reshape(1, -1)
            if self.clf.predict(x)[0] == 1:
                result.append(mc_id)
        return sorted(result)

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.clf, f)
        print(f"Модель сохранена: {path}")

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self.clf = pickle.load(f)
        print(f"Модель загружена: {path}")