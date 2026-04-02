import pickle
from pathlib import Path

import numpy as np
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.classification.embedder import Embedder
from src.classification.features import CTX_COLS, extract_ctx
from src.config import OPTUNA_N_TRIALS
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
    ) -> np.ndarray:
        emb = self.embedder.encode(description)

        oh = np.zeros(len(self.all_mcs), dtype=np.float32)
        oh[self.mc_idx[mc_id]] = 1.0

        ctx = extract_ctx(description, mc_id, self.mc_dict, source_mc_id)
        ctx_arr = np.array([ctx[c] for c in CTX_COLS], dtype=np.float32)

        return np.concatenate([emb, oh, ctx_arr])

    def build_dataset(self, df) -> tuple[np.ndarray, np.ndarray]:
        rows_x = []
        rows_y = []
        for _, row in df.iterrows():
            candidates = set(row.targetDetectedMcIds) - {row.sourceMcId}
            split_set = set(row.targetSplitMcIds)
            for mc_id in candidates:
                x = self._build_x(row.description, mc_id, row.sourceMcId)
                rows_x.append(x)
                rows_y.append(int(mc_id in split_set))
        return np.array(rows_x), np.array(rows_y)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> None:
        X_full = np.vstack([X_train, X_val])
        y_full = np.concatenate([y_train, y_val])

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        def objective(trial: optuna.Trial) -> float:
            C = trial.suggest_float("C", 1e-3, 100.0, log=True)
            clf = LogisticRegression(C=C, l1_ratio=0, max_iter=1000, solver="lbfgs")
            scores = cross_val_score(clf, X_full, y_full, cv=cv, scoring="f1", n_jobs=-1)
            return scores.mean()

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=OPTUNA_N_TRIALS)

        best_C = study.best_params["C"]
        print(f"\nOptuna best C: {best_C:.6f} (cv f1={study.best_value:.4f})")

        self.clf = LogisticRegression(
            C=best_C, l1_ratio=0, max_iter=1000, solver="lbfgs",
        )
        self.clf.fit(X_full, y_full)

        val_preds = self.clf.predict(X_val)
        f1 = f1_score(y_val, val_preds)
        prec = precision_score(y_val, val_preds, zero_division=0)
        rec = recall_score(y_val, val_preds, zero_division=0)
        print(f"Val: f1={f1:.4f}  prec={prec:.4f}  rec={rec:.4f}")

    def predict(
        self,
        description: str,
        candidates: list[int],
        source_mc_id: int,
    ) -> list[int]:
        if self.clf is None:
            raise RuntimeError("Классификатор не обучен. Запустите fit() или load().")
        result = []
        for mc_id in candidates:
            x = self._build_x(description, mc_id, source_mc_id).reshape(1, -1)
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
