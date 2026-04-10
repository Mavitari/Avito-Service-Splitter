"""Row-level P(shouldSplit): эмбеддинг + скаляры; LogisticRegression."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.classification.embedder import Embedder
from src.classification.features import HEAD_FEATURE_KEYS, compute_head_features
from src.classification.split_classifier import _EmbedPCABlock
import src.config as _cfg
from src.config import (
    CV_N_JOBS,
    CV_RANDOM_STATE,
    LOGREG_C_GRID,
    LOGREG_MAX_ITER,
    SHOULD_SPLIT_HEAD_CALIBRATE_TEMPERATURE,
    SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS,
    SHOULD_SPLIT_HEAD_LR_C,
    SHOULD_SPLIT_HEAD_USE_C_GRID,
)

SHOULD_SPLIT_HEAD_CV_FOLDS = int(
    getattr(_cfg, "SHOULD_SPLIT_HEAD_CV_FOLDS", 5)
)


def _scalar_features(description: str, n_candidates: int, n_detected_total: int) -> np.ndarray:
    L = min(len(description), 8000)
    return np.array(
        [
            np.log1p(n_candidates),
            1.0 if n_candidates > 0 else 0.0,
            np.log1p(n_detected_total),
            float(L) / 8000.0,
        ],
        dtype=np.float32,
    )


def _prep_step_list(
    *,
    n_emb_dims: int,
    pca_n_components: int | None,
) -> list[tuple[str, object]]:
    steps: list[tuple[str, object]] = [("scaler", StandardScaler())]
    if pca_n_components is not None and pca_n_components > 0:
        steps.append(
            (
                "emb_pca",
                _EmbedPCABlock(
                    n_emb_dims=n_emb_dims,
                    n_components=pca_n_components,
                    random_state=CV_RANDOM_STATE,
                ),
            )
        )
    return steps


def _make_prep_pipeline(
    *,
    n_emb_dims: int,
    pca_n_components: int | None,
) -> Pipeline:
    return Pipeline(_prep_step_list(n_emb_dims=n_emb_dims, pca_n_components=pca_n_components))


def _make_logreg_pipeline(
    C: float,
    *,
    n_emb_dims: int,
    pca_n_components: int | None,
) -> Pipeline:
    steps = _prep_step_list(n_emb_dims=n_emb_dims, pca_n_components=pca_n_components)
    steps.append(
        (
            "clf",
            LogisticRegression(
                C=float(C),
                class_weight="balanced",
                max_iter=LOGREG_MAX_ITER,
                solver="lbfgs",
            ),
        )
    )
    return Pipeline(steps)


def _extract_head_ctx(text: str) -> np.ndarray:
    """Контекстные фичи уровня строки (без mc_id) для ShouldSplitHead."""
    d = compute_head_features(text)
    return np.array([d[k] for k in HEAD_FEATURE_KEYS], dtype=np.float32)


class ShouldSplitHead:
    """Обучается на уровне объявления; split_gate: пороги SPLIT_GATE_* из config."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._pipe: Pipeline | None = None
        self.best_C: float = float(SHOULD_SPLIT_HEAD_LR_C)
        self.threshold: float = 0.5
        self._proba_temperature: float = 1.0
        # Совместимость: голову всегда обучаем как LogReg.
        self.use_torch_mlp: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._pipe is not None

    def _row_features(
        self,
        description: str,
        n_candidates: int,
        n_detected_total: int,
    ) -> np.ndarray:
        emb = np.asarray(self.embedder.encode(description), dtype=np.float32)
        scalar = _scalar_features(description, n_candidates, n_detected_total)
        ctx = _extract_head_ctx(description)
        return np.concatenate([emb, scalar, ctx])

    def build_matrix(
        self,
        df: pd.DataFrame,
        detected_per_row: list[list[int]],
    ) -> tuple[np.ndarray, np.ndarray]:
        rows_x: list[np.ndarray] = []
        rows_y: list[bool] = []
        for (_, row), det in zip(df.iterrows(), detected_per_row, strict=True):
            src = int(row.sourceMcId)
            n_det = len(det)
            n_cand = len([mc for mc in det if mc != src])
            rows_x.append(self._row_features(row.description, n_cand, n_det))
            rows_y.append(bool(row.shouldSplit))
        return np.stack(rows_x), np.asarray(rows_y, dtype=bool)

    def _predict_logits_raw(self, X: np.ndarray) -> np.ndarray:
        if self._pipe is None:
            raise RuntimeError("ShouldSplitHead не обучен.")
        return np.asarray(self._pipe.decision_function(X), dtype=np.float64)

    def _maybe_calibrate_temperature(self, X_val: np.ndarray, y_val: np.ndarray) -> None:
        self._proba_temperature = 1.0
        if not SHOULD_SPLIT_HEAD_CALIBRATE_TEMPERATURE:
            return
        y = np.asarray(y_val).astype(bool)
        if y.size < 2 or (not bool(y.any())) or bool(y.all()):
            return
        logits = self._predict_logits_raw(X_val)
        best_t, best_nll = 1.0, float("inf")
        ts = np.unique(
            np.concatenate(
                [np.geomspace(0.2, 5.0, num=40, dtype=np.float64), np.array([1.0])]
            )
        )
        for t in ts:
            z = logits / max(float(t), 1e-9)
            p = 1.0 / (1.0 + np.exp(-z))
            p = np.clip(p, 1e-9, 1.0 - 1e-9)
            yf = y.astype(np.float64)
            nll = -np.mean(yf * np.log(p) + (1.0 - yf) * np.log(1.0 - p))
            if nll < best_nll:
                best_nll, best_t = float(nll), float(t)
        self._proba_temperature = best_t
        print(
            f"ShouldSplitHead: temperature scaling на val, T={best_t:.4f} "
            f"(мин. NLL={best_nll:.4f})"
        )

    def fit(
        self,
        df_train: pd.DataFrame,
        train_detected: list[list[int]],
        df_val: pd.DataFrame,
        val_detected: list[list[int]],
    ) -> None:
        X_train, y_train = self.build_matrix(df_train, train_detected)
        X_val, y_val = self.build_matrix(df_val, val_detected)

        n_emb = int(self.embedder.dim)
        pca_n = (
            SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS
            if SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS is not None
            and SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS > 0
            else None
        )

        n_pos = int(y_train.sum())
        n_neg = int(len(y_train) - n_pos)
        max_strat_k = min(n_pos, n_neg)
        k_folds = min(SHOULD_SPLIT_HEAD_CV_FOLDS, max_strat_k) if max_strat_k >= 2 else 0

        grid = (
            tuple(float(c) for c in LOGREG_C_GRID)
            if SHOULD_SPLIT_HEAD_USE_C_GRID
            else (float(SHOULD_SPLIT_HEAD_LR_C),)
        )
        reg_name = "C"

        if not SHOULD_SPLIT_HEAD_USE_C_GRID:
            self.best_C = float(grid[0])
            print(
                f"ShouldSplitHead: фиксированный {reg_name}={self.best_C:.6g} "
                f"(SHOULD_SPLIT_HEAD_USE_C_GRID=False, LogReg)"
            )
        else:
            best_score = -1.0
            self.best_C = float(grid[0])
            if k_folds >= 2:
                cv = StratifiedKFold(
                    n_splits=k_folds, shuffle=True, random_state=CV_RANDOM_STATE
                )
                metric_name = f"CV-F1(train, {k_folds}-fold)"
                for reg in grid:
                    pipe = _make_logreg_pipeline(
                        float(reg),
                        n_emb_dims=n_emb,
                        pca_n_components=pca_n,
                    )
                    scores = cross_val_score(
                        pipe,
                        X_train,
                        y_train,
                        cv=cv,
                        scoring="f1",
                        n_jobs=CV_N_JOBS,
                    )
                    score = float(scores.mean())
                    if score > best_score:
                        best_score = score
                        self.best_C = float(reg)
            else:
                metric_name = "F1(val, thr=0.5) [мало примеров для stratified CV]"
                for reg in grid:
                    pipe = _make_logreg_pipeline(
                        float(reg),
                        n_emb_dims=n_emb,
                        pca_n_components=pca_n,
                    )
                    pipe.fit(X_train, y_train)
                    proba = pipe.predict_proba(X_val)[:, 1]
                    pred = proba >= 0.5
                    score = float(f1_score(y_val, pred, pos_label=True, zero_division=0))
                    if score > best_score:
                        best_score = score
                        self.best_C = float(reg)
            print(
                f"ShouldSplitHead (LogReg): grid best {reg_name}={self.best_C:.6g} "
                f"{metric_name}={best_score:.4f} (|grid|={len(grid)})"
            )

        self._pipe = _make_logreg_pipeline(
            self.best_C,
            n_emb_dims=n_emb,
            pca_n_components=pca_n,
        )
        self._pipe.fit(X_train, y_train)
        if pca_n is not None and "emb_pca" in self._pipe.named_steps:
            ep = self._pipe.named_steps["emb_pca"]
            print(
                f"ShouldSplitHead PCA на эмбеддинге: {n_emb} -> {ep.pca_.n_components_} "
                f"компонент (запрошено до {pca_n})"
            )
        self.apply_val_calibration(X_val, y_val)

    def apply_val_calibration(self, X_val: np.ndarray, y_val: np.ndarray) -> None:
        """Temperature scaling и диагностика порога по val (после fit пайплайна)."""
        self._maybe_calibrate_temperature(X_val, y_val)
        self.print_val_row_diagnostics(X_val, y_val)

    def f1_positive_at_threshold(
        self,
        X: np.ndarray,
        y: np.ndarray,
        thr: float = 0.5,
    ) -> float:
        """F1 для класса shouldSplit при пороге по P(shouldSplit)."""
        if not self.is_fitted:
            raise RuntimeError("ShouldSplitHead не обучен.")
        proba = self.predict_proba(X)[:, 1]
        return float(
            f1_score(y, proba >= float(thr), pos_label=True, zero_division=0)
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Как у sklearn: shape (n, 2), столбец 1 — P(shouldSplit), после temperature scaling."""
        logits = self._predict_logits_raw(X)
        t = float(self._proba_temperature)
        z = logits / max(t, 1e-9)
        p1 = 1.0 / (1.0 + np.exp(-z))
        p1 = np.clip(p1, 1e-12, 1.0 - 1e-12)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def print_val_row_diagnostics(self, X_val: np.ndarray, y_val: np.ndarray) -> None:
        if not self.is_fitted:
            return
        val_proba = self.predict_proba(X_val)[:, 1]
        f1_half = float(
            f1_score(y_val, val_proba >= 0.5, pos_label=True, zero_division=0)
        )
        print(f"ShouldSplitHead: val F1@0.5 (фикс. порог)={f1_half:.4f}")

        best_t, best_f1 = 0.5, -1.0
        for t in np.linspace(0.05, 0.95, 91):
            pred = val_proba >= t
            f1 = f1_score(y_val, pred, pos_label=True, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        self.threshold = float(best_t)
        pred_best = val_proba >= self.threshold
        acc = accuracy_score(y_val, pred_best)
        pos_p = val_proba[y_val]
        neg_p = val_proba[~y_val]

        def qtile(a: np.ndarray, p: float) -> float:
            return float(np.quantile(a, p)) if len(a) else float("nan")

        print(
            f"ShouldSplitHead: val F1(shouldSplit)={best_f1:.4f}, "
            f"accuracy@thr={acc:.4f}, point_thr={self.threshold:.4f} "
            f"(split_gate: SPLIT_GATE_LOW/HIGH в config)"
        )
        if len(pos_p) and len(neg_p):
            print(
                f"  val P(shouldSplit) квантили: true q25/q50/q75="
                f"{qtile(pos_p, 0.25):.3f}/{qtile(pos_p, 0.5):.3f}/{qtile(pos_p, 0.75):.3f}, "
                f"false q75={qtile(neg_p, 0.75):.3f}"
            )

    def print_ctx_importance(self) -> None:
        """Веса ctx после scaler (+ опц. PCA на эмбеддинге); класс 1 = shouldSplit."""
        if self._pipe is None:
            return
        clf = self._pipe.named_steps["clf"]
        coef = np.asarray(clf.coef_).ravel()
        d_emb = int(self.embedder.dim)
        n_scalar = 4
        keys = HEAD_FEATURE_KEYS
        n_ctx = len(keys)
        pca_step = self._pipe.named_steps.get("emb_pca")
        n_head = int(pca_step.pca_.n_components_) if pca_step is not None else d_emb
        expected = n_head + n_scalar + n_ctx
        if coef.shape[0] != expected:
            print(
                f"[ShouldSplitHead коэффициенты] пропуск: len(coef)={coef.shape[0]}, "
                f"ожидалось head+scalars+ctx={n_head}+{n_scalar}+{n_ctx}"
            )
            return
        head_coef = coef[:n_head]
        ctx = coef[n_head + n_scalar :]
        print("=" * 60)
        print("ShouldSplitHead: коэффициенты LogReg (после scaler), класс 1 = shouldSplit")
        if pca_step is not None:
            print(
                f"Первые {n_head} весов — в пространстве PCA эмбеддинга "
                f"({d_emb}d -> {n_head}d)."
            )
        print(
            "— Контекстные фичи (HEAD_FEATURE_KEYS), по убыванию |w| —"
        )
        for name, w in sorted(zip(keys, ctx, strict=True), key=lambda t: -abs(t[1])):
            print(f"  {name:34s}  w={w:+.5f}  |w|={abs(w):.5f}")
        print(
            f"— Блок эмб/PCA: dim={n_head}, mean|w|={np.mean(np.abs(head_coef)):.5f}, "
            f"||w||_2={np.linalg.norm(head_coef):.4f}"
        )
        print("=" * 60)

    def predict_proba_positive(
        self,
        description: str,
        n_candidates: int,
        *,
        n_detected_total: int,
    ) -> float:
        x = self._row_features(description, n_candidates, n_detected_total).reshape(1, -1)
        return float(self.predict_proba(x)[0, 1])

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "pipeline": self._pipe,
                    "threshold": self.threshold,
                    "best_C": self.best_C,
                    "proba_temperature": self._proba_temperature,
                    "use_torch_mlp": False,
                },
                f,
            )
        print(f"ShouldSplitHead сохранён: {path}")

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        self.threshold = float(obj.get("threshold", 0.5))
        self.best_C = float(obj.get("best_C", SHOULD_SPLIT_HEAD_LR_C))
        self._proba_temperature = float(obj.get("proba_temperature", 1.0))
        self.use_torch_mlp = False

        if obj.get("use_mlp", False):
            raise RuntimeError(
                "ShouldSplitHead: pickle со старым sklearn MLP больше не поддерживается — "
                "переобучите голову (LogReg)."
            )

        if obj.get("use_torch_mlp", False):
            raise RuntimeError(
                "ShouldSplitHead: в артефакте сохранена PyTorch-голова — "
                "переобучите голову (поддерживается только LogisticRegression)."
            )

        if "pipeline" in obj:
            self._pipe = obj["pipeline"]
            clf = self._pipe.named_steps.get("clf")
            if clf is not None and clf.__class__.__name__ == "MLPClassifier":
                raise RuntimeError(
                    "ShouldSplitHead: в pipeline обнаружен sklearn MLPClassifier — "
                    "переобучите голову."
                )
        else:
            self._pipe = Pipeline(
                [
                    ("scaler", obj["scaler"]),
                    ("clf", obj["clf"]),
                ]
            )
            clf = self._pipe.named_steps.get("clf")
            if clf is not None and clf.__class__.__name__ == "MLPClassifier":
                raise RuntimeError(
                    "ShouldSplitHead: в pipeline обнаружен sklearn MLPClassifier — "
                    "переобучите голову."
                )
            self.best_C = float(getattr(self._pipe.named_steps["clf"], "C", SHOULD_SPLIT_HEAD_LR_C))
        print(
            f"ShouldSplitHead загружен: {path} "
            f"(C={self.best_C:.4g}, point_thr={self.threshold:.4f}, LogReg)"
        )
