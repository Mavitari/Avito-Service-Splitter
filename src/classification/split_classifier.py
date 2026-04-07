import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.classification.embedder import Embedder
from src.classification.features import CTX_COLS, extract_ctx
from src.config import (
    CV_N_JOBS,
    CV_RANDOM_STATE,
    LOGREG_C_GRID,
    LOGREG_MAX_ITER,
    SPLIT_CLASSIFIER_EMBED_ONLY,
    SPLIT_EMBED_PCA_N_COMPONENTS,
    SPLIT_PROBA_THRESHOLD,
)
from src.data.schemas_data import McCategory
from src.metrics import evaluate_pipeline


class _EmbedPCABlock(BaseEstimator, TransformerMixin):
    """После StandardScaler: PCA только на первых n_emb_dims колонках (эмбеддинг), хвост без изменений."""

    def __init__(self, n_emb_dims: int, n_components: int, random_state: int = 42):
        self.n_emb_dims = n_emb_dims
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.n_emb_fit_ = min(self.n_emb_dims, X.shape[1])
        max_comp = min(
            self.n_components,
            self.n_emb_fit_,
            max(1, X.shape[0] - 1),
        )
        self.pca_ = PCA(n_components=max_comp, random_state=self.random_state)
        self.pca_.fit(X[:, : self.n_emb_fit_])
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        z = self.pca_.transform(X[:, : self.n_emb_fit_])
        if X.shape[1] <= self.n_emb_fit_:
            return z
        return np.hstack([z, X[:, self.n_emb_fit_ :]])


def _logreg_pipeline(
    C: float,
    *,
    n_emb_dims: int,
    pca_n_components: int | None,
) -> Pipeline:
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
    steps.append(
        (
            "clf",
            LogisticRegression(
                C=C,
                max_iter=LOGREG_MAX_ITER,
                solver="lbfgs",
                class_weight="balanced",
            ),
        )
    )
    return Pipeline(steps)


class SplitClassifier:
    def __init__(self, mc_dict: dict[int, McCategory], embedder: Embedder) -> None:
        self.mc_dict = mc_dict
        self.embedder = embedder
        self.all_mcs = sorted(mc_dict.keys())
        self.mc_idx = {mc: i for i, mc in enumerate(self.all_mcs)}
        self.clf: Pipeline | None = None
        self.pos_threshold: float = SPLIT_PROBA_THRESHOLD

    def _build_x(
        self,
        description: str,
        mc_id: int,
        source_mc_id: int,
    ) -> np.ndarray:
        emb = np.asarray(self.embedder.encode(description), dtype=np.float32)
        if SPLIT_CLASSIFIER_EMBED_ONLY:
            return emb

        oh = np.zeros(len(self.all_mcs), dtype=np.float32)
        oh[self.mc_idx[mc_id]] = 1.0

        ctx = extract_ctx(description, mc_id, self.mc_dict, source_mc_id)
        ctx_arr = np.array([ctx[c] for c in CTX_COLS], dtype=np.float32)

        return np.concatenate([emb, oh, ctx_arr])

    def build_dataset(
        self,
        df,
        detected_per_row: list[list[int]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Один ряд детекции на строку df; кандидаты как в predict(), метки по targetSplitMcIds."""
        rows_x = []
        rows_y = []
        for (_, row), detected in zip(df.iterrows(), detected_per_row, strict=True):
            candidates = set(detected) - {row.sourceMcId}
            split_set = set(row.targetSplitMcIds)
            for mc_id in candidates:
                x = self._build_x(row.description, mc_id, row.sourceMcId)
                rows_x.append(x)
                rows_y.append(int(mc_id in split_set))
        return np.array(rows_x), np.array(rows_y)

    def _pipeline_preds_with_threshold(
        self,
        pipe: Pipeline,
        val_df: pd.DataFrame,
        val_detected: list[list[int]],
        thr: float,
    ) -> list[list[int]]:
        out: list[list[int]] = []
        for (_, row), detected in zip(val_df.iterrows(), val_detected, strict=True):
            src = int(row.sourceMcId)
            picked: list[int] = []
            for mc_id in detected:
                if mc_id == src:
                    continue
                x = self._build_x(row.description, mc_id, src).reshape(1, -1)
                if pipe.predict_proba(x)[0, 1] >= thr:
                    picked.append(mc_id)
            out.append(sorted(picked))
        return out

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        *,
        val_df: pd.DataFrame | None = None,
        val_detected: list[list[int]] | None = None,
    ) -> None:
        X_full = np.vstack([X_train, X_val])
        y_full = np.concatenate([y_train, y_val])

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_RANDOM_STATE)
        n_emb = self.embedder.dim
        pca_n = (
            SPLIT_EMBED_PCA_N_COMPONENTS
            if SPLIT_EMBED_PCA_N_COMPONENTS is not None
            and SPLIT_EMBED_PCA_N_COMPONENTS > 0
            else None
        )

        best_C: float | None = None
        best_score = -1.0
        for C in LOGREG_C_GRID:
            pipe = _logreg_pipeline(C, n_emb_dims=n_emb, pca_n_components=pca_n)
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
                best_C = float(C)
        assert best_C is not None
        print(
            f"\nGrid best C: {best_C:.6f} "
            f"(5-fold CV F1 on train={best_score:.4f}, |grid|={len(LOGREG_C_GRID)})"
        )

        holdout = _logreg_pipeline(best_C, n_emb_dims=n_emb, pca_n_components=pca_n)
        holdout.fit(X_train, y_train)
        val_proba = holdout.predict_proba(X_val)[:, 1]

        self.pos_threshold = SPLIT_PROBA_THRESHOLD

        if val_df is not None and val_detected is not None:
            val_pipe_preds = self._pipeline_preds_with_threshold(
                holdout, val_df, val_detected, self.pos_threshold
            )
            pm = evaluate_pipeline(val_df, val_pipe_preds, name="val_holdout")
            print(
                f"Val (hold-out, thr={self.pos_threshold}): "
                f"pipeline split_f1={pm['split_f1']:.4f} "
                f"shouldSplit_acc={pm['shouldSplit_accuracy']:.4f}"
            )
        val_preds = (val_proba >= self.pos_threshold).astype(int)
        f1 = f1_score(y_val, val_preds, zero_division=0)
        prec = precision_score(y_val, val_preds, zero_division=0)
        rec = recall_score(y_val, val_preds, zero_division=0)
        print(
            f"Val (hold-out, pair-level, thr={self.pos_threshold}): "
            f"f1={f1:.4f}  prec={prec:.4f}  rec={rec:.4f}"
        )

        self.clf = _logreg_pipeline(best_C, n_emb_dims=n_emb, pca_n_components=pca_n)
        self.clf.fit(X_full, y_full)
        if pca_n is not None and "emb_pca" in self.clf.named_steps:
            ep = self.clf.named_steps["emb_pca"]
            print(
                f"PCA на эмбеддинге: {n_emb} -> {ep.pca_.n_components_} компонент "
                f"(запрошено до {pca_n})"
            )

    def print_onehot_and_ctx_importance(self) -> None:
        """Коэффициенты LogReg после scaler (+ опц. PCA на эмбеддинге)."""
        if self.clf is None:
            return
        lr = self.clf.named_steps["clf"]
        coef = np.asarray(lr.coef_).ravel()
        d_emb = self.embedder.dim
        n_mc = len(self.all_mcs)
        n_ctx = len(CTX_COLS)
        pca_step = self.clf.named_steps.get("emb_pca")
        n_head = int(pca_step.pca_.n_components_) if pca_step is not None else d_emb

        if SPLIT_CLASSIFIER_EMBED_ONLY:
            if coef.shape[0] != n_head:
                print(
                    f"[коэффициенты] пропуск: len(coef)={coef.shape[0]}, ожидалось head={n_head}"
                )
                return
            head = coef
            print("=" * 60)
            print("SPLIT_CLASSIFIER_EMBED_ONLY (без one-hot и ctx)")
            if pca_step is not None:
                print(
                    f"— Голова (PCA эмбеддинг): {d_emb} -> {n_head} компонент, "
                    f"mean|w|={np.mean(np.abs(head)):.5f}, ||w||_2={np.linalg.norm(head):.4f}"
                )
            else:
                print(
                    f"— Эмбеддинг: dim={d_emb}, mean|w|={np.mean(np.abs(head)):.5f}, "
                    f"||w||_2={np.linalg.norm(head):.4f}"
                )
            print("=" * 60)
            return

        if coef.shape[0] != n_head + n_mc + n_ctx:
            print(
                f"[коэффициенты] пропуск: len(coef)={coef.shape[0]} "
                f"ожидалось head+oh+ctx={n_head}+{n_mc}+{n_ctx}"
            )
            return
        head_coef = coef[:n_head]
        oh = coef[n_head : n_head + n_mc]
        ctx = coef[n_head + n_mc :]

        print("=" * 60)
        print("КОЭФФИЦИЕНТЫ LogReg (после scaler), класс 1 = «в split»")
        if pca_step is not None:
            print(
                f"Первые {n_head} весов — в пространстве PCA эмбеддинга "
                f"({d_emb}d -> {n_head}d), не отдельные измерения e5."
            )
        print("— One-hot кандидата (mcId), по убыванию |w| —")
        mc_rows = list(zip(self.all_mcs, oh))
        mc_rows.sort(key=lambda t: -abs(t[1]))
        for mc_id, w in mc_rows:
            title = self.mc_dict[mc_id].mc_title
            print(f"  mcId={mc_id:3d}  w={w:+.5f}  |w|={abs(w):.5f}  {title}")

        print("— Контекстные фичи (CTX_COLS), по убыванию |w| —")
        for name, w in sorted(zip(CTX_COLS, ctx), key=lambda t: -abs(t[1])):
            print(f"  {name:34s}  w={w:+.5f}  |w|={abs(w):.5f}")

        print(
            f"— Голова (PCA/эмб): dim={n_head}, mean|w|={np.mean(np.abs(head_coef)):.5f}, "
            f"||w||_2={np.linalg.norm(head_coef):.4f}"
        )
        print("=" * 60)

    def max_split_proba(
        self,
        description: str,
        candidates: list[int],
        source_mc_id: int,
    ) -> float:
        """Максимум P(split) по кандидатам; при пустых кандидатах 0.0."""
        if self.clf is None:
            raise RuntimeError("Классификатор не обучен. Запустите fit() или load().")
        if not candidates:
            return 0.0
        m = 0.0
        for mc_id in candidates:
            x = self._build_x(description, mc_id, source_mc_id).reshape(1, -1)
            p = float(self.clf.predict_proba(x)[0, 1])
            if p > m:
                m = p
        return m

    def any_split_positive(
        self,
        description: str,
        candidates: list[int],
        source_mc_id: int,
    ) -> bool:
        """True, если хотя бы у одного кандидата proba(класс split) >= pos_threshold."""
        return self.max_split_proba(description, candidates, source_mc_id) >= self.pos_threshold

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
            if self.clf.predict_proba(x)[0, 1] >= self.pos_threshold:
                result.append(mc_id)
        return sorted(result)

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"pipeline": self.clf, "pos_threshold": self.pos_threshold}, f)
        print(f"Модель сохранена: {path}")

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict):
            self.clf = obj["pipeline"]
            self.pos_threshold = float(obj.get("pos_threshold", SPLIT_PROBA_THRESHOLD))
        else:
            self.clf = obj
            self.pos_threshold = SPLIT_PROBA_THRESHOLD
        print(f"Модель загружена: {path} (thr={self.pos_threshold})")
