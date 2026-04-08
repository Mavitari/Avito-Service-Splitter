"""Row-level P(shouldSplit): эмбеддинг + скаляры; сетка C для LogReg (CV-F1)."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.classification.embedder import Embedder
from src.classification.features import (
    DEPENDENCY_SIGNALS,
    INDEPENDENCE_SIGNALS,
    MARKETING_CLUTTER,
)
import src.config as _cfg
from src.config import (
    CV_N_JOBS,
    CV_RANDOM_STATE,
    LOGREG_C_GRID,
    LOGREG_MAX_ITER,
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


def _make_pipeline(C: float) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=LOGREG_MAX_ITER,
                    solver="lbfgs",
                ),
            ),
        ]
    )


# Независимые от mc_id контекстные фичи для ShouldSplitHead (порядок = _extract_head_ctx).
HEAD_CTX_COLS = [
    "has_bullet",
    "text_length",
    "independence_score_full",
    "dependency_score_full",
    "n_nonempty_lines",
    "avg_line_length",
    "slash_separator_count",
    "structured_list_line_count",
    "marketing_clutter_score",
    "latin_char_ratio",
    "hashtag_count",
    "has_partial_offer",
    "has_etapy",
    "n_bullet_lines",
    "service_in_first80",
    "inline_services_comma",
    "n_turnkey_mentions",
]


def _extract_head_ctx(text: str) -> np.ndarray:
    """Контекстные фичи уровня строки (без mc_id) для ShouldSplitHead."""
    text_lower = text.lower()

    nonempty_lines = [ln for ln in text.split("\n") if ln.strip()]
    n_lines = len(nonempty_lines)
    avg_ll = sum(len(ln) for ln in nonempty_lines) / max(n_lines, 1)

    struct_lines = 0
    n_bullet_lines = 0
    for ln in nonempty_lines:
        s = ln.strip()
        if re.match(r"^[-•–—✓✔*·✅]\s", s):
            n_bullet_lines += 1
        if re.match(r"^[-•–—✓✔*·]\s", s) or re.match(r"^\d+[\).]\s", s):
            struct_lines += 1

    return np.array(
        [
            float(bool(re.search(r"[\n•\-–—✓✔]", text))),
            float(len(text)),
            float(sum(1 for s in INDEPENDENCE_SIGNALS if s in text_lower)),
            float(sum(1 for s in DEPENDENCY_SIGNALS if s in text_lower)),
            float(n_lines),
            float(avg_ll),
            float(text_lower.count(" / ") + text_lower.count("/ ")),
            float(struct_lines),
            float(sum(1 for s in MARKETING_CLUTTER if s in text_lower)),
            float(
                sum(1 for c in text if ("a" <= c <= "z") or ("A" <= c <= "Z"))
                / max(len(text), 1)
            ),
            float(len(re.findall(r"#[^\s#]{2,40}", text_lower))),
            float(
                bool(
                    re.search(
                        r"(частич|по отдельн|отдельно|как частич|так и под ключ"
                        r"|частично (или|и) под ключ|под ключ (или|и) частич)",
                        text_lower,
                    )
                )
            ),
            float(bool(re.search(r"(этап|поэтапн|по этапам)", text_lower))),
            float(n_bullet_lines),
            float(
                bool(
                    re.search(
                        r"(электрик|сантехник|штукатурк|плитк|ламинат|натяжн|демонтаж)",
                        text_lower[:80],
                    )
                )
            ),
            float(
                bool(
                    re.search(
                        r"(электрик|сантехник|штукатурк|плитк|ламинат|обои|покраск|шпаклевк)"
                        r"[^.\n]{0,50},"
                        r"[^.\n]{0,50}"
                        r"(электрик|сантехник|штукатурк|плитк|ламинат|обои|покраск|шпаклевк)",
                        text_lower,
                    )
                )
            ),
            float(len(re.findall(r"под ключ", text_lower))),
        ],
        dtype=np.float32,
    )


class ShouldSplitHead:
    """Обучается на уровне объявления; split_gate: пороги SPLIT_GATE_* из config."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._pipe: Pipeline | None = None
        self.best_C: float = SHOULD_SPLIT_HEAD_LR_C
        self.threshold: float = 0.5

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

    def fit(
        self,
        df_train: pd.DataFrame,
        train_detected: list[list[int]],
        df_val: pd.DataFrame,
        val_detected: list[list[int]],
    ) -> None:
        X_train, y_train = self.build_matrix(df_train, train_detected)
        X_val, y_val = self.build_matrix(df_val, val_detected)

        n_pos = int(y_train.sum())
        n_neg = int(len(y_train) - n_pos)
        max_strat_k = min(n_pos, n_neg)
        k_folds = min(SHOULD_SPLIT_HEAD_CV_FOLDS, max_strat_k) if max_strat_k >= 2 else 0

        if not SHOULD_SPLIT_HEAD_USE_C_GRID:
            self.best_C = float(SHOULD_SPLIT_HEAD_LR_C)
            print(f"ShouldSplitHead: фиксированный C={self.best_C:.6f} (SHOULD_SPLIT_HEAD_USE_C_GRID=False)")
        else:
            best_score = -1.0
            self.best_C = float(LOGREG_C_GRID[0])
            if k_folds >= 2:
                cv = StratifiedKFold(
                    n_splits=k_folds, shuffle=True, random_state=CV_RANDOM_STATE
                )
                metric_name = f"CV-F1(train, {k_folds}-fold)"
                for C in LOGREG_C_GRID:
                    pipe = _make_pipeline(float(C))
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
                        self.best_C = float(C)
            else:
                metric_name = "F1(val, thr=0.5) [мало примеров для stratified CV]"
                for C in LOGREG_C_GRID:
                    pipe = _make_pipeline(float(C))
                    pipe.fit(X_train, y_train)
                    proba = pipe.predict_proba(X_val)[:, 1]
                    pred = proba >= 0.5
                    score = float(f1_score(y_val, pred, pos_label=True, zero_division=0))
                    if score > best_score:
                        best_score = score
                        self.best_C = float(C)
            print(
                f"ShouldSplitHead: grid best C={self.best_C:.6f} "
                f"{metric_name}={best_score:.4f} (|grid|={len(LOGREG_C_GRID)})"
            )

        self._pipe = _make_pipeline(self.best_C)
        self._pipe.fit(X_train, y_train)
        self.print_val_row_diagnostics(X_val, y_val)

    def print_val_row_diagnostics(self, X_val: np.ndarray, y_val: np.ndarray) -> None:
        if self._pipe is None:
            return
        val_proba = self._pipe.predict_proba(X_val)[:, 1]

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

    def predict_proba_positive(
        self,
        description: str,
        n_candidates: int,
        *,
        n_detected_total: int,
    ) -> float:
        if self._pipe is None:
            raise RuntimeError("ShouldSplitHead не обучен. Запустите fit().")
        x = self._row_features(description, n_candidates, n_detected_total).reshape(1, -1)
        return float(self._pipe.predict_proba(x)[0, 1])

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "pipeline": self._pipe,
                    "threshold": self.threshold,
                    "best_C": self.best_C,
                },
                f,
            )
        print(f"ShouldSplitHead сохранён: {path}")

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if "pipeline" in obj:
            self._pipe = obj["pipeline"]
            self.threshold = float(obj.get("threshold", 0.5))
            self.best_C = float(obj.get("best_C", SHOULD_SPLIT_HEAD_LR_C))
        else:
            self._pipe = Pipeline(
                [
                    ("scaler", obj["scaler"]),
                    ("clf", obj["clf"]),
                ]
            )
            self.threshold = float(obj.get("threshold", 0.5))
            self.best_C = float(getattr(self._pipe.named_steps["clf"], "C", SHOULD_SPLIT_HEAD_LR_C))
        print(
            f"ShouldSplitHead загружен: {path} "
            f"(C={self.best_C:.4f}, point_thr={self.threshold:.4f})"
        )
