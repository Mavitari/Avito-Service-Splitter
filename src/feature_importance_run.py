"""
Permutation importance контекстных (и скалярных у головы) фич.

По умолчанию: StratifiedKFold на train — в каждом фолде fit на train-части,
перmutation importance на hold-out строках (или парах); ΔF1 усредняется по фолдам.

Перемешивание одного столбца в X_holdout; метрика — F1 (фиксированный порог).
ΔF1 < 0 — фича помогает; ΔF1 > 0 — мешает.

Режим --single-val: одна выборка val из датасета (как раньше).

Запуск: PYTHONPATH=. uv run python -m src.feature_importance_run
или: make feature-importance
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.classification.embedder import Embedder
from src.classification.features import CTX_COLS, HEAD_FEATURE_KEYS
from src.classification.should_split_head import ShouldSplitHead
from src.classification.split_classifier import SplitClassifier
from src.config import (
    CV_RANDOM_STATE,
    SPLIT_CLASSIFIER_EMBED_ONLY,
    SPLIT_PROBA_THRESHOLD,
)
from src.data.loader import load_dataset, load_mc_dict
from src.detection.keyword_detector import KeywordDetector

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent / "experiments"

HEAD_SCALAR_NAMES: tuple[str, ...] = (
    "log1p_n_candidates",
    "has_candidates_gt0",
    "log1p_n_detected_total",
    "desc_len_norm_8k",
)

RowSingle = tuple[str, float, float]
RowCV = tuple[str, float, float, float]  # name, mean_Δ_cv, σ_between_folds, mean_σ_within_perm


def _bar_strength(x: float, scale: float, width: int = 18) -> str:
    if scale <= 0:
        return ""
    u = min(int(width * abs(x) / scale + 0.5), width)
    return "█" * u + "░" * (width - u)


def _score_head_f1(model, X: np.ndarray, y: np.ndarray, thr: float) -> float:
    proba = model.predict_proba(X)[:, 1]
    return float(f1_score(y, proba >= thr, pos_label=True, zero_division=0))


def _score_pair_f1(pipe, X: np.ndarray, y: np.ndarray, thr: float) -> float:
    proba = pipe.predict_proba(X)[:, 1]
    return float(f1_score(y, (proba >= thr).astype(int), zero_division=0))


def _permute_column_mean_delta(
    pipe,
    X: np.ndarray,
    y: np.ndarray,
    col: int,
    baseline: float,
    score_fn: Callable[..., float],
    rng: np.random.Generator,
    n_repeats: int,
) -> tuple[float, float]:
    deltas: list[float] = []
    for _ in range(n_repeats):
        Xp = np.array(X, copy=True, dtype=np.float64)
        Xp[:, col] = rng.permutation(Xp[:, col])
        deltas.append(score_fn(pipe, Xp, y) - baseline)
    return float(np.mean(deltas)), float(np.std(deltas))


def _permute_jobs_parallel(
    pipe,
    X: np.ndarray,
    y: np.ndarray,
    baseline: float,
    score_fn: Callable[..., float],
    n_repeats: int,
    jobs: list[tuple[str, int]],
    *,
    max_workers: int | None,
    seed_fold: int,
) -> list[tuple[str, float, float]]:
    """Параллельно по фичам; порядок результатов как в jobs."""

    def _one(job: tuple[str, int]) -> tuple[str, float, float]:
        name, col = job
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [CV_RANDOM_STATE, seed_fold, col, hash(name) % (2**31)]
            )
        )
        m, s = _permute_column_mean_delta(
            pipe, X, y, col, baseline, score_fn, rng, n_repeats
        )
        return name, m, s

    if max_workers == 1:
        return [_one(j) for j in jobs]

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(_one, jobs))


def _aggregate_cv_fold_rows(
    per_fold: list[list[tuple[str, float, float]]],
) -> list[RowCV]:
    if not per_fold:
        return []
    n_f = len(per_fold)
    names = [t[0] for t in per_fold[0]]
    for fi, rows in enumerate(per_fold):
        if [t[0] for t in rows] != names:
            raise RuntimeError(f"несовпадение имён фич в фолде {fi}")
    out: list[RowCV] = []
    for j, name in enumerate(names):
        ms = [per_fold[fi][j][1] for fi in range(n_f)]
        within = [per_fold[fi][j][2] for fi in range(n_f)]
        mean_cv = float(np.mean(ms))
        std_between = float(np.std(ms, ddof=1)) if n_f > 1 else 0.0
        mean_within = float(np.mean(within))
        out.append((name, mean_cv, std_between, mean_within))
    return out


def _print_section(
    title: str,
    baseline: float,
    mode: Literal["cv", "single"],
    rows_single: list[RowSingle] | None = None,
    rows_cv: list[RowCV] | None = None,
) -> None:
    print()
    print("=" * 72)
    print(title)
    if mode == "cv":
        print(
            f"Базовый F1 (среднее по фолдам на hold-out): {baseline:.4f}  "
            "— permutation внутри фолда, затем усреднение ΔF1 по фолдам"
        )
        print(
            "ΔF1 = среднее по фолдам; σ_folds — разброс средних ΔF1 между фолдами; "
            "σ_perm — среднее std по перестановкам внутри фолда"
        )
    else:
        print(
            f"Базовый F1 на val: {baseline:.4f}  "
            "(перемешивание столбца → смотрим ΔF1; ± — std по повторам)"
        )
    print("=" * 72)
    if mode == "single":
        assert rows_single is not None
        rows_use: list[tuple[str, float, float, float]] = [
            (n, m, s, s) for n, m, s in rows_single
        ]
        use_cv_format = False
    else:
        assert rows_cv is not None
        rows_use = rows_cv
        use_cv_format = True

    if not rows_use:
        print("(нет строк)")
        return

    max_abs = max(abs(m) for _, m, _, _ in rows_use) or 1e-9

    def _block(
        label: str,
        block: list[tuple[str, float, float, float]],
        *,
        reverse: bool = False,
    ) -> None:
        print(f"\n— {label} —")
        if not block:
            print("  (нет)")
            return
        key = (lambda t: -t[1]) if reverse else (lambda t: t[1])
        for name, mean_d, s_b, s_w in sorted(block, key=key):
            bar = _bar_strength(mean_d, max_abs)
            if use_cv_format:
                print(
                    f"  {name:36s}  ΔF1={mean_d:+.5f}  "
                    f"σ_folds={s_b:.5f}  σ_perm≈{s_w:.5f}  {bar}"
                )
            else:
                print(
                    f"  {name:36s}  ΔF1={mean_d:+.5f}  ±{s_b:.5f}  {bar}"
                )

    helpful = [(n, m, sb, sw) for n, m, sb, sw in rows_use if m < -1e-7]
    harmful = [(n, m, sb, sw) for n, m, sb, sw in rows_use if m > 1e-7]
    neutral = [(n, m, sb, sw) for n, m, sb, sw in rows_use if -1e-7 <= m <= 1e-7]

    _block("Помогают (перемешивание снижает F1, ΔF1 < 0)", helpful, reverse=False)
    _block("Мешают (перемешивание повышает F1, ΔF1 > 0)", harmful, reverse=True)
    _block("Почти нейтрально", neutral)
    print()


def _split_ctx_start(classifier: SplitClassifier) -> int:
    pipe = classifier.clf
    assert pipe is not None
    lr = pipe.named_steps["clf"]
    coef = np.asarray(lr.coef_).ravel()
    d_emb = classifier.embedder.dim
    n_mc = len(classifier.all_mcs)
    n_ctx = len(CTX_COLS)
    pca_step = pipe.named_steps.get("emb_pca")
    n_head = int(pca_step.pca_.n_components_) if pca_step is not None else d_emb
    if coef.shape[0] != n_head + n_mc + n_ctx:
        raise RuntimeError(
            f"Несовпадение размеров coef: {coef.shape[0]} vs {n_head}+{n_mc}+{n_ctx}"
        )
    return n_head + n_mc


def _head_thr_for_fold(
    use_head_val_threshold: bool,
    head_thr: float | None,
    head: ShouldSplitHead,
) -> float:
    if use_head_val_threshold:
        return float(head.threshold)
    return float(head_thr if head_thr is not None else 0.5)


def _make_head_score_fn(thr: float) -> Callable[..., float]:
    def fn(p, X, y):
        return _score_head_f1(p, X, y, thr)

    return fn


def run(
    *,
    n_repeats: int,
    save_csv: bool,
    head_thr: float | None,
    pair_thr: float,
    use_head_val_threshold: bool,
    max_workers: int | None,
    cv_folds: int,
    single_val: bool,
) -> None:
    mc_dict = load_mc_dict()
    df = load_dataset()
    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)

    w_msg = "авто" if max_workers is None else str(max_workers)
    mode_s = f"single val ({len(val)} строк)" if single_val else f"StratifiedKFold k={cv_folds} на train ({len(train)} строк)"
    print(
        f"Режим: {mode_s}; повторов перестановки на фичу: {n_repeats}; "
        f"потоков: {w_msg}",
        flush=True,
    )

    embedder = Embedder()
    embedder.load_cache(df["description"].unique().tolist())

    detector = KeywordDetector(mc_dict)
    train_detected = [detector.detect(r.description) for _, r in train.iterrows()]
    val_detected = (
        [detector.detect(r.description) for _, r in val.iterrows()]
        if single_val
        else []
    )

    d_emb = embedder.dim
    head_jobs: list[tuple[str, int]] = [
        (name, d_emb + i) for i, name in enumerate(HEAD_SCALAR_NAMES)
    ]
    head_jobs.extend(
        [
            (name, d_emb + len(HEAD_SCALAR_NAMES) + k)
            for k, name in enumerate(HEAD_FEATURE_KEYS)
        ]
    )

    if single_val:
        should_split_head = ShouldSplitHead(embedder)
        should_split_head.fit(train, train_detected, val, val_detected)
        Xv_h, yv_h = should_split_head.build_matrix(val, val_detected)
        head_model = should_split_head
        assert should_split_head.is_fitted
        thr_h = _head_thr_for_fold(use_head_val_threshold, head_thr, should_split_head)

        def score_h(model, X, y):
            return _score_head_f1(model, X, y, thr_h)

        base_h = score_h(head_model, Xv_h, yv_h)
        head_rows_single = _permute_jobs_parallel(
            head_model,
            Xv_h,
            yv_h,
            base_h,
            score_h,
            n_repeats,
            head_jobs,
            max_workers=max_workers,
            seed_fold=0,
        )
        head_rows_cv: list[RowCV] | None = None
        base_h_cv = base_h
    else:
        skf = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=CV_RANDOM_STATE,
        )
        y_row = train["shouldSplit"].astype(bool).to_numpy()
        head_per_fold: list[list[tuple[str, float, float]]] = []
        base_heads: list[float] = []
        for fold_idx, (tr_idx, va_idx) in enumerate(
            skf.split(np.zeros(len(train)), y_row)
        ):
            df_tr = train.iloc[tr_idx].reset_index(drop=True)
            df_va = train.iloc[va_idx].reset_index(drop=True)
            det_tr = [train_detected[i] for i in tr_idx]
            det_va = [train_detected[i] for i in va_idx]
            head = ShouldSplitHead(embedder)
            head.fit(df_tr, det_tr, df_va, det_va)
            X_va, y_va = head.build_matrix(df_va, det_va)
            assert head.is_fitted
            thr = _head_thr_for_fold(use_head_val_threshold, head_thr, head)
            score_fn_fold = _make_head_score_fn(thr)
            base_f = score_fn_fold(head, X_va, y_va)
            base_heads.append(base_f)
            fold_rows = _permute_jobs_parallel(
                head,
                X_va,
                y_va,
                base_f,
                score_fn_fold,
                n_repeats,
                head_jobs,
                max_workers=max_workers,
                seed_fold=fold_idx,
            )
            head_per_fold.append(fold_rows)
            print(
                f"  ShouldSplitHead fold {fold_idx + 1}/{cv_folds}: "
                f"hold-out n={len(y_va)}, baseline F1={base_f:.4f}",
                flush=True,
            )
        head_rows_cv = _aggregate_cv_fold_rows(head_per_fold)
        head_rows_single = None
        base_h_cv = float(np.mean(base_heads))

    print(
        "\n(ShouldSplitHead: без абляции эмбеддинга — только скаляры детектора и "
        "HEAD_FEATURE_KEYS.)"
    )
    if single_val:
        thr_h_report = _head_thr_for_fold(
            use_head_val_threshold, head_thr, should_split_head
        )
        _print_section(
            f"ShouldSplitHead — F1(shouldSplit), порог proba={thr_h_report:.4f}",
            base_h_cv,
            "single",
            rows_single=head_rows_single,
        )
    else:
        if use_head_val_threshold:
            head_title = (
                "ShouldSplitHead — CV, порог proba = point_thr отдельно в каждом фолде"
            )
        else:
            thr_fix = float(head_thr if head_thr is not None else 0.5)
            head_title = f"ShouldSplitHead — CV, порог proba={thr_fix:.4f}"
        _print_section(head_title, base_h_cv, "cv", rows_cv=head_rows_cv)

    # --- SplitClassifier ---
    thr_p = float(pair_thr)

    def score_p(p, X, y):
        return _score_pair_f1(p, X, y, thr_p)

    pair_rows_single: list[RowSingle] | None = None
    pair_rows_cv: list[RowCV] | None = None
    base_p_cv: float

    if SPLIT_CLASSIFIER_EMBED_ONLY:
        print(
            "\nSplitClassifier: SPLIT_CLASSIFIER_EMBED_ONLY=True — нет CTX_COLS, пропуск."
        )
        base_p_cv = 0.0
    elif single_val:
        classifier = SplitClassifier(mc_dict, embedder)
        X_tr, y_tr = classifier.build_dataset(train, train_detected)
        Xv_p, yv_p = classifier.build_dataset(val, val_detected)
        print(f"SplitClassifier: пары на val: {len(yv_p)}", flush=True)
        classifier.fit(X_tr, y_tr, Xv_p, yv_p, val_df=val, val_detected=val_detected)
        pipe_p = classifier.clf
        assert pipe_p is not None
        ctx0 = _split_ctx_start(classifier)
        base_p = score_p(pipe_p, Xv_p, yv_p)
        pair_jobs = [(name, ctx0 + k) for k, name in enumerate(CTX_COLS)]
        pair_rows_single = _permute_jobs_parallel(
            pipe_p,
            Xv_p,
            yv_p,
            base_p,
            score_p,
            n_repeats,
            pair_jobs,
            max_workers=max_workers,
            seed_fold=0,
        )
        base_p_cv = base_p
        _print_section(
            f"SplitClassifier — пары, порог proba={thr_p:.4f}",
            base_p_cv,
            "single",
            rows_single=pair_rows_single,
        )
    else:
        pair_per_fold: list[list[tuple[str, float, float]]] = []
        base_pairs: list[float] = []
        for fold_idx, (tr_idx, va_idx) in enumerate(
            skf.split(np.zeros(len(train)), y_row)
        ):
            df_tr = train.iloc[tr_idx].reset_index(drop=True)
            df_va = train.iloc[va_idx].reset_index(drop=True)
            det_tr = [train_detected[i] for i in tr_idx]
            det_va = [train_detected[i] for i in va_idx]
            clf = SplitClassifier(mc_dict, embedder)
            X_tr_p, y_tr_p = clf.build_dataset(df_tr, det_tr)
            X_va_p, y_va_p = clf.build_dataset(df_va, det_va)
            clf.fit(
                X_tr_p,
                y_tr_p,
                X_va_p,
                y_va_p,
                val_df=df_va,
                val_detected=det_va,
            )
            pipe_pf = clf.clf
            assert pipe_pf is not None
            ctx0 = _split_ctx_start(clf)
            base_f = score_p(pipe_pf, X_va_p, y_va_p)
            base_pairs.append(base_f)
            pair_jobs = [(name, ctx0 + k) for k, name in enumerate(CTX_COLS)]
            fold_rows = _permute_jobs_parallel(
                pipe_pf,
                X_va_p,
                y_va_p,
                base_f,
                score_p,
                n_repeats,
                pair_jobs,
                max_workers=max_workers,
                seed_fold=100 + fold_idx,
            )
            pair_per_fold.append(fold_rows)
            print(
                f"  SplitClassifier fold {fold_idx + 1}/{cv_folds}: "
                f"hold-out pairs={len(y_va_p)}, baseline F1={base_f:.4f}",
                flush=True,
            )
        pair_rows_cv = _aggregate_cv_fold_rows(pair_per_fold)
        base_p_cv = float(np.mean(base_pairs))
        _print_section(
            f"SplitClassifier — пары, CV, порог proba={thr_p:.4f}",
            base_p_cv,
            "cv",
            rows_cv=pair_rows_cv,
        )

    if save_csv:
        EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
        if single_val:
            assert head_rows_single is not None
            thr_h_csv = _head_thr_for_fold(
                use_head_val_threshold, head_thr, should_split_head
            )
            df_h = pd.DataFrame(
                [
                    {
                        "model": "ShouldSplitHead",
                        "feature": n,
                        "mean_delta_f1": m,
                        "std_delta_f1_within_perm": s,
                        "std_delta_f1_across_folds": np.nan,
                        "baseline_f1": base_h_cv,
                        "threshold": thr_h_csv,
                        "cv_mode": "single_val",
                    }
                    for n, m, s in head_rows_single
                ]
            )
        else:
            assert head_rows_cv is not None
            thr_note = (
                "per_fold_point_thr"
                if use_head_val_threshold
                else float(head_thr if head_thr is not None else 0.5)
            )
            df_h = pd.DataFrame(
                [
                    {
                        "model": "ShouldSplitHead",
                        "feature": n,
                        "mean_delta_f1_cv": m,
                        "std_delta_f1_across_folds": sb,
                        "mean_std_delta_f1_within_perm": sw,
                        "baseline_f1_mean_across_folds": base_h_cv,
                        "threshold_note": thr_note,
                        "cv_folds": cv_folds,
                    }
                    for n, m, sb, sw in head_rows_cv
                ]
            )
        path_h = EXPERIMENTS_DIR / "feature_importance_should_split_head.csv"
        df_h.to_csv(path_h, index=False)
        print(f"CSV: {path_h}")

        if not SPLIT_CLASSIFIER_EMBED_ONLY:
            if single_val:
                assert pair_rows_single is not None
                df_p = pd.DataFrame(
                    [
                        {
                            "model": "SplitClassifier",
                            "feature": n,
                            "mean_delta_f1": m,
                            "std_delta_f1_within_perm": s,
                            "std_delta_f1_across_folds": np.nan,
                            "baseline_f1": base_p_cv,
                            "threshold": thr_p,
                            "cv_mode": "single_val",
                        }
                        for n, m, s in pair_rows_single
                    ]
                )
            else:
                assert pair_rows_cv is not None
                df_p = pd.DataFrame(
                    [
                        {
                            "model": "SplitClassifier",
                            "feature": n,
                            "mean_delta_f1_cv": m,
                            "std_delta_f1_across_folds": sb,
                            "mean_std_delta_f1_within_perm": sw,
                            "baseline_f1_mean_across_folds": base_p_cv,
                            "threshold": thr_p,
                            "cv_folds": cv_folds,
                        }
                        for n, m, sb, sw in pair_rows_cv
                    ]
                )
            path_p = EXPERIMENTS_DIR / "feature_importance_split_classifier.csv"
            df_p.to_csv(path_p, index=False)
            print(f"CSV: {path_p}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Permutation importance (по умолчанию CV на train)."
    )
    p.add_argument(
        "--n-repeats",
        type=int,
        default=8,
        help="Число случайных перестановок на фичу внутри каждого фолда.",
    )
    p.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Число фолдов StratifiedKFold на train (игнорируется с --single-val).",
    )
    p.add_argument(
        "--single-val",
        action="store_true",
        help="Один hold-out val из датасета вместо CV на train.",
    )
    p.add_argument(
        "--head-thr",
        type=float,
        default=None,
        help="Порог proba для F1 ShouldSplitHead (по умолчанию 0.5, если не задан --use-head-val-threshold).",
    )
    p.add_argument(
        "--use-head-val-threshold",
        action="store_true",
        help="В каждом фолде / на val — point_thr головы после fit.",
    )
    p.add_argument(
        "--pair-thr",
        type=float,
        default=SPLIT_PROBA_THRESHOLD,
        help="Порог proba для F1 SplitClassifier.",
    )
    p.add_argument("--no-csv", action="store_true", help="Не сохранять CSV в experiments/")
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Потоки для параллельной перестановки по фичам (1 — последовательно).",
    )
    args = p.parse_args()
    if args.use_head_val_threshold and args.head_thr is not None:
        p.error("Нельзя одновременно --use-head-val-threshold и --head-thr")
    if args.workers is not None and args.workers < 1:
        p.error("--workers должен быть >= 1 (или не указывайте для авто)")
    if args.cv_folds < 2 and not args.single_val:
        p.error("--cv-folds должен быть >= 2 (или используйте --single-val)")
    run(
        n_repeats=max(1, args.n_repeats),
        save_csv=not args.no_csv,
        head_thr=args.head_thr,
        pair_thr=args.pair_thr,
        use_head_val_threshold=args.use_head_val_threshold,
        max_workers=args.workers,
        cv_folds=args.cv_folds,
        single_val=args.single_val,
    )


if __name__ == "__main__":
    main()
