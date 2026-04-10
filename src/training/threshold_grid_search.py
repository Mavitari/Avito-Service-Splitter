"""
Перебор тройки порогов (gate_high, gate_low, split_thr) по сетке.

Используется только из `src.training.train_cv_thresholds`: 5-fold OOF на train∪val,
затем один grid по полному dev на объединённых OOF-предсказаниях.
"""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from src.classification.should_split_head import ShouldSplitHead
from src.classification.split_classifier import SplitClassifier
from src.training.metrics import evaluate_pipeline

DEFAULT_HIGH = [
    0.45,
    0.5,
    0.55,
    0.6,
    0.62,
    0.63,
    0.635,
    0.64,
    0.642,
    0.643,
    0.644,
    0.645,
    0.646,
    0.647,
    0.648,
    0.65,
    0.66,
    0.68,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
]
DEFAULT_LOW = [
    0.0,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.52,
    0.535,
    0.545,
    0.55,
    0.552,
    0.555,
    0.56,
    0.57,
    0.572,
    0.575,
    0.577,
    0.58,
    0.582,
    0.583,
    0.585,
    0.587,
    0.59,
]
DEFAULT_SPLIT = [
    0.05,
    0.06,
    0.07,
    0.08,
    0.1,
    0.12,
    0.14,
    0.15,
    0.2,
    0.25,
    0.28,
    0.3,
    0.305,
    0.308,
    0.31,
    0.312,
    0.315,
    0.318,
    0.32,
    0.322,
    0.325,
    0.328,
    0.33,
    0.34,
    0.35,
    0.36,
    0.37,
    0.38,
    0.4,
    0.42,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
]


def _default_workers() -> int:
    return min(16, max(4, (os.cpu_count() or 4) + 4))


def threshold_combos() -> list[tuple[float, float, float]]:
    return [
        (h, l, s)
        for h, l, s in itertools.product(DEFAULT_HIGH, DEFAULT_LOW, DEFAULT_SPLIT)
        if l < h
    ]


def cv_threshold_combos(
    *,
    min_gate_low: float = 0.40,
    max_gate_low: float = 0.58,
    min_gate_high: float = 0.58,
    max_gate_high: float = 0.74,
    min_split_thr: float = 0.10,
    max_split_thr: float = 0.48,
    min_gate_gap: float = 0.04,
) -> list[tuple[float, float, float]]:
    """
    Подмножество сетки для 5-fold в train_cv_thresholds (без вырожденных порогов).
    Верх гейта ограничен (~0.74), чтобы не доминировало правило «весь детект в split»
    с завышенным F1 на фолде при плохом переносе на test.
    """
    out: list[tuple[float, float, float]] = []
    for h, l, s in threshold_combos():
        if l < min_gate_low or l > max_gate_low:
            continue
        if h < min_gate_high or h > max_gate_high:
            continue
        if h - l < min_gate_gap:
            continue
        if s < min_split_thr or s > max_split_thr:
            continue
        out.append((h, l, s))
    return out


def find_best_threshold_from_precomputed(
    precomputed: list[dict],
    eval_df: pd.DataFrame,
    combos: list[tuple[float, float, float]],
    *,
    workers: int | None = None,
    label: str = "",
) -> dict[str, float]:
    """Grid по уже посчитанным p_row / pair_probas (например OOF по строкам)."""
    w = workers if workers is not None else _default_workers()
    if len(precomputed) != len(eval_df):
        raise ValueError("precomputed и eval_df: разная длина")
    if label:
        print(
            f"{label}: grid по precomputed, строк={len(eval_df)}, комбинаций={len(combos)}, workers={w}",
            flush=True,
        )
    results: list[dict[str, float]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=w) as ex:
        futs = {
            ex.submit(_evaluate_combo, c, precomputed, eval_df): c for c in combos
        }
        for fut in as_completed(futs):
            r = fut.result()
            if r is not None:
                results.append(r)
            done += 1
            if label and (done % 2000 == 0 or done == len(futs)):
                print(f"  {label}: обработано {done}/{len(futs)}", flush=True)
    if not results:
        raise RuntimeError("find_best_threshold_from_precomputed: нет результатов")
    df_res = pd.DataFrame(results)
    best = df_res.loc[df_res["f1"].idxmax()]
    return dict(best)


def _precompute(
    df: pd.DataFrame,
    detected: list[list[int]],
    should_split_head: ShouldSplitHead,
    classifier: SplitClassifier,
) -> list[dict]:
    out: list[dict] = []
    for i, (_, row) in enumerate(df.iterrows()):
        cands = [mc for mc in detected[i] if mc != row.sourceMcId]
        if not cands:
            out.append({"cands": [], "p_row": None, "pair_probas": {}})
            continue
        p_row = should_split_head.predict_proba_positive(
            row.description,
            len(cands),
            n_detected_total=len(detected[i]),
        )
        pair_probas: dict[int, float] = {}
        src = int(row.sourceMcId)
        for mc in cands:
            x = classifier._build_x(row.description, mc, src).reshape(1, -1)
            pair_probas[mc] = float(classifier.predict_proba(x)[0, 1])
        out.append({"cands": cands, "p_row": p_row, "pair_probas": pair_probas})
    return out


def _evaluate_combo(
    args: tuple[float, float, float],
    precomputed: list[dict],
    eval_df: pd.DataFrame,
) -> dict[str, float] | None:
    gate_high, gate_low, split_thr = args
    if gate_low >= gate_high:
        return None
    pred_split: list[list[int]] = []
    for item in precomputed:
        cands = item["cands"]
        if not cands:
            pred_split.append([])
            continue
        p_row = item["p_row"]
        assert p_row is not None
        if p_row >= gate_high:
            pred_split.append(sorted(cands))
        elif p_row <= gate_low:
            pred_split.append([])
        else:
            picked = sorted(
                mc for mc, p in item["pair_probas"].items() if p >= split_thr
            )
            pred_split.append(picked)
    m = evaluate_pipeline(eval_df, pred_split, name="grid")
    return {
        "gate_high": gate_high,
        "gate_low": gate_low,
        "split_thr": split_thr,
        "accuracy": m["shouldSplit_accuracy"],
        "precision": m["split_precision"],
        "recall": m["split_recall"],
        "f1": m["split_f1"],
    }
