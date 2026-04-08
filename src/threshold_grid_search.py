"""
Параллельный перебор порогов (gate_high, gate_low, split_thr) на val/test,
как в experiments/rnc_pipeline.ipynb: предвычисление p_row и pair proba, затем grid.

Нужны артефакты после `make train` (should_split_head.pkl, split_classifier.pkl).

Запуск: PYTHONPATH=. uv run python -m src.threshold_grid_search
        make threshold-grid
"""

from __future__ import annotations

import argparse
import itertools
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.classification.embedder import Embedder
from src.classification.should_split_head import ShouldSplitHead
from src.classification.split_classifier import SplitClassifier
from src.config import DATASET_PATH, MODEL_PATH, SHOULD_SPLIT_HEAD_PATH
from src.data.loader import load_dataset, load_mc_dict
from src.detection.keyword_detector import KeywordDetector
from src.metrics import evaluate_pipeline

# Как в ноутбуке (ячейка grid search)
DEFAULT_HIGH = [
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    0.9,
]
DEFAULT_LOW = [
    0.0,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
]
DEFAULT_SPLIT = [
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
]


def _default_workers() -> int:
    return min(16, max(4, (os.cpu_count() or 4) + 4))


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
            pair_probas[mc] = float(classifier.clf.predict_proba(x)[0, 1])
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


def run(
    *,
    split: str,
    workers: int,
    head_path: Path,
    clf_path: Path,
) -> None:
    if not head_path.is_file():
        raise SystemExit(f"Нет файла головы: {head_path} — сначала make train")
    if not clf_path.is_file():
        raise SystemExit(f"Нет классификатора: {clf_path} — сначала make train")

    df = load_dataset()
    if split not in {"val", "test"}:
        raise SystemExit("--split должен быть val или test")
    eval_df = df[df["split"] == split].reset_index(drop=True)
    print(f"Датасет: {DATASET_PATH}; split={split}, n={len(eval_df)}")

    embedder = Embedder()
    embedder.load_cache(df["description"].unique().tolist())
    mc_dict = load_mc_dict()
    detector = KeywordDetector(mc_dict)
    detected = [detector.detect(r.description) for _, r in eval_df.iterrows()]

    should_split_head = ShouldSplitHead(embedder)
    should_split_head.load(head_path)
    classifier = SplitClassifier(mc_dict, embedder)
    classifier.load(clf_path)

    print("Предвычисляем p_row и pair proba…", flush=True)
    precomputed = _precompute(eval_df, detected, should_split_head, classifier)
    print(f"Строк: {len(precomputed)}", flush=True)

    combos = [
        (h, l, s)
        for h, l, s in itertools.product(DEFAULT_HIGH, DEFAULT_LOW, DEFAULT_SPLIT)
        if l < h
    ]
    print(f"Комбинаций порогов (low<high): {len(combos)}; потоков: {workers}", flush=True)

    results: list[dict[str, float]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_evaluate_combo, c, precomputed, eval_df): c for c in combos
        }
        for fut in as_completed(futs):
            r = fut.result()
            if r is not None:
                results.append(r)
            done += 1
            if done % 500 == 0 or done == len(futs):
                print(f"  обработано {done}/{len(futs)}", flush=True)

    df_res = pd.DataFrame(results)
    if df_res.empty:
        print("Нет результатов.")
        return

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 10)

    print("\n=== Топ-20 по split_f1 ===")
    print(df_res.nlargest(20, "f1").to_string(index=False))

    print("\n=== Топ-20 по shouldSplit_accuracy ===")
    print(df_res.nlargest(20, "accuracy").to_string(index=False))

    print("\n=== Сводка ===")
    print(f"Лучший f1:        {df_res['f1'].max():.4f}")
    print(f"Лучший accuracy:  {df_res['accuracy'].max():.4f}")
    print(f"Лучший precision: {df_res['precision'].max():.4f}")
    print(f"Лучший recall:    {df_res['recall'].max():.4f}")

    best = df_res.loc[df_res["f1"].idxmax()]
    print("\n=== Лучшая комбинация по f1 ===")
    print(
        f"gate_high={best['gate_high']:.4f}, gate_low={best['gate_low']:.4f}, "
        f"split_thr={best['split_thr']:.4f}"
    )
    print(
        f"f1={best['f1']:.4f}, accuracy={best['accuracy']:.4f}, "
        f"precision={best['precision']:.4f}, recall={best['recall']:.4f}"
    )
    print(
        "\nПодставьте в src/config.py: SPLIT_GATE_HIGH_THRESHOLD, "
        "SPLIT_GATE_LOW_THRESHOLD, SPLIT_PROBA_THRESHOLD"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Параллельный перебор порогов гейта и пары.")
    p.add_argument(
        "--split",
        choices=("val", "test"),
        default="test",
        help="На каком сплите считать метрики (по умолчанию test, как в ноутбуке).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Число потоков (по умолчанию до 16, от числа CPU).",
    )
    p.add_argument(
        "--head-path",
        type=Path,
        default=SHOULD_SPLIT_HEAD_PATH,
        help="Путь к should_split_head.pkl",
    )
    p.add_argument(
        "--clf-path",
        type=Path,
        default=MODEL_PATH,
        help="Путь к split_classifier.pkl",
    )
    args = p.parse_args()
    w = args.workers if args.workers is not None else _default_workers()
    if w < 1:
        p.error("--workers >= 1")
    run(split=args.split, workers=w, head_path=args.head_path, clf_path=args.clf_path)


if __name__ == "__main__":
    main()
