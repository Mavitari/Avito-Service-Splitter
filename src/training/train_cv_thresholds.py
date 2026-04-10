"""
5-fold StratifiedKFold на train∪val (без test): строим OOF-предсказания (каждая строка dev
предсказана моделью, обученной без неё), один grid порогов на полном dev по этим OOF.
Финальное обучение на всём dev; test не участвует в подборе порогов.

Запуск: PYTHONPATH=. uv run python -m src.training.train_cv_thresholds [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.classification.embedder import Embedder
from src.config import (
    ARTIFACTS_DIR,
    CV_FINAL_ES_HOLDOUT_FRAC,
    CV_THRESHOLD_N_SPLITS,
    CV_THRESHOLD_RANDOM_STATE,
    DATASET_PATH,
    DATA_DIR,
    MODEL_PATH,
    SHOULD_SPLIT_HEAD_PATH,
)
from src.data.loader import load_dataset, load_mc_dict
from src.detection.keyword_detector import KeywordDetector
from src.split_inference import resolve_split_mc_ids
from src.training.training import fit_standard_models
from src.training.metrics import evaluate_pipeline, should_split_head_rank_metrics
from src.training.threshold_grid_search import (
    _precompute,
    cv_threshold_combos,
    find_best_threshold_from_precomputed,
)
from src.training.training_plots import save_training_probability_plots

CV_JSON = ARTIFACTS_DIR / "cv_thresholds.json"


def main() -> None:
    p = argparse.ArgumentParser(
        description="5-fold CV на train∪val для порогов; финальный test без подбора под него."
    )
    p.add_argument("--workers", type=int, default=None, help="Потоки для grid порогов")
    p.add_argument(
        "--skip-cv",
        action="store_true",
        help="Пропустить CV (только финальный fit+test; пороги из config).",
    )
    args = p.parse_args()
    workers = args.workers

    mc_dict = load_mc_dict()
    df = load_dataset()
    test = df[df["split"] == "test"].reset_index(drop=True)
    dev = df[df["split"].isin(("train", "val"))].reset_index(drop=True)
    print(f"Dev (train∪val): {len(dev)}, Test: {len(test)}", flush=True)
    print(f"Датасет: {DATASET_PATH}", flush=True)

    embedder = Embedder()
    embedder.load_cache(df["description"].unique().tolist())
    detector = KeywordDetector(mc_dict)
    dev_detected = [detector.detect(r.description) for _, r in dev.iterrows()]
    test_detected = [detector.detect(r.description) for _, r in test.iterrows()]

    y_strat = dev["shouldSplit"].astype(bool).to_numpy()
    skf = StratifiedKFold(
        n_splits=int(CV_THRESHOLD_N_SPLITS),
        shuffle=True,
        random_state=int(CV_THRESHOLD_RANDOM_STATE),
    )
    cv_combos = cv_threshold_combos()
    print(
        f"CV grid порогов: |combos|={len(cv_combos)} (ограничения против вырождения gl→0, gh→1)",
        flush=True,
    )

    fold_rows: list[dict[str, float]] = []

    if not args.skip_cv:
        n_dev = len(dev)
        oof: list[dict | None] = [None] * n_dev
        for fold_i, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n_dev), y_strat)):
            print(f"\n--- OOF fold {fold_i + 1}/{CV_THRESHOLD_N_SPLITS} ---", flush=True)
            tr_idx = np.asarray(tr_idx, dtype=int)
            va_idx = np.asarray(va_idx, dtype=int)
            train_df = dev.iloc[tr_idx].reset_index(drop=True)
            val_df = dev.iloc[va_idx].reset_index(drop=True)
            train_det = [dev_detected[i] for i in tr_idx]
            val_det = [dev_detected[i] for i in va_idx]

            head, clf = fit_standard_models(
                train_df,
                train_det,
                val_df,
                val_det,
                embedder,
                mc_dict,
                verbose=False,
            )
            chunk = _precompute(val_df, val_det, head, clf)
            for k, orig_i in enumerate(va_idx):
                oof[int(orig_i)] = chunk[k]
            print(f"  заполнено OOF-слотов: {sum(x is not None for x in oof)}/{n_dev}", flush=True)

        n_missing = sum(1 for x in oof if x is None)
        if n_missing:
            raise RuntimeError(f"OOF неполный: {n_missing} пустых строк")
        oof_cast: list[dict] = [x for x in oof]  # type narrowing

        best = find_best_threshold_from_precomputed(
            oof_cast,
            dev,
            cv_combos,
            workers=workers,
            label="OOF-dev",
        )
        gh = float(best["gate_high"])
        gl = float(best["gate_low"])
        st = float(best["split_thr"])
        if gl >= gh:
            gl = min(gl, gh - 0.02)
        print(
            f"\nЛучшая тройка по OOF на всём dev: gate_high={gh:.4f} gate_low={gl:.4f} "
            f"split_thr={st:.4f}  (dev split_f1={best['f1']:.4f})",
            flush=True,
        )
        fold_rows = [
            {
                "oof_dev_split_f1": float(best["f1"]),
                "gate_high": gh,
                "gate_low": gl,
                "split_thr": st,
            }
        ]
    else:
        from src.config import (
            SPLIT_GATE_HIGH_THRESHOLD,
            SPLIT_GATE_LOW_THRESHOLD,
            SPLIT_PROBA_THRESHOLD,
        )

        gh = float(SPLIT_GATE_HIGH_THRESHOLD)
        gl = float(SPLIT_GATE_LOW_THRESHOLD)
        st = float(SPLIT_PROBA_THRESHOLD)
        fold_rows = []
        print("skip-cv: пороги из config", flush=True)

    hold_frac = float(CV_FINAL_ES_HOLDOUT_FRAC)
    idx = np.arange(len(dev))
    idx_tr, idx_es = train_test_split(
        idx,
        test_size=hold_frac,
        stratify=y_strat,
        random_state=int(CV_THRESHOLD_RANDOM_STATE),
    )
    train_final = dev.iloc[idx_tr].reset_index(drop=True)
    val_es = dev.iloc[idx_es].reset_index(drop=True)
    train_det_f = [dev_detected[i] for i in idx_tr]
    val_es_det = [dev_detected[i] for i in idx_es]

    print(
        f"\nФинальное обучение на dev: train={len(train_final)}, ES-holdout={len(val_es)}",
        flush=True,
    )
    head_f, clf_f = fit_standard_models(
        train_final,
        train_det_f,
        val_es,
        val_es_det,
        embedder,
        mc_dict,
        verbose=True,
    )
    head_f.save(SHOULD_SPLIT_HEAD_PATH)
    clf_f.save(MODEL_PATH)

    test_preds = [
        resolve_split_mc_ids(
            description=row.description,
            candidates=[mc for mc in test_detected[i] if mc != row.sourceMcId],
            source_mc_id=row.sourceMcId,
            classifier=clf_f,
            should_split_head=head_f,
            detected_mc_ids=test_detected[i],
            gate_low=gl,
            gate_high=gh,
            pair_proba_threshold=st,
        )
        for i, (_, row) in enumerate(test.iterrows())
    ]
    final_res = evaluate_pipeline(test, test_preds, name="cv_final_test")
    rank_m = should_split_head_rank_metrics(test, test_detected, head_f)

    print("=" * 60, flush=True)
    print("TEST (пороги из OOF-grid на dev, test не использовался)", flush=True)
    print("=" * 60, flush=True)
    print(f"  gate_high={gh:.4f} gate_low={gl:.4f} pair_thr={st:.4f}", flush=True)
    print(f"  shouldSplit_accuracy: {final_res['shouldSplit_accuracy']:.4f}", flush=True)
    print(
        f"  shouldSplit_roc_auc:  {rank_m['shouldSplit_roc_auc']:.4f}",
        flush=True,
    )
    print(
        f"  shouldSplit_pr_auc:   {rank_m['shouldSplit_pr_auc']:.4f}",
        flush=True,
    )
    print(f"  split_precision:     {final_res['split_precision']:.4f}", flush=True)
    print(f"  split_recall:        {final_res['split_recall']:.4f}", flush=True)
    print(f"  split_f1:            {final_res['split_f1']:.4f}", flush=True)

    payload = {
        "threshold_method": "oof_full_dev_grid",
        "n_splits": int(CV_THRESHOLD_N_SPLITS),
        "random_state": int(CV_THRESHOLD_RANDOM_STATE),
        "final_es_holdout_frac": hold_frac,
        "oof_summary": fold_rows,
        "chosen_gate_high": gh,
        "chosen_gate_low": gl,
        "chosen_split_thr": st,
        "oof_dev_split_f1": fold_rows[0].get("oof_dev_split_f1") if fold_rows else None,
        "test_split_f1": float(final_res["split_f1"]),
        "test_shouldSplit_accuracy": float(final_res["shouldSplit_accuracy"]),
    }
    CV_JSON.parent.mkdir(parents=True, exist_ok=True)
    CV_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nСводка записана: {CV_JSON}", flush=True)

    save_training_probability_plots(
        DATA_DIR,
        test,
        test_detected,
        head_f,
        clf_f,
        gate_low=gl,
        gate_high=gh,
    )


if __name__ == "__main__":
    main()
