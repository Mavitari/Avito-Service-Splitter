from __future__ import annotations

import pandas as pd

from src.classification.embedder import Embedder
from src.classification.should_split_head import ShouldSplitHead
from src.classification.split_classifier import SplitClassifier
from src.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    E2E_OPTUNA_TRIALS,
    SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS,
    SHOULD_SPLIT_HEAD_PATH,
    SPLIT_CLASSIFIER_EMBED_ONLY,
    SPLIT_CLASSIFIER_TORCH_OPTUNA_TRIALS,
    SPLIT_CLASSIFIER_TORCH_WEIGHT_DECAY,
    SPLIT_CLASSIFIER_TORCH_WEIGHT_DECAY_GRID,
    SPLIT_CLASSIFIER_SELECT_WD_BY_PIPELINE_VAL,
    SPLIT_CLASSIFIER_USE_WD_GRID,
    SPLIT_EMBED_PCA_N_COMPONENTS,
    SPLIT_GATE_HIGH_THRESHOLD,
    SPLIT_GATE_LOW_THRESHOLD,
    SPLIT_PROBA_THRESHOLD,
)
from src.data.loader import load_dataset, load_mc_dict
from src.detection.keyword_detector import KeywordDetector
from src.split_inference import resolve_split_mc_ids
from src.training.e2e_optuna import run_e2e_study_and_final_fit
from src.training.metrics import (
    evaluate_detection,
    evaluate_pipeline,
    should_split_head_rank_metrics,
)
from src.training.training_plots import save_training_probability_plots


def fit_standard_models(
    train_df: pd.DataFrame,
    train_detected: list[list[int]],
    val_df: pd.DataFrame,
    val_detected: list[list[int]],
    embedder: Embedder,
    mc_dict: dict,
    *,
    verbose: bool = True,
) -> tuple[ShouldSplitHead, SplitClassifier]:
    """
    Обучение ShouldSplitHead + SplitClassifier (без E2E Optuna, без сохранения на диск).
    val_* — для early stopping / внутренней валидации при fit.
    """
    if verbose:
        if SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS:
            print(
                f"ShouldSplitHead: PCA на эмбеддинге до {SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS} "
                "компонент (после StandardScaler; скаляры и HEAD ctx без PCA)."
            )
        else:
            print("ShouldSplitHead: PCA на эмбеддинге выключено (None или 0 в config).")
    should_split_head = ShouldSplitHead(embedder)
    if verbose:
        print(
            "ShouldSplitHead: LogisticRegression; "
            "сетка C — SHOULD_SPLIT_HEAD_USE_C_GRID / LOGREG_C_GRID."
        )
    should_split_head.fit(train_df, train_detected, val_df, val_detected)
    if verbose and should_split_head.is_fitted:
        Xv_h, yv_h = should_split_head.build_matrix(val_df, val_detected)
        f1_v = should_split_head.f1_positive_at_threshold(Xv_h, yv_h, 0.5)
        print(f"ShouldSplitHead: val F1@0.5 (фикс. порог)={f1_v:.4f}")
    if verbose:
        should_split_head.print_ctx_importance()

    classifier = SplitClassifier(mc_dict, embedder)
    X_train, y_train = classifier.build_dataset(train_df, train_detected)
    X_val, y_val = classifier.build_dataset(val_df, val_detected)
    if verbose:
        if SPLIT_CLASSIFIER_TORCH_OPTUNA_TRIALS > 0:
            print(
                "SplitClassifier: PyTorch MLP — Optuna (SPLIT_CLASSIFIER_TORCH_OPTUNA_*), "
                "каждый trial: StratifiedKFold CV на train-парах, objective = mean F1@SPLIT_PROBA_THRESHOLD; "
                "затем финальное обучение на train+val."
            )
        elif SPLIT_CLASSIFIER_USE_WD_GRID:
            print(
                "SplitClassifier: PyTorch MLP — AdamW, early stopping по val F1@SPLIT_PROBA_THRESHOLD; "
                f"перебор weight_decay (|grid|={len(SPLIT_CLASSIFIER_TORCH_WEIGHT_DECAY_GRID)})."
            )
        else:
            print(
                "SplitClassifier: PyTorch MLP — AdamW, early stopping по val F1@SPLIT_PROBA_THRESHOLD; "
                f"weight_decay={SPLIT_CLASSIFIER_TORCH_WEIGHT_DECAY}."
            )
        print(f"Features: {X_train.shape[1]} (detector-aligned pairs)")
        if SPLIT_CLASSIFIER_EMBED_ONLY:
            print(
                "Внимание: SPLIT_CLASSIFIER_EMBED_ONLY — у кандидатов одного объявления "
                "одинаковый эмбеддинг; без one-hot кандидата модель не различает микрокатегории."
            )
        if SPLIT_EMBED_PCA_N_COMPONENTS:
            print(
                f"PCA на блоке эмбеддинга: до {SPLIT_EMBED_PCA_N_COMPONENTS} компонент "
                "(после StandardScaler; one-hot и ctx без PCA)."
            )
        else:
            print("PCA на блоке эмбеддинга: выключено (в конфиге None или 0).")
    classifier.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        val_df=val_df if verbose else None,
        val_detected=val_detected if verbose else None,
        pipeline_val_head=(
            should_split_head
            if verbose and SPLIT_CLASSIFIER_SELECT_WD_BY_PIPELINE_VAL
            else None
        ),
    )
    if verbose:
        classifier.print_ctx_and_embed_importance()
    return should_split_head, classifier


def train() -> None:
    mc_dict = load_mc_dict()
    df = load_dataset()

    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")

    embedder = Embedder()
    embedder.load_cache(df["description"].unique().tolist())

    detector = KeywordDetector(mc_dict)
    train_detected = [detector.detect(r.description) for _, r in train.iterrows()]
    val_detected = [detector.detect(r.description) for _, r in val.iterrows()]
    test_detected = [detector.detect(r.description) for _, r in test.iterrows()]

    det_test = evaluate_detection(test, test_detected, "detection_test")
    det_val = evaluate_detection(val, val_detected, "detection_val")
    print(f"Detection test: {det_test}")
    print(f"Detection val:  {det_val}")

    gate_lo = float(SPLIT_GATE_LOW_THRESHOLD)
    gate_hi = float(SPLIT_GATE_HIGH_THRESHOLD)
    pair_thr = float(SPLIT_PROBA_THRESHOLD)
    threshold_source = "config SPLIT_*"

    if int(E2E_OPTUNA_TRIALS) > 0:
        if int(SPLIT_CLASSIFIER_TORCH_OPTUNA_TRIALS) > 0:
            print(
                "Внимание: при E2E_OPTUNA_TRIALS>0 внутренний Optuna у SplitClassifier "
                "не используется — задайте SPLIT_CLASSIFIER_TORCH_OPTUNA_TRIALS=0, "
                "чтобы не путать два уровня HPO.",
                flush=True,
            )
        should_split_head, classifier, gate_lo, gate_hi, pair_thr = (
            run_e2e_study_and_final_fit(
                train,
                val,
                train_detected,
                val_detected,
                embedder,
                mc_dict,
            )
        )
        threshold_source = "E2E Optuna"
    else:
        should_split_head, classifier = fit_standard_models(
            train,
            train_detected,
            val,
            val_detected,
            embedder,
            mc_dict,
            verbose=True,
        )
        if should_split_head.is_fitted:
            Xt_h, yt_h = should_split_head.build_matrix(test, test_detected)
            f1_t = should_split_head.f1_positive_at_threshold(Xt_h, yt_h, 0.5)
            Xv_h, yv_h = should_split_head.build_matrix(val, val_detected)
            f1_v = should_split_head.f1_positive_at_threshold(Xv_h, yv_h, 0.5)
            print(f"ShouldSplitHead: F1@0.5 — val={f1_v:.4f}, test={f1_t:.4f}")
        should_split_head.save(SHOULD_SPLIT_HEAD_PATH)
        classifier.save(ARTIFACTS_DIR / "split_classifier.pkl")

    if int(E2E_OPTUNA_TRIALS) > 0:
        if SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS:
            print(
                f"ShouldSplitHead: PCA на эмбеддинге до {SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS} "
                "компонент (после StandardScaler; скаляры и HEAD ctx без PCA)."
            )
        else:
            print("ShouldSplitHead: PCA на эмбеддинге выключено (None или 0 в config).")
        print(
            "E2E: гиперпараметры головы и классификатора подобраны совместно; "
            "см. artifacts/e2e_best_thresholds.json",
            flush=True,
        )
        should_split_head.print_ctx_importance()
        should_split_head.save(SHOULD_SPLIT_HEAD_PATH)
        classifier.save(ARTIFACTS_DIR / "split_classifier.pkl")

    print(
        "split_gate: ShouldSplitHead P(shouldSplit); "
        f"low={gate_lo} high={gate_hi}; "
        f"между — SplitClassifier (pair_thr={pair_thr}); источник: {threshold_source}"
    )
    test_split_preds = [
        resolve_split_mc_ids(
            description=row.description,
            candidates=[mc for mc in test_detected[i] if mc != row.sourceMcId],
            source_mc_id=row.sourceMcId,
            classifier=classifier,
            should_split_head=should_split_head,
            detected_mc_ids=test_detected[i],
            gate_low=gate_lo,
            gate_high=gate_hi,
            pair_proba_threshold=pair_thr,
        )
        for i, (_, row) in enumerate(test.iterrows())
    ]

    final_res = evaluate_pipeline(test, test_split_preds, name="final_pipeline")
    rank_m = should_split_head_rank_metrics(test, test_detected, should_split_head)
    print("=" * 60)
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ НА TEST")
    print("=" * 60)
    print(f"  shouldSplit_accuracy: {final_res['shouldSplit_accuracy']:.4f}")
    print(
        f"  shouldSplit_roc_auc:  {rank_m['shouldSplit_roc_auc']:.4f} "
        "(P head vs shouldSplit)"
    )
    print(
        f"  shouldSplit_pr_auc:   {rank_m['shouldSplit_pr_auc']:.4f} "
        "(P head vs shouldSplit)"
    )
    print(f"  split_precision:     {final_res['split_precision']:.4f}")
    print(f"  split_recall:        {final_res['split_recall']:.4f}")
    print(f"  split_f1:            {final_res['split_f1']:.4f}")

    save_training_probability_plots(
        DATA_DIR,
        test,
        test_detected,
        should_split_head,
        classifier,
        gate_low=gate_lo,
        gate_high=gate_hi,
        pair_threshold=pair_thr,
    )


if __name__ == "__main__":
    train()
