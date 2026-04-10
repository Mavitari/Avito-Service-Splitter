"""Совместная Optuna: ShouldSplitHead + SplitClassifier + пороги гейта и пары.

Objective: средний split_f1 полного resolve_split_mc_ids по StratifiedKFold на train
(при недостаточности данных — один проход: обучение на train, метрика на val).
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.classification.should_split_head import (
    ShouldSplitHead,
    _make_logreg_pipeline as _head_make_logreg_pipe,
)
from src.classification.split_classifier import (
    SplitClassifier,
    _make_prep_pipeline as _clf_make_prep,
    _train_torch_mlp as _clf_train_torch,
)
from src.config import (
    ARTIFACTS_DIR,
    CV_RANDOM_STATE,
    E2E_HEAD_EMBED_PCA_GRID,
    E2E_OPTUNA_GATE_HI_HIGH,
    E2E_OPTUNA_GATE_LO_HIGH,
    E2E_OPTUNA_GATE_LO_LOW,
    E2E_OPTUNA_GATE_MIN_GAP,
    E2E_OPTUNA_MAX_EPOCHS,
    E2E_OPTUNA_N_JOBS,
    E2E_OPTUNA_PAIR_THRESHOLD_HIGH,
    E2E_OPTUNA_PAIR_THRESHOLD_LOW,
    E2E_OPTUNA_CV_FOLDS,
    E2E_OPTUNA_SEED,
    E2E_OPTUNA_TRIALS,
    LOGREG_C_GRID,
    SPLIT_CLASSIFIER_TORCH_BATCH_SIZE,
    SPLIT_CLASSIFIER_TORCH_EPOCHS,
    SPLIT_CLASSIFIER_TORCH_HPO_DROPOUT_GRID,
    SPLIT_CLASSIFIER_TORCH_HPO_FOCAL_GRID,
    SPLIT_CLASSIFIER_TORCH_HPO_HIDDEN_GRID,
    SPLIT_CLASSIFIER_TORCH_HPO_LR_GRID,
    SPLIT_CLASSIFIER_TORCH_HPO_PCA_GRID,
    SPLIT_CLASSIFIER_TORCH_HPO_SAMPLER_R_HIGH,
    SPLIT_CLASSIFIER_TORCH_HPO_SAMPLER_R_LOW,
    SPLIT_CLASSIFIER_TORCH_OPTUNA_WD_HIGH,
    SPLIT_CLASSIFIER_TORCH_OPTUNA_WD_LOW,
    SPLIT_CLASSIFIER_TORCH_PATIENCE,
    SPLIT_CLASSIFIER_TORCH_PLATEAU_FACTOR,
    SPLIT_CLASSIFIER_TORCH_PLATEAU_PATIENCE,
    SPLIT_CLASSIFIER_TORCH_PLATEAU_SCHEDULER,
)
from src.data.schemas_data import McCategory
from src.training.metrics import evaluate_pipeline
from src.split_inference import resolve_split_mc_ids

E2E_THRESHOLDS_JSON = ARTIFACTS_DIR / "e2e_best_thresholds.json"


def _e2e_trial_max_epochs() -> int:
    """Усечение эпох MLP классификатора внутри Optuna trial/CV."""
    cap = int(E2E_OPTUNA_MAX_EPOCHS)
    base = int(SPLIT_CLASSIFIER_TORCH_EPOCHS)
    if cap <= 0:
        return base
    return min(base, cap)


def _resolve_e2e_n_jobs(n: int | None) -> int:
    if n is None or int(n) <= 0:
        return max(1, os.cpu_count() or 1)
    return max(1, int(n))


def _e2e_stratified_row_cv_folds(n_rows: int, y_bool: np.ndarray, requested: int) -> int:
    y = np.asarray(y_bool).astype(int)
    n_pos = int(y.sum())
    n_neg = n_rows - n_pos
    m = min(n_pos, n_neg)
    if m < 2:
        return 0
    return max(2, min(int(requested), m))


def _e2e_subset_rows(
    df: pd.DataFrame,
    det: list[list[int]],
    row_idx: np.ndarray,
) -> tuple[pd.DataFrame, list[list[int]]]:
    row_idx = np.asarray(row_idx, dtype=int)
    sub_df = df.iloc[row_idx].reset_index(drop=True)
    sub_det = [det[int(i)] for i in row_idx]
    return sub_df, sub_det


def _suggest_head_hp(trial: optuna.Trial) -> dict[str, Any]:
    pca_choices = [int(x) for x in E2E_HEAD_EMBED_PCA_GRID]
    c_choices = [float(x) for x in LOGREG_C_GRID]
    return {
        "pca_embed": int(trial.suggest_categorical("h_pca_embed", pca_choices)),
        "C": float(trial.suggest_categorical("h_C", c_choices)),
    }


def _suggest_clf_hp(trial: optuna.Trial) -> dict[str, Any]:
    pca_choices = [int(x) for x in SPLIT_CLASSIFIER_TORCH_HPO_PCA_GRID]
    h_choices = [int(x) for x in SPLIT_CLASSIFIER_TORCH_HPO_HIDDEN_GRID]
    d_choices = [float(x) for x in SPLIT_CLASSIFIER_TORCH_HPO_DROPOUT_GRID]
    lr_choices = [float(x) for x in SPLIT_CLASSIFIER_TORCH_HPO_LR_GRID]
    focal_choices = [float(x) for x in SPLIT_CLASSIFIER_TORCH_HPO_FOCAL_GRID]
    return {
        "pca_embed": int(
            trial.suggest_categorical("c_pca_embed", pca_choices)
        ),
        "hidden": int(trial.suggest_categorical("c_hidden", h_choices)),
        "dropout": float(trial.suggest_categorical("c_dropout", d_choices)),
        "lr": float(trial.suggest_categorical("c_lr", lr_choices)),
        "weight_decay": float(
            trial.suggest_float(
                "c_weight_decay",
                float(SPLIT_CLASSIFIER_TORCH_OPTUNA_WD_LOW),
                float(SPLIT_CLASSIFIER_TORCH_OPTUNA_WD_HIGH),
                log=True,
            )
        ),
        "focal_gamma": float(
            trial.suggest_categorical("c_focal_gamma", focal_choices)
        ),
        "sampler_r": float(
            trial.suggest_float(
                "c_sampler_r",
                float(SPLIT_CLASSIFIER_TORCH_HPO_SAMPLER_R_LOW),
                float(SPLIT_CLASSIFIER_TORCH_HPO_SAMPLER_R_HIGH),
            )
        ),
    }


def _suggest_gate_and_pair(trial: optuna.Trial) -> tuple[float, float, float]:
    g_lo = trial.suggest_float(
        "e2e_gate_lo",
        float(E2E_OPTUNA_GATE_LO_LOW),
        float(E2E_OPTUNA_GATE_LO_HIGH),
    )
    gap = float(E2E_OPTUNA_GATE_MIN_GAP)
    hi_max = float(E2E_OPTUNA_GATE_HI_HIGH)
    min_hi = float(np.clip(g_lo + gap, g_lo + 1e-6, hi_max - 1e-6))
    g_hi = trial.suggest_float("e2e_gate_hi", min_hi, hi_max)
    pair_thr = trial.suggest_float(
        "e2e_pair_thr",
        float(E2E_OPTUNA_PAIR_THRESHOLD_LOW),
        float(E2E_OPTUNA_PAIR_THRESHOLD_HIGH),
    )
    return g_lo, g_hi, pair_thr


def _attach_head_logreg(
    head: ShouldSplitHead,
    pipe: Any,
    *,
    best_C: float,
) -> None:
    head._pipe = pipe
    head.best_C = float(best_C)
    head.use_torch_mlp = False


def _attach_clf_torch(
    clf: SplitClassifier,
    prep: Any,
    model: Any,
    *,
    in_dim: int,
    hp: dict[str, Any],
) -> None:
    clf._prep_pipe = prep
    clf._torch_model = model
    clf._torch_in_dim = int(in_dim)
    clf._torch_hidden = int(hp["hidden"])
    clf._torch_dropout = float(hp["dropout"])
    clf._torch_lr = float(hp["lr"])
    clf.torch_weight_decay = float(hp["weight_decay"])
    pe = int(hp["pca_embed"])
    clf._torch_pca_embed = None if pe == 0 else pe
    clf._torch_focal_gamma = float(hp["focal_gamma"])
    clf._torch_sampler_r = float(hp["sampler_r"])


def _train_head_trial(
    head: ShouldSplitHead,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_emb: int,
    hp: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
) -> None:
    pn = None if int(hp["pca_embed"]) == 0 else int(hp["pca_embed"])
    C = float(hp["C"])
    pipe = _head_make_logreg_pipe(C, n_emb_dims=n_emb, pca_n_components=pn)
    pipe.fit(X_train, y_train)
    _attach_head_logreg(head, pipe, best_C=C)
    head.apply_val_calibration(X_val, y_val)


def _train_clf_trial(
    clf: SplitClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_emb: int,
    hp: dict[str, Any],
    *,
    pair_thr: float,
    device: torch.device,
    seed: int,
) -> None:
    pn = None if int(hp["pca_embed"]) == 0 else int(hp["pca_embed"])
    prep = _clf_make_prep(n_emb_dims=n_emb, pca_n_components=pn)
    prep.fit(X_train, y_train)
    Xt_tr = prep.transform(X_train)
    Xt_va = prep.transform(X_val)
    in_dim = int(Xt_tr.shape[1])
    plateau = bool(SPLIT_CLASSIFIER_TORCH_PLATEAU_SCHEDULER)
    model, _ = _clf_train_torch(
        Xt_tr,
        y_train,
        Xt_va,
        y_val,
        in_dim=in_dim,
        hidden=int(hp["hidden"]),
        dropout=float(hp["dropout"]),
        lr=float(hp["lr"]),
        weight_decay=float(hp["weight_decay"]),
        max_epochs=int(_e2e_trial_max_epochs()),
        batch_size=int(SPLIT_CLASSIFIER_TORCH_BATCH_SIZE),
        patience=int(SPLIT_CLASSIFIER_TORCH_PATIENCE),
        seed=int(seed),
        device=device,
        val_f1_threshold=float(pair_thr),
        use_plateau_scheduler=plateau,
        plateau_factor=float(SPLIT_CLASSIFIER_TORCH_PLATEAU_FACTOR),
        plateau_patience=int(SPLIT_CLASSIFIER_TORCH_PLATEAU_PATIENCE),
        focal_gamma=float(hp["focal_gamma"]),
        sampler_r=float(hp["sampler_r"]),
    )
    _attach_clf_torch(clf, prep, model, in_dim=in_dim, hp=hp)


def _train_head_cv_fold(
    embedder: Any,
    tr_df: pd.DataFrame,
    tr_det: list[list[int]],
    hp: dict[str, Any],
    n_emb: int,
    *,
    device: torch.device,
    seed: int,
    inner_random_state: int,
) -> ShouldSplitHead:
    proto = ShouldSplitHead(embedder)
    Xh_full, yh_full = proto.build_matrix(tr_df, tr_det)
    idx = np.arange(len(yh_full))
    try:
        i_tr, i_es = train_test_split(
            idx,
            test_size=0.15,
            stratify=yh_full.astype(int),
            random_state=inner_random_state,
        )
    except ValueError:
        i_tr, i_es = train_test_split(
            idx, test_size=0.15, random_state=inner_random_state
        )
    pn = None if int(hp["pca_embed"]) == 0 else int(hp["pca_embed"])
    C = float(hp["C"])
    pipe = _head_make_logreg_pipe(C, n_emb_dims=n_emb, pca_n_components=pn)
    pipe.fit(Xh_full[i_tr], yh_full[i_tr])
    head = ShouldSplitHead(embedder)
    _attach_head_logreg(head, pipe, best_C=C)
    head.apply_val_calibration(Xh_full[i_es], yh_full[i_es])
    return head


def _train_clf_cv_fold(
    mc_dict: dict[int, McCategory],
    embedder: Any,
    tr_df: pd.DataFrame,
    tr_det: list[list[int]],
    hp: dict[str, Any],
    *,
    pair_thr: float,
    device: torch.device,
    seed: int,
    inner_random_state: int,
) -> SplitClassifier:
    proto = SplitClassifier(mc_dict, embedder)
    n_emb = int(embedder.dim)
    Xc_full, yc_full = proto.build_dataset(tr_df, tr_det)
    p_idx = np.arange(len(yc_full))
    y_int = np.asarray(yc_full).astype(int)
    try:
        i_tr, i_es = train_test_split(
            p_idx,
            test_size=0.15,
            stratify=y_int,
            random_state=inner_random_state,
        )
    except ValueError:
        i_tr, i_es = train_test_split(
            p_idx, test_size=0.15, random_state=inner_random_state
        )
    pn = None if int(hp["pca_embed"]) == 0 else int(hp["pca_embed"])
    prep = _clf_make_prep(n_emb_dims=n_emb, pca_n_components=pn)
    prep.fit(Xc_full)
    Xt_full = prep.transform(Xc_full)
    plateau = bool(SPLIT_CLASSIFIER_TORCH_PLATEAU_SCHEDULER)
    model, _ = _clf_train_torch(
        Xt_full[i_tr],
        yc_full[i_tr],
        Xt_full[i_es],
        yc_full[i_es],
        in_dim=int(Xt_full.shape[1]),
        hidden=int(hp["hidden"]),
        dropout=float(hp["dropout"]),
        lr=float(hp["lr"]),
        weight_decay=float(hp["weight_decay"]),
        max_epochs=int(_e2e_trial_max_epochs()),
        batch_size=int(SPLIT_CLASSIFIER_TORCH_BATCH_SIZE),
        patience=int(SPLIT_CLASSIFIER_TORCH_PATIENCE),
        seed=int(seed),
        device=device,
        val_f1_threshold=float(pair_thr),
        use_plateau_scheduler=plateau,
        plateau_factor=float(SPLIT_CLASSIFIER_TORCH_PLATEAU_FACTOR),
        plateau_patience=int(SPLIT_CLASSIFIER_TORCH_PLATEAU_PATIENCE),
        focal_gamma=float(hp["focal_gamma"]),
        sampler_r=float(hp["sampler_r"]),
    )
    clf = SplitClassifier(mc_dict, embedder)
    _attach_clf_torch(clf, prep, model, in_dim=int(Xt_full.shape[1]), hp=hp)
    return clf


def _e2e_eval_va_split_f1(
    va_df: pd.DataFrame,
    va_det: list[list[int]],
    head: ShouldSplitHead,
    clf: SplitClassifier,
    g_lo: float,
    g_hi: float,
    pair_thr: float,
) -> float:
    preds: list[list[int]] = []
    for i, (_, row) in enumerate(va_df.iterrows()):
        det = va_det[i]
        cands = [mc for mc in det if mc != row.sourceMcId]
        preds.append(
            resolve_split_mc_ids(
                description=row.description,
                candidates=cands,
                source_mc_id=row.sourceMcId,
                classifier=clf,
                should_split_head=head,
                detected_mc_ids=det,
                gate_low=g_lo,
                gate_high=g_hi,
                pair_proba_threshold=pair_thr,
            )
        )
    m = evaluate_pipeline(va_df, preds, name="e2e_cv")
    return float(m["split_f1"])


def _e2e_objective_cv_mean_split_f1(
    train: pd.DataFrame,
    train_detected: list[list[int]],
    embedder: Any,
    mc_dict: dict[int, McCategory],
    hp_h: dict[str, Any],
    hp_c: dict[str, Any],
    g_lo: float,
    g_hi: float,
    pair_thr: float,
    device: torch.device,
    base_seed: int,
    cv_folds_req: int,
) -> float:
    n_emb = int(embedder.dim)
    y_row = train["shouldSplit"].astype(int).to_numpy()
    k = _e2e_stratified_row_cv_folds(
        len(train), train["shouldSplit"].values, cv_folds_req
    )
    if k < 2:
        raise RuntimeError("CV: внутренне ожидалось k >= 2")
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=CV_RANDOM_STATE)
    scores: list[float] = []
    for fold_idx, (tr_i, va_i) in enumerate(skf.split(np.zeros(len(train)), y_row)):
        tr_df, tr_det = _e2e_subset_rows(train, train_detected, tr_i)
        va_df, va_det = _e2e_subset_rows(train, train_detected, va_i)
        inner_rs = CV_RANDOM_STATE + fold_idx * 31
        seed_h = int(base_seed) + fold_idx * 17
        head = _train_head_cv_fold(
            embedder,
            tr_df,
            tr_det,
            hp_h,
            n_emb,
            device=device,
            seed=seed_h,
            inner_random_state=inner_rs,
        )
        clf = _train_clf_cv_fold(
            mc_dict,
            embedder,
            tr_df,
            tr_det,
            hp_c,
            pair_thr=pair_thr,
            device=device,
            seed=seed_h + 19,
            inner_random_state=inner_rs + 1,
        )
        scores.append(
            _e2e_eval_va_split_f1(va_df, va_det, head, clf, g_lo, g_hi, pair_thr)
        )
    return float(np.mean(scores))


def _head_hp_from_best_params(bp: dict[str, Any]) -> dict[str, Any]:
    return {
        "pca_embed": int(bp["h_pca_embed"]),
        "C": float(bp["h_C"]),
    }


def _clf_hp_from_best_params(bp: dict[str, Any]) -> dict[str, Any]:
    return {
        "pca_embed": int(bp["c_pca_embed"]),
        "hidden": int(bp["c_hidden"]),
        "dropout": float(bp["c_dropout"]),
        "lr": float(bp["c_lr"]),
        "weight_decay": float(bp["c_weight_decay"]),
        "focal_gamma": float(bp["c_focal_gamma"]),
        "sampler_r": float(bp["c_sampler_r"]),
    }


def _final_fit_head_trainval(
    embedder: Any,
    df_tv: pd.DataFrame,
    det_tv: list[list[int]],
    hp: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
) -> ShouldSplitHead:
    del device, seed
    head = ShouldSplitHead(embedder)
    X, y = head.build_matrix(df_tv, det_tv)
    n_emb = int(embedder.dim)
    pn = None if int(hp["pca_embed"]) == 0 else int(hp["pca_embed"])
    C = float(hp["C"])
    try:
        X_trf, X_vaf, y_trf, y_vaf = train_test_split(
            X,
            y,
            test_size=0.1,
            stratify=y,
            random_state=CV_RANDOM_STATE,
        )
    except ValueError:
        X_trf, X_vaf, y_trf, y_vaf = train_test_split(
            X, y, test_size=0.1, random_state=CV_RANDOM_STATE
        )
    pipe = _head_make_logreg_pipe(C, n_emb_dims=n_emb, pca_n_components=pn)
    pipe.fit(X_trf, y_trf)
    _attach_head_logreg(head, pipe, best_C=C)
    head.apply_val_calibration(X_vaf, y_vaf)
    pipe_full = _head_make_logreg_pipe(C, n_emb_dims=n_emb, pca_n_components=pn)
    pipe_full.fit(X, y)
    head._pipe = pipe_full
    head.apply_val_calibration(X_vaf, y_vaf)
    return head


def _final_fit_clf_trainval(
    clf: SplitClassifier,
    df_tv: pd.DataFrame,
    det_tv: list[list[int]],
    hp: dict[str, Any],
    *,
    pair_thr: float,
    device: torch.device,
    seed: int,
) -> None:
    X_full, y_full = clf.build_dataset(df_tv, det_tv)
    n_emb = int(clf.embedder.dim)
    pn = None if int(hp["pca_embed"]) == 0 else int(hp["pca_embed"])
    prep_final = _clf_make_prep(n_emb_dims=n_emb, pca_n_components=pn)
    prep_final.fit(X_full, y_full)
    Xt_full = prep_final.transform(X_full)
    try:
        X_trf, X_vaf, y_trf, y_vaf = train_test_split(
            Xt_full,
            y_full,
            test_size=0.1,
            stratify=y_full,
            random_state=CV_RANDOM_STATE,
        )
    except ValueError:
        X_trf, X_vaf, y_trf, y_vaf = train_test_split(
            Xt_full, y_full, test_size=0.1, random_state=CV_RANDOM_STATE
        )
    plateau = bool(SPLIT_CLASSIFIER_TORCH_PLATEAU_SCHEDULER)
    final_model, _ = _clf_train_torch(
        X_trf,
        y_trf,
        X_vaf,
        y_vaf,
        in_dim=int(Xt_full.shape[1]),
        hidden=int(hp["hidden"]),
        dropout=float(hp["dropout"]),
        lr=float(hp["lr"]),
        weight_decay=float(hp["weight_decay"]),
        max_epochs=int(SPLIT_CLASSIFIER_TORCH_EPOCHS),
        batch_size=int(SPLIT_CLASSIFIER_TORCH_BATCH_SIZE),
        patience=int(SPLIT_CLASSIFIER_TORCH_PATIENCE),
        seed=int(seed),
        device=device,
        val_f1_threshold=float(pair_thr),
        use_plateau_scheduler=plateau,
        plateau_factor=float(SPLIT_CLASSIFIER_TORCH_PLATEAU_FACTOR),
        plateau_patience=int(SPLIT_CLASSIFIER_TORCH_PLATEAU_PATIENCE),
        focal_gamma=float(hp["focal_gamma"]),
        sampler_r=float(hp["sampler_r"]),
    )
    _attach_clf_torch(clf, prep_final, final_model, in_dim=int(Xt_full.shape[1]), hp=hp)
    clf.pos_threshold = float(pair_thr)


def run_e2e_study_and_final_fit(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_detected: list[list[int]],
    val_detected: list[list[int]],
    embedder: Any,
    mc_dict: dict[int, McCategory],
    *,
    n_trials: int | None = None,
    n_jobs: int | None = None,
    seed: int | None = None,
) -> tuple[ShouldSplitHead, SplitClassifier, float, float, float]:
    nt = int(E2E_OPTUNA_TRIALS if n_trials is None else n_trials)
    if nt <= 0:
        raise ValueError("n_trials для E2E должен быть > 0")
    opt_seed = int(E2E_OPTUNA_SEED if seed is None else seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_opt_jobs = _resolve_e2e_n_jobs(E2E_OPTUNA_N_JOBS if n_jobs is None else n_jobs)
    if device.type == "cuda" and n_opt_jobs > 1:
        print("E2E Optuna: CUDA — n_jobs сброшен до 1.", flush=True)
        n_opt_jobs = 1

    head0 = ShouldSplitHead(embedder)
    Xh_tr, yh_tr = head0.build_matrix(train, train_detected)
    Xh_va, yh_va = head0.build_matrix(val, val_detected)
    n_emb = int(embedder.dim)

    clf0 = SplitClassifier(mc_dict, embedder)
    Xc_tr, yc_tr = clf0.build_dataset(train, train_detected)
    Xc_va, yc_va = clf0.build_dataset(val, val_detected)

    cv_req = int(E2E_OPTUNA_CV_FOLDS)
    k_eff = _e2e_stratified_row_cv_folds(
        len(train), train["shouldSplit"].values, cv_req
    )

    def objective(trial: optuna.Trial) -> float:
        torch.set_num_threads(1)
        hp_h = _suggest_head_hp(trial)
        hp_c = _suggest_clf_hp(trial)
        g_lo, g_hi, pair_thr = _suggest_gate_and_pair(trial)
        tr_seed = opt_seed + trial.number * 97

        if k_eff >= 2:
            return _e2e_objective_cv_mean_split_f1(
                train,
                train_detected,
                embedder,
                mc_dict,
                hp_h,
                hp_c,
                g_lo,
                g_hi,
                pair_thr,
                device,
                tr_seed,
                cv_req,
            )

        head = ShouldSplitHead(embedder)
        clf = SplitClassifier(mc_dict, embedder)
        _train_head_trial(
            head,
            Xh_tr,
            yh_tr,
            Xh_va,
            yh_va,
            n_emb,
            hp_h,
            device=device,
            seed=tr_seed,
        )
        _train_clf_trial(
            clf,
            Xc_tr,
            yc_tr,
            Xc_va,
            yc_va,
            n_emb,
            hp_c,
            pair_thr=pair_thr,
            device=device,
            seed=tr_seed + 31,
        )
        return _e2e_eval_va_split_f1(
            val, val_detected, head, clf, g_lo, g_hi, pair_thr
        )

    optuna.logging.set_verbosity(optuna.logging.INFO)
    sampler = optuna.samplers.TPESampler(seed=opt_seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def _cb(st: optuna.study.Study, tr: optuna.trial.FrozenTrial) -> None:
        if tr.state != optuna.trial.TrialState.COMPLETE:
            return
        last_v = float(tr.value) if tr.value is not None else float("nan")
        try:
            bv = float(st.best_value)
            bt = st.best_trial.number + 1
        except ValueError:
            bv = float("nan")
            bt = 0
        rem = nt - (tr.number + 1)
        obj_lbl = "mean_cv_split_f1" if k_eff >= 2 else "holdout_val_split_f1"
        print(
            f"\rE2E Optuna: trial {tr.number + 1}/{nt}, осталось {rem}, "
            f"last {obj_lbl}={last_v:.4f}, best={bv:.4f} (#{bt})   ",
            end="",
            flush=True,
        )

    if k_eff >= 2:
        obj_desc = (
            f"mean E2E split_f1, StratifiedKFold on train rows (k={k_eff}, "
            f"requested={cv_req})"
        )
    else:
        obj_desc = (
            "split_f1 on holdout val (train слишком мал для стратифицированного CV)"
        )
    print(
        f"E2E Optuna: trials={nt}, n_jobs={n_opt_jobs}, objective={obj_desc}, "
        f"device={device}",
        flush=True,
    )
    study.optimize(
        objective,
        n_trials=nt,
        n_jobs=n_opt_jobs,
        callbacks=[_cb],
        show_progress_bar=False,
    )
    print(flush=True)
    if study.best_trial is None:
        raise RuntimeError("E2E Optuna: нет успешных trials.")

    bp = study.best_params
    hp_h = _head_hp_from_best_params(bp)
    hp_c = _clf_hp_from_best_params(bp)
    g_lo = float(bp["e2e_gate_lo"])
    g_hi = float(bp["e2e_gate_hi"])
    pair_thr = float(bp["e2e_pair_thr"])
    best_f1 = float(study.best_value)

    best_lbl = "best mean_cv_split_f1" if k_eff >= 2 else "best holdout_val_split_f1"
    print(
        f"E2E Optuna: {best_lbl}={best_f1:.4f}; "
        f"gate_lo={g_lo:.4f} gate_hi={g_hi:.4f} pair_thr={pair_thr:.4f}",
        flush=True,
    )

    df_tv = pd.concat([train, val], ignore_index=True)
    det_tv = list(train_detected) + list(val_detected)

    final_head = _final_fit_head_trainval(
        embedder,
        df_tv,
        det_tv,
        hp_h,
        device=device,
        seed=opt_seed + 10_000,
    )
    final_clf = SplitClassifier(mc_dict, embedder)
    _final_fit_clf_trainval(
        final_clf,
        df_tv,
        det_tv,
        hp_c,
        pair_thr=pair_thr,
        device=device,
        seed=opt_seed + 20_000,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "gate_low": g_lo,
        "gate_high": g_hi,
        "split_proba_threshold": pair_thr,
        "objective_split_f1": best_f1,
        "val_split_f1": best_f1,
        "e2e_objective_mode": "cv_mean_split_f1" if k_eff >= 2 else "holdout_val_split_f1",
        "e2e_cv_folds_requested": cv_req,
        "e2e_cv_folds_effective": k_eff if k_eff >= 2 else None,
        "head_params": hp_h,
        "clf_params": hp_c,
        "n_trials": nt,
        "seed": opt_seed,
    }
    with open(E2E_THRESHOLDS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"E2E: пороги и гиперы сохранены в {E2E_THRESHOLDS_JSON}", flush=True)
    print(
        "Для инференса без явных аргументов в resolve_split_mc_ids задайте в config.py: "
        f"SPLIT_GATE_LOW_THRESHOLD={g_lo}, SPLIT_GATE_HIGH_THRESHOLD={g_hi}, "
        f"SPLIT_PROBA_THRESHOLD={pair_thr}",
        flush=True,
    )

    return final_head, final_clf, g_lo, g_hi, pair_thr
