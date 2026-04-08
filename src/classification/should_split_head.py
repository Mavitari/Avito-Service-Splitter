"""Row-level P(shouldSplit): эмбеддинг + скаляры; LogisticRegression или PyTorch MLP."""

from __future__ import annotations

import os
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.classification.embedder import Embedder
from src.classification.features import HEAD_FEATURE_KEYS, compute_head_features
from src.classification.split_classifier import _EmbedPCABlock
import src.config as _cfg
from src.config import (
    CV_N_JOBS,
    CV_RANDOM_STATE,
    LOGREG_C_GRID,
    LOGREG_MAX_ITER,
    SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS,
    SHOULD_SPLIT_HEAD_LR_C,
    SHOULD_SPLIT_HEAD_TORCH_BATCH_SIZE,
    SHOULD_SPLIT_HEAD_TORCH_DROPOUT,
    SHOULD_SPLIT_HEAD_TORCH_EPOCHS,
    SHOULD_SPLIT_HEAD_TORCH_FOCAL_GAMMA,
    SHOULD_SPLIT_HEAD_TORCH_HIDDEN,
    SHOULD_SPLIT_HEAD_TORCH_HPO_DROPOUT_GRID,
    SHOULD_SPLIT_HEAD_TORCH_HPO_HIDDEN_GRID,
    SHOULD_SPLIT_HEAD_TORCH_HPO_LR_GRID,
    SHOULD_SPLIT_HEAD_TORCH_HPO_PCA_GRID,
    SHOULD_SPLIT_HEAD_TORCH_LR,
    SHOULD_SPLIT_HEAD_TORCH_OPTUNA_CV_FOLDS,
    SHOULD_SPLIT_HEAD_TORCH_OPTUNA_N_JOBS,
    SHOULD_SPLIT_HEAD_TORCH_OPTUNA_SEED,
    SHOULD_SPLIT_HEAD_TORCH_OPTUNA_TRIALS,
    SHOULD_SPLIT_HEAD_TORCH_OPTUNA_WD_HIGH,
    SHOULD_SPLIT_HEAD_TORCH_OPTUNA_WD_LOW,
    SHOULD_SPLIT_HEAD_TORCH_PATIENCE,
    SHOULD_SPLIT_HEAD_TORCH_PLATEAU_FACTOR,
    SHOULD_SPLIT_HEAD_TORCH_PLATEAU_PATIENCE,
    SHOULD_SPLIT_HEAD_TORCH_PLATEAU_SCHEDULER,
    SHOULD_SPLIT_HEAD_TORCH_WEIGHT_DECAY,
    SHOULD_SPLIT_HEAD_TORCH_WEIGHT_DECAY_GRID,
    SHOULD_SPLIT_HEAD_USE_C_GRID,
    SHOULD_SPLIT_HEAD_USE_TORCH_MLP,
    R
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


class _TorchRowMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        d = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _binary_val_balanced_accuracy(y_true: np.ndarray, proba_pos: np.ndarray) -> float:
    """Balanced accuracy при пороге 0.5; при одном классе на val — 0."""
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba_pos, dtype=np.float64) >= 0.5).astype(int)
    if y.size == 0 or int(y.min()) == int(y.max()):
        return 0.0
    return float(balanced_accuracy_score(y, pred))


def _torch_train_loss(
    logit: torch.Tensor,
    y: torch.Tensor,
    *,
    pos_w: float,
    focal_gamma: float,
    device: torch.device,
) -> torch.Tensor:
    yf = y.float()
    pw = torch.tensor([float(pos_w)], device=device, dtype=torch.float32)
    bce = F.binary_cross_entropy_with_logits(logit, yf, reduction="none", pos_weight=pw)
    if focal_gamma <= 0:
        return bce.mean()
    prob = torch.sigmoid(logit)
    pt = torch.where(yf > 0.5, prob, 1.0 - prob)
    mod = (1.0 - pt).clamp(min=1e-6).pow(float(focal_gamma))
    return (bce * mod).mean()


def _train_torch_mlp(
    Xt_train: np.ndarray,
    y_train: np.ndarray,
    Xt_val: np.ndarray,
    y_val: np.ndarray,
    *,
    in_dim: int,
    hidden: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    batch_size: int,
    patience: int,
    seed: int,
    device: torch.device,
    use_plateau_scheduler: bool = False,
    plateau_factor: float = 0.5,
    plateau_patience: int = 8,
    focal_gamma: float = 0.0,
) -> tuple[_TorchRowMLP, float]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if int(Xt_train.shape[1]) != int(in_dim):
        raise ValueError(f"in_dim={in_dim} != Xt_train.shape[1]={Xt_train.shape[1]}")

    model = _TorchRowMLP(in_dim, hidden, dropout).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    sched: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
    if use_plateau_scheduler:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="max",
            factor=float(plateau_factor),
            patience=int(plateau_patience),
            threshold=1e-4,
        )

    n_pos = int(np.sum(y_train))
    n_neg = int(len(y_train) - n_pos)
    pos_w = float(n_neg / max(n_pos, 1))

    X_t = torch.from_numpy(np.asarray(Xt_train, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_train, dtype=np.float32))
    ds = TensorDataset(X_t, y_t)
    bs = min(int(batch_size), len(ds))
    if n_pos > 0 and n_neg > 0:
        y_b = np.asarray(y_train).astype(bool)
        sample_w = np.empty(len(y_b), dtype=np.float64)
        r = R
        sample_w[y_b] = r / n_pos
        sample_w[~y_b] = (1.0 - r) / n_neg
        gen = torch.Generator()
        gen.manual_seed(int(seed))
        sampler = WeightedRandomSampler(
            torch.from_numpy(sample_w),
            num_samples=len(sample_w),
            replacement=True,
            generator=gen,
        )
        loader = DataLoader(ds, batch_size=bs, sampler=sampler, drop_last=False)
    else:
        loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False)

    best_bacc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    bad = 0

    for _epoch in range(int(max_epochs)):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logit = model(xb)
            loss = _torch_train_loss(
                logit, yb, pos_w=pos_w, focal_gamma=focal_gamma, device=device
            )
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(np.asarray(Xt_val, dtype=np.float32)).to(device)
            logit_v = model(xv)
            pv = torch.sigmoid(logit_v).cpu().numpy()
        bacc = _binary_val_balanced_accuracy(y_val, pv)
        if sched is not None:
            sched.step(bacc)
        if bacc > best_bacc:
            best_bacc = bacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(patience):
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    model.cpu()
    return model, best_bacc


def _resolve_torch_wd_workers(n: int) -> int:
    if n is None or int(n) <= 0:
        return max(1, (os.cpu_count() or 1))
    return max(1, int(n))


def _stratified_cv_folds(y: np.ndarray, requested: int) -> int:
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    m = min(n_pos, n_neg)
    if m < 2:
        return 0
    return max(2, min(int(requested), m))


def _parallel_map_with_progress(
    fn,
    jobs: list,
    *,
    max_workers: int,
    label: str,
) -> list:
    """Запускает fn(job) по списку; печатает прогресс «сделано/всего» и остаток."""
    total = len(jobs)
    if total == 0:
        return []
    workers = min(max(1, int(max_workers)), total)
    print(f"{label}: всего {total} задач, параллельно workers={workers}", flush=True)
    results: list = [None] * total
    done_lock = threading.Lock()
    done_count = [0]

    def _wrapped(i: int):
        r = fn(jobs[i])
        with done_lock:
            done_count[0] += 1
            d = done_count[0]
            rem = total - d
            print(
                f"\r{label} готово {d}/{total}, осталось {rem}   ",
                end="",
                flush=True,
            )
        return i, r

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_wrapped, i): i for i in range(total)}
        for fut in as_completed(futures):
            i, r = fut.result()
            results[i] = r
    print(flush=True)
    return results


def _mean_cv_balanced_acc_torch_params(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    n_emb: int,
    pca_tag: int,
    hidden: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    batch_size: int,
    patience: int,
    device: torch.device,
    use_plateau: bool,
    plateau_factor: float,
    plateau_patience: int,
    focal_gamma: float,
    cv_folds_req: int,
    base_seed: int,
) -> float:
    """Средний balanced accuracy (порог 0.5) по StratifiedKFold на X_train (prep на каждом фолде)."""
    torch.set_num_threads(1)
    pn = None if int(pca_tag) == 0 else int(pca_tag)
    k = _stratified_cv_folds(y_train, cv_folds_req)
    n_pos = int(np.sum(y_train))
    if n_pos == 0 or n_pos == len(y_train):
        return 0.0

    def _one_fold(
        X_tr: np.ndarray,
        X_va: np.ndarray,
        y_tr: np.ndarray,
        y_va: np.ndarray,
        seed: int,
    ) -> float:
        prep = _make_prep_pipeline(n_emb_dims=n_emb, pca_n_components=pn)
        prep.fit(X_tr, y_tr)
        Xt_tr = prep.transform(X_tr)
        Xt_va = prep.transform(X_va)
        _, bacc = _train_torch_mlp(
            Xt_tr,
            y_tr,
            Xt_va,
            y_va,
            in_dim=int(Xt_tr.shape[1]),
            hidden=int(hidden),
            dropout=float(dropout),
            lr=float(lr),
            weight_decay=float(weight_decay),
            max_epochs=int(max_epochs),
            batch_size=int(batch_size),
            patience=int(patience),
            seed=int(seed),
            device=device,
            use_plateau_scheduler=bool(use_plateau),
            plateau_factor=float(plateau_factor),
            plateau_patience=int(plateau_patience),
            focal_gamma=float(focal_gamma),
        )
        return float(bacc)

    if k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=CV_RANDOM_STATE)
        scores: list[float] = []
        for fold_idx, (tr_i, va_i) in enumerate(
            skf.split(np.zeros(len(y_train)), y_train)
        ):
            scores.append(
                _one_fold(
                    X_train[tr_i],
                    X_train[va_i],
                    y_train[tr_i],
                    y_train[va_i],
                    int(base_seed) + fold_idx * 17,
                )
            )
        return float(np.mean(scores))

    X_tr, X_va, y_tr, y_va = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        stratify=y_train,
        random_state=CV_RANDOM_STATE,
    )
    return _one_fold(X_tr, X_va, y_tr, y_va, int(base_seed))


def _extract_head_ctx(text: str) -> np.ndarray:
    """Контекстные фичи уровня строки (без mc_id) для ShouldSplitHead."""
    d = compute_head_features(text)
    return np.array([d[k] for k in HEAD_FEATURE_KEYS], dtype=np.float32)


class ShouldSplitHead:
    """Обучается на уровне объявления; split_gate: пороги SPLIT_GATE_* из config."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._pipe: Pipeline | None = None
        self._prep_pipe: Pipeline | None = None
        self._torch_model: _TorchRowMLP | None = None
        self.use_torch_mlp: bool = bool(SHOULD_SPLIT_HEAD_USE_TORCH_MLP)
        # LogReg: C; torch: weight_decay (лучший после Optuna / сетки).
        if self.use_torch_mlp:
            self.best_C = float(SHOULD_SPLIT_HEAD_TORCH_WEIGHT_DECAY)
        else:
            self.best_C = float(SHOULD_SPLIT_HEAD_LR_C)
        self.threshold: float = 0.5
        self._torch_in_dim: int = 0
        self._torch_hidden: int = int(SHOULD_SPLIT_HEAD_TORCH_HIDDEN)
        self._torch_dropout: float = float(SHOULD_SPLIT_HEAD_TORCH_DROPOUT)
        self._torch_lr: float = float(SHOULD_SPLIT_HEAD_TORCH_LR)
        self._torch_pca_embed: int | None = None
        self._torch_predict_lock = threading.Lock()

    @property
    def is_fitted(self) -> bool:
        return self._pipe is not None or self._torch_model is not None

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

        n_emb = int(self.embedder.dim)
        pca_n = (
            SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS
            if SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS is not None
            and SHOULD_SPLIT_HEAD_EMBED_PCA_N_COMPONENTS > 0
            else None
        )

        use_torch = bool(SHOULD_SPLIT_HEAD_USE_TORCH_MLP)
        self.use_torch_mlp = use_torch
        if use_torch:
            self._fit_torch(
                X_train,
                y_train,
                X_val,
                y_val,
                n_emb=n_emb,
                pca_n=pca_n,
            )
            if self._prep_pipe is not None and "emb_pca" in self._prep_pipe.named_steps:
                ep = self._prep_pipe.named_steps["emb_pca"]
                req = self._torch_pca_embed if self._torch_pca_embed is not None else pca_n
                print(
                    f"ShouldSplitHead PCA на эмбеддинге: {n_emb} -> {ep.pca_.n_components_} "
                    f"компонент (запрошено до {req})"
                )
            self.print_val_row_diagnostics(X_val, y_val)
            return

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
        self._prep_pipe = None
        self._torch_model = None
        if pca_n is not None and "emb_pca" in self._pipe.named_steps:
            ep = self._pipe.named_steps["emb_pca"]
            print(
                f"ShouldSplitHead PCA на эмбеддинге: {n_emb} -> {ep.pca_.n_components_} "
                f"компонент (запрошено до {pca_n})"
            )
        self.print_val_row_diagnostics(X_val, y_val)

    def _fit_torch(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        *,
        n_emb: int,
        pca_n: int | None,
    ) -> None:
        self._pipe = None
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        plateau = bool(SHOULD_SPLIT_HEAD_TORCH_PLATEAU_SCHEDULER)
        pf = float(SHOULD_SPLIT_HEAD_TORCH_PLATEAU_FACTOR)
        pp = int(SHOULD_SPLIT_HEAD_TORCH_PLATEAU_PATIENCE)
        focal = float(SHOULD_SPLIT_HEAD_TORCH_FOCAL_GAMMA)
        max_ep = int(SHOULD_SPLIT_HEAD_TORCH_EPOCHS)
        bs = int(SHOULD_SPLIT_HEAD_TORCH_BATCH_SIZE)
        pat = int(SHOULD_SPLIT_HEAD_TORCH_PATIENCE)
        n_trials = int(SHOULD_SPLIT_HEAD_TORCH_OPTUNA_TRIALS)

        if n_trials > 0:
            optuna.logging.set_verbosity(optuna.logging.INFO)
            pca_choices = [int(x) for x in SHOULD_SPLIT_HEAD_TORCH_HPO_PCA_GRID]
            h_choices = [int(x) for x in SHOULD_SPLIT_HEAD_TORCH_HPO_HIDDEN_GRID]
            d_choices = [float(x) for x in SHOULD_SPLIT_HEAD_TORCH_HPO_DROPOUT_GRID]
            lr_choices = [float(x) for x in SHOULD_SPLIT_HEAD_TORCH_HPO_LR_GRID]
            cv_req = int(SHOULD_SPLIT_HEAD_TORCH_OPTUNA_CV_FOLDS)
            opt_seed = int(SHOULD_SPLIT_HEAD_TORCH_OPTUNA_SEED)
            n_opt_jobs = max(1, int(SHOULD_SPLIT_HEAD_TORCH_OPTUNA_N_JOBS))
            if device.type == "cuda" and n_opt_jobs > 1:
                print(
                    "ShouldSplitHead: CUDA — OPTUNA_N_JOBS сброшен до 1.",
                    flush=True,
                )
                n_opt_jobs = 1
            k_eff = _stratified_cv_folds(y_train, cv_req)
            print(
                f"ShouldSplitHead (PyTorch): Optuna TPE, trials={n_trials}, "
                f"CV balanced acc. на train (folds={k_eff if k_eff >= 2 else 'strat. holdout 80/20'}), "
                f"optuna_n_jobs={n_opt_jobs}, device={device}",
                flush=True,
            )

            def objective(trial: optuna.Trial) -> float:
                pca_tag = trial.suggest_categorical("pca_embed", pca_choices)
                hidden = trial.suggest_categorical("hidden", h_choices)
                dropout = trial.suggest_categorical("dropout", d_choices)
                lr = trial.suggest_categorical("lr", lr_choices)
                wd = trial.suggest_float(
                    "weight_decay",
                    float(SHOULD_SPLIT_HEAD_TORCH_OPTUNA_WD_LOW),
                    float(SHOULD_SPLIT_HEAD_TORCH_OPTUNA_WD_HIGH),
                    log=True,
                )
                return _mean_cv_balanced_acc_torch_params(
                    X_train,
                    y_train,
                    n_emb=n_emb,
                    pca_tag=int(pca_tag),
                    hidden=int(hidden),
                    dropout=float(dropout),
                    lr=float(lr),
                    weight_decay=float(wd),
                    max_epochs=max_ep,
                    batch_size=bs,
                    patience=pat,
                    device=device,
                    use_plateau=plateau,
                    plateau_factor=pf,
                    plateau_patience=pp,
                    focal_gamma=focal,
                    cv_folds_req=cv_req,
                    base_seed=opt_seed + trial.number * 97,
                )

            sampler = optuna.samplers.TPESampler(seed=opt_seed)
            study = optuna.create_study(direction="maximize", sampler=sampler)

            def _optuna_cb(
                st: optuna.study.Study,
                tr: optuna.trial.FrozenTrial,
            ) -> None:
                if tr.state != optuna.trial.TrialState.COMPLETE:
                    return
                last_v = float(tr.value) if tr.value is not None else float("nan")
                try:
                    bv = float(st.best_value)
                    bt = st.best_trial.number + 1
                except ValueError:
                    bv = float("nan")
                    bt = 0
                rem = n_trials - (tr.number + 1)
                print(
                    f"\rOptuna ShouldSplitHead: trial {tr.number + 1}/{n_trials}, "
                    f"осталось {rem}, last bal_acc_cv={last_v:.4f}, "
                    f"best={bv:.4f} (trial #{bt})   ",
                    end="",
                    flush=True,
                )

            study.optimize(
                objective,
                n_trials=n_trials,
                n_jobs=n_opt_jobs,
                callbacks=[_optuna_cb],
                show_progress_bar=False,
            )
            print(flush=True)
            if study.best_trial is None:
                raise RuntimeError(
                    "ShouldSplitHead Optuna: нет успешных trials (проверьте данные и objective)."
                )
            bp = study.best_params
            win_pt = int(bp["pca_embed"])
            pn_final = None if win_pt == 0 else win_pt
            prep = _make_prep_pipeline(n_emb_dims=n_emb, pca_n_components=pn_final)
            prep.fit(X_train, y_train)
            Xt_train = prep.transform(X_train)
            Xt_val = prep.transform(X_val)
            in_dim = int(Xt_train.shape[1])
            self._prep_pipe = prep
            self._torch_in_dim = in_dim
            self._torch_hidden = int(bp["hidden"])
            self._torch_dropout = float(bp["dropout"])
            self._torch_lr = float(bp["lr"])
            self.best_C = float(bp["weight_decay"])
            self._torch_pca_embed = pn_final
            model, bacc_holdout = _train_torch_mlp(
                Xt_train,
                y_train,
                Xt_val,
                y_val,
                in_dim=in_dim,
                hidden=self._torch_hidden,
                dropout=self._torch_dropout,
                lr=self._torch_lr,
                weight_decay=self.best_C,
                max_epochs=max_ep,
                batch_size=bs,
                patience=pat,
                seed=int(CV_RANDOM_STATE),
                device=device,
                use_plateau_scheduler=plateau,
                plateau_factor=pf,
                plateau_patience=pp,
                focal_gamma=focal,
            )
            self._torch_model = model
            print(
                f"ShouldSplitHead (Optuna): best CV mean balanced acc.={study.best_value:.4f}; "
                f"финальное обучение на полном train, val balanced acc. (early stop)={bacc_holdout:.4f}; "
                f"pca_emb={self._torch_pca_embed}, H={self._torch_hidden}, "
                f"do={self._torch_dropout:.2f}, lr={self._torch_lr:g}, wd={self.best_C:g}"
            )
            return

        n_workers = _resolve_torch_wd_workers(-1)
        if device.type == "cuda" and n_workers > 1:
            n_workers = 1

        prep = _make_prep_pipeline(n_emb_dims=n_emb, pca_n_components=pca_n)
        prep.fit(X_train, y_train)
        Xt_train = prep.transform(X_train)
        Xt_val = prep.transform(X_val)
        in_dim = int(Xt_train.shape[1])
        self._torch_in_dim = in_dim
        self._torch_hidden = int(SHOULD_SPLIT_HEAD_TORCH_HIDDEN)
        self._torch_dropout = float(SHOULD_SPLIT_HEAD_TORCH_DROPOUT)
        self._torch_lr = float(SHOULD_SPLIT_HEAD_TORCH_LR)
        self._torch_pca_embed = None if pca_n is None else int(pca_n)

        grid = (
            tuple(float(w) for w in SHOULD_SPLIT_HEAD_TORCH_WEIGHT_DECAY_GRID)
            if SHOULD_SPLIT_HEAD_USE_C_GRID
            else (float(SHOULD_SPLIT_HEAD_TORCH_WEIGHT_DECAY),)
        )
        if not SHOULD_SPLIT_HEAD_USE_C_GRID:
            self.best_C = float(grid[0])
            print(
                f"ShouldSplitHead (PyTorch MLP): фиксированный weight_decay={self.best_C:.6g} "
                f"(USE_C_GRID=False), val balanced acc., plateau={plateau}, focal_γ={focal}, "
                f"workers={n_workers}, device={device}"
            )
        else:
            print(
                f"ShouldSplitHead (PyTorch MLP): сетка weight_decay (|grid|={len(grid)}), "
                f"val balanced acc., parallel={n_workers > 1 and len(grid) > 1}, device={device}"
            )

        def _one_wd(wd: float) -> tuple[float, float, dict[str, torch.Tensor]]:
            torch.set_num_threads(1)
            model, bacc = _train_torch_mlp(
                Xt_train,
                y_train,
                Xt_val,
                y_val,
                in_dim=in_dim,
                hidden=self._torch_hidden,
                dropout=self._torch_dropout,
                lr=self._torch_lr,
                weight_decay=float(wd),
                max_epochs=max_ep,
                batch_size=bs,
                patience=pat,
                seed=int(CV_RANDOM_STATE),
                device=device,
                use_plateau_scheduler=plateau,
                plateau_factor=pf,
                plateau_patience=pp,
                focal_gamma=focal,
            )
            st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return bacc, float(wd), st

        wd_jobs = list(grid)
        outs = _parallel_map_with_progress(
            _one_wd,
            wd_jobs,
            max_workers=min(n_workers, len(wd_jobs)) if len(wd_jobs) > 1 else 1,
            label="ShouldSplitHead torch weight_decay",
        )

        best_val_bacc, best_wd, best_st = max(outs, key=lambda t: t[0])
        self.best_C = best_wd
        self._prep_pipe = prep
        self._torch_model = _TorchRowMLP(in_dim, self._torch_hidden, self._torch_dropout)
        self._torch_model.load_state_dict(best_st)
        self._torch_model.eval()
        if SHOULD_SPLIT_HEAD_USE_C_GRID:
            print(
                f"ShouldSplitHead (PyTorch MLP): лучший weight_decay={self.best_C:.6g}, "
                f"лучший val balanced acc.={best_val_bacc:.4f}"
            )
        else:
            print(
                f"ShouldSplitHead (PyTorch MLP): val balanced acc. после обучения={best_val_bacc:.4f}"
            )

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
        """Как у sklearn: shape (n, 2), столбец 1 — P(shouldSplit)."""
        if self._torch_model is not None:
            if self._prep_pipe is None:
                raise RuntimeError("ShouldSplitHead: prep pipeline отсутствует.")
            Xt = self._prep_pipe.transform(X)
            with self._torch_predict_lock:
                self._torch_model.eval()
                with torch.no_grad():
                    t = torch.from_numpy(np.asarray(Xt, dtype=np.float32))
                    logit = self._torch_model(t)
                    p1 = torch.sigmoid(logit).numpy().reshape(-1)
            p1 = np.clip(p1, 1e-12, 1.0 - 1e-12)
            p0 = 1.0 - p1
            return np.column_stack([p0, p1])
        if self._pipe is not None:
            return self._pipe.predict_proba(X)
        raise RuntimeError("ShouldSplitHead не обучен. Запустите fit().")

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
        if self.use_torch_mlp or self._torch_model is not None:
            print(
                "ShouldSplitHead: PyTorch MLP — нет линейных коэффициентов по входным фичам "
                "в этом выводе."
            )
            return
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
        torch_sd = None
        if self._torch_model is not None:
            torch_sd = {k: v.cpu().clone() for k, v in self._torch_model.state_dict().items()}
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "pipeline": self._pipe,
                    "prep_pipeline": self._prep_pipe,
                    "torch_state_dict": torch_sd,
                    "torch_hparams": {
                        "in_dim": self._torch_in_dim,
                        "hidden": self._torch_hidden,
                        "dropout": self._torch_dropout,
                        "lr": self._torch_lr,
                        "pca_embed": self._torch_pca_embed,
                    }
                    if self._torch_model is not None
                    else None,
                    "threshold": self.threshold,
                    "best_C": self.best_C,
                    "use_torch_mlp": self._torch_model is not None,
                },
                f,
            )
        print(f"ShouldSplitHead сохранён: {path}")

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        self.threshold = float(obj.get("threshold", 0.5))
        self.best_C = float(obj.get("best_C", SHOULD_SPLIT_HEAD_LR_C))

        if obj.get("use_mlp", False):
            raise RuntimeError(
                "ShouldSplitHead: pickle со старым sklearn MLP больше не поддерживается — "
                "переобучите голову (USE_TORCH_MLP=True или LogReg)."
            )

        if obj.get("use_torch_mlp", False):
            if obj.get("torch_state_dict") is None:
                raise RuntimeError(
                    "ShouldSplitHead: в pickle указан use_torch_mlp, но нет torch_state_dict."
                )
            self.use_torch_mlp = True
            hp = obj.get("torch_hparams") or {}
            self._torch_in_dim = int(hp.get("in_dim", 0))
            self._torch_hidden = int(hp.get("hidden", SHOULD_SPLIT_HEAD_TORCH_HIDDEN))
            self._torch_dropout = float(hp.get("dropout", SHOULD_SPLIT_HEAD_TORCH_DROPOUT))
            self._torch_lr = float(hp.get("lr", SHOULD_SPLIT_HEAD_TORCH_LR))
            pca_e = hp.get("pca_embed", None)
            self._torch_pca_embed = None if pca_e is None else int(pca_e)
            self._prep_pipe = obj.get("prep_pipeline")
            self._torch_model = _TorchRowMLP(
                self._torch_in_dim,
                self._torch_hidden,
                self._torch_dropout,
            )
            self._torch_model.load_state_dict(obj["torch_state_dict"])
            self._torch_model.eval()
            self._pipe = None
            print(
                f"ShouldSplitHead загружен: {path} "
                f"(torch wd={self.best_C:.4g}, lr={self._torch_lr:g}, "
                f"point_thr={self.threshold:.4f}, PyTorch MLP)"
            )
            return

        self.use_torch_mlp = False
        if "pipeline" in obj:
            self._pipe = obj["pipeline"]
            self._prep_pipe = None
            self._torch_model = None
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
            self._prep_pipe = None
            self._torch_model = None
            clf = self._pipe.named_steps.get("clf")
            if clf is not None and clf.__class__.__name__ == "MLPClassifier":
                raise RuntimeError(
                    "ShouldSplitHead: в pipeline обнаружен sklearn MLPClassifier — "
                    "переобучите голову."
                )
            self.best_C = float(getattr(self._pipe.named_steps["clf"], "C", SHOULD_SPLIT_HEAD_LR_C))
            self.use_torch_mlp = False
        print(
            f"ShouldSplitHead загружен: {path} "
            f"(C={self.best_C:.4g}, point_thr={self.threshold:.4f}, LogReg)"
        )
