from __future__ import annotations

import pickle
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.classification.embedder import Embedder
from src.classification.features import CTX_COLS, extract_ctx
from src.config import (
    CV_RANDOM_STATE,
    SPLIT_CLASSIFIER_CALIBRATE_TEMPERATURE,
    SPLIT_CLASSIFIER_EMBED_ONLY,
    SPLIT_CLASSIFIER_SELECT_WD_BY_PIPELINE_VAL,
    SPLIT_CLASSIFIER_TORCH_BATCH_SIZE,
    SPLIT_CLASSIFIER_TORCH_DROPOUT,
    SPLIT_CLASSIFIER_TORCH_EPOCHS,
    SPLIT_CLASSIFIER_TORCH_FOCAL_GAMMA,
    SPLIT_CLASSIFIER_TORCH_HIDDEN,
    SPLIT_CLASSIFIER_TORCH_HPO_DROPOUT_GRID,
    SPLIT_CLASSIFIER_TORCH_HPO_FOCAL_GRID,
    SPLIT_CLASSIFIER_TORCH_HPO_HIDDEN_GRID,
    SPLIT_CLASSIFIER_TORCH_HPO_LR_GRID,
    SPLIT_CLASSIFIER_TORCH_HPO_PCA_GRID,
    SPLIT_CLASSIFIER_TORCH_HPO_SAMPLER_R_HIGH,
    SPLIT_CLASSIFIER_TORCH_HPO_SAMPLER_R_LOW,
    SPLIT_CLASSIFIER_TORCH_LR,
    SPLIT_CLASSIFIER_TORCH_OPTUNA_CV_FOLDS,
    SPLIT_CLASSIFIER_TORCH_OPTUNA_N_JOBS,
    SPLIT_CLASSIFIER_TORCH_OPTUNA_SEED,
    SPLIT_CLASSIFIER_TORCH_OPTUNA_TRIALS,
    SPLIT_CLASSIFIER_TORCH_OPTUNA_WD_HIGH,
    SPLIT_CLASSIFIER_TORCH_OPTUNA_WD_LOW,
    SPLIT_CLASSIFIER_TORCH_PATIENCE,
    SPLIT_CLASSIFIER_TORCH_PLATEAU_FACTOR,
    SPLIT_CLASSIFIER_TORCH_PLATEAU_PATIENCE,
    SPLIT_CLASSIFIER_TORCH_PLATEAU_SCHEDULER,
    SPLIT_CLASSIFIER_TORCH_SAMPLER_R,
    SPLIT_CLASSIFIER_TORCH_WEIGHT_DECAY,
    SPLIT_CLASSIFIER_TORCH_WEIGHT_DECAY_GRID,
    SPLIT_CLASSIFIER_FIT_PROBA_THRESHOLD,
    SPLIT_CLASSIFIER_FINAL_REFIT_ON_TRAINVAL,
    SPLIT_CLASSIFIER_LABEL_SMOOTHING,
    SPLIT_CLASSIFIER_USE_WD_GRID,
    SPLIT_EMBED_PCA_N_COMPONENTS,
    SPLIT_GATE_HIGH_THRESHOLD,
    SPLIT_GATE_LOW_THRESHOLD,
    SPLIT_PROBA_THRESHOLD,
)
from src.data.schemas_data import McCategory
from src.training.metrics import evaluate_pipeline
from src.split_inference import resolve_split_mc_ids

if TYPE_CHECKING:
    from src.classification.should_split_head import ShouldSplitHead

_SPLIT_CLF_PICKLE_VERSION = 3


def _sigmoid_stable_np(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


class _EmbedPCABlock(BaseEstimator, TransformerMixin):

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


class _TorchPairMLP(nn.Module):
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


def _torch_train_loss(
    logit: torch.Tensor,
    y: torch.Tensor,
    *,
    pos_w: float,
    focal_gamma: float,
    device: torch.device,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    yf = y.float()
    ls = float(label_smoothing)
    if ls > 0:
        yf = yf * (1.0 - ls) + 0.5 * ls
    pw = torch.tensor([float(pos_w)], device=device, dtype=torch.float32)
    bce = F.binary_cross_entropy_with_logits(logit, yf, reduction="none", pos_weight=pw)
    if focal_gamma <= 0:
        return bce.mean()
    prob = torch.sigmoid(logit)
    pt = torch.where(yf > 0.5, prob, 1.0 - prob)
    mod = (1.0 - pt).clamp(min=1e-6).pow(float(focal_gamma))
    return (bce * mod).mean()


def _pair_val_f1(y_true: np.ndarray, proba_pos: np.ndarray, thr: float) -> float:
    y = np.asarray(y_true).astype(int)
    if y.size == 0 or int(y.min()) == int(y.max()):
        return 0.0
    pred = (np.asarray(proba_pos, dtype=np.float64) >= float(thr)).astype(int)
    return float(f1_score(y, pred, pos_label=1, zero_division=0))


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
    val_f1_threshold: float,
    use_plateau_scheduler: bool = False,
    plateau_factor: float = 0.5,
    plateau_patience: int = 8,
    focal_gamma: float = 0.0,
    sampler_r: float | None = None,
    label_smoothing: float = 0.0,
) -> tuple[_TorchPairMLP, float]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if int(Xt_train.shape[1]) != int(in_dim):
        raise ValueError(f"in_dim={in_dim} != Xt_train.shape[1]={Xt_train.shape[1]}")

    model = _TorchPairMLP(in_dim, hidden, dropout).to(device)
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
        r_eff = (
            float(sampler_r)
            if sampler_r is not None
            else float(SPLIT_CLASSIFIER_TORCH_SAMPLER_R)
        )
        sample_w[y_b] = r_eff / n_pos
        sample_w[~y_b] = (1.0 - r_eff) / n_neg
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

    best_f1 = -1.0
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
                logit,
                yb,
                pos_w=pos_w,
                focal_gamma=focal_gamma,
                device=device,
                label_smoothing=label_smoothing,
            )
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(np.asarray(Xt_val, dtype=np.float32)).to(device)
            logit_v = model(xv)
            pv = torch.sigmoid(logit_v).cpu().numpy()
        vf1 = _pair_val_f1(y_val, pv, val_f1_threshold)
        if sched is not None:
            sched.step(vf1)
        if vf1 > best_f1:
            best_f1 = vf1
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
    return model, best_f1


def _pair_stratified_cv_folds(y: np.ndarray, requested: int) -> int:
    yb = np.asarray(y).astype(int)
    n_pos = int(np.sum(yb))
    n_neg = int(len(yb) - n_pos)
    m = min(n_pos, n_neg)
    if m < 2:
        return 0
    return max(2, min(int(requested), m))


def _mean_cv_pair_f1_torch_params(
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
    sampler_r: float,
    val_f1_threshold: float,
    cv_folds_req: int,
    base_seed: int,
) -> float:
    torch.set_num_threads(1)
    pn = None if int(pca_tag) == 0 else int(pca_tag)
    y_int = np.asarray(y_train).astype(int)
    k = _pair_stratified_cv_folds(y_int, cv_folds_req)
    n_pos = int(np.sum(y_int))
    if n_pos == 0 or n_pos == len(y_int):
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
        _, vf1 = _train_torch_mlp(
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
            val_f1_threshold=float(val_f1_threshold),
            use_plateau_scheduler=bool(use_plateau),
            plateau_factor=float(plateau_factor),
            plateau_patience=int(plateau_patience),
            focal_gamma=float(focal_gamma),
            sampler_r=float(sampler_r),
            label_smoothing=float(SPLIT_CLASSIFIER_LABEL_SMOOTHING),
        )
        return float(vf1)

    if k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=CV_RANDOM_STATE)
        scores: list[float] = []
        for fold_idx, (tr_i, va_i) in enumerate(skf.split(np.zeros(len(y_int)), y_int)):
            scores.append(
                _one_fold(
                    X_train[tr_i],
                    X_train[va_i],
                    y_int[tr_i],
                    y_int[va_i],
                    int(base_seed) + fold_idx * 17,
                )
            )
        return float(np.mean(scores))

    X_tr, X_va, y_tr, y_va = train_test_split(
        X_train,
        y_int,
        test_size=0.2,
        stratify=y_int,
        random_state=CV_RANDOM_STATE,
    )
    return _one_fold(X_tr, X_va, y_tr, y_va, int(base_seed))


class SplitClassifier:
    def __init__(self, mc_dict: dict[int, McCategory], embedder: Embedder) -> None:
        self.mc_dict = mc_dict
        self.embedder = embedder
        self.all_mcs = sorted(mc_dict.keys())
        self.mc_idx = {mc: i for i, mc in enumerate(self.all_mcs)}
        self.pos_threshold: float = SPLIT_PROBA_THRESHOLD
        self._prep_pipe: Pipeline | None = None
        self._torch_model: _TorchPairMLP | None = None
        self._torch_in_dim: int = 0
        self._torch_hidden: int = int(SPLIT_CLASSIFIER_TORCH_HIDDEN)
        self._torch_dropout: float = float(SPLIT_CLASSIFIER_TORCH_DROPOUT)
        self._torch_lr: float = float(SPLIT_CLASSIFIER_TORCH_LR)
        self.torch_weight_decay: float = float(SPLIT_CLASSIFIER_TORCH_WEIGHT_DECAY)
        self._torch_focal_gamma: float = float(SPLIT_CLASSIFIER_TORCH_FOCAL_GAMMA)
        self._torch_sampler_r: float = float(SPLIT_CLASSIFIER_TORCH_SAMPLER_R)
        self._torch_pca_embed: int | None = None
        self._predict_lock = threading.Lock()
        self._pair_logit_temperature: float = 1.0

    @property
    def is_fitted(self) -> bool:
        return self._prep_pipe is not None and self._torch_model is not None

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

    def _predict_logits_raw(self, X: np.ndarray) -> np.ndarray:
        if self._prep_pipe is None or self._torch_model is None:
            raise RuntimeError("Классификатор не обучен. Запустите fit() или load().")
        Xt = self._prep_pipe.transform(np.asarray(X, dtype=np.float64))
        with self._predict_lock:
            self._torch_model.eval()
            with torch.no_grad():
                t = torch.from_numpy(np.asarray(Xt, dtype=np.float32))
                logit = self._torch_model(t)
        return np.asarray(logit.numpy().reshape(-1), dtype=np.float64)

    def _maybe_calibrate_pair_temperature(self, X_val: np.ndarray, y_val: np.ndarray) -> None:
        self._pair_logit_temperature = 1.0
        if not SPLIT_CLASSIFIER_CALIBRATE_TEMPERATURE:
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
            p = _sigmoid_stable_np(z)
            p = np.clip(p, 1e-9, 1.0 - 1e-9)
            yf = y.astype(np.float64)
            nll = -np.mean(yf * np.log(p) + (1.0 - yf) * np.log(1.0 - p))
            if nll < best_nll:
                best_nll, best_t = float(nll), float(t)
        self._pair_logit_temperature = best_t
        print(
            f"SplitClassifier: temperature scaling на val-парах, T={best_t:.4f} "
            f"(мин. NLL={best_nll:.4f})"
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logit_np = self._predict_logits_raw(X)
        t = float(self._pair_logit_temperature)
        scaled = logit_np / t if t > 1e-12 else logit_np
        p1 = _sigmoid_stable_np(scaled)
        p1 = np.clip(p1, 1e-12, 1.0 - 1e-12)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def _pipeline_preds_with_threshold(
        self,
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
                if self.predict_proba(x)[0, 1] >= thr:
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
        pipeline_val_head: ShouldSplitHead | None = None,
    ) -> None:
        X_full = np.vstack([X_train, X_val])
        y_full = np.concatenate([y_train, y_val])

        n_emb = self.embedder.dim
        pca_n_cfg = (
            SPLIT_EMBED_PCA_N_COMPONENTS
            if SPLIT_EMBED_PCA_N_COMPONENTS is not None
            and SPLIT_EMBED_PCA_N_COMPONENTS > 0
            else None
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        plateau = bool(SPLIT_CLASSIFIER_TORCH_PLATEAU_SCHEDULER)
        pf = float(SPLIT_CLASSIFIER_TORCH_PLATEAU_FACTOR)
        pp = int(SPLIT_CLASSIFIER_TORCH_PLATEAU_PATIENCE)
        max_ep = int(SPLIT_CLASSIFIER_TORCH_EPOCHS)
        bs = int(SPLIT_CLASSIFIER_TORCH_BATCH_SIZE)
        pat = int(SPLIT_CLASSIFIER_TORCH_PATIENCE)
        thr_sel = float(
            SPLIT_PROBA_THRESHOLD
            if SPLIT_CLASSIFIER_FIT_PROBA_THRESHOLD is None
            else SPLIT_CLASSIFIER_FIT_PROBA_THRESHOLD
        )
        skip_final_refit = not bool(SPLIT_CLASSIFIER_FINAL_REFIT_ON_TRAINVAL)
        held_prep: Pipeline | None = None
        held_state: dict[str, torch.Tensor] | None = None
        held_in_dim = 0
        label_smooth = float(SPLIT_CLASSIFIER_LABEL_SMOOTHING)

        self._torch_focal_gamma = float(SPLIT_CLASSIFIER_TORCH_FOCAL_GAMMA)
        self._torch_sampler_r = float(SPLIT_CLASSIFIER_TORCH_SAMPLER_R)

        n_trials = int(SPLIT_CLASSIFIER_TORCH_OPTUNA_TRIALS)
        pn_final: int | None

        if n_trials > 0:
            optuna.logging.set_verbosity(optuna.logging.INFO)
            pca_choices = [int(x) for x in SPLIT_CLASSIFIER_TORCH_HPO_PCA_GRID]
            h_choices = [int(x) for x in SPLIT_CLASSIFIER_TORCH_HPO_HIDDEN_GRID]
            d_choices = [float(x) for x in SPLIT_CLASSIFIER_TORCH_HPO_DROPOUT_GRID]
            lr_choices = [float(x) for x in SPLIT_CLASSIFIER_TORCH_HPO_LR_GRID]
            focal_choices = [float(x) for x in SPLIT_CLASSIFIER_TORCH_HPO_FOCAL_GRID]
            cv_req = int(SPLIT_CLASSIFIER_TORCH_OPTUNA_CV_FOLDS)
            opt_seed = int(SPLIT_CLASSIFIER_TORCH_OPTUNA_SEED)
            n_opt_jobs = max(1, int(SPLIT_CLASSIFIER_TORCH_OPTUNA_N_JOBS))
            if device.type == "cuda" and n_opt_jobs > 1:
                print(
                    "SplitClassifier: CUDA — OPTUNA_N_JOBS сброшен до 1.",
                    flush=True,
                )
                n_opt_jobs = 1
            k_eff = _pair_stratified_cv_folds(np.asarray(y_train).astype(int), cv_req)
            print(
                f"SplitClassifier (PyTorch): Optuna TPE, trials={n_trials}, "
                f"CV mean F1@thr={thr_sel:g} на train-парах "
                f"(folds={k_eff if k_eff >= 2 else 'strat. holdout 80/20'}), "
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
                    float(SPLIT_CLASSIFIER_TORCH_OPTUNA_WD_LOW),
                    float(SPLIT_CLASSIFIER_TORCH_OPTUNA_WD_HIGH),
                    log=True,
                )
                focal_t = trial.suggest_categorical("focal_gamma", focal_choices)
                sampler_r_t = trial.suggest_float(
                    "sampler_r",
                    float(SPLIT_CLASSIFIER_TORCH_HPO_SAMPLER_R_LOW),
                    float(SPLIT_CLASSIFIER_TORCH_HPO_SAMPLER_R_HIGH),
                )
                return _mean_cv_pair_f1_torch_params(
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
                    focal_gamma=float(focal_t),
                    sampler_r=float(sampler_r_t),
                    val_f1_threshold=thr_sel,
                    cv_folds_req=cv_req,
                    base_seed=opt_seed + trial.number * 97,
                )

            o_sampler = optuna.samplers.TPESampler(seed=opt_seed)
            study = optuna.create_study(direction="maximize", sampler=o_sampler)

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
                    f"\rOptuna SplitClassifier: trial {tr.number + 1}/{n_trials}, "
                    f"осталось {rem}, last F1_cv={last_v:.4f}, "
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
                    "SplitClassifier Optuna: нет успешных trials (проверьте данные и objective)."
                )
            bp = study.best_params
            self._torch_hidden = int(bp["hidden"])
            self._torch_dropout = float(bp["dropout"])
            self._torch_lr = float(bp["lr"])
            self.torch_weight_decay = float(bp["weight_decay"])
            self._torch_focal_gamma = float(bp["focal_gamma"])
            self._torch_sampler_r = float(bp["sampler_r"])
            win_pt = int(bp["pca_embed"])
            self._torch_pca_embed = None if win_pt == 0 else win_pt
            pn_final = self._torch_pca_embed
            print(
                f"SplitClassifier (Optuna): best CV mean F1@thr={study.best_value:.4f}; "
                f"pca_emb={self._torch_pca_embed}, H={self._torch_hidden}, "
                f"do={self._torch_dropout:.2f}, lr={self._torch_lr:g}, wd={self.torch_weight_decay:g}, "
                f"focal_γ={self._torch_focal_gamma:g}, sampler_r={self._torch_sampler_r:.4f}",
                flush=True,
            )
            if skip_final_refit:
                held_prep = _make_prep_pipeline(n_emb_dims=n_emb, pca_n_components=pn_final)
                held_prep.fit(X_train, y_train)
                Xt_tr = held_prep.transform(X_train)
                Xt_va = held_prep.transform(X_val)
                held_in_dim = int(Xt_tr.shape[1])
                m_fin, v_f1_fin = _train_torch_mlp(
                    Xt_tr,
                    y_train,
                    Xt_va,
                    y_val,
                    in_dim=held_in_dim,
                    hidden=self._torch_hidden,
                    dropout=self._torch_dropout,
                    lr=self._torch_lr,
                    weight_decay=self.torch_weight_decay,
                    max_epochs=max_ep,
                    batch_size=bs,
                    patience=pat,
                    seed=int(CV_RANDOM_STATE),
                    device=device,
                    val_f1_threshold=thr_sel,
                    use_plateau_scheduler=plateau,
                    plateau_factor=pf,
                    plateau_patience=pp,
                    focal_gamma=self._torch_focal_gamma,
                    sampler_r=self._torch_sampler_r,
                    label_smoothing=label_smooth,
                )
                held_state = {
                    k: v.detach().cpu().clone() for k, v in m_fin.state_dict().items()
                }
                print(
                    f"SplitClassifier (Optuna): без refit train+val — финал по val, "
                    f"F1@thr={v_f1_fin:.4f}",
                    flush=True,
                )
        else:
            pn_final = pca_n_cfg
            self._torch_pca_embed = None if pca_n_cfg is None else int(pca_n_cfg)

            prep_tune = _make_prep_pipeline(n_emb_dims=n_emb, pca_n_components=pn_final)
            prep_tune.fit(X_train, y_train)
            Xt_train = prep_tune.transform(X_train)
            Xt_val = prep_tune.transform(X_val)
            in_dim = int(Xt_train.shape[1])

            grid = (
                tuple(float(w) for w in SPLIT_CLASSIFIER_TORCH_WEIGHT_DECAY_GRID)
                if SPLIT_CLASSIFIER_USE_WD_GRID
                else (float(SPLIT_CLASSIFIER_TORCH_WEIGHT_DECAY),)
            )
            if not SPLIT_CLASSIFIER_USE_WD_GRID:
                self.torch_weight_decay = float(grid[0])
                print(
                    f"SplitClassifier (PyTorch MLP): фиксированный weight_decay={self.torch_weight_decay:.6g}, "
                    f"val F1@thr={thr_sel:.4g}, focal_γ={self._torch_focal_gamma}, device={device}"
                )
            else:
                print(
                    f"SplitClassifier (PyTorch MLP): сетка weight_decay (|grid|={len(grid)}), "
                    f"val F1@thr={thr_sel:.4g}, focal_γ={self._torch_focal_gamma}, device={device}"
                )

            use_pipe_sel = (
                bool(SPLIT_CLASSIFIER_SELECT_WD_BY_PIPELINE_VAL)
                and SPLIT_CLASSIFIER_USE_WD_GRID
                and val_df is not None
                and val_detected is not None
                and pipeline_val_head is not None
            )
            best_wd = float(grid[0])
            best_sel_score = -1.0
            best_pair_vf1_for_sel = -1.0

            for wd in grid:
                model, vf1 = _train_torch_mlp(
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
                    val_f1_threshold=thr_sel,
                    use_plateau_scheduler=plateau,
                    plateau_factor=pf,
                    plateau_patience=pp,
                    focal_gamma=self._torch_focal_gamma,
                    sampler_r=self._torch_sampler_r,
                    label_smoothing=label_smooth,
                )
                if use_pipe_sel:
                    self._prep_pipe = prep_tune
                    self._torch_model = model
                    self._torch_in_dim = in_dim
                    self._pair_logit_temperature = 1.0
                    preds: list[list[int]] = []
                    glo = float(SPLIT_GATE_LOW_THRESHOLD)
                    ghi = float(SPLIT_GATE_HIGH_THRESHOLD)
                    pt = float(SPLIT_PROBA_THRESHOLD)
                    for i, (_, row) in enumerate(val_df.iterrows()):
                        det = val_detected[i]
                        cands = [mc for mc in det if mc != row.sourceMcId]
                        preds.append(
                            resolve_split_mc_ids(
                                description=row.description,
                                candidates=cands,
                                source_mc_id=row.sourceMcId,
                                classifier=self,
                                should_split_head=pipeline_val_head,
                                detected_mc_ids=det,
                                gate_low=glo,
                                gate_high=ghi,
                                pair_proba_threshold=pt,
                            )
                        )
                    sel = float(
                        evaluate_pipeline(val_df, preds, name="wd_sel")["split_f1"]
                    )
                else:
                    sel = float(vf1)

                if sel > best_sel_score or held_state is None:
                    best_sel_score = sel
                    best_pair_vf1_for_sel = float(vf1)
                    best_wd = float(wd)
                    held_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }

            self.torch_weight_decay = best_wd
            if SPLIT_CLASSIFIER_USE_WD_GRID:
                if use_pipe_sel:
                    print(
                        f"SplitClassifier (PyTorch MLP): лучший weight_decay={self.torch_weight_decay:.6g}, "
                        f"критерий=val pipeline split_f1={best_sel_score:.4f}, "
                        f"pair val F1@fit_thr={best_pair_vf1_for_sel:.4f}",
                        flush=True,
                    )
                else:
                    print(
                        f"SplitClassifier (PyTorch MLP): лучший weight_decay={self.torch_weight_decay:.6g}, "
                        f"лучший val F1@thr (early stop)={best_sel_score:.4f}"
                    )
            if skip_final_refit:
                held_prep = prep_tune
                held_in_dim = in_dim

        if not skip_final_refit:
            prep_final = _make_prep_pipeline(n_emb_dims=n_emb, pca_n_components=pn_final)
            prep_final.fit(X_full, y_full)
            Xt_full = prep_final.transform(X_full)
            self._torch_in_dim = int(Xt_full.shape[1])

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
                    Xt_full,
                    y_full,
                    test_size=0.1,
                    random_state=CV_RANDOM_STATE,
                )

            final_model, final_vf1 = _train_torch_mlp(
                X_trf,
                y_trf,
                X_vaf,
                y_vaf,
                in_dim=int(Xt_full.shape[1]),
                hidden=self._torch_hidden,
                dropout=self._torch_dropout,
                lr=self._torch_lr,
                weight_decay=self.torch_weight_decay,
                max_epochs=max_ep,
                batch_size=bs,
                patience=pat,
                seed=int(CV_RANDOM_STATE) + 1,
                device=device,
                val_f1_threshold=thr_sel,
                use_plateau_scheduler=plateau,
                plateau_factor=pf,
                plateau_patience=pp,
                focal_gamma=self._torch_focal_gamma,
                sampler_r=self._torch_sampler_r,
                label_smoothing=label_smooth,
            )
            self._prep_pipe = prep_final
            self._torch_model = final_model
            if pn_final is not None and "emb_pca" in prep_final.named_steps:
                ep = prep_final.named_steps["emb_pca"]
                print(
                    f"PCA на эмбеддинге: {n_emb} -> {ep.pca_.n_components_} компонент "
                    f"(запрошено до {pn_final})"
                )
            print(
                f"SplitClassifier: финальное обучение на train+val, "
                f"внутренний hold-out F1@thr={final_vf1:.4f}"
            )
        else:
            if held_prep is None or held_state is None:
                raise RuntimeError(
                    "SplitClassifier: FINAL_REFIT_ON_TRAINVAL=False, но нет held_prep/held_state."
                )
            self._prep_pipe = held_prep
            self._torch_in_dim = int(held_in_dim)
            self._torch_model = _TorchPairMLP(
                self._torch_in_dim,
                self._torch_hidden,
                self._torch_dropout,
            )
            self._torch_model.load_state_dict(held_state)
            self._torch_model.eval()
            self._torch_model.cpu()
            if pn_final is not None and "emb_pca" in self._prep_pipe.named_steps:
                ep = self._prep_pipe.named_steps["emb_pca"]
                print(
                    f"PCA на эмбеддинге: {n_emb} -> {ep.pca_.n_components_} компонент "
                    f"(запрошено до {pn_final})"
                )
            print(
                "SplitClassifier: без финального refit на train+val — prep только train, "
                "веса по лучшему val F1@fit_thr."
            )

        self.pos_threshold = SPLIT_PROBA_THRESHOLD
        self._maybe_calibrate_pair_temperature(X_val, y_val)

        if val_df is not None and val_detected is not None:
            val_pipe_preds = self._pipeline_preds_with_threshold(
                val_df, val_detected, self.pos_threshold
            )
            pm = evaluate_pipeline(val_df, val_pipe_preds, name="val_holdout")
            print(
                f"Val (hold-out строки, thr={self.pos_threshold}): "
                f"pipeline split_f1={pm['split_f1']:.4f} "
                f"shouldSplit_acc={pm['shouldSplit_accuracy']:.4f}"
            )
        val_proba = self.predict_proba(X_val)[:, 1]
        val_preds = (val_proba >= self.pos_threshold).astype(int)
        f1 = f1_score(y_val, val_preds, zero_division=0)
        prec = precision_score(y_val, val_preds, zero_division=0)
        rec = recall_score(y_val, val_preds, zero_division=0)
        print(
            f"Val (исходная val-выборка пар, thr={self.pos_threshold}): "
            f"f1={f1:.4f}  prec={prec:.4f}  rec={rec:.4f}"
        )

    def print_ctx_and_embed_importance(self) -> None:
        if not self.is_fitted:
            return
        print(
            "SplitClassifier: PyTorch MLP — нет линейных коэффициентов по входным фичам "
            "в этом выводе."
        )

    def max_split_proba(
        self,
        description: str,
        candidates: list[int],
        source_mc_id: int,
    ) -> float:
        """Максимум P(split) по кандидатам; при пустых кандидатах 0.0."""
        if not self.is_fitted:
            raise RuntimeError("Классификатор не обучен. Запустите fit() или load().")
        if not candidates:
            return 0.0
        m = 0.0
        for mc_id in candidates:
            x = self._build_x(description, mc_id, source_mc_id).reshape(1, -1)
            p = float(self.predict_proba(x)[0, 1])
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
        pos_threshold: float | None = None,
    ) -> list[int]:
        if not self.is_fitted:
            raise RuntimeError("Классификатор не обучен. Запустите fit() или load().")
        thr = float(self.pos_threshold if pos_threshold is None else pos_threshold)
        result = []
        for mc_id in candidates:
            x = self._build_x(description, mc_id, source_mc_id).reshape(1, -1)
            if self.predict_proba(x)[0, 1] >= thr:
                result.append(mc_id)
        return sorted(result)

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Нечего сохранять: классификатор не обучен.")
        payload = {
            "version": _SPLIT_CLF_PICKLE_VERSION,
            "prep_pipeline": self._prep_pipe,
            "torch_state": self._torch_model.state_dict() if self._torch_model else None,
            "torch_hparams": {
                "in_dim": self._torch_in_dim,
                "hidden": self._torch_hidden,
                "dropout": self._torch_dropout,
                "lr": self._torch_lr,
                "weight_decay": self.torch_weight_decay,
                "focal_gamma": self._torch_focal_gamma,
                "sampler_r": self._torch_sampler_r,
            },
            "pos_threshold": self.pos_threshold,
            "pair_logit_temperature": self._pair_logit_temperature,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Модель сохранена: {path}")

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, dict):
            raise RuntimeError(
                "Устаревший формат split_classifier.pkl — переобучите SplitClassifier."
            )
        ver = int(obj.get("version", 0))
        if ver in (2, _SPLIT_CLF_PICKLE_VERSION):
            hp = obj["torch_hparams"]
            self._prep_pipe = obj["prep_pipeline"]
            self._torch_in_dim = int(hp["in_dim"])
            self._torch_hidden = int(hp["hidden"])
            self._torch_dropout = float(hp["dropout"])
            self._torch_lr = float(hp["lr"])
            self.torch_weight_decay = float(hp["weight_decay"])
            self._torch_focal_gamma = float(
                hp.get("focal_gamma", SPLIT_CLASSIFIER_TORCH_FOCAL_GAMMA)
            )
            self._torch_sampler_r = float(
                hp.get("sampler_r", SPLIT_CLASSIFIER_TORCH_SAMPLER_R)
            )
            self.pos_threshold = float(obj.get("pos_threshold", SPLIT_PROBA_THRESHOLD))
            self._pair_logit_temperature = float(obj.get("pair_logit_temperature", 1.0))
            self._torch_model = _TorchPairMLP(
                self._torch_in_dim,
                self._torch_hidden,
                self._torch_dropout,
            )
            st = obj.get("torch_state")
            if st is not None:
                self._torch_model.load_state_dict(st)
            self._torch_model.eval()
            print(f"Модель загружена: {path} (thr={self.pos_threshold})")
            return
        if "pipeline" in obj:
            pipe = obj["pipeline"]
            clf_step = pipe.named_steps.get("clf") if hasattr(pipe, "named_steps") else None
            if isinstance(clf_step, LogisticRegression):
                raise RuntimeError(
                    "Артефакт SplitClassifier в формате LogReg — переобучите и сохраните заново "
                    "(PyTorch MLP)."
                )
            raise RuntimeError("Неизвестный формат split_classifier.pkl — переобучите модель.")
        raise RuntimeError("Неизвестный формат split_classifier.pkl — переобучите модель.")
