"""Графики распределений вероятностей при обучении (как в data/rnc_pipeline.ipynb)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import SPLIT_GATE_HIGH_THRESHOLD, SPLIT_GATE_LOW_THRESHOLD

if TYPE_CHECKING:
    from src.classification.should_split_head import ShouldSplitHead
    from src.classification.split_classifier import SplitClassifier


def save_training_probability_plots(
    data_dir: Path,
    test_df: pd.DataFrame,
    test_detected: list[list[int]],
    should_split_head: ShouldSplitHead,
    classifier: SplitClassifier,
    *,
    gate_low: float | None = None,
    gate_high: float | None = None,
    pair_threshold: float | None = None,
) -> tuple[Path, Path]:
    """
    Сохраняет два PNG в data_dir:
    - распределение P(shouldSplit) головы по метке shouldSplit (строки с ≥1 кандидатом);
    - распределение max_cand P(split) классификатора по той же метке.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    glo = float(SPLIT_GATE_LOW_THRESHOLD if gate_low is None else gate_low)
    ghi = float(SPLIT_GATE_HIGH_THRESHOLD if gate_high is None else gate_high)
    thr = float(classifier.pos_threshold if pair_threshold is None else pair_threshold)

    # --- ShouldSplitHead: строки с хотя бы одним кандидатом (как в ноутбуке)
    rows_head: list[dict[str, object]] = []
    for i, (_, row) in enumerate(test_df.iterrows()):
        cands = [mc for mc in test_detected[i] if mc != row.sourceMcId]
        if not cands:
            continue
        rows_head.append(
            {
                "p_head": should_split_head.predict_proba_positive(
                    row.description,
                    len(cands),
                    n_detected_total=len(test_detected[i]),
                ),
                "shouldSplit": bool(row.shouldSplit),
            }
        )
    df_head = pd.DataFrame(rows_head)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, label, col in zip(
        axes,
        ["shouldSplit=False", "shouldSplit=True"],
        [False, True],
        strict=True,
    ):
        sub = df_head.loc[df_head["shouldSplit"] == col, "p_head"]
        ax.hist(sub, bins=30, alpha=0.85, color="#378ADD" if not col else "#E74C3C")
        ax.axvline(glo, color="green", ls="--", label=f"LOW={glo}")
        ax.axvline(ghi, color="purple", ls="--", label=f"HIGH={ghi}")
        ax.set_title(f"P(shouldSplit) head — {label}, n={len(sub)}")
        ax.set_xlabel("proba")
        ax.legend(fontsize=8)
    plt.tight_layout()
    path_head = data_dir / "train_proba_should_split_head.png"
    fig.savefig(path_head, dpi=120)
    plt.close(fig)

    # --- SplitClassifier: max P(split) по кандидатам
    max_pair_p: list[float] = []
    for i, (_, row) in enumerate(test_df.iterrows()):
        cands = [mc for mc in test_detected[i] if mc != row.sourceMcId]
        if not cands:
            max_pair_p.append(float("nan"))
            continue
        m = 0.0
        src = int(row.sourceMcId)
        for mc_id in cands:
            x = classifier._build_x(row.description, mc_id, src).reshape(1, -1)
            m = max(m, float(classifier.predict_proba(x)[0, 1]))
        max_pair_p.append(m)

    s_max = pd.Series(max_pair_p, name="max_pair_proba")
    s_should = test_df["shouldSplit"].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, label, col in zip(
        axes,
        ["shouldSplit=False", "shouldSplit=True"],
        [False, True],
        strict=True,
    ):
        mask = s_should == col
        sub = s_max[mask].dropna()
        ax.hist(sub, bins=30, alpha=0.85, color="#378ADD" if not col else "#E74C3C")
        ax.axvline(thr, color="black", ls=":", label=f"pos_threshold={thr:.3f}")
        ax.set_title(f"max_cand P(split) — {label}, n={len(sub)}")
        ax.set_xlabel("proba")
        ax.legend(fontsize=8)
    plt.tight_layout()
    path_pair = data_dir / "train_proba_split_classifier_max_pair.png"
    fig.savefig(path_pair, dpi=120)
    plt.close(fig)

    print(f"Графики сохранены: {path_head}")
    print(f"Графики сохранены: {path_pair}")
    return path_head, path_pair
