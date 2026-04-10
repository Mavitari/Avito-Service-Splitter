"""Split gate: ShouldSplitHead по объявлению + SplitClassifier по кандидатам."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.classification.should_split_head import ShouldSplitHead
    from src.classification.split_classifier import SplitClassifier

from src.config import SPLIT_GATE_HIGH_THRESHOLD, SPLIT_GATE_LOW_THRESHOLD


def resolve_split_mc_ids(
    *,
    description: str,
    candidates: list[int],
    source_mc_id: int,
    classifier: "SplitClassifier",
    should_split_head: "ShouldSplitHead",
    detected_mc_ids: list[int],
    gate_low: float | None = None,
    gate_high: float | None = None,
    pair_proba_threshold: float | None = None,
) -> list[int]:
    """
    candidates — детект \\ {source}, отсортированные внутри при необходимости.

    P(shouldSplit) от ShouldSplitHead; >= high — весь детект;
    <= low — []; иначе — SplitClassifier.predict по порогу (pair_proba_threshold
    или classifier.pos_threshold).

    gate_low / gate_high по умолчанию из SPLIT_GATE_* в config.
    """
    cand_sorted = sorted(candidates)
    if not cand_sorted:
        return []
    lo = float(SPLIT_GATE_LOW_THRESHOLD if gate_low is None else gate_low)
    hi = float(SPLIT_GATE_HIGH_THRESHOLD if gate_high is None else gate_high)
    if lo >= hi:
        raise ValueError(
            f"gate_low ({lo}) должно быть < gate_high ({hi})"
        )
    p_row = should_split_head.predict_proba_positive(
        description,
        len(candidates),
        n_detected_total=len(detected_mc_ids),
    )
    if p_row >= hi:
        return cand_sorted
    if p_row <= lo:
        return []
    return classifier.predict(
        description=description,
        candidates=candidates,
        source_mc_id=source_mc_id,
        pos_threshold=pair_proba_threshold,
    )
