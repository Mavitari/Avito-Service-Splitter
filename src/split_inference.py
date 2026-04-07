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
) -> list[int]:
    """
    candidates — детект \\ {source}, отсортированные внутри при необходимости.

    P(shouldSplit) от ShouldSplitHead; >= SPLIT_GATE_HIGH — весь детект;
    <= SPLIT_GATE_LOW — []; иначе — SplitClassifier.predict по порогу pos_threshold.
    """
    cand_sorted = sorted(candidates)
    if not cand_sorted:
        return []
    lo, hi = SPLIT_GATE_LOW_THRESHOLD, SPLIT_GATE_HIGH_THRESHOLD
    if lo >= hi:
        raise ValueError(
            f"SPLIT_GATE_LOW_THRESHOLD ({lo}) должно быть < SPLIT_GATE_HIGH_THRESHOLD ({hi})"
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
    )
