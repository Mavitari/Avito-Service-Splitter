"""Как из кандидатов детектора получить итоговый список split_mc_ids."""

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from src.classification.split_classifier import SplitClassifier

from src.config import SPLIT_FALLBACK_MAX_CANDIDATES

SplitInferenceMode = Literal["classifier", "detector_only", "classifier_fallback_detector"]

_VALID_MODES = frozenset({"classifier", "detector_only", "classifier_fallback_detector"})


def resolve_split_mc_ids(
    mode: str,
    *,
    description: str,
    candidates: list[int],
    source_mc_id: int,
    classifier: "SplitClassifier",
) -> list[int]:
    """
    candidates — уже без source (детект \\ {source}).

    - classifier: только SplitClassifier.
    - detector_only: все кандидаты (максимум recall по множеству, выше риск FP).
    - classifier_fallback_detector: классификатор; если [] — детект целиком только если
      len(candidates) <= SPLIT_FALLBACK_MAX_CANDIDATES (или лимит None = без ограничения).
    """
    if mode not in _VALID_MODES:
        raise ValueError(
            f"Некорректный SPLIT_INFERENCE_MODE={mode!r}. Допустимо: {sorted(_VALID_MODES)}"
        )
    cand_sorted = sorted(candidates)
    if mode == "detector_only":
        return cand_sorted

    preds = classifier.predict(
        description=description,
        candidates=candidates,
        source_mc_id=source_mc_id,
    )
    if mode == "classifier":
        return preds
    if mode == "classifier_fallback_detector":
        if preds:
            return preds
        if not cand_sorted:
            return []
        lim = SPLIT_FALLBACK_MAX_CANDIDATES
        if lim is not None and len(cand_sorted) > lim:
            return []
        return cand_sorted
    raise ValueError(f"Неизвестный SPLIT_INFERENCE_MODE: {mode!r}")
