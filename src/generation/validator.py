from dataclasses import dataclass

from src.classification.split_classifier import SplitClassifier
from src.data.schemas_data import Draft, McCategory
from src.detection.keyword_detector import KeywordDetector


@dataclass
class ValidationResult:
    mc_id: int
    mc_title: str
    target_detected: bool
    is_atomic: bool
    leaked_mc_ids: list[int]


class AtomicityValidator:
    """Проверяет, что сгенерированное описание атомарно —
    содержит контент только своей категории."""

    def __init__(
        self,
        detector: KeywordDetector,
        classifier: SplitClassifier,
        mc_dict: dict[int, McCategory],
    ) -> None:
        self.detector = detector
        self.classifier = classifier
        self.mc_dict = mc_dict

    def validate(self, draft: Draft) -> ValidationResult:
        detected_ids = self.detector.detect(draft.text)
        target_detected = draft.mc_id in detected_ids

        other_ids = [mc for mc in detected_ids if mc != draft.mc_id]

        leaked = []
        if other_ids:
            pred_split = self.classifier.predict(
                description=draft.text,
                candidates=other_ids,
                source_mc_id=draft.mc_id,
            )
            leaked = pred_split

        return ValidationResult(
            mc_id=draft.mc_id,
            mc_title=draft.mc_title,
            target_detected=target_detected,
            is_atomic=len(leaked) == 0,
            leaked_mc_ids=leaked,
        )

    def validate_all(self, drafts: list[Draft]) -> list[ValidationResult]:
        return [self.validate(d) for d in drafts]
