from typing import TYPE_CHECKING

from src.classification.split_classifier import SplitClassifier

if TYPE_CHECKING:
    from src.classification.should_split_head import ShouldSplitHead
from src.data.schemas_data import Item, McCategory, PipelineResult
from src.detection.keyword_detector import KeywordDetector
from src.split_inference import resolve_split_mc_ids
from src.generation.draft_generator import DraftGenerator
from src.generation.validator import AtomicityValidator


class RncPipeline:
    def __init__(
        self,
        mc_dict: dict[int, McCategory],
        detector: KeywordDetector,
        classifier: SplitClassifier,
        should_split_head: "ShouldSplitHead",
        generator: DraftGenerator | None = None,
        log_validation: bool = True,
    ) -> None:
        self.mc_dict = mc_dict
        self.detector = detector
        self.classifier = classifier
        self.should_split_head = should_split_head
        self.generator = generator
        self.log_validation = log_validation
        self.validator = AtomicityValidator(detector, classifier, mc_dict)

    def predict(self, item: Item) -> PipelineResult:
        detected_mc_ids = self.detector.detect(item.description)

        candidates = [mc for mc in detected_mc_ids if mc != item.mc_id]
        split_mc_ids = resolve_split_mc_ids(
            description=item.description,
            candidates=candidates,
            source_mc_id=item.mc_id,
            classifier=self.classifier,
            should_split_head=self.should_split_head,
            detected_mc_ids=detected_mc_ids,
        )

        should_split = len(split_mc_ids) > 0

        drafts = []
        if should_split and self.generator is not None:
            drafts = self.generator.generate_all(
                description=item.description,
                split_mc_ids=split_mc_ids,
                mc_dict=self.mc_dict,
            )
            if self.log_validation:
                self._log_validation(item, drafts)

        return PipelineResult(
            item_id=item.item_id,
            detected_mc_ids=detected_mc_ids,
            should_split=should_split,
            split_mc_ids=split_mc_ids,
            drafts=drafts,
        )

    def _log_validation(self, item: Item, drafts: list) -> None:
        results = self.validator.validate_all(drafts)
        passed = sum(1 for r in results if r.target_detected and r.is_atomic)

        print(f"\n[Валидация] itemId={item.item_id}: {passed}/{len(results)} атомарны")
        for r in results:
            status = "OK" if (r.target_detected and r.is_atomic) else "FAIL"
            print(f"  [{status}] {r.mc_title} (mcId={r.mc_id})")
            if not r.target_detected:
                print(f"         целевая категория НЕ найдена в описании")
            if r.leaked_mc_ids:
                leaked_names = [self.mc_dict[mc].mc_title for mc in r.leaked_mc_ids]
                print(f"         утечка в: {r.leaked_mc_ids} ({leaked_names})")
