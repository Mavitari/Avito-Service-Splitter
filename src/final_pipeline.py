from src.classification.split_classifier import SplitClassifier
from src.data.schemas_data import Item, McCategory, PipelineResult
from src.detection.keyword_detector import KeywordDetector
from src.generation.draft_generator import DraftGenerator


class RncPipeline:
    def __init__(
        self,
        mc_dict: dict[int, McCategory],
        detector: KeywordDetector,
        classifier: SplitClassifier,
        generator: DraftGenerator | None = None,
    ) -> None:
        self.mc_dict = mc_dict
        self.detector = detector
        self.classifier = classifier
        self.generator = generator

    def predict(self, item: Item) -> PipelineResult:
        # детекция
        detected_mc_ids = self.detector.detect(item.description)

        # классификация
        candidates = [mc for mc in detected_mc_ids if mc != item.mc_id]
        split_mc_ids = self.classifier.predict(
            description=item.description,
            candidates=candidates,
            source_mc_id=item.mc_id,
            n_total_categories=len(detected_mc_ids),
        )

        should_split = len(split_mc_ids) > 0

        # генерация черновиков
        drafts = []
        if should_split and self.generator is not None:
            drafts = self.generator.generate_all(
                description=item.description,
                source_mc_title=item.mc_title,
                split_mc_ids=split_mc_ids,
                mc_dict=self.mc_dict,
            )

        return PipelineResult(
            item_id=item.item_id,
            detected_mc_ids=detected_mc_ids,
            should_split=should_split,
            drafts=drafts,
        )