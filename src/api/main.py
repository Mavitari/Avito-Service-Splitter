from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routes import router
from src.classification.embedder import Embedder
from src.classification.should_split_head import ShouldSplitHead
from src.classification.split_classifier import SplitClassifier
from src.data.loader import load_mc_dict
from src.detection.keyword_detector import KeywordDetector
from src.generation.draft_generator import DraftGenerator
from src.final_pipeline import RncPipeline
from src.config import MODEL_PATH, SHOULD_SPLIT_HEAD_PATH

pipeline: RncPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline

    mc_dict = load_mc_dict()

    embedder = Embedder()

    detector = KeywordDetector(mc_dict)

    classifier = SplitClassifier(mc_dict, embedder)
    classifier.load(MODEL_PATH)

    should_split_head = ShouldSplitHead(embedder)
    should_split_head.load(SHOULD_SPLIT_HEAD_PATH)

    generator = DraftGenerator()

    pipeline = RncPipeline(
        mc_dict=mc_dict,
        detector=detector,
        classifier=classifier,
        should_split_head=should_split_head,
        generator=generator,
    )

    yield

    pipeline = None


app = FastAPI(lifespan=lifespan)
app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)