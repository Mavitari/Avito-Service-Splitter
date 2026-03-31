from fastapi import APIRouter, Depends

from src.api.schemas_api import ItemRequest, PipelineResponse, DraftResponse
from src.data.schemas_data import Item
from src.final_pipeline import RncPipeline

router = APIRouter()


def get_pipeline() -> RncPipeline:
    from src.api.main import pipeline
    return pipeline


@router.post("/predict", response_model=PipelineResponse)
def predict(request: ItemRequest, pipeline: RncPipeline = Depends(get_pipeline)) -> PipelineResponse:
    item = Item(
        item_id=request.itemId,
        mc_id=request.mcId,
        mc_title=request.mcTitle,
        description=request.description,
    )
    result = pipeline.predict(item)

    return PipelineResponse(
        itemId=result.item_id,
        detectedMcIds=result.detected_mc_ids,
        shouldSplit=result.should_split,
        drafts=[
            DraftResponse(
                mcId=d.mc_id,
                mcTitle=d.mc_title,
                text=d.text,
            )
            for d in result.drafts
        ],
    )