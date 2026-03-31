from pydantic import BaseModel, ConfigDict


class ItemRequest(BaseModel):
    itemId: int
    mcId: int
    mcTitle: str
    description: str


class DraftResponse(BaseModel):
    mcId: int
    mcTitle: str
    text: str


class PipelineResponse(BaseModel):
    itemId: int
    detectedMcIds: list[int]
    shouldSplit: bool
    drafts: list[DraftResponse]