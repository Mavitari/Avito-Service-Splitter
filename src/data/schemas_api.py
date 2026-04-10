"""HTTP request/response models for the FastAPI layer."""

from pydantic import BaseModel, ConfigDict, Field


class ItemRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    itemId: int
    mcId: int
    mcTitle: str
    description: str


class DraftResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mcId: int
    mcTitle: str
    text: str


class PipelineResponse(BaseModel):
    """Формат ответа по ТЗ: без itemId (идентификатор объявления только во входном запросе)."""

    model_config = ConfigDict(extra="forbid")

    detectedMcIds: list[int]
    shouldSplit: bool
    drafts: list[DraftResponse] = Field(default_factory=list)
