from dataclasses import dataclass, field


@dataclass
class McCategory:
    mc_id: int
    mc_title: str
    key_phrases: list[str]


@dataclass
class Item:
    item_id: int
    mc_id: int
    mc_title: str
    description: str


@dataclass
class Draft:
    mc_id: int
    mc_title: str
    text: str


@dataclass
class PipelineResult:
    item_id: int
    detected_mc_ids: list[int]
    should_split: bool
    split_mc_ids: list[int] = field(default_factory=list)
    drafts: list[Draft] = field(default_factory=list)