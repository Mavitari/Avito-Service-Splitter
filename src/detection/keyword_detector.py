import re
from collections import defaultdict

from src.data.schemas_data import McCategory


TYPO_EXPANSIONS: dict[int, list[str]] = {
    102: ["сантехнка", "сантехнике", "сантехнич"],
    103: ["электрка", "электрике"],
    106: ["поклейка абоев", "абои", "абоев"],
    110: ["гкла", "гклом", "гкле", "гкло"],
}


class KeywordDetector:
    def __init__(self, mc_dict: dict[int, McCategory]) -> None:
        self.mc_dict = mc_dict
        self._phrase_to_mc: dict[str, set[int]] = defaultdict(set)
        self._build_index()

    def _build_index(self) -> None:
        for mc_id, category in self.mc_dict.items():
            phrases = list(category.key_phrases)

            # опечатки
            if mc_id in TYPO_EXPANSIONS:
                phrases.extend(TYPO_EXPANSIONS[mc_id])

            for phrase in phrases:
                self._phrase_to_mc[phrase.strip().lower()].add(mc_id)

        # сортируем по убыванию длины - longest match first
        sorted_phrases = sorted(self._phrase_to_mc.keys(), key=len, reverse=True)
        self._pattern = re.compile("|".join(re.escape(p) for p in sorted_phrases))

    def _normalize(self, text: str) -> str:
        text = re.sub(r"[.,!?;:/+]", " ", text.lower())
        text = re.sub(r"\s+", " ", text)
        return text

    def detect(self, text: str) -> list[int]:
        normalized = self._normalize(text)
        detected_ids: set[int] = set()
        for match in self._pattern.finditer(normalized):
            detected_ids.update(self._phrase_to_mc[match.group(0)])
        return sorted(detected_ids)