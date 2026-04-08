import re
from collections import defaultdict

from src.data.schemas_data import McCategory

# Латиница, которой подменяют кириллицу в объявлениях (чтобы матчились фразы словаря).
_LATIN_AS_CYRILLIC = str.maketrans(
    {
        "A": "А",
        "a": "а",
        "B": "В",
        "C": "С",
        "c": "с",
        "E": "Е",
        "e": "е",
        "H": "Н",
        "h": "н",
        "K": "К",
        "k": "к",
        "M": "М",
        "m": "м",
        "O": "О",
        "o": "о",
        "P": "Р",
        "p": "р",
        "T": "Т",
        "t": "т",
        "X": "Х",
        "x": "х",
        "Y": "У",
        "y": "у",
    }
)

TYPO_EXPANSIONS: dict[int, list[str]] = {
    102: ["сантехнка", "сантехнике", "сантехнич", "сантехник"],
    103: ["электрка", "электрике"],
    106: ["поклейка абоев", "абои", "абоев"],
    110: ["гкла", "гклом", "гкле", "гкло"],
}

# Короткие якоря: в словаре в основном многословные фразы, regex матчит только целые вхождения,
# поэтому «штукатурка,» не ловится по паттерну «штукатурка стен».
EXTRA_RECALL_PHRASES: dict[int, list[str]] = {
    102: [
        "санузел",
        "санузла",
        "санузле",
        "ванная",
        "ванной",
        "ванную",
        "туалет",
        "унитаз",
        "раковин",
        "смесител",
        "инсталляц",
        "бойлер",
        "водонагревател",
        "полотенцесушител",
        "канализац",
        "водопровод",
        "сантехник",
        "водоснабжен",
    ],
    103: [
        "электрик",
        "розетк",
        "выключател",
        "автомат",
        "электрощит",
        "кабел",
        "проводк",
        "штроб",
        "люстр",
        "светильник",
        "освещен",
        "подсветк",
        "варочн",
        "духов",
        "теплый пол",
        "теплого пол",
    ],
    104: ["натяжн", "натяжной", "багет", "полотн", "потолок", "потолк"],
    105: [
        "плиточник",
        "плитк",
        "кафел",
        "керамогранит",
        "мозаик",
        "фартук",
        "затирк",
    ],
    106: ["обои", "обоев", "флизелин", "фотообои", "стеклообои"],
    107: [
        "малярн",
        "покраск",
        "окраск",
        "шпаклевк",
        "шпаклёвк",
        "грунтовк",
        "краск",
        "колеровк",
    ],
    108: [
        "штукатурк",
        "штукатурн",
        "маякам",
        "маяков",
        "выравниван",
        "нивелир",
        "шпаклевк",
        "шпатлевк",
        "шпаклеван",
        "шпатлеван",
        "оштукатур",
        "штукатур",
    ],
    109: [
        "ламинат",
        "линолеум",
        "паркет",
        "кварцвинил",
        "ковролин",
        "плинтус",
        "подложк",
        "стяжк",
        "наливн",
        "пробк",
    ],
    110: ["гипсокартон", "перегород", "короб", "влагостойк"],
    111: ["демонтаж", "разборк", "снос", "алмазн"],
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

            if mc_id in EXTRA_RECALL_PHRASES:
                phrases.extend(EXTRA_RECALL_PHRASES[mc_id])

            for phrase in phrases:
                self._phrase_to_mc[phrase.strip().lower()].add(mc_id)

        # сортируем по убыванию длины - longest match first
        sorted_phrases = sorted(self._phrase_to_mc.keys(), key=len, reverse=True)
        self._pattern = re.compile("|".join(re.escape(p) for p in sorted_phrases))

    def _normalize(self, text: str) -> str:
        text = text.lower().replace("ё", "е")
        text = text.translate(_LATIN_AS_CYRILLIC)
        # «теплый-пол», en/em dash и т.п. — иначе фразы из словаря не сходятся с текстом
        text = re.sub(r"[‐‑‒–—−]", " ", text)
        text = text.replace("-", " ")
        text = re.sub(r'[«»""\'\(\)\[\]{}]', " ", text)
        text = re.sub(r"[.,!?;:/+]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def detect(self, text: str) -> list[int]:
        normalized = self._normalize(text)
        detected_ids: set[int] = set()
        for match in self._pattern.finditer(normalized):
            detected_ids.update(self._phrase_to_mc[match.group(0)])
        return sorted(detected_ids)

    def detect_debug(self, text: str) -> tuple[list[int], list[tuple[str, tuple[int, ...]]]]:
        """Как detect(), плюс список (нормализованная фраза, mcIds), в порядке finditer — для отладки в ноутбуке."""
        normalized = self._normalize(text)
        hits: list[tuple[str, tuple[int, ...]]] = []
        detected_ids: set[int] = set()
        for match in self._pattern.finditer(normalized):
            phrase = match.group(0)
            mcs = tuple(sorted(self._phrase_to_mc[phrase]))
            hits.append((phrase, mcs))
            detected_ids.update(mcs)
        return sorted(detected_ids), hits