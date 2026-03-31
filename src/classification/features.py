import re

from src.data.schemas_data import McCategory


INDEPENDENCE_SIGNALS = [
    "отдельно", "по отдельности",
    "как отдельную услугу", "как отдельную работу",
    "как самостоятельную работу", "как самостоятельную",
    "при необходимости", "по запросу", "по желанию",
    "могу отдельно", "можем отдельно",
    "берём отдельно", "берем отдельно",
    "выполняем отдельно", "делаем отдельно",
    "также выполняем", "также делаем", "также берём", "также берем",
    "ещё делаем", "еще делаем", "плюс к этому", "дополнительно",
    "можно заказать отдельно", "беру как самостоятельную",
]

DEPENDENCY_SIGNALS = [
    "включая", "в том числе", "в составе",
    "в комплексе", "входит", "в рамках",
    "в стоимость входит", "комплексно",
    "всё включено", "все включено", "в пакете", "пакет услуг",
    "по ситуации", "как часть ремонта", "как часть",
]

CTX_COLS = [
    "n_matched_phrases", "has_otdelno", "has_takzhe",
    "has_price_signal", "has_bullet", "text_length",
    "n_total_categories", "position_ratio",
    "independence_score", "has_independence", "independence_score_full",
    "dependency_score", "has_dependency", "dependency_score_full",
    "has_plus_format", "source_is_turnkey",
    "independence_near_phrase", "dependency_near_phrase",
]

# sourceMcId для "ремонт под ключ"
TURNKEY_MC_ID = 101


def extract_ctx(
    text: str,
    mc_id: int,
    mc_dict: dict[int, McCategory],
    source_mc_id: int,
) -> dict[str, float]:
    text_lower = text.lower()
    info = mc_dict[mc_id]

    positions = [text_lower.find(p) for p in info.key_phrases]
    positions = [p for p in positions if p >= 0]

    n_matched = len(positions)
    first_pos = min(positions) / max(len(text_lower), 1) if positions else 0.5

    ctx_wins = [text_lower[max(0, p - 80):min(len(text_lower), p + 120)] for p in positions]
    context = " ".join(ctx_wins)

    has_otdelno = int(any(w in context for w in ["отдельно", "по отдельности"]))
    has_takzhe = int(any(w in context for w in ["также", "а также", "ещё делаем", "еще делаем", "плюс"]))
    has_price = int(any(w in context for w in ["руб", "₽", "цена", "стоимость", "от ", "за м2", "за м²"]))
    has_bullet = int(bool(re.search(r"[\n•\-–]", context)))

    independence_score = sum(1 for s in INDEPENDENCE_SIGNALS if s in context)
    has_independence = int(independence_score > 0)
    independence_score_full = sum(1 for s in INDEPENDENCE_SIGNALS if s in text_lower)

    dependency_score = sum(1 for s in DEPENDENCY_SIGNALS if s in context)
    has_dependency = int(dependency_score > 0)
    dependency_score_full = sum(1 for s in DEPENDENCY_SIGNALS if s in text_lower)

    has_plus_format = int(any(
        text_lower[max(0, p - 3):p].strip().endswith("+")
        for p in positions
    ))

    # узкое окно ±30 символов
    near_wins = [text_lower[max(0, p - 30):min(len(text_lower), p + 30)] for p in positions]
    near_context = " ".join(near_wins)
    independence_near = sum(1 for s in INDEPENDENCE_SIGNALS if s in near_context)
    dependency_near = sum(1 for s in DEPENDENCY_SIGNALS if s in near_context)

    return {
        "n_matched_phrases": n_matched,
        "has_otdelno": has_otdelno,
        "has_takzhe": has_takzhe,
        "has_price_signal": has_price,
        "has_bullet": has_bullet,
        "text_length": len(text_lower),
        "n_total_categories": 0,  # заполняется в пайплайне после детекции
        "position_ratio": first_pos,
        "independence_score": independence_score,
        "has_independence": has_independence,
        "independence_score_full": independence_score_full,
        "dependency_score": dependency_score,
        "has_dependency": has_dependency,
        "dependency_score_full": dependency_score_full,
        "has_plus_format": has_plus_format,
        "source_is_turnkey": int(source_mc_id == TURNKEY_MC_ID),
        "independence_near_phrase": independence_near,
        "dependency_near_phrase": dependency_near,
    }