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
    "independence_same_line",   # новое
    "dependency_same_line",  
]

TURNKEY_MC_ID = 101


def extract_ctx(
    text: str,
    mc_id: int,
    mc_dict: dict[int, McCategory],
    source_mc_id: int,
) -> dict[str, float]:
    text_lower = text.lower()
    info = mc_dict[mc_id]

    text_lower = text.lower()
    info = mc_dict[mc_id]
    positions = [text_lower.find(p) for p in info.key_phrases]
    positions = [p for p in positions if p >= 0]
    n_matched = len(positions)
    first_pos = min(positions) / max(len(text_lower), 1) if positions else 0.5
    ctx_wins = [text_lower[max(0, p-80):min(len(text_lower), p+120)] for p in positions]
    context = " ".join(ctx_wins)

    has_otdelno = int(any(w in context for w in ["отдельно", "по отдельности"]))
    has_takzhe = int(any(w in context for w in ["также", "а также", "ещё делаем", "еще делаем", "плюс"]))
    has_price = int(any(w in context for w in ["руб", "₽", "цена", "стоимость", "от ", "за м2", "за м²"]))
    has_bullet = int(bool(re.search(r"[\n•\-–—✓✔]", context)))
    n_total = sum(1 for mc in mc_dict if any(p in text_lower for p in mc_dict[mc].key_phrases[:5]))

    ind_score = sum(1 for s in INDEPENDENCE_SIGNALS if s in context)
    ind_score_full = sum(1 for s in INDEPENDENCE_SIGNALS if s in text_lower)
    dep_score = sum(1 for s in DEPENDENCY_SIGNALS if s in context)
    dep_score_full = sum(1 for s in DEPENDENCY_SIGNALS if s in text_lower)
    has_plus = int(any(f"+{p}" in text_lower or f"+ {p}" in text_lower for p in info.key_phrases))
    # v3: сигнал самостоятельности/зависимости в узком окне
    # именно рядом с конкретной фразой этой категории
    independence_near = 0
    dependency_near = 0
    for pos in positions:
        narrow = text_lower[max(0, pos - 30):min(len(text_lower), pos + 60)]
        if any(s in narrow for s in INDEPENDENCE_SIGNALS):
            independence_near += 1
        if any(s in narrow for s in DEPENDENCY_SIGNALS):
            dependency_near += 1

    independence_same_line = 0
    dependency_same_line = 0
    
    lines = text.lower().split('\n')
    for pos in positions:
        # найти строку где встретилась фраза
        char_count = 0
        phrase_line = ""
        for line in lines:
            char_count += len(line) + 1  # +1 за \n
            if char_count >= pos:
                phrase_line = line
                break
        
        if any(s in phrase_line for s in INDEPENDENCE_SIGNALS):
            independence_same_line += 1
        if any(s in phrase_line for s in DEPENDENCY_SIGNALS):
            dependency_same_line += 1

    return {
        "n_matched_phrases": n_matched, "has_otdelno": has_otdelno, "has_takzhe": has_takzhe,
        "has_price_signal": has_price, "has_bullet": has_bullet, "text_length": len(text),
        "n_total_categories": n_total, "position_ratio": round(first_pos, 4),
        "independence_score": ind_score, "has_independence": int(ind_score > 0),
        "independence_score_full": ind_score_full,
        "dependency_score": dep_score, "has_dependency": int(dep_score > 0),
        "dependency_score_full": dep_score_full,
        "has_plus_format": has_plus, "source_is_turnkey": int(source_mc_id == 101),
        "independence_near_phrase": independence_near,
        "dependency_near_phrase": dependency_near,
        "independence_same_line": independence_same_line,
        "dependency_same_line": dependency_same_line,
    }

