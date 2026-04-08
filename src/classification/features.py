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

# Шум и шаблоны длинных «живых» объявлений (Авито): контакты, гарантии, мессенджеры.
MARKETING_CLUTTER = [
    "бесплатн",
    "гаранти",
    "звонит",
    "пишите",
    "whatsapp",
    "ватсап",
    "телеграм",
    "авито",
    "личные сообщен",
    "не беру труб",
    "круглосуточ",
    "без выходн",
    "выезд бесплатн",
    "смета бесплатн",
    "замер бесплатн",
    "опыт работ",
    "бригада",
    "подрядчик",
]

# Явный отказ от частичного ремонта / только комплекс (часто «один пакет»).
NOT_PARTIAL_PHRASES: tuple[str, ...] = (
    "не частично",
    "только под ключ",
    "не по частям",
    "исключительно под ключ",
    "выполняем только",
    "только комплексн",
    "не делаем частичн",
)

def _not_partial_phrase_score(text_lower: str) -> float:
    return float(sum(text_lower.count(p) for p in NOT_PARTIAL_PHRASES))

RENTAL_TERMS: tuple[str, ...] = (
    "аренда",
    "прокат",
    "суточн",
    "посуточно",
    "за сутки",
    "залог под",
    "денежный залог",
    "долговую расписку",
    "инструмент в аренд",
    "сдаём в аренд",
    "сдаем в аренд",
)

_NUMBERED_PRICE_LINE_RE = re.compile(r"^\s*\d+[\).]\s*\d{2,}")


def _rental_signal_score(text_lower: str) -> float:
    return float(sum(text_lower.count(t) for t in RENTAL_TERMS))


def _count_numbered_price_lines(nonempty_lines: list[str]) -> float:
    return float(
        sum(1 for ln in nonempty_lines if _NUMBERED_PRICE_LINE_RE.match(ln.strip()))
    )

HEAD_FEATURE_KEYS: tuple[str, ...] = (
    "has_bullet",
    "text_length",
    "independence_score_full",
    "dependency_score_full",
    "n_nonempty_lines",
    "avg_line_length",
    "slash_separator_count",
    "structured_list_line_count",
    "marketing_clutter_score",
    "latin_char_ratio",
    "hashtag_count",
    "has_partial_offer",
    "has_etapy",
    "n_bullet_lines",
    "service_in_first80",
    "inline_services_comma",
    "n_turnkey_mentions",
    "rental_signal_score",
    "n_numbered_price_lines",
    "not_partial_phrase_score",
)


def compute_head_features(text: str) -> dict[str, float]:
    """Скалярные фичи уровня строки для ShouldSplitHead (без шумных aux)."""
    text_lower = text.lower()
    nonempty_lines = [ln for ln in text.split("\n") if ln.strip()]
    n_lines = len(nonempty_lines)
    avg_ll = sum(len(ln) for ln in nonempty_lines) / max(n_lines, 1)

    struct_lines = 0
    n_bullet_lines = 0
    for ln in nonempty_lines:
        s = ln.strip()
        if re.match(r"^[-•–—✓✔*·✅]\s", s):
            n_bullet_lines += 1
        if re.match(r"^[-•–—✓✔*·]\s", s) or re.match(r"^\d+[\).]\s", s):
            struct_lines += 1

    return {
        "has_bullet": float(bool(re.search(r"[\n•\-–—✓✔]", text))),
        "text_length": float(len(text)),
        "independence_score_full": float(
            sum(1 for s in INDEPENDENCE_SIGNALS if s in text_lower)
        ),
        "dependency_score_full": float(
            sum(1 for s in DEPENDENCY_SIGNALS if s in text_lower)
        ),
        "n_nonempty_lines": float(n_lines),
        "avg_line_length": float(avg_ll),
        "slash_separator_count": float(
            text_lower.count(" / ") + text_lower.count("/ ")
        ),
        "structured_list_line_count": float(struct_lines),
        "marketing_clutter_score": float(
            sum(1 for s in MARKETING_CLUTTER if s in text_lower)
        ),
        "latin_char_ratio": float(
            sum(1 for c in text if ("a" <= c <= "z") or ("A" <= c <= "Z"))
            / max(len(text), 1)
        ),
        "hashtag_count": float(len(re.findall(r"#[^\s#]{2,40}", text_lower))),
        "has_partial_offer": float(
            bool(
                re.search(
                    r"(частич|по отдельн|отдельно|как частич|так и под ключ"
                    r"|частично (или|и) под ключ|под ключ (или|и) частич)",
                    text_lower,
                )
            )
        ),
        "has_etapy": float(bool(re.search(r"(этап|поэтапн|по этапам)", text_lower))),
        "n_bullet_lines": float(n_bullet_lines),
        "service_in_first80": float(
            bool(
                re.search(
                    r"(электрик|сантехник|штукатурк|плитк|ламинат|натяжн|демонтаж)",
                    text_lower[:80],
                )
            )
        ),
        "inline_services_comma": float(
            bool(
                re.search(
                    r"(электрик|сантехник|штукатурк|плитк|ламинат|обои|покраск|шпаклевк)"
                    r"[^.\n]{0,50},"
                    r"[^.\n]{0,50}"
                    r"(электрик|сантехник|штукатурк|плитк|ламинат|обои|покраск|шпаклевк)",
                    text_lower,
                )
            )
        ),
        "n_turnkey_mentions": float(len(re.findall(r"под ключ", text_lower))),
        "rental_signal_score": _rental_signal_score(text_lower),
        "n_numbered_price_lines": _count_numbered_price_lines(nonempty_lines),
        "not_partial_phrase_score": _not_partial_phrase_score(text_lower),
    }


CTX_COLS = [
    "n_matched_phrases",
    "has_bullet",
    "text_length",
    "position_ratio",
    "independence_score_full",
    "dependency_score_full",
    "has_plus_format",
    "independence_near_phrase",
    "independence_same_line",
    "dependency_near_phrase",
    "dependency_same_line",
    "n_nonempty_lines",
    "avg_line_length",
    "slash_separator_count",
    "structured_list_line_count",
    "marketing_clutter_score",
    "latin_char_ratio",
    "hashtag_count",
    "matched_phrase_coverage",
    "has_partial_offer",
    "has_etapy",
    "n_bullet_lines",
    "service_in_first80",
    "inline_services_comma",
    "n_turnkey_mentions",
    "rental_signal_score",
    "n_numbered_price_lines",
    "not_partial_phrase_score",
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

    positions = [text_lower.find(p) for p in info.key_phrases]
    positions = [p for p in positions if p >= 0]
    n_matched = len(positions)
    first_pos = min(positions) / max(len(text_lower), 1) if positions else 0.5
    ctx_wins = [text_lower[max(0, p-80):min(len(text_lower), p+120)] for p in positions]
    context = " ".join(ctx_wins)

    has_bullet = int(bool(re.search(r"[\n•\-–—✓✔]", context)))

    ind_score_full = sum(1 for s in INDEPENDENCE_SIGNALS if s in text_lower)
    dep_score_full = sum(1 for s in DEPENDENCY_SIGNALS if s in text_lower)
    has_plus = int(any(f"+{p}" in text_lower or f"+ {p}" in text_lower for p in info.key_phrases))

    independence_near = 0
    for pos in positions:
        narrow = text_lower[max(0, pos - 30):min(len(text_lower), pos + 60)]
        if any(s in narrow for s in INDEPENDENCE_SIGNALS):
            independence_near += 1

    independence_same_line = 0
    lines_lower = text_lower.split("\n")
    for pos in positions:
        char_count = 0
        phrase_line = ""
        for line in lines_lower:
            char_count += len(line) + 1
            if char_count >= pos:
                phrase_line = line
                break
        if any(s in phrase_line for s in INDEPENDENCE_SIGNALS):
            independence_same_line += 1

    dependency_near = 0
    for pos in positions:
        narrow = text_lower[max(0, pos - 30) : min(len(text_lower), pos + 60)]
        if any(s in narrow for s in DEPENDENCY_SIGNALS):
            dependency_near += 1

    dependency_same_line = 0
    for pos in positions:
        char_count = 0
        phrase_line = ""
        for line in lines_lower:
            char_count += len(line) + 1
            if char_count >= pos:
                phrase_line = line
                break
        if any(s in phrase_line for s in DEPENDENCY_SIGNALS):
            dependency_same_line += 1

    nonempty_lines = [ln for ln in text.split("\n") if ln.strip()]
    n_lines = len(nonempty_lines)
    avg_ll = sum(len(ln) for ln in nonempty_lines) / max(n_lines, 1)

    slash_sep = text_lower.count(" / ") + text_lower.count("/ ")

    struct_lines = 0
    for ln in nonempty_lines:
        s = ln.strip()
        if re.match(r"^[-•–—✓✔*·]\s", s) or re.match(r"^\d+[\).]\s", s):
            struct_lines += 1

    clutter = sum(1 for s in MARKETING_CLUTTER if s in text_lower)

    n_chars = max(len(text), 1)
    latin = sum(1 for c in text if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    latin_ratio = latin / n_chars

    hashtags = len(re.findall(r"#[^\s#]{2,40}", text_lower))

    matched_phrases = [p for p in info.key_phrases if p in text_lower]
    coverage = sum(len(p) for p in matched_phrases) / max(len(text_lower), 1)

    has_partial_offer = int(
        bool(
            re.search(
                r"(частич|по отдельн|отдельно|как частич|так и под ключ"
                r"|частично (или|и) под ключ|под ключ (или|и) частич)",
                text_lower,
            )
        )
    )

    has_etapy = int(bool(re.search(r"(этап|поэтапн|по этапам)", text_lower)))

    n_bullet_lines = sum(
        1
        for ln in nonempty_lines
        if re.match(r"^[-•–—✓✔*·✅]\s", ln.strip())
    )

    service_in_first80 = int(
        bool(
            re.search(
                r"(электрик|сантехник|штукатурк|плитк|ламинат|натяжн|демонтаж)",
                text_lower[:80],
            )
        )
    )

    inline_services_comma = int(
        bool(
            re.search(
                r"(электрик|сантехник|штукатурк|плитк|ламинат|обои|покраск|шпаклевк)"
                r"[^.\n]{0,50},"
                r"[^.\n]{0,50}"
                r"(электрик|сантехник|штукатурк|плитк|ламинат|обои|покраск|шпаклевк)",
                text_lower,
            )
        )
    )

    n_turnkey_mentions = len(re.findall(r"под ключ", text_lower))

    rental_signal_score = _rental_signal_score(text_lower)
    n_numbered_price_lines = _count_numbered_price_lines(nonempty_lines)

    not_partial_phrase_score = _not_partial_phrase_score(text_lower)

    return {
        "n_matched_phrases": n_matched,
        "has_bullet": has_bullet,
        "text_length": len(text),
        "position_ratio": round(first_pos, 4),
        "independence_score_full": ind_score_full,
        "dependency_score_full": dep_score_full,
        "has_plus_format": has_plus,
        "independence_near_phrase": independence_near,
        "independence_same_line": independence_same_line,
        "dependency_near_phrase": dependency_near,
        "dependency_same_line": dependency_same_line,
        "n_nonempty_lines": n_lines,
        "avg_line_length": round(avg_ll, 2),
        "slash_separator_count": slash_sep,
        "structured_list_line_count": struct_lines,
        "marketing_clutter_score": clutter,
        "latin_char_ratio": round(latin_ratio, 4),
        "hashtag_count": hashtags,
        "matched_phrase_coverage": round(coverage, 4),
        "has_partial_offer": has_partial_offer,
        "has_etapy": has_etapy,
        "n_bullet_lines": n_bullet_lines,
        "service_in_first80": service_in_first80,
        "inline_services_comma": inline_services_comma,
        "n_turnkey_mentions": n_turnkey_mentions,
        "rental_signal_score": rental_signal_score,
        "n_numbered_price_lines": n_numbered_price_lines,
        "not_partial_phrase_score": not_partial_phrase_score,
    }
