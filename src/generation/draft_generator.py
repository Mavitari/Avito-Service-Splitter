import json
import logging
import os

import openai

from src.config import (
    LLM_MAX_TOKENS,
    LLM_MAX_TOKENS_SINGLE_CATEGORY,
    LLM_MODEL,
    LLM_TEMPERATURE,
)
from src.data.schemas_data import Draft, McCategory
from src.generation.prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_SINGLE_CATEGORY,
    build_user_prompt,
    build_user_prompt_single_category,
)

logger = logging.getLogger(__name__)


def _extract_first_json_object(text: str) -> str | None:
    """Берёт первый сбалансированный `{...}` с учётом строк и экранирования."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for j in range(start, len(text)):
        c = text[j]
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
        else:
            if c == '"':
                in_string = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[start : j + 1]
    return None


def _try_json_loads(s: str) -> dict | None:
    try:
        out = json.loads(s)
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def _repair_inner_double_quotes_in_json_string_values(s: str) -> str:
    """Экранирует лишние \" внутри строковых значений плоского JSON объекта (строка→строка).

    Типичная ошибка модели: {\"Ключ\": \"Компания \"Имя\" делает ...\"} — внутренние кавычки
    без \\ ломают json.loads.
    """
    parts: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        colon = s.find(":", i)
        if colon < 0:
            parts.append(s[i:])
            break
        j = colon + 1
        while j < n and s[j] in " \t\r\n":
            j += 1
        if j >= n or s[j] != '"':
            parts.append(s[i : colon + 1])
            i = colon + 1
            continue
        parts.append(s[i : j + 1])
        k = j + 1
        buf: list[str] = []
        while k < n:
            c = s[k]
            if c == "\\" and k + 1 < n:
                buf.append(s[k : k + 2])
                k += 2
                continue
            if c == '"':
                t = k + 1
                while t < n and s[t] in " \t\r\n":
                    t += 1
                if t < n and s[t] in ",}":
                    buf.append('"')
                    parts.append("".join(buf))
                    i = k + 1
                    break
                buf.append('\\"')
                k += 1
                continue
            buf.append(c)
            k += 1
        else:
            parts.append("".join(buf))
            break
    return "".join(parts)


def _parse_llm_category_map(raw: str) -> dict[str, str] | None:
    """Разбор ответа модели в dict «категория → текст»; None если не вышло."""
    s = raw.strip()
    if not s:
        return None

    blob = _extract_first_json_object(s)
    for candidate in (s, blob or ""):
        if not candidate:
            continue
        parsed = _try_json_loads(candidate)
        if parsed is not None:
            return {str(k): str(v) for k, v in parsed.items()}
        repaired = _repair_inner_double_quotes_in_json_string_values(candidate)
        if repaired != candidate:
            parsed = _try_json_loads(repaired)
            if parsed is not None:
                logger.debug("JSON: применено экранирование внутренних кавычек в значениях")
                return {str(k): str(v) for k, v in parsed.items()}

    return None


class DraftGenerator:
    def __init__(self, corpus_texts: list[str] | None = None) -> None:
        self.client = openai.OpenAI(
            api_key=os.getenv("API_KEY"),
            base_url=os.getenv("BASE_URL"),
        )
        self._lowered_corpus: list[str] = []
        if corpus_texts:
            self._compute_phrase_freq(corpus_texts)

    def _chat_completion(self, messages: list[dict], *, max_tokens: int) -> tuple[str, str | None]:
        """Как в data/rnc_pipeline.ipynb (секция 9): chat.completions без response_format."""
        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=LLM_TEMPERATURE,
            max_tokens=max_tokens,
        )
        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        reason = getattr(choice, "finish_reason", None)
        return text, reason

    def _strip_code_fence(self, raw: str) -> str:
        s = raw.strip()
        if s.startswith("```"):
            s = s.split("\n", 1)[1]
            s = s.rsplit("```", 1)[0].strip()
            if s.lower().startswith("json"):
                s = s[4:].lstrip()
        return s

    def _generate_single_category(
        self,
        description: str,
        mc_id: int,
        mc_dict: dict[int, McCategory],
        phrases: list[str],
    ) -> str:
        """Одна категория — отдельный запрос (устойчиво к обрыву большого JSON)."""
        user = build_user_prompt_single_category(
            description=description,
            mc_id=mc_id,
            mc_dict=mc_dict,
            phrases=phrases,
        )
        text, reason = self._chat_completion(
            [
                {"role": "system", "content": SYSTEM_PROMPT_SINGLE_CATEGORY},
                {"role": "user", "content": user},
            ],
            max_tokens=LLM_MAX_TOKENS_SINGLE_CATEGORY,
        )
        if reason == "length":
            logger.warning(
                "Обрезан ответ LLM для mc_id=%s (%s); поднимите LLM_MAX_TOKENS_SINGLE_CATEGORY",
                mc_id,
                mc_dict[mc_id].mc_title,
            )
        return self._strip_code_fence(text) if text else ""

    def _compute_phrase_freq(self, texts: list[str]) -> None:
        lowered = [t.lower() for t in texts]
        self._lowered_corpus = lowered

    def top_phrases(
        self,
        mc_id: int,
        mc_dict: dict[int, McCategory],
        n: int = 10,
    ) -> list[str]:
        phrases = mc_dict[mc_id].key_phrases
        if not self._lowered_corpus:
            return phrases[:n]
        freq = {}
        for p in phrases:
            freq[p] = sum(1 for t in self._lowered_corpus if p in t)
        ranked = sorted(freq, key=freq.get, reverse=True)
        return ranked[:n]

    def generate_all(
        self,
        description: str,
        split_mc_ids: list[int],
        mc_dict: dict[int, McCategory],
    ) -> list[Draft]:
        top_phrases_per_mc = {
            mc_id: self.top_phrases(mc_id, mc_dict)
            for mc_id in split_mc_ids
        }

        user_prompt = build_user_prompt(
            description=description,
            split_mc_ids=split_mc_ids,
            mc_dict=mc_dict,
            top_phrases_per_mc=top_phrases_per_mc,
        )

        raw, finish_reason = self._chat_completion(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=LLM_MAX_TOKENS,
        )
        if finish_reason == "length":
            logger.warning(
                "Ответ LLM обрезан (finish_reason=length); увеличьте LLM_MAX_TOKENS или сработает добор по категориям."
            )

        if not raw:
            logger.warning("LLM вернул пустой content; добор по одной категории.")
            parsed = None
        else:
            raw = self._strip_code_fence(raw)
            parsed = _parse_llm_category_map(raw)

        title_to_mc_id = {mc_dict[mc_id].mc_title: mc_id for mc_id in split_mc_ids}
        by_mc: dict[int, Draft] = {}

        if parsed is not None:
            for title, text in parsed.items():
                mc_id = title_to_mc_id.get(title)
                if mc_id is not None and text:
                    by_mc[mc_id] = Draft(mc_id=mc_id, mc_title=title, text=str(text))
        else:
            snippet = raw[:400].replace("\n", " ") if raw else ""
            logger.warning(
                "Не удалось разобрать JSON одного ответа (первые ~400 символов): %s",
                snippet,
            )

        missing = [m for m in split_mc_ids if m not in by_mc]
        if missing:
            logger.info(
                "LLM: добор %d/%d категорий отдельными запросами",
                len(missing),
                len(split_mc_ids),
            )
            for mc_id in missing:
                text = self._generate_single_category(
                    description, mc_id, mc_dict, top_phrases_per_mc[mc_id]
                )
                by_mc[mc_id] = Draft(
                    mc_id=mc_id,
                    mc_title=mc_dict[mc_id].mc_title,
                    text=text,
                )

        return [by_mc[m] for m in split_mc_ids if m in by_mc]
