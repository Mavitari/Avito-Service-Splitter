import json
import os

import openai

from src.config import LLM_MAX_TOKENS, LLM_MODEL, LLM_TEMPERATURE
from src.data.schemas_data import Draft, McCategory
from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt


class DraftGenerator:
    def __init__(self, corpus_texts: list[str] | None = None) -> None:
        self.client = openai.OpenAI(
            api_key=os.getenv("API_KEY"),
            base_url=os.getenv("BASE_URL"),
        )
        self._lowered_corpus: list[str] = []
        if corpus_texts:
            self._compute_phrase_freq(corpus_texts)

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

        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )

        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1]
            raw = raw.rsplit("```", 1)[0].strip()

        title_to_mc_id = {mc_dict[mc_id].mc_title: mc_id for mc_id in split_mc_ids}
        parsed = json.loads(raw)

        drafts = []
        for title, text in parsed.items():
            mc_id = title_to_mc_id.get(title)
            if mc_id is not None:
                drafts.append(Draft(mc_id=mc_id, mc_title=title, text=text))

        return drafts
