import os

import openai

from src.config import LLM_MAX_TOKENS, LLM_MODEL, LLM_TEMPERATURE
from src.data.schemas_data import Draft, McCategory
from src.generation.prompts import build_draft_prompt


class DraftGenerator:
    def __init__(self) -> None:
        self.client = openai.OpenAI(
            api_key=os.getenv("API_KEY"),
            base_url=os.getenv("BASE_URL"),
        )

    def generate(
        self,
        description: str,
        source_mc_title: str,
        target_mc: McCategory,
    ) -> Draft:
        prompt = build_draft_prompt(
            description=description,
            source_mc_title=source_mc_title,
            target_mc_title=target_mc.mc_title,
        )
        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )
        text = response.choices[0].message.content

        return Draft(
            mc_id=target_mc.mc_id,
            mc_title=target_mc.mc_title,
            text=text,
        )

    def generate_all(
        self,
        description: str,
        source_mc_title: str,
        split_mc_ids: list[int],
        mc_dict: dict[int, McCategory],
    ) -> list[Draft]:
        drafts = []
        for mc_id in split_mc_ids:
            draft = self.generate(
                description=description,
                source_mc_title=source_mc_title,
                target_mc=mc_dict[mc_id],
            )
            drafts.append(draft)
        return drafts