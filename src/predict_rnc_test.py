"""Офлайн-предсказания по проверочному CSV (хакатон): тот же пайплайн, что в API.

Читает `data/rnc_test.csv` (колонка `request` — JSON как у POST /predict).
Пишет CSV с заполненной колонкой `response` (JSON как ответ API: detectedMcIds, shouldSplit, drafts).
По умолчанию для shouldSplit=true вызывается DraftGenerator (нужны API_KEY и BASE_URL в окружении).
Флаг --no-llm отключает LLM: в drafts те же mc, но с пустым text.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tqdm import tqdm

from src.classification.embedder import Embedder
from src.classification.should_split_head import ShouldSplitHead
from src.classification.split_classifier import SplitClassifier
from src.config import DATA_DIR, MODEL_PATH, SHOULD_SPLIT_HEAD_PATH
from src.data.loader import load_mc_dict
from src.data.schemas_data import Item
from src.detection.keyword_detector import KeywordDetector
from src.generation.draft_generator import DraftGenerator
from src.final_pipeline import RncPipeline


def _build_response_payload(result, mc_dict) -> dict:
    by_mc_id = {d.mc_id: d for d in result.drafts}
    drafts = [
        {
            "mcId": mc_id,
            "mcTitle": mc_dict[mc_id].mc_title,
            "text": (by_mc_id[mc_id].text if mc_id in by_mc_id else ""),
        }
        for mc_id in result.split_mc_ids
    ]
    return {
        "detectedMcIds": result.detected_mc_ids,
        "shouldSplit": result.should_split,
        "drafts": drafts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Предсказания по rnc_test.csv (гейт + по умолчанию LLM-черновики, как в API)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "rnc_test.csv",
        help="Входной CSV с колонками request, response",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "rnc_test_predictions.csv",
        help="Куда записать результат (request + заполненный response)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Не вызывать LLM; в drafts оставить пустой text (быстрый прогон без ключей).",
    )
    args = parser.parse_args()

    mc_dict = load_mc_dict()
    embedder = Embedder()
    detector = KeywordDetector(mc_dict)
    classifier = SplitClassifier(mc_dict, embedder)
    classifier.load(MODEL_PATH)
    should_split_head = ShouldSplitHead(embedder)
    should_split_head.load(SHOULD_SPLIT_HEAD_PATH)

    generator = None if args.no_llm else DraftGenerator()
    pipeline = RncPipeline(
        mc_dict=mc_dict,
        detector=detector,
        classifier=classifier,
        should_split_head=should_split_head,
        generator=generator,
        log_validation=False,
    )

    with args.input.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        if "request" not in fieldnames or "response" not in fieldnames:
            raise SystemExit(f"Ожидались колонки request, response; получено: {fieldnames}")
        rows_in = list(reader)

    out_rows: list[tuple[str, str]] = []
    for row in tqdm(rows_in, desc="predict", unit="row"):
        req_raw = (row.get("request") or "").strip()
        if not req_raw:
            continue
        payload = json.loads(req_raw)
        item = Item(
            item_id=int(payload["itemId"]),
            mc_id=int(payload["mcId"]),
            mc_title=str(payload["mcTitle"]),
            description=str(payload["description"]),
        )
        result = pipeline.predict(item)
        resp_obj = _build_response_payload(result, mc_dict)
        out_rows.append((req_raw, json.dumps(resp_obj, ensure_ascii=False)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["request", "response"])
        for req_raw, resp_json in out_rows:
            w.writerow([req_raw, resp_json])

    print(f"Обработано строк: {len(out_rows)}")
    print(f"Результат: {args.output.resolve()}")


if __name__ == "__main__":
    main()
