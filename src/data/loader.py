import ast
import csv

import pandas as pd

from src.config import DATASET_PATH, DICT_PATH
from src.data.schemas_data import Item, McCategory


def load_mc_dict() -> dict[int, McCategory]:
    mc_dict = {}
    with open(DICT_PATH, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mc_id = int(row["mcId"])
            phrases = [p.strip().lower() for p in row["keyPhrases"].split(";")]
            mc_dict[mc_id] = McCategory(
                mc_id=mc_id,
                mc_title=row["mcTitle"],
                key_phrases=phrases,
            )
    return mc_dict


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH)
    for col in ["targetDetectedMcIds", "targetSplitMcIds"]:
        df[col] = df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
    return df


def row_to_item(row: pd.Series) -> Item:
    return Item(
        item_id=row["itemId"],
        mc_id=row["sourceMcId"],
        mc_title=row["sourceMcTitle"],
        description=row["description"],
    )