import ast
import csv

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATASET_PATH, DICT_PATH, SPLIT_RANDOM_STATE
from src.data.schemas_data import Item, McCategory


def _detect_csv_sep(path) -> str:
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline()
    return ";" if header.startswith("itemId;") else ","


def _parse_id_list(val) -> list:
    if isinstance(val, list):
        return val
    if pd.isna(val):
        return []
    s = str(val).strip()
    if not s:
        return []
    return ast.literal_eval(s)


def _assign_stratified_split(df: pd.DataFrame) -> None:
    idx = np.arange(len(df))
    y = df["shouldSplit"].astype(bool)
    train_idx, temp_idx = train_test_split(
        idx, test_size=0.3, stratify=y, random_state=SPLIT_RANDOM_STATE
    )
    y_temp = df.iloc[temp_idx]["shouldSplit"].astype(bool)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, stratify=y_temp, random_state=SPLIT_RANDOM_STATE
    )
    split = np.full(len(df), "", dtype=object)
    split[train_idx] = "train"
    split[val_idx] = "val"
    split[test_idx] = "test"
    df["split"] = split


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
    df = pd.read_csv(DATASET_PATH, sep=_detect_csv_sep(DATASET_PATH))
    for col in ["targetDetectedMcIds", "targetSplitMcIds"]:
        df[col] = df[col].apply(_parse_id_list)
    df["itemId"] = pd.to_numeric(df["itemId"], errors="raise").astype(int)
    if "split" not in df.columns or df["split"].isna().all():
        df = df.copy()
        _assign_stratified_split(df)
    return df


def row_to_item(row: pd.Series) -> Item:
    return Item(
        item_id=int(row["itemId"]),
        mc_id=row["sourceMcId"],
        mc_title=row["sourceMcTitle"],
        description=row["description"],
    )