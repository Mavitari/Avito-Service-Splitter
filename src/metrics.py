import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


def set_micro_prf(
    y_true_sets: list[list[int]],
    y_pred_sets: list[list[int]],
) -> dict[str, float]:
    tp = fp = fn = 0
    for yt, yp in zip(y_true_sets, y_pred_sets):
        yt, yp = set(yt), set(yp)
        tp += len(yt & yp)
        fp += len(yp - yt)
        fn += len(yt - yp)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def evaluate_detection(
    df_eval: pd.DataFrame,
    pred_detected: list[list[int]],
    name: str = "det",
) -> dict:
    det = set_micro_prf(df_eval["targetDetectedMcIds"].tolist(), pred_detected)
    return {"name": name, **{f"detected_{k}": v for k, v in det.items()}}


def evaluate_pipeline(
    df_eval: pd.DataFrame,
    pred_split: list[list[int]],
    name: str = "pipe",
) -> dict:
    pred_should = [len(s) > 0 for s in pred_split]
    true_should = df_eval["shouldSplit"].tolist()
    spl = set_micro_prf(df_eval["targetSplitMcIds"].tolist(), pred_split)
    return {
        "name": name,
        "shouldSplit_accuracy": round(accuracy_score(true_should, pred_should), 4),
        "split_precision": spl["precision"],
        "split_recall": spl["recall"],
        "split_f1": spl["f1"],
    }


def evaluate_by_casetype(
    df_eval: pd.DataFrame,
    pred_split: list[list[int]],
    name: str = "pipe",
) -> pd.DataFrame:
    rows = []
    for ct in sorted(df_eval["caseType"].unique()):
        mask = (df_eval["caseType"] == ct).values
        r = evaluate_pipeline(
            df_eval[mask],
            [p for p, m in zip(pred_split, mask) if m],
            name=f"{name}|{ct}",
        )
        r["caseType"] = ct
        r["n"] = int(mask.sum())
        rows.append(r)
    return pd.DataFrame(rows)
