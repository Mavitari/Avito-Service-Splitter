import pandas as pd

from src.classification.embedder import Embedder
from src.classification.should_split_head import ShouldSplitHead
from src.classification.split_classifier import SplitClassifier
from src.config import ARTIFACTS_DIR
from src.data.loader import load_dataset, load_mc_dict
from src.detection.keyword_detector import KeywordDetector
from src.training.metrics import evaluate_detection, evaluate_pipeline
from src.split_inference import resolve_split_mc_ids


def print_error_analysis(test: pd.DataFrame, test_detected: list, test_split_preds: list, mc_dict: dict) -> None:
    test_err = test.copy()
    test_err["pred_split"] = test_split_preds
    test_err["pred_shouldSplit"] = [len(s) > 0 for s in test_split_preds]
    test_err["detected"] = test_detected

    test_err["error_type"] = "correct"
    test_err.loc[(~test_err["shouldSplit"]) & (test_err["pred_shouldSplit"]), "error_type"] = "false_positive"
    test_err.loc[(test_err["shouldSplit"]) & (~test_err["pred_shouldSplit"]), "error_type"] = "false_negative"
    mask_ws = (
        (test_err["shouldSplit"]) &
        (test_err["pred_shouldSplit"]) &
        (test_err["targetSplitMcIds"].apply(set) != test_err["pred_split"].apply(set))
    )
    test_err.loc[mask_ws, "error_type"] = "wrong_set"

    error_counts = test_err["error_type"].value_counts()
    n_total = len(test_err)
    n_correct = error_counts.get("correct", 0)
    n_fp = error_counts.get("false_positive", 0)
    n_fn = error_counts.get("false_negative", 0)
    n_ws = error_counts.get("wrong_set", 0)

    print("\n" + "=" * 60)
    print("АНАЛИЗ ОШИБОК")
    print("=" * 60)
    print(f"  correct:         {n_correct}/{n_total} ({n_correct/n_total:.1%})")
    print(f"  false_positive:  {n_fp}")
    print(f"  false_negative:  {n_fn}")
    print(f"  wrong_set:       {n_ws}")

    # breakdown по caseType
    if "caseType" in test_err.columns:
        print("\n--- По caseType ---")
        ct_errors = test_err.groupby(["caseType", "error_type"]).size().unstack(fill_value=0)
        ct_errors["total"] = ct_errors.sum(axis=1)
        ct_errors["error_rate"] = (1 - ct_errors.get("correct", 0) / ct_errors["total"]).round(3)
        print(ct_errors.sort_values("error_rate", ascending=False).to_string())

    # примеры ошибок
    for err_type in ["false_positive", "false_negative", "wrong_set"]:
        examples = test_err[test_err["error_type"] == err_type]
        if len(examples) == 0:
            print(f"\n=== {err_type.upper()}: нет ошибок! ===")
            continue
        print(f"\n=== {err_type.upper()} ({len(examples)} всего) ===")
        for _, row in examples.iterrows():
            print(f"  itemId: {row.itemId} | caseType: {row.get('caseType', 'N/A')}")
            print(f"  source: {row.sourceMcTitle} ({row.sourceMcId})")
            print(f"  detected: {row.detected}")
            print(f"  true split: {row.targetSplitMcIds}")
            print(f"  pred split: {row.pred_split}")
            print(f"  text: {row.description}")
            print()


def train() -> None:
    mc_dict = load_mc_dict()
    df = load_dataset()

    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")

    embedder = Embedder()
    embedder.load_cache(df["description"].unique().tolist())

    detector = KeywordDetector(mc_dict)
    train_detected = [detector.detect(r.description) for _, r in train.iterrows()]
    val_detected = [detector.detect(r.description) for _, r in val.iterrows()]
    test_detected = [detector.detect(r.description) for _, r in test.iterrows()]

    det_test = evaluate_detection(test, test_detected, "detection_test")
    det_val = evaluate_detection(val, val_detected, "detection_val")
    print(f"Detection test: {det_test}")
    print(f"Detection val:  {det_val}")

    should_split_head = ShouldSplitHead(embedder)
    should_split_head.fit(train, train_detected, val, val_detected)

    classifier = SplitClassifier(mc_dict, embedder)
    X_train, y_train = classifier.build_dataset(train, train_detected)
    X_val, y_val = classifier.build_dataset(val, val_detected)
    print(f"Features: {X_train.shape[1]}")

    classifier.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        val_df=val,
        val_detected=val_detected,
    )

    model_path = ARTIFACTS_DIR / "split_classifier.pkl"
    classifier.save(model_path)

    test_split_preds = [
        resolve_split_mc_ids(
            description=row.description,
            candidates=[mc for mc in test_detected[i] if mc != row.sourceMcId],
            source_mc_id=row.sourceMcId,
            classifier=classifier,
            should_split_head=should_split_head,
            detected_mc_ids=test_detected[i],
        )
        for i, (_, row) in enumerate(test.iterrows())
    ]

    final_res = evaluate_pipeline(test, test_split_preds, name="final_pipeline")
    print("=" * 60)
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ НА TEST")
    print("=" * 60)
    print(f"  shouldSplit_accuracy: {final_res['shouldSplit_accuracy']:.4f}")
    print(f"  split_precision:     {final_res['split_precision']:.4f}")
    print(f"  split_recall:        {final_res['split_recall']:.4f}")
    print(f"  split_f1:            {final_res['split_f1']:.4f}")

    print_error_analysis(test, test_detected, test_split_preds, mc_dict)


if __name__ == "__main__":
    train()