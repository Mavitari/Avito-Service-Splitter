import pandas as pd

from src.classification.embedder import Embedder
from src.classification.split_classifier import SplitClassifier
from src.config import ARTIFACTS_DIR
from src.data.loader import load_dataset, load_mc_dict
from src.detection.keyword_detector import KeywordDetector
from src.metrics import evaluate_detection, evaluate_pipeline


def train() -> None:
    # загрузка данных
    mc_dict = load_mc_dict()
    df = load_dataset()

    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")

    # эмбеддинги
    embedder = Embedder()
    embedder.load_cache(df["description"].unique().tolist())

    # детекция
    detector = KeywordDetector(mc_dict)
    train_detected = [detector.detect(r.description) for _, r in train.iterrows()]
    val_detected = [detector.detect(r.description) for _, r in val.iterrows()]
    test_detected = [detector.detect(r.description) for _, r in test.iterrows()]

    det_test = evaluate_detection(test, test_detected, "detection_test")
    det_val = evaluate_detection(val, val_detected, "detection_val")
    print(f"Detection test: {det_test}")
    print(f"Detection val:  {det_val}")

    # классификатор
    classifier = SplitClassifier(mc_dict, embedder)
    X_train, y_train = classifier.build_dataset(train)
    X_val, y_val = classifier.build_dataset(val)
    print(f"Features: {X_train.shape[1]}")

    classifier.fit(X_train, y_train, X_val, y_val)

    # сохранение
    model_path = ARTIFACTS_DIR / "split_classifier.pkl"
    classifier.save(model_path)

    # итоговые метрики на test
    test_split_preds = [
        classifier.predict(
            description=row.description,
            candidates=[mc for mc in test_detected[i] if mc != row.sourceMcId],
            source_mc_id=row.sourceMcId,
            n_total_categories=len(test_detected[i]),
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


if __name__ == "__main__":
    train()