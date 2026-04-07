import pandas as pd

from src.classification.embedder import Embedder
from src.classification.split_classifier import SplitClassifier
from src.config import (
    ARTIFACTS_DIR,
    SPLIT_CLASSIFIER_EMBED_ONLY,
    SPLIT_EMBED_PCA_N_COMPONENTS,
    SPLIT_FALLBACK_MAX_CANDIDATES,
    SPLIT_INFERENCE_MODE,
)
from src.data.loader import load_dataset, load_mc_dict
from src.detection.keyword_detector import KeywordDetector
from src.metrics import evaluate_detection, evaluate_pipeline
from src.split_inference import resolve_split_mc_ids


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

    # классификатор (кандидаты = выход детектора, как на инференсе)
    classifier = SplitClassifier(mc_dict, embedder)
    X_train, y_train = classifier.build_dataset(train, train_detected)
    X_val, y_val = classifier.build_dataset(val, val_detected)
    print(f"Features: {X_train.shape[1]} (detector-aligned pairs)")
    if SPLIT_CLASSIFIER_EMBED_ONLY:
        print(
            "Внимание: SPLIT_CLASSIFIER_EMBED_ONLY — у кандидатов одного объявления "
            "одинаковый эмбеддинг; без one-hot кандидата модель не различает микрокатегории."
        )
    if SPLIT_EMBED_PCA_N_COMPONENTS:
        print(
            f"PCA на блоке эмбеддинга: до {SPLIT_EMBED_PCA_N_COMPONENTS} компонент "
            "(после StandardScaler; one-hot и ctx без PCA)."
        )
    else:
        print("PCA на блоке эмбеддинга: выключено (в конфиге None или 0).")

    classifier.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        val_df=val,
        val_detected=val_detected,
    )

    classifier.print_onehot_and_ctx_importance()

    # сохранение
    model_path = ARTIFACTS_DIR / "split_classifier.pkl"
    classifier.save(model_path)

    # итоговые метрики на test (как в RncPipeline.predict)
    print(
        f"SPLIT_INFERENCE_MODE={SPLIT_INFERENCE_MODE!r} "
        f"SPLIT_FALLBACK_MAX_CANDIDATES={SPLIT_FALLBACK_MAX_CANDIDATES!r}"
    )
    test_split_preds = [
        resolve_split_mc_ids(
            SPLIT_INFERENCE_MODE,
            description=row.description,
            candidates=[mc for mc in test_detected[i] if mc != row.sourceMcId],
            source_mc_id=row.sourceMcId,
            classifier=classifier,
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