"""Ускорение тестов: полный val-grid в SplitClassifier.fit отключён."""

import pytest


@pytest.fixture(autouse=True)
def _disable_split_val_tune_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.config as cfg

    monkeypatch.setattr(cfg, "SPLIT_VAL_TUNE_PIPELINE", False)
