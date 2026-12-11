"""Carga de datos y utilidades de entrega para Name That LLM."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def load_train(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(data_dir / "train.csv")


def load_test(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(data_dir / "test.csv")


def write_submission(ids, preds, labels, path: Path = ROOT / "submission.parquet") -> pd.DataFrame:
    """Escribe submission.parquet (columnas id, model) y valida el formato."""
    sub = pd.DataFrame({"id": list(ids), "model": list(preds)})
    assert list(sub.columns) == ["id", "model"]
    assert sub["id"].is_unique, "ids duplicados"
    assert sub["model"].notna().all(), "predicciones nulas"
    bad = set(sub["model"]) - set(labels)
    assert not bad, f"etiquetas no válidas: {bad}"
    sub.to_parquet(path, index=False)
    return sub
