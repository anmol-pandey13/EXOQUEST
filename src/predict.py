"""ExoQuest: single entry point for scoring candidates with the trained model.

Today the input is a downloaded TOI table or a user CSV. Later, live
observations only need to be converted into a DataFrame with the same columns
(see `data_loader.FEATURE_COLUMNS`) and passed to `predict_candidates`.
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from src.data_loader import FEATURE_COLUMNS, get_project_root, standardize_toi_table
from src.preprocessing import INT_TO_CLASS

MODEL_PATH = get_project_root() / "models" / "exoquest_pipeline.joblib"


def load_model(path: Optional[Path] = None):
    path = Path(path) if path else MODEL_PATH
    if not path.is_file():
        raise FileNotFoundError(f"No trained model at {path}. Run 'python -m src.train' first.")
    return joblib.load(path)


def predict_candidates(df: pd.DataFrame, pipeline=None) -> pd.DataFrame:
    """Score candidates. Accepts raw TOI-style columns; derived ones are added.

    Returns the input rows plus `predicted_disposition`, one probability column
    per class and `confidence_pct`.
    """
    pipeline = pipeline or load_model()
    data = standardize_toi_table(df)
    missing = [c for c in FEATURE_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    proba = pipeline.predict_proba(data[FEATURE_COLUMNS])
    out = data.copy()
    out["predicted_disposition"] = [INT_TO_CLASS[i] for i in np.argmax(proba, axis=1)]
    for i, name in INT_TO_CLASS.items():
        out[f"prob_{name.lower().replace(' ', '_')}"] = np.round(proba[:, i], 4)
    out["confidence_pct"] = np.round(proba.max(axis=1) * 100, 1)
    return out
