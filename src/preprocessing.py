"""ExoQuest: Data Preprocessing and Leakage-Free Pipeline Module.

Handles missing-value imputation, data validation, stratified train/test
splitting, feature scaling, and end-to-end preprocessing pipelines ensuring
zero data leakage between training and evaluation splits.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler

from src.data_loader import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_CLASSES,
    TARGET_COLUMN,
    load_raw_data,
)
from src.features import AstronomicalFeatureEngineer

RANDOM_STATE = 42

# Explicit mapping for reproducibility and consistency across modules
CLASS_TO_INT: Dict[str, int] = {
    "CONFIRMED": 0,
    "CANDIDATE": 1,
    "FALSE POSITIVE": 2,
}
INT_TO_CLASS: Dict[int, str] = {v: k for k, v in CLASS_TO_INT.items()}


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Perform data cleaning on the raw DataFrame.

    - Drops exact duplicates.
    - Strips whitespace from string columns.
    - Filters out impossible physical values (e.g., negative periods or radii).
    """
    cleaned = df.copy()

    # Drop duplicates if any
    cleaned = cleaned.drop_duplicates()

    # Strip whitespace from target if present
    if TARGET_COLUMN in cleaned.columns and cleaned[TARGET_COLUMN].dtype == "object":
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(str).str.strip()

    # Physical validity filtering (NaNs are kept; the imputer handles them)
    for col in ("pl_orbper", "pl_rade", "st_rad", "pl_trandep", "pl_trandurh"):
        if col in cleaned.columns:
            cleaned = cleaned[cleaned[col].isna() | (cleaned[col] > 0)]

    return cleaned.reset_index(drop=True)


def separate_features_and_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[pd.DataFrame]]:
    """Separate input features, target disposition, and metadata columns.

    Prevents target leakage and excludes non-physical identifier metadata.

    Returns
    -------
    X : pd.DataFrame
        Input astronomical features.
    y : Optional[pd.Series]
        Target class series (if present).
    metadata : Optional[pd.DataFrame]
        Metadata columns (kepid, kepoi_name) if present.
    """
    X = df[FEATURE_COLUMNS].copy()

    y = None
    if TARGET_COLUMN in df.columns:
        y = df[TARGET_COLUMN].copy()

    meta_cols_present = [col for col in METADATA_COLUMNS if col in df.columns]
    metadata = df[meta_cols_present].copy() if meta_cols_present else None

    return X, y, metadata


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    groups: Optional[pd.Series] = None,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified, group-aware train/test split.

    Multi-planet TESS systems share a host star (TIC ID). Splitting by row
    would put sibling TOIs on both sides and leak stellar properties, so when
    `groups` is given, whole stars are kept on one side. Approximates
    `test_size` by taking one fold of a StratifiedGroupKFold.
    """
    n_splits = max(2, int(round(1.0 / test_size)))
    if groups is None:
        groups = pd.Series(np.arange(len(X)), index=X.index)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups.values))
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


def build_preprocessing_pipeline() -> Pipeline:
    """Construct an end-to-end scikit-learn preprocessing pipeline.

    Steps:
    1. SimpleImputer(strategy='median') - Imputes missing numerical values
    2. AstronomicalFeatureEngineer(keep_original=True) - Computes physical ratios & proxies
    3. RobustScaler() - Robust to astronomical outliers (outlier-resilient scaling)
    """
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.set_output(transform="pandas")

    engineer = AstronomicalFeatureEngineer(keep_original=True)

    scaler = RobustScaler()

    pipeline = Pipeline(
        steps=[
            ("imputer", imputer),
            ("feature_engineer", engineer),
            ("scaler", scaler),
        ]
    )
    return pipeline


def prepare_processed_data(
    raw_csv_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_splits: bool = True,
) -> Dict[str, Union[pd.DataFrame, pd.Series, np.ndarray, Pipeline]]:
    """Complete data preparation routine: load, clean, split, fit pipeline on

    train set, transform train & test sets, and optionally save to disk.
    """
    raw_df = load_raw_data(raw_csv_path)
    cleaned_df = clean_dataset(raw_df)

    X, y, meta = separate_features_and_target(cleaned_df)
    if y is None:
        raise ValueError("Cannot prepare training data without target column.")

    groups = meta["tid"] if (meta is not None and "tid" in meta.columns) else None
    X_train, X_test, y_train, y_test = split_data(X, y, groups=groups)

    # Encode target labels as integers
    y_train_encoded = y_train.map(CLASS_TO_INT).values
    y_test_encoded = y_test.map(CLASS_TO_INT).values

    # Fit pipeline strictly on training data
    pipeline = build_preprocessing_pipeline()
    X_train_processed = pipeline.fit_transform(X_train)
    X_test_processed = pipeline.transform(X_test)

    # Get feature names after feature engineering
    feature_names = pipeline.named_steps["feature_engineer"].get_feature_names_out()

    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)

    if save_splits:
        out_path = Path(output_dir) if output_dir else Path(__file__).resolve().parent.parent / "data" / "processed"
        out_path.mkdir(parents=True, exist_ok=True)

        X_train_df.to_csv(out_path / "X_train.csv", index=False)
        X_test_df.to_csv(out_path / "X_test.csv", index=False)
        pd.DataFrame({"disposition": y_train, "encoded": y_train_encoded}).to_csv(
            out_path / "y_train.csv", index=False
        )
        pd.DataFrame({"disposition": y_test, "encoded": y_test_encoded}).to_csv(
            out_path / "y_test.csv", index=False
        )

        joblib.dump(pipeline, out_path / "preprocessing_pipeline.joblib")
        print(f"Processed splits and pipeline successfully saved to: {out_path}")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_train_encoded": y_train_encoded,
        "y_test_encoded": y_test_encoded,
        "groups_train": groups.loc[X_train.index].values if groups is not None else X_train.index.values,
        "groups_test": groups.loc[X_test.index].values if groups is not None else X_test.index.values,
        "X_train_processed": X_train_df,
        "X_test_processed": X_test_df,
        "pipeline": pipeline,
        "feature_names": feature_names,
    }


if __name__ == "__main__":
    result = prepare_processed_data(save_splits=True)
    print("\n--- Preprocessing Pipeline Summary ---")
    print(f"Training samples: {len(result['X_train_processed'])}")
    print(f"Testing samples: {len(result['X_test_processed'])}")
    print(f"Processed feature count: {result['X_train_processed'].shape[1]}")
    print(f"Features: {list(result['feature_names'])}")
