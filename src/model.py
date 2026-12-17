"""Leakage-aware model selection for the catalog-disposition task.

All preprocessing is inside the estimator passed to cross-validation. Candidate
models are selected using grouped CV on the training partition only; the held-out
test partition is not used for selection.
"""
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.preprocessing import CLASS_TO_INT, INT_TO_CLASS, build_preprocessing_pipeline, prepare_processed_data

RANDOM_STATE = 42


def get_candidate_models() -> Dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1500, C=1.0, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_split=4,
            min_samples_leaf=2, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=150, max_depth=10, learning_rate=0.08,
            min_samples_leaf=15, class_weight="balanced", random_state=RANDOM_STATE),
    }


def _full_pipeline(classifier) -> Pipeline:
    return Pipeline([("preprocessing", build_preprocessing_pipeline()), ("classifier", classifier)])


def evaluate_models_cross_validation(X_train: pd.DataFrame, y_train_encoded: np.ndarray,
                                     groups=None, cv_folds: int = 5) -> pd.DataFrame:
    """Compare models using training-only CV, fitting preprocessing inside each fold."""
    if groups is not None and len(np.unique(groups)) >= cv_folds:
        cv = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
        split_iter = list(cv.split(X_train, y_train_encoded, groups=groups))
    else:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
        split_iter = list(cv.split(X_train, y_train_encoded))

    scoring = {"accuracy": "accuracy", "macro_f1": "f1_macro", "weighted_f1": "f1_weighted",
               "macro_precision": "precision_macro", "macro_recall": "recall_macro"}
    records = []
    for name, classifier in get_candidate_models().items():
        estimator = _full_pipeline(classifier)
        scores = cross_validate(estimator, X_train, y_train_encoded, cv=split_iter, scoring=scoring,
                                n_jobs=1, error_score="raise")
        records.append({"Model": name,
            "CV Accuracy (mean)": float(scores["test_accuracy"].mean()),
            "CV Macro Precision (mean)": float(scores["test_macro_precision"].mean()),
            "CV Macro Recall (mean)": float(scores["test_macro_recall"].mean()),
            "CV Macro F1 (mean)": float(scores["test_macro_f1"].mean()),
            "CV Macro F1 (std)": float(scores["test_macro_f1"].std()),
            "CV Weighted F1 (mean)": float(scores["test_weighted_f1"].mean()),
            "Fit Time (s)": float(scores["fit_time"].mean())})
    return pd.DataFrame(records).sort_values("CV Macro F1 (mean)", ascending=False).reset_index(drop=True)


def train_and_select_best_model(data_dict: Optional[Dict[str, Any]] = None) -> Tuple[Pipeline, str, pd.DataFrame, Dict[str, Any]]:
    """Select using training-only CV, then fit winner on all training rows."""
    if data_dict is None:
        data_dict = prepare_processed_data()
    X_train = data_dict["X_train"]
    y_train = data_dict["y_train_encoded"]
    groups = data_dict.get("groups_train")
    comparison = evaluate_models_cross_validation(X_train, y_train, groups=groups)
    best_name = comparison.iloc[0]["Model"]
    best_classifier = get_candidate_models()[best_name]
    pipeline = _full_pipeline(best_classifier)
    pipeline.fit(X_train, y_train)
    metadata = {"best_model_name": best_name, "n_train_samples": len(X_train),
        "n_test_samples": len(data_dict["X_test"]), "feature_names": list(data_dict["feature_names"]),
        "comparison_table": comparison.to_dict(orient="records"), "class_to_int": CLASS_TO_INT,
        "int_to_class": INT_TO_CLASS, "model_selection": "grouped cross-validation on training partition only",
        "test_set_used_for_selection": False}
    return pipeline, best_name, comparison, metadata


def save_trained_pipeline(pipeline: Pipeline, metadata: Dict[str, Any], models_dir: Optional[Path] = None) -> Path:
    if models_dir is None:
        models_dir = Path(__file__).resolve().parent.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "exoquest_pipeline.joblib"
    joblib.dump(pipeline, model_path)
    with (models_dir / "model_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return model_path


if __name__ == "__main__":
    data = prepare_processed_data()
    pipeline, name, comparison, metadata = train_and_select_best_model(data)
    print(comparison.to_string(index=False))
    print(f"Selected by training-only CV: {name}")
    save_trained_pipeline(pipeline, metadata)
