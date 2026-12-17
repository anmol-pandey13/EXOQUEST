"""ExoQuest: Model Evaluation and Candidate Interpretation Module.

Provides comprehensive diagnostic metrics:
- Multiclass Confusion Matrix
- Per-class Precision, Recall, F1
- Macro and Weighted Scores
- Feature Importance extraction
- Single Candidate prediction, confidence scoring, and interpretable rationale.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.preprocessing import INT_TO_CLASS, TARGET_CLASSES


def compute_evaluation_metrics(
    y_true: Union[np.ndarray, pd.Series, List[int]],
    y_pred: Union[np.ndarray, pd.Series, List[int]],
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute complete suite of multiclass evaluation metrics."""
    if class_names is None:
        class_names = TARGET_CLASSES

    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "class_names": class_names,
    }


def extract_feature_importance(
    pipeline: Pipeline,
    feature_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Extract and sort feature importances from a trained tree-based model pipeline."""
    classifier = pipeline.named_steps["classifier"]

    # Check for feature names from the preprocessing step
    if feature_names is None:
        if "preprocessing" in pipeline.named_steps:
            prep = pipeline.named_steps["preprocessing"]
            if "feature_engineer" in prep.named_steps:
                feature_names = prep.named_steps["feature_engineer"].get_feature_names_out()

    importances = None
    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        # For logistic regression: mean absolute coefficient across classes
        importances = np.mean(np.abs(classifier.coef_), axis=0)
    else:
        # Use permutation importance or feature importances from an estimator
        from sklearn.inspection import permutation_importance
        # Do not fabricate feature importance for estimators that expose none.
        importances = None

    if importances is not None and feature_names is not None and len(importances) == len(feature_names):
        df = pd.DataFrame(
            {"Feature": feature_names, "Importance": importances}
        ).sort_values(by="Importance", ascending=False).reset_index(drop=True)
        return df

    return pd.DataFrame(columns=["Feature", "Importance"])


def analyze_single_candidate(
    pipeline: Pipeline,
    candidate_features: pd.DataFrame,
) -> Dict[str, Any]:
    """Perform inference and interpretable analysis on a single candidate row.

    Parameters
    ----------
    pipeline : Pipeline
        Trained end-to-end model pipeline.
    candidate_features : pd.DataFrame
        Single-row DataFrame of raw features matching FEATURE_COLUMNS.

    Returns
    -------
    Dict[str, Any]
        Prediction, confidence, class probabilities, and interpretability factors.
    """
    probs = pipeline.predict_proba(candidate_features)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = INT_TO_CLASS[pred_idx]
    confidence = float(probs[pred_idx])

    prob_dict = {INT_TO_CLASS[i]: round(float(probs[i]) * 100, 2) for i in range(len(probs))}

    # Basic physical sanity checks and interpretable factors
    row = candidate_features.iloc[0]
    prad = float(row.get("pl_rade", 0))
    depth = float(row.get("pl_trandep", 0))
    snr = row.get("pl_trandep_snr", np.nan)
    snr = float(snr) if pd.notna(snr) else None

    factors = []
    if prad > 22.0:
        factors.append(f"Excessive apparent radius ({prad:.1f} R_earth) indicative of a stellar eclipsing companion.")
    elif prad <= 4.0:
        factors.append(f"Planetary-sized radius ({prad:.2f} R_earth) consistent with terrestrial/super-Earth or sub-Neptune.")

    if depth > 20000.0:
        factors.append(f"Extremely deep transit ({depth:,.0f} ppm) strongly suggests stellar eclipse rather than planetary transit.")
    elif 0 < depth < 3000.0:
        factors.append(f"Transit depth ({depth:,.0f} ppm) typical of planetary occultation.")

    if snr is not None:
        if snr < 5.0:
            factors.append(f"Low depth significance (depth/error = {snr:.1f}) near the detection threshold.")
        elif snr > 20.0:
            factors.append(f"Robust transit signal (depth/error = {snr:.1f}).")

    return {
        "predicted_class": pred_class,
        "confidence_pct": round(confidence * 100, 2),
        "class_probabilities_pct": prob_dict,
        "interpretation_factors": factors,
    }


if __name__ == "__main__":
    from src.data_loader import load_raw_data, FEATURE_COLUMNS
    model_path = Path(__file__).resolve().parent.parent / "models" / "exoquest_pipeline.joblib"
    if model_path.is_file():
        pipe = joblib.load(model_path)
        raw = load_raw_data()
        sample = raw[FEATURE_COLUMNS].iloc[[0]]
        res = analyze_single_candidate(pipe, sample)
        print("Sample Analysis Result:")
        print(f"Predicted Class: {res['predicted_class']}")
        print(f"Confidence: {res['confidence_pct']}%")
        print(f"Probabilities: {res['class_probabilities_pct']}")
        print("Factors:", res['interpretation_factors'])
    else:
        print(f"Model file not found at {model_path}. Train the model first.")
