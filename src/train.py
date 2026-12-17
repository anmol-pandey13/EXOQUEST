"""Train catalog disposition model with selection/test separation."""
import json
from pathlib import Path
import joblib
import pandas as pd
from src.data_loader import FEATURE_COLUMNS, get_project_root
from src.evaluate import compute_evaluation_metrics, extract_feature_importance
from src.model import train_and_select_best_model
from src.preprocessing import CLASS_TO_INT, prepare_processed_data


def run_complete_training_pipeline() -> dict:
    root = get_project_root()
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    print("[1/4] Loading catalog and creating grouped train/test split...")
    data = prepare_processed_data(save_splits=True)
    print(f"Training objects/rows: {len(data['X_train']):,}; held-out test rows: {len(data['X_test']):,}")
    print("[2/4] Selecting model using grouped CV on training partition only...")
    pipeline, best_name, comparison, metadata = train_and_select_best_model(data)
    print(comparison.to_string(index=False))
    print(f"Selected: {best_name}")
    print("[3/4] Evaluating selected model once on held-out test partition...")
    y_pred = pipeline.predict(data["X_test"])
    metrics = compute_evaluation_metrics(data["y_test_encoded"], y_pred)
    for key in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"):
        print(f"Test {key}: {metrics[key]:.4f}")
    print("[4/4] Saving final pipeline and evaluation record...")
    importance = extract_feature_importance(pipeline)
    metadata.update({"evaluation_metrics": metrics,
        "feature_importances": importance.to_dict(orient="records"),
        "input_features": FEATURE_COLUMNS,
        "evaluation_protocol": "winner selected using grouped CV on training data; final test evaluated once",
        "test_set_used_for_selection": False})
    joblib.dump(pipeline, models_dir / "exoquest_pipeline.joblib")
    (models_dir / "model_metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model: {models_dir / 'exoquest_pipeline.joblib'}")
    print(f"Saved metrics: {models_dir / 'model_metrics.json'}")
    return metadata


if __name__ == "__main__":
    run_complete_training_pipeline()
