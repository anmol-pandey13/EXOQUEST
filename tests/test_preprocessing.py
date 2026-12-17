"""ExoQuest tests: TESS loading, label mapping, derived physics, features,
leakage-safe splitting and end-to-end fit/predict.

All tests run on a small mock in the TOI schema (see conftest.py), so they
need no network access and no downloaded catalog.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.data_loader import (
    DISPOSITION_MAP,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    TARGET_CLASSES,
    TARGET_COLUMN,
    RAW_TARGET_COLUMN,
    derive_semi_major_axis,
    derive_stellar_mass,
    load_raw_data,
    standardize_toi_table,
    validate_schema,
)
from src.features import AstronomicalFeatureEngineer
from src.preprocessing import (
    CLASS_TO_INT,
    INT_TO_CLASS,
    build_preprocessing_pipeline,
    clean_dataset,
    separate_features_and_target,
    split_data,
)


@pytest.fixture(scope="module")
def dataset(mock_toi_csv) -> pd.DataFrame:
    return load_raw_data(mock_toi_csv)


def test_load_and_schema(dataset):
    assert len(dataset) > 100
    ok, errors = validate_schema(dataset, require_target=True, require_metadata=True)
    assert ok, errors


def test_schema_detects_missing_column(dataset):
    ok, errors = validate_schema(dataset.drop(columns=["pl_orbper"]))
    assert not ok and any("pl_orbper" in e for e in errors)


def test_disposition_mapping(dataset):
    assert set(DISPOSITION_MAP.values()) == set(TARGET_CLASSES)
    assert set(dataset[TARGET_COLUMN].unique()) <= set(TARGET_CLASSES)
    df = standardize_toi_table(
        pd.DataFrame({RAW_TARGET_COLUMN: [" cp", "KP", "PC", "APC", "FP", "FA", None, "XX"]})
    )
    assert df[TARGET_COLUMN].tolist()[:6] == [
        "CONFIRMED", "CONFIRMED", "CANDIDATE", "CANDIDATE", "FALSE POSITIVE", "FALSE POSITIVE",
    ]
    assert df[TARGET_COLUMN].iloc[6:].isna().all()  # unknown codes are not guessed


def test_unlabeled_rows_dropped_by_default(mock_toi_csv, tmp_path):
    raw = pd.read_csv(mock_toi_csv)
    raw.loc[:9, RAW_TARGET_COLUMN] = np.nan
    p = tmp_path / "t.csv"
    raw.to_csv(p, index=False)
    assert len(load_raw_data(p)) == len(raw) - 10
    assert len(load_raw_data(p, labeled_only=False, validate=False)) == len(raw)


def test_derived_physics_sanity():
    # Sun: log g = 4.438, R = 1 Rsun -> M ~ 1 Msun
    m = derive_stellar_mass(pd.Series([4.438]), pd.Series([1.0]))
    assert m.iloc[0] == pytest.approx(1.0, rel=0.02)
    # 1 year around 1 Msun -> 1 AU
    a = derive_semi_major_axis(pd.Series([365.25]), pd.Series([1.0]))
    assert a.iloc[0] == pytest.approx(1.0, rel=1e-6)


def test_no_target_or_metadata_in_features():
    assert TARGET_COLUMN not in FEATURE_COLUMNS
    assert RAW_TARGET_COLUMN not in FEATURE_COLUMNS
    for c in METADATA_COLUMNS:
        assert c not in FEATURE_COLUMNS


def test_feature_engineering(dataset):
    X = dataset[FEATURE_COLUMNS]
    out = AstronomicalFeatureEngineer().fit_transform(X.fillna(X.median()))
    new = AstronomicalFeatureEngineer.ENGINEERED_NAMES
    assert out.shape[1] == len(FEATURE_COLUMNS) + len(new)
    for c in new:
        assert np.isfinite(out[c]).all(), c


def test_pipeline_handles_nans(dataset):
    X, _, _ = separate_features_and_target(dataset)
    assert X.isna().any().any()  # real data has holes
    out = build_preprocessing_pipeline().fit_transform(X)
    assert not np.isnan(np.asarray(out)).any()
    assert not np.isinf(np.asarray(out)).any()


def test_pipeline_survives_all_nan_column(dataset):
    X, _, _ = separate_features_and_target(dataset)
    X = X.copy()
    X["pl_trandep_snr"] = np.nan  # e.g. user-uploaded CSV with no error column
    out = build_preprocessing_pipeline().fit_transform(X)
    assert out.shape[1] == len(FEATURE_COLUMNS) + len(AstronomicalFeatureEngineer.ENGINEERED_NAMES)


def test_cleaning_removes_duplicates_and_nonphysical():
    base = {c: 1.0 for c in FEATURE_COLUMNS}
    rows = [dict(base), dict(base), {**base, "pl_orbper": -5.0}, {**base, "pl_rade": -1.0}]
    out = clean_dataset(pd.DataFrame(rows))
    assert len(out) == 1


def test_group_split_keeps_stars_together(dataset):
    X, y, meta = separate_features_and_target(dataset)
    Xtr, Xte, ytr, yte = split_data(X, y, groups=meta["tid"], test_size=0.2)
    assert set(meta.loc[Xtr.index, "tid"]).isdisjoint(set(meta.loc[Xte.index, "tid"]))
    assert 0.12 < len(Xte) / len(X) < 0.30
    assert set(ytr.unique()) == set(yte.unique()) == set(TARGET_CLASSES)


def test_label_mappings():
    for cls in TARGET_CLASSES:
        assert INT_TO_CLASS[CLASS_TO_INT[cls]] == cls


def test_end_to_end_fit_predict(dataset):
    from sklearn.ensemble import HistGradientBoostingClassifier

    X, y, meta = separate_features_and_target(dataset)
    Xtr, Xte, ytr, yte = split_data(X, y, groups=meta["tid"])
    pipe = Pipeline([
        ("preprocessing", build_preprocessing_pipeline()),
        ("classifier", HistGradientBoostingClassifier(max_iter=30, random_state=0)),
    ])
    pipe.fit(Xtr, ytr.map(CLASS_TO_INT))
    proba = pipe.predict_proba(Xte)
    assert proba.shape == (len(Xte), 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_predict_candidates_accepts_raw_toi_rows(dataset, mock_toi_csv):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from src.predict import predict_candidates

    X, y, _ = separate_features_and_target(dataset)
    pipe = Pipeline([
        ("preprocessing", build_preprocessing_pipeline()),
        ("classifier", HistGradientBoostingClassifier(max_iter=20, random_state=0)),
    ]).fit(X, y.map(CLASS_TO_INT))
    raw = pd.read_csv(mock_toi_csv).head(5)  # raw archive-style columns, no derived ones
    out = predict_candidates(raw, pipe)
    assert set(out["predicted_disposition"]) <= set(TARGET_CLASSES)
    assert {"prob_confirmed", "prob_candidate", "prob_false_positive", "confidence_pct"} <= set(out.columns)


def test_lightcurve_csv_normalization_and_screening():
    from src.transit_stream import detect_transit_like_dips, normalize_lightcurve_frame
    time = np.arange(100, dtype=float)
    flux = np.ones(100)
    flux[48:53] = 0.995
    raw = pd.DataFrame({"TIME": time, "PDCSAP_FLUX": flux * 1000})
    frame = normalize_lightcurve_frame(raw)
    assert list(frame.columns) == ["time", "relative_flux"]
    assert len(frame) == 100
    result = detect_transit_like_dips(frame.iloc[:53])
    assert result["points_seen"] == 53
    assert result["event_active"] is True
    assert result["status"] == "Possible transit-like dip"


def test_lightcurve_csv_rejects_missing_columns():
    from src.transit_stream import normalize_lightcurve_frame
    with pytest.raises(ValueError, match="time column and a flux column"):
        normalize_lightcurve_frame(pd.DataFrame({"x": [1, 2], "y": [3, 4]}))
