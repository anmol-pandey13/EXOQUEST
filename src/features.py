"""ExoQuest: domain-specific feature engineering for TESS candidates.

Derived features (all computed from columns present in the TOI table):
1. feat_rp_over_rs:          Rp / R_star
2. feat_depth_consistency:   observed depth / geometric depth (Rp/Rs)^2
3. feat_duty_cycle:          transit duration / orbital period
4. feat_stellar_density:     M_star / R_star^3 (solar units)
5. feat_duration_ratio:      observed duration / expected central-transit duration
                             for a circular orbit around a star of that density
6. feat_log_period:          log10(period)
7. feat_log_depth:           log10(depth ppm)
8. feat_log_insol:           log10(insolation + 0.1)

Note: TOI planet radii are computed from the depth and stellar radius, so
`feat_depth_consistency` is expected to sit near 1 for most rows; it mainly
flags catalog entries where depth, radius or stellar parameters disagree.
"""

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

EARTH_PER_SOLAR_RADIUS = 109.125
# Central-transit duration of an Earth-Sun analog (hours), used to scale T0.
T0_EARTH_SUN_HOURS = 13.0


class AstronomicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer deriving physically motivated TESS features."""

    ENGINEERED_NAMES = [
        "feat_rp_over_rs",
        "feat_depth_consistency",
        "feat_duty_cycle",
        "feat_stellar_density",
        "feat_duration_ratio",
        "feat_log_period",
        "feat_log_depth",
        "feat_log_insol",
    ]

    def __init__(self, keep_original: bool = True):
        self.keep_original = keep_original
        self.engineered_feature_names: List[str] = list(self.ENGINEERED_NAMES)
        self.feature_names_out_: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y=None):
        base_cols = list(X.columns) if isinstance(X, pd.DataFrame) else [f"col_{i}" for i in range(X.shape[1])]
        self.feature_names_out_ = (
            base_cols + self.engineered_feature_names if self.keep_original else self.engineered_feature_names
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            from src.data_loader import FEATURE_COLUMNS
            cols = FEATURE_COLUMNS if X.shape[1] == len(FEATURE_COLUMNS) else [f"col_{i}" for i in range(X.shape[1])]
            df = pd.DataFrame(X, columns=cols)
        else:
            df = X.copy()

        period = np.maximum(df["pl_orbper"].values, 0.05)
        duration = np.maximum(df["pl_trandurh"].values, 0.05)
        depth = np.maximum(df["pl_trandep"].values, 1.0)
        prad = np.maximum(df["pl_rade"].values, 0.1)
        srad = np.maximum(df["st_rad"].values, 0.05)
        smass = np.maximum(df["st_mass"].values, 0.05)
        insol = np.maximum(df["pl_insol"].values, 0.01)

        rp_over_rs = prad / (srad * EARTH_PER_SOLAR_RADIUS)
        expected_depth = (rp_over_rs ** 2) * 1e6
        depth_consistency = depth / (expected_depth + 1.0)

        duty_cycle = duration / (period * 24.0)

        stellar_density = smass / (srad ** 3)  # solar units

        # T0 ~ 13 h * (P / 1 yr)^(1/3) * (rho / rho_sun)^(-1/3)
        expected_duration = T0_EARTH_SUN_HOURS * np.cbrt(period / 365.25) / np.cbrt(stellar_density)
        duration_ratio = duration / np.maximum(expected_duration, 1e-3)

        engineered = pd.DataFrame(
            {
                "feat_rp_over_rs": rp_over_rs,
                "feat_depth_consistency": depth_consistency,
                "feat_duty_cycle": duty_cycle,
                "feat_stellar_density": stellar_density,
                "feat_duration_ratio": duration_ratio,
                "feat_log_period": np.log10(period),
                "feat_log_depth": np.log10(depth),
                "feat_log_insol": np.log10(insol + 0.1),
            },
            index=df.index,
        )

        return pd.concat([df, engineered], axis=1) if self.keep_original else engineered

    def get_feature_names_out(self, input_features=None) -> List[str]:
        return self.feature_names_out_ if self.feature_names_out_ is not None else self.engineered_feature_names


def create_engineered_features(df: pd.DataFrame, keep_original: bool = True) -> pd.DataFrame:
    """Functional wrapper around the transformer."""
    return AstronomicalFeatureEngineer(keep_original=keep_original).fit_transform(df)
