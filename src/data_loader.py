"""ExoQuest: TESS data loading, standardization and schema validation.

Source of truth is the **NASA Exoplanet Archive TESS Project Candidates (TOI)
table**, which holds one row per TESS Object of Interest together with the
TFOPWG follow-up disposition. Download it with ``python -m src.fetch_tess``.

This module:
  * reads the raw TOI CSV (NASA Exoplanet Archive column names, with best-effort
    support for the ExoFOP export),
  * maps TFOPWG dispositions onto the three ExoQuest classes,
  * derives quantities the TOI table does not ship (stellar mass, semi-major
    axis, depth SNR) from published columns using standard physics,
  * validates the schema.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #

# Raw columns taken straight from the TOI table.
RAW_FEATURE_COLUMNS: List[str] = [
    "pl_orbper",      # orbital period [days]
    "pl_trandurh",    # transit duration [hours]
    "pl_trandep",     # transit depth [ppm]
    "pl_rade",        # planet radius [Earth radii]
    "pl_eqt",         # equilibrium temperature [K]
    "pl_insol",       # insolation flux [Earth flux]
    "st_teff",        # stellar effective temperature [K]
    "st_rad",         # stellar radius [Solar radii]
    "st_logg",        # stellar surface gravity [log10 cm/s^2]
    "st_tmag",        # TESS magnitude
    "st_dist",        # distance [pc]
]

# Columns derived in `standardize_toi_table` (not in the raw TOI table).
DERIVED_INPUT_COLUMNS: List[str] = [
    "st_mass",        # stellar mass [Solar masses] from logg + radius
    "pl_sma",         # semi-major axis [AU] from Kepler's 3rd law
    "pl_trandep_snr", # depth / depth uncertainty (NaN if no error column)
]

FEATURE_COLUMNS: List[str] = RAW_FEATURE_COLUMNS + DERIVED_INPUT_COLUMNS

# Identifier columns (never used as model inputs).
METADATA_COLUMNS: List[str] = ["toi", "tid"]

# Target
RAW_TARGET_COLUMN: str = "tfopwg_disp"
TARGET_COLUMN: str = "disposition"
TARGET_CLASSES: List[str] = ["CONFIRMED", "CANDIDATE", "FALSE POSITIVE"]

# TFOPWG disposition codes -> ExoQuest classes
#   CP  confirmed planet            KP  known planet
#   PC  planet candidate            APC ambiguous planet candidate
#   FP  false positive              FA  false alarm
DISPOSITION_MAP: Dict[str, str] = {
    "CP": "CONFIRMED",
    "KP": "CONFIRMED",
    "PC": "CANDIDATE",
    "APC": "CANDIDATE",
    "FP": "FALSE POSITIVE",
    "FA": "FALSE POSITIVE",
}

# Best-effort aliases for the ExoFOP-TESS "TOI" CSV export.
EXOFOP_ALIASES: Dict[str, str] = {
    "TOI": "toi",
    "TIC ID": "tid",
    "TFOPWG Disposition": "tfopwg_disp",
    "Period (days)": "pl_orbper",
    "Duration (hours)": "pl_trandurh",
    "Depth (ppm)": "pl_trandep",
    "Depth (ppm) err": "pl_trandeperr1",
    "Planet Radius (R_Earth)": "pl_rade",
    "Planet Equil Temp (K)": "pl_eqt",
    "Planet Insolation (Earth flux)": "pl_insol",
    "Stellar Eff Temp (K)": "st_teff",
    "Stellar Radius (R_Sun)": "st_rad",
    "Stellar log(g) (cm/s^2)": "st_logg",
    "TESS Mag": "st_tmag",
    "Stellar Distance (pc)": "st_dist",
}

# Physical constants (cgs)
_G_CGS = 6.674e-8
_M_SUN_G = 1.989e33
_R_SUN_CM = 6.957e10


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


def get_default_raw_data_path() -> Path:
    """Default location of the raw TESS TOI table (written by `src.fetch_tess`)."""
    return get_project_root() / "data" / "raw" / "tess_toi_raw.csv"


def check_dataset_exists(file_path: Optional[Union[str, Path]] = None) -> bool:
    """Return True if the dataset file exists and is a regular file."""
    path = Path(file_path) if file_path else get_default_raw_data_path()
    return path.is_file()


# --------------------------------------------------------------------------- #
# Standardization
# --------------------------------------------------------------------------- #

def derive_stellar_mass(st_logg: pd.Series, st_rad: pd.Series) -> pd.Series:
    """Stellar mass [M_sun] from surface gravity and radius: M = g R^2 / G."""
    g = np.power(10.0, pd.to_numeric(st_logg, errors="coerce"))
    r_cm = pd.to_numeric(st_rad, errors="coerce") * _R_SUN_CM
    return (g * r_cm ** 2) / (_G_CGS * _M_SUN_G)


def derive_semi_major_axis(period_days: pd.Series, st_mass: pd.Series) -> pd.Series:
    """Semi-major axis [AU] from Kepler's third law: a^3 = M P^2 (AU, yr, M_sun)."""
    p_yr = pd.to_numeric(period_days, errors="coerce") / 365.25
    return np.cbrt(st_mass * p_yr ** 2)


def standardize_toi_table(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a raw TOI table into the ExoQuest schema.

    - renames ExoFOP-style headers to archive names,
    - maps the TFOPWG disposition to `disposition` (rows with an unknown or
      missing code get NaN, they are *not* guessed),
    - derives `st_mass`, `pl_sma`, `pl_trandep_snr`,
    - coerces all feature columns to numeric.
    """
    out = df.rename(columns={k: v for k, v in EXOFOP_ALIASES.items() if k in df.columns}).copy()

    if RAW_TARGET_COLUMN in out.columns:
        codes = out[RAW_TARGET_COLUMN].astype("string").str.strip().str.upper()
        out[TARGET_COLUMN] = codes.map(DISPOSITION_MAP)

    for col in RAW_FEATURE_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if {"st_logg", "st_rad"} <= set(out.columns):
        out["st_mass"] = derive_stellar_mass(out["st_logg"], out["st_rad"])
    if {"pl_orbper", "st_mass"} <= set(out.columns):
        out["pl_sma"] = derive_semi_major_axis(out["pl_orbper"], out["st_mass"])

    if {"pl_trandep", "pl_trandeperr1"} <= set(out.columns):
        err = pd.to_numeric(out["pl_trandeperr1"], errors="coerce").abs()
        out["pl_trandep_snr"] = out["pl_trandep"] / err.where(err > 0)
    elif "pl_trandep_snr" not in out.columns:
        out["pl_trandep_snr"] = np.nan

    return out


# --------------------------------------------------------------------------- #
# Validation / summary
# --------------------------------------------------------------------------- #

def validate_schema(
    df: pd.DataFrame,
    require_target: bool = True,
    require_metadata: bool = False,
) -> Tuple[bool, List[str]]:
    """Validate that the DataFrame has the expected columns and classes."""
    errors: List[str] = []

    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        errors.append(f"Missing required feature columns: {missing_features}")

    if require_target:
        if TARGET_COLUMN not in df.columns:
            errors.append(f"Missing target column: '{TARGET_COLUMN}'")
        else:
            invalid = set(df[TARGET_COLUMN].dropna().unique()) - set(TARGET_CLASSES)
            if invalid:
                errors.append(f"Target contains unrecognized classes: {invalid}")

    if require_metadata:
        missing_meta = [c for c in METADATA_COLUMNS if c not in df.columns]
        if missing_meta:
            errors.append(f"Missing metadata columns: {missing_meta}")

    return len(errors) == 0, errors


def get_data_summary(df: pd.DataFrame) -> Dict[str, Union[int, Dict[str, int], Dict[str, float]]]:
    """Structural summary: shape, missingness, class balance."""
    missing_counts = df.isna().sum().to_dict()
    missing_pct = {k: round(v / len(df) * 100, 2) for k, v in missing_counts.items() if v > 0}
    summary = {
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "missing_columns_count": len(missing_pct),
        "missing_percentages": missing_pct,
    }
    if TARGET_COLUMN in df.columns:
        summary["class_distribution"] = df[TARGET_COLUMN].value_counts().to_dict()
    return summary


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_raw_data(
    file_path: Optional[Union[str, Path]] = None,
    validate: bool = True,
    labeled_only: bool = True,
) -> pd.DataFrame:
    """Load the TESS TOI table, standardize it and (optionally) validate it.

    Parameters
    ----------
    file_path : path to a TOI CSV. Defaults to data/raw/tess_toi_raw.csv.
    validate : run schema validation.
    labeled_only : drop TOIs without a usable TFOPWG disposition (needed for
        training). Pass False to keep them, e.g. to score unvetted TOIs.
    """
    path = Path(file_path) if file_path else get_default_raw_data_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"TESS TOI table not found at: {path}. Run 'python -m src.fetch_tess' first."
        )

    # comment='#' handles the metadata header of web-UI downloads from the archive
    raw = pd.read_csv(path, comment="#")
    df = standardize_toi_table(raw)

    if labeled_only:
        if TARGET_COLUMN not in df.columns:
            raise ValueError(f"No '{RAW_TARGET_COLUMN}' column found; cannot build labels.")
        df = df[df[TARGET_COLUMN].notna()].reset_index(drop=True)

    if validate:
        ok, errors = validate_schema(df, require_target=labeled_only)
        if not ok:
            raise ValueError(f"Schema validation failed: {'; '.join(errors)}")

    return df


if __name__ == "__main__":
    data_path = get_default_raw_data_path()
    print(f"Project root: {get_project_root()}")
    print(f"Checking dataset at: {data_path} ... Exists: {check_dataset_exists(data_path)}")
    if check_dataset_exists(data_path):
        data = load_raw_data(data_path)
        s = get_data_summary(data)
        print(f"Rows (labeled TOIs): {s['n_rows']}")
        print(f"Class distribution: {s.get('class_distribution')}")
        print(f"Missing %: {s['missing_percentages']}")
    else:
        print("Dataset not found. Run: python -m src.fetch_tess")
