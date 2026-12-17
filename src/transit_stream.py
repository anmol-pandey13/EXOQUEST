"""Real TESS light-curve retrieval and incremental transit-like dip screening.

This is a transparent, rule-based first-stage detector, not a trained planet
classifier. It flags sustained flux dips for human review. A dip is not proof of
a transit or an exoplanet; vetting needs periodicity, systematics checks, and
follow-up data.
"""
from __future__ import annotations
import re
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "lightcurves"


def normalize_lightcurve_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize a user/Mast light-curve table to time and relative_flux columns."""
    lower = {str(c).strip().lower(): c for c in frame.columns}
    time_col = next((lower[k] for k in ("time", "btjd", "bjd", "time_bjd") if k in lower), None)
    flux_col = next((lower[k] for k in ("pdcsap_flux", "flux", "relative_flux", "normalized_flux", "sap_flux") if k in lower), None)
    if time_col is None or flux_col is None:
        raise ValueError("Light-curve CSV needs a time column and a flux column (e.g. time, pdcsap_flux).")
    out = pd.DataFrame({"time": pd.to_numeric(frame[time_col], errors="coerce"),
                        "flux": pd.to_numeric(frame[flux_col], errors="coerce")})
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out = out[out["flux"] > 0].sort_values("time").drop_duplicates("time").reset_index(drop=True)
    if len(out) < 20:
        raise ValueError(f"Only {len(out)} valid observations found; at least 20 are needed for screening.")
    # Robust normalization; preserves relative dips, avoids a hard dependency on Lightkurve.
    med = float(out["flux"].median())
    if not np.isfinite(med) or med <= 0:
        raise ValueError("Could not determine a positive flux baseline.")
    out["relative_flux"] = out["flux"] / med
    return out[["time", "relative_flux"]]


def fetch_tess_lightcurve(target: str, sector: Optional[int] = None, author: str = "SPOC") -> pd.DataFrame:
    """Fetch a publicly available TESS light curve via Lightkurve/MAST and cache it."""
    try:
        import lightkurve as lk
    except ImportError as exc:
        raise RuntimeError("Light-curve retrieval requires Lightkurve. Run: pip install lightkurve") from exc
    target = target.strip()
    if not target:
        raise ValueError("Enter a TIC ID or other target identifier.")
    search = lk.search_lightcurve(target, mission="TESS", author=author, sector=sector)
    if len(search) == 0:
        # Some targets have no SPOC products; try any public TESS light-curve product.
        search = lk.search_lightcurve(target, mission="TESS", sector=sector)
    if len(search) == 0:
        raise RuntimeError(f"MAST returned no public TESS light curves for {target!r}. Try a TIC ID or another sector.")
    collection = search.download_all()
    if collection is None or len(collection) == 0:
        raise RuntimeError("MAST search returned products, but none could be downloaded.")
    stitched = collection.stitch(corrector_func=lambda x: x.normalize())
    stitched = stitched.remove_nans()
    # Prefer PDCSAP if the product provides it; Lightkurve's stitched flux is normalized above.
    frame = pd.DataFrame({"time": np.asarray(stitched.time.value, dtype=float),
                          "relative_flux": np.asarray(stitched.flux.value, dtype=float)})
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna().sort_values("time").reset_index(drop=True)
    frame = frame[frame["relative_flux"] > 0]
    if len(frame) < 20:
        raise RuntimeError("Downloaded light curve has too few valid points for screening.")
    # normalize again consistently and cache with source metadata in the filename only
    frame["relative_flux"] /= frame["relative_flux"].median()
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", target).strip("_") or "target"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CACHE_DIR / f"{safe}_tess_lightcurve.csv", index=False)
    return frame


def detect_transit_like_dips(history: pd.DataFrame, min_points: int = 2) -> dict:
    """Screen current prefix for sustained negative flux excursions.

    The local baseline uses a centered rolling median; noise is estimated with
    MAD of residuals. Only sustained low points near the end are called an
    active event, reducing one-point cosmic-ray alerts. This is a heuristic.
    """
    if history is None or len(history) < 20:
        return {"status": "Collecting baseline", "event_active": False, "depth_ppm": None,
                "threshold_sigma": None, "noise_ppm": None, "points_seen": 0 if history is None else len(history)}
    flux = pd.to_numeric(history["relative_flux"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    if len(flux) < 20:
        return {"status": "Collecting baseline", "event_active": False, "depth_ppm": None,
                "threshold_sigma": None, "noise_ppm": None, "points_seen": len(flux)}
    window = min(101, max(9, (len(flux) // 8) * 2 + 1))
    if window % 2 == 0:
        window += 1
    baseline_series = pd.Series(flux).rolling(window=window, center=False, min_periods=max(5, window//3)).median().shift(1)
    baseline = baseline_series.bfill().ffill().to_numpy()
    residual = flux - baseline
    med_resid = np.median(residual)
    mad = np.median(np.abs(residual - med_resid))
    noise = max(1.4826 * float(mad), 1e-6)
    threshold = max(5.0 * noise, 3e-4)
    below = residual < -threshold
    recent = below[-5:]
    active = int(recent.sum()) >= min_points and bool(below[-1])
    deepest = float(max(0.0, -np.min(residual[-5:])))
    depth_ppm = deepest * 1e6 if deepest > 0 else 0.0
    status = "Possible transit-like dip" if active else "No sustained dip at current point"
    return {"status": status, "event_active": active, "depth_ppm": round(depth_ppm, 1),
            "threshold_sigma": round(float(np.max(np.abs(residual[-5:])) / noise), 2),
            "noise_ppm": round(noise * 1e6, 1), "points_seen": len(flux)}
