"""Run the dip screen for every point of a light curve in one pass.

Gives the same answer as calling `detect_transit_like_dips` on each prefix
(same rolling baseline, MAD noise and threshold), but fast enough for replay.
"""
from __future__ import annotations
from bisect import bisect_left, insort

import numpy as np
import pandas as pd

from src.transit_stream import detect_transit_like_dips

WINDOW = 101
STEADY = 400  # from this many points the original window is fixed at 101


def _median(s: list) -> float:
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _kth_deviation(s: list, centre: float, split: int, k: int) -> float:
    """k-th smallest (0-based) of |x - centre| for a sorted list s."""
    n_left, n_right = split, len(s) - split
    left = lambda i: centre - s[split - 1 - i]
    right = lambda j: s[split + j] - centre
    lo, hi = max(0, k + 1 - n_right), min(k + 1, n_left)
    while lo < hi:
        i = (lo + hi) // 2
        if left(i) < right(k - i):
            lo = i + 1
        else:
            hi = i
    i, j = lo, k + 1 - lo
    return max(left(i - 1) if i else float("-inf"), right(j - 1) if j else float("-inf"))


def screen_all(frame: pd.DataFrame) -> dict:
    flux = frame["relative_flux"].to_numpy(float)
    n = len(flux)
    base = pd.Series(flux).rolling(WINDOW, min_periods=WINDOW // 3).median().shift(1).bfill()
    base = base.fillna(float(np.median(flux))).to_numpy()
    res = flux - base
    flag = np.zeros(n, dtype=bool)
    depth = np.zeros(n)
    threshold = np.full(n, np.nan)
    ordered: list = []
    for i in range(n):
        insort(ordered, res[i])
        size = i + 1
        if size < 20:
            continue
        if size < STEADY:
            out = detect_transit_like_dips(frame.iloc[:size])
            flag[i], depth[i] = out["event_active"], out["depth_ppm"]
            threshold[i] = max(5 * out["noise_ppm"] / 1e6, 3e-4)
            continue
        centre = _median(ordered)
        split = bisect_left(ordered, centre)
        mad = (_kth_deviation(ordered, centre, split, (size - 1) // 2)
               + _kth_deviation(ordered, centre, split, size // 2)) / 2
        limit = max(5 * max(1.4826 * mad, 1e-6), 3e-4)
        recent = res[i - 4:i + 1]
        flag[i] = recent[-1] < -limit and (recent < -limit).sum() >= 2
        depth[i] = max(0.0, -recent.min()) * 1e6
        threshold[i] = limit
    return {"flag": flag, "depth": depth, "baseline": base, "threshold": threshold}
