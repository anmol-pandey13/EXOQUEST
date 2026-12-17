"""Shared fixtures.

IMPORTANT: `mock_toi_csv` builds a small *schema fixture* in the NASA TOI
column layout so the tests run offline and in CI. It is NOT training data and
is never written to data/. Real training data comes from `python -m src.fetch_tess`.
"""

import numpy as np
import pandas as pd
import pytest


def make_mock_toi(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    codes = rng.choice(["CP", "KP", "PC", "APC", "FP", "FA"], size=n, p=[0.1, 0.1, 0.45, 0.1, 0.22, 0.03])
    is_fp = np.isin(codes, ["FP", "FA"])

    period = 10 ** rng.uniform(-0.3, 2.0, n)
    srad = rng.uniform(0.3, 1.6, n)
    logg = rng.uniform(4.0, 4.9, n)
    rade = np.where(is_fp, rng.uniform(8, 60, n), 10 ** rng.uniform(0, 1.2, n))
    depth = (rade / (srad * 109.125)) ** 2 * 1e6 * rng.uniform(0.9, 1.1, n)

    df = pd.DataFrame(
        {
            "toi": 100 + np.arange(n) + 0.01,
            "tid": rng.integers(1, n // 2, n),  # repeats => multi-planet hosts
            "tfopwg_disp": codes,
            "pl_orbper": period,
            "pl_trandurh": 1.0 + 2.0 * period ** 0.33 * rng.uniform(0.7, 1.3, n),
            "pl_trandep": depth,
            "pl_trandeperr1": depth * rng.uniform(0.05, 0.5, n),
            "pl_rade": rade,
            "pl_eqt": rng.uniform(300, 2000, n),
            "pl_insol": 10 ** rng.uniform(-0.5, 3.5, n),
            "st_teff": rng.uniform(3300, 6800, n),
            "st_rad": srad,
            "st_logg": logg,
            "st_tmag": rng.uniform(8, 14, n),
            "st_dist": rng.uniform(20, 800, n),
        }
    )
    # realistic holes
    for col in ["pl_eqt", "pl_insol", "st_logg", "st_dist", "pl_trandeperr1"]:
        df.loc[rng.random(n) < 0.05, col] = np.nan
    return df


@pytest.fixture(scope="session")
def mock_toi_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("toi") / "mock_toi.csv"
    make_mock_toi().to_csv(path, index=False)
    return path
