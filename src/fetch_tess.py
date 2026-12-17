"""ExoQuest: download the real TESS TOI catalog from the NASA Exoplanet Archive.

Usage:
    python -m src.fetch_tess            # writes data/raw/tess_toi_raw.csv
    python -m src.fetch_tess --out path/to/file.csv

Uses the archive's public TAP service (no API key). If you are offline or the
service is down, download the "TESS Project Candidates" table manually as CSV
from https://exoplanetarchive.ipac.caltech.edu/ and save it to
data/raw/tess_toi_raw.csv.
"""

import argparse
import urllib.parse
import urllib.request
from pathlib import Path

from src.data_loader import get_default_raw_data_path

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TOI_QUERY = "select * from toi"


def fetch_toi_table(out_path: Path, timeout: int = 120) -> Path:
    """Download the full TOI table as CSV and save it unmodified."""
    params = urllib.parse.urlencode({"query": TOI_QUERY, "format": "csv"})
    url = f"{TAP_URL}?{params}"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(url, headers={"User-Agent": "ExoQuest/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read()

    if not payload.strip():
        raise RuntimeError("Archive returned an empty response.")
    out_path.write_bytes(payload)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the TESS TOI table.")
    parser.add_argument("--out", type=Path, default=get_default_raw_data_path())
    args = parser.parse_args()

    path = fetch_toi_table(args.out)
    n_lines = sum(1 for _ in path.open("rb")) - 1
    print(f"Saved {n_lines} TOI rows to {path}")


if __name__ == "__main__":
    main()
