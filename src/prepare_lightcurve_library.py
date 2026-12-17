"""Prepare ExoQuest's offline library of real TESS light curves from MAST.

Run once on a machine with internet access:
    python -m src.prepare_lightcurve_library

The dashboard never silently substitutes synthetic data. This script downloads
one public TESS light curve per curated TIC target and writes normalized CSVs
under data/lightcurves/library/. The manifest records sector, row count and
retrieval status. A failed target is reported and can be retried later.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "lightcurves" / "target_manifest.csv"
LIBRARY = ROOT / "data" / "lightcurves" / "library"
sys.path.insert(0, str(ROOT))


def download_one(tic_id: int):
    try:
        import lightkurve as lk
    except ImportError as exc:
        raise RuntimeError("Lightkurve is not installed. Run: python -m pip install -r requirements.txt") from exc

    target = f"TIC {int(tic_id)}"
    search = lk.search_lightcurve(target, mission="TESS", author="SPOC")
    if len(search) == 0:
        search = lk.search_lightcurve(target, mission="TESS")
    if len(search) == 0:
        raise RuntimeError("MAST returned no public TESS light-curve products for this TIC.")

    # Prefer the first available product; the exact sector is saved in the manifest.
    last_error = None
    for i in range(min(len(search), 8)):
        try:
            lc = search[i].download()
            if lc is None:
                continue
            # Preserve the source timestamps; normalize flux for comparable plotting.
            lc = lc.remove_nans().normalize()
            times = np.asarray(lc.time.value, dtype=float)
            flux = np.asarray(lc.flux.value, dtype=float)
            good = np.isfinite(times) & np.isfinite(flux) & (flux > 0)
            frame = pd.DataFrame({"time": times[good], "relative_flux": flux[good]})
            frame = frame.sort_values("time").drop_duplicates("time").reset_index(drop=True)
            if len(frame) < 20:
                continue
            table = getattr(search, "table", None)
            sector = ""
            author = ""
            if table is not None and len(table) > i:
                row = table[i]
                for key in ("sequence_number", "sequence"):
                    if key in table.colnames:
                        try:
                            sector = str(int(row[key]))
                            break
                        except Exception:
                            pass
                if "author" in table.colnames:
                    author = str(row["author"])
            return frame, sector, author
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Found MAST products, but could not load a usable light curve: {last_error}")


def main():
    parser = argparse.ArgumentParser(description="Download ExoQuest's curated real TESS light-curve library.")
    parser.add_argument("--force", action="store_true", help="Redownload targets even if their CSV already exists.")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N targets (for testing).")
    args = parser.parse_args()
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Target manifest not found: {MANIFEST}")
    LIBRARY.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST, dtype={"tic_id": "int64"})
    if args.limit > 0:
        manifest = manifest.head(args.limit)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    succeeded, failed, skipped = 0, 0, 0
    all_manifest = pd.read_csv(MANIFEST, dtype={"tic_id": "int64"})
    for _, target in manifest.iterrows():
        tic_id = int(target["tic_id"])
        out_path = LIBRARY / str(target["file_name"])
        print(f"\n[{target['target_name']} | TIC {tic_id}]", flush=True)
        if out_path.is_file() and not args.force:
            try:
                existing = pd.read_csv(out_path)
                if len(existing) >= 20 and {"time", "relative_flux"}.issubset(existing.columns):
                    mask = all_manifest["tic_id"].astype(int) == tic_id
                    all_manifest.loc[mask, "points"] = str(len(existing))
                    all_manifest.loc[mask, "status"] = "ready"
                    all_manifest.loc[mask, "error"] = ""
                    print(f"Already prepared ({len(existing):,} points); skipping.")
                    skipped += 1
                    continue
            except Exception:
                pass
        try:
            frame, sector, author = download_one(tic_id)
            frame.to_csv(out_path, index=False)
            mask = all_manifest["tic_id"].astype(int) == tic_id
            all_manifest.loc[mask, "sector"] = sector
            all_manifest.loc[mask, "points"] = str(len(frame))
            all_manifest.loc[mask, "downloaded_utc"] = now
            all_manifest.loc[mask, "status"] = "ready"
            all_manifest.loc[mask, "error"] = ""
            print(f"Saved {len(frame):,} real observations from MAST ({author or 'public TESS product'}; sector {sector or 'not listed'}): {out_path.name}")
            succeeded += 1
        except Exception as exc:
            mask = all_manifest["tic_id"].astype(int) == tic_id
            all_manifest.loc[mask, "status"] = "download_failed"
            all_manifest.loc[mask, "error"] = str(exc)[:500]
            print(f"FAILED: {exc}")
            failed += 1
    all_manifest.to_csv(MANIFEST, index=False)
    print(f"\nLibrary preparation finished: {succeeded} downloaded, {skipped} already present, {failed} failed.")
    if failed:
        print("Retry failed targets with: python -m src.prepare_lightcurve_library --force")
        raise SystemExit(1)
    print("You can now run the dashboard offline; it loads these bundled CSV files without contacting MAST.")


if __name__ == "__main__":
    main()
