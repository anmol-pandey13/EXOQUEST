from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "lightcurves" / "target_manifest.csv"


def test_curated_library_has_eight_unique_tic_targets():
    manifest = pd.read_csv(MANIFEST)
    assert len(manifest) == 8
    assert manifest["tic_id"].nunique() == 8
    assert manifest["target_name"].notna().all()
    assert manifest["file_name"].str.endswith(".csv").all()


def test_no_synthetic_offline_demo_is_bundled():
    assert not (ROOT / "data" / "lightcurves" / "offline_demo_lightcurve.csv").exists()


def test_lightcurve_library_paths_are_local_and_confined():
    manifest = pd.read_csv(MANIFEST)
    library = (ROOT / "data" / "lightcurves" / "library").resolve()
    for filename in manifest["file_name"]:
        path = (library / str(filename)).resolve()
        assert library in path.parents
