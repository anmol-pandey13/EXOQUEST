# Curated real TESS light-curve files

This directory is intentionally shipped without fabricated observations. From the project root, run `python -m src.prepare_lightcurve_library` on a computer with internet access to download the eight public light curves from MAST. The downloader writes normalized CSVs here. Once downloaded, keep these files with the project so the dashboard can replay them offline.
