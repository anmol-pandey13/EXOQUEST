# 🪐 ExoQuest: AI-Based Exoplanet Vetting on Real TESS Data

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Framework: Streamlit](https://img.shields.io/badge/framework-Streamlit-red.svg)](https://streamlit.io/)
[![ML: Scikit--Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)

ExoQuest now has two explicitly separated components: (1) a machine-learning baseline that predicts historical **TESS Objects of Interest (TOI) catalog dispositions** from catalog parameters, and (2) a streaming-style screen that replays real public TESS light curves and flags possible transit-like dips. The first task uses labels from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) to predict:
- **`CONFIRMED`** planet (TFOPWG `CP`, `KP`)
- **`CANDIDATE`** (TFOPWG `PC`, `APC`)
- **`FALSE POSITIVE`** (TFOPWG `FP`, `FA`)

> **Data:** the bundled historical TOI catalog and real TESS light curves retrieved from MAST. The light-curve stream is a replay of archived observations, not live satellite telemetry. The dip screen is a transparent heuristic, not a validated planet-confirmation model.

---

## 📌 Table of Contents
- [Project Description](#-project-description)
- [Problem Statement & Objectives](#-problem-statement--objectives)
- [System Architecture](#-system-architecture)
- [Repository Structure](#-repository-structure)
- [Dataset Details](#-dataset-details)
- [Machine Learning Methodology](#-machine-learning-methodology)
- [Evaluation & Benchmark Results](#-evaluation--benchmark-results)
- [Interactive Streamlit Dashboard](#-interactive-streamlit-dashboard)
- [Installation & Quickstart](#-installation--quickstart)
- [Running Tests](#-running-tests)
- [Limitations & Future Scope](#-limitations--future-scope)
- [Scientific Disclaimer](#-scientific-disclaimer)

---

## 🔭 Project Description
The search for extrasolar planets via spaceborne transit missions (such as Kepler, K2, and TESS) produces vast numbers of periodic light-curve dips. However, the majority of detected transit signals are **astrophysical or instrumental false alarms**—primarily eclipsing binary stars, grazing eclipses, and background blends.

**ExoQuest** contains two separate workflows. The catalog workflow predicts historical TOI dispositions from catalog parameters using a supervised ML model. The light-curve workflow replays public TESS observations from MAST and screens for sustained transit-like flux dips. The replay is not live satellite telemetry, and its first-stage detector is a transparent heuristic rather than a validated or trained planet classifier.

---

## 🎯 Problem Statement & Objectives
Given transit and host-star parameters for a TOI, predict its TFOPWG follow-up disposition.

- Use **real observational catalog data** only.
- Avoid leakage: preprocessing is fit on train only, and the split is **grouped by TIC ID** so sibling TOIs of one star never straddle train/test.
- Engineer physics-based catalog features and benchmark Logistic Regression, Random Forest and Gradient Boosting using grouped cross-validation on training data only.
- Keep the held-out test partition out of model selection and use it only for final evaluation.
- Separately replay real light-curve measurements and screen for possible transit-like dips.

---

## 📂 Repository Structure

```text
ExoQuest/
├── app/streamlit_app.py        # Dashboard
├── data/raw/                   # tess_toi_raw.csv (downloaded, git-ignored)
├── data/processed/             # Train/test splits (generated, git-ignored)
├── docs/                       # architecture.md
├── models/                     # Trained pipeline + metrics (generated)
├── notebooks/                  # EDA, preprocessing, features, evaluation
├── src/
│   ├── fetch_tess.py           # Download TOI table from NASA Exoplanet Archive
│   ├── data_loader.py          # Standardization, label mapping, validation
│   ├── features.py             # Physics-based feature engineering
│   ├── preprocessing.py        # Cleaning, grouped split, pipeline
│   ├── model.py / train.py     # Benchmarking + training
│   └── evaluate.py             # Metrics + single-candidate analysis
└── tests/                      # Offline tests (schema mock, no network)
```

---

## 📊 Dataset Details

**Source:** NASA Exoplanet Archive, *TESS Project Candidates* (`toi` table), one row per TOI.

**Input features (14):**
- Transit / planet: `pl_orbper`, `pl_trandurh`, `pl_trandep`, `pl_rade`, `pl_eqt`, `pl_insol`
- Host star: `st_teff`, `st_rad`, `st_logg`, `st_tmag`, `st_dist`
- Derived at load time: `st_mass` (from log g and radius), `pl_sma` (Kepler's 3rd law), `pl_trandep_snr` (depth / depth error)

**Not used** (not in the TOI table): impact parameter, inclination, eccentricity, model SNR.

**Label mapping:** `CP`,`KP` → CONFIRMED · `PC`,`APC` → CANDIDATE · `FP`,`FA` → FALSE POSITIVE. TOIs with no disposition are excluded from training.

**Engineered features (8):** `feat_rp_over_rs`, `feat_depth_consistency`, `feat_duty_cycle`, `feat_stellar_density`, `feat_duration_ratio` (observed vs. expected duration for a circular orbit), `feat_log_period`, `feat_log_depth`, `feat_log_insol`.

---

## 📈 Evaluation

Run training to populate real metrics (they are written to `models/model_metrics.json` and shown in the dashboard):
```bash
python -m src.train
```
Expect most errors around `CANDIDATE`, which means "unresolved" in the catalog. Record the catalog download date alongside any reported numbers, since the TOI table changes continuously.

---

## 🖥️ Dashboard
1. **Overview:** explains the difference between catalog disposition prediction and light-curve screening.
2. **TESS signal replay:** choose one of eight curated TIC targets in the sidebar. ExoQuest loads the target's real light curve from `data/lightcurves/library/` and replays the observations at the selected interval. There is no synthetic fallback. Prepare the real-data library once with `python -m src.prepare_lightcurve_library`; after preparation, target selection and replay work offline. An optional CSV upload remains available under the sidebar's advanced library section.
3. **Catalog model & evaluation:** held-out catalog metrics and an optional catalog-parameter prediction. These predictions are explicitly not transit-detection outputs. The sidebar can check for TOI catalog updates automatically every seven days or on demand; if an update fails, the existing local catalog is preserved.

## 🔄 Offline light-curve replay and future detector work
The one-time preparation script retrieves public TESS products through Lightkurve/MAST and stores normalized observation sequences locally. The dashboard replays these saved observations without contacting MAST. During replay, `src/transit_stream.py` screens flux for sustained negative excursions using a rolling-median baseline and robust noise estimate. This is a first-stage heuristic: it does not establish periodicity, calculate a calibrated false-alarm probability, or confirm a planet. A scientifically stronger follow-up would train and validate an injection/recovery transit detector and add periodic transit fitting.

---

## 🚀 Installation & Quickstart

### 1. Clone & Set Up Environment
```bash
# Clone the repository
git clone https://github.com/your-username/ExoQuest.git
cd ExoQuest

# Create and activate virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Download the real TESS TOI catalog
```bash
python -m src.fetch_tess
```
(If you are offline, download the "TESS Project Candidates" table as CSV from the archive and save it as `data/raw/tess_toi_raw.csv`.)

### 3. Train the catalog model
```bash
python -m src.train
```
This step selects a model using grouped cross-validation on the training partition, then evaluates the selected model once on the held-out test partition.

### 4. Prepare the real light-curve library (required once)
```bash
python -m src.prepare_lightcurve_library
```
Run this on a computer with internet access. It downloads one public TESS light curve for each target in `data/lightcurves/target_manifest.csv` from MAST and saves normalized observations under `data/lightcurves/library/`. Check the summary and resolve any failed targets before the demonstration. If you want to test one target first, use `python -m src.prepare_lightcurve_library --limit 1`.

### 5. Launch the Streamlit Dashboard
```bash
python -m streamlit run app/streamlit_app.py
```
In the sidebar, choose a target such as TOI-700 — TIC 150428135 and click **Load selected light curve**. The dashboard reads the prepared local file; it does not issue a live MAST request during the demonstration. Choose Start/Resume to reveal one observation at each selected interval. If needed, an advanced CSV upload accepts a time column and a flux column (`pdcsap_flux`, `flux`, or `relative_flux`).

---

## 🧪 Running Tests
ExoQuest includes automated unit and integration tests using `pytest`:
```bash
python -m pytest tests/ -v
```

---

## ⚠️ Limitations & Future Scope
- **Labels are uncertain.** `CANDIDATE` means *unresolved*; many will later flip to confirmed or false positive.
- **Follow-up selection bias.** Confirmed / false-positive labels are concentrated on targets that got follow-up, so the model partly learns follow-up priority.
- **Radius is derived from depth** in the TOI table, so `feat_depth_consistency` is near 1 by construction.
- **Transit detector limitations:** the streaming screen is a rule-based first stage, not a trained transit classifier. The library preparation script retrieves public data from MAST; only files successfully downloaded and validated are ready for offline replay. A future step is to train and evaluate a dedicated detector using injection/recovery tests and independent light curves.
- **Class imbalance.** Consider class weights tuning, per-class thresholds, or PR-AUC for `CONFIRMED`.

---

## 📜 Scientific Disclaimer
> Predictions reproduce catalog triage decisions and are **not** discovery claims or a substitute for follow-up vetting.

---

## Presentation day
1. Once, with internet: `python -m pip install -r requirements.txt` (the saved model needs scikit-learn 1.8.0).
2. From the project root: `python -m streamlit run app/streamlit_app.py`. No internet is needed after step 1.
3. In the replay tab, keep TOI-102 selected and press **Jump to next dip**.
4. Do not run `python -m src.train` or `python -m src.fetch_tess`: the bundled catalogue is newer than the report's snapshot, so the results would change.
