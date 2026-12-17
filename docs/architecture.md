# ExoQuest: System Architecture & Data Flow Design

## 1. Executive Architecture Summary

**ExoQuest** is an end-to-end Machine Learning and Astrophysical Data Science pipeline designed to classify transiting exoplanet signals into three primary dispositions:
1. `CONFIRMED`
2. `CANDIDATE`
3. `FALSE POSITIVE`

The system is constructed with a modular, decoupled architecture where data ingestion, physics-informed feature derivation, leakage-free preprocessing, multi-model benchmarking, and interactive deployment operate as independent, reusable components.

---

## 2. End-to-End System Pipeline

```mermaid
flowchart TD
    subgraph Data_Layer ["1. Data Ingestion Layer"]
        A["NASA Exoplanet Archive TAP<br/>(TESS Project Candidates / TOI table)"] -->|"python -m src.fetch_tess"| B["data/raw/tess_toi_raw.csv"]
        B --> C["Data Loader & Schema Validator<br/>(src/data_loader.py)"]
        M["Curated real TESS light curves<br/>(MAST, pre-downloaded)" ] --> R
    end

    subgraph Preprocessing_Layer ["2. Data Transformation & Feature Engineering"]
        C --> D["Data Cleaning & Integrity Checks<br/>(clean_dataset)"]
        D --> E["Feature / Target / Metadata Split<br/>(Prevents Target Leakage)"]
        E --> F["Stratified, star-grouped (TIC ID) Split 80/20<br/>(split_data)"]
        F --> G["Median Imputation (SimpleImputer)"]
        G --> H["Astronomical Feature Engineer<br/>(Rp/Rs, Duty Cycle, Stellar Density, Duration Ratio)"]
        H --> I["Robust Feature Scaling (RobustScaler)"]
    end

    subgraph Modeling_Layer ["3. ML Training & Model Selection"]
        I --> J["Candidate Model Benchmarking"]
        J --> K["Logistic Regression (Baseline)"]
        J --> L["Random Forest Classifier (Ensemble)"]
        J --> M["Gradient Boosting Classifier (Boosting)"]
        K & L & M --> N["Grouped CV model selection on training partition"]
        N --> O["Unified Production Pipeline Assembly<br/>(Preprocessing + Best Classifier)"]
        O --> P["Serialized Pipeline (models/exoquest_pipeline.joblib)"]
        O --> Q["Evaluation Metrics (models/model_metrics.json)"]
    end

    subgraph Serving_Layer ["4. Application & Serving Interface"]
        P & Q --> R["Streamlit Interactive Dashboard<br/>(app/streamlit_app.py)"]
        R --> S["Single Candidate Real-Time Analysis"]
        R --> T["Batch CSV Upload & Classification"]
        R --> U["Interactive Plotly Astrophysical EDA"]
        R --> V["Diagnostic Confusion Matrix & Metrics"]
    end
```

---

## 3. Detailed Component Breakdown

### A. Data Acquisition Layer (`src/fetch_tess.py`)
- **Source:** The NASA Exoplanet Archive *TESS Project Candidates* (TOI) table, downloaded unmodified through the archive's public TAP service.
- **Labels:** TFOPWG follow-up dispositions are mapped to three classes: `CP`/`KP` → `CONFIRMED`, `PC`/`APC` → `CANDIDATE`, `FP`/`FA` → `FALSE POSITIVE`. TOIs with a missing or unknown code are dropped for training and never guessed.
- **Derived inputs:** Stellar mass from $M_* = g R_*^2 / G$, semi-major axis from Kepler's third law, and depth significance (depth / depth error) are computed in `standardize_toi_table`.
- **Not available in TOI:** impact parameter, inclination, eccentricity and model SNR are not in the TOI table, so they are not used.

### B. Ingestion and Schema Validation (`src/data_loader.py`)
- **Validation Rules:** Verifies the presence of the 14 numerical input features (11 raw TOI columns + 3 derived), checks that the target column strictly adheres to the three valid classes, and verifies metadata columns (`toi`, `tid`).
- **Path Abstraction:** Uses dynamic project root discovery (`get_project_root()`), eliminating machine-dependent hardcoded absolute paths.

### C. Preprocessing & Leakage-Free Pipeline (`src/preprocessing.py`)
- **Leakage Prevention:** Metadata (`toi`, `tid`) is excluded from feature matrices. Preprocessing transformers (imputer, scaler) are fitted strictly on the training partition ($X_{train}$) and only transform the test partition ($X_{test}$). The split is grouped by TIC ID so sibling TOIs of a multi-planet star never sit on both sides of the split.
- **Target Encoding:** Bidirectional mapping (`CLASS_TO_INT` and `INT_TO_CLASS`):
  - `CONFIRMED`: 0
  - `CANDIDATE`: 1
  - `FALSE POSITIVE`: 2
- **Stratified Partitioning:** Stratified 80/20 train/test split preserving the exact 50% False Positive, 25% Confirmed, and 25% Candidate class proportions.

### D. Physics-Informed Feature Engineering (`src/features.py`)
The transformer `AstronomicalFeatureEngineer` derives 7 physical quantities:
1. `feat_rp_over_rs`: Dimensionless planet-to-star radius ratio $R_p / (R_* \times 109.125)$.
2. `feat_depth_consistency`: Ratio of observed photometric depth to expected geometric depth $(R_p / R_*)^2 \times 10^6$.
3. `feat_duty_cycle`: Fractional orbit duration spent in transit $\frac{T_{dur}}{24 \cdot P}$.
4. `feat_stellar_density`: Host star density proxy $\rho_* \propto M_* / R_*^3$.
5. `feat_snr_per_transit`: Model SNR normalized across expected 4-year transit events.
6. `feat_chord_factor`: Geometric chord shortening $\sqrt{\max(0, 1 - b^2)}$.
7. `feat_log_insol`: Logarithmic insolation flux $\log_{10}(S + 0.1)$.

### E. Model Benchmark & Selection (`src/model.py` & `src/train.py`)
Three distinct algorithms are benchmarked on the identical preprocessed feature set:
1. **Logistic Regression:** Linear decision boundaries with L2 regularization and balanced class weighting.
2. **Random Forest:** Non-linear decision trees with bootstrap aggregation and balanced subsampling.
3. **Gradient Boosting:** Sequential gradient-boosted decision trees optimizing multiclass deviance.

**Selection Criterion:** The champion model is selected primarily on **Macro F1-Score**, ensuring equal prioritization across all three classes regardless of class imbalance.

### F. Application & Inference (`app/streamlit_app.py`)
The unified scikit-learn `Pipeline` encapsulates both preprocessing and the trained classifier:
```text
Raw Input DataFrame (16 features) 
       ↓
SimpleImputer 
       ↓
AstronomicalFeatureEngineer 
       ↓
RobustScaler 
       ↓
Classifier (Predict & Predict_Proba)
```
This enables the Streamlit application to accept unscaled, raw astronomical parameters directly from the user or from an uploaded batch CSV without manual feature preprocessing in the application layer.

---

## 4. Known Limitations of the TESS Labels

1. **CANDIDATE is "unresolved", not a physical class.** Many `PC` rows will later become `CP` or `FP`; expect most confusion around this class.
2. **Follow-up selection bias.** `CONFIRMED` and `FALSE POSITIVE` labels exist mainly for targets that received follow-up (brighter, deeper, easier). The model partly learns *which TOIs get followed up*.
3. **Radius is derived from depth.** TOI planet radii are computed from depth and stellar radius, so `feat_depth_consistency` is close to 1 by construction and carries little independent information.
4. **Missing values are common** (insolation, equilibrium temperature, stellar parameters); median imputation is used.
5. **Catalog drift.** The TOI table is updated continuously; re-run `python -m src.fetch_tess` and `python -m src.train`, and record the download date with any reported metrics.
