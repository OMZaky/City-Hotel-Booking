# CSE382 Project Audit, Technical Notes & Development Roadmap

> **Purpose:** Living engineering notebook maintained in `docs/` to track all project requirements, audit findings, leakage/bug remarks, research benchmarks, architectural upgrades, and milestone progress. Updated continuously throughout development.
>
> **Last Updated:** 2026-12-07  
> **Active Branch:** `main` (merged from `feat/core-pipeline-and-linear-regression`)

---

## 1. Project Metadata & Deadlines

- **Course / Project:** CSE382 — End-to-End Machine Learning Project (City Hotel Booking Demand — `H2.csv`)
- **Repository:** `https://github.com/OMZaky/City-Hotel-Booking.git`
- **Specification Source:** `docs/CSE382_Project_Description_Milestones.pdf`
- **Shared Split Spec:** `reports/milestone1/prediction_and_split.md` & `docs/superpowers/plans/2026-11-02-shared-split.md`
- **Team Members (5):**
  - Amr Ahmed Hashem (`24P0417`)
  - Omar Ayman (`24P0267`)
  - Omar Akram (`24P0071`)
  - Omar Mohamed Khamis (`24P0117`)
  - Omar Mohamed Mahmoud (`24P0270`)
- **Key Deadlines:**
  - **Milestone 1:** Thursday, 5 November 2026 *(Completed)*
  - **Milestone 2 (Final Submission):** **Friday, 11 December 2026**
  - **Final Live Discussions:** **Friday, 18 – Thursday, 24 December 2026**
- **Grading Breakdown (100%):**
  - **Discussion (Individual):** 40%
  - **Report:** 20%
  - **Technical:** 40%
    - Data understanding, EDA, cleaning, and preprocessing: 5%
    - Regression pipeline, 3+ models, tuning, and evaluation: 6%
    - Classification pipeline, 3+ models, tuning, and evaluation: 6%
    - Clustering, 3+ algorithms, optimization, and interpretation: 5%
    - PCA and LDA experiments: 4%
    - Hyperparameter optimization and model comparison: 5%
    - Leakage prevention and experimental integrity: 4%
    - End-to-end application and saved inference pipeline: 3%
    - Code quality and reproducibility: 2%

---

## 2. Confirmed Project Decisions (2026-12-07)

1. **Feature & Split Contract:** Standardize **all** supervised models (Regression & Classification) strictly on the **18 booking-time features** and **chronological booking-date splits** (`train.csv`, `validation.csv`, `final_train.csv`, `test.csv`) from `reports/milestone1/prediction_and_split.md`.
2. **Execution Environment — Google Colab First:** All model training, hyperparameter tuning, PCA/LDA, and clustering experiments will be executed on **Google Colab** (with full local `.venv` compatibility). Code must remain compatible with both Colab (`Python 3.11/3.12`, `sklearn>=1.6`, optional CUDA GPU) and local (`Python 3.14`, `sklearn 1.9+`).
3. **Development Order — Notebooks First, Then `src/`:** Develop clean, Colab-ready notebooks inside one isolated folder (`notebooks/omar_zaky/`) first (keeping all teammates' notebooks untouched), run and validate them on Google Colab, and **then** port the finalized pipelines cleanly into `src/hotel_ml/tasks/`, `run_pipeline.py`, and `app.py`. All other directories (`configs/`, `src/hotel_ml/`, `artifacts/`, `outputs/`, `reports/`, `tests/`) use the clean, submission-ready standard layout.
4. **Model Comparison Policy:** Never edit or replace colleagues' notebooks; implement Omar's clean leakage-free versions of **all** colleagues' models + our chosen models + Neural Networks (MLP) + E-Means (pending exact algorithm confirmation: EM/GMM vs. Fuzzy C-Means) and report side-by-side **Colleague Notebook vs. Leakage-Free `omar_zaky`** comparisons.
5. **Application Interface:** **Streamlit web application (`app.py`)** as the primary interactive end-to-end application, backed by modular `src/hotel_ml/` pipelines and saved `.joblib` artifacts (plus a thin reproducible runner for README/ZIP artifact regeneration).
6. **Visualization Library:** Use **Seaborn** (`seaborn>=0.13`) consistently across EDA, model evaluation, confusion matrices, residuals, PCA/LDA, and clustering plots (with `matplotlib`/`scipy` only where Seaborn has no native primitive, e.g., hierarchical dendrogram).
7. **Writing & Code Style:** Keep notebook markdown notes and code comments short, direct, and natural (no long essays, no AI-style clichés or em-dashes, minimal practical comments only).
8. **Workspace Skills Installed (`.agents/skills/`):**
   - `scikit-learn`: Adapted from `docs/SKILL.md` for our `.venv`, Python 3.14 / sklearn 1.9+, XGBoost, Seaborn, and chronological H2 workflow (removed broken links to nonexistent reference scripts).
   - `cse382-leakage-and-protocol`: Enforces the 18-feature contract, banned columns, chronological cutoffs, target-filter prohibition, and clustering unsupervised rules.
   - `streamlit-ml-app`: Enforces thin UI over `src/hotel_ml/`, `@st.cache_resource` artifact loading (no retraining on startup), schema-aligned booking forms, and all 8 PDF Section 13 views.

---

## 3. Hard Project Rules & Compliance Checklist

- [x] Use `H2.csv` (City Hotel, 79,330 × 31) **only** — never merge `H1.csv`.
- [x] Preserve documented 1-to-1 mapping to original source labels if any column is renamed.
- [ ] **No notebook-only submission:** Deliver modular Python code (`src/hotel_ml/`) runnable via Streamlit app (`app.py`) + reproducible pipeline runner.
- [ ] **Saved Inference Artifacts:** Persist trained preprocessing pipelines, encoders, DR objects, and final models locally (`artifacts/`); inference loads artifacts without retraining on startup.
- [ ] **Submission ZIP Rule:** Exclude serialized trained model/pipeline files from submitted ZIP; include code, configs, exact regeneration commands, GitHub repo URL, and submitted commit SHA in `README.md`.
- [ ] **Regression (`ADR`):** ≥3 models, each evaluated **baseline (untuned) + tuned**; report MAE, MSE/RMSE, $R^2$, CV/val results, final test results, and training time.
- [ ] **Classification (`IsCanceled`):** ≥3 models, each evaluated **baseline (untuned) + tuned**; report Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC and PR-AUC, CV/val results, final test results, and training time.
- [ ] **Ensemble/Boosting Requirement:** Include at least one ensemble/boosting model (Random Forest + XGBoost) among supervised models.
- [ ] **PCA & LDA:**
  - [ ] Apply PCA to prepared numerical features; report explained variance & justify component count.
  - [ ] Compare **≥2 supervised models** with vs. without PCA.
  - [ ] Apply LDA to classification; compare **Original vs. PCA vs. LDA** for **≥1 classification model**.
  - [ ] Fit all transformations strictly inside modeling pipelines (no leakage).
- [ ] **Clustering (Unsupervised):**
  - [ ] ≥3 algorithms (K-Means, Agglomerative Hierarchical, GMM), each evaluated **baseline + systematically optimized** using **unsupervised criteria only** (never use supervised labels to tune).
  - [ ] Internal metrics: Silhouette Score, Davies–Bouldin Index (plus Calinski–Harabasz / BIC as supporting metrics).
  - [ ] 2D PCA cluster visualization (Seaborn).
  - [ ] Dendrogram for hierarchical clustering (justified representative subset; K-Means on full cleaned dataset where practical).
  - [ ] Cluster interpretation using meaningful booking characteristics (+ post-hoc `ADR`/`IsCanceled` profiling).
- [ ] **Model Comparison & Selection:** Consistent experimental protocol across all model families; never repeatedly inspect final test set while tuning/selecting; clearly state selection criteria; report all model families.
- [ ] **End-to-End Streamlit App Minimum Capabilities (Section 13):**
  - [ ] View basic dataset information and analysis results.
  - [ ] Train models or load previously trained artifacts.
  - [ ] View model comparison results.
  - [ ] Run or inspect hyperparameter tuning results.
  - [ ] Enter/select booking info → get `ADR` regression prediction (from saved artifacts).
  - [ ] Enter/select booking info → get `IsCanceled` classification prediction (from saved artifacts).
  - [ ] Run or view clustering analysis.
  - [ ] Display selected model and relevant evaluation information.
- [ ] **Dedicated Leakage Audit Section** in final report (Regression, Classification, Clustering, prediction-point feature justification, separation of preprocessing/FE/DR/tuning/evaluation).
- [ ] **GitHub Contribution Verification:** Meaningful incremental commits per team member under their own GitHub account.

---

## 4. Research Findings: Best Models, ML Best Practices & Leakage Prevention

### 4.1. Recommended Best Models per Task (City Hotel H2 Tabular Data)

Grounded in tabular ML benchmarks (Antonio et al. H2 studies + modern GBDT benchmarks) and PDF Sections 7, 8, 10, 11:

| Task | Selected Models (All Baseline + Tuned) | Why This Lineup Works Best on H2 | Primary Selection Metric |
|---|---|---|---|
| **Task A: Regression (`ADR`)** | 1. **Linear Regression (OLS)** *(colleague benchmark)*<br>2. **Ridge Regression** *(our regularized linear upgrade)*<br>3. **Random Forest Regressor** *(colleague benchmark, fixed)*<br>4. **XGBoost Regressor** *(colleague benchmark, working)*<br>5. **MLP Regressor** *(Neural Network — smooth nonlinear + PCA)* | Includes every colleague regression model + Ridge + Neural Net (5 models across Linear, Bagging, Boosting, Neural) on the identical 18-feature chronological split, plus a side-by-side **Colleague Notebook vs. Leakage-Free `omar_zaky`** comparison table. | Validation **RMSE** (also reporting MAE, MSE, $R^2$) |
| **Task B: Classification (`IsCanceled`)** | 1. **Logistic Regression** *(colleague benchmark + PCA/LDA)*<br>2. **Bagging Classifier** *(colleague benchmark, fixed)*<br>3. **Random Forest Classifier** *(our chosen upgrade)*<br>4. **XGBoost Classifier** *(colleague benchmark, ROC-AUC tuned)*<br>5. **KNN Classifier** *(colleague benchmark, dense OHE fix)*<br>6. **MLP Classifier** *(Neural Network — colleague benchmark + PCA/LDA)* | Covers all 5 colleague classification models + Random Forest (6 models total) under one identical leakage-free chronological protocol, plus a side-by-side **Colleague Notebook vs. Leakage-Free `omar_zaky`** comparison quantifying the exact impact of leakage & split differences. | Validation **ROC-AUC** (plus PR-AUC, F1, Acc, Prec, Rec) |
| **Task C: Clustering (Booking Segments)** | 1. **K-Means** *(colleague benchmark, full 78,676 rows)*<br>2. **Agglomerative Hierarchical Clustering** *(documented 5,000-row sample + dendrogram)*<br>3. **Gaussian Mixture Model (GMM)** *(soft elliptical clusters)*<br>4. **e-means** *(Meta FAIR EMA mini-batch + cosine schedule + dead-cluster revival optimizer — 4th bonus comparison directly vs. Lloyd's K-Means)* | K-Means scales to all 78.6k rows; Agglomerative provides the dendrogram & linkage tuning; GMM captures correlated elliptical segments via BIC + Silhouette + Davies–Bouldin; **e-means** benchmarks modern EMA + dead-cluster revival optimization directly against standard Lloyd's K-Means (inertia, Silhouette, Davies–Bouldin, runtime). | **Silhouette Score** (higher) & **Davies–Bouldin Index** (lower) *(strictly unsupervised)* |

### 4.2. Tabular ML & Hyperparameter Optimization Best Practices
- **Single End-to-End `sklearn.pipeline.Pipeline` + `ColumnTransformer`:** Encapsulate feature engineering, median imputation, rare-category grouping (`OneHotEncoder(handle_unknown="ignore", min_frequency=...)`), scaling (for linear/KNN/MLP/PCA/LDA/clustering only), DR, and estimator so every fold refits strictly on training data and serialization via `joblib` is atomic.
- **Tuning Strategy:** Use `RandomizedSearchCV` or **Optuna** over bounded, justified search spaces with chronological validation (`PredefinedSplit` over `train` → `validation` and/or expanding-window calendar CV inside development data). Avoid massive Cartesian grids (like the 960-fit RF grid that hung for 4 hours).
- **GBDT Regularization & Early Stopping:** Focus XGBoost tuning on `learning_rate` (0.01–0.15), `max_depth` (3–8), `min_child_weight`, `subsample` (0.6–0.9), `colsample_bytree` (0.6–0.9), `reg_lambda`/`reg_alpha`, and `n_estimators` (with `tree_method="hist"`).
- **Threshold-Independent Optimization for Classification:** Because cancellation base rate shifts across chronological windows (`train` 41.9% → `val` 30.0% → `test` 37.2%), tune classification hyperparameters on **ROC-AUC** (or **PR-AUC**), NOT F1 at hardcoded `0.50`, and verify calibration/threshold stability carefully.
- **Temporal Feature Awareness:**
  - For **Classification**, test/drop `ArrivalDateYear` (preventing spurious split on unseen 2017 year vs 2015–2016 train, as confirmed by `xgboost.ipynb`).
  - For **Regression**, retain `ArrivalDateYear` carefully (captures genuine +13.4% annual ADR inflation for linear/MLP models; document tree extrapolation limitation in report).
- **Mixed-Data Clustering Best Practices:** Apply `np.log1p` on heavily right-skewed count/lead features (`LeadTime`, `StaysInWeekendNights`, `StaysInWeekNights`) before `StandardScaler`, keep binary flags balanced so one-hot sparsity doesn't drown continuous distances, and profile discovered clusters post-hoc on original unscaled attributes + `ADR`/`IsCanceled`.

### 4.3. Data Leakage Prevention Best Practices (For Code & Final Report)
1. **Split First, Learn Everything Second:** Never compute medians, means, scalers, `top_k` category vocabularies, `pd.get_dummies` schemas, IQR fences, PCA loadings, or LDA projections before splitting.
2. **Respect Chronological Direction & Outcome Availability:** Random splits on H2 cause **39.1% duplicate-twin overlap** (inflating AUC from ~0.75 to ~0.90 via memorization) plus look-ahead bias. Our booking-date cutoffs (`ArrivalDate - LeadTime`) + conservative outcome-availability check (`max(ReservationStatusDate, ArrivalDate + TotalNights)`) guarantee zero twin overlap and strict temporal causality.
3. **Never Filter Validation/Test by Target Values:** Never drop `ADR` outliers or zero-ADR rows from `validation.csv` or `test.csv` (fixes the severe pre-split grouped IQR target leakage found in the regression notebooks).
4. **Empirical Proof of Post-Booking / Snapshot Leakage (from `xgboost.ipynb`):**
   - Snapshot fields that artificially boost Val AUC via post-booking signal: `Country` (`+0.040`), `TotalOfSpecialRequests` (`+0.021`), `AssignedRoomType` (`+0.009`), `RequiredCarParkingSpaces` (`+0.006`, ~0% cancel when >0), `BookingChanges` (`+0.003`).
   - Snapshot fields that actively **degrade** Val AUC due to non-stationary drift: `PreviousCancellations` (`-0.035`, cancel rate flipped `97.5% → 14.9%`), `IsRepeatedGuest` (`-0.019`), `DepositType` (`-0.014`, Non Refund dropped `20.3% → 1.5%`), `PreviousBookingsNotCanceled` (`-0.012`), `ADR` (`-0.012`).
5. **Single-Touch Final Test Set:** Keep `test.csv` completely untouched during feature engineering, model selection, PCA/LDA tuning, and hyperparameter search; evaluate finalized `final_train.csv` refits on `test.csv` once.
6. **Unsupervised Clustering Purity:** Exclude `IsCanceled`, `ADR`, `ReservationStatus*`, and post-booking fields from clustering features AND hyperparameter optimization.

---

## 5. Codebase & Notebook Audit (Updated 2026-12-07 after PR #19 Pull)

### 5.1. What Changed in Latest `main` Pull (`9bea6ed..5b5e541`, PR #19)
- Added `xgboost>=3.0,<4` to `requirements.txt`.
- Fixed relative paths in `notebooks/classification/knn.ipynb` (`../` → `../../`, not re-executed yet).
- Added `notebooks/classification/xgboost.ipynb` (42 cells by Amr Ahmed Hashem):
  - **Strengths:** Uses shared chronological splits (`train`/`val`/`final_train`/`test`), fits rare-agent bucketing (`<50 → "other"`) on train only, engineers 5 clean booking-time features (`ArrivalMonth`, `ArrivalDayOfWeek`, `TotalNights`, `TotalGuests`, `HasKids`), drops `ArrivalDateYear`, runs `RandomizedSearchCV` (`PredefinedSplit`), and includes a strong empirical leakage audit of all 11 excluded columns!
  - **Exact Results:** Baseline Val AUC `0.673` (F1 `0.246`); Tuned Val AUC `0.668` (F1 `0.290` at 0.50; F1 `0.495` / BalAcc `0.614` at `t=0.18`); Final Test AUC `0.748` (at 0.50: Acc `0.693`, Prec `0.610`, Rec `0.482`, F1 `0.538`, BalAcc `0.650`; at `t=0.18`: Acc `0.589`, Prec `0.472`, Rec `0.897`, F1 `0.619`, BalAcc `0.652`).
  - **Issues to Improve in `src/hotel_ml/`:**
    1. Tuning on `f1` at `0.50` lowered Val ROC-AUC (`0.673 → 0.668`); switch to `roc_auc` tuning.
    2. Threshold `0.18` over-predicted cancellations on `test` (`FP = 4,957`) due to base-rate shift (`30.0% → 37.2%`).
    3. Manual pandas preprocessing (not wrapped in an sklearn `Pipeline`), writes 4 redundant `xgb_*.csv` files into `data/processed/`, saves raw dict to `outputs/` instead of `artifacts/`.
    4. Missing baseline test metrics, PR-AUC, and PCA/LDA experiments.

### 5.2. Summary of Remaining Notebook Issues Across Tasks
- **Classification (`knn.ipynb`, `LogReg.ipynb`, `MLP.ipynb`, `Bagging.ipynb`):**
  - `knn.ipynb`: 3 `GridSearchCV` fits returned `NaN` (sparse OHE + `p=2` issue — fix with `sparse_output=False`); keeps `ArrivalDateYear` in distance metric; stale outputs; missing PR-AUC, timing, PCA/LDA.
  - `LogReg.ipynb`, `MLP.ipynb`, `Bagging.ipynb`: Bypass shared splits (`raw/H2.csv` + random split = ~39% twin leakage), run `pd.get_dummies` before split, include banned columns (`DepositType`, `ADR`, `BookingChanges`, `TotalOfSpecialRequests`, `RequiredCarParkingSpaces`, etc.), use deprecated `penalty` arg in `LogReg`, lack clean Original vs. PCA vs. LDA table & PR-AUC.
- **Regression (`Regression.ipynb`, `Linear_regression.ipynb`, `Random forest.ipynb`, `XGBrgressor.ipynb`):**
  - Hardcoded path `C:\Term V\ML\City-Hotel-Booking\data\processed\H2.csv`.
  - Random split on full `H2.csv` + severe **pre-split grouped IQR filtering on target `ADR`** grouped by check-in feature `AssignedRoomType` + `DepositType` included in Linear Regression features.
  - `XGBrgressor.ipynb` crashed on cell 1 (`No module named 'xgboost'`) and contains stale copied Linear Regression outputs + string iteration bug in cell 10.
  - `Random forest.ipynb` GridSearch had 960 fits (4h timeout) and unfinished PCA.
  - `Linear_regression.ipynb` tuned plain OLS (`fit_intercept`, `positive`) with zero gain; PCA cell either lost 0.11 $R^2$ on all OHE or kept 4/4 numeric PCs.
- **Clustering (`notebooks/clustering.ipynb`, `clustering/clusteringbase.ipynb`, `clustering/clustering.ipynb`):**
  - 3 duplicate/overlapping copies; `clustering/clustering.ipynb` failed cell 3 (`FileNotFoundError`).
  - Only **K-Means** implemented — missing Agglomerative Hierarchical (+ dendrogram), GMM (3rd algorithm), baseline vs. optimized comparison across all 3, and 2D PCA cluster plot.

### 5.3. Key Dataset Quirks to Cite in Report & Feature Engineering (`slop_EDA.ipynb`)
- **Duplicates:** 25,902 exact duplicates (32.7%); 40.0% in identical blocks (max block 180). Chronological booking-date split guarantees 0% exact cross-split twin leakage.
- **Weekend-Night Shift:** `StaysInWeekendNights` matches real calendar 100% when `ArrivalDate` is shifted back 1 day (PMS convention).
- **ADR Anomalies & Drift:** Single `ADR = 5400` entry error (next highest `510`), `801` zero-ADR rows in cleaned scope, `+13.4%` ADR growth from 2016→2017 on shared months.
- **High Cardinality & Scale:** `Agent = 9` covers ~53.8% of bookings; ~2.3% unseen `Agent` values in validation (`min_frequency` / top-$k$ on train required); numeric std spans ~800× (`LeadTime` vs `Babies`); VIF < 2 across raw numerics.

### 5.4. Deep Audit & Fixes for `notebooks/preprocessing.ipynb` (2026-12-07 — Fixed & Verified)

We audited all 18 code cells of Omar Zaky's `notebooks/preprocessing.ipynb` (authored under `zaky.omar@outlook.com`; Cell 20 had regressed in commit `a8a2460`) and fixed every issue found while keeping all 6 CSV SHA256 hashes identical:

1. **FIXED — Cell 20 EDA Leakage Bug (`eda_df = df`):** Restored `eda_df = df.loc[split_masks["train"]].copy()` and re-executed all 18 code cells cleanly (`eda_df = 31,007` rows, zero val/test leakage; all 6 CSV hashes unchanged).
2. **DOCUMENTED & QUANTIFIED — Validation `LeadTime` Right-Censoring:**
   - `train`: median `LeadTime = 60` (max `451`), cancel rate `41.88%`, `ADR` median `89.00`
   - `validation`: median **`LeadTime = 29`** (max **`173`**), cancel rate **`29.95%`**, `ADR` median `108.00`
   - `final_train`: median `LeadTime = 69` (max `626`), cancel rate `41.49%`, `ADR` median `95.00`
   - `test`: median **`LeadTime = 67`** (max **`241`**), cancel rate **`37.17%`**, `ADR` median `116.67`
   - *Mitigation built:* Keep exact shared splits for team compatibility, tune classifiers on rank-based **ROC-AUC** (invariant to base-rate shift), evaluate expanding-window calendar CV inside development data, and exported `reports/figures/omar_zaky/split_censoring_and_drift.png` + `reports/tables/omar_zaky/data_quality_split_diagnostics.csv`.
3. **FIXED — `ADR = 5400.0` Entry Error Inside `train.csv` & `final_train.csv`:** Added `apply_training_target_cap()` in `src/hotel_ml/preprocessing/builders.py` (training-only guard removing the single corrupt `ADR > 1000` training row while guaranteeing `validation.csv` and `test.csv` targets are NEVER modified).
4. **FIXED — Rare `Undefined` Categories & Unseen `Agent` IDs:** Set `min_low_card_frequency=5` (collapsing `MarketSegment='Undefined'` [2] and `DistributionChannel='Undefined'` [4] into `infrequent_sklearn` on train folds while preserving legitimate `ReservedRoomType='C'` [7]) and `min_agent_frequency=50` + `handle_unknown="ignore"` for the 43/28 unseen `Agent` IDs in `val`/`test`. Flagged the 2 `Babies >= 9` training anomalies in `audit_summary.json`.
5. **FIXED — Cell 1 Offline Loading:** Updated Cell 1 to `DATA_SOURCE = "auto"` (uses local `data/raw/H2.csv` when present, falls back to GitHub URL on Colab).
6. **VERIFIED:** Added `src/hotel_ml/data/diagnostics.py` generating training-only Seaborn EDA figures (`eda_train_overview.png`, `eda_train_correlations.png`, `split_censoring_and_drift.png`) and verified **10 / 10 pytest tests passing**.

---

## 6. Directory Structure Review & Recommended Upgrades

### Current Issues in Repo Layout
1. `src/hotel_ml/` is completely empty (no `__init__.py` or modules) and lacks dedicated `tuning/` and `tasks/dimensionality/` packages (PDF Section 15 lists `tuning/`, Section 9 requires PCA/LDA).
2. No `artifacts/` folder — notebooks currently dump `.joblib` files into `outputs/classification/`, mixing large excluded model binaries with small deliverable metric tables.
3. `.gitignore` ignores ALL of `/outputs/**`, which prevents tracking the CSV/JSON evaluation tables required for Deliverable #5 unless we un-ignore `outputs/**/*.csv` and `outputs/**/*.json` (or mirror deliverable tables to `reports/tables/`).
4. Missing `app.py` (Streamlit UI), `run_pipeline.py` (one-command artifact/report regeneration script for README/TA verification), `config.yaml`, and `pyproject.toml`.
5. Stray duplicate notebook `notebooks/clustering.ipynb` (duplicates `notebooks/clustering/clusteringbase.ipynb`).

### Proposed Upgraded Directory Structure
```text
Machine_Learning_Project/
├── README.md                          # Setup, exact Streamlit & pipeline reproduction commands, GitHub URL + SHA
├── requirements.txt                   # Complete pinned dependencies (incl. xgboost, streamlit, pyyaml, optuna, pytest)
├── pyproject.toml                     # Clean editable install for `hotel_ml` package (no sys.path hacks)
├── config.yaml                        # Shared paths, random_state=42, split cutoffs, approved 18-feature schema
├── app.py                             # Streamlit end-to-end application (all 8 Section 13 capabilities)
├── run_pipeline.py                    # Reproducible non-interactive runner to regenerate splits, artifacts, tables & plots
├── configs/
│   ├── regression/v1/config.yaml
│   ├── classification/v1/config.yaml
│   ├── clustering/v1/config.yaml
│   └── dimensionality/v1/config.yaml  # NEW: PCA & LDA experiment settings
├── data/
│   ├── raw/H2.csv                     # Untouched raw source
│   └── processed/                     # H2.csv, train.csv, validation.csv, final_train.csv, test.csv
├── src/hotel_ml/
│   ├── __init__.py
│   ├── config.py                      # NEW: YAML config + path resolver
│   ├── data/                          # loader.py, cleaning.py, splits.py (reproduces preprocessing.ipynb + expanding CV)
│   ├── features/                      # transformers.py (picklable booking-time feature engineering)
│   ├── preprocessing/                 # builders.py (ColumnTransformer factories for linear/NN vs tree vs clustering)
│   ├── tuning/                        # NEW: search.py (chronological CV/PredefinedSplit tuning + unsupervised sweeps)
│   ├── tasks/
│   │   ├── regression/                # models.py, runner.py
│   │   ├── classification/            # models.py, runner.py
│   │   ├── dimensionality/            # NEW: pca_lda.py (explained variance, with/without PCA, Orig vs PCA vs LDA)
│   │   └── clustering/                # models.py, runner.py (K-Means, Agglomerative + dendrogram, GMM)
│   ├── evaluation/                    # metrics.py, plots.py (Seaborn), reporting.py
│   └── inference/                     # predictor.py (loads saved artifacts/ without retraining + schema validation)
├── artifacts/                         # NEW (gitignored binaries, kept locally for live demo; excluded from ZIP)
│   ├── regression/
│   ├── classification/
│   ├── dimensionality/
│   └── clustering/
├── outputs/                           # Tracked CSV/JSON comparison & tuning tables (un-ignored for CSV/JSON)
│   ├── data_quality/
│   ├── regression/
│   ├── classification/
│   ├── dimensionality/
│   └── clustering/
├── reports/
│   ├── milestone1/
│   ├── insights/
│   ├── figures/                       # All Seaborn PNG figures for report & Streamlit
│   └── final/final_report.md          # Complete Milestone 2 report + dedicated Leakage Audit
├── notebooks/                         # Supplementary exploration only (clean up stray duplicate clustering.ipynb)
└── tests/                             # pytest suite: split/leakage checks, pipeline smoke tests, artifact inference tests
```

---

## 7. Phased Development Plan (Phase 1 Complete — Ready for Phase 2)

### Phase 1 — Core Package, Configs, Clean Standard Layout & Shared Data Layer *(COMPLETED 2026-12-07)*
- [x] Streamlined repo to standard PDF Section 15 paths (`configs/base.yaml`, `configs/*/v1/config.yaml`, `src/hotel_ml/`, `artifacts/` with `.gitignore`, `outputs/`, `reports/{figures,tables,final}/`, `tests/`) with **one** clean isolated notebook workspace (`notebooks/omar_zaky/`) — **zero teammate notebooks modified**.
- [x] Added `pyproject.toml` (installed `hotel-ml` editable into `.venv`).
- [x] Implemented `src/hotel_ml/config.py` and `src/hotel_ml/data/` (`cleaning.py`, `splits.py`, `loader.py`, `diagnostics.py`) reproducing `preprocessing.ipynb` row-for-row (`78,676` / `31,007` / `9,272` / `13,321` / `50,912`) + expanding-window calendar CV + automated leakage checks + Seaborn EDA/drift plots.
- [x] Implemented picklable `src/hotel_ml/features/transformers.py` (`BookingFeatureEngineer`) & `src/hotel_ml/preprocessing/builders.py` (`build_supervised_preprocessor`, `build_clustering_preprocessor`, training-only `apply_training_target_cap`).
- [x] Implemented `src/hotel_ml/tuning/search.py`, `src/hotel_ml/evaluation/` (`metrics.py`, Seaborn `plots.py`, `reporting.py`), and `src/hotel_ml/inference/schema.py`.
- [x] Fixed `notebooks/preprocessing.ipynb` Cell 20 & Cell 1 and verified identical SHA256 hashes across all 6 CSVs.
- [x] Verified with `pytest -v`: **10 / 10 tests passed**.

### Phase 2 — Task A: Regression (`ADR`) *(In Progress — Model #1 Complete)*
- [x] **Data Balance Check:** Verified `IsCanceled` is mildly imbalanced (`58.1% / 41.9%` train, `58.5% / 41.5%` final_train, `62.8% / 37.2%` test — no SMOTE needed; keep true priors + evaluate ROC-AUC/PR-AUC/F1); `ADR` train skew drops `53.42 → 0.72` when handling the single `ADR=5400` training typo.
- [x] **Model #1 — Linear Regression / Ridge (`notebooks/omar_zaky/01_linear_regression.ipynb` + `01_linear_regression_comparison.md`):** Colab-ready notebook mirroring `Linear_regression.ipynb` structure while fixing all 11 leakage/code issues. Discovered exact `ArrivalYear × ArrivalMonth` rank-deficiency on chronological `train.csv` (Val $R^2 = -9.72$ under unregularized OLS). Results: Baseline OLS Val RMSE `29.81` ($R^2$ `0.4535`) / Test RMSE `30.05` ($R^2$ `0.4795`); Tuned Ridge (`alpha=0.01`, `min_agent_frequency=100`) Val RMSE `29.65` ($R^2$ `0.4592`) / Test MAE `22.83`, RMSE `30.05`, $R^2$ `0.4794` (`0.28s`). Saved `artifacts/regression/linear_model.joblib`, PCA comparison, Seaborn plots, and colleague comparison report.
- [ ] **Model #2 — Random Forest Regressor** (Colab-ready notebook mirroring & fixing `Random forest.ipynb` + comparison report).
- [ ] **Model #3 — XGBoost Regressor** (Colab-ready notebook mirroring & fixing `XGBrgressor.ipynb` + comparison report).
- [ ] **Model #4 — Neural Network (MLP Regressor)** (Colab-ready notebook + PCA comparison).
- [ ] Port finalized Regression pipelines into `src/hotel_ml/tasks/regression/`.

### Phase 3 — Task B: Classification (`IsCanceled`)
- [ ] Implement `src/hotel_ml/tasks/classification/omar_zaky/` on the identical 18 booking-time inputs & chronological splits (`include_arrival_year=False`).
- [ ] Train & tune 6 models (each baseline + tuned): **Logistic Regression**, **Bagging**, **Random Forest**, **XGBoost**, **KNN**, and **MLP Classifier (Neural Network)**.
- [ ] Include side-by-side **Colleague Notebook vs. Leakage-Free `omar_zaky`** comparison table quantifying leakage & split-protocol differences.
- [ ] Tune on threshold-independent **ROC-AUC**; report Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, and training time on `validation` and final one-time `test`.
- [ ] Save best pipeline to `artifacts/omar_zaky/classification/best_model.joblib` + metadata JSON, tables to `outputs/classification/omar_zaky/` & `reports/tables/omar_zaky/`, Seaborn confusion matrices & ROC/PR curves to `reports/figures/omar_zaky/`.

### Phase 4 — Dedicated PCA & LDA Experiments
- [ ] Implement `src/hotel_ml/tasks/dimensionality/pca_lda.py` with PCA & LDA fitted strictly inside pipelines.
- [ ] Generate PCA scree + cumulative explained variance plot justifying retained components ($K$ for 90%/95% variance).
- [ ] Compare **With vs. Without PCA** across ≥2 supervised models (e.g., Ridge & MLP for regression; Logistic Regression & MLP for classification).
- [ ] Compare **Original vs. PCA vs. LDA** across ≥1 classification model (Logistic Regression + MLP).
- [ ] Export tables to `outputs/dimensionality/` and Seaborn figures to `reports/figures/`.

### Phase 5 — Task C: Unsupervised Clustering
- [ ] Implement `src/hotel_ml/tasks/clustering/` strictly excluding `IsCanceled`, `ADR`, `ReservationStatus*`, and post-booking snapshot fields.
- [ ] Train & optimize 3 algorithms (baseline + unsupervised-optimized via Silhouette & Davies–Bouldin only):
  - **K-Means** (full cleaned dataset `78,676` rows; baseline `k=4` vs. tuned $k$ & `log1p`/scaling).
  - **Agglomerative Hierarchical Clustering** (documented stratified/random sample `5,000` rows; baseline vs. tuned linkage/$k$ + **dendrogram**).
  - **Gaussian Mixture Model (GMM)** (baseline vs. tuned `n_components` & `covariance_type` via BIC/Silhouette/Davies–Bouldin).
- [ ] Export 2D PCA Seaborn cluster scatterplots, dendrogram, cluster profiles (booking features + post-hoc `ADR`/`IsCanceled` business interpretation), and saved artifacts to `artifacts/clustering/` & `outputs/clustering/`.

### Phase 6 — Streamlit App, Pipeline Runner, Tests & Final Report
- [ ] Implement `src/hotel_ml/inference/predictor.py` (artifact loader + schema validation + single-row prediction without retraining).
- [ ] Build `run_pipeline.py` (clean non-interactive regeneration command for README / ZIP verification).
- [ ] Build `app.py` (Streamlit web UI covering all 8 Section 13 capabilities with Seaborn visuals and interactive `ADR` & `IsCanceled` booking forms).
- [ ] Complete `tests/` (`test_data_splits.py`, `test_pipelines.py`, `test_inference.py`) and verify all pass via `pytest`.
- [ ] Write `reports/final/final_report.md` (full experimental documentation, baseline-vs-tuned tables, figures, PCA/LDA analysis, clustering interpretation, dedicated **Leakage Audit**, model selection).
- [ ] Finalize `README.md` (setup, exact commands, GitHub link, commit SHA) and verify clean ZIP packaging (excluding `*.joblib` / `artifacts/`).

---

## 8. Update Log

| Date | Author / Agent | Summary of Changes |
| --- | --- | --- |
| 2026-12-02 | Antigravity | Initial comprehensive audit of `docs/`, repository structure, all 13 notebooks, processed CSVs, environment, and creation of phased Milestone 2 roadmap. |
| 2026-12-07 | Antigravity | **Phase 2 Model #1 (Linear Regression / Ridge) + e-means decision + Balance audit:** Researched Meta FAIR **e-means** (EMA mini-batch + cosine schedule + dead-cluster revival) and queued it as 4th clustering algorithm alongside K-Means, Agglomerative, and GMM; verified split target/class balance; built and verified Colab-ready `notebooks/omar_zaky/01_linear_regression.ipynb` mirroring `Linear_regression.ipynb` with all 11 leakage/code bugs fixed (catching exact `ArrivalYear × ArrivalMonth` chronological collinearity) + full `01_linear_regression_comparison.md` report. |
| 2026-12-07 | Antigravity | **Streamlined folder layout:** Removed redundant nested `omar_zaky/` directories across `configs/`, `src/hotel_ml/`, `artifacts/`, `outputs/`, `reports/`, and `tests/`, keeping `notebooks/omar_zaky/` as the single isolated notebook workspace while all other folders follow clean PDF Section 15 paths. Verified **10/10 pytest tests passing**. |
| 2026-12-07 | Antigravity | **Updated workflow & model plan:** Confirmed **Google Colab** execution target (keeping compatibility across Colab sklearn 1.6+ and local sklearn 1.9+), **notebooks-first** development order (`notebooks/*/omar_zaky/` before porting finalized pipelines into `src/hotel_ml/tasks/*/omar_zaky/`), full inclusion of all colleagues' models + ours + Neural Networks + E-Means (confirming EM/GMM vs. Fuzzy C-Means), and side-by-side Colleague vs. Leakage-Free comparison tables. Waiting on user go-ahead. |
| 2026-12-07 | Antigravity | **Fixed all preprocessing audit issues:** Fixed `notebooks/preprocessing.ipynb` Cell 20 (`eda_df = df.loc[split_masks["train"]].copy()`) and Cell 1 (`DATA_SOURCE = "auto"`), verified all 18 cells execute cleanly with identical SHA256 hashes across all 6 CSVs; added training-only `apply_training_target_cap()` for `ADR = 5400`, `min_low_card_frequency=5` for rare `Undefined` categories, and `src/hotel_ml/data/diagnostics.py` generating training-only Seaborn EDA + split-drift figures and tables. Verified **10/10 pytest tests passing**. |
| 2026-12-07 | Antigravity | **Completed Phase 1:** Audited `notebooks/preprocessing.ipynb` (found Cell 20 `eda_df = df` bug, validation 6-month LeadTime right-censoring artifact, `ADR = 5400` in train/final_train, 43/28 unseen Agent IDs); created conflict-free `omar_zaky/` workspaces & YAML configs without touching any teammate files; implemented `src/hotel_ml/` core modules (`config`, `data`, `features`, `preprocessing`, `tuning`, `evaluation` w/ Seaborn, `inference.schema`), installed `hotel-ml` editable, and verified **8/8 pytest tests passing**. |
