# Model #1 Comparison Report: Linear Regression (`ADR`)

- **Colleague Notebook (Untouched):** `notebooks/regression/Linear_regression.ipynb`
- **Fixed Colab-Ready Notebook:** `notebooks/omar_zaky/01_linear_regression.ipynb`
- **Saved Artifact (Local, Gitignored):** `artifacts/regression/linear_model.joblib`
- **Tracked Tables & Figures:**
  - `reports/tables/regression_linear_regression_results.csv`
  - `reports/tables/regression_linear_regression_pca.csv`
  - `reports/tables/regression_linear_colleague_vs_fixed.csv`
  - `reports/figures/linear_regression_pca_variance.png`, `reg_linear_actual_vs_pred.png`, `reg_linear_residuals.png`

---

## 1. Quantitative Comparison (Colleague vs. Fixed Leakage-Free Version)

| Version | Split & Evaluation Protocol | Outlier Handling | Feature Set | Val MAE / RMSE / $R^2$ | Final Test MAE / RMSE / $R^2$ | Training Time |
| --- | --- | --- | --- | --- | --- | --- |
| **Colleague (`Linear_regression.ipynb` — OLS Baseline & "Tuned")** | Random 85/15 split + shuffled 5-fold CV on full `H2.csv` (~39% twin + future leakage) | Pre-split `1.5 × IQR` on target `ADR` & `LeadTime` grouped by `AssignedRoomType` *(leaks test targets & removes hard rows)* | 9 groups incl. banned `DepositType`; omits `Agent` | CV $R^2$: `0.6714 ± 0.0063` *(baseline & tuned identical)* | MAE `15.4927` / RMSE `20.4439` / $R^2$ `0.6860` *(inflated)* | Not logged |
| **Fixed (`01_linear_regression.ipynb` — Baseline OLS)** | Shared chronological booking-time split (`train` → `validation`, final refit `final_train` → `test`, 0% twin overlap) | Training-only `ADR <= 1000` (removes only the 1 corrupt `ADR = 5400` row; `val` & `test` 100% untouched) | 11 approved booking-time groups (incl. `Agent`, 0 banned columns) | MAE `23.2114` / RMSE `29.8087` / $R^2$ `0.4535` | MAE `22.8306` / RMSE `30.0471` / $R^2$ `0.4795` | `0.41s` |
| **Fixed (`01_linear_regression.ipynb` — Tuned Ridge)** | Same chronological split; tuned via `PredefinedSplit` (`train` → `validation`) | Same (training-only `ADR <= 1000`) | Same 11 groups (`min_agent_frequency=100`, `alpha=0.01`) | MAE **`23.0500`** / RMSE **`29.6520`** / $R^2$ **`0.4592`** | MAE **`22.8289`** / RMSE `30.0502` / $R^2$ `0.4794` | `0.28s` |

### PCA Comparison (Fixed Pipeline, Evaluated Strictly on `validation.csv`)
| Representation | Features / PCs | Val MAE | Val RMSE | Val $R^2$ | Train Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Original (No PCA)** | 65 | **23.0500** | **29.6520** | **0.4592** | 0.16s |
| **PCA (95% variance)** | 48 | 23.5517 | 30.9174 | 0.4120 | 0.20s |
| **PCA (90% variance)** | 44 | 24.4208 | 32.8136 | 0.3377 | 0.20s |

---

## 2. Detailed Audit of Mistakes in `Linear_regression.ipynb` & How Each Was Fixed

| # | Location in `Linear_regression.ipynb` | Mistake / Bug | Why It Matters | Fix in `01_linear_regression.ipynb` |
| --- | --- | --- | --- | --- |
| 1 | Cell 02 | Hardcoded Windows path `C:\Term V\ML\City-Hotel-Booking\data\processed\H2.csv` | Crashes on Google Colab and on every other machine. | Auto-detects Colab vs. local repo root via `pathlib.Path`, regenerates splits offline from `data/raw/H2.csv` if needed. |
| 2 | Cell 06 | **Pre-split grouped `1.5 × IQR` filtering on target `ADR`** (and `LeadTime`) grouped by check-in column `AssignedRoomType` | Severe **target + post-booking leakage**: uses unknown test `ADR` to discard hard test bookings (e.g., 12% of 2017 high-ADR stays and >50% of Room F/G), artificially inflating $R^2$ to `0.6860`. | Removed pre-split IQR completely. Keeps 100% of `validation.csv` and `test.csv` unmodified; applies a training-only extreme-typo guard (`ADR <= 1000`, dropping only the 1 `ADR=5400` row) and runs a transparent ablation. |
| 3 | Cells 04, 05, 07, 09 | Global EDA heatmap, `dropna`, `top_countries`, and `pd.get_dummies` run **before splitting** | Leaks validation/test distributions and category schemas into training. | All imputation (`SimpleImputer`), scaling (`StandardScaler`), and encoding (`OneHotEncoder(handle_unknown="ignore", min_frequency=...)`) live inside an `sklearn.pipeline.Pipeline` fit strictly on training rows. |
| 4 | Cell 11 | Random 85/15 `train_test_split` + shuffled `KFold(5)` on full `H2.csv` | ~39% duplicate-twin memorization leakage + future-to-past look-ahead bias; breaks protocol consistency with team splits. | Uses the team's shared chronological booking-time splits (`train.csv`, `validation.csv`, `final_train.csv`, `test.csv`) with 0% cross-split exact twin overlap. |
| 5 | Cells 08 & 16 | Includes 10 banned post-booking/snapshot columns in `GROUPS`, selecting **`DepositType`** into `USED_GROUPS`, while omitting `Agent` | Violates the booking-time feature contract (`prediction_and_split.md`) and misses `Agent` (one of the strongest legal booking-time ADR predictors: +0.18 Val $R^2$ gain!). | Restricts `GROUPS` strictly to the 18 approved booking-time columns and includes `Agent` with train-only frequency grouping (`min_frequency`). |
| 6 | Cells 18, 21, 23 | **Silent code bugs:** `StandardScaler` received an **empty column list `[]`** in `GridSearchCV` (scaling zero features!); Cell 18 used undefined `Xtr` before Cell 21; Cells 18 & 23 passed group names instead of column names to `mk()` | Notebook cannot run top-to-bottom cleanly and silently failed to scale numeric features during tuning. | Clean `make_linear_pipeline(groups)` resolves exact numeric/categorical column names automatically and runs cleanly top-to-bottom. |
| 7 | Cells 11, 16, 19, 22, 26, 29 | **Repeated test-set evaluation (6 times)** including grouped permutation importance directly on `X_test` | Violates PDF Sections 11 & 21 (repeatedly inspecting test performance leaks test decisions into feature/model selection). | All feature ablation, greedy selection, learning curve, permutation importance, tuning, and PCA comparisons run strictly on `validation.csv`; `test.csv` is evaluated **once** at the end. |
| 8 | Cells 21 & 24 | Meaningless tuning on plain OLS (`fit_intercept`, `positive`, `StandardScaler` vs `passthrough`); `ElasticNet` was imported in Cell 01 but never used | Plain OLS is scale-invariant, so baseline and tuned gave identical $R^2 = 0.6860$ (`0.0000` tuning gain). | Keeps untuned `LinearRegression` as baseline and properly tunes regularized **Ridge** (`alpha`, `min_agent_frequency`) and **ElasticNet** (`alpha`, `l1_ratio`) via chronological `PredefinedSplit`. |
| 9 | Cells 25–29 | **PCA bugs:** Computed `K` at **90%** variance while printing **"95% variance reached with 24 of 4 components"** and plotting `0.95`; fit PCA outside `Pipeline`; Cell 27 ran PCA on 4 numerics keeping 4/4 PCs (zero reduction); evaluated on `X_test` | Incorrect threshold reporting, disconnected PCA transform, and test-set evaluation. | Integrates `PCA(n_components=0.90/0.95)` strictly inside `Pipeline`, aligns feature counts & labels (`65 → 48` at 95%, `44` at 90%), and evaluates on `validation.csv`. |
| 10 | Cell 14 vs. Chronological Discovery | Random split hid exact **`ArrivalYear × ArrivalMonth` collinearity** on chronological `train.csv` | On `train.csv` (arrivals Jul–Dec 2015 and Jan–Jun 2016), `ArrivalDateYear` is perfectly collinear with the 6-month `ArrivalDateMonth` indicators, causing unregularized OLS to explode to Val $R^2 = -9.72$ on Jul–Dec 2016! | Greedy selection on chronological validation automatically detects and avoids this rank-deficiency trap (selecting `ArrivalWeekNumber` instead). |
| 11 | Whole notebook | No wall-clock training time logged, no saved `.joblib` inference pipeline, and minimal markdown interpretation | Required by PDF Sections 5, 12, and 13 for model comparison & Streamlit inference. | Logs training & search wall-clock times, saves `artifacts/regression/linear_model.joblib`, exports CSV/JSON tables & Seaborn figures, and includes markdown analysis after every code cell. |
