# Linear Regression Comparison (ADR)

- Original notebook: `notebooks/regression/Linear_regression.ipynb` (left unchanged)
- Updated notebook: `notebooks/omar_zaky/01_linear_regression.ipynb`
- Saved model: `artifacts/regression/linear_model.joblib`

## Results Summary

| Version | Split | Outliers | Features | Val RMSE / R2 | Test MAE / RMSE / R2 | Train time |
| --- | --- | --- | --- | --- | --- | --- |
| `Linear_regression.ipynb` (OLS) | Random 85/15 + shuffled 5-fold CV | Pre-split 1.5xIQR on ADR & LeadTime by `AssignedRoomType` | 9 groups (incl. `DepositType`, no `Agent`) | CV R2 `0.6714 +- 0.0063` | `15.49` / `20.44` / `0.6860` | - |
| `01_linear_regression.ipynb` (OLS baseline) | Chronological (`final_train` -> `test`) | Train-only `ADR <= 1000` (-1 row) | 11 booking-time groups (incl. `Agent`) | `29.81` / `0.4535` | `22.83` / `30.05` / `0.4795` | `0.36s` |
| `01_linear_regression.ipynb` (Ridge tuned) | Chronological (`PredefinedSplit`) | Train-only `ADR <= 1000` (-1 row) | 11 booking-time groups (`alpha=0.01`, `min_freq=100`) | `29.65` / `0.4592` | `22.83` / `30.05` / `0.4794` | `0.29s` |

### PCA on Validation (`01_linear_regression.ipynb`)

| Setup | Features / PCs | Val MAE | Val RMSE | Val R2 |
| --- | ---: | ---: | ---: | ---: |
| Original (No PCA) | 65 | 23.0500 | 29.6520 | 0.4592 |
| PCA 95% | 48 | 23.5517 | 30.9174 | 0.4120 |
| PCA 90% | 44 | 24.4208 | 32.8136 | 0.3377 |

## Issues Found in `Linear_regression.ipynb` and Fixes

1. **Hardcoded path (Cell 02):** `C:\Term V\ML\City-Hotel-Booking\data\processed\H2.csv` fails on other machines and Colab. Replaced with relative repo-root lookup and Colab auto-clone.
2. **Target & post-booking leakage in IQR filter (Cell 06):** Filtering `ADR` and `LeadTime` by 1.5xIQR grouped by `AssignedRoomType` before splitting leaks test targets and drops ~12% of high-ADR 2017 stays. Removed pre-split IQR; kept `validation` and `test` untouched and dropped only the single `ADR = 5400` row in `train`/`final_train`.
3. **Preprocessing before split (Cells 04, 05, 07, 09):** Correlations, `dropna`, `top_countries`, and `pd.get_dummies` were run on the full table before splitting. Moved imputation, scaling, and encoding inside an sklearn `Pipeline` + `ColumnTransformer`.
4. **Random split & shuffled CV (Cell 11):** Random 85/15 split mixes duplicate twins (~39%) and future dates into training. Switched to the team's shared chronological booking-time splits.
5. **Post-booking features in candidate pool (Cells 08, 16):** `GROUPS` included 10 excluded snapshot columns (`DepositType` was selected into `USED_GROUPS`) and omitted `Agent`. Restricted `GROUPS` to the 18 approved booking-time columns and added `Agent` with train-only `min_frequency`.
6. **Broken scaler & cell order (Cells 18, 21, 23):** `StandardScaler` got an empty column list `[]` in `GridSearchCV`; Cell 18 used `Xtr` before it was defined; Cells 18 and 23 passed group names instead of column names to `mk()`. Fixed inside `make_linear_pipeline()`.
7. **Repeated test-set evaluation (Cells 11, 16, 19, 22, 26, 29):** `X_test` was used 6 times, including permutation importance. Moved all selection, permutation importance, tuning, and PCA checks to `validation.csv` and kept `test.csv` for one final run.
8. **No-op OLS tuning (Cells 21, 24):** `GridSearchCV` only tuned `fit_intercept`, `positive`, and scaling on plain OLS (`0.0000` gain); `ElasticNet` was imported but unused. Added `Ridge` and `ElasticNet` tuning via `PredefinedSplit`.
9. **PCA threshold mismatch (Cells 25-29):** Computed `K` at 90% variance while printing 95% and plotting a 0.95 line; Cell 27 kept 4 of 4 numeric PCs (no reduction); PCA was fitted outside a `Pipeline`. Integrated `PCA` inside `Pipeline` with matching component counts.
10. **Year/Month collinearity on chronological train:** In `train.csv`, Jul-Dec is always 2015 and Jan-Jun is always 2016, making `ArrivalYear` and `ArrivalMonth` perfectly collinear (unregularized OLS drops to `-9.72` Val R2). Chronological forward selection avoids this by choosing `ArrivalWeekNumber`.
11. **Missing timing and saved model:** Added wall-clock timing, Seaborn plots, CSV/JSON exports, and `artifacts/regression/linear_model.joblib`.
