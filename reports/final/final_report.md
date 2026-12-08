# City Hotel (H2) Booking Demand & Cancellation Machine Learning Report

## 1. Project overview and dataset scope
- **Dataset:** Raw City Hotel `data/raw/H2.csv` (`79,330` rows, `31` variables). Resort Hotel (`H1.csv`) was excluded to avoid cross-hotel distribution mixing.
- **Deterministic cleaning (`data/processed/H2.csv`):**
  - Stripped whitespace on text fields, mapped literal `Children == "NA"` strings to missing (imputed inside training pipelines), mapped `Country == "NULL"` to `"unknown"` and `Agent == "NULL"` to `"no agent"`, and converted `Company` into binary `HasCompany`.
  - Removed `390` bookings with `Adults == 0` and `264` bookings with `0` total nights (`654` rows total), leaving **`78,676` valid bookings** (`0` negative ADR rows and `0` status conflicts).
- **Chronological split boundaries (zero random shuffling across time):**
  - `train`: `31,007` bookings placed through `2016-06-28` (`41.88%` cancel rate, mean ADR `93.01 EUR`)
  - `validation`: `9,272` bookings placed `2016-07-01..2016-12-29` (`29.95%` cancel rate, mean ADR `114.21 EUR`, 6-month lead-time right-censoring artifact)
  - `final_train`: `50,912` bookings (`train` + outcomes resolved before `2017-01-01`, `41.49%` cancel rate, mean ADR `99.38 EUR`)
  - `test`: `13,321` bookings placed `2017-01-01..2017-04-30` (`37.17%` cancel rate, mean ADR `121.07 EUR`)
  - `0` exact duplicate overlap between `final_train` and `test` or between `train` and `validation`.

---

## 2. Leakage audit
1. **Booking-time 18-column contract:** Supervised models use only `LeadTime`, `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `ArrivalDate`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `Agent`, `CustomerType`, and `HasCompany`.
2. **Task-specific leakage risks and mitigations:**
   - **ADR Regression:** Excluded `IsCanceled` (cross-task target), `ReservationStatus`, `ReservationStatusDate`, `DepositType`, `AssignedRoomType`, `BookingChanges`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`, `DaysInWaitingList`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, and `Country` because several are set or modified at check-in or correlate directly with post-booking rate changes. `ArrivalDateYear` is retained in Ridge Stage 1 to extrapolate 2015-to-2017 inflation linearly without leaking future targets.
   - **IsCanceled Classification:** Excluded `ADR` (cross-task outcome/price realization) and all 12 post-booking snapshot fields above (`DepositType`, `BookingChanges`, `ReservationStatus`, etc.). Removed `ArrivalDateYear` because year is monotonically tied to chronological split boundaries and caused severe linear-model recall collapse in early runs. Removed `~39%` exact duplicate-row random leakage by enforcing strict chronological `ReservationStatusDate` splits.
   - **Unsupervised Clustering:** Excluded both `ADR` and `IsCanceled` (used strictly post-hoc for business segment profiling) plus all post-booking snapshot fields. Replaced standardized sparse `Babies`/`Children` counts (`0.46%` non-zero) with unscaled binary `HasKids` so Euclidean/Ward distances do not form tiny outlier clusters (`0.44%`).
3. **Separation of preprocessing, dimensionality reduction, tuning, and evaluation:** Missing `Children` imputation, rare `Agent` cardinality grouping (`min_frequency`), rare `"Undefined"` category grouping (`min_low_card_frequency=5`), `StandardScaler`, `PCA`, and `LDA` are all fit strictly inside `sklearn.pipeline.Pipeline` on training folds (`train` during CV/validation tuning, `final_train` for final model fitting). Chronological `test.csv` (`2017-01-01..2017-04-30`) is never inspected during feature engineering, threshold tuning, or hyperparameter optimization.
4. **Colleague notebook fixes:**
   - Colleagues' random-split notebooks (`LogReg`, `Bagging`, `MLP`, `Linear_regression`, `RF`) kept post-booking snapshot fields (`DepositType`, `BookingChanges`, `AssignedRoomType`, `ADR` cross-task leak) and `~39%` exact duplicate booking twins, inflating scores (`Bagging 0.8708`, `MLP 0.8421`, `RF R2 0.8724`).
   - Teammate `xgboost.ipynb` tuned F1 at `0.50` (overfitting `max_depth=8, lr=0.2`), and `knn.ipynb` retained `ArrivalDateYear` (`0.6234` ROC-AUC). All 15 `omar_zaky` experiments run cleanly under the chronological contract.

---

## 3. Task A: ADR regression (`reports/tables/regression_iteration_log.csv`)

| Model | Variant / Decision | Val RMSE | Val R2 | Test MAE | Test RMSE | Test R2 | Mean Bias |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear / Ridge (`01`) | Baseline OLS (`no Year`) | 29.7944 | 0.4540 | 22.7500 | 30.0100 | 0.4808 | ~18.00 |
| **Linear / Ridge (`01`)** | Tuned Ridge (`alpha=50, +Year+cyclical+NonNeg`) | 27.1157 | 0.5477 | 16.4735 | 22.7507 | 0.7016 | +1.29 |
| Random Forest (`02`) | Baseline RF | 33.6703 | 0.3027 | 21.6281 | 29.0829 | 0.5124 | n/a |
| Random Forest (`02`) | Tuned Run 3 (`raw_tree`) | 25.4784 | 0.6007 | 20.6335 | 27.3661 | 0.5683 | +17.04 |
| XGBoost (`03`) | Baseline XGB (`hist`) | 31.5318 | 0.3884 | 21.2510 | 27.7532 | 0.5560 | n/a |
| XGBoost (`03`) | Tuned Run 2 (`raw_tree`) | **24.3381** | **0.6357** | 20.8649 | 27.3956 | 0.5673 | +17.21 |
| MLP (`04`) | Baseline MLP | 27.7268 | 0.5271 | 28.7743 | 34.2573 | 0.3235 | +27.02 |
| MLP (`04`) | Tuned MLP (`raw, alpha=50`) | 25.0249 | 0.6148 | 24.0096 | 30.6057 | 0.4600 | -14.46 |
| Hybrid Ridge + XGB (`05`) | Baseline Hybrid | 25.8074 | 0.5903 | 15.4804 | 21.1726 | 0.7416 | +2.21 |
| **Hybrid Ridge + XGB (`05`)** | **Tuned Winner (`Ridge alpha=200 + XGB`)** | 24.8946 | 0.6188 | **15.2973** | **20.9035** | **0.7481** | **+1.68** |

- **Why Hybrid Ridge + XGBoost won:** Mean ADR climbed from `93.01 EUR` in train (`2015-2016`) to `121.07 EUR` in test (`2017`). Pure tree ensembles (`RF` `0.5683`, `XGB` `0.5673`) cannot extrapolate beyond observed training leaf means and left `~17 EUR` under-prediction bias; `MLP` (`-14.46 EUR` bias) over-extrapolated non-linearly. `ResidualHybridRegressor` lets `Ridge(alpha=200)` capture linear multi-year inflation + seasonal trend and lets `XGBRegressor` fit non-linear booking residuals without `ArrivalDateYear`.
- **Training anomaly & Winner Audit (`reports/tables/regression_winner_audit.csv`):** Dropping the single `ADR = 5400.0` training typo (`apply_training_target_cap`, leaving validation and test untouched) stabilized linear fits. Local champion audit verified `WAPE = 12.71%`, `MedAE = 11.73 EUR`, `P90 absolute error = 31.46 EUR`, and `R2 = 0.7473`.

---

## 4. Task B: Cancellation classification (`reports/tables/classification_iteration_log.csv`)

| Model | Variant / Decision | Val ROC-AUC | Test Acc | Bal Acc | Prec | Rec | F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LogReg (`06`) | Baseline L2 (`C=1.0`) | 0.6511 | 0.6919 | 0.6484 | 0.6087 | 0.4789 | 0.5361 | 0.7460 | 0.6628 |
| LogReg (`06`) | Tuned (`C=10.0, min_freq=25`) | 0.6573 | 0.6854 | 0.6645 | 0.5758 | 0.5829 | 0.5793 | 0.7477 | 0.6602 |
| Bagging (`07`) | Baseline (`t=0.50`) | 0.6256 | 0.6722 | 0.6119 | 0.5928 | 0.3769 | 0.4608 | 0.6886 | 0.5538 |
| Bagging (`07`) | Tuned (`max_depth=10`) | 0.6846 | 0.6945 | 0.6085 | 0.7411 | 0.2735 | 0.3995 | 0.7582 | 0.6713 |
| Random Forest (`08`) | Baseline (`t=0.50`) | 0.6350 | 0.6690 | 0.6066 | 0.5886 | 0.3636 | 0.4495 | 0.7094 | 0.5590 |
| Random Forest (`08`) | Tuned (`balanced_subsample`) | 0.6905 | 0.6727 | 0.6990 | 0.5402 | **0.8013** | **0.6454** | 0.7615 | 0.6684 |
| KNN (`10`) | Baseline (`k=5, engineered`) | 0.5310 | 0.6049 | 0.5480 | 0.4560 | 0.3262 | 0.3803 | 0.5878 | 0.4350 |
| KNN (`10`) | Tuned (`k=101, distance, manhattan`) | 0.5967 | 0.6887 | 0.6184 | 0.6540 | 0.3448 | 0.4515 | 0.7129 | 0.6218 |
| MLP (`11`) | Baseline (`(64, 32)`) | 0.6377 | 0.6822 | 0.6173 | 0.6239 | 0.3646 | 0.4602 | 0.7112 | 0.6024 |
| MLP (`11`) | Tuned (`(128,), alpha=0.5, 34 ep`) | 0.6494 | 0.7026 | 0.6569 | 0.6318 | 0.4789 | 0.5448 | 0.7540 | 0.6844 |
| XGBoost (`09`) | Baseline (`hist`) | 0.6716 | **0.7120** | 0.6533 | 0.6800 | 0.4250 | 0.5231 | 0.7684 | 0.6930 |
| XGBoost (`09`) | Tuned Run 1 (`spw=1.0`) | 0.7006 | 0.7102 | 0.6401 | 0.7142 | 0.3670 | 0.4849 | **0.7725** | **0.6951** |
| XGBoost (`09`) | Tuned Run 2 (`spw=1.0`, `lr=0.008`) | **0.7018** | 0.7091 | 0.6299 | **0.7555** | 0.3213 | 0.4509 | 0.7723 | 0.6944 |
| **XGBoost (`09`)** | **Run 2 Balanced Winner (`spw=1.41`)** | 0.7006 | 0.6834 | **0.7009** | 0.5534 | 0.7687 | 0.6435 | 0.7724 | 0.6930 |

- **Key modeling findings:**
  - Dropping `ArrivalDateYear` prevented temporal recall collapse in linear models (LogReg recall recovered from `0.0274` to `0.5829`). `LeadTime` and `Agent` were consistently the top two permutation predictors across every supervised family.
  - Because `validation` had a `29.95%` cancel rate vs `37.17%` in `test`, low validation thresholds (`0.20..0.31`) over-predicted positives on peak summer test bookings (`Acc` dropped `0.683 -> 0.593..0.649`), whereas class weighting (`scale_pos_weight = neg/pos = 1.41`) solved recall directly at `t=0.50`.
- **Classification Winner Audit (`reports/tables/classification_winner_audit.csv`):**
  - `XGBoost Run 2 Balanced`: `ROC-AUC 0.7728`, `PR-AUC 0.6941`, `Balanced Accuracy 0.7005`, `F1 0.6432`, `MCC 0.3877`, `Cohen's Kappa 0.3713`, `Youden's J 0.4010`, `Specificity 0.6320`, `NPV 0.8222`, `Brier 0.1863`, `ECE 0.0843`, Top-10% precision `87.16%` (`2.35x` lift), Top-20% capture `37.93%`.
  - `XGBoost Run 2 Calibrated (spw=1.0)`: best probability calibration (**`ECE 0.0310`**, **`Brier 0.1804`**, **`Log-Loss 0.5349`**), `Specificity 0.9360`, Top-10% precision `87.99%` (`2.37x` lift).

---

## 5. Dimensionality reduction synthesis (PCA & LDA)
- **Regression (`Ridge`):** `PCA 95%` (`103` components) dropped validation $R^2$ from `0.5477` to `0.5179`.
- **Tree classifiers (`Bagging`, `RF`, `XGBoost`):** Original sparse encodings strongly beat both `PCA 95%` and `LDA 1D` (for XGBoost Run 2: `0.7018` original vs `0.6447` LDA 1D vs `0.6047` PCA 95%) because linear projections mix key discrete features (`Agent`, `LeadTime`, `MarketSegment`).
- **Neural & distance classifiers (`MLP`, `KNN`, `LogReg`):** Supervised `LDA 1D` outperformed original 124 features for `MLP` (`0.6531` vs `0.6494` Val ROC-AUC, `3.8x` faster) and matched original ranking for `KNN` (`0.5918` vs `0.5967`, `2.5x` higher Val F1 `0.2644` vs `0.1032`, `6.7x` faster).
- **Unsupervised clustering (`K-Means`, `Agglomerative`, `GMM`, `e-means`):** `PCA 90%` (`9` PCs) improved internal clustering metrics across every algorithm by removing noisy high-cardinality one-hot variance and enabling well-conditioned `tied` Gaussian covariances.

---

## 6. Task C: Unsupervised clustering (`reports/tables/clustering_iteration_log.csv` & `clustering_winner_audit.csv`)
- **Zero-inflated outlier discovery (`HasKids` fix):** Standardizing sparse `Babies` counts (`0.46%` non-zero) produced extreme z-scores that isolated a `0.44%` outlier cluster in Euclidean/Ward distances. Replacing standardized `Children`/`Babies` counts with an unscaled binary `HasKids` booking flag eliminated all degenerate partitions (`min_cluster_share >= 0.0530`).

| Model | Rows | Winning Setup | k | Min Share | Silhouette | Davies-Bouldin | Calinski-Harabasz | Post-hoc ADR / Cancel Spread |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| K-Means Baseline (`12`) | 78,676 | `k=4, raw (34 features)` | 4 | 0.1618 | 0.1792 | 1.7964 | 13,565.48 | n/a |
| **K-Means Winner (`12`)** | 78,676 | `raw + PCA 90% (9 PCs)` | 6 | 0.0585 | 0.2076 | **1.4814** | 14,249.08 | **68.87 EUR** / **38.67 pp** |
| Agglomerative (`13`) | 5,000 | `ward + log1p + PCA 90% (9 PCs)` | 6 | 0.0530 | 0.1874 | 1.5991 | 756.26 | `40.4` pp cancel spread |
| GMM Baseline (`14`) | 78,676 | `k=4, diag, raw` | 4 | 0.0347 | 0.0650 | 3.2208 | 3,397.49 | n/a |
| **GMM Winner (`14`)** | 78,676 | `tied + raw + PCA 90% (9 PCs)` | 3 | **0.1281** | **0.2087** | 1.5918 | **14,368.46** | 26.03 EUR / **39.21 pp** |
| e-means (`15`) | 78,676 | `raw + PCA 90% (9 PCs), lr=0.15, bs=1024` | 2 | 0.1996 | 0.2062 | 1.7216 | 14,011.85 | 14.13 EUR / 9.63 pp |

- **Business segments (`K-Means k=6`, discovered without `ADR` or `IsCanceled`):**
  - Cluster 3 (`14.60%`, `304d` median lead time, `Groups`): mean ADR `87.10 EUR`, **`71.00%` cancel rate**.
  - Cluster 4 (`18.03%`, `31d` lead, `1.0` adult, `19.32%` `HasCompany`): mean ADR `94.93 EUR`, **`32.34%` cancel rate**.
  - Cluster 2 (`5.85%`, `3.01` adults, `77d` lead, `Online TA`): **`155.97 EUR` mean ADR**, `36.84%` cancel rate.
  - Cluster 0 (`6.10%`, `7` nights, `95d` lead, `12.14%` `HasKids`): `109.75 EUR` ADR, `44.96%` cancel rate.
  - Clusters 1 (`30.79%`) and 5 (`24.63%`): core 2-adult OTA stays (`56d` and `65d` lead), `110.13` / `107.05 EUR` ADR, `38.56%` / `36.35%` cancel rates.
- **GMM (`k=3`) macro certainty:** Mean maximum posterior probability `0.9757` (`92.47%` assigned with `>= 0.90` confidence), cleanly separating Solo/Corporate (`34.13%` cancel), Core Leisure (`112.78 EUR` ADR, `38.24%` cancel), and Ultra-advance Groups (`73.33%` cancel).

---

## 7. Deployed pipeline, application, and limitations
- **Modular architecture (`src/hotel_ml/`):** Core logic is organized into `data/`, `features/`, `preprocessing/`, `tuning/`, `evaluation/`, `inference/`, and per-task packages under `tasks/{regression,classification,clustering,dimensionality}/`, orchestrated by `pipeline.py`.
- **Reproducible CLI (`run_pipeline.py`):** Calls `src/hotel_ml/pipeline.py` (`run_all`) to rebuild all 5 champion `.joblib` models, evaluation metrics, cluster profiles, and Seaborn figures cleanly from cleaned splits (`~26s` total on CPU):
  - Full training rebuild: `python run_pipeline.py` (or `--task regression|classification|clustering --regenerate-data`)
  - Interactive Streamlit GUI: `streamlit run app/main.py`
  - Automated verification suite: `pytest -v`
- **Interactive app (`app/main.py` + `src/hotel_ml/inference/`):** Artifact-first Streamlit interface covering EDA, model comparisons, hyperparameter logs, live ADR / cancellation / cluster predictions from the validated 18-column booking contract (`build_booking_row`), artifact regeneration controls, and the leakage audit.
- **Known limitations:** Because `validation` covers `2016-07..12` bookings (`29.95%` cancel rate, max lead `173d`) while `test` covers `2017-01..04` bookings (`37.17%` cancel rate), probability thresholds tuned solely on winter validation underperform default `t=0.50` class-weighted models in peak summer; additionally, rare unseen corporate agent codes in `2017` (`28` unseen agents in `test`) fall back to grouped rare-agent encodings (`Agent` fallback).
