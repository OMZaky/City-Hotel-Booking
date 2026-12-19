import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    davies_bouldin_score,
    f1_score,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier, XGBRegressor

from hotel_ml.classification import load_classification_split
from hotel_ml.classification import make_pipeline as clf_make_pipeline
from hotel_ml.clustering import (
    FEATURES as CLUST_FEATURES,
)
from hotel_ml.clustering import (
    RANDOM_STATE as CLUST_SEED,
)
from hotel_ml.clustering import (
    SILHOUETTE_SAMPLE,
    build_preprocess,
    load_final_train,
)
from hotel_ml.config import (
    get_figures_dir,
    get_outputs_dir,
    get_tables_dir,
    resolve_path,
)
from hotel_ml.data import APPROVED_INPUT_COLUMNS
from hotel_ml.evaluation import write_json
from hotel_ml.preprocessing import (
    NonNegativeRegressor,
    ResidualHybridRegressor,
    make_linear_prep,
    make_tree_prep,
)
from hotel_ml.regression.train import (
    TEAM_FEATURES,
    build_features_matrix,
    load_and_clean,
    split,
)


def _split_row(task, label, frame):
    return {
        "task": task,
        "split": label,
        "rows": len(frame),
        "lead_time_median": round(float(frame["LeadTime"].median()), 1),
        "cancel_rate": round(float(frame["IsCanceled"].mean()), 4),
        "adr_mean": round(float(frame["ADR"].mean()), 2),
        "adr_median": round(float(frame["ADR"].median()), 2),
        "adr_max": round(float(frame["ADR"].max()), 2),
    }


def _load_classification_raw_splits(random_state=42):
    df = pd.read_csv(resolve_path("data/raw/H2.csv"))
    for col in ("Meal", "ReservedRoomType", "AssignedRoomType", "DepositType", "Agent", "Company"):
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()

    df["Agent"] = df["Agent"].replace("NULL", np.nan).fillna("No Agent").astype(str)
    df["Company"] = df["Company"].replace("NULL", np.nan).fillna("No Company").astype(str)
    df = df.dropna(subset=["Children"])
    df["Country"] = df["Country"].fillna("unknown")

    dup_id = df.groupby(list(df.columns), dropna=False).ngroup()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=random_state)
    train_pos, test_pos = next(gss.split(df, groups=dup_id))
    train_pos = np.random.default_rng(random_state).permutation(train_pos)
    return df.iloc[train_pos].copy(), df.iloc[test_pos].copy()


def _load_json(path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def build_split_summary(reg_df, idx_tr, idx_te, tables_dir):
    raw_df = pd.read_csv(resolve_path("data/raw/H2.csv"))
    cleaned_df = pd.read_csv(resolve_path("data/processed/H2.csv"))
    clf_tr, clf_te = _load_classification_raw_splits()
    clust_df = load_final_train()

    reg_tr = reg_df.loc[idx_tr]
    reg_te = reg_df.loc[idx_te]

    splits = [
        _split_row("Regression", "Train (85% GroupShuffleSplit)", reg_tr),
        _split_row("Regression", "Test (15% GroupShuffleSplit)", reg_te),
        _split_row("Classification", "Train (85% GroupShuffleSplit)", clf_tr),
        _split_row("Classification", "Test (15% GroupShuffleSplit)", clf_te),
        _split_row("Clustering", "Fit (final_train.csv)", clust_df),
    ]

    summary = {
        "raw_rows": len(raw_df),
        "cleaned_rows": len(cleaned_df),
        "removed_rows": int(len(raw_df) - len(cleaned_df)),
        "splits": splits,
        "regression_test_ref": {
            "adr_mean": round(float(reg_te["ADR"].mean()), 2),
            "adr_median": round(float(reg_te["ADR"].median()), 2),
        },
    }
    write_json(tables_dir / "app_split_summary.json", summary)
    return cleaned_df


def build_eda_figures(cleaned_df, fig_dir):
    seg_stats = cleaned_df.groupby("MarketSegment").agg(
        count=("ADR", "size"),
        mean_adr=("ADR", "mean"),
        cancel_rate=("IsCanceled", "mean"),
    )
    seg_stats = seg_stats.sort_values("mean_adr", ascending=True)
    segments = list(seg_stats.index)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    ax1.barh(segments, seg_stats["mean_adr"].to_numpy(), color="steelblue")
    ax1.set_xlabel("Mean ADR (EUR)")
    ax1.set_title("Mean ADR by market segment", fontsize=10)

    cancel_pct = seg_stats["cancel_rate"].to_numpy() * 100.0
    ax2.barh(segments, cancel_pct, color="coral")
    ax2.set_xlabel("Cancellation rate (%)")
    ax2.set_title("Cancellation rate by market segment", fontsize=10)

    fig.suptitle(f"City Hotel (H2) overview ({len(cleaned_df):,} cleaned bookings)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_adr_cancel_overview.png", dpi=150)
    plt.close(fig)

    num_cols = [
        "LeadTime",
        "ArrivalDateYear",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Adults",
        "Children",
        "Babies",
        "HasCompany",
        "ADR",
        "IsCanceled",
    ]
    corr = cleaned_df[num_cols].corr().to_numpy()

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(num_cols)))
    ax.set_yticks(range(len(num_cols)))
    ax.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(num_cols, fontsize=8)

    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            val = corr[i, j]
            if abs(val) > 0.5:
                txt_color = "white"
            else:
                txt_color = "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=txt_color)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Numeric feature correlations (cleaned H2)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_feature_correlations.png", dpi=150)
    plt.close(fig)


def build_dr_assets(reg_df, idx_tr, idx_te, fig_dir, tables_dir):
    approved_cols = list(APPROVED_INPUT_COLUMNS)
    x_reg_tr = reg_df.loc[idx_tr, approved_cols].copy()
    x_reg_te = reg_df.loc[idx_te, approved_cols].copy()
    y_reg_tr = reg_df.loc[idx_tr, "ADR"].to_numpy()
    y_reg_te = reg_df.loc[idx_te, "ADR"].to_numpy()

    reg_prep = make_linear_prep(include_year=True, min_agent_freq=50)
    x_reg_tr_mat = reg_prep.fit_transform(x_reg_tr)
    x_reg_te_mat = reg_prep.transform(x_reg_te)

    # pca explained variance curve
    pca_full = PCA().fit(x_reg_tr_mat)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    k90 = int(np.searchsorted(cum_var, 0.90) + 1)
    k95 = int(np.searchsorted(cum_var, 0.95) + 1)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    xs = np.arange(1, len(cum_var) + 1)
    ax.plot(xs, cum_var * 100.0, color="steelblue", linewidth=2)
    ax.axhline(90.0, color="darkorange", linestyle="--", label=f"90% variance ({k90} PCs)")
    ax.axhline(95.0, color="red", linestyle="--", label=f"95% variance ({k95} PCs)")
    ax.axvline(k90, color="darkorange", linestyle=":", alpha=0.7)
    ax.axvline(k95, color="red", linestyle=":", alpha=0.7)
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance (%)")
    ax.set_ylim(0, 105)
    ax.set_title("PCA cumulative explained variance (regression 85% train)", fontsize=10)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "dr_pca_variance.png", dpi=150)
    plt.close(fig)

    # mlp regressor with pca
    pca_reg = PCA(n_components=0.95)
    z_reg_tr = pca_reg.fit_transform(x_reg_tr_mat)
    z_reg_te = pca_reg.transform(x_reg_te_mat)
    mlp_pca = MLPRegressor(
        hidden_layer_sizes=(128,),
        activation="relu",
        alpha=1.0,
        batch_size=512,
        learning_rate_init=0.005,
        max_iter=150,
        tol=1e-3,
        early_stopping=True,
        random_state=42,
    )
    mlp_pca.fit(z_reg_tr, y_reg_tr)
    mlp_pca_pred = np.clip(mlp_pca.predict(z_reg_te), 0.0, None)
    mlp_pca_r2 = float(r2_score(y_reg_te, mlp_pca_pred))

    # classification splits for lda and pca
    x_clf_tr, y_clf_tr, x_clf_te, y_clf_te = load_classification_split()
    clf_prep = make_linear_prep(include_year=False, min_agent_freq=50)
    x_clf_tr_mat = clf_prep.fit_transform(x_clf_tr)
    x_clf_te_mat = clf_prep.transform(x_clf_te)

    # lda 1d separation plot
    lda = LinearDiscriminantAnalysis(n_components=1)
    z_lda_tr = lda.fit_transform(x_clf_tr_mat, y_clf_tr)
    z_lda_te = lda.transform(x_clf_te_mat)
    lda_raw_auc = float(roc_auc_score(y_clf_te, z_lda_te.ravel()))

    mask0 = y_clf_te.to_numpy() == 0
    mask1 = y_clf_te.to_numpy() == 1
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.hist(z_lda_te.ravel()[mask0], bins=50, density=True, alpha=0.55, color="steelblue", label="Not canceled (0)")
    ax.hist(z_lda_te.ravel()[mask1], bins=50, density=True, alpha=0.55, color="coral", label="Canceled (1)")
    ax.set_xlabel("1D LDA projection score")
    ax.set_ylabel("Density")
    ax.set_title(f"Supervised 1D LDA projection (test AUC = {lda_raw_auc:.4f})", fontsize=10)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "dr_lda_separation.png", dpi=150)
    plt.close(fig)

    # pca on classification train split
    pca_clf = PCA(n_components=0.95)
    z_clf_tr = pca_clf.fit_transform(x_clf_tr_mat)
    z_clf_te = pca_clf.transform(x_clf_te_mat)
    k95_clf = int(z_clf_tr.shape[1])

    # linear svm with pca and lda
    svm_pca = CalibratedClassifierCV(
        LinearSVC(C=10.0, class_weight="balanced", max_iter=5000, random_state=42),
        cv=5,
        method="sigmoid",
    )
    svm_pca.fit(z_clf_tr, y_clf_tr)
    svm_pca_auc = float(roc_auc_score(y_clf_te, svm_pca.predict_proba(z_clf_te)[:, 1]))

    svm_lda = CalibratedClassifierCV(
        LinearSVC(C=10.0, class_weight="balanced", max_iter=5000, random_state=42),
        cv=5,
        method="sigmoid",
    )
    svm_lda.fit(z_lda_tr, y_clf_tr)
    svm_lda_auc = float(roc_auc_score(y_clf_te, svm_lda.predict_proba(z_lda_te)[:, 1]))

    # logistic regression with pca and lda
    lr_pca = LogisticRegression(C=10.0, max_iter=1000, random_state=42)
    lr_pca.fit(z_clf_tr, y_clf_tr)
    lr_pca_auc = float(roc_auc_score(y_clf_te, lr_pca.predict_proba(z_clf_te)[:, 1]))

    lr_lda = LogisticRegression(C=10.0, max_iter=1000, random_state=42)
    lr_lda.fit(z_lda_tr, y_clf_tr)
    lr_lda_auc = float(roc_auc_score(y_clf_te, lr_lda.predict_proba(z_lda_te)[:, 1]))

    reg_metrics = _load_json(get_outputs_dir("regression") / "model_metrics.json")
    clf_metrics = _load_json(get_outputs_dir("classification") / "model_metrics.json")
    clust_metrics = _load_json(get_outputs_dir("clustering") / "model_metrics.json")

    mlp_orig = reg_metrics["mlp"]["r2"]
    svm_orig = clf_metrics["linear_svm"]["roc_auc"]
    lr_orig = clf_metrics["logreg"]["roc_auc"]
    km_sil = clust_metrics["kmeans"]["silhouette"]
    gmm_sil = clust_metrics["gmm"]["silhouette"]

    rows = [
        {
            "task": "MLP Regressor (ADR)",
            "without_dr": f"Test R2 {mlp_orig:.4f}",
            "with_pca": f"Test R2 {mlp_pca_r2:.4f} (PCA 95%, {k95} PCs)",
            "with_lda": "n/a (regression)",
            "takeaway": "Compare full scaled inputs vs PCA 95%",
        },
        {
            "task": "Linear SVM (IsCanceled)",
            "without_dr": f"Test AUC {svm_orig:.4f}",
            "with_pca": f"Test AUC {svm_pca_auc:.4f} (PCA 95%, {k95_clf} PCs)",
            "with_lda": f"Test AUC {svm_lda_auc:.4f} (LDA 1D)",
            "takeaway": "Original scaled features beat both reductions",
        },
        {
            "task": "Logistic Regression (IsCanceled)",
            "without_dr": f"Test AUC {lr_orig:.4f}",
            "with_pca": f"Test AUC {lr_pca_auc:.4f} (PCA 95%, {k95_clf} PCs)",
            "with_lda": f"Test AUC {lr_lda_auc:.4f} (LDA 1D)",
            "takeaway": "Measures linear trade-off under PCA and LDA",
        },
        {
            "task": "Clustering K-Means (k=4)",
            "without_dr": f"Sil {km_sil:.4f} (3D scaled)",
            "with_pca": "2D PCA used for plotting only",
            "with_lda": "n/a (unsupervised)",
            "takeaway": "Fit directly on LeadTime, Adults, Children",
        },
        {
            "task": "Clustering GMM (k=6)",
            "without_dr": f"Sil {gmm_sil:.4f} (3D scaled)",
            "with_pca": "2D PCA used for plotting only",
            "with_lda": "n/a (unsupervised)",
            "takeaway": "Fit directly on LeadTime, Adults, Children",
        },
    ]
    pd.DataFrame(rows).to_csv(tables_dir / "dr_comparison.csv", index=False)


def _bvt_row(
    task,
    model,
    metric_name,
    base_score,
    tuned_score,
    secondary_metric,
    base_sec,
    tuned_sec,
    criterion,
    search_space,
    base_cfg,
    tuned_cfg,
):
    return {
        "task": task,
        "model": model,
        "metric_name": metric_name,
        "baseline_score": round(float(base_score), 4),
        "tuned_score": round(float(tuned_score), 4),
        "delta": round(float(tuned_score - base_score), 4),
        "secondary_metric": secondary_metric,
        "baseline_secondary": round(float(base_sec), 4),
        "tuned_secondary": round(float(tuned_sec), 4),
        "optimization_criterion": criterion,
        "search_space": search_space,
        "baseline_config": base_cfg,
        "tuned_config": tuned_cfg,
    }


def build_baseline_vs_tuned(reg_df, idx_tr, idx_te, tables_dir):
    reg_metrics = _load_json(get_outputs_dir("regression") / "model_metrics.json")
    clf_metrics = _load_json(get_outputs_dir("classification") / "model_metrics.json")
    clust_metrics = _load_json(get_outputs_dir("clustering") / "model_metrics.json")

    rows = []

    # regression baselines
    y_reg_tr = reg_df.loc[idx_tr, "ADR"].to_numpy()
    y_reg_te = reg_df.loc[idx_te, "ADR"].to_numpy()
    approved_cols = list(APPROVED_INPUT_COLUMNS)
    x_reg_tr_clean = reg_df.loc[idx_tr, approved_cols].copy()
    x_reg_te_clean = reg_df.loc[idx_te, approved_cols].copy()

    # linear regression
    x_lin = build_features_matrix(reg_df, TEAM_FEATURES["linear"])
    lin_base = LinearRegression()
    lin_base.fit(x_lin.loc[idx_tr], y_reg_tr)
    lin_pred = lin_base.predict(x_lin.loc[idx_te])
    rows.append(_bvt_row(
        "regression",
        "Linear Regression",
        "Test R2",
        r2_score(y_reg_te, lin_pred),
        reg_metrics["linear"]["r2"],
        "RMSE (EUR)",
        root_mean_squared_error(y_reg_te, lin_pred),
        reg_metrics["linear"]["rmse"],
        "OLS baseline (feature selection)",
        "Feature groups selected (fit_intercept=True)",
        "OLS default (no penalty)",
        "Selected 9 groups (includes DepositType)",
    ))

    # random forest
    x_rf = build_features_matrix(reg_df, TEAM_FEATURES["random_forest"])
    rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)
    rf_base.fit(x_rf.loc[idx_tr], y_reg_tr)
    rf_pred = rf_base.predict(x_rf.loc[idx_te])
    rows.append(_bvt_row(
        "regression",
        "Random Forest Regressor",
        "Test R2",
        r2_score(y_reg_te, rf_pred),
        reg_metrics["random_forest"]["r2"],
        "RMSE (EUR)",
        root_mean_squared_error(y_reg_te, rf_pred),
        reg_metrics["random_forest"]["rmse"],
        "CV / Val RMSE",
        "n_estimators, max_depth, max_features, min_samples_leaf",
        "n_estimators=100, max_depth=None, max_features=1.0",
        "n_estimators=400, max_depth=30, max_features=0.7",
    ))

    # xgboost
    x_xgb = build_features_matrix(reg_df, TEAM_FEATURES["xgboost"])
    xgb_base = XGBRegressor(tree_method="hist", random_state=42, n_jobs=-1)
    xgb_base.fit(x_xgb.loc[idx_tr], y_reg_tr)
    xgb_pred = xgb_base.predict(x_xgb.loc[idx_te])
    rows.append(_bvt_row(
        "regression",
        "XGBoost Regressor",
        "Test R2",
        r2_score(y_reg_te, xgb_pred),
        reg_metrics["xgboost"]["r2"],
        "RMSE (EUR)",
        root_mean_squared_error(y_reg_te, xgb_pred),
        reg_metrics["xgboost"]["rmse"],
        "CV / Val RMSE",
        "n_estimators, learning_rate, max_depth, subsample, reg_lambda",
        "n_estimators=100, lr=0.3, max_depth=6",
        "n_estimators=1000, lr=0.03, max_depth=9, subsample=0.85",
    ))

    # mlp
    mlp_base = Pipeline([
        ("prep", make_linear_prep(include_year=True, min_agent_freq=50)),
        ("model", NonNegativeRegressor(
            MLPRegressor(max_iter=150, early_stopping=True, random_state=42),
            min_value=0.0,
        )),
    ])
    mlp_base.fit(x_reg_tr_clean, y_reg_tr)
    mlp_pred = mlp_base.predict(x_reg_te_clean)
    rows.append(_bvt_row(
        "regression",
        "MLP Neural Regressor",
        "Test R2",
        r2_score(y_reg_te, mlp_pred),
        reg_metrics["mlp"]["r2"],
        "RMSE (EUR)",
        root_mean_squared_error(y_reg_te, mlp_pred),
        reg_metrics["mlp"]["rmse"],
        "3-fold CV RMSE",
        "hidden_layer_sizes, alpha, learning_rate_init",
        "(100,), alpha=0.0001, lr=0.001",
        "(128,), alpha=1.0, batch_size=512, lr=0.005",
    ))

    # hybrid ridge + xgboost
    hyb_base = ResidualHybridRegressor(
        linear_estimator=Pipeline([
            ("prep", make_linear_prep(include_year=True, min_agent_freq=50)),
            ("model", Ridge(alpha=1.0)),
        ]),
        residual_estimator=Pipeline([
            ("prep", make_tree_prep(include_month=False, add_cyclical=False, add_ratios=False, min_agent_freq=100)),
            ("model", XGBRegressor(tree_method="hist", random_state=42, n_jobs=-1)),
        ]),
        min_value=0.0,
    )
    hyb_base.fit(x_reg_tr_clean, y_reg_tr)
    hyb_pred = hyb_base.predict(x_reg_te_clean)
    rows.append(_bvt_row(
        "regression",
        "Hybrid Ridge + XGBoost",
        "Test R2",
        r2_score(y_reg_te, hyb_pred),
        reg_metrics["hybrid_ridge_xgb"]["r2"],
        "RMSE (EUR)",
        root_mean_squared_error(y_reg_te, hyb_pred),
        reg_metrics["hybrid_ridge_xgb"]["rmse"],
        "3-fold CV RMSE",
        "ridge_alpha, xgb max_depth, min_child_weight, subsample, reg_lambda",
        "ridge_alpha=1.0, xgb default (100 trees, depth=6)",
        "ridge_alpha=200.0, xgb 600 trees, depth=7, lr=0.04, reg_lambda=5",
    ))

    # classification baselines
    x_clf_tr, y_clf_tr, x_clf_te, y_clf_te = load_classification_split()
    y_clf_te_arr = y_clf_te.to_numpy()

    # linear svm
    svm_base = Pipeline([
        ("prep", make_linear_prep(include_year=False, min_agent_freq=50)),
        ("model", CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=5000, random_state=42),
            cv=5,
            method="sigmoid",
        )),
    ])
    svm_base.fit(x_clf_tr, y_clf_tr)
    svm_prob = svm_base.predict_proba(x_clf_te)[:, 1]
    rows.append(_bvt_row(
        "classification",
        "Linear SVM (Calibrated)",
        "Test ROC-AUC",
        roc_auc_score(y_clf_te_arr, svm_prob),
        clf_metrics["linear_svm"]["roc_auc"],
        "F1 (0.5)",
        f1_score(y_clf_te_arr, (svm_prob >= 0.5).astype(int)),
        clf_metrics["linear_svm"]["f1"],
        "3-fold CV ROC-AUC",
        "C, class_weight",
        "C=1.0, class_weight=None",
        "C=10.0, class_weight=balanced",
    ))

    # xgboost
    xclf_base = clf_make_pipeline(XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1))
    xclf_base.fit(x_clf_tr, y_clf_tr)
    xclf_prob = xclf_base.predict_proba(x_clf_te)[:, 1]
    rows.append(_bvt_row(
        "classification",
        "XGBoost (class-weighted, spw=3)",
        "Test ROC-AUC",
        roc_auc_score(y_clf_te_arr, xclf_prob),
        clf_metrics["xgboost_balanced"]["roc_auc"],
        "F1 (0.5)",
        f1_score(y_clf_te_arr, (xclf_prob >= 0.5).astype(int)),
        clf_metrics["xgboost_balanced"]["f1"],
        "CV ROC-AUC / Recall",
        "learning_rate, max_depth, min_child_weight, reg_lambda, scale_pos_weight",
        "lr=0.3, depth=6, spw=1",
        "lr=0.2, depth=8, mcw=5, reg_lambda=10, spw=3",
    ))

    # random forest
    rfc_base = clf_make_pipeline(RandomForestClassifier(random_state=42, n_jobs=-1))
    rfc_base.fit(x_clf_tr, y_clf_tr)
    rfc_prob = rfc_base.predict_proba(x_clf_te)[:, 1]
    rows.append(_bvt_row(
        "classification",
        "Random Forest Classifier",
        "Test ROC-AUC",
        roc_auc_score(y_clf_te_arr, rfc_prob),
        clf_metrics["random_forest"]["roc_auc"],
        "F1 (0.5)",
        f1_score(y_clf_te_arr, (rfc_prob >= 0.5).astype(int)),
        clf_metrics["random_forest"]["f1"],
        "CV ROC-AUC",
        "n_estimators, max_depth, max_features",
        "n_estimators=100, max_depth=None, max_features=sqrt",
        "n_estimators=200, max_depth=20, max_features=0.5",
    ))

    # mlp
    mlpc_base = clf_make_pipeline(MLPClassifier(max_iter=150, early_stopping=True, random_state=42))
    mlpc_base.fit(x_clf_tr, y_clf_tr)
    mlpc_prob = mlpc_base.predict_proba(x_clf_te)[:, 1]
    rows.append(_bvt_row(
        "classification",
        "MLP Neural Classifier",
        "Test ROC-AUC",
        roc_auc_score(y_clf_te_arr, mlpc_prob),
        clf_metrics["mlp"]["roc_auc"],
        "F1 (0.5)",
        f1_score(y_clf_te_arr, (mlpc_prob >= 0.5).astype(int)),
        clf_metrics["mlp"]["f1"],
        "CV ROC-AUC",
        "hidden_layer_sizes, alpha, learning_rate_init",
        "(100,), alpha=0.0001, lr=0.001",
        "(32,), alpha=0.01, lr=0.01",
    ))

    # knn
    knn_base = Pipeline([
        ("prep", make_linear_prep(include_year=False, min_agent_freq=50)),
        ("model", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
    ])
    knn_base.fit(x_clf_tr, y_clf_tr)
    knn_prob = knn_base.predict_proba(x_clf_te)[:, 1]
    rows.append(_bvt_row(
        "classification",
        "K-Nearest Neighbors (k=101)",
        "Test ROC-AUC",
        roc_auc_score(y_clf_te_arr, knn_prob),
        clf_metrics["knn"]["roc_auc"],
        "F1 (0.5)",
        f1_score(y_clf_te_arr, (knn_prob >= 0.5).astype(int)),
        clf_metrics["knn"]["f1"],
        "CV ROC-AUC",
        "n_neighbors, weights, metric",
        "k=5, uniform, euclidean",
        "k=101, distance, manhattan",
    ))

    # logistic regression
    lr_base = clf_make_pipeline(LogisticRegression(C=1.0, max_iter=1000, random_state=42))
    lr_base.fit(x_clf_tr, y_clf_tr)
    lr_prob = lr_base.predict_proba(x_clf_te)[:, 1]
    rows.append(_bvt_row(
        "classification",
        "Logistic Regression (L2)",
        "Test ROC-AUC",
        roc_auc_score(y_clf_te_arr, lr_prob),
        clf_metrics["logreg"]["roc_auc"],
        "F1 (0.5)",
        f1_score(y_clf_te_arr, (lr_prob >= 0.5).astype(int)),
        clf_metrics["logreg"]["f1"],
        "CV ROC-AUC",
        "C, penalty / solver",
        "C=1.0, L2",
        "C=10.0, L2",
    ))

    # clustering baselines
    clust_df = load_final_train()
    x_clust = build_preprocess().fit_transform(clust_df[CLUST_FEATURES])

    km_base = KMeans(n_clusters=8, random_state=CLUST_SEED, n_init=10)
    km_labels = km_base.fit_predict(x_clust)
    km_sil = silhouette_score(x_clust, km_labels, sample_size=SILHOUETTE_SAMPLE, random_state=CLUST_SEED)
    km_db = davies_bouldin_score(x_clust, km_labels)
    rows.append(_bvt_row(
        "clustering",
        "K-Means (k=4)",
        "Silhouette",
        km_sil,
        clust_metrics["kmeans"]["silhouette"],
        "Davies-Bouldin",
        km_db,
        clust_metrics["kmeans"]["davies_bouldin"],
        "Elbow + Silhouette",
        "k in 2..10",
        "n_clusters=8 (sklearn default)",
        "n_clusters=4, n_init=10",
    ))

    gmm_base = GaussianMixture(n_components=2, covariance_type="full", random_state=CLUST_SEED)
    gmm_labels = gmm_base.fit_predict(x_clust)
    gmm_sil = silhouette_score(x_clust, gmm_labels, sample_size=SILHOUETTE_SAMPLE, random_state=CLUST_SEED)
    gmm_db = davies_bouldin_score(x_clust, gmm_labels)
    rows.append(_bvt_row(
        "clustering",
        "Gaussian Mixture (k=6, diag)",
        "Silhouette",
        gmm_sil,
        clust_metrics["gmm"]["silhouette"],
        "Davies-Bouldin",
        gmm_db,
        clust_metrics["gmm"]["davies_bouldin"],
        "BIC + Silhouette",
        "n_components in 2..8, covariance_type",
        "k=2, full covariance",
        "k=6, diag covariance",
    ))

    agg_sample = clust_df.sample(n=min(2000, len(clust_df)), random_state=CLUST_SEED)
    x_agg = build_preprocess().fit_transform(agg_sample[CLUST_FEATURES])
    agg_base = AgglomerativeClustering(n_clusters=2, linkage="ward")
    agg_labels = agg_base.fit_predict(x_agg)
    agg_sil = silhouette_score(x_agg, agg_labels)
    agg_db = davies_bouldin_score(x_agg, agg_labels)
    rows.append(_bvt_row(
        "clustering",
        "Agglomerative (Ward, k=5)",
        "Silhouette",
        agg_sil,
        clust_metrics["agglomerative"]["silhouette"],
        "Davies-Bouldin",
        agg_db,
        clust_metrics["agglomerative"]["davies_bouldin"],
        "Dendrogram + Silhouette",
        "n_clusters in 2..8, linkage (2,000-row sample)",
        "k=2, ward (sklearn default)",
        "k=5, ward (2,000-row sample)",
    ))

    pd.DataFrame(rows).to_csv(tables_dir / "baseline_vs_tuned.csv", index=False)


def build_all_app_assets():
    fig_dir = get_figures_dir()
    tables_dir = get_tables_dir()
    reg_df, dup_id, _ = load_and_clean()
    idx_tr, idx_te = split(reg_df, dup_id)

    cleaned_df = build_split_summary(reg_df, idx_tr, idx_te, tables_dir)
    build_eda_figures(cleaned_df, fig_dir)
    build_dr_assets(reg_df, idx_tr, idx_te, fig_dir, tables_dir)
    build_baseline_vs_tuned(reg_df, idx_tr, idx_te, tables_dir)
    print("saved app tables and EDA/DR figures to", tables_dir, "and", fig_dir)


if __name__ == "__main__":
    build_all_app_assets()
