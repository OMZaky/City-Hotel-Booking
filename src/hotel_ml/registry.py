import json
from dataclasses import dataclass

from hotel_ml.config import get_artifacts_dir, get_outputs_dir


@dataclass
class ModelSpec:
    model_id: str
    task: str
    display_name: str
    model_family: str
    artifact_filename: str
    description: str
    is_champion: bool = False


MODEL_REGISTRY = {
    "regression": (
        ModelSpec(
            "xgboost", "regression", "XGBoost Regressor", "XGBoost",
            "xgb_model.joblib",
            "1000 depth-9 boosted trees (lr=0.03, subsample=0.85) on team's 85/15 GroupShuffleSplit.",
            is_champion=True,
        ),
        ModelSpec(
            "hybrid_ridge_xgb", "regression", "Hybrid Ridge + XGBoost", "Hybrid(Ridge+XGB)",
            "hybrid_ridge_xgb_model.joblib",
            "Stage 1 Ridge (alpha=200) linear trend plus Stage 2 XGBoost residuals (clean booking inputs).",
        ),
        ModelSpec(
            "random_forest", "regression", "Random Forest Regressor", "RandomForest",
            "rf_model.joblib",
            "400 depth-30 trees (max_features=0.7) on team's 85/15 GroupShuffleSplit.",
        ),
        ModelSpec(
            "mlp", "regression", "MLP Neural Regressor", "MLP",
            "mlp_model.joblib",
            "Single-hidden-layer ReLU neural network (128 units, alpha=1) on clean booking inputs.",
        ),
        ModelSpec(
            "linear", "regression", "Linear Regression", "Linear",
            "linear_model.joblib",
            "Ordinary least squares linear model on team's selected features (includes DepositType).",
        ),
    ),
    "classification": (
        ModelSpec(
            "xgboost_balanced", "classification", "XGBoost (class-weighted, spw=3)", "XGBoost",
            "xgboost_champion_model.joblib",
            "100 depth-8 boosted trees (lr=0.2, lambda=10); canceled rows weighted 3x, so it favours recall.",
        ),
        ModelSpec(
            "random_forest", "classification", "Random Forest Classifier", "RandomForest",
            "rf_clf_model.joblib",
            "200-tree random forest (depth 20, half the features per split), month instead of year.",
        ),
        ModelSpec(
            "logreg", "classification", "Logistic Regression (L2)", "LogReg",
            "logreg_clf_model.joblib",
            "Scaled logistic regression (C=10, L2 penalty), month instead of year.",
        ),
        ModelSpec(
            "mlp", "classification", "MLP Neural Classifier", "MLP",
            "mlp_clf_model.joblib",
            "Scaled one-layer (32) ReLU neural network (alpha=0.01, lr=0.01), month instead of year.",
        ),
        ModelSpec(
            "knn", "classification", "K-Nearest Neighbors (k=101)", "KNN",
            "knn_clf_model.joblib",
            "Distance-weighted votes of the 101 nearest bookings (Manhattan distance) on scaled features.",
        ),
        ModelSpec(
            "linear_svm", "classification", "Linear SVM (Calibrated)", "LinearSVM",
            "linear_svm_clf_model.joblib",
            "Balanced LinearSVC (C=10.0) wrapped in 5-fold sigmoid calibration on clean booking inputs.",
            is_champion=True,
        ),
    ),
    "clustering": (
        ModelSpec(
            "kmeans", "clustering", "K-Means (k=4)", "KMeans",
            "kmeans_champion_model.joblib",
            "4 booking segments from LeadTime, Adults, Children (k chosen by the elbow method).",
            is_champion=True,
        ),
        ModelSpec(
            "gmm", "clustering", "Gaussian Mixture (k=6, diag)", "GMM",
            "gmm_champion_model.joblib",
            "6 soft-assignment segments from LeadTime, Adults, Children (diagonal covariance).",
        ),
    ),
}

def get_models(task):
    return list(MODEL_REGISTRY[task])


def get_model(task, model_id):
    for spec in MODEL_REGISTRY[task]:
        if spec.model_id == model_id:
            return spec
    raise ValueError(f"Unknown model '{model_id}' for task '{task}'")


def get_champion(task):
    specs = MODEL_REGISTRY[task]
    for spec in specs:
        if spec.is_champion:
            return spec
    return specs[0]


def get_artifact_path(spec):
    return get_artifacts_dir(spec.task) / spec.artifact_filename


def get_model_metrics(task, model_id):
    get_model(task, model_id)
    json_path = get_outputs_dir(task) / "model_metrics.json"
    if json_path.exists():
        with open(json_path) as f:
            saved = json.load(f)
        if isinstance(saved.get(model_id), dict):
            return dict(saved[model_id])
    return {}
