"""Saves the classification figures shown in the app, one pair per model in src/hotel_ml/classification:
- clf_<model_id>_confusion_matrix.png: test confusion matrix at the 0.5 cutoff
- clf_<model_id>_roc_pr.png: test ROC curve and precision-recall curve

Every figure comes from the saved artifact scored on the test split (2017 bookings),
the same numbers that train_and_save writes to outputs/classification/model_metrics.json.

Run: python -m hotel_ml.classification.figures   (after the models are trained)
"""
import matplotlib

matplotlib.use("Agg")  # save to file, don't open a window
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from hotel_ml.classification import load_classification_split
from hotel_ml.config import get_figures_dir
from hotel_ml.inference import load_model
from hotel_ml.registry import get_artifact_path, get_models


def save_model_figures(model_id, X_test, y_test, fig_dir):
    spec = next(s for s in get_models("classification") if s.model_id == model_id)
    pipe = load_model("classification", model_id)
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)

    # confusion matrix at the default 0.5 cutoff
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Not canceled", "Canceled"], cmap="Blues", values_format=",d", ax=ax,
    )
    ax.set_title(f"{spec.display_name}\ntest confusion matrix (cutoff 0.5)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / f"clf_{model_id}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC and precision-recall curves
    fpr, tpr, _ = roc_curve(y_test, prob)
    prec, rec, _ = precision_recall_curve(y_test, prob)
    base_rate = float(y_test.mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
    ax1.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, prob):.3f}")
    ax1.plot([0, 1], [0, 1], "--", color="grey", label="random guess")
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate (recall)")
    ax1.set_title("ROC curve")
    ax1.legend(loc="lower right")

    ax2.plot(rec, prec, label=f"AP = {average_precision_score(y_test, prob):.3f}")
    ax2.axhline(base_rate, linestyle="--", color="grey", label=f"cancel rate = {base_rate:.2f}")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-recall curve")
    ax2.legend(loc="upper right")

    fig.suptitle(f"{spec.display_name}, test split", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / f"clf_{model_id}_roc_pr.png", dpi=150)
    plt.close(fig)


def save_classification_figures(model_ids=None):
    fig_dir = get_figures_dir()
    _, _, X_test, y_test = load_classification_split()
    if model_ids is None:
        model_ids = []
        for s in get_models("classification"):
            model_ids.append(s.model_id)
    for model_id in model_ids:
        spec = next(s for s in get_models("classification") if s.model_id == model_id)
        if get_artifact_path(spec).exists():
            save_model_figures(model_id, X_test, y_test, fig_dir)
    print("saved classification figures to", fig_dir)


if __name__ == "__main__":
    save_classification_figures()
