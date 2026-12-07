"""Unified evaluation metrics, Seaborn visualization utilities, and table reporting."""

from hotel_ml.evaluation.metrics import (
    evaluate_classification,
    evaluate_clustering,
    evaluate_regression,
)
from hotel_ml.evaluation.plots import (
    apply_seaborn_theme,
    plot_actual_vs_predicted,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_pca_variance,
    plot_residuals,
    plot_roc_pr_curves,
)
from hotel_ml.evaluation.reporting import save_comparison_table, save_json_report

__all__ = [
    "evaluate_regression",
    "evaluate_classification",
    "evaluate_clustering",
    "apply_seaborn_theme",
    "plot_model_comparison",
    "plot_actual_vs_predicted",
    "plot_residuals",
    "plot_confusion_matrix",
    "plot_roc_pr_curves",
    "plot_pca_variance",
    "save_comparison_table",
    "save_json_report",
]
