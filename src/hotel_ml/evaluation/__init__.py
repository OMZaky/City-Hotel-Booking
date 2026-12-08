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
from hotel_ml.evaluation.reporting import (
    save_comparison_table,
    save_json_report,
    write_json,
)

__all__ = [
    "apply_seaborn_theme",
    "evaluate_classification",
    "evaluate_clustering",
    "evaluate_regression",
    "plot_actual_vs_predicted",
    "plot_confusion_matrix",
    "plot_model_comparison",
    "plot_pca_variance",
    "plot_residuals",
    "plot_roc_pr_curves",
    "save_comparison_table",
    "save_json_report",
    "write_json",
]
