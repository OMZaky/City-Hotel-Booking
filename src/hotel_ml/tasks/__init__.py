"""Task-specific training and analysis pipelines for City Hotel (H2)."""

from hotel_ml.tasks.classification import train_classification_models
from hotel_ml.tasks.clustering import EMeansClustering, train_clustering_models
from hotel_ml.tasks.dimensionality import (
    compare_classification_representations,
    compute_pca_variance_profile,
)
from hotel_ml.tasks.regression import train_regression_models

__all__ = [
    "EMeansClustering",
    "compare_classification_representations",
    "compute_pca_variance_profile",
    "train_classification_models",
    "train_clustering_models",
    "train_regression_models",
]
