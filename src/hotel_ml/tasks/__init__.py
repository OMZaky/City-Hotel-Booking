"""Task-specific training and analysis pipelines for City Hotel (H2)."""

from hotel_ml.tasks.classification import train_classification_champion
from hotel_ml.tasks.clustering import EMeansClustering, train_clustering_champions
from hotel_ml.tasks.dimensionality import (
    compare_classification_representations,
    compute_pca_variance_profile,
)
from hotel_ml.tasks.regression import train_regression_champion

__all__ = [
    "EMeansClustering",
    "compare_classification_representations",
    "compute_pca_variance_profile",
    "train_classification_champion",
    "train_clustering_champions",
    "train_regression_champion",
]
