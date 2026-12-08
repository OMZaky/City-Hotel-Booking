from __future__ import annotations

from typing import Any

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline


def build_kmeans(prep: Any) -> Pipeline:
    return Pipeline(
        [
            ("prep", prep),
            ("pca", PCA(n_components=0.90, random_state=42)),
            ("model", KMeans(n_clusters=6, n_init=10, random_state=42)),
        ]
    )
