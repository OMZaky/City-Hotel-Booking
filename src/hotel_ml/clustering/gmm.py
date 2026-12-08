from __future__ import annotations

from typing import Any

from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline


def build_gmm(prep: Any) -> Pipeline:
    return Pipeline(
        [
            ("prep", prep),
            ("pca", PCA(n_components=0.90, random_state=42)),
            (
                "model",
                GaussianMixture(
                    n_components=3,
                    covariance_type="tied",
                    reg_covar=1e-4,
                    n_init=5,
                    max_iter=250,
                    random_state=42,
                ),
            ),
        ]
    )
