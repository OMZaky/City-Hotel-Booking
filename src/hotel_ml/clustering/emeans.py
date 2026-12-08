from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import kmeans_plusplus
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline


class EMeansClustering(ClusterMixin, BaseEstimator):
    def __init__(
        self,
        n_clusters: int = 6,
        batch_size: int = 2048,
        n_epochs: int = 25,
        lr_max: float = 0.25,
        lr_min: float = 0.01,
        min_cluster_frac: float = 0.01,
        n_init: int = 3,
        random_state: int | None = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.min_cluster_frac = min_cluster_frac
        self.n_init = n_init
        self.random_state = random_state

    @staticmethod
    def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        x_norm = np.sum(X * X, axis=1, keepdims=True)
        c_norm = np.sum(centers * centers, axis=1)[None, :]
        d2 = x_norm + c_norm - 2.0 * (X @ centers.T)
        return np.maximum(d2, 0.0)

    def _assign_nearest(self, X: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d2 = self._squared_distances(X, centers)
        labels = np.argmin(d2, axis=1)
        d2_min = d2[np.arange(len(X)), labels]
        return labels, d2_min

    def fit(self, X: np.ndarray, y=None) -> EMeansClustering:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or len(X_arr) < self.n_clusters:
            raise ValueError("X must be a 2D array with at least n_clusters rows.")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("X contains non-finite values.")

        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features
        master_rng = np.random.default_rng(self.random_state)

        best_inertia = float("inf")
        best_centers = None
        best_labels = None
        best_history: list[float] = []
        best_revivals = 0

        min_count = max(1, int(np.floor(self.min_cluster_frac * n_samples)))
        batch_sz = max(1, min(self.batch_size, n_samples))

        for _ in range(max(1, int(self.n_init))):
            init_seed = int(master_rng.integers(0, 2**31 - 1))
            init_rng = np.random.default_rng(init_seed)
            centers, _ = kmeans_plusplus(
                X_arr,
                n_clusters=self.n_clusters,
                random_state=init_seed,
            )
            centers = np.asarray(centers, dtype=np.float64).copy()
            history: list[float] = []
            revivals = 0

            for epoch in range(self.n_epochs):
                progress = epoch / max(1, self.n_epochs - 1)
                eta = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1.0 + np.cos(np.pi * progress))
                perm = init_rng.permutation(n_samples)

                for start in range(0, n_samples, batch_sz):
                    batch = X_arr[perm[start : start + batch_sz]]
                    b_labels, _ = self._assign_nearest(batch, centers)
                    for j in range(self.n_clusters):
                        mask = b_labels == j
                        if mask.any():
                            centers[j] = (1.0 - eta) * centers[j] + eta * batch[mask].mean(axis=0)

                full_labels, d2_min = self._assign_nearest(X_arr, centers)
                history.append(float(d2_min.sum()))

                # move empty or tiny clusters to high-error points before last epoch
                if epoch < self.n_epochs - 1:
                    counts = np.bincount(full_labels, minlength=self.n_clusters)
                    dead_ids = [
                        int(cid)
                        for cid in range(self.n_clusters)
                        if counts[cid] == 0 or (counts[cid] < min_count and counts.max() > counts[cid] * 2)
                    ]
                    if dead_ids:
                        top_err_order = np.argsort(d2_min)[::-1]
                        for offset, cid in enumerate(dead_ids):
                            src_idx = int(top_err_order[min(offset, len(top_err_order) - 1)])
                            centers[cid] = X_arr[src_idx] + init_rng.normal(0.0, 1e-4, size=n_features)
                            revivals += 1

            final_labels, final_d2 = self._assign_nearest(X_arr, centers)
            final_inertia = float(final_d2.sum())
            if final_inertia < best_inertia:
                best_inertia = final_inertia
                best_centers = centers.copy()
                best_labels = final_labels.copy()
                best_history = history
                best_revivals = revivals

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.inertia_history_ = best_history
        self.revivals_ = best_revivals
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        labels, _ = self._assign_nearest(X_arr, self.cluster_centers_)
        return labels

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        return np.sqrt(self._squared_distances(X_arr, self.cluster_centers_))

    def fit_predict(self, X: np.ndarray, y=None) -> np.ndarray:
        return self.fit(X, y).labels_


def build_emeans(prep: Any) -> Pipeline:
    return Pipeline(
        [
            ("prep", prep),
            ("pca", PCA(n_components=0.90, random_state=42)),
            (
                "model",
                EMeansClustering(
                    n_clusters=2,
                    batch_size=1024,
                    n_epochs=25,
                    lr_max=0.15,
                    lr_min=0.01,
                    n_init=3,
                    random_state=42,
                ),
            ),
        ]
    )
