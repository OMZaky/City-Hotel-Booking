import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

from preprocessing import RANDOM_STATE


def score(X, labels):
    sizes = np.bincount(labels)
    return {
        "silhouette": float(silhouette_score(X, labels, sample_size=min(10_000, len(X)), random_state=RANDOM_STATE)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "smallest_%": float(100 * sizes.min() / sizes.sum()),
    }


def plot_pca(X, labels, title):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_2d = pca.fit_transform(X)
    plt.figure(figsize=(6, 5))
    plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, s=3, cmap="tab10")
    plt.title(f"{title} (PCA explains {pca.explained_variance_ratio_.sum():.0%} of variance)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()
