from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline


def build_kmeans(prep):
    return Pipeline([
        ("prep", prep),
        ("pca", PCA(n_components=0.90, random_state=42)),
        ("model", KMeans(n_clusters=6, n_init=10, random_state=42)),
    ])
