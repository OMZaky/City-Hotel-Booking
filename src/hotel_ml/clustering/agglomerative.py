import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit

from hotel_ml.evaluation import evaluate_clustering
from hotel_ml.preprocessing import build_clustering_preprocessor


def run_agglomerative(df, x_cluster, num_cols, cat_cols, bin_cols, log1p_cols, sample_n=5000):
    seg_counts = df["MarketSegment"].value_counts()
    rare = seg_counts[seg_counts < 10].index
    strata = df["MarketSegment"].where(~df["MarketSegment"].isin(rare), "Other")
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=sample_n, random_state=42)
    sample_idx, _ = next(splitter.split(df, strata))

    prep = build_clustering_preprocessor(num_cols, cat_cols, binary_cols=bin_cols, log1p_cols=log1p_cols, use_log1p=True)
    x_sample = prep.fit_transform(x_cluster.iloc[np.sort(sample_idx)])
    x_pca = PCA(n_components=0.90, random_state=42).fit_transform(x_sample)
    labels = AgglomerativeClustering(n_clusters=6, linkage="ward").fit_predict(x_pca)
    return evaluate_clustering(x_pca, labels, silhouette_sample_size=sample_n, random_state=42)
