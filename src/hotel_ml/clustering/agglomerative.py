
from sklearn.cluster import AgglomerativeClustering

from hotel_ml.clustering import FEATURES, RANDOM_STATE, build_preprocess
from hotel_ml.evaluation import evaluate_clustering

SAMPLE_SIZE = 5_000


def build():
    return AgglomerativeClustering(n_clusters=5, linkage="ward")


def run(df):
    sample = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=RANDOM_STATE)
    X = build_preprocess().fit_transform(sample[FEATURES])
    labels = build().fit_predict(X)
    return evaluate_clustering(X, labels,
                               silhouette_sample_size=len(X),
                               random_state=RANDOM_STATE)


if __name__ == "__main__":
    from hotel_ml.clustering import load_final_train, save_metrics
    metrics = run(load_final_train())
    save_metrics("agglomerative", metrics)
    print(metrics)