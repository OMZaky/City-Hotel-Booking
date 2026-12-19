import matplotlib

matplotlib.use("Agg")  # save to file without opening a window
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA

from hotel_ml.clustering import (
    FEATURES,
    PROJECT_ROOT,
    RANDOM_STATE,
    build_preprocess,
    load_final_train,
)
from hotel_ml.inference import GMM_SEGMENT_LABELS, KMEANS_SEGMENT_LABELS, load_model

FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def kmeans_pca_plot(df):
    pipe = load_model("clustering", "kmeans")
    sample = df.sample(n=min(10_000, len(df)), random_state=RANDOM_STATE)
    X = pipe.named_steps["prep"].transform(sample[FEATURES])
    labels = pipe.predict(sample[FEATURES])

    pca = PCA(n_components=2).fit(X)
    Z = pca.transform(X)

    fig, ax = plt.subplots(figsize=(7, 5))
    for c in sorted(set(labels)):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.4,
                   label=KMEANS_SEGMENT_LABELS.get(c, f"Cluster {c}"))
    var = pca.explained_variance_ratio_.sum()
    ax.set_title(f"K-means (k=4) in 2D PCA ({var:.0%} of variance shown)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clust_kmeans_pca2d.png", dpi=150)
    plt.close(fig)


def gmm_pca_plot(df):
    pipe = load_model("clustering", "gmm")
    sample = df.sample(n=min(10_000, len(df)), random_state=RANDOM_STATE)
    X = pipe.named_steps["prep"].transform(sample[FEATURES])
    labels = pipe.predict(sample[FEATURES])

    pca = PCA(n_components=2).fit(X)
    Z = pca.transform(X)

    fig, ax = plt.subplots(figsize=(7, 5))
    for c in sorted(set(labels)):
        m = labels == c
        ax.scatter(
            Z[m, 0],
            Z[m, 1],
            s=5,
            alpha=0.4,
            label=GMM_SEGMENT_LABELS.get(c, f"Cluster {c}"),
        )
    var = pca.explained_variance_ratio_.sum()
    ax.set_title(f"Gaussian Mixture (k=6) in 2D PCA ({var:.0%} of variance shown)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clust_gmm_pca2d.png", dpi=150)
    plt.close(fig)


def agg_dendrogram(df, k=5):
    sample = df.sample(n=min(2_000, len(df)), random_state=RANDOM_STATE)
    X = build_preprocess().fit_transform(sample[FEATURES])
    Z = linkage(X, method="ward")
    cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2  # cut line for k clusters

    fig, ax = plt.subplots(figsize=(8, 5))
    dendrogram(Z, truncate_mode="lastp", p=30, no_labels=True, ax=ax)
    ax.axhline(cut, color="red", linestyle="--", label=f"cut -> {k} clusters")
    ax.set_title("Agglomerative (ward) dendrogram, 2,000-booking sample")
    ax.set_ylabel("Merge distance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clust_agg_dendrogram.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_final_train()
    kmeans_pca_plot(df)
    gmm_pca_plot(df)
    agg_dendrogram(df)
    print("saved to", FIG_DIR)