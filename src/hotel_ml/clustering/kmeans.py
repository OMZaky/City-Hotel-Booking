
from sklearn.cluster import KMeans

from hotel_ml.clustering import RANDOM_STATE


def build():
    return KMeans(n_clusters=4, init="random", n_init=10, random_state=RANDOM_STATE)


if __name__ == "__main__":
    from hotel_ml.clustering import train_and_save
    pipe, metrics = train_and_save("kmeans", build())
    print(metrics)