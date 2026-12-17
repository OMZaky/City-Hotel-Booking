
from sklearn.mixture import GaussianMixture

from hotel_ml.clustering import RANDOM_STATE


def build():
    return GaussianMixture(
        n_components=6,
        covariance_type="diag",
        reg_covar=1e-3,
        random_state=RANDOM_STATE,
    )


if __name__ == "__main__":
    from hotel_ml.clustering import train_and_save
    pipe, metrics = train_and_save("gmm", build())
    print(metrics)