from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

PROJECT_ROOT = Path.cwd()
while not (PROJECT_ROOT / "data").exists() and PROJECT_ROOT != PROJECT_ROOT.parent:
    PROJECT_ROOT = PROJECT_ROOT.parent
DATA_DIR = PROJECT_ROOT / "data/processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


FEATURES = ["LeadTime", "Adults", "Children"]


def load_train():
    return pd.read_csv(DATA_DIR / "train.csv")
def load_final_train():
    return pd.read_csv(DATA_DIR / "final_train.csv")
def build_preprocess():
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), FEATURES),
    ])