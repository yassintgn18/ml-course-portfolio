# src/pipeline.py
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

CAT_COLS = [
    "workclass",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def build_preprocessor(num_cols=NUM_COLS, cat_cols=CAT_COLS) -> ColumnTransformer:
    """Build the leak-free ColumnTransformer (drops redundant 'education' text)."""
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(transformers=[
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols),
    ])


def build_pipeline(model=None) -> Pipeline:
    """Wrap the preprocessor with a classifier (defaults to LogisticRegression)."""
    if model is None:
        model = LogisticRegression(max_iter=1000)

    return Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("model", model),
    ])