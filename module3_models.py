"""Classify same-day AQI from six pollutant readings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATA_PATH = Path("city_day.csv")
AQI_THRESHOLD = 100
FEATURE_COLUMNS = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"]


def load_project_frame(path: Path = DATA_PATH) -> tuple[pd.DataFrame, str, list[str]]:
    required = ["City", "Date", *FEATURE_COLUMNS, "AQI"]
    frame = pd.read_csv(path, usecols=required)
    frame["Date"] = pd.to_datetime(frame["Date"], format="%Y-%m-%d")
    if frame.duplicated(["City", "Date"]).any():
        raise ValueError("Duplicate city-day observations")
    for column in [*FEATURE_COLUMNS, "AQI"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna().copy()
    if frame.empty:
        raise ValueError("No complete city-day observations")
    frame["label"] = (frame["AQI"] >= AQI_THRESHOLD).astype(int)
    return frame, "label", FEATURE_COLUMNS


def split_features_labels(frame, label_column, features, split="time"):
    X, y = frame[features], frame[label_column]
    if split == "random":
        return train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
        )
    if split != "time":
        raise ValueError("Choose time or random")
    train = frame["Date"] < "2020-01-01"
    if train.all() or y[train].nunique() != 2:
        raise ValueError(
            "Need both classes before 2020 and observations from 2020 onward"
        )
    return X[train], X[~train], y[train], y[~train]


def evaluate_model(name: str, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return {
        "name": name,
        "accuracy": accuracy_score(y_test, predictions),
        "confusion_matrix": confusion_matrix(y_test, predictions),
        "report": classification_report(y_test, predictions, zero_division=0),
    }


def run_all_models(path=DATA_PATH, split="time"):
    frame, label_column, features = load_project_frame(path)
    X_train, X_test, y_train, y_test = split_features_labels(
        frame, label_column, features, split
    )
    median_threshold = np.nanmedian(X_train.values, axis=0)

    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        ),
        "Decision Tree": make_pipeline(
            DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
        ),
        "Gaussian NB": make_pipeline(
            GaussianNB(),
        ),
        "Multinomial NB": make_pipeline(
            FunctionTransformer(
                lambda data: np.clip(data, a_min=0, a_max=None), validate=False
            ),
            MultinomialNB(),
        ),
        "Bernoulli NB": make_pipeline(
            FunctionTransformer(
                lambda data: (data > median_threshold).astype(int), validate=False
            ),
            BernoulliNB(),
        ),
        "Categorical NB": make_pipeline(
            KBinsDiscretizer(
                n_bins=4,
                encode="ordinal",
                strategy="quantile",
                quantile_method="averaged_inverted_cdf",
            ),
            FunctionTransformer(lambda data: data.astype(int), validate=False),
            CategoricalNB(min_categories=4),
        ),
        "Support Vector Machine": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE),
        ),
    }

    results = [
        evaluate_model(name, model, X_train, X_test, y_train, y_test)
        for name, model in models.items()
    ]

    return frame, X_train, X_test, y_train, y_test, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--split", choices=("time", "random"), default="time")
    args = parser.parse_args()
    try:
        frame, X_train, X_test, y_train, y_test, results = run_all_models(
            args.data, args.split
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Split: {args.split}")
    print(f"Rows: {len(frame)}")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    for result in results:
        print("\n" + result["name"])
        print(f"Accuracy: {result['accuracy']:.4f}")
        print(result["confusion_matrix"])
        print(result["report"])
