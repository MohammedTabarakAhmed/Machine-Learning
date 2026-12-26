"""Deterministic model loading, fitting, metrics, and inference for the showcase."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_iris,
    make_blobs,
    make_circles,
    make_classification,
    make_moons,
)
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from catalog import MODEL_CATALOG, get_model

ROOT = Path(__file__).resolve().parent
TRAVEL_FEATURES = [
    "Age", "DurationOfPitch", "CityTier", "NumberOfPersonVisiting", "NumberOfFollowups",
    "PreferredPropertyStar", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
CAR_FEATURES = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]
FIRE_FEATURES = ["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "DC", "ISI", "BUI"]


@dataclass
class ModelRun:
    model: dict[str, Any]
    estimator: BaseEstimator
    feature_names: list[str]
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray | None
    y_test: np.ndarray | None
    metrics: dict[str, float]
    is_clustering: bool = False
    is_anomaly: bool = False
    is_projection: bool = False
    input_scaler: StandardScaler | None = None
    observed_x_train: np.ndarray | None = None

    def predict(self, values: list[float] | np.ndarray) -> np.ndarray:
        sample = np.asarray(values, dtype=float).reshape(1, -1)
        if self.input_scaler is not None:
            sample = self.input_scaler.transform(sample)
        if self.is_clustering:
            labels = np.asarray(self.estimator.labels_)
            nearest = int(np.argmin(np.sum((self.x_train - sample) ** 2, axis=1)))
            return np.asarray([labels[nearest]])
        return np.asarray(self.estimator.predict(sample))


def _classification_data(model_id: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    settings = {
        "logistic-synthetic-classification": (1000, 10, 2, 2, 0, 42),
        "knn-synthetic-classification": (1000, 3, 2, 1, 0, 999),
        "svm-synthetic-classification": (1000, 2, 2, 0, 0, 42),
        "svm-rbf-synthetic": (1000, 2, 2, 0, 0, 42),
        "svm-polynomial-synthetic": (1000, 2, 2, 0, 0, 42),
        "logistic-multiclass": (1000, 20, 5, 2, 0, 42),
        "logistic-imbalanced": (10000, 2, 2, 0, 0, 10),
        "logistic-roc": (1000, 20, 2, 2, 0, 10),
    }
    samples, n_features, informative, redundant, repeated, seed = settings[model_id]
    extra: dict[str, Any] = {}
    if model_id == "logistic-multiclass":
        extra["n_classes"] = 3
    elif model_id == "logistic-imbalanced":
        extra.update(n_clusters_per_class=1, weights=[0.99])
    if model_id.startswith("svm-"):
        extra["class_sep"] = 2
    x, y = make_classification(
        n_samples=samples, n_features=n_features, n_informative=informative,
        n_redundant=redundant, n_repeated=repeated, random_state=seed, **extra,
    )
    return x, y, [f"feature_{i}" for i in range(1, n_features + 1)]


def _engineered_circle_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    x = np.linspace(-5.0, 5.0, 100)
    outer_y = np.sqrt(10**2 - x**2)
    outer_x = np.hstack([x, -x])
    outer_y = np.hstack([outer_y, -outer_y])
    inner_y = np.sqrt(5**2 - x**2)
    inner_x = np.hstack([x, -x])
    inner_y = np.hstack([inner_y, -inner_y])
    x1 = np.concatenate([outer_y, inner_y])
    x2 = np.concatenate([outer_x, inner_x])
    labels = np.concatenate([np.zeros(len(outer_x)), np.ones(len(inner_x))])
    x_values = np.column_stack([x1, x2, x1**2, x2**2, x1 * x2])
    return x_values, labels, ["X1", "X2", "X1_square", "X2_square", "X1_X2"]


def _tabular_data(model_id: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if model_id == "diabetes-tree-regression":
        dataset = load_diabetes()
        return dataset.data, dataset.target, list(dataset.feature_names)
    if model_id == "iris-tree-classification" or model_id == "agglomerative-iris":
        dataset = load_iris()
        if model_id == "agglomerative-iris":
            scaled = StandardScaler().fit_transform(dataset.data)
            projected = PCA(n_components=2, random_state=42).fit_transform(scaled)
            return projected, dataset.target, ["Principal component 1", "Principal component 2"]
        return dataset.data, dataset.target, list(dataset.feature_names)
    if model_id == "pca-breast-cancer-showcase":
        dataset = load_breast_cancer()
        return dataset.data, dataset.target, list(dataset.feature_names)
    if model_id.startswith("travel-") or model_id in {
        "adaboost-travel-classification", "adaboost-travel-regression",
        "gradient-boosting-travel-classification", "gradient-boosting-travel-regression",
    }:
        frame = pd.read_csv(ROOT / "Random+Forest" / "Travels.csv")
        x = frame[TRAVEL_FEATURES].apply(pd.to_numeric, errors="coerce")
        x = x.fillna(x.median()).to_numpy(dtype=float)
        return x, frame["ProdTaken"].to_numpy(), TRAVEL_FEATURES
    if model_id.startswith("cardekho-"):
        frame = pd.read_csv(ROOT / "Random+Forest" / "cardekho_imputated.csv")
        x_frame = frame[CAR_FEATURES].apply(pd.to_numeric, errors="coerce")
        x_frame = x_frame.fillna(x_frame.median())
        y = pd.to_numeric(frame["selling_price"], errors="coerce")
        valid = y.notna()
        return x_frame.loc[valid].to_numpy(dtype=float), y.loc[valid].to_numpy(dtype=float), CAR_FEATURES
    if model_id.startswith("fires-"):
        frame = pd.read_csv(ROOT / "Algerian+forest+fire+analysis" / "Algerian_forest_fires__cleaned_dataset.csv")
        for feature in [*FIRE_FEATURES, "FWI"]:
            frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
        frame = frame.dropna(subset=[*FIRE_FEATURES, "FWI"])
        return frame[FIRE_FEATURES].to_numpy(dtype=float), frame["FWI"].to_numpy(dtype=float), FIRE_FEATURES
    if model_id == "economic-linear-regression":
        frame = pd.read_csv(ROOT / "Multiple+Linear+regression" / "economic_index.csv")
        features = ["year", "interest_rate", "unemployment_rate"]
        return frame[features].to_numpy(dtype=float), frame["index_price"].to_numpy(dtype=float), features
    if model_id == "height-weight-linear-regression":
        frame = pd.read_csv(ROOT / "Random+Forest" / "Simple+Linear+regression" / "height-weight.csv")
        return frame[["Weight"]].to_numpy(dtype=float), frame["Height"].to_numpy(dtype=float), ["Weight"]
    if model_id == "healthcare-isolation-forest":
        frame = pd.read_csv(
            ROOT / "Anomaly+Detection+Using+AI" / "health_care.zip",
            usecols=["Age", "Billing Amount", "Room Number"],
        )
        features = ["Age", "Billing Amount", "Room Number"]
        x_frame = frame[features].apply(pd.to_numeric, errors="coerce")
        x_frame = x_frame.fillna(x_frame.median()).iloc[:5000]
        return x_frame.to_numpy(dtype=float), np.zeros(len(x_frame)), features
    raise KeyError(f"No tabular data loader for {model_id}")


def _data(model_id: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if model_id in {
        "logistic-synthetic-classification", "knn-synthetic-classification",
        "svm-synthetic-classification", "svm-rbf-synthetic", "svm-polynomial-synthetic",
        "logistic-multiclass", "logistic-imbalanced", "logistic-roc",
    }:
        return _classification_data(model_id)
    if model_id == "svm-kernel-engineered-circles":
        return _engineered_circle_data()
    if model_id in {"adaboost-travel-regression", "gradient-boosting-travel-regression"}:
        x, y, features = _tabular_data(model_id)
        return x, np.asarray(y, dtype=float), features
    if model_id == "dbscan-silhouette-circles":
        x, _ = make_circles(n_samples=1000, factor=0.3, noise=0.8, random_state=42)
        return x, np.zeros(len(x)), ["feature_1", "feature_2"]
    if model_id == "polynomial-regression":
        x = np.linspace(0, 10, 300).reshape(-1, 1)
        y = 0.5 * x[:, 0] ** 2 + 1.5 * x[:, 0] + 2 + np.random.default_rng(42).random(len(x))
        return x, y, ["x"]
    if model_id == "kmeans-blobs":
        x, _ = make_blobs(n_samples=1000, centers=3, cluster_std=0.8, random_state=42)
        return x, np.zeros(len(x)), ["feature_1", "feature_2"]
    if model_id == "dbscan-moons":
        x, _ = make_moons(n_samples=300, noise=0.05, random_state=42)
        return x, np.zeros(len(x)), ["feature_1", "feature_2"]
    if model_id == "dbscan-circles":
        x, _ = make_circles(n_samples=750, factor=0.5, noise=0.7, random_state=42)
        return x, np.zeros(len(x)), ["feature_1", "feature_2"]
    if model_id == "lof-circles":
        x, _ = make_circles(n_samples=750, factor=0.3, noise=0.7, random_state=42)
        return x, np.zeros(len(x)), ["feature_1", "feature_2"]
    return _tabular_data(model_id)


def _estimator(model_id: str) -> BaseEstimator:
    if model_id == "diabetes-tree-regression":
        return DecisionTreeRegressor(max_depth=4, random_state=42)
    if model_id == "iris-tree-classification":
        return DecisionTreeClassifier(max_depth=4, random_state=42)
    if model_id.startswith("logistic-"):
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, solver="liblinear", random_state=42))
    if model_id == "knn-synthetic-classification":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance"))
    if model_id == "svm-synthetic-classification":
        return make_pipeline(StandardScaler(), SVC(kernel="linear", probability=True, random_state=42))
    if model_id == "svm-rbf-synthetic":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=42))
    if model_id == "svm-polynomial-synthetic":
        return make_pipeline(StandardScaler(), SVC(kernel="poly", probability=True, random_state=42))
    if model_id == "svm-kernel-engineered-circles":
        return make_pipeline(StandardScaler(), SVC(kernel="linear", probability=True, random_state=42))
    if model_id == "adaboost-travel-classification":
        return AdaBoostClassifier(n_estimators=60, random_state=42)
    if model_id == "adaboost-travel-regression":
        return AdaBoostRegressor(n_estimators=60, random_state=42)
    if model_id == "gradient-boosting-travel-classification":
        return GradientBoostingClassifier(n_estimators=60, max_depth=2, random_state=42)
    if model_id == "gradient-boosting-travel-regression":
        return GradientBoostingRegressor(n_estimators=60, max_depth=2, random_state=42)
    if model_id == "fires-linear-regression" or model_id == "economic-linear-regression" or model_id == "height-weight-linear-regression":
        return LinearRegression()
    if model_id == "fires-ridge-regression":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if model_id == "fires-lasso-regression":
        return make_pipeline(StandardScaler(), Lasso(alpha=0.01, max_iter=5000))
    if model_id == "fires-elastic-net":
        return make_pipeline(StandardScaler(), ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000))
    if model_id == "cardekho-random-forest":
        return RandomForestRegressor(n_estimators=80, min_samples_leaf=2, random_state=42, n_jobs=1)
    if model_id == "cardekho-decision-tree":
        return DecisionTreeRegressor(max_depth=12, min_samples_leaf=3, random_state=42)
    if model_id == "cardekho-knn-regression":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=7))
    if model_id == "cardekho-linear-regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if model_id == "travel-random-forest":
        return RandomForestClassifier(n_estimators=80, min_samples_leaf=2, random_state=42, n_jobs=1)
    if model_id == "travel-decision-tree":
        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=3, random_state=42)
    if model_id == "travel-logistic-regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, solver="liblinear", random_state=42))
    if model_id == "polynomial-regression":
        return make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())
    if model_id == "kmeans-blobs":
        return KMeans(n_clusters=3, n_init=10, random_state=42)
    if model_id == "agglomerative-iris":
        return AgglomerativeClustering(n_clusters=3)
    if model_id == "dbscan-moons":
        return DBSCAN(eps=0.08, min_samples=5)
    if model_id == "dbscan-circles":
        return DBSCAN(eps=0.10, min_samples=5)
    if model_id == "dbscan-silhouette-circles":
        return DBSCAN(eps=0.12, min_samples=5)
    if model_id == "lof-circles":
        return LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=True)
    if model_id == "healthcare-isolation-forest":
        return IsolationForest(contamination=0.2, random_state=42, n_estimators=100, n_jobs=1)
    if model_id == "pca-breast-cancer-showcase":
        return make_pipeline(StandardScaler(), PCA(n_components=2, random_state=42))
    raise KeyError(f"No estimator configured for {model_id}")


def train_model(model_id: str) -> ModelRun:
    model = get_model(model_id)
    if model["demo_mode"] == "showcase_only" and not model["plot_paths"]:
        raise ValueError(model["demo_reason"])
    x, y, feature_names = _data(model_id)
    estimator = _estimator(model_id)
    if model["task_type"] in {"clustering", "anomaly detection", "dimensionality reduction"}:
        scaler = StandardScaler().fit(x) if model_id == "dbscan-moons" else None
        fit_x = scaler.transform(x) if scaler is not None else x
        estimator.fit(fit_x)
        if model_id == "pca-breast-cancer-showcase":
            metrics = {"Explained variance ratio": float(sum(estimator.named_steps["pca"].explained_variance_ratio_))}
            labels = np.asarray(y)
            return ModelRun(model, estimator, feature_names, x, x, labels, labels, metrics, is_projection=True)
        if model["task_type"] == "anomaly detection":
            if isinstance(estimator, DBSCAN):
                preds = np.asarray(estimator.labels_)
                metric_name = "Noise sample fraction"
                is_density = True
            else:
                preds = estimator.predict(fit_x)
                metric_name = "Flagged sample fraction"
                is_density = False
            metrics = {metric_name: float(np.mean(preds == -1))}
            return ModelRun(
                model, estimator, feature_names, fit_x, fit_x, y, y, metrics,
                is_anomaly=True, is_clustering=is_density, input_scaler=scaler, observed_x_train=x,
            )
        labels = estimator.labels_ if hasattr(estimator, "labels_") else estimator.predict(fit_x)
        valid = np.asarray(labels) != -1
        score = float(silhouette_score(fit_x[valid], np.asarray(labels)[valid])) if valid.sum() > 1 and len(set(np.asarray(labels)[valid])) > 1 else 0.0
        return ModelRun(
            model, estimator, feature_names, fit_x, fit_x, np.asarray(labels), np.asarray(labels),
            {"Silhouette score": score}, is_clustering=True, input_scaler=scaler, observed_x_train=x,
        )

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42,
        stratify=y if model["task_type"] == "classification" else None,
    )
    estimator.fit(x_train, y_train)
    predicted = estimator.predict(x_test)
    if model["task_type"] == "classification":
        metrics: dict[str, float] = {
            "Accuracy": float(accuracy_score(y_test, predicted)),
            "Weighted F1": float(f1_score(y_test, predicted, average="weighted", zero_division=0)),
        }
        if len(np.unique(y_test)) == 2 and hasattr(estimator, "predict_proba"):
            metrics["ROC AUC"] = float(roc_auc_score(y_test, estimator.predict_proba(x_test)[:, 1]))
    else:
        metrics = {
            "R²": float(r2_score(y_test, predicted)),
            "MAE": float(mean_absolute_error(y_test, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, predicted))),
        }
    return ModelRun(
        model, estimator, feature_names, x_train, x_test, np.asarray(y_train), np.asarray(y_test),
        metrics, observed_x_train=x_train,
    )


def prediction_details(run: ModelRun, values: list[float]) -> dict[str, Any]:
    sample = np.asarray(values, dtype=float).reshape(1, -1)
    prediction = run.predict(values)
    result: dict[str, Any] = {"prediction": prediction.tolist()}
    if run.model["task_type"] == "classification" and hasattr(run.estimator, "predict_proba"):
        result["probability"] = float(np.max(run.estimator.predict_proba(sample)))
    return result


def catalog_count() -> int:
    return len(MODEL_CATALOG)
