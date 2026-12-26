#!/usr/bin/env python3
"""Generate the catalog's small, consistent PNG plots and measured metric snapshot."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, r2_score, roc_curve
from sklearn.preprocessing import label_binarize

from catalog import MODEL_CATALOG, plot_paths
from model_runtime import ModelRun, train_model
PLOT_STYLE = {
    "font.family": "sans-serif",
    "axes.edgecolor": "#1B1F2A",
    "axes.labelcolor": "#1B1F2A",
    "text.color": "#1B1F2A",
    "xtick.color": "#1B1F2A",
    "ytick.color": "#1B1F2A",
}


def _save(fig: plt.Figure, path: str) -> None:
    destination = ROOT / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=110, bbox_inches="tight", facecolor="#F6F5F1")
    plt.close(fig)


def _feature_importance(run: ModelRun, path: str) -> None:
    estimator = run.estimator
    final = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    values = getattr(final, "feature_importances_", None)
    if values is None:
        coefficients = getattr(final, "coef_", None)
        if coefficients is None:
            raise ValueError(f"{run.model['id']} has no feature importance values")
        values = np.mean(np.abs(np.asarray(coefficients)), axis=0) if np.asarray(coefficients).ndim > 1 else np.abs(coefficients)
        if len(values) != len(run.feature_names):
            # Polynomial expansion changes feature dimensionality; show that no native
            # importance was calculated instead of assigning transformed values to raw inputs.
            values = np.zeros(len(run.feature_names))
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    order = np.argsort(values)[-min(12, len(values)):]
    sns.barplot(x=np.asarray(values)[order], y=np.asarray(run.feature_names)[order], color="#0F6E68", ax=ax)
    ax.set(title="Feature importance", xlabel="Relative importance (or absolute coefficient)", ylabel="Input feature")
    _save(fig, path)


def _classification_plots(run: ModelRun) -> None:
    assert run.y_test is not None
    y_test = np.asarray(run.y_test)
    y_pred = run.estimator.predict(run.x_test)
    labels = np.unique(np.concatenate((y_test, y_pred)))
    matrix = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap=sns.light_palette("#0F6E68", as_cmap=True),
                xticklabels=labels, yticklabels=labels, cbar=False, ax=ax)
    ax.set(title="Confusion matrix", xlabel="Predicted class", ylabel="Actual class")
    _save(fig, plot_paths(run.model)[0])

    fig, ax = plt.subplots(figsize=(5, 4))
    if hasattr(run.estimator, "predict_proba"):
        probabilities = np.asarray(run.estimator.predict_proba(run.x_test))
        if len(labels) == 2:
            fpr, tpr, _ = roc_curve(y_test, probabilities[:, 1])
            ax.plot(fpr, tpr, color="#0F6E68", linewidth=2, label="Model")
        else:
            encoded = label_binarize(y_test, classes=labels)
            for index, label in enumerate(labels):
                if encoded[:, index].min() == encoded[:, index].max():
                    continue
                fpr, tpr, _ = roc_curve(encoded[:, index], probabilities[:, index])
                ax.plot(fpr, tpr, linewidth=1.5, label=f"Class {label}")
    ax.plot([0, 1], [0, 1], color="#1B1F2A", linestyle="--", linewidth=1, label="Chance")
    ax.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, plot_paths(run.model)[1])
    if len(run.feature_names) == 2:
        _decision_boundary(run)
    _train_test_plot(run)


def _regression_plots(run: ModelRun) -> None:
    assert run.y_test is not None
    predicted = np.asarray(run.estimator.predict(run.x_test))
    actual = np.asarray(run.y_test)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.scatterplot(x=actual, y=predicted, color="#0F6E68", s=24, alpha=0.7, ax=ax)
    low = float(min(actual.min(), predicted.min()))
    high = float(max(actual.max(), predicted.max()))
    ax.plot([low, high], [low, high], color="#1B1F2A", linestyle="--", linewidth=1)
    ax.set(title="Predicted versus actual", xlabel="Actual value", ylabel="Predicted value")
    _save(fig, plot_paths(run.model)[0])
    residuals = actual - predicted
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.scatterplot(x=predicted, y=residuals, color="#0F6E68", s=24, alpha=0.7, ax=ax)
    ax.axhline(0, color="#1B1F2A", linestyle="--", linewidth=1)
    ax.set(title="Residuals", xlabel="Predicted value", ylabel="Actual minus predicted")
    _save(fig, plot_paths(run.model)[1])
    _train_test_plot(run)


def _train_test_plot(run: ModelRun) -> None:
    if run.model["task_type"] == "classification":
        train_score = accuracy_score(run.y_train, run.estimator.predict(run.x_train))
        test_score = accuracy_score(run.y_test, run.estimator.predict(run.x_test))
        label = "Accuracy"
    else:
        train_score = r2_score(run.y_train, run.estimator.predict(run.x_train))
        test_score = r2_score(run.y_test, run.estimator.predict(run.x_test))
        label = "R²"
    fig, ax = plt.subplots(figsize=(5, 3.6))
    sns.barplot(x=["Train", "Test"], y=[train_score, test_score], color="#0F6E68", ax=ax)
    ax.set(title=f"Train-versus-test {label}", xlabel="Data split", ylabel=label)
    boundary_path_index = 2
    _save(fig, plot_paths(run.model)[boundary_path_index])


def _decision_boundary(run: ModelRun) -> None:
    x = np.asarray(run.x_train)
    padding = 0.15
    x_min, x_max = float(x[:, 0].min() - padding), float(x[:, 0].max() + padding)
    y_min, y_max = float(x[:, 1].min() - padding), float(x[:, 1].max() + padding)
    grid_x, grid_y = np.meshgrid(np.linspace(x_min, x_max, 160), np.linspace(y_min, y_max, 160))
    grid = np.c_[grid_x.ravel(), grid_y.ravel()]
    labels = run.estimator.predict(grid).reshape(grid_x.shape)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.contourf(grid_x, grid_y, labels, alpha=0.2, cmap="viridis")
    sns.scatterplot(x=x[:, 0], y=x[:, 1], hue=run.y_train, palette="viridis", s=17, alpha=0.7,
                    legend=False, ax=ax)
    ax.set(title="Decision boundary", xlabel=run.feature_names[0], ylabel=run.feature_names[1])
    train_test_index = 3 if run.model["task_type"] == "classification" and len(run.feature_names) == 2 else 2
    _save(fig, plot_paths(run.model)[train_test_index])


def _cluster_plot(run: ModelRun) -> None:
    labels = np.asarray(run.estimator.labels_)
    x = np.asarray(run.x_train)
    if x.shape[1] > 2:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        x = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(x))
        xlabel, ylabel = "Principal component 1", "Principal component 2"
    else:
        xlabel, ylabel = run.feature_names[:2]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.scatterplot(x=x[:, 0], y=x[:, 1], hue=labels.astype(str), palette="viridis", s=18, alpha=0.75,
                    legend="brief", ax=ax)
    ax.set(title="Cluster assignments", xlabel=xlabel, ylabel=ylabel)
    ax.legend(title="Cluster", fontsize=8)
    _save(fig, plot_paths(run.model)[0])


def _anomaly_plot(run: ModelRun) -> None:
    estimator = run.estimator
    scores = np.asarray(estimator.score_samples(run.x_train))
    labels = np.asarray(estimator.predict(run.x_train))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.scatterplot(x=np.arange(len(scores)), y=scores, hue=np.where(labels == -1, "Flagged", "Inlier"),
                    palette={"Inlier": "#0F6E68", "Flagged": "#C65D3A"}, s=14, alpha=0.65, ax=ax)
    ax.set(title="Isolation Forest anomaly scores", xlabel="Bundled sample row", ylabel="Score (lower is more unusual)")
    ax.legend(title="Model flag", fontsize=8)
    _save(fig, plot_paths(run.model)[0])


def _projection_plot(run: ModelRun) -> None:
    transformed = np.asarray(run.estimator.transform(run.x_train))
    labels = np.asarray(run.y_train)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.scatterplot(x=transformed[:, 0], y=transformed[:, 1], hue=labels.astype(str), palette="viridis",
                    s=18, alpha=0.7, legend=False, ax=ax)
    ax.set(title="PCA feature projection", xlabel="Principal component 1", ylabel="Principal component 2")
    _save(fig, plot_paths(run.model)[0])


def generate() -> dict[str, dict[str, float]]:
    sns.set_theme(style="whitegrid", rc=PLOT_STYLE)
    metric_snapshot: dict[str, dict[str, float]] = {}
    for model in MODEL_CATALOG:
        if model["demo_mode"] == "showcase_only" and not model["plot_paths"]:
            metric_snapshot[model["id"]] = {}
            continue
        run = train_model(model["id"])
        metric_snapshot[model["id"]] = run.metrics
        if run.is_projection:
            _projection_plot(run)
        elif run.is_anomaly:
            _cluster_plot(run) if hasattr(run.estimator, "labels_") else _anomaly_plot(run)
        elif run.is_clustering:
            _cluster_plot(run)
        elif model["task_type"] == "classification":
            _classification_plots(run)
        else:
            _regression_plots(run)
        if any(path.endswith("/feature_importance.png") for path in plot_paths(model)):
            _feature_importance(run, plot_paths(model)[-1])
    metrics_path = ROOT / "assets" / "plots" / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metric_snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metric_snapshot


if __name__ == "__main__":
    generate()
