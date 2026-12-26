from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import streamlit as st

from catalog import MODEL_CATALOG, get_model, plot_paths
from demo_core import InputError, RateLimitError, demo_enabled, parse_number, record_request
from model_runtime import ModelRun, catalog_count, prediction_details, train_model

ROOT = Path(__file__).resolve().parent
REPO_URL = "https://github.com/MohammedTabarakAhmed/Machine-Learning"


def configure_page(title: str, page_icon: str = "📊") -> None:
    st.set_page_config(layout="centered", page_title=title)
    st.markdown(
        """
        <style>
        .block-container { max-width: 720px; padding-top: 1.5rem; padding-bottom: 3rem; }
        h1 { font-size: 2rem !important; line-height: 1.15; }
        h2, h3 { font-size: 1.25rem !important; }
        [data-testid="stVerticalBlock"] { gap: 0.75rem; }
        [data-testid="stTable"] { overflow-x: auto; }
        [data-testid="stContainer"] { height: 100%; }
        .model-card { min-height: 520px; height: 520px; }
        .model-card [data-testid="stImage"] { height: 220px; overflow: hidden; }
        @media (max-width: 640px) {
          .block-container { padding-left: 1rem; padding-right: 1rem; }
          div[data-testid="column"] { width: 100% !important; flex: 1 1 100% !important; }
          div[data-testid="stHorizontalBlock"] { flex-direction: column; }
          .model-card { min-height: 0; height: auto; }
        }
        .demo-footer { color: #59606d; text-align: center; padding-top: 2rem; border-top: 1px solid #d7d4cc; }
        div[data-testid="stButton"] button { border-radius: 8px; min-height: 2.5rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _footer() -> None:
    st.markdown('<div class="demo-footer">Built by Tabarak Ahmed</div>', unsafe_allow_html=True)


def _common_end(how: str, source: str | None = None) -> None:
    with st.expander("How it works"):
        st.write(how)
    st.markdown(f"[Source code]({REPO_URL})")
    _footer()


@st.cache_resource(show_spinner=False)
def _load_model(model_id: str) -> ModelRun:
    return train_model(model_id)


def _metrics_for(model_id: str, run: ModelRun | None) -> dict[str, float] | None:
    path = ROOT / "assets" / "plots" / "metrics.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        values = saved.get(model_id)
        if values:
            return {str(key): float(value) for key, value in values.items()}
    return run.metrics if run is not None else None


def render_home() -> None:
    st.title("Machine Learning Model Showcase")
    st.write("Explore practical machine learning examples from this repository and try a safe prediction with a small, local model.")
    links = st.columns([1, 1])
    links[0].page_link("pages/2_Compare_Models.py", label="Compare models")
    links[1].page_link("pages/3_About_Pipeline.py", label="About the pipeline")
    task_types = ["All tasks", *sorted({m["task_type"] for m in MODEL_CATALOG})]
    algorithms = ["All algorithms", *sorted({m["algorithm"] for m in MODEL_CATALOG})]
    left_filter, right_filter = st.columns([1, 1])
    task_filter = left_filter.selectbox("Task type", task_types)
    algorithm_filter = right_filter.selectbox("Algorithm family", algorithms)
    filtered = [
        model for model in MODEL_CATALOG
        if (task_filter == "All tasks" or model["task_type"] == task_filter)
        and (algorithm_filter == "All algorithms" or model["algorithm"] == algorithm_filter)
    ]
    st.caption(
        f"{catalog_count()} models across regression, classification, clustering, anomaly detection, "
        f"and feature projection; {len(filtered)} shown."
    )
    for index in range(0, len(filtered), 2):
        row = st.columns([1, 1])
        for column, model in zip(row, filtered[index:index + 2]):
            with column:
                st.markdown('<div class="model-card">', unsafe_allow_html=True)
                with st.container(border=True):
                    st.subheader(model["display_name"])
                    st.caption(f'{model["task_type"].title()} · {model["algorithm"]}')
                    st.write(model["summary"].split(". ")[0] + ".")
                    representative = plot_paths(model)
                    if representative and (ROOT / representative[0]).exists():
                        st.image(str(ROOT / representative[0]), use_container_width=True)
                    if model["demo_mode"] == "showcase_only":
                        st.caption("Showcase only")
                    if st.button("Open model", key=f'open-{model["id"]}', type="secondary", use_container_width=True):
                        st.query_params["model"] = model["id"]
                        st.session_state["selected_model"] = model["id"]
                        st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
    _common_end("The gallery is generated from the catalog module. Models train lazily from bundled or deterministic sample data; no external service or API key is used.")


def render_model(model_id: str) -> None:
    model = get_model(model_id)
    st.title(model["display_name"])
    st.caption(model["task_type"].title())
    st.write(model["summary"])
    st.markdown("#### Why this approach")
    st.write(model["why_this_approach"])
    if model["demo_mode"] == "showcase_only":
        st.info(model["demo_reason"])
        _render_plots(model)
        _render_metric_section(model, _metrics_for(model_id, None))
        _common_end("This catalog entry is shown for completeness but does not accept interactive input.")
        return

    with st.spinner("Loading and training this small model; expected wait is under 60 seconds."):
        run = _load_model(model_id)
    left, right = st.columns([1, 1])
    values: list[float] = []
    with left:
        st.subheader("Your input")
        for feature in model["features"]:
            values.append(
                st.number_input(
                    feature["label"],
                    min_value=float(feature["min"]),
                    max_value=float(feature["max"]),
                    value=float(feature["default"]),
                    key=f'{model_id}-{feature["name"]}',
                )
            )
        submitted = st.button("Run prediction", key=f"predict-{model_id}", type="primary", use_container_width=True)
    with right:
        st.subheader("Result")
        if submitted:
            try:
                checked = [parse_number(value, feature["label"]) for value, feature in zip(values, model["features"])]
                record_request(st.session_state)
                result = prediction_details(run, checked)
                predicted = result["prediction"][0]
                if model["task_type"] == "classification":
                    st.metric("Predicted class", str(predicted))
                    if "probability" in result:
                        st.metric("Model confidence", f'{result["probability"]:.1%}')
                    st.write("This is the class selected by the trained example model, not a guarantee.")
                elif model["task_type"] == "anomaly detection":
                    label = "Unusual (model flag)" if int(predicted) == -1 else "Typical (model flag)"
                    st.metric("Model assessment", label)
                    st.write("This unsupervised flag is illustrative and should not be treated as a real-world decision.")
                elif model["task_type"] == "clustering":
                    st.metric("Nearest observed cluster", str(predicted))
                    st.write("Cluster IDs are arbitrary labels, not categories with a real-world meaning.")
                else:
                    st.metric("Predicted value", f"{float(predicted):,.3f}")
                    st.write("This is a sample-model estimate, not professional advice.")
                observed = run.observed_x_train if run.observed_x_train is not None else run.x_train
                for value, feature, minimum, maximum in zip(checked, model["features"], observed.min(axis=0), observed.max(axis=0)):
                    if value < minimum or value > maximum:
                        st.warning(f'{feature["label"]} is outside the range observed during training ({minimum:.3g}–{maximum:.3g}).')
            except (InputError, RateLimitError) as error:
                st.warning(str(error))
        else:
            st.info("Enter values and run the model to see a result.")
    _render_plots(model)
    _render_metric_section(model, _metrics_for(model_id, run))
    source_url = f'{REPO_URL}/blob/main/{quote(model["source"], safe="/")}'
    st.markdown(f"[Source notebook or file]({source_url})")
    _common_end("The app loads each model only when its page is opened. Inputs are validated locally; models are trained from repository data or deterministic data-generating settings and do not send values to an external service.")


def _render_plots(model: dict) -> None:
    st.markdown("#### Model plots")
    paths = plot_paths(model)
    for index in range(0, len(paths), 2):
        columns = st.columns([1, 1])
        for column, path in zip(columns, paths[index:index + 2]):
            with column:
                image = ROOT / path
                if image.exists():
                    captions = {
                        "predicted_vs_actual": "Each point is one held-out sample; points nearer the diagonal have smaller errors.",
                        "residuals": "The vertical distance from zero is the prediction error; visible patterns can signal model bias.",
                        "confusion_matrix": "The diagonal counts correct classes; off-diagonal cells show which classes were confused.",
                        "roc_curve": "Curves nearer the upper-left indicate better class separation; the diagonal is chance-level.",
                        "decision_boundary": "Background colors show the predicted region; points show the generated training examples.",
                        "learning_curve": "A large train/test gap can indicate overfitting on this sample.",
                        "feature_importance": "Larger bars indicate stronger model-specific importance or coefficient magnitude, not causality.",
                        "clusters": "Each color is a cluster ID; DBSCAN noise points use their own label.",
                        "anomaly_scores": "Lower scores are more unusual according to this fitted model; flagged points are not diagnoses.",
                        "projection": "Each point is a sample projected onto two components; color is the dataset label.",
                    }
                    stem = Path(path).stem
                    caption = captions.get(
                        stem,
                        f"This plot summarizes {stem.replace('_', ' ')} for this sample.",
                    )
                    st.image(str(image), caption=caption, use_container_width=True)
                else:
                    st.caption(f"{Path(path).stem.replace('_', ' ').title()} will appear after running scripts/generate_plots.py.")


def _render_metric_section(model: dict, metrics: dict[str, float] | None) -> None:
    st.markdown("#### Evaluation metrics")
    if metrics:
        st.table([{"Metric": key, "Value": round(value, 4)} for key, value in metrics.items()])
    else:
        st.info("No evaluation score is recorded for this catalog entry.")
    with st.expander("How to read these numbers"):
        st.write("Scores are recomputed from a deterministic train/test split by this repository's plot-generation script. Results describe this sample and are not a promise of future performance.")
    st.caption(f'Dataset: {model["dataset"]["name"]} · Dataset license: {model["dataset"]["license"]}')
    st.caption(f'Target: {model["target"]}')
    if model["demo_reason"]:
        st.warning(model["demo_reason"])


def render_compare() -> None:
    st.title("Compare models")
    st.write("Compare two or three models that solve the same task using their measured evaluation scores.")
    task = st.selectbox("Task type", sorted({m["task_type"] for m in MODEL_CATALOG if m["demo_mode"] != "showcase_only"}))
    available = [m for m in MODEL_CATALOG if m["task_type"] == task and m["demo_mode"] != "showcase_only"]
    selected = st.multiselect("Choose two or three models", [m["id"] for m in available],
                             format_func=lambda model_id: get_model(model_id)["display_name"], max_selections=3)
    if len(selected) >= 2:
        rows = []
        for model_id in selected:
            with st.spinner(f'Loading {get_model(model_id)["display_name"]}...'):
                run = _load_model(model_id)
            rows.append({"Model": run.model["display_name"], **{k: round(v, 4) for k, v in _metrics_for(model_id, run).items()}})
        st.table(rows)
        st.write("Use the metric that matches your goal and dataset; a higher score on this held-out sample does not imply the model is best for every situation.")
    with st.expander("How it works"):
        st.write("Only models with the same catalog task type are offered. Each model is evaluated on a deterministic split of its own source dataset, so scores across different datasets are not directly comparable.")
    st.markdown(f"[Source code]({REPO_URL})")
    _footer()


def render_pipeline() -> None:
    st.title("About the pipeline")
    st.write("The repository includes notebooks and a small Flask example that demonstrate the steps from data preparation to a deployed prediction endpoint.")
    st.markdown("#### ML workflow")
    st.write("Data ingestion → cleaning and transformation → feature selection → model training and RandomizedSearchCV tuning → evaluation (including R² for regression).")
    st.markdown("#### Existing deployment example")
    st.code("Browser → Flask application → saved scaler and model → prediction response\n                         ↓\n                 AWS Elastic Beanstalk")
    st.write("The legacy Flask files and AWS configuration remain in the repository. This Streamlit showcase is separate and does not require Flask, AWS, Docker, or a local database.")
    with st.expander("How this demo works"):
        st.write("Catalog models are trained lazily from bundled samples or deterministic versions of the notebook's generated datasets. Plot images are checked in and can be regenerated locally.")
    st.markdown(f"[Source code]({REPO_URL})")
    _footer()


def main() -> None:
    configure_page("Machine Learning Model Showcase")
    if not demo_enabled():
        st.title("This demo is paused")
        st.write("The site owner has temporarily disabled the public demo.")
        _footer()
        return
    page = st.query_params.get("view", "home")
    model_id = st.query_params.get("model")
    if model_id:
        render_model(model_id)
    elif page == "compare":
        render_compare()
    elif page == "pipeline":
        render_pipeline()
    else:
        render_home()


if __name__ == "__main__":
    main()
