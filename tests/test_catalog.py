from pathlib import Path

from catalog import MODEL_CATALOG, get_model, plot_paths
from model_runtime import catalog_count, prediction_details, train_model

ROOT = Path(__file__).resolve().parents[1]


def test_every_interactive_catalog_model_trains_and_predicts_one_default_row():
    for model in MODEL_CATALOG:
        if model["demo_mode"] == "showcase_only":
            continue
        run = train_model(model["id"])
        values = [feature["default"] for feature in model["features"]]
        result = prediction_details(run, values)
        assert len(result["prediction"]) == 1, model["id"]
        assert set(model["metrics"]).issubset(run.metrics), model["id"]


def test_every_catalog_plot_exists_and_stays_small():
    paths = [ROOT / path for model in MODEL_CATALOG for path in plot_paths(model)]
    assert paths
    assert all(path.is_file() for path in paths)
    assert all(path.stat().st_size < 300 * 1024 for path in paths)
    assert sum(path.stat().st_size for path in paths) < 25 * 1024 * 1024


def test_home_summary_count_is_derived_from_catalog():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert catalog_count() == len(MODEL_CATALOG)
    assert 'f"{catalog_count()} models across' in source
    assert get_model(MODEL_CATALOG[0]["id"]) is MODEL_CATALOG[0]
