# Deployment checklist

## Files added or changed

- `app.py`, `pages/`, `catalog.py`, `model_runtime.py`, and `demo_core.py`: root Streamlit catalog, generic detail page, comparison and pipeline pages, lazy local model training, input validation, kill switch, and request limits.
- `requirements.txt`, `.streamlit/config.toml`, `.env.example`, and `.gitignore`: exact Python dependency pins, shared light theme, documented optional settings, and local-secret/cache exclusions.
- `docs/MODEL_CATALOG.md`: inventory of 41 estimator/data entries, their sources, features, targets, metrics, saved-model status, and demo availability.
- `scripts/generate_plots.py`, `assets/plots/`, and `assets/plots/metrics.json`: reproducible evaluation images and scores generated from the bundled data, packaged scikit-learn examples, and deterministic notebook-style datasets. There are 123 referenced PNGs; none exceeds 300 KB.
- `tests/`: input validation, rate-limit, catalog model prediction shape, plot path/size, and dynamic home-summary tests.
- `README.md`: recruiter-oriented setup and deployment documentation in the requested section order, plus the existing usage note.

## Exact local commands

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
set -a && source .env && set +a
python scripts/generate_plots.py
pytest -q
streamlit run app.py
```

## Owner-only steps

1. Confirm the repository is public (required for free Streamlit Community Cloud).
2. Create or use a GitHub account and sign in at `share.streamlit.io`.
3. Create a Streamlit Community Cloud app for the chosen repository and branch; set its main file to `app.py` and Python to 3.12.
4. Paste the optional `DEMO_ENABLED` and `MAX_DAILY_REQUESTS` settings from `.env.example` into the app's Secrets. No provider API key or other account is needed.
5. Deploy and replace `PASTE_STREAMLIT_URL_HERE` in `README.md` with the URL only after the owner has confirmed the hosted app.

## Verification and remaining risks

- Tested with Python 3.12.3. `python -m pip install -r requirements.txt` completed in a clean virtual environment.
- `python scripts/generate_plots.py` completed; 123 catalog-referenced PNGs exist, total plot size is under 25 MB, and every plot is under 300 KB.
- `pytest -q`: **6 passed**. Python compilation succeeded. A local Streamlit server returned `ok` from `/_stcore/health` and served the application shell. No production or cloud deployment was run.
- Five entries are intentionally `showcase_only`: PCA is not a predictor; two notebooks depend on absent or undocumented pickle-backed data; and the SVR and California-housing notebooks fetch unbundled datasets remotely. The zero-byte Algerian model-training notebook cannot be parsed.
- Legacy saved-model artifacts were not loaded; demo models train from their documented sample data to avoid assuming pickle compatibility or loading an undocumented schema.
- Secret scan: no confirmed API token, credential, or password was found in current ML files or reachable history. The broad `sk-` scan matched Jupyter/scikit-learn HTML/CSS class names such as `sk-container`; those are false positives, not keys. No history rewrite was made.
- The process-wide daily request count is in memory and can reset when a free-hosted app restarts. No live URL exists yet.
