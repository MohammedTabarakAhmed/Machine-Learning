# Machine Learning Model Showcase

[About Pipeline](https://machine-learning-an2tgt4cwfz8hmgyubndcg.streamlit.app/About_Pipeline)

This repository is a hands-on tour of machine learning: the live catalog lets a recruiter explore model examples from the notebooks, inspect their evaluation plots, and try small sample predictions without installing a machine-learning environment or connecting an external service.

## Live demo

[Live demo](https://machine-learning-an2tgt4cwfz8hmgyubndcg.streamlit.app/About_Pipeline)

## What this demonstrates

- Building regression, classification, clustering, anomaly-detection, and dimensionality-reduction examples.
- Comparing model families on bundled and generated sample data.
- Reproducible train/test evaluation and metric visualization.
- A Streamlit interface with bounded, locally processed inputs and lazy model loading.

The catalog contains **41 entries**. The counting rule and per-model inventory are documented in [`docs/MODEL_CATALOG.md`](docs/MODEL_CATALOG.md): each distinct estimator configuration-and-dataset pair counts once; repeated notebook workflows and parameter searches are not separate entries.

## Architecture

```text
app.py (catalog and gallery)
  ├── pages/ (model detail, comparison, pipeline overview)
  ├── catalog.py (single catalog source of truth)
  ├── model_runtime.py (lazy model construction and prediction)
  └── assets/plots/ (checked-in evaluation plots and metric snapshot)
```

The Streamlit demo is independent of the legacy Flask/AWS example. Models train from bundled tabular data, scikit-learn's packaged example datasets, or deterministic versions of the notebooks' generated samples. Plot images come from `scripts/generate_plots.py` and the repository's own data/code. The legacy Flask files and AWS configuration remain in the repository.

## Requirements

- Python 3.12 (tested on Python 3.12.3).
- A computer with a web browser; no GPU, Docker, database, or external model account is needed.
- Streamlit Community Cloud free deployment requires the repository to be public.
- Free hosting can sleep when idle and has limited CPU and memory.

The app uses a centered 720 px content column and equal-width paired sections. `.streamlit/config.toml` contains the light theme; a dark variant could use primary `#56C3B6`, background `#111315`, secondary background `#22272A`, text `#F1F3F4`, and `sans serif`.

## Environment variables

| Variable | Required? | Default | If missing or invalid |
|---|---|---|---|
| `DEMO_ENABLED` | No | `true` | The demo stays enabled; set to `false` to show a paused screen and block predictions. |
| `MAX_DAILY_REQUESTS` | No | `200` | Uses the default; a non-integer value is reported as a configuration error. |

There are no API keys or external-service credentials for this demo.

## Run locally

```bash
git clone https://github.com/MohammedTabarakAhmed/Machine-Learning.git
cd Machine-Learning
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# Edit .env only if you want to pause the demo or change its daily cap.
set -a && source .env && set +a
streamlit run app.py
```

To regenerate the committed plot gallery:

```bash
python scripts/generate_plots.py
```

## Deploy to Streamlit Community Cloud

1. Make this repository public; public access is required for free deployment.
2. Sign in with GitHub at [share.streamlit.io](https://share.streamlit.io).
3. Click **New app**, choose this repository and the branch to deploy, and set the main file path to `app.py`.
4. Open **Advanced settings** and choose Python 3.12.
5. Paste the optional variables from `.env.example` into **Secrets** in TOML format, for example:
   ```toml
   DEMO_ENABLED = "true"
   MAX_DAILY_REQUESTS = "200"
   ```
6. Click **Deploy**.

## Troubleshooting

- **Invalid or expired API key:** This app makes no provider API calls, so no key is required. For any future provider integration, create a new key in the provider console, update Secrets in the hosting dashboard, then reboot the app.
- **Rate limit or quota reached:** The demo does not use a provider quota. Its session limit is 10 model requests per hour and its process-wide daily cap defaults to 200; wait or lower the daily cap in Secrets.
- **Slow first visit:** Free hosting sleeps after inactivity, so waking the app can take a minute. Loading a model for the first time can also take several seconds.
- **Model not found:** Model names are not configured through Secrets; check that the catalog ID is present in `catalog.py`. If a future external model is added, update its model name in Secrets.
- **Installation fails:** Confirm Python 3.12, create a fresh virtual environment, and reinstall the pinned requirements.
- **Model file missing or incompatible:** This demo retrains catalog models at runtime and does not load the existing pickle files. If a cached model becomes stale, clear Streamlit's cache and restart; the model will be retrained.
- **Plot images missing:** Run `python scripts/generate_plots.py` again from the repository root.

## Safety and limits

The demo accepts bounded numeric values and performs model inference locally. It makes no external calls, runs no shell commands, and does not persist visitor inputs. Requests are limited to 10 per session per hour and 200 per app process per day by default. The daily counter is in memory; on free hosting it may reset when the app restarts. A session's transient request timestamps are held only in Streamlit session state. Results are educational and are not medical, financial, environmental, or operational advice.

## Known limitations

- The 41 catalog entries are a catalog of the distinct pairs represented in the inventory, not a replacement for running every exploratory notebook. Some notebook variants depend on missing saved data, undocumented pickle schemas, or remote datasets and are explicitly showcase-only.
- Several datasets bundled by the repository do not state their license; see the inventory. The demo uses only numeric fields from those samples.
- All interactive models use `train_on_start` rather than loading legacy pickles, because those artifacts do not carry environment/version metadata. The PCA entry is intentionally showcase-only.
- Synthetic model demos are deterministic but do not reproduce every notebook's exact random split, preprocessing, or hyperparameter search. All scores shown are recomputed by the committed plotting script, not copied from notebook output.
- The one invalid, zero-byte Algerian model-training notebook cannot be executed or used as a source.
- No production deployment, Streamlit Cloud URL, or free-tier performance is claimed or verified by this repository change.

## License

There is no `LICENSE` file in the repository. The previous README stated "Available for educational and personal portfolio use." That statement is retained as the existing usage note, but it is not a substitute for a formal license; the repository owner should add one.
