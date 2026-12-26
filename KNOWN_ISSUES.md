# Known issues

## Streamlit navigation and external browser resources

Browser checks at 1280 x 900 and 390 x 844 showed that model navigation can be noisy in the browser console.

- Normal home-page model cards now keep model details on the root app using a query parameter and `st.rerun()`, avoiding the `switch_page` route that previously produced `/pages/static/js/...` asset errors.
- The remaining repeated console messages in the local offline environment are Streamlit/third-party resource failures:
  - `https://data.streamlit.io/metrics.json` cannot be resolved.
  - `Failed to fetch metrics config: TypeError: Failed to fetch`
  - `cdn.jsdelivr.net` Twemoji resources cannot be resolved.
- These resources are not loaded by repository application code. Usage metrics are disabled in `.streamlit/config.toml`; direct host network/DNS availability controls the remaining external resource requests.
