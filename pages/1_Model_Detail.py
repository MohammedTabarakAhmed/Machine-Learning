import streamlit as st

from app import configure_page, render_model, _footer
from demo_core import demo_enabled

configure_page("Model details")
if not demo_enabled():
    st.title("This demo is paused")
    st.write("The site owner has temporarily disabled the public demo.")
    _footer()
else:
    selected = st.query_params.get("model", st.session_state.get("selected_model", ""))
    if selected:
        try:
            render_model(selected)
        except KeyError:
            st.warning("That model is not in the current catalog. Return to the home page and choose a listed model.")
    else:
        st.title("Model details")
        st.info("Choose a model from the home page to see its inputs, results, and plots.")
        st.page_link("app.py", label="Back to model catalog")
