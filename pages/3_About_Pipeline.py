import streamlit as st

from app import configure_page, render_pipeline
from demo_core import demo_enabled

configure_page("About the pipeline")
if not demo_enabled():
    st.title("This demo is paused")
    st.write("The site owner has temporarily disabled the public demo.")
else:
    render_pipeline()
