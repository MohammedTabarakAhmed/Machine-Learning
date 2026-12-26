import streamlit as st

from app import configure_page, render_compare, _footer
from demo_core import demo_enabled

configure_page("Compare models")
if not demo_enabled():
    st.title("This demo is paused")
    st.write("The site owner has temporarily disabled the public demo.")
    _footer()
else:
    render_compare()
