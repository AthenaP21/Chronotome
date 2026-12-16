"""Use the publication figure itself as the clickable n-gram chart."""

from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component


_component = declare_component("wordcloud_context", path=str(Path(__file__).with_name("wordcloud_component")))


def select_cloud_term(svg, regions, *, key):
    terms = {region[0] for region in regions}
    saved = st.session_state.get(key)
    value = _component(svg=svg.decode("utf-8"), regions=regions, key=key, default=None,
                       selected=saved if isinstance(saved, str) and saved in terms else None)
    return value if isinstance(value, str) and value in terms else None
