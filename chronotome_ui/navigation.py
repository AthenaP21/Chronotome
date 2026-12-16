"""Small browser-navigation helpers shared by the Streamlit pages."""

from __future__ import annotations

from uuid import uuid4

import streamlit as st
import streamlit.components.v1 as components


def navigate_to_page(page: str) -> None:
    """Request the destination for a workflow button."""
    st.session_state["_chronotome_navigate_to"] = page
    st.rerun()


def scroll_to_top() -> None:
    """Reset the app's scroll position once after rendering a different page."""
    # Distinct srcdoc content forces a new iframe even on successive transitions.
    html = """
        <script data-chronotome-transition="__TRANSITION__">
        const app = window.parent;
        app.requestAnimationFrame(() => {
          const frame = window.frameElement;
          if (!frame?.isConnected) return;
          frame.tabIndex = -1;
          const doc = app.document;
          const anchor = doc.getElementById("chronotome-page-top");
          if (!anchor) return;

          // Start at the main page's ancestors, not the sidebar or embedded plots.
          for (let el = anchor.parentElement; el; el = el.parentElement) {
            if (el.scrollTop) el.scrollTop = 0;
          }
          if (doc.scrollingElement) doc.scrollingElement.scrollTop = 0;
        });
        </script>
        """.replace("__TRANSITION__", uuid4().hex)
    if hasattr(st, "iframe"):
        st.iframe(html, height=1, width=1)
    else:
        components.html(html, height=1, width=1)
