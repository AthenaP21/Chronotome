"""Local zoom, pan and paper-backed term selection on the published VOS SVG."""

from pathlib import Path

from streamlit.components.v1 import declare_component


_component = declare_component("term_map", path=str(Path(__file__).with_name("term_map_component")))


def render_interactive_map(svg_bytes: bytes, terms: list[str], *, key: str) -> str | None:
    """Return a full term from this map, never a truncated label or an arbitrary query."""
    term = _component(svg=svg_bytes.decode("utf-8"), terms=terms, key=key, default=None)
    return term if isinstance(term, str) and term in terms else None
