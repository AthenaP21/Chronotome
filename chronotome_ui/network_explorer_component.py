"""Browser selection for the paper-backed links in a generated network SVG."""

from pathlib import Path

from streamlit.components.v1 import declare_component


_component = declare_component("network_explorer", path=str(Path(__file__).with_suffix("")))


def render_network_explorer(
    svg: str | bytes, edges: list[dict], *, key: str, view: str = "all",
    selected: str | None = None, totals: tuple[int, int] = (0, 0), period_labels: tuple[str, ...] = (),
) -> str | None:
    """Return a selection from this map only; do not send paper or address rows."""
    if view not in {"all", "a", "b", "change", "highlights", "backbone", "backbone-context"}:
        raise ValueError(f"Unknown network view: {view!r}")
    payload = [
        {**{k: str(edge[k]) for k in ("id", "group", "u", "v")},
         **{k: int(edge[k]) for k in ("index", "count")},
         **{k: int(edge.get(k, 0)) for k in ("a", "b", "rank")},
         **{k: int(edge[k]) for k in ("ui", "vi") if k in edge}}
        for edge in edges
    ]
    visible = {e["id"] for e in payload if (
        view == "all" or (view in {"highlights", "backbone", "backbone-context"} and e["rank"] > 0)
        or (view == "change" and (e["a"] or e["b"]))
        or (view in {"a", "b"} and e[view] > 0)
    )}
    choice = _component(
        svg=svg.decode("utf-8") if isinstance(svg, bytes) else svg,
        edges=payload, view=view, selected=selected if selected in visible else None,
        totals=[int(n) for n in totals], periodLabels=list(period_labels), key=key, default=None,
    )
    return choice if isinstance(choice, str) and choice in visible else None
