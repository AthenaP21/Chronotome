"""Chronotome's local application launcher and reusable bibliometric workflow."""

from __future__ import annotations

__version__ = "2.0.2"

__all__ = ["DEFAULT_CONFIG", "resolve_config", "run_chronotome", "__version__",
           "run_ingestion", "inspect_imports", "review_imports", "mapping_template", "read_mapping_template",
           "inspect_duplicates", "open_project"]


def __getattr__(name: str):
    """Load the optional programmatic workflow API only when it is requested."""
    if name in __all__:
        import chronotome_core
        return getattr(chronotome_core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
