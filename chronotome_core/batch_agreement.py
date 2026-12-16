"""Package the agreement matrix and its paper-level evidence without fitting models."""

from __future__ import annotations

from textwrap import fill

import matplotlib.pyplot as plt
import pandas as pd

from .export import dataframe_csv, figure_pdf, figure_png, figure_svg, release_figures
from .topic_evidence import topic_labels


def _paper_assignments(data, tables):
    # Keep the one-based paper numbers shown by the guided matrix, including
    # papers for which one or both models could not assign a topic.
    columns = {"Paper": range(1, len(data) + 1)}
    for name in ("Chronotome_ID", "Title", "Publication Year", "DOI"):
        if name in data:
            columns[name] = data[name].array
    for model, column in (("LDA", "Dominant_Topic"), ("NMF", "NMF_Dominant_Topic")):
        labels = topic_labels(tables[f"{model.lower()}_topic_descriptions"], model)
        columns[model] = data[column].fillna(0).map(labels).array
    return pd.DataFrame(columns, copy=False)


def _plot(matrix, exports):
    import seaborn as sns

    counts = matrix.set_index("LDA")
    rows, cols = counts.shape
    with plt.rc_context({"text.parse_math": False}):
        figure, axis = plt.subplots(figsize=(max(9, cols * 1.15 + 4), max(7, rows * 0.9 + 3)))
        try:
            sns.heatmap(
                counts, cmap="cividis", annot=True, fmt="d", linewidths=.5, linecolor="white",
                xticklabels=[fill(label, 22) for label in counts.columns],
                yticklabels=[fill(label, 28) for label in counts.index],
                cbar_kws={"label": "Publications"}, ax=axis,
            )
            axis.set_title("Dominant LDA and NMF topics by publication", fontsize=14, fontweight="bold", pad=20)
            axis.set(xlabel="NMF topic", ylabel="LDA topic")
            plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=9)
            plt.setp(axis.get_yticklabels(), rotation=0, fontsize=9)
            figure.tight_layout()
            exports["Plots/topic_model_agreement.svg"] = figure_svg(figure)
            exports["Plots/topic_model_agreement.pdf"] = figure_pdf(figure)
            exports["Plots/topic_model_agreement.png"] = figure_png(figure, dpi=600)
        finally:
            release_figures([figure])


def run_topic_agreement(model, *, include_archive=False):
    """Reuse the fitted cross-tabulation. A topic number only identifies a topic within its own model."""
    from .runner import _attach_archive, _regional_workbook

    if not model or "topic_model_agreement" not in model.get("tables", {}):
        raise ValueError("Topic agreement requires the final LDA and NMF assignments and top terms.")
    matrix = model["tables"]["topic_model_agreement"]
    papers = _paper_assignments(model["data"], model["tables"])
    tables = {"topic_model_agreement": matrix, "topic_agreement_papers": papers}
    exports = {f"Results/{key}.csv": dataframe_csv(table) for key, table in tables.items()}
    row_limit = 1_048_575
    warnings = []
    if len(papers) > row_limit:
        warnings.append("The Excel paper list reached its row limit. The CSV contains every assignment.")
    exports["Results/topic_agreement.xlsx"] = _regional_workbook(tables, max_rows=row_limit)
    _plot(matrix, exports)
    _attach_archive(exports, "chronotome_topic_agreement.zip", include_archive)
    return {"tables": tables, "exports": exports, "warnings": warnings, "metadata": {"n_documents": len(papers)}}
