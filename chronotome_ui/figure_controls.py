"""Reusable per-figure controls for Chronotome graph previews."""

from __future__ import annotations

import copy
import textwrap

import streamlit as st
from matplotlib.ticker import FixedFormatter, FixedLocator

from chronotome_core.export import figure_pdf, figure_png, figure_svg, logo_watermark_policy
from chronotome_ui.figure_preview import render_svg


def _default_title(figure) -> str:
    if getattr(figure, "_suptitle", None) is not None:
        return figure._suptitle.get_text()
    for axis in figure.axes:
        title = axis.get_title()
        if title:
            return title
    return ""


def _set_title(figure, title: str) -> None:
    if getattr(figure, "_suptitle", None) is not None:
        figure._suptitle.set_text(title)
        return
    for axis in figure.axes:
        if axis.get_title():
            axis.set_title(title)
            return
    if figure.axes:
        figure.axes[0].set_title(title)


def _wrap(text: str, length: int) -> str:
    text = str(text)
    if length <= 0 or len(text) <= length or "$" in text or not any(c.isalpha() for c in text):
        return text
    return textwrap.fill(" ".join(text.split()), width=length, break_long_words=False)


def _image_only(figure) -> bool:
    """Word clouds contain a raster image, with no editable labels."""
    return all(ax.images and not ax.axison for ax in figure.axes)


def _apply_label_wrapping(figure, length: int) -> list:
    """Keep category labels through every Matplotlib redraw, including savefig."""
    changed = []
    for ax in figure.axes:
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                axis.label.set_text(_wrap(axis.label.get_text(), length))
                labels = [tick.get_text() for tick in axis.get_majorticklabels()]
                positions = axis.get_majorticklocs()
                if not labels or len(labels) != len(positions):
                    continue
                originals = getattr(axis, "_chronotome_full_labels", labels)
                wrapped = [_wrap(text, length) for text in originals]
                if wrapped != labels:
                    # Individual tick Text objects are overwritten by the formatter
                    # on draw. Freeze only the edited categories, never numeric axes.
                    axis.set_major_locator(FixedLocator(positions))
                    axis.set_major_formatter(FixedFormatter(wrapped))
                    changed.append(axis)
        legend = ax.get_legend()
        if legend:
            for label in legend.get_texts():
                label.set_text(_wrap(label.get_text(), length))
        # Network nodes and scatter labels are text artists, not tick labels.
        for label in ax.texts:
            if not ax.axison or label.get_bbox_patch() is not None:
                label.set_text(_wrap(label.get_text(), length))
    return changed


def _fit_categories(figure, changed) -> None:
    """Expand only crowded dimensions, accounting for shared and inverted axes."""
    figure.draw_without_rendering()
    sizes = figure.get_size_inches().copy()
    for axis in changed:
        direction = 0 if axis.axis_name == "x" else 1
        boxes = [label.get_window_extent().get_points()[:, direction] for label in axis.get_majorticklabels()]
        for (a, b), (c, d) in zip(boxes, boxes[1:]):
            spacing = abs((c + d - a - b) / 2)
            required = (b - a + d - c) / 2 + figure.dpi / 24
            if 0 < spacing < required:
                # Bound the extra canvas for narrow widths and unusually long names.
                extent = figure.get_size_inches()[direction] * required / spacing
                sizes[direction] = max(sizes[direction], min(40, extent))
    figure.set_size_inches(sizes)


def customized_figure(figure, prefix: str, *, show_controls: bool = True):
    """Return a copy of a figure after optional title and label edits."""
    edited = copy.deepcopy(figure)
    default_title = _default_title(edited)
    wrap_length = 0
    title_enabled = False
    title_value = default_title

    if show_controls:
        with st.expander("Customize this graph", expanded=False):
            if not _image_only(figure):
                wrap_length = st.number_input(
                    "Wrap labels at (characters)",
                    min_value=0, max_value=120, value=0,
                    help="Use 0 for the original labels. Wrapping keeps whole words and restores full source titles.",
                    key=f"{prefix}-wrap",
                )
            title_enabled = st.toggle(
                "Edit graph title",
                value=False,
                key=f"{prefix}-title-enabled",
            )
            title_value = st.text_area(
                "Graph title",
                value=default_title,
                disabled=not title_enabled,
                height=90,
                key=f"{prefix}-title",
            )

    changed = _apply_label_wrapping(edited, int(wrap_length)) if wrap_length else []
    if title_enabled:
        _set_title(edited, title_value)
    if wrap_length or title_enabled:
        edited.tight_layout()
        if changed:
            _fit_categories(edited, changed)
            edited.tight_layout()
    return edited


def render_customizable_figure(
    exports: dict,
    basename: str,
    prefix: str,
    figure=None,
    missing_message: str = "No figure could be produced for this dataset.",
    *,
    svg_preview=None,
) -> bytes | None:
    """Show the static preview and downloads, returning its SVG if available."""
    png_path = f"Plots/{basename}.png"
    svg_path = f"Plots/{basename}.svg"
    pdf_path = f"Plots/{basename}.pdf"
    if png_path not in exports and svg_path not in exports:
        st.warning(missing_message)
        return

    customize = False
    if figure is not None:
        customize = st.toggle(
            "Customize title" if _image_only(figure) else "Customize title and labels",
            value=False,
            key=f"{prefix}-customize",
            help="Edits apply to this preview and the downloads below. The full ZIP keeps the original figures.",
        )

    if figure is not None and customize:
        edited = customized_figure(figure, prefix, show_controls=True)
        with logo_watermark_policy(True):
            svg_bytes = figure_svg(edited)
            png_bytes = figure_png(edited, dpi=600)
            pdf_bytes = figure_pdf(edited)
        (svg_preview or render_svg)(svg_bytes)
        left, middle, right = st.columns(3)
        left.download_button(
            "Download 600-DPI PNG",
            png_bytes,
            f"{basename}.png",
            "image/png",
            key=f"{prefix}-custom-png",
        )
        middle.download_button(
            "Download vector SVG",
            svg_bytes,
            f"{basename}.svg",
            "image/svg+xml",
            key=f"{prefix}-custom-svg",
        )
        right.download_button(
            "Download vector PDF",
            pdf_bytes,
            f"{basename}.pdf",
            "application/pdf",
            key=f"{prefix}-custom-pdf",
        )
        return svg_bytes

    if svg_path in exports:
        (svg_preview or render_svg)(exports[svg_path])
    else:
        st.image(exports[png_path], width="stretch")
    columns = st.columns(3 if svg_path in exports else 2)
    left, right = columns[0], columns[-1]
    left.download_button(
        "Download 600-DPI PNG",
        exports[png_path],
        f"{basename}.png",
        "image/png",
        key=f"{prefix}-png",
    )
    if svg_path in exports:
        columns[1].download_button(
            "Download vector SVG",
            exports[svg_path],
            f"{basename}.svg",
            "image/svg+xml",
            key=f"{prefix}-svg",
        )
    if pdf_path in exports:
        right.download_button(
            "Download vector PDF",
            exports[pdf_path],
            f"{basename}.pdf",
            "application/pdf",
            key=f"{prefix}-pdf",
        )
    return exports.get(svg_path)
