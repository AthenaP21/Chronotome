"""Label customization survives Matplotlib's redraw and export cycle."""

import unittest
from unittest.mock import patch

import matplotlib as mpl
from matplotlib.figure import Figure
import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.descriptive_bibliometrics import source_impact_analysis
from chronotome_core.export import figure_pdf, figure_png, figure_svg, logo_watermark_policy, release_figures
from chronotome_ui.figure_controls import customized_figure


def edit(figure, width):
    with patch("chronotome_ui.figure_controls.st") as controls:
        controls.number_input.return_value = width
        controls.toggle.return_value = False
        return customized_figure(figure, "test")


class FigureWrappingTests(unittest.TestCase):
    def test_full_source_titles_have_distinct_rows_across_panels_and_exports(self):
        names = [f"International Journal of Planetary Science and Advanced Astronomical Observations {i}"
                 for i in range(10)]
        data = pd.DataFrame({"Source Title": names, "Publication Year": 2020,
                             "Cited by": range(10), "MNCS": range(10)})
        _, _, figures, _ = source_impact_analysis(data, min_papers=1, max_length=30)
        release_figures(figures.values())  # Same figure lifecycle as the guided workflow.
        for key, original in figures.items():
            with self.subTest(key=key), logo_watermark_policy(False), mpl.rc_context({"svg.fonttype": "none"}):
                # Every source would otherwise have exactly the same category name.
                self.assertEqual(len({bar.get_y() for bar in original.axes[0].patches}), 10)
                edited = edit(original, 24)
                svg = figure_svg(edited)
                self.assertIn(b"Observations 9", svg)
                self.assertTrue(figure_pdf(edited).startswith(b"%PDF"))
                self.assertTrue(figure_png(edited, dpi=72).startswith(b"\x89PNG"))
                edited.draw_without_rendering()
                for ax in edited.axes:
                    labels = ax.get_yticklabels()
                    if not labels:  # Hidden labels on the second axis of the shared-y panel.
                        continue
                    self.assertEqual({label.get_text().replace("\n", " ") for label in labels}, set(names))
                    self.assertTrue(all("\n" in label.get_text() for label in labels))
                    boxes = [label.get_window_extent() for label in labels]
                    self.assertFalse(any(a.overlaps(b) for a, b in zip(boxes, boxes[1:])))
                self.assertTrue(all(label.get_text().endswith("...") for label in original.axes[0].get_yticklabels()))

    def test_category_numeric_and_network_labels(self):
        figure = Figure()
        left, right = figure.subplots(1, 2)
        left.bar(["Climate Science Center"], [410])
        left.set_xlabel("Total production over time")
        right.set_axis_off()
        node = right.text(.5, .5, "Center for Space Science")
        node.set_gid("ct-label-0")
        edited = edit(figure, 12)
        edited.draw_without_rendering()
        a, b = edited.axes
        self.assertEqual(a.get_xticklabels()[0].get_text(), "Climate\nScience\nCenter")
        self.assertEqual(a.get_xlabel(), "Total\nproduction\nover time")
        self.assertIs(type(a.yaxis.get_major_formatter()), type(left.yaxis.get_major_formatter()))
        self.assertEqual(b.texts[0].get_gid(), "ct-label-0")
        self.assertEqual(b.texts[0].get_text(), "Center for\nSpace\nScience")
        self.assertEqual(node.get_text(), "Center for Space Science")

    def test_streamlit_preview_rewraps_and_resets_without_citations(self):
        data = pd.DataFrame({"Source Title": ["Journal of Applied Planetary Research"], "Publication Year": [2020]})
        _, _, figures, _ = source_impact_analysis(data, max_length=10)
        release_figures(figures.values())
        app = AppTest.from_string("""
import streamlit as st
from matplotlib import rc_context
from chronotome_core.export import raster_export_policy, logo_watermark_policy
from chronotome_ui.figure_controls import render_customizable_figure
with rc_context({"svg.fonttype": "none"}), raster_export_policy(max_dpi=150), logo_watermark_policy(False):
    st.session_state["svg"] = render_customizable_figure(
        {"Plots/source.png": b"png", "Plots/source.svg": b"<svg></svg>"},
        "source", "test", figure=st.session_state["chart"], svg_preview=lambda svg: None,
    )
""", default_timeout=15)
        app.session_state["chart"] = figures["composite_top_sources_descriptive"]
        app.run()
        app.toggle(key="test-customize").set_value(True).run()
        app.number_input(key="test-wrap").set_value(15).run()
        self.assertFalse(app.exception, [x.value for x in app.exception])
        self.assertIn(b"Research", app.session_state["svg"])
        self.assertNotIn(b"Planetary Research", app.session_state["svg"])
        app.number_input(key="test-wrap").set_value(0).run()
        self.assertNotIn(b"Research", app.session_state["svg"])
        self.assertIn(b"Journal of...", app.session_state["svg"])
