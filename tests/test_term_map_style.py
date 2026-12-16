"""Check label coverage and that styling preserves the calculated network."""

import io
import json
import unittest
import zipfile
from unittest.mock import patch

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg

from chronotome_core.term_mapping import (
    plot_vos_network, resolve_cluster_colors, restyle_term_map, run_term_map,
)
from chronotome_core.export import figure_svg
from chronotome_ui import term_map_preview


class TermMapStyleTests(unittest.TestCase):
    def test_full_terms_survive_label_truncation_and_flat_nodes_are_identifiable(self):
        terms = ["astronomy foreground", "astronomy forecast", "spectroscopy"]
        items = pd.DataFrame({"label":terms, "id":[1,2,3], "x":[0,1,1], "y":[0,0,1],
                              "weight<Occurrences>":[3,1,2]})
        links = pd.DataFrame({"source_id":[1], "target_id":[2], "strength":[1]})
        figure, axis, _ = plot_vos_network({"items":items, "links":links}, gradient_circles=False,
                                            max_label_length=5, width_px=500)
        self.addCleanup(plt.close, figure)
        self.assertEqual([text.get_text() for text in axis.texts].count("astro"), 2)
        svg = figure_svg(figure)
        for i in range(len(terms)):
            self.assertIn(f'id="vos-term-label-{i}"'.encode(), svg)
            self.assertIn(f'id="vos-flat-node-{i}"'.encode(), svg)
        with patch.object(term_map_preview, "_component", return_value=terms[1]) as component:
            self.assertEqual(term_map_preview.render_interactive_map(svg, terms, key="map"), terms[1])
            component.return_value = "outside this map"
            self.assertIsNone(term_map_preview.render_interactive_map(svg, terms, key="map"))

    def test_all_labels_are_distinct_and_in_bounds_for_coincident_nodes(self):
        size = 24
        terms = pd.DataFrame({
            "id": range(1, size + 1),
            "label": [f"Spectroscopy term {i:02}" for i in range(size)],
            "x": [0.0] * (size - 1) + [1.0],
            "y": [0.0] * size,
            "cluster": [1] * (size - 1) + [2],
            "weight<Occurrences>": range(1, size + 1),
        })
        links = pd.DataFrame({
            "source_id": range(1, size), "target_id": [size] * (size - 1), "strength": 1,
        })
        original_terms = terms.copy(deep=True)
        original_links = links.copy(deep=True)
        figure, axis, n_labels = plot_vos_network(
            {"items": terms, "links": links}, width_px=650, height_px=320, label_scale=1.8,
        )
        self.addCleanup(plt.close, figure)
        self.assertEqual(n_labels, size)
        self.assertCountEqual([text.get_text() for text in axis.texts], terms["label"])
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        boxes = [text.get_window_extent(canvas.get_renderer()) for text in axis.texts]
        for index, box in enumerate(boxes):
            with self.subTest(label=axis.texts[index].get_text()):
                self.assertTrue(figure.bbox.contains(box.x0, box.y0))
                self.assertTrue(figure.bbox.contains(box.x1, box.y1))
                self.assertFalse(any(box.overlaps(other) for other in boxes[:index]))
        pd.testing.assert_frame_equal(terms, original_terms)
        pd.testing.assert_frame_equal(links, original_links)

    def test_appearance_updates_exports_without_recalculating_network(self):
        data = pd.DataFrame({"Processed_Text": ["alpha beta", "beta gamma", "alpha gamma"]})
        initial = run_term_map(data, config={
            "min_occurrences": 1, "width_px": 500, "dpi": 150,
            "clustering_random_starts": 1, "layout_max_iterations": 30,
            "palette": "chronotome",
        }, include_archive=False)
        appearance = {"palette": "okabe_ito", "saturation": 0.0, "label_scale": 1.8, "link_opacity": 0.0}
        with patch("chronotome_core.term_mapping.create_vos_map", side_effect=AssertionError("layout recalculated")):
            restyled = restyle_term_map(initial, appearance)
        for name in ("terms", "links", "term_selection", "score_coverage"):
            self.assertIs(restyled["tables"][name], initial["tables"][name])
        initial_figure = initial["figures"]["term_map"]
        restyled_figure = restyled["figures"]["term_map"]
        self.assertGreater(restyled_figure.axes[0].texts[0].get_fontsize(), initial_figure.axes[0].texts[0].get_fontsize())
        self.assertLess(len(restyled_figure.axes[0].collections), len(initial_figure.axes[0].collections))
        self.assertNotEqual(initial["exports"]["term_map.svg"], restyled["exports"]["term_map.svg"])
        self.assertEqual(initial["metadata"]["settings"]["palette"], "chronotome")
        self.assertEqual(restyled["metadata"]["settings"]["palette"], "okabe_ito")
        initial_manifest = json.loads(initial["exports"]["term_map_manifest.json"])
        self.assertEqual(initial_manifest["labels_displayed"], len(initial["tables"]["terms"]))
        with zipfile.ZipFile(io.BytesIO(restyled["exports"]["chronotome_term_map_outputs.zip"])) as archive:
            online = json.loads(archive.read("vos_term_map.json"))
            manifest = json.loads(archive.read("term_map_manifest.json"))
            self.assertEqual(manifest["labels_displayed"], len(restyled["tables"]["terms"]))
            palette = online["config"]["color_schemes"]["cluster_colors"]
            self.assertEqual([entry["color"] for entry in palette], resolve_cluster_colors("okabe_ito", len(palette), 0.0))
            for entry in palette:
                self.assertEqual(len(set(colors.to_rgb(entry["color"]))), 1)
            for key, value in appearance.items():
                self.assertEqual(manifest["settings"][key], value)
            self.assertEqual(archive.read("vos_term_map_network.txt"), initial["exports"]["vos_term_map_network.txt"])
        with self.assertRaisesRegex(ValueError, "require regenerating"):
            restyle_term_map(initial, {"counting": "full"})


if __name__ == "__main__":
    unittest.main()
