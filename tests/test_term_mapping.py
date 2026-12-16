"""Reference and data-integrity checks for the extracted VOS term-map path."""

import csv
import io
import json
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.term_mapping import (
    DEFAULT_TERM_MAP_CONFIG, build_term_network, export_vosviewer, resolve_term_map_config, run_term_map,
)
from chronotome_core.vos_engine import (
    VOSNetwork, normalize_network, run_leiden, vos_engine_self_check,
)


class TermMappingTests(unittest.TestCase):
    def test_vosviewer_pair_uses_exact_ids_weights_and_single_line_labels(self):
        items = pd.DataFrame({
            "id": [5, 1, 3], "label": ['A, "B"', "C; D", "μ\tparticle\nphysics"],
            "cluster": [1, 0, 2], "weight<Occurrences>": [5, 1, 1],
            "x": [0.000002, 0.000003, 1.0], "y": [-1, 0, 1],
            "score<Citations>": [2., np.nan, 0.], "score<Missing>": [np.nan] * 3,
        })
        links = pd.DataFrame({"strength": [0.000001, 2.], "target_id": [3, 5], "source_id": [1, 3]})
        original = items.copy()
        outputs = export_vosviewer({"items": items, "links": links})
        pd.testing.assert_frame_equal(items, original)
        raw = outputs["vos_term_map_map.txt"].decode()
        self.assertIn('"A, ""B"""', raw)
        self.assertIn('"C; D"', raw)
        self.assertEqual(len(raw.splitlines()), 4)
        mapped = list(csv.DictReader(io.StringIO(raw), delimiter="\t"))
        network = list(csv.reader(io.StringIO(outputs["vos_term_map_network.txt"].decode()), delimiter="\t"))
        self.assertTrue(all(len(line) == 3 for line in network))
        json_file = json.loads(outputs["vos_term_map.json"])
        self.assertIn("van Eck", json_file["info"]["description"])
        online = json_file["network"]
        self.assertEqual([r["label"] for r in mapped], ['A, "B"', "C; D", "μ particle physics"])
        self.assertEqual([r["cluster"] for r in mapped], ["1", "", "2"])
        self.assertNotIn("cluster", online["items"][1])
        self.assertNotIn("score<Missing>", mapped[0])
        self.assertEqual(mapped[1]["score<Citations>"], "")
        self.assertEqual(online["items"][2]["scores"]["Citations"], 0)
        self.assertEqual([float(r["x"]) for r in mapped], items["x"].tolist())
        self.assertEqual([int(r["id"]) for r in mapped], [i["id"] for i in online["items"]])
        self.assertEqual([int(r["weight<Occurrences>"]) for r in mapped], [5, 1, 1])
        self.assertEqual([{"source_id": int(a), "target_id": int(b), "strength": float(s)}
                          for a, b, s in network], online["links"])
        self.assertEqual(online["links"][0], {"source_id": 1, "target_id": 3, "strength": .000001})
        items["cluster"] = 0
        files = export_vosviewer({"items": items, "links": links})
        self.assertNotIn("cluster", files["vos_term_map_map.txt"].decode().splitlines()[0])

    def test_vosviewer_rejects_mismatched_map_and_link_ids(self):
        items = pd.DataFrame({"id": [1, 2], "label": ["X", "Y"], "x": [1, 2], "y": [2, 1], "cluster": [1, 1]})
        for target, strength in ((7, 1), (1, 1), (2, 0), (2, float("inf"))):
            with self.subTest(target=target, strength=strength), self.assertRaises(ValueError):
                links = pd.DataFrame({"source_id": [1], "target_id": [target], "strength": [strength]})
                export_vosviewer({"items": items, "links": links})

    def test_bundled_cwts_karate_reference(self):
        self.assertTrue(vos_engine_self_check())

    def test_known_binary_and_frequency_product_links(self):
        documents = ["alpha beta beta", "beta gamma", "alpha gamma"]
        binary = build_term_network(documents, min_occurrences=1, max_doc_share=1.0)
        full = build_term_network(documents, min_occurrences=1, max_doc_share=1.0, counting="full")
        self.assertEqual(binary["terms"], ["alpha", "beta", "gamma"])
        np.testing.assert_array_equal(binary["occurrences"], [2, 2, 2])
        np.testing.assert_array_equal(binary["strength"], [1, 1, 1])
        np.testing.assert_array_equal(full["occurrences"], [2, 3, 2])
        np.testing.assert_array_equal(full["strength"], [2, 1, 1])

    def test_fractionalization_and_association_strength_known_graph(self):
        graph = VOSNetwork.from_edge_list(3, [0, 0, 1], [1, 2, 2], [2, 1, 1])
        fractional = normalize_network(graph, "fractionalization")
        association = normalize_network(graph, "association_strength")
        np.testing.assert_allclose(fractional.edge_weights, [2, 1.25, 2, 1.25, 1.25, 1.25])
        np.testing.assert_allclose(association.edge_weights, [16/9, 4/3, 16/9, 4/3, 4/3, 4/3])

    def test_missing_scores_remain_undefined_and_have_coverage(self):
        network = build_term_network(
            ["alpha beta", "beta gamma", "alpha gamma"], min_occurrences=1,
            max_doc_share=1.0, years=[None, None, None], citations=[0, 0, 0],
        )
        self.assertTrue(np.isnan(network["scores"]["Avg. pub. year"]).all())
        self.assertTrue(np.isnan(network["scores"]["Avg. norm. citations"]).all())
        np.testing.assert_array_equal(network["scores"]["Avg. citations"], [0, 0, 0])
        np.testing.assert_array_equal(network["score_coverage"]["Avg. pub. year"], [0, 0, 0])
        partial = build_term_network(
            ["alpha beta", "beta gamma", "alpha gamma"], min_occurrences=1,
            max_doc_share=1.0, citations=[10, None, None], normalized_citations=[2, None, None],
        )
        np.testing.assert_allclose(partial["scores"]["Avg. citations"][:2], [10, 10])
        self.assertTrue(np.isnan(partial["scores"]["Avg. citations"][2]))
        np.testing.assert_array_equal(partial["score_coverage"]["Avg. citations"], [1, 1, 0])

    def test_configuration_and_alignment_reject_bad_inputs(self):
        for options in ({"n_terms": -1}, {"max_doc_share": 0}, {"counting": "fractional"},
                        {"attraction": 1.5}, {"attraction": 1, "repulsion": 1},
                        {"clustering_random_starts": 0}, {"randomness": 0},
                        {"typo": 42}, {"seed": -1}, {"ngram_range": (2, 1)}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                resolve_term_map_config(options)
        self.assertIsNone(resolve_term_map_config({})["min_occurrences"])
        self.assertIsNone(DEFAULT_TERM_MAP_CONFIG["min_occurrences"])
        with self.assertRaisesRegex(ValueError, "one value for each"):
            build_term_network(["alpha beta", "beta gamma", "alpha gamma"], min_occurrences=1,
                               max_doc_share=1.0, years=[2020, 2021])
        with self.assertRaisesRegex(ValueError, "non-empty text"):
            build_term_network([None, ""])
        with patch("chronotome_core.term_mapping.MAX_CANDIDATE_TERMS", 2):
            with self.assertRaisesRegex(ValueError, "More than 2 candidate"):
                build_term_network(["alpha beta gamma"], min_occurrences=1, max_doc_share=1.0)

    def test_discarded_clusters_are_not_counted(self):
        graph = normalize_network(VOSNetwork.from_edge_list(3, [0, 0, 1], [1, 2, 2], [1, 1, 1]))
        clusters, count, _ = run_leiden(graph, resolution=100, min_cluster_size=2,
                                        merge_small_clusters=False, n_random_starts=1, n_iterations=2)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(clusters, [-1, -1, -1])

    def test_merging_cannot_keep_isolated_clusters_below_minimum_size(self):
        graph = normalize_network(VOSNetwork.from_edge_list(4, [0, 0, 1], [1, 2, 2], [1, 1, 1]))
        clusters, count, _ = run_leiden(graph, resolution=0.5, min_cluster_size=2,
                                        merge_small_clusters=True, n_random_starts=1, n_iterations=2)
        self.assertEqual(count, 1)
        self.assertEqual(clusters[3], -1)
        self.assertTrue((clusters[:3] >= 0).all())

    def test_runner_keeps_canonical_scores_components_and_portable_exports(self):
        data = pd.DataFrame({
            "Processed_Text": ["alpha beta", "beta gamma", "alpha gamma", "delta epsilon"],
            "Publication Year": [None, None, None, None],
            "Cited by": [0, 0, 0, 0],
            "MNCS": [2.0, 8.0, 4.0, 5.0],
            "MNCS_Defined": [True, False, True, True],
        })
        original = data.copy(deep=True)
        result = run_term_map(data, config={
            "min_occurrences": 1, "max_doc_share": 1.0, "n_terms": None,
            "clustering_random_starts": 1, "clustering_iterations": 2,
            "layout_max_iterations": 100, "width_px": 500, "dpi": 150,
        })
        pd.testing.assert_frame_equal(data, original)
        self.assertNotIn("data", result)
        self.assertEqual(result["metadata"]["mapped_terms"], 3)
        self.assertEqual(result["metadata"]["terms_removed_by_component_selection"], 2)
        terms = result["tables"]["terms"].set_index("label")
        self.assertEqual(terms.loc["alpha", "score<Avg. norm. citations>"], 3.0)
        self.assertEqual(terms.loc["beta", "score<Avg. norm. citations>"], 2.0)
        self.assertEqual(terms.loc["gamma", "score<Avg. norm. citations>"], 4.0)
        self.assertTrue(terms["score<Avg. pub. year>"].isna().all())
        exported = result["exports"]
        online = json.loads(exported["vos_term_map.json"])
        self.assertEqual(len(online["network"]["items"]), 3)
        self.assertTrue(all("Avg. pub. year" not in item["scores"] for item in online["network"]["items"]))
        self.assertNotIn(b"NaN", exported["vos_term_map.json"])
        self.assertTrue(exported["term_map.png"].startswith(b"\x89PNG"))
        self.assertTrue(exported["term_map.pdf"].startswith(b"%PDF"))
        self.assertIn(b"<svg", exported["term_map.svg"])
        with pd.ExcelFile(io.BytesIO(exported["term_map_tables.xlsx"])) as workbook:
            self.assertEqual(workbook.sheet_names, ["Terms", "Links", "Term Selection", "Score Coverage", "Parameters"])
            self.assertEqual(set(workbook.parse("Terms")["label"]), {"alpha", "beta", "gamma"})
        manifest = json.loads(exported["term_map_manifest.json"])
        self.assertEqual(manifest["settings"]["layout_max_iterations"], 100)
        self.assertEqual(manifest["settings"]["min_occurrences"], 1)
        with zipfile.ZipFile(io.BytesIO(exported["chronotome_term_map_outputs.zip"])) as archive:
            self.assertIn("vos_term_map_network.txt", archive.namelist())
            self.assertIn("vos_term_map_map.txt", archive.namelist())
            mapped = list(csv.DictReader(io.StringIO(archive.read("vos_term_map_map.txt").decode()), delimiter="\t"))
            ids = {int(r["id"]) for r in mapped}
            self.assertEqual(len(ids), 3)
            for line in archive.read("vos_term_map_network.txt").decode().splitlines():
                source, target, weight = line.split("\t")
                self.assertTrue({int(source), int(target)} <= ids)
                self.assertGreater(float(weight), 0)
            self.assertIn("term_map_manifest.json", archive.namelist())
            self.assertIn("term_map_tables.xlsx", archive.namelist())

    def test_interactive_map_preview_uses_svg_including_existing_results(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.session_state["thematic_preprocessing_results"] = {
            "data": pd.DataFrame({"Processed_Text": ["alpha beta", "beta gamma", "alpha gamma"]})
        }
        app.run()
        app.button(key="workflow-nav-VOS term mapping").click().run()
        app.checkbox(key="vos-auto-min").uncheck().run()
        app.number_input(key="vos-min").set_value(1)
        app.button(key="vos-generate").click().run()
        self.assertFalse(app.exception)
        def displayed_svg():
            return next(json.loads(frame.proto.json_args)["svg"] for frame in app.get("component_instance")
                        if frame.proto.component_name.endswith(".term_map"))
        self.assertIn('id="vos-term-label-0"', displayed_svg())

        exports = app.session_state["term_mapping_results"]["exports"]
        svg = exports.pop("term_map.svg")
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(displayed_svg().encode(), svg)
        self.assertEqual(app.session_state["term_mapping_results"]["exports"]["term_map.svg"], svg)


if __name__ == "__main__":
    unittest.main()
