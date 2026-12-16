"""Regression checks for opening and styling a VOS map in Streamlit."""

from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.term_mapping import resolve_cluster_colors, restyle_term_map, run_term_map


APP = Path(__file__).resolve().parents[1] / "app.py"


class VosAppearancePageTests(unittest.TestCase):
    def test_vos_stays_locked_until_thematic_preprocessing(self):
        app = AppTest.from_file(str(APP)).run()
        app.session_state["entity_resolution_results"] = {
            "article_summary": pd.DataFrame({"Title": ["A clean corpus"]}),
        }
        app.run()
        app.button(key="workflow-nav-Thematic analysis").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.button(key="thematic-to-vos").proto.disabled)
        self.assertTrue(app.button(key="workflow-nav-VOS term mapping").proto.disabled)

        app.session_state["thematic_preprocessing_results"] = {
            "data": pd.DataFrame({"Processed_Text": ["clean corpus"]}),
        }
        app.run()
        app.button(key="thematic-to-vos").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["chronotome_page"], "VOS term mapping")
        self.assertFalse(any(control.key == "vos-dataset" for control in app.selectbox))
        self.assertTrue(any("Nees Jan van Eck and Ludo Waltman" in note.value for note in app.caption))

    def test_map_continues_to_institutional_networks_without_generating_a_map(self):
        app = AppTest.from_file(str(APP)).run()
        app.session_state["entity_resolution_results"] = {
            "article_summary": pd.DataFrame({"Title": ["A clean corpus"], "Institutions_Extracted": [["University A"]]}),
        }
        app.session_state["thematic_preprocessing_results"] = {
            "data": pd.DataFrame({"Processed_Text": ["clean corpus"]}),
        }
        app.run()
        app.button(key="workflow-nav-VOS term mapping").click().run()
        app.button(key="vos-to-institutional").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.session_state["chronotome_page"], "Institutional analysis")

    def test_appearance_updates_live_and_download_preparation_reuses_network(self):
        app = AppTest.from_file(str(APP)).run()
        app.session_state["thematic_preprocessing_results"] = {
            "data": pd.DataFrame({"Processed_Text": ["alpha beta", "beta gamma", "alpha gamma"]}),
        }
        app.run()
        app.button(key="workflow-nav-VOS term mapping").click().run()
        app.checkbox(key="vos-auto-min").uncheck().run()
        app.number_input(key="vos-min").set_value(1)

        def saved_artifacts():
            exports = app.session_state["term_mapping_results"]["exports"]
            with ZipFile(BytesIO(exports["chronotome_term_map_outputs.zip"])) as archive:
                return (
                    archive.read("term_map.svg"),
                    json.loads(archive.read("term_map_manifest.json")),
                    json.loads(archive.read("vos_term_map.json")),
                )

        def preview():
            frames = [json.loads(frame.proto.json_args)["svg"] for frame in app.get("component_instance")
                      if frame.proto.component_name.endswith(".term_map")]
            self.assertEqual(len(frames), 1)
            return frames[0]

        def has_download(key):
            return any(button.proto.id.endswith(f"-{key}") for button in app.get("download_button"))

        with (
            patch("chronotome_ui.term_mapping.run_term_map", wraps=run_term_map) as runner,
            patch("chronotome_ui.term_mapping.restyle_term_map", wraps=restyle_term_map) as export,
        ):
            app.button(key="vos-generate").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertTrue(app.checkbox(key="vos-style-shaded-nodes").value)
            for name in ("vos_term_map_map.txt", "vos_term_map_network.txt", "vos_term_map.json"):
                self.assertTrue(has_download("vos-file-" + name))
            self.assertTrue(app.button(key="vos-to-institutional").disabled)
            svg_before, baseline_manifest, online_before = saved_artifacts()
            self.assertEqual(baseline_manifest["settings"]["palette"], "chronotome")
            self.assertFalse(any(button.label == "Apply appearance" for button in app.button))
            self.assertFalse(any(button.key == "vos-prepare-downloads" for button in app.button))
            original_preview = preview()
            for index in range(3):
                self.assertIn(f'id="vos-term-label-{index}"', original_preview)
                self.assertIn(f'id="vos-shaded-node-{index}"', original_preview)

            app.selectbox(key="vos-style-palette").set_value("okabe_ito").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            palette_preview = preview()
            self.assertNotEqual(palette_preview, original_preview)
            self.assertIn(resolve_cluster_colors("okabe_ito", 1)[0], palette_preview)

            app.slider(key="vos-style-saturation").set_value(40).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            saturation_preview = preview()
            self.assertNotEqual(saturation_preview, palette_preview)
            self.assertIn(resolve_cluster_colors("okabe_ito", 1, saturation=0.4)[0], saturation_preview)
            self.assertTrue(has_download("vos-download-svg"))
            self.assertFalse(has_download("vos-download"))
            runner.assert_called_once()
            export.assert_not_called()

            app.button(key="vos-prepare-downloads").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertTrue(has_download("vos-download"))
            self.assertTrue(has_download("vos-xlsx"))
            app.run()
            self.assertFalse(any(button.key == "vos-prepare-downloads" for button in app.button))
            self.assertEqual(app.selectbox(key="vos-style-palette").value, "okabe_ito")
            self.assertEqual(app.slider(key="vos-style-saturation").value, 40)
            runner.assert_called_once()
            export.assert_called_once()

        svg_after, manifest, online_after = saved_artifacts()
        self.assertNotEqual(svg_before, svg_after)
        self.assertEqual(manifest["settings"]["palette"], "okabe_ito")
        self.assertAlmostEqual(manifest["settings"]["saturation"], 0.4)
        self.assertTrue(manifest["settings"]["gradient_circles"])
        self.assertEqual(online_before["network"], online_after["network"])
        color_before = online_before["config"]["color_schemes"]["cluster_colors"][0]["color"]
        color_after = online_after["config"]["color_schemes"]["cluster_colors"][0]["color"]
        self.assertNotEqual(color_before, color_after)
        self.assertIn(color_after.encode(), svg_after)
        self.assertIn(color_after, preview())

    def test_map_term_selection_uses_original_fields_and_does_not_rebuild(self):
        app = AppTest.from_file(str(APP)).run()
        data = pd.DataFrame({"Processed_Text": ["alpha beta", "beta gamma", "alpha gamma"],
                             "Title": ["Alphas beta", "Beta gamma", "Alpha gamma"]})
        app.session_state["thematic_preprocessing_results"] = {
            "data": data, "tables": {"term_variant_merges": pd.DataFrame({"Plural":["alphas"], "Singular":["alpha"]})},
            "term_surface_forms": {"alpha": ["alphas"]},
        }
        app.run()
        app.button(key="workflow-nav-VOS term mapping").click().run()
        app.checkbox(key="vos-auto-min").uncheck().run()
        app.number_input(key="vos-min").set_value(1)
        with patch("chronotome_ui.term_mapping.run_term_map", wraps=run_term_map) as runner:
            app.button(key="vos-generate").click().run()
            with patch("chronotome_ui.term_map_preview._component", return_value="alpha"), \
                    patch("chronotome_ui.term_mapping.render_term_context") as context:
                app.run()
            self.assertFalse(app.exception)
            runner.assert_called_once()
            context.assert_called_once()
            self.assertIs(context.call_args.args[0], data)
            self.assertEqual(context.call_args.args[1], "alpha")
            self.assertEqual(context.call_args.kwargs["term_merges"], {"alphas":"alpha"})
            self.assertEqual(context.call_args.kwargs["surface_forms"], {"alpha": ["alphas"]})
            self.assertTrue(context.call_args.kwargs["use_processed"])
