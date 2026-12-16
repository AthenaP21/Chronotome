import unittest
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.export import figure_svg, release_figures
from chronotome_core.term_context import context_pattern, find_term_context, original_excerpts
from chronotome_core.thematic_bibliometrics import _wordcloud, thematic_preprocessing
from chronotome_ui.term_context import highlighted_excerpt
from chronotome_ui.wordcloud_preview import select_cloud_term


class TermContextTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "Title": ["An Exoplanet.", pd.NA, "Transiting distant stars", "Other title", "Multiple exoplanets"],
            "Abstract": ["Compare planets.", "First sentence. The Exoplanet had rings! Other results.", "Orbit of a star.", "New result.", ""],
            "Author Keywords": ["exoplanet; escape", None, ["EXOPLANET", "orbit"], "pseudoexoplanet", ""],
            "Keywords Plus": [None, None, "EXOPLANET", "", "exoplanets"],
        }, index=[0,0,9,5,8])

    def test_sentences_and_keyword_only_are_original_and_disjoint(self):
        pattern = context_pattern("exoplanet")
        found = find_term_context(self.data, pattern)
        self.assertEqual(list(found.sentences), [0,1])
        self.assertEqual(list(found.keywords_only), [2])
        self.assertEqual(original_excerpts(self.data.iloc[1], pattern, keywords_only=False),
                         {"Abstract": "The Exoplanet had rings!"})
        self.assertEqual(original_excerpts(self.data.iloc[2], pattern, keywords_only=True),
                         {"Author Keywords":"EXOPLANET", "Keywords Plus":"EXOPLANET"})

    def test_single_field_map_keeps_only_eligible_papers_but_can_show_their_prose(self):
        found = find_term_context(self.data, context_pattern("Exoplanet"), source_fields=["Author Keywords"])
        self.assertEqual(list(found.sentences), [0])
        self.assertEqual(list(found.keywords_only), [2])

    def test_only_approved_variants_expand_phrases_and_matching_is_literal(self):
        pattern = context_pattern("multiple exoplanet", {"exoplanets":"exoplanet"})
        self.assertEqual(list(find_term_context(self.data, pattern).sentences), [4])
        self.assertIsNone(context_pattern("multiple exoplanet").search("multiple exoplanets"))
        for sample in ["<script>ring</script> <x> ring", "1.5 RING & ring"]:
            html = highlighted_excerpt(sample, context_pattern("ring"))
            self.assertNotIn("<script>", html)
            self.assertEqual(html.count("<mark>"), 2)
        self.assertIsNone(context_pattern("a.b").search("axb"))
        with self.assertRaises(ValueError):
            context_pattern(" ")

    def test_never_invents_a_phrase_across_fields_or_keywords(self):
        data = pd.DataFrame({"Title":["transit"], "Abstract":["depth"], "Author Keywords":["transit;depth"]})
        found = find_term_context(data, context_pattern("transit depth"))
        self.assertFalse(found.sentences or found.keywords_only)

    def test_normalization_keeps_attested_original_wording_and_limits_to_emitting_papers(self):
        data = pd.DataFrame({"Title": ["Radio telescopes scan the sky.", "Sample telescope-free surface."]})
        with patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None):
            result = thematic_preprocessing(data, "", {}, set(), min_df=1, max_df=1.)
        self.assertIn("telescopes", result["term_surface_forms"]["telescope"])
        pattern = context_pattern("radio telescope", surface_forms=result["term_surface_forms"])
        found = find_term_context(result["data"], pattern, processed_term="radio telescope")
        self.assertEqual(list(found.sentences), [0])
        self.assertIn("<mark>Radio telescopes</mark>", highlighted_excerpt(data.iloc[0].Title, pattern))
        # A form observed when producing a lemma need not receive that lemma in every paper.
        conflict = result["data"].assign(Processed_Text=["other", "other"])
        self.assertFalse(find_term_context(conflict, pattern, processed_term="radio telescope").sentences)

    def test_wordcloud_targets_belong_to_actual_exported_chart(self):
        table = pd.DataFrame({"ngram": ["transit depth", "exoplanets", "orbit"], "count": [10,8,2]})
        figure = _wordcloud(table, "Terms")
        self.addCleanup(release_figures, [figure])
        regions, svg = figure._chronotome_cloud_regions, figure_svg(figure)
        self.assertIsNotNone(ElementTree.fromstring(svg).find(".//*[@id='chronotome-wordcloud-image']"))
        self.assertEqual({r[0] for r in regions}, set(table.ngram))
        for _, x, y, w, h in regions:
            self.assertTrue(0 <= x < x+w <= 1 and 0 <= y < y+h <= 1)
        with patch("chronotome_ui.wordcloud_preview.st.session_state", {"test": "exoplanets"}), \
                patch("chronotome_ui.wordcloud_preview._component", side_effect=["exoplanets", "", "unknown"]) as component:
            self.assertEqual(select_cloud_term(svg, regions, key="test"), "exoplanets")
            self.assertEqual(component.call_args.kwargs["selected"], "exoplanets")
            self.assertIsNone(select_cloud_term(svg, regions, key="test"))  # Explicit second-click clear.
            self.assertIsNone(select_cloud_term(svg, regions, key="test"))

    def test_selected_cloud_term_opens_paged_evidence_without_rebuilding_the_figure(self):
        def page():
            import streamlit as st
            from chronotome_ui.thematic_analysis import _ngram_preview
            _ngram_preview(st.session_state["fixture"], "unigram_frequency", "wordcloud_unigrams", {})

        data = pd.DataFrame({
            "Title": [f"Transit survey {i}" for i in range(6)] + ["A keyword-only paper"],
            "Processed_Text": ["transit"] * 7, "Author Keywords": [""] * 6 + ["transit;orbit"],
        })
        table = pd.DataFrame({"ngram": ["transit"], "count": [7]})
        result = {"data": data, "tables": {"unigram_frequency": table}, "figures": {
            "wordcloud_unigrams": SimpleNamespace(_chronotome_cloud_regions=[("transit", .1, .1, .2, .2)])
        }}
        app = AppTest.from_function(page)
        app.session_state["fixture"] = result
        with patch("chronotome_ui.thematic_analysis._render_figure",
                   side_effect=lambda *a, svg_preview: svg_preview(b"<svg/>")), \
                patch("chronotome_ui.thematic_analysis.select_cloud_term", return_value="transit") as choose, \
                patch("chronotome_ui.term_context.find_term_context", wraps=find_term_context) as scan:
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(any("6 papers with a title or abstract match · 1 with a keyword match only" in c.value
                                for c in app.caption))
            self.assertEqual(scan.call_count, 1)
            app.number_input[0].set_value(2).run()
            self.assertFalse(app.exception)
            self.assertEqual(scan.call_count, 1)
            text = " ".join(x.proto.body for x in app.get("html"))
            self.assertIn("<mark>Transit</mark> survey 5", text)
            self.assertNotIn("survey 4", text)
            choose.return_value = None
            app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.get("html"))
            self.assertFalse(app.number_input)
            self.assertFalse(any("keyword match only" in c.value for c in app.caption))
            self.assertEqual(scan.call_count, 1)

    def test_following_clouds_keep_their_streamlit_slots_when_first_context_opens_or_closes(self):
        data = pd.DataFrame({"Title": ["Transit depth"], "Processed_Text": ["transit depth"]})
        kinds = ["unigram", "bigram", "trigram", "quadgram", "combined_ngram"]
        terms = ["transit", "transit depth", None, None, None]
        result = {
            "data": data, "warnings": [], "preprocessing_method": "fixture", "search_terms": [], "min_df": 1,
            "tables": {f"{kind}_frequency": pd.DataFrame({"ngram": [term] if term else []})
                       for kind, term in zip(kinds, terms)},
            "figures": {f"wordcloud_{kind}s": SimpleNamespace(_chronotome_cloud_regions=[(term, 0, 0, 1, 1)])
                        for kind, term in zip(kinds, terms) if term},
        }
        selected = {}

        def display(svg, regions, *, key):
            select_cloud_term(svg, regions, key=key)  # Emit the real component into the Streamlit tree.
            return selected.get(regions[0][0])

        def cloud_paths(block, path=()):
            paths = {}
            for idx, child in block.children.items():
                if child.type == "component_instance":
                    paths[child.proto.id] = path + (idx,)
                elif hasattr(child, "children"):
                    paths.update(cloud_paths(child, path + (idx,)))
            return paths

        app = AppTest.from_string("from chronotome_ui.thematic_analysis import render_thematic_analysis\n"
                                  "render_thematic_analysis()")
        with (
            patch("chronotome_ui.thematic_analysis.guided_handoff", return_value=(data, "fixture", "fixture")),
            patch("chronotome_ui.thematic_analysis.run_thematic_preprocessing", return_value=result) as process,
            patch("chronotome_ui.thematic_analysis._stage_downloads"),
            patch("chronotome_ui.thematic_analysis._render_figure",
                  side_effect=lambda *a, svg_preview: svg_preview(b"<svg/>") if svg_preview else None),
            patch("chronotome_ui.thematic_analysis.select_cloud_term", side_effect=display),
        ):
            app.run()
            app.button(key="run-thematic-preprocessing").click().run()
            self.assertFalse(app.exception)
            slots = cloud_paths(app.main)
            self.assertEqual(len(slots), 2)
            for term in ("transit", None):
                selected["transit"] = term
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual(cloud_paths(app.main), slots)
                self.assertEqual(any("Words in context:" in el.proto.body for el in app.get("html")), bool(term))
            process.assert_called_once()
