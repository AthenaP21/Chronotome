import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.concepts import ConceptIndex
from chronotome_core.term_context import ConceptPattern, context_pattern, find_term_context, original_excerpts
from chronotome_ui.term_context import highlighted_excerpt


class ConceptEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "Title": ["Artificial intelligence", "Artificial intelligence and intelligence.",
                      "Artificial intelligence", "Other title", "Intelligence."],
            "Abstract": ["", "", "", "Artificial intelligence. Intelligence in isolation.", ""],
            "Author Keywords": ["", "", "artificial intelligence; Intelligence", "", ""],
            "Lexical_Segments": [
                "artificial intelligence", "artificial intelligence\nintelligence",
                "artificial intelligence\nintelligence", "artificial intelligence\nintelligence", "other",
            ],
        })
        self.index = ConceptIndex(
            ["artificial", "intelligence", "artificial intelligence", "ubiquitous compute"],
            labels={"ubiquitous compute": "ubiquitous computing"},
        )

    def test_only_contributors_and_only_separate_mentions(self):
        pattern = ConceptPattern("intelligence", self.index)
        found = find_term_context(self.data, pattern, processed_term="intelligence")
        self.assertEqual(list(found.sentences), [1, 3])
        self.assertEqual(list(found.keywords_only), [2])
        self.assertEqual(original_excerpts(self.data.iloc[2], pattern, keywords_only=True),
                         {"Author Keywords": "Intelligence"})
        self.assertEqual(original_excerpts(self.data.iloc[3], pattern, keywords_only=False),
                         {"Abstract": "Intelligence in isolation."})
        title = self.data.iloc[1].Title
        self.assertEqual(highlighted_excerpt(title, pattern),
                         "Artificial intelligence and <mark>intelligence</mark>.")
        self.assertEqual(highlighted_excerpt(title, context_pattern("intelligence")).count("<mark>"), 2)

    def test_alias_and_normalized_display_preserve_the_original_text(self):
        data = pd.DataFrame({
            "Title": ["AI and ubiquitous computing", "Other title"],
            "Lexical_Segments": ["artificial intelligence\nubiquitous compute", ""],
        })
        for label, marked in [("artificial intelligence", "<mark>AI</mark> and ubiquitous computing"),
                              ("ubiquitous computing", "AI and <mark>ubiquitous computing</mark>")]:
            with self.subTest(label=label):
                pattern = ConceptPattern(label, self.index, surface_forms={"compute": ["computing"]},
                                         phrase_aliases={"artificial intelligence": ["ai"]})
                self.assertEqual(list(find_term_context(data, pattern).sentences), [0])
                self.assertEqual(highlighted_excerpt(data.iloc[0].Title, pattern), marked)

    def test_dash_beside_a_phrase_is_not_an_internal_hyphen(self):
        pattern = ConceptPattern("artificial intelligence", self.index)
        text = "Around -artificial intelligence and non-artificial intelligence."
        self.assertEqual(highlighted_excerpt(text, pattern),
                         "Around -<mark>artificial intelligence</mark> and non-artificial intelligence.")

    def test_phrase_boundary_and_approved_plural(self):
        pattern = ConceptPattern("intelligence", self.index, term_merges={"intelligences": "intelligence"})
        self.assertEqual(highlighted_excerpt("Artificial intelligences. Artificial, intelligence.", pattern),
                         "Artificial intelligences. Artificial, <mark>intelligence</mark>.")

    def test_map_and_word_cloud_keep_separate_context_matches(self):
        def page():
            import streamlit as st
            from chronotome_ui.term_context import render_term_context

            data = st.session_state["papers"]
            render_term_context(data, "intelligence", key="cloud", use_processed=True)
            render_term_context(data, "intelligence", key="map", use_processed=True,
                                concept_index=st.session_state["index"])

        app = AppTest.from_function(page)
        app.session_state["papers"] = self.data.assign(Processed_Text=self.data.Lexical_Segments)
        app.session_state["index"] = self.index
        app.run()
        self.assertFalse(app.exception)
        summaries = [c.value for c in app.caption if "keyword match only" in c.value]
        self.assertEqual(len(summaries), 2)
        self.assertIn("4 papers with a title or abstract match · 0 with a keyword match only", summaries[0])
        self.assertIn("2 papers with a title or abstract match · 1 with a keyword match only", summaries[1])
