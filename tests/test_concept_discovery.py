"""Use the same concept vocabulary across years, report exports and paper evidence."""

import json
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.batch_discovery import normalize_discovery_settings, run_discovery_report
from chronotome_core.lineages import lineage_evidence, run_lineages
from chronotome_core.radar import run_radar
from chronotome_ui.discovery import discovery_data


PERIODS = ((2018, 2018), (2020, 2020))


def corpus():
    repeated = "artificial intelligence\nartificial intelligence\nrobotics"
    return pd.DataFrame({
        "Chronotome_ID": list("ABCDEFG"),
        "Publication Year": [2018, 2018, 2019, 2020, 2020, None, 2020],
        "Lexical_Segments": [repeated, repeated, "robotics lab", repeated, repeated,
                             "robotics lab", "intelligence"],
    }, index=[3] * 7)


class ConceptDiscoveryTests(unittest.TestCase):
    def test_guided_handoff_aligns_source_text_and_keeps_phrase_boundaries(self):
        data = corpus()
        cleaned = data.iloc[::-1].copy()
        cleaned["Combined_Raw_Text"] = cleaned["Chronotome_ID"] + " paper"
        cleaned.attrs["ngram_mode"] = "filtered_tokens"
        cleaned.attrs["concept_priority"] = ("artificial intelligence",)
        cleaned.attrs["concept_endings"] = {"compute": ("computing",)}
        joined = discovery_data(data.drop(columns="Lexical_Segments"), {
            "thematic_preprocessing_results": {"data": cleaned},
        })
        self.assertEqual(joined.attrs, cleaned.attrs)
        self.assertEqual(joined["Combined_Raw_Text"].tolist(), [f"{i} paper" for i in "ABCDEFG"])
        self.assertEqual(joined["Lexical_Segments"].tolist(), data["Lexical_Segments"].tolist())

    def test_radar_learns_from_included_years_only_and_counts_each_paper_once(self):
        from chronotome_core.concepts import discovery_concept_reader

        data = corpus()
        with patch("chronotome_core.concepts.discovery_concept_reader", wraps=discovery_concept_reader) as reader:
            result = run_radar(data, entity="concepts", min_documents=1, incomplete_years=[2019])
        self.assertEqual(list(reader.call_args.kwargs["positions"]), [0, 1, 3, 4, 6])
        self.assertEqual(result["metadata"]["ngram_range"], (1, 3))
        counts = result["annual_counts"]
        counts = counts[counts["Included"]].groupby("Term")["Papers"].sum()
        self.assertEqual(counts.to_dict(), {"artificial intelligence": 4, "intelligence": 1, "robotics": 4})
        lexical = run_radar(data, entity="terms", min_documents=1, incomplete_years=[2019])
        self.assertIn("artificial", lexical["annual_counts"]["Term"].values)
        self.assertEqual(lexical["metadata"]["ngram"], 1)

    def test_lineages_and_paper_evidence_use_one_vocabulary_across_selected_periods(self):
        from chronotome_core.concepts import discovery_concept_reader

        data = corpus()
        with patch("chronotome_core.concepts.discovery_concept_reader", wraps=discovery_concept_reader) as reader:
            result = run_lineages(data, entity="concepts", periods=PERIODS)
            edge = result["transitions"].iloc[0]
            papers = lineage_evidence(data, result, edge["Transition"])
        self.assertEqual(reader.call_count, 2)
        for call in reader.call_args_list:
            self.assertEqual(list(call.kwargs["positions"]), [0, 1, 3, 4, 6])
            self.assertEqual(call.kwargs["min_documents"], 2)
        self.assertEqual(set(edge["Terms"]), {"artificial intelligence", "robotics"})
        self.assertEqual(set(papers["Chronotome_ID"]), set("ABDE"))
        self.assertTrue(all(set(terms) == set(edge["Terms"]) for terms in papers["Shared terms in paper"]))

    def test_batch_settings_and_exports(self):
        for report in ("radar", "lineages"):
            with self.subTest(report=report):
                settings = {"entity": "concepts", "ngram": 2}
                if report == "lineages":
                    settings["periods"] = PERIODS
                result = run_discovery_report(report, corpus(), settings=settings)
                metadata = json.loads(result["exports"]["Results/settings.json"])
                self.assertEqual(metadata["fields"], ["Lexical_Segments"])
                self.assertEqual(metadata["entity"], "concepts")
                self.assertEqual(metadata["ngram_range"], [1, 2])
                with self.assertRaisesRegex(ValueError, "ngram"):
                    normalize_discovery_settings({report: dict(settings, ngram=1)})

    def test_lexical_segments_required_and_concept_controls_are_independent(self):
        with self.assertRaisesRegex(ValueError, "Minimum papers"):
            run_radar(corpus(), entity="concepts", min_documents=None)
        with self.assertRaisesRegex(ValueError, "maximum concept length"):
            run_lineages(corpus(), periods=PERIODS, entity="concepts", ngram=1)
        with self.assertRaisesRegex(ValueError, "Lexical_Segments"):
            run_radar(corpus().rename(columns={"Lexical_Segments": "Processed_Text"}), entity="concepts")
        app = AppTest.from_string(
            "from chronotome_ui.discovery_controls import discovery_units\n"
            "from chronotome_ui.batch_controls import _longitudinal\n"
            "import pandas as pd\n"
            "discovery_units(pd.DataFrame({'Title':['Text']}), 'raw')\n"
            "filtered = pd.DataFrame({'Lexical_Segments':['Text']})\n"
            "filtered.attrs['ngram_mode'] = 'filtered_tokens'\n"
            "discovery_units(filtered, 'filtered')\n"
            "discovery_units(pd.DataFrame({'Lexical_Segments':['Text']}), 'clean', words_only=True)\n"
            "_longitudinal('radar', None, {'Thematic analysis':'No text'})\n"
            "_longitudinal('lineages', None, {})"
        ).run()
        self.assertFalse(app.exception)
        for key in ("raw", "filtered", "full-radar"):
            self.assertFalse(any("Concept" in option for option in app.selectbox(key=key + "-entity").options))
        for key in ("clean", "full-lineages"):
            app.selectbox(key=key + "-entity").select("concepts").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key=key + "-concept-length").value, 3)
            app.selectbox(key=key + "-entity").select("terms").run()
            self.assertEqual(app.selectbox(key=key + "-ngram").value, 1)
