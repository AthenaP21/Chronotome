"""Equivalent tagged and spreadsheet WoS records should yield the same thematic inputs."""

from io import BytesIO
import unittest

import pandas as pd

from chronotome import run_ingestion
from chronotome_core.concepts import ConceptIndex
from chronotome_core.lexical_stats import frequency_table, source_runs
from chronotome_core.lineages import run_lineages
from chronotome_core.runner import run_thematic_preprocessing
from chronotome_core.term_context import ConceptPattern, context_pattern


def exports():
    tagged, rows = ["FN Clarivate", "VR 1.0"], []
    for i, year in enumerate((2019, 2019, 2022, 2022), 1):
        uid = f"WOS:{i:015d}"
        title = f"Spectral survey {i}"
        tagged.extend([
            "PT J", f"TI {title}", f"PY {year}", f"UT {uid}",
            'AB Stellar "radial velocity" measurements.', "   Transit photometry.",
            "DE <italic>Solar</italic> wind; stellar", "   spectra;",
            "   radial velocity", "ID LIGHT", "   CURVES; EXOPLANETS", "ER",
        ])
        rows.append({
            "Article Title": title, "Publication Year": year, "UT (Unique WOS ID)": uid,
            "Abstract": "Stellar radial velocity measurements. Transit photometry.",
            "Author Keywords": "Solar wind; stellar spectra; radial velocity",
            "Keywords Plus": "LIGHT CURVES; EXOPLANETS",
        })
    text = BytesIO("\n".join([*tagged, "EF"]).encode())
    text.name = "export.txt"
    workbook = BytesIO()
    pd.DataFrame(rows).to_excel(workbook, index=False)
    workbook.name = "export.xlsx"
    return text, workbook


class WosThematicParityTests(unittest.TestCase):
    def test_keywords_lexical_counts_and_lineages_agree(self):
        imports = [run_ingestion(files=[file], include_archive=False) for file in exports()]
        a, b = [item["processed_data"] for item in imports]
        self.assertEqual(len(a), 4)
        self.assertNotIn("Web of Science Excel", " ".join(imports[0]["warnings"]))
        self.assertIn("Web of Science Excel", " ".join(imports[1]["warnings"]))
        self.assertIn('"radial velocity"', a.Abstract.iat[0])
        self.assertNotIn('"', b.Abstract.iat[0])
        fields = ["Chronotome_ID", "Title", "Author Keywords", "Keywords Plus"]
        pd.testing.assert_frame_equal(a[fields], b[fields], check_dtype=False)
        keywords = [item["linked_tables"]["keywords"][["Chronotome_ID", "Vocabulary", "Term"]]
                    for item in imports]
        pd.testing.assert_frame_equal(*keywords)
        self.assertEqual(len(keywords[0]), 20)
        texts = [run_thematic_preprocessing(
            frame, "", {}, set(), include_outputs=False, include_archive=False,
        )["data"] for frame in (a, b)]
        for field in ("Lexical_Segments", "Processed_Text"):
            pd.testing.assert_series_equal(texts[0][field], texts[1][field])
        tables = [frequency_table(t.Lexical_Segments, 1, 1.0, "term_frequency") for t in texts]
        pd.testing.assert_frame_equal(*tables)
        self.assertIn("stellar radial velocity", tables[0].ngram.values)
        self.assertNotIn("wind stellar", tables[0].ngram.values)
        for entity in ("concepts", "keywords"):
            results = [run_lineages(t, periods=[(2019, 2019), (2022, 2022)], entity=entity)
                       for t in texts]
            self.assertFalse(results[0]["transitions"].empty)
            for key in ("memberships", "diagnostics", "transitions"):
                pd.testing.assert_frame_equal(results[0][key], results[1][key])

    def test_only_wos_prose_ignores_typographical_quotes(self):
        title = 'Stellar "radial velocity" and "hot-Jupiter"-type planets. Star""light'
        data = pd.DataFrame({"Primary Database": ["Web of Science", "Scopus"], "Title": [title, title]})
        cleaned = run_thematic_preprocessing(
            data, "", {}, set(), include_outputs=False, include_archive=False,
        )["data"]
        self.assertEqual(cleaned.Combined_Raw_Text.tolist(), [title, title])
        self.assertIn("stellar radial velocity", cleaned.Lexical_Segments.iat[0])
        self.assertNotIn("stellar radial velocity", cleaned.Lexical_Segments.iat[1])
        self.assertNotIn("starlight", cleaned.Processed_Text.iat[0])
        term = "hot-jupiter-type"
        self.assertIn(term, cleaned.Lexical_Segments.iat[0])
        for matcher in (ConceptPattern(term, ConceptIndex([term])), context_pattern(term)):
            self.assertIsNotNone(matcher.search(title))

    def test_scopus_primary_with_backfilled_wos_abstract(self):
        tagged, workbook = exports()
        outputs = []
        for wos in (tagged, workbook):
            scopus = BytesIO(b"Title,Year,EID,Cited by\nSpectral survey 1,2019,2-s2.0-123,9\n")
            scopus.name = "scopus.csv"
            group = run_ingestion(scopus_files=[scopus], wos_files=[wos], include_archive=False)
            outputs.append(run_thematic_preprocessing(
                group["processed_data"], "", {}, set(), linked_tables=group["linked_tables"],
                include_outputs=False, include_archive=False,
            )["data"].set_index("Title").loc["Spectral survey 1"])
        self.assertEqual(outputs[0]["Primary Database"], "Scopus")
        self.assertIn('"radial velocity"', outputs[0].Abstract)
        self.assertEqual(outputs[0].Lexical_Segments, outputs[1].Lexical_Segments)

    def test_quotation_spacing_matches_original_excerpts_without_joining_sentences(self):
        phrase = "stellar radial velocity"
        index = ConceptIndex([phrase])
        for matcher in (ConceptPattern(phrase, index), context_pattern(phrase)):
            self.assertIsNotNone(matcher.search('stellar "radial velocity"'))
            self.assertIsNotNone(matcher.search('"stellar radial" velocity'))
            for gap in ('"', '"; ', '." ', '\n"', ", ", " 12 "):
                text = "stellar" + gap + "radial velocity"
                self.assertIsNone(matcher.search(text))
                self.assertEqual(list(source_runs(text)), [["stellar"], ["radial", "velocity"]])
