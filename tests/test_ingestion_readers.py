"""Regression tests for delimited uploads and record identity."""

import io
import unittest

import pandas as pd

from chronotome_core.io import (
    InputError,
    inspect_source_uploads,
    normalize_doi,
    read_uploaded_file_detailed,
)
from chronotome_core.preprocessing import clean_wos_authors, normalize_title_key


def upload(content, name):
    source = io.BytesIO(content)
    source.name = name
    return source


class IngestionReaderTests(unittest.TestCase):
    def test_control_characters_rejected_before_harmonization(self):
        for content in (
            b"Title,Year\nBad\x01title,2020\n",
            b"Article Title\tPublication Year\nBad\x0btitle\t2020\n",
            b"PT J\nTI Bad\x0ctitle\nER\n",
            b"PMID- 123\nTI  - Study\x1f\n",
            b"TY  - JOUR\nTI  - Study\x00\nER  -\n",
            b"@article{k, title={Bad\x08title}}",
        ):
            with self.subTest(content=content), self.assertRaisesRegex(InputError, "control character"):
                read_uploaded_file_detailed(upload(content, "arbitrary.bin"))

    def test_duplicate_excel_headers_checked_before_pandas_renames_them(self):
        for name in ("Title", " Title "):
            output = io.BytesIO()
            pd.DataFrame([["One", "Two"]], columns=["Title", name]).to_excel(output, index=False)
            with self.subTest(name=name), self.assertRaisesRegex(InputError, "duplicate column"):
                read_uploaded_file_detailed(upload(output.getvalue(), "arbitrary.txt"))

    def test_tagged_ut_before_pt_keeps_identifiers_on_the_correct_records(self):
        for prefix in ("WOS:", "https://openalex.org/W", "W", "OpenAlex:W"):
            text = f"UT {prefix}123\nPT J\nTI First\nER\nUT {prefix}456\nPT J\nTI Next\nER\n"
            frame, parser = read_uploaded_file_detailed(upload(text.encode(), "arbitrary.csv"))
            self.assertIn("Tagged plaintext", parser)
            self.assertEqual(frame["UT"].tolist(), [prefix + "123", prefix + "456"])
            self.assertEqual(frame["TI"].tolist(), ["First", "Next"])
            self.assertFalse(frame.attrs["parse_warnings"])

    def test_tabular_ut_header_is_not_a_tagged_accession(self):
        table = b"UT (Unique WOS ID),Article Title\nWOS:999,My title\n"
        frame, parser = read_uploaded_file_detailed(upload(table, "records.txt"))
        self.assertIn("CSV", parser)
        self.assertEqual(frame.loc[0, "Article Title"], "My title")

    def test_conservative_csv_checks_report_the_malformed_record(self):
        header = b"Title,Year\n"
        for rows, error in [
            (b"First,2020,excess\nNext,2021\n", "3 fields.*line 2"),
            (b"First,2020\nNext\n", "1 fields.*line 3"),
            (b'First,2020\n"Next,2021\n', "malformed quoting near line 3"),
        ]:
            with self.subTest(rows=rows), self.assertRaisesRegex(InputError, error):
                read_uploaded_file_detailed(upload(header + rows, "scopus.csv"))

        tsv = b"Article Title\tPublication Year\tAbstract\n\t\n"
        with self.assertRaisesRegex(InputError, "2 fields.*line 2"):
            read_uploaded_file_detailed(upload(tsv, "wos.txt"))

    def test_multiline_delimited_records_keep_original_characters_and_references(self):
        text = 'Title;Year;References;Abstract\n"Étude; test";2020;"";"First\nsecond"\nNext;2021;N/A;\n'
        frame, parser = read_uploaded_file_detailed(upload(text.encode("cp1252"), "scopus.csv"))

        self.assertIn("Semicolon-delimited CSV (cp1252)", parser)
        self.assertEqual(frame["Title"].tolist(), ["Étude; test", "Next"])
        self.assertEqual(frame.loc[0, "Abstract"], "First\nsecond")
        self.assertEqual(frame.loc[0, "References"], "")
        self.assertTrue(pd.isna(frame.loc[1, "References"]))
        self.assertTrue(pd.isna(frame.loc[1, "Abstract"]))

    def test_excel_named_text_export_keeps_literal_quotes(self):
        text = 'Article Title\tPublication Year\r\n"Quoted title"\t2020\r\n'
        frame, parser = read_uploaded_file_detailed(upload(text.encode("utf-16"), "wos.xls"))

        self.assertIn("utf-16; literal quotes", parser)
        self.assertEqual(frame.loc[0, "Article Title"], '"Quoted title"')
        self.assertEqual(frame.loc[0, "Publication Year"], 2020)

    def test_wos_tabular_text_with_quoted_headers_uses_standard_quoting(self):
        text = (
            'Article Title\t"Publication Year"\t"Abstract"\n'
            '"A study"\t"2020"\t"A result with ""reported"" values"\n'
        )
        frame, parser = read_uploaded_file_detailed(upload(text.encode("utf-8"), "wos.txt"))

        self.assertEqual(parser, "Tab-delimited text (utf-8)")
        self.assertEqual(frame.loc[0, "Article Title"], "A study")
        self.assertEqual(frame.loc[0, "Publication Year"], 2020)
        self.assertEqual(frame.loc[0, "Abstract"], 'A result with "reported" values')

    def test_tsv_title_header_with_padding_is_not_misread_as_tagged_wos(self):
        frame, parser = read_uploaded_file_detailed(upload(b"TI \tPY\nA study\t2020\n", "wos.txt"))

        self.assertIn("Tab-delimited text", parser)
        self.assertEqual(frame.loc[0, "TI"], "A study")

    def test_wos_keyword_wraps_are_not_entry_separators(self):
        tagged = (
            b"PT J\nAU Jones, E\n   Smith, J\nAF Jones, Emma\n   Smith, John\nTI Orbital dynamics\n"
            b"DE Generative\n   Adversarial Networks; solar\n   wind;\n   stars\nDE planets\n"
            b"ID DEEP\n   LEARNING;\nID LIGHT\n   CURVES\n"
            b"C1 Institute A\n   Institute B\nCR Jones E, 2019\n   Smith J, 2018\nER\nEF\n"
        )
        frame, _ = read_uploaded_file_detailed(upload(tagged, "renamed.csv"))
        self.assertEqual(frame.at[0, "DE"], "Generative Adversarial Networks; solar wind; stars; planets")
        self.assertEqual(frame.at[0, "ID"], "DEEP LEARNING; LIGHT CURVES")
        self.assertEqual(frame.at[0, "AU"], "Jones, E; Smith, J")
        self.assertEqual(frame.at[0, "AF"], "Jones, Emma; Smith, John")
        self.assertEqual(frame.at[0, "C1"], "Institute A; Institute B")
        self.assertEqual(frame.at[0, "CR"], "Jones E, 2019; Smith J, 2018")

    def test_wos_inline_styles_do_not_consume_scientific_notation(self):
        tagged = (
            b"PT J\nTI <monospace>RADYN</monospace> and e<acute accent>chelle\n"
            b"AB VMR<INF>H<INF>2</INF>O</INF><br />1<Mplanet/MEarth<20, <mu(delta)>, <sigma> and x &lt; 4. "
            b"Keep <INF> and 14<middle dot>2.\nDE <italic>Ariel</italic>; sky\n"
            b"ID A &amp; B\nCR <bold>Original reference</bold>\nER\nEF\n"
        )
        frame, _ = read_uploaded_file_detailed(upload(tagged, "study.txt"))
        self.assertEqual(frame.at[0, "TI"], "RADYN and echelle")
        self.assertEqual(frame.at[0, "AB"],
                         "VMRH2O 1<Mplanet/MEarth<20, <mu(delta)>, <sigma> and x < 4. Keep <INF> and 14·2.")
        self.assertEqual(frame.at[0, "DE"], "Ariel; sky")
        self.assertEqual(frame.at[0, "ID"], "A & B")
        self.assertEqual(frame.at[0, "CR"], "<bold>Original reference</bold>")

    def test_wrapped_wos_categories_keep_internal_commas(self):
        tagged = (
            b"PT J\nTI A study\nPY 2021\nWC Computer Science,\n   Artificial Intelligence; Chemistry, Analytical;\n"
            b"   Acoustics, Computer Science, Information\n   Systems, Automation & Control Systems\n"
            b"   Robotics\nWC Economics\nER\nEF\n"
        )
        frame, _ = read_uploaded_file_detailed(upload(tagged, "wos.txt"))
        self.assertEqual(frame.at[0, "WC"], "Computer Science, Artificial Intelligence; Chemistry, Analytical; "
                         "Acoustics, Computer Science, Information Systems, Automation & Control Systems; "
                         "Robotics; Economics")

    def test_tagged_wos_recovery_keeps_authors_and_records_separate(self):
        data = (
            "FN Clarivate\nVR 1.0\nPT J\nAU Smith, J\n   Doe, A\nTI A study\nPY 2020\n"
            "PT J\nAU Wang, L\nTI A second study\nPY 2021\nER\nEF\n"
        ).encode("utf-8-sig")
        result = inspect_source_uploads([upload(data, "wos.txt")], "WoS")

        self.assertEqual(result["combined"]["TI"].tolist(), ["A study", "A second study"])
        self.assertEqual(result["combined"].loc[0, "AU"], "Smith, J; Doe, A")
        self.assertEqual(result["warnings"], ["'wos.txt': Tagged record 1 has no ER terminator; its boundary was recovered."])
        self.assertEqual(result["files"].loc[0, "Status"], "Ready with warning")
        self.assertEqual(clean_wos_authors("Smith, J"), "Smith, J")
        self.assertEqual(clean_wos_authors("DOE J, SMITH A"), "DOE J; SMITH A")

    def test_title_only_upload_and_unicode_title_matching(self):
        frame, _ = read_uploaded_file_detailed(upload(b"Title\nFirst\nSecond\n", "scopus.csv"))
        self.assertEqual(frame["Title"].tolist(), ["First", "Second"])
        self.assertEqual(normalize_title_key("Cafe\u0301."), normalize_title_key("Café"))
        self.assertNotEqual(normalize_title_key("日本の科学"), normalize_title_key("日本の技術"))
        self.assertNotEqual(normalize_title_key("का"), normalize_title_key("क"))

    def test_nested_doi_prefixes_and_missing_values_after_cleanup(self):
        self.assertEqual(normalize_doi("DOI: https://dx.doi.org/10.1000/A_B."), "10.1000/a_b")
        self.assertTrue(pd.isna(normalize_doi("doi: https://doi.org/N/A.")))
        self.assertTrue(pd.isna(normalize_doi("doi: NULL")))
