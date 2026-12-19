import io
import json
import unittest
import zipfile

import pandas as pd

from chronotome_core.affiliation_address_review import review_combined_address
from chronotome_core.runner import run_chronotome, run_entity_resolution
from chronotome_core.workflow_plan import WORKFLOW_DEFAULTS


_MBZUAI = "Mohamed bin Zayed University of Artificial Intelligence"
_ZAGREB = "University of Zagreb"
_FUSED = "MBZUAI Institut Teknologi Bandung, University of Zagreb, Faculty of Electrical Engineering and Computing, Croatia"
_COMMA = "Univ Zagreb, Fac Elect Engn & Comp, MBZUAI, Inst Teknol Bandung, Zagreb, Croatia"


class AffiliationAddressReviewTests(unittest.TestCase):
    def test_combined_evidence_is_per_paper_and_preserves_original_author_links(self):
        source = "[Roe; Doe] " + _COMMA
        data = pd.DataFrame({
            "Chronotome_ID": ["CT-a", "CT-b"], "Title": ["Paper A", "Paper B"],
            "Author Full Names": ["Roe, A.; Doe, B.", ""], "Authors": ["R A; D B", "Lee C"],
            "Affiliations": [source, _COMMA], "DOI": ["10.1/a", "10.1/b"],
        })
        result = run_entity_resolution(data, include_archive=False)
        review = result["audit"]["combined_affiliation_review"]
        self.assertEqual(review["Original affiliations"].tolist(), [source, _COMMA])
        self.assertEqual(review["Authors"].tolist(), ["Roe, A.; Doe, B.", "Lee C"])
        self.assertEqual(review["Selected institution"].tolist(), [_ZAGREB, _ZAGREB])
        self.assertEqual(review["Chronotome_ID"].tolist(), ["CT-a", "CT-b"])
        self.assertEqual(review["DOI"].tolist(), ["10.1/a", "10.1/b"])
        self.assertEqual(result["article_summary"]["Institutions_Network_Eligible"].tolist(), [[_ZAGREB]] * 2)

    def test_conflicting_acronyms_do_not_offer_an_unrelated_institution(self):
        data = pd.DataFrame({"Affiliations": [
            "Adam Mickiewicz Univ, UAM, Poznan, Poland",
            "Aix Marseille Univ, Inst Movement Sci, CNRS, ISM, Marseille, France",
        ]})
        result = run_entity_resolution(data, include_archive=False)
        names = result["audit"]["multiple_named_institutions"]["Known canonical candidates"]
        self.assertFalse(names.str.contains("Madrid|Statistical Mathematics").any())
        self.assertEqual(len(result["audit"]["combined_affiliation_review"]), 1)

    def test_flag_requires_meaningful_combined_address_evidence(self):
        names = {"MBZUAI": _MBZUAI, _ZAGREB: _ZAGREB, "Caltech": "Caltech"}
        self.assertIsNotNone(review_combined_address(
            _FUSED.split(", "), {_ZAGREB}, alias_name=names.get,
        ))
        self.assertIsNotNone(review_combined_address(
            _COMMA.split(", "), {_ZAGREB, _MBZUAI}, alias_name=names.get,
        ))
        self.assertIsNotNone(review_combined_address(
            ["Caltech", "University of Zagreb", "MBZUAI", "Croatia"],
            {_ZAGREB, _MBZUAI, "Caltech"}, alias_name=names.get,
        ))
        for parts, candidates in (
            (["Department of Physics", _ZAGREB, "Croatia"], {_ZAGREB}),
            (["Caltech", "MBZUAI", "United States"], {"Caltech", _MBZUAI}),
            (["INVENTED Institute of Physics", _ZAGREB, "Croatia"], {_ZAGREB}),
            (["MBZUAI Institut Teknologi Bandung", "Croatia"], {_MBZUAI}),
        ):
            with self.subTest(parts=parts):
                self.assertIsNone(review_combined_address(parts, candidates, alias_name=names.get))

    def test_csv_and_archive_expose_review_without_creating_credit(self):
        affiliations = pd.DataFrame({
            "Chronotome_ID": ["CT-a", "CT-b", "CT-c"],
            "Title": ["Fused names", "Comma-separated names", "One institution"],
            "Affiliations": [_FUSED, _COMMA, "Department of Physics, University of Zagreb, Croatia"],
        })
        alias_file = io.BytesIO(json.dumps({
            _MBZUAI: ["MBZUAI"],
            _ZAGREB: ["Univ Zagreb"],
        }).encode("utf-8"))
        result = run_entity_resolution(affiliations, alias_json_file=alias_file)

        review = result["audit"]["combined_affiliation_review"]
        self.assertEqual(review["Article_Index"].tolist(), [0, 1])
        self.assertEqual(review["Affiliations_Cleaned"].tolist(), [_FUSED, _COMMA])
        self.assertEqual(review["Possible combined fragment"].tolist(), [
            "MBZUAI Institut Teknologi Bandung", "Inst Teknol Bandung",
        ])
        self.assertTrue(review["Recognized institution names"].str.contains(_MBZUAI, regex=False).all())
        self.assertEqual(result["affiliations"]["Affiliation_Review_Required"].tolist(), [True, True, False])
        self.assertEqual(result["affiliations"]["Chronotome_ID"].tolist(), ["CT-a", "CT-b", "CT-c"])
        papers = result["article_summary"]
        self.assertEqual(papers["Institutions_Extracted"].tolist(), [[_ZAGREB]] * 3)
        self.assertEqual(papers["Institutions_Network_Eligible"].tolist(), [[_ZAGREB]] * 3)
        self.assertEqual(
            result["audit"]["multiple_named_institutions"]["Affiliations_Cleaned"].tolist(),
            [_COMMA],
        )

        reports = result["exports"]
        csv_name = "combined_affiliation_review.csv"
        self.assertIn(csv_name, reports)
        with zipfile.ZipFile(io.BytesIO(reports["chronotome_entity_resolution_outputs.zip"])) as archive:
            self.assertEqual(archive.read(csv_name), reports[csv_name])

    def test_guided_stage_and_background_use_the_same_combined_address_report(self):
        data = pd.DataFrame({"Affiliations": [_FUSED, _COMMA]})
        guided = run_entity_resolution(data, include_archive=False)
        preparation_only = {
            key: False if isinstance(default, bool) else ()
            for key, default in WORKFLOW_DEFAULTS.items() if isinstance(default, (bool, tuple))
        }
        workflow = run_chronotome(
            ingestion_result={"processed_data": data},
            config=preparation_only,
        )
        with zipfile.ZipFile(io.BytesIO(workflow["exports"]["chronotome_complete_background_workflow.zip"])) as archive:
            for name in ("combined_affiliation_review.csv", "exploded_affiliations_list.csv"):
                self.assertEqual(archive.read(f"02_entity_resolution/{name}"), guided["exports"][name])
