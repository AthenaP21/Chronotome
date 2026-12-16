"""Institution credits and independently supported network links are separate."""

import unittest
from unittest.mock import patch

import networkx as nx
import pandas as pd

from chronotome_core.cleaning_review import CleaningDecision, apply_cleaning_decisions
from chronotome_core.entity_resolution import resolve_entities
from chronotome_core.institutional_bibliometrics import institutional_analysis


_CREDITED = "Institutions_Extracted"
_ELIGIBLE = "Institutions_Network_Eligible"


def _analyse(articles, **options):
    # Graph and ranking logic do not depend on publication figure rendering.
    with (
        patch("chronotome_core.institutional_bibliometrics._top_institutions_figure"),
        patch(
            "chronotome_core.institutional_bibliometrics._network_figure",
            return_value=(None, nx.Graph()),
        ),
    ):
        return institutional_analysis(articles, **options)


def _ranking(result):
    return result["tables"]["institution_ranking"].set_index("Institution")["Number_of_Publications"].to_dict()


class JointAffiliationNetworkTests(unittest.TestCase):
    def test_csic_and_inta_in_one_address_need_review_not_a_network_link(self):
        joint = "CSIC, Ctr Astrobiol, INTA, Carretera Ajalvir Km 4, Madrid 28850, Spain"
        inta = "National Institute for Aerospace Technology (INTA)"
        articles = pd.DataFrame({"Affiliations": [joint]})
        parsed = resolve_entities(articles)
        self.assertEqual(parsed["article_summary"]["Institutions_Extracted"].iat[0], ["CSIC"])
        self.assertEqual(
            parsed["audit"]["multiple_named_institutions"]["Additional institutions eligible for review"].iat[0],
            [inta],
        )
        approved = resolve_entities(articles, joint_affiliation_credits={joint: [inta]})
        self.assertEqual(approved["article_summary"]["Institutions_Network_Eligible"].iat[0], ["CSIC"])
        analysis = _analyse(approved["article_summary"])
        self.assertEqual(_ranking(analysis), {"CSIC": 1, inta: 1})
        self.assertFalse(analysis["full_graph"].has_edge("CSIC", inta))

    def test_penn_state_units_at_university_park_do_not_create_false_links(self):
        penn_state = "Pennsylvania State University"
        penn = "University of Pennsylvania"
        cornell = "Cornell University"
        result = resolve_entities(pd.DataFrame({
            "Affiliations": [
                "Penn State Univ, University Pk, PA 16802 USA; "
                "Penn State Astrobiol Res Ctr, University Pk, PA 16802 USA",
                "Penn State Univ, University Pk, PA 16802 USA; "
                "Ctr Exoplanets & Habitable Worlds, University Pk, PA 16802 USA; Cornell University, USA",
                "University of Pennsylvania, Philadelphia, PA, USA; Cornell University, USA",
            ],
        }))
        analysis = _analyse(result["article_summary"])
        self.assertEqual(_ranking(analysis), {penn_state: 2, penn: 1, cornell: 2})
        graph = analysis["full_graph"]
        self.assertFalse(graph.has_edge(penn_state, penn))
        self.assertEqual(graph[penn_state][cornell]["weight"], 1)
        self.assertEqual(graph[penn][cornell]["weight"], 1)

    def test_credit_only_additional_names_never_add_edges_or_trip_consortium_cap(self):
        articles = pd.DataFrame({
            _CREDITED: [
                ["Caltech", "NASA", "NASA"],
                ["Caltech", "NASA", "Reviewed Institute"],
            ],
            _ELIGIBLE: [["Caltech"], ["Caltech", "NASA"]],
            "Countries_Extracted": [["United States"], ["United States"]],
        })
        result = _analyse(articles, max_institutions_per_paper=2)
        self.assertEqual(_ranking(result), {"Caltech": 2, "NASA": 2, "Reviewed Institute": 1})
        graph = result["full_graph"]
        self.assertEqual(set(graph.nodes), {"Caltech", "NASA"})
        self.assertEqual(graph["Caltech"]["NASA"]["weight"], 1)
        self.assertEqual(result["metadata"]["excluded_large_papers"], 0)

    def test_explicit_network_provenance_ignores_stale_names_and_missing_cells(self):
        articles = pd.DataFrame({
            _CREDITED: [["Caltech", "NASA"], ["Caltech", "NASA"]],
            _ELIGIBLE: ["['Caltech ', 'Stale institution']", pd.NA],
        })
        result = _analyse(articles)
        self.assertEqual(result["data"][_ELIGIBLE].tolist(), [["Caltech"], []])
        self.assertEqual(_ranking(result), {"Caltech": 2, "NASA": 2})
        self.assertEqual(result["full_graph"].number_of_edges(), 0)

    def test_ordinary_rename_keeps_publication_credit_and_network_evidence_in_sync(self):
        resolved = {
            "article_summary": pd.DataFrame({
                _CREDITED: [["Caltech", "NASA"], ["NASA", "Orion Research"]],
                _ELIGIBLE: [["Caltech"], ["NASA", "Orion Research"]],
            }),
            "affiliations": pd.DataFrame({
                "Institution_Extracted": ["Caltech", "NASA", "Orion Research"],
                "Institutions_Credited": [["Caltech", "NASA"], ["NASA"], ["Orion Research"]],
            }),
            "audit": {"summary": pd.DataFrame({
                "Entity-resolution measure": ["Unique standardized institutions"],
                "Value": [3],
            })},
        }
        renamed = apply_cleaning_decisions(
            resolved, [CleaningDecision("Institution", "NASA", "Space Agency")],
        )
        self.assertEqual(renamed["article_summary"][_CREDITED].tolist(), [
            ["Caltech", "Space Agency"], ["Space Agency", "Orion Research"],
        ])
        self.assertEqual(renamed["article_summary"][_ELIGIBLE].tolist(), [
            ["Caltech"], ["Space Agency", "Orion Research"],
        ])
        self.assertEqual(renamed["affiliations"]["Institutions_Credited"].tolist(), [
            ["Caltech", "Space Agency"], ["Space Agency"], ["Orion Research"],
        ])
        self.assertEqual(renamed["affiliations"]["Institution_Extracted"].iat[1], "Space Agency")
        self.assertEqual(resolved["article_summary"][_ELIGIBLE].iat[1], ["NASA", "Orion Research"])
        result = _analyse(renamed["article_summary"])
        self.assertEqual(_ranking(result)["Space Agency"], 2)
        self.assertEqual(set(result["full_graph"].nodes), {"Space Agency", "Orion Research"})

        merged = apply_cleaning_decisions(
            renamed, [CleaningDecision("Institution", "Caltech", "Space Agency")],
        )
        self.assertEqual(merged["article_summary"][_CREDITED].iat[0], ["Space Agency"])
        self.assertEqual(merged["affiliations"]["Institutions_Credited"].iat[0], ["Space Agency"])
        frequencies = merged["audit"]["institution_frequencies"].set_index("Institution")["Affiliations"]
        self.assertEqual(frequencies.to_dict(), {"Space Agency": 2, "Orion Research": 1})
        self.assertEqual(merged["audit"]["summary"]["Value"].iat[0], 2)


if __name__ == "__main__":
    unittest.main()
