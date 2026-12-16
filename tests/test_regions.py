"""Reproducibility checks for regional country presets and display names."""

import unittest

import pandas as pd

from chronotome_core.regions import COUNTRY_OPTIONS, REGION_PRESETS, canonicalize_region_country


def _members(preset: str) -> set[str]:
    return set(REGION_PRESETS[preset].countries)


class RegionalCatalogTests(unittest.TestCase):
    def test_membership_sets_match_the_documented_rosters(self):
        for name, expected_size in {
            "EU-27": 27, "OECD": 38, "UN member states": 193, "NATO": 32, "G7": 7,
        }.items():
            with self.subTest(preset=name):
                self.assertEqual(len(_members(name)), expected_size)

        self.assertIn("Czechia", _members("EU-27"))
        self.assertNotIn("United Kingdom", _members("EU-27"))
        self.assertIn("Costa Rica", _members("OECD"))
        self.assertIn("South Korea", _members("OECD"))
        self.assertNotIn("Brazil", _members("OECD"))
        self.assertTrue({"Finland", "Sweden", "Republic of Türkiye"} <= _members("NATO"))
        self.assertNotIn("Austria", _members("NATO"))

        un = _members("UN member states")
        self.assertTrue({"China", "South Sudan", "United States"} <= un)
        self.assertTrue({"Taiwan", "Vatican", "Hong Kong", canonicalize_region_country("PSE")}.isdisjoint(un))

    def test_geographic_definitions_and_distinct_taiwan(self):
        self.assertTrue({"Taiwan", "China", "Japan", "India"} <= _members("Asia"))
        self.assertTrue({"Taiwan", "Australia", "India", "New Zealand"} <= _members("Asia-Pacific (APAC)"))
        self.assertNotIn(canonicalize_region_country("IRN"), _members("Asia-Pacific (APAC)"))
        self.assertTrue({"Germany", "South Africa", "Saudi Arabia", canonicalize_region_country("IRN")} <= _members("EMEA"))
        self.assertTrue({"United States", "Taiwan", "Japan", "Australia"}.isdisjoint(_members("EMEA")))
        self.assertTrue({"Northern America", "Latin America and the Caribbean"} <= REGION_PRESETS.keys())
        self.assertEqual(_members("Americas"), _members("Northern America") | _members("Latin America and the Caribbean"))

    def test_labels_match_cleaned_data_and_all_presets_are_available_for_custom_scopes(self):
        for variant, canonical in {
            "TWN": "Taiwan", "Taiwan, Province of China": "Taiwan", "China": "China",
            "Russian Federation": "Russia", "RUS": "Russia", "BRN": "Brunei",
            "VAT": "Vatican", "Turkey": "Republic of Türkiye", "KOR": "South Korea",
        }.items():
            self.assertEqual(canonicalize_region_country(variant), canonical)
        self.assertIsNone(canonicalize_region_country(pd.NA))
        self.assertIn("Taiwan", COUNTRY_OPTIONS)
        self.assertEqual(COUNTRY_OPTIONS, tuple(sorted(set(COUNTRY_OPTIONS), key=str.casefold)))
        for preset in REGION_PRESETS.values():
            self.assertTrue(set(preset.countries) <= set(COUNTRY_OPTIONS))
            self.assertTrue(preset.source_url.startswith("https://"))
            self.assertTrue(preset.description)


if __name__ == "__main__":
    unittest.main()
