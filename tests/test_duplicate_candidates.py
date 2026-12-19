"""Exact, cross-source publication suggestions are evidence, not decisions."""

import random
import unittest
from itertools import combinations
from unittest.mock import patch

import pandas as pd

from chronotome_core.duplicate_candidates import find_duplicate_candidates


def _papers(*rows):
    return pd.DataFrame(rows, columns=["Chronotome_ID", "Databases", "Abstract"])


def _words(n):
    return " ".join(f"term{i}" for i in range(n))


class DuplicateCandidateTests(unittest.TestCase):
    def test_exact_threshold_and_minimum_distinct_casefolded_words(self):
        frame = _papers(
            ("s", ["Scopus"], _words(19) + " Straße"),
            ("w", ["Web of Science"], _words(19).upper() + " STRASSE! one two three four five"),
            ("low", ["Web of Science"], _words(19) + " Straße one two three four five six"),
            ("short", ["Web of Science"], _words(19) + " term1 " * 50),
            ("missing", ["Web of Science"], pd.NA),
            ("shared", ["Scopus", "Web of Science"], _words(19) + " Straße"),
        )
        self.assertEqual(find_duplicate_candidates(frame).values.tolist(), [["s", "w", 0.8]])

    def test_multiple_candidates_are_stable_across_input_orders(self):
        frame = _papers(
            ("a", ["Scopus"], _words(20)),
            ("b", ["Scopus"], _words(20)),
            ("c", ["Web of Science"], _words(21)),
            ("d", ["PubMed"], _words(20)),
        )
        result = find_duplicate_candidates(frame)
        self.assertEqual(result.values.tolist(), [
            ["d", "a", 1.0], ["d", "b", 1.0], ["a", "c", 20 / 21],
            ["b", "c", 20 / 21], ["d", "c", 20 / 21],
        ])
        pd.testing.assert_frame_equal(find_duplicate_candidates(frame.iloc[::-1]), result)
        self.assertTrue(find_duplicate_candidates(frame.iloc[:2]).empty)
        self.assertTrue(find_duplicate_candidates(frame.drop(columns="Abstract")).empty)
        with self.assertRaisesRegex(ValueError, "unique publication IDs"):
            find_duplicate_candidates(pd.concat([frame, frame]))

    def test_prefix_search_matches_exhaustive_pairwise_jaccard(self):
        rng = random.Random(42)
        records = [(str(i), [f"source{i % 3}"], " ".join(map(str, rng.sample(range(48), rng.randint(25, 48)))))
                   for i in range(60)]
        expected = {}
        for (u, a, one), (v, b, two) in combinations(records, 2):
            x, y = set(one.split()), set(two.split())
            overlap = len(x & y) / len(x | y)
            if a != b and overlap >= 0.8:
                expected[(u, v) if a < b else (v, u)] = overlap
        result = find_duplicate_candidates(_papers(*records))
        self.assertEqual(len(result), len(expected))
        self.assertEqual({(a, b): score for a, b, score in result.values}, expected)

    @patch("chronotome_core.duplicate_candidates._MAX_PAIRS", 1)
    def test_pair_limit_warns_instead_of_returning_partial_matches(self):
        frame = _papers(
            ("a", ["Scopus"], _words(20)),
            ("b", ["Scopus"], _words(20)),
            ("c", ["Web of Science"], _words(20)),
        )
        result = find_duplicate_candidates(frame)
        self.assertTrue(result.empty)
        self.assertIn("no manual merges", result.attrs["warning"])
