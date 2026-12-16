"""Display rules for the Time Machine's largest collaboration shifts."""

import unittest

from chronotome_core.network_periods import rank_link_changes


def edge(key, a, b, pair=None, ids=None):
    u, v = pair or ("A", key)
    source, target = ids or (u, v)
    return dict(id=key, u=u, v=v, source=source, target=target, a=a, b=b)


class NetworkChangeHighlightsTests(unittest.TestCase):
    def test_dense_network_returns_only_five_largest_in_either_direction(self):
        edges = [edge(str(i), 0, i) if i % 2 else edge(str(i), i, 0) for i in range(1, 71)]
        self.assertEqual(rank_link_changes(edges, 100, 100), ["70", "69", "68", "67", "66"])

    def test_unequal_periods_use_shares_not_raw_growth(self):
        edges = [edge("down", 4, 10), edge("up", 0, 20), edge("unchanged", 2, 20)]
        self.assertEqual(rank_link_changes(edges, 20, 200), ["down", "up"])

    def test_exact_threshold_and_minimum_support(self):
        self.assertEqual(rank_link_changes([edge("exact", 12, 14)], 200, 200), ["exact"])
        self.assertEqual(rank_link_changes([edge("under", 12, 14)], 201, 201), [])
        self.assertEqual(rank_link_changes([edge("one-off", 0, 1), edge("two", 0, 2)], 20, 20), [])
        self.assertEqual(rank_link_changes([edge("three", 0, 3)], 20, 20), ["three"])

    def test_no_comparable_period_or_no_change(self):
        self.assertEqual(rank_link_changes([], 10, 20), [])
        self.assertEqual(rank_link_changes([edge("stable", 10, 20)], 10, 20), [])
        for totals in [(0, 0), (0, 13), (13, 0)]:
            self.assertEqual(rank_link_changes([edge("unknown", 0, 0)], *totals), [])

    def test_ties_order_by_support_then_names_then_ids_not_svg_order(self):
        edges = [
            edge("weak-0", 2, 7, ("Z", "A"), ("I5", "I1")),
            edge("strong-0", 7, 2, ("D", "A"), ("I4", "I1")),
            edge("weak-1", 2, 7, ("A", "D"), ("I1", "I3")),
            edge("strong-1", 3, 8, ("Z", "Y"), ("I5", "I6")),
        ]
        expected = ["strong-1", "weak-1", "strong-0", "weak-0"]
        self.assertEqual(rank_link_changes(edges, 100, 100), expected)
        self.assertEqual(rank_link_changes(reversed(edges), 100, 100), expected)
