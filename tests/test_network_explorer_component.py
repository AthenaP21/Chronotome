import unittest
from unittest.mock import patch

from chronotome_ui import network_explorer_component as component


class NetworkExplorerComponentTests(unittest.TestCase):
    def setUp(self):
        self.edges = [dict(id="weak-0", group="ct-edges-weak", index=0,
                           u="Institution <A>", v="B & C", count=6, a=0, b=2,
                           private_raw_addresses=["not part of the map payload"])]

    def test_selected_value_is_scoped_to_current_map_and_visible_period(self):
        with patch.object(component, "_component", return_value="weak-0") as render:
            self.assertEqual(component.render_network_explorer(b"<svg/>", self.edges,
                             view="change", totals=(10, 8), key="demo"), "weak-0")
            args = render.call_args.kwargs
            self.assertNotIn("private_raw_addresses", args["edges"][0])
            self.assertEqual(args["edges"][0]["u"], "Institution <A>")
            self.assertEqual(args["totals"], [10, 8])
            self.assertIsNone(component.render_network_explorer(b"<svg/>", self.edges,
                              view="a", selected="weak-0", key="demo"))
            self.assertIsNone(render.call_args.kwargs["selected"])
            render.return_value = "outside-the-current-graph"
            self.assertIsNone(component.render_network_explorer(b"<svg/>", self.edges, key="demo"))

    def test_rejects_invalid_mode(self):
        with self.assertRaises(ValueError):
            component.render_network_explorer(b"<svg/>", self.edges, key="demo", view="wrong")

    def test_highlights_cannot_pin_a_hidden_link(self):
        with patch.object(component, "_component", return_value="weak-0") as render:
            self.assertIsNone(component.render_network_explorer(
                b"<svg/>", self.edges, view="highlights", selected="weak-0", key="demo"))
            self.assertIsNone(render.call_args.kwargs["selected"])
            self.edges[0].update(rank=1, ui=0, vi=2)
            self.assertEqual(component.render_network_explorer(
                b"<svg/>", self.edges, view="highlights", key="demo"), "weak-0")
            self.assertEqual(render.call_args.kwargs["edges"][0]["vi"], 2)
