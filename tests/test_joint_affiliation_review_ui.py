"""Guided joint-affiliation credit changes require an explicit review action."""

import unittest

from streamlit.testing.v1 import AppTest


class JointAffiliationReviewUITests(unittest.TestCase):
    def test_apply_rerun_and_revoke_joint_affiliation_credits(self):
        app = AppTest.from_string("""
import pandas as pd
import streamlit as st
from chronotome_ui.entity_resolution import render_entity_resolution
if "ingestion_results" not in st.session_state:
    st.session_state["ingestion_results"] = {
        "processed_data": pd.DataFrame({
            "Title": ["Joint affiliation"],
            "Affiliations": ["CALTECH, NASA, Jet Prop Lab, Pasadena, CA USA"],
        }),
    }
render_entity_resolution()
""")
        app.run()
        app.button(key="run-entity-resolution").click().run()
        self.assertFalse(app.exception)
        current = app.session_state["entity_resolution_results"]
        article = current["article_summary"]
        caltech = "California Institute of Technology"
        nasa = "National Aeronautics and Space Administration (NASA)"
        address = "CALTECH, NASA, Jet Prop Lab, Pasadena, CA USA"
        self.assertEqual(article["Institutions_Extracted"].iat[0], [caltech])

        previous_session_result = dict(current)
        previous_session_result.pop("joint_affiliation_credits")
        app.session_state["entity_resolution_results"] = previous_session_result
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Rerun entity resolution to review joint institutions" in msg.value for msg in app.info))
        app.button(key="run-entity-resolution").click().run()
        self.assertFalse(app.exception)

        app.selectbox(key="entity-joint-address").select(address).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.button(key="entity-joint-apply").proto.disabled)
        next(widget for widget in app.multiselect if widget.label == "Additional institutions to credit").select(nasa).run()
        self.assertEqual(
            app.session_state["entity_resolution_results"]["article_summary"]["Institutions_Extracted"].iat[0],
            [caltech],
        )

        app.session_state["corpus_bibliometrics_results"] = {"data": article}
        app.button(key="entity-joint-apply").click().run()
        self.assertFalse(app.exception)
        self.assertNotIn("corpus_bibliometrics_results", app.session_state)
        current = app.session_state["entity_resolution_results"]
        article = current["article_summary"]
        self.assertEqual(current["joint_affiliation_credits"], {address: [nasa]})
        self.assertEqual(article["Institutions_Extracted"].iat[0], [caltech, nasa])
        self.assertEqual(article["Institutions_Network_Eligible"].iat[0], [caltech])

        app.button(key="run-entity-resolution").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["entity_resolution_results"]["joint_affiliation_credits"], {address: [nasa]})

        app.radio(key="entity_alias_source").set_value("Upload an updated institutions.json").run()
        self.assertTrue(app.button(key="run-entity-resolution").proto.disabled)
        app.selectbox(key="entity-joint-address").select(address).run()
        app.session_state["corpus_bibliometrics_results"] = {"data": article}
        app.button(key="entity-joint-revoke").click().run()
        self.assertFalse(app.exception)
        self.assertNotIn("corpus_bibliometrics_results", app.session_state)
        current = app.session_state["entity_resolution_results"]
        self.assertEqual(current["joint_affiliation_credits"], {})
        self.assertEqual(current["article_summary"]["Institutions_Extracted"].iat[0], [caltech])


if __name__ == "__main__":
    unittest.main()
