"""Review publication credit for names that share one source affiliation."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import pandas as pd
import streamlit as st


_ADDRESS_LIMIT = 100
_ELIGIBLE = "Additional institutions eligible for review"
_CREDITED = "Additional institutions credited"


def render_joint_affiliation_review(
    audit: pd.DataFrame, credits: Mapping[str, Sequence[str]], combined_review: pd.DataFrame,
) -> dict[str, Sequence[str]] | None:
    """Return an updated review only when a researcher applies or removes credit."""
    with st.expander("Review joint affiliations (optional)"):
        st.caption(
            "Confirm only institutions that are genuine author affiliations. A host, lab parent, "
            "or funder mentioned in the same address is not necessarily a separate affiliation. "
            "Approved names receive publication credit without creating collaboration links from that address."
        )
        rows = audit.loc[audit[_ELIGIBLE].map(bool)]
        if rows.empty:
            st.info("No additional institution names are available for review.")
            return None

        if credits:
            st.caption(f"{len(credits):,} distinct addresses currently have approved additions.")
        query = st.text_input(
            "Find a joint affiliation", key="entity-joint-query",
            placeholder="Search the address or a recognized institution",
        ).strip()
        if query:
            hit = rows["Affiliations_Cleaned"].str.contains(query, case=False, regex=False)
            hit |= rows["Known canonical candidates"].str.contains(query, case=False, regex=False)
            rows = rows.loc[hit]
        if rows.empty:
            st.info("No joint affiliations match your search.")
            return None
        if len(rows) > _ADDRESS_LIMIT:
            st.caption(f"Showing the first {_ADDRESS_LIMIT:,} of {len(rows):,} matches. Search to narrow the list.")

        available = rows.head(_ADDRESS_LIMIT).set_index("Affiliations_Cleaned")
        address = st.selectbox(
            "Choose an affiliation to review",
            available.index.tolist(),
            index=None,
            placeholder="Select an address",
            key="entity-joint-address",
        )
        if address is None or address not in available.index:
            return None
        row = available.loc[address]
        st.text(address)
        st.caption(
            f"Parser selected: {row['Selected institution'] or 'Unresolved'}. "
            f"Applying a decision here covers {row['Occurrences']:,} occurrences of this exact cleaned address."
        )
        evidence = combined_review.loc[combined_review["Affiliations_Cleaned"].eq(address)]
        if not evidence.empty:
            st.markdown("**Check the author affiliations on these papers**")
            st.caption("Credit a name only if it applies to every occurrence below. "
                       "Leave uncertain names unselected.")
            st.dataframe(evidence[["Title", "Authors", "Publication Year", "DOI", "Original affiliations"]],
                         hide_index=True, width="stretch")
        approved = tuple(row[_CREDITED])
        context = hashlib.sha256(address.encode()).hexdigest()[:20]
        names_key = f"entity-joint-names-{context}"
        committed = (address, approved)
        if st.session_state.get("entity_joint_committed_names") != committed or names_key not in st.session_state:
            st.session_state[names_key] = list(approved)
            st.session_state["entity_joint_committed_names"] = committed
        names = st.multiselect(
            "Additional institutions to credit",
            row[_ELIGIBLE],
            key=names_key,
        )
        apply, revoke = st.columns(2)
        apply_clicked = apply.button(
            "Apply publication credits", key="entity-joint-apply", type="primary",
            disabled=set(names) == set(approved),
            help="Deselect an institution to remove its extra credit, then apply.",
        )
        revoke_clicked = revoke.button(
            "Revoke credits for this address", key="entity-joint-revoke", disabled=not approved,
        )
        if apply_clicked or revoke_clicked:
            updated = dict(credits)
            if apply_clicked and names:
                updated[address] = tuple(names)
            else:
                updated.pop(address, None)
            return updated
    return None
