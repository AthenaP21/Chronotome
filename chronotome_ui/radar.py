"""Publication-normalized burst timeline."""

from datetime import date

import streamlit as st

from chronotome_core.discovery_figures import burst_timeline
from chronotome_core.discovery_terms import dated_years
from chronotome_core.export import figure_svg, release_figures
from chronotome_core.radar import run_radar
from chronotome_ui.discovery_controls import discovery_units, report_zip
from chronotome_ui.figure_preview import render_svg


def render_radar(data, *, key):
    """Run only on request, keeping the latest result for these inputs."""
    if "Publication Year" not in data:
        st.info("Burst detection requires publication years.")
        return
    years = sorted(set(map(int, dated_years(data))) - {0})
    if len(years) < 2:
        st.info("Burst detection requires at least two publication years.")
        return
    entity, ngram = discovery_units(data, key)
    if entity is None:
        return
    left, right = st.columns(2)
    minimum = left.number_input("Minimum papers", 1, value=3, key=key + "-min")
    limit = right.number_input("Maximum entries to test", 1, 5000, 2000, key=key + "-limit",
                               help="Entries are ranked by the number of papers in the included years.")
    incomplete = st.multiselect("Incomplete publication years", years,
                                default=[y for y in years if y >= date.today().year], key=key + "-years")
    include = bool(incomplete) and st.checkbox("Include incomplete years in burst detection", key=key + "-include")
    with st.expander("Burst detection settings"):
        st.caption("Kleinberg’s two-state model compares each entry’s share of papers in a year with its "
                   "share across all included years. Each paper counts once per entry. Strength is the "
                   "log-likelihood gain during a burst, not a significance test.")
        left, right = st.columns(2)
        s = left.number_input("Burst multiplier", 1.05, 10.0, 2.0, step=.05, key=key + "-s")
        gamma = right.number_input("Transition penalty", .05, 10.0, 1.0, step=.05, key=key + "-gamma")
    options = dict(entity=entity, ngram=ngram, min_documents=minimum, max_entities=limit,
                   s=s, gamma=gamma, incomplete_years=incomplete, include_incomplete=include)
    slot = key + "-result"
    if st.button("Detect research bursts", type="primary", key=key + "-run"):
        st.session_state.pop(slot, None)
        try:
            with st.spinner("Comparing annual publication shares…"):
                result = run_radar(data, **options)
                figure = burst_timeline(result)
                try:
                    svg = figure_svg(figure) if figure is not None else None
                finally:
                    if figure is not None:
                        release_figures([figure])
                archive = report_zip(result, "burst_timeline", svg)
                # The full annual table is available in the archive only.
                del result["annual_counts"]
                st.session_state[slot] = options, result, svg, archive
        except ValueError as exc:
            st.warning(str(exc))
    current = st.session_state.get(slot)
    if current is None or current[0] != options:
        return
    _, result, svg, archive = current
    meta = result["metadata"]
    st.caption(f"{meta['retained']:,} of {meta['eligible']:,} eligible entries retained. "
               f"{meta['undated_papers']:,} undated papers omitted. "
               f"Ongoing means active in {meta['last_included_year']}, the last included year.")
    if meta["without_elevated_state"]:
        st.caption(f"{meta['without_elevated_state']:,} entries were too common for this multiplier: "
                   "their elevated share would exceed 100%. Lower the multiplier to test them.")
    if svg:
        render_svg(svg)
        if result["bursts"]["Term"].nunique() > 20:
            st.caption("The timeline shows the 20 entries with the strongest bursts.")
        st.dataframe(result["bursts"], width="stretch", hide_index=True)
    else:
        st.info("No bursts detected with these settings.")
    with st.expander("Annual publication totals"):
        st.dataframe(result["years"], width="stretch", hide_index=True)
    st.download_button("Download radar results (ZIP)", archive, "research_radar.zip", "application/zip",
                       key=key + "-download")
