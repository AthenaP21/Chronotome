"""Kleinberg's two-state batched burst model (KDD 2002, §4)."""

from datetime import date
from numbers import Real

import numpy as np
import pandas as pd
from scipy.special import xlogy

from .discovery_terms import dated_years, entity_metadata, entity_reader, ranked_entities, report_ngram
from .network_periods import publication_year


_BURST_FIELDS = [
    "Term", "Burst start", "Burst end", "Strength", "Last observed year",
    "Papers in burst", "Baseline share (%)", "Burst share (%)", "Includes incomplete years",
]


def _burst_path(hits, totals, s, gamma):
    """Viterbi over annual binomial batches, charging only upward transitions.

    Compute log likelihood ratios relative to the quiet state. The binomial
    coefficients cancel. xlogy handles the boundary probability p1=1 exactly.
    """
    baseline = hits.sum(axis=1, keepdims=True) / totals.sum()
    high = baseline * s
    gains = xlogy(hits, s) + xlogy(totals - hits, (1 - high) / (1 - baseline))
    penalty = gamma * np.log(len(totals))
    quiet = np.zeros(len(hits))
    active = np.full(len(hits), -np.inf)
    rise = np.empty(hits.shape, dtype=bool)
    drop = np.empty_like(rise)
    for i, gain in enumerate(gains.T):
        rise[:, i] = quiet - penalty > active
        drop[:, i] = active > quiet
        quiet, active = np.maximum(quiet, active), np.maximum(active, quiet - penalty) + gain
    path = np.empty_like(rise)
    state = active > quiet
    for i in reversed(range(len(totals))):
        path[:, i] = state
        state = np.where(state, ~rise[:, i], drop[:, i])
    return path, gains


def run_radar(data: pd.DataFrame, *, entity="terms", ngram=None, min_documents=3,
              max_entities=2000, s=2.0, gamma=1.0, incomplete_years=None,
              include_incomplete=False) -> dict:
    """Find bursts in the share of papers containing each entity, once per paper.

    By default the current and future years are flagged and excluded. An explicit
    collection of incomplete years replaces this default. Ongoing means active at
    the last included year, not a forecast. Years without papers are not batches.
    For concepts, ngram caps phrase length (default 3); for terms it sets the
    exact number of words (default 1).
    """
    if not all(isinstance(v, Real) and np.isfinite(v) and not isinstance(v, bool) for v in (s, gamma)) \
            or s <= 1 or gamma <= 0:
        raise ValueError("The burst multiplier must exceed 1 and the transition penalty must be positive.")
    if not isinstance(include_incomplete, bool):
        raise ValueError("include_incomplete must be True or False.")
    dates = dated_years(data)
    years, totals = np.unique(dates[dates > 0], return_counts=True)
    if incomplete_years is None:
        flagged = years >= date.today().year
    else:
        if isinstance(incomplete_years, (str, bytes)) or not hasattr(incomplete_years, "__iter__"):
            raise ValueError("Provide a collection of incomplete publication years.")
        incomplete = [publication_year(v) for v in incomplete_years]
        if None in incomplete:
            raise ValueError("Incomplete years must be publication years.")
        flagged = np.isin(years, incomplete)
    included = ~flagged | include_incomplete
    fitted_years, fitted_totals = years[included], totals[included]
    if len(fitted_years) < 2:
        raise ValueError("Burst detection requires at least two publication years with papers after exclusions.")
    ngram = report_ngram(entity, ngram)
    fitted_positions = np.flatnonzero(np.isin(dates, fitted_years))
    read = entity_reader(data, entity, ngram, positions=fitted_positions, min_documents=min_documents)
    frequencies, eligible = ranked_entities(read, fitted_positions, min_documents, max_entities)
    if not frequencies:
        raise ValueError("No entries meet the minimum paper count in the included years.")
    if len(frequencies) * len(years) > 500_000:
        raise ValueError("More than 500,000 annual counts. Reduce the entity limit or raise the paper minimum.")
    index = {name: i for i, name in enumerate(frequencies)}
    by_year = {year: j for j, year in enumerate(years)}
    hits = np.zeros((len(index), len(years)), dtype=np.int64)
    for i in np.flatnonzero(dates):
        j = by_year[dates[i]]
        for name in read(i).intersection(index):
            hits[index[name], j] += 1

    # When p0*s > 1, Kleinberg's elevated state is undefined. Keep the
    # observed counts in the export, but never silently clamp that probability.
    baseline = np.array(list(frequencies.values())) / fitted_totals.sum()
    valid = baseline * s <= 1
    positions = np.flatnonzero(valid)
    path, gains = _burst_path(hits[valid][:, included], fitted_totals, s, gamma)
    states = np.zeros_like(hits, dtype=bool)
    states[np.ix_(valid, included)] = path
    terms = list(index)
    bursts = []
    for row, position in enumerate(positions):
        switches = np.flatnonzero(np.diff(path[row], prepend=False, append=False))
        for start, stop in switches.reshape(-1, 2):
            window = slice(start, stop)
            papers = int(hits[position, included][window].sum())
            last = int(fitted_years[stop - 1])
            bursts.append((
                terms[position], int(fitted_years[start]), "Ongoing" if stop == len(fitted_years) else str(last),
                float(gains[row, window].sum()), last, papers, 100 * baseline[position],
                100 * papers / fitted_totals[window].sum(), bool(flagged[included][window].any()),
            ))
    bursts = pd.DataFrame(bursts, columns=_BURST_FIELDS).sort_values(
        ["Strength", "Term", "Burst start"], ascending=[False, True, True], ignore_index=True,
    )
    annual = pd.DataFrame({
        "Term": np.repeat(np.array(terms, dtype=object), len(years)),
        "Year": np.tile(years, len(terms)), "Papers": hits.ravel(),
        "Total papers": np.tile(totals, len(terms)), "Share (%)": (100 * hits / totals).ravel(),
        "Incomplete": np.tile(flagged, len(terms)), "Included": np.tile(included, len(terms)),
        "Burst": pd.array(states.ravel(), dtype="boolean"),
    })
    annual.loc[~annual["Included"] | ~np.repeat(valid, len(years)), "Burst"] = pd.NA
    return {
        "bursts": bursts, "annual_counts": annual,
        "years": pd.DataFrame({"Year": years, "Total papers": totals, "Incomplete": flagged, "Included": included}),
        "metadata": {
            **entity_metadata(data, entity, ngram, read),
            "min_documents": min_documents, "max_entities": max_entities,
            "incomplete_years": years[flagged].tolist(), "include_incomplete": include_incomplete,
            "s": s, "gamma": gamma, "eligible": eligible, "retained": len(terms),
            "without_elevated_state": int((~valid).sum()), "undated_papers": int((dates == 0).sum()),
            "last_included_year": int(fitted_years[-1]),
        },
    }
