"""Compare co-word communities between disjoint periods without refitting topic models."""

from collections import Counter
from numbers import Integral, Real

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.spatial.distance import jensenshannon

from .discovery_terms import (
    VOCABULARY_ENTITIES, dated_years, entity_metadata, entity_reader, ranked_entities, report_ngram,
)
from .network_periods import check_period


SIMILARITIES = {
    "weighted_jaccard": "Weighted Jaccard",
    "cosine": "Cosine",
    "jensen_shannon": "1 − Jensen–Shannon divergence",
}
MATCHING_PRESETS = {"standard": (0.25, 0.15), "exploratory": (0.10, 0.08)}
MATCHING_MODES = (*MATCHING_PRESETS, "custom")
_SMALL_PERIOD_PAPERS = 10
_LINK_COLUMNS = [
    "Transition", "From", "To", "Primary", "Relationship", "Similarity", "Weighted Jaccard",
    "Cosine", "Jensen–Shannon divergence", "Shared terms", "Terms",
]


def resolve_matching(matching_mode=None, primary_threshold=None, secondary_threshold=None):
    """Resolve the same primary and secondary cutoffs for every entry point."""
    supplied = (primary_threshold, secondary_threshold)
    if matching_mode is None:
        if all(value is None for value in supplied):
            matching_mode = "standard"
        else:
            # Direct API overrides may specify just one of the two cutoffs.
            matching_mode = "custom"
            supplied = tuple(default if value is None else value
                             for value, default in zip(supplied, MATCHING_PRESETS["standard"]))
    if not isinstance(matching_mode, str) or matching_mode not in MATCHING_MODES:
        raise ValueError("Choose standard, exploratory or custom matching.")
    if matching_mode in MATCHING_PRESETS:
        if any(value is not None for value in supplied):
            raise ValueError("Choose custom matching to set thresholds.")
        return matching_mode, *MATCHING_PRESETS[matching_mode]
    primary, secondary = supplied
    if (not all(isinstance(t, Real) and not isinstance(t, bool) for t in supplied)
            or not 0 < secondary <= primary <= 1):
        raise ValueError("Set both thresholds: 0 < secondary threshold ≤ primary threshold ≤ 1.")
    return matching_mode, float(primary), float(secondary)


def _communities(read, positions, frequencies):
    """Binary co-presence, blocked by paper to avoid a whole-corpus matrix."""
    names = list(frequencies)
    if len(names) < 2:
        return []
    index = {name: j for j, name in enumerate(names)}
    pairs = np.zeros((len(names), len(names)), dtype=np.int64)
    for offset in range(0, len(positions), 1024):
        indices, starts = [], [0]
        for i in positions[offset:offset + 1024]:
            indices.extend(index[t] for t in read(i).intersection(index))
            starts.append(len(indices))
        matrix = csr_matrix((np.ones(len(indices), dtype=np.int64), indices, starts),
                            shape=(len(starts) - 1, len(names)))
        pairs += (matrix.T @ matrix).toarray()
    graph = nx.Graph()
    for i, j in zip(*np.nonzero(np.triu(pairs, k=1))):
        strength = pairs[i, j] / (frequencies[names[i]] * frequencies[names[j]])
        graph.add_edge(int(i), int(j), weight=float(strength))
    if not graph:
        return []
    partition = nx.community.louvain_communities(graph, weight="weight", seed=42)
    return sorted((tuple(names[i] for i in sorted(group)) for group in partition), key=lambda g: (-len(g), g))


def _compare(left, right, method, primary_threshold, secondary_threshold):
    """Evaluate every overlapping pair, including those rejected by the assignment."""
    if not left or not right:
        return
    scores = np.zeros((len(left), len(right)))
    candidates = {}
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            shared = a.keys() & b.keys()
            if not shared:
                continue
            terms = sorted(a.keys() | b.keys())
            p = np.array([a.get(t, 0) for t in terms], dtype=float)
            q = np.array([b.get(t, 0) for t in terms], dtype=float)
            p /= p.sum()
            q /= q.sum()
            jac = np.minimum(p, q).sum() / np.maximum(p, q).sum()
            cos = np.clip(p @ q / (np.linalg.norm(p) * np.linalg.norm(q)), 0, 1)
            # SciPy's distance is the square root of the base-2 divergence.
            js = np.clip(jensenshannon(p, q, base=2) ** 2, 0, 1)
            score = {"weighted_jaccard": jac, "cosine": cos, "jensen_shannon": 1 - js}[method]
            candidates[i, j] = (score, jac, cos, js, tuple(sorted(shared)))
            if score >= primary_threshold:
                scores[i, j] = score
    assignments = zip(*linear_sum_assignment(scores, maximize=True))
    primary = {(i, j) for i, j in assignments if scores[i, j] > 0}
    sources, targets = {i for i, _ in primary}, {j for _, j in primary}
    for (i, j), metrics in candidates.items():
        if (i, j) in primary:
            decision, reason = "Primary", "Selected by the best one-to-one assignment."
        elif metrics[0] < secondary_threshold:
            decision, reason = "Excluded", f"Below the secondary threshold ({secondary_threshold:g})."
        elif i in sources or j in targets:
            decision, reason = "Secondary", "Shares a theme with a primary link between these periods."
        else:
            decision = "Excluded"
            reason = (f"Below the primary threshold ({primary_threshold:g}). Neither theme has a "
                      "primary link between these periods, so a secondary link cannot form.")
        yield i, j, decision, reason, *metrics


def default_periods(years):
    """Split the ordered, distinct publication years into up to three windows."""
    if len(years) < 2:
        raise ValueError("Research lineages require at least two publication years.")
    return tuple((int(p[0]), int(p[-1])) for p in np.array_split(years, min(3, len(years))))


def normalize_periods(periods):
    """Validate chronological, inclusive intervals used by the guided and batch analyses."""
    if not hasattr(periods, "__iter__"):
        raise ValueError("Select between 2 and 12 periods.")
    windows = tuple(periods)
    if not 2 <= len(windows) <= 12:
        raise ValueError("Select between 2 and 12 periods.")
    for i, period in enumerate(windows):
        if not isinstance(period, (tuple, list)):
            raise ValueError("Each period requires a start and end year.")
        check_period(period)
        if period[0] < 1 or period[1] > 9999 or (i and windows[i - 1][1] >= period[0]):
            raise ValueError("Periods must use valid years, be chronological, and not overlap.")
    return tuple((int(start), int(end)) for start, end in windows)


def _lineage_reader(data, years, windows, entity, ngram, min_documents):
    """Use one concept vocabulary for every period and the associated paper drill-down."""
    positions = None
    if entity == "concepts":
        included = np.zeros(len(data), dtype=bool)
        for start, end in windows:
            included |= (years >= start) & (years <= end)
        positions = np.flatnonzero(included)
    return entity_reader(data, entity, ngram, positions=positions, min_documents=min_documents)


def _period_label(start, end):
    return str(start) if start == end else f"{start}–{end}"


def _matching_summary(diagnostics, links, method, primary_threshold):
    best = diagnostics.iloc[0]
    if pd.isna(best["Similarity"]):
        return "No adjacent periods both contain themes. Try broader periods or a lower paper minimum."
    if not best["Shared terms"]:
        return "No themes in adjacent periods share terms. Lowering the similarity thresholds cannot create overlap."
    strongest = f"Highest similarity ({SIMILARITIES[method]}): {best['Similarity']:.4f}"
    if not links:
        hint = ("Try Exploratory to inspect weaker connections."
                if best["Similarity"] >= MATCHING_PRESETS["exploratory"][0]
                else "Check the shared terms before lowering the thresholds in Custom.")
        return (f"{strongest}, below the primary threshold of {primary_threshold:g}. "
                f"Secondary links need a primary match. {hint}")
    primary = sum(link["Primary"] for link in links)
    return f"Primary links: {primary}. Secondary links: {len(links) - primary}. {strongest}."


def run_lineages(data: pd.DataFrame, *, periods, entity="terms", ngram=None, min_documents=2,
                 max_terms=100, similarity="weighted_jaccard", matching_mode=None,
                 primary_threshold=None, secondary_threshold=None) -> dict:
    """Track themes using normalized within-community document-frequency profiles.

    Periods are inclusive (start, end) pairs, ordered and non-overlapping. A
    missing period never creates an inferred emergence or disappearance.
    For concepts, ngram caps phrase length (default 3); for terms it sets the
    exact number of words (default 1). Standard matching is the default.
    Exploratory changes only the cutoffs. Custom requires both thresholds.
    """
    windows = normalize_periods(periods)
    if entity not in VOCABULARY_ENTITIES or similarity not in SIMILARITIES:
        raise ValueError("Choose terms, concepts or keywords and a valid similarity measure.")
    matching_mode, primary_threshold, secondary_threshold = resolve_matching(
        matching_mode, primary_threshold, secondary_threshold)
    if not isinstance(max_terms, Integral) or not 2 <= max_terms <= 250:
        raise ValueError("Choose between 2 and 250 terms per period.")
    ngram = report_ngram(entity, ngram)
    years = dated_years(data)
    read = _lineage_reader(data, years, windows, entity, ngram, min_documents)
    summaries, nodes, memberships, profiles, links = [], [], [], [], []
    comparisons = []
    for i, (start, end) in enumerate(windows):
        positions = np.flatnonzero((years >= start) & (years <= end))
        freq, eligible = ranked_entities(read, positions, min_documents, max_terms)
        groups = _communities(read, positions, freq)
        period = i + 1
        summaries.append({
            "Period": period, "Start": start, "End": end, "Papers": len(positions),
            "Eligible terms": eligible, "Selected terms": len(freq),
            "Linked terms": sum(map(len, groups)), "Themes": len(groups),
        })
        profiles.append({})
        for j, terms in enumerate(groups, 1):
            key = f"P{period:02d}-C{j:02d}"
            profiles[-1][key] = {t: freq[t] for t in terms}
            nodes.append({"Theme": key, "Period": period, "Label": " · ".join(terms[:3]), "Terms": len(terms)})
            memberships.extend((key, period, t, freq[t]) for t in terms)
        if i == 0:
            continue
        before, after = profiles[-2:]
        sources, targets = list(before), list(after)
        matches = _compare(list(before.values()), list(after.values()), similarity,
                           primary_threshold, secondary_threshold)
        ranges = [_period_label(*window) for window in windows[i - 1:i + 1]]
        # A term belongs to one theme per period. Store overlapping pairs only,
        # not a quadratic table of zeroes for unrelated themes.
        n_before = len(comparisons)
        for a, b, decision, reason, score, jac, cos, js, shared in matches:
            comparisons.append((*ranges, sources[a], targets[b], score, len(shared), shared, decision, reason))
            if decision == "Excluded":
                continue
            links.append({
                "Transition": f"T{len(links) + 1:04d}", "From": sources[a], "To": targets[b],
                "Primary": decision == "Primary", "Similarity": score, "Weighted Jaccard": jac, "Cosine": cos,
                "Jensen–Shannon divergence": js, "Shared terms": len(shared), "Terms": shared,
            })
        if len(comparisons) == n_before:
            comparable = bool(before and after)
            reason = ("No shared terms between themes in these periods." if comparable else
                      "At least one period has no linked terms. There are no themes to compare across this gap.")
            comparisons.append((*ranges, "—", "—", 0.0 if comparable else np.nan, 0, (), "Excluded", reason))
    if not nodes:
        raise ValueError("No co-occurring terms found. Lower the paper minimum or choose broader periods.")
    diagnostics = pd.DataFrame(comparisons, columns=[
        "From period", "To period", "From", "To", "Similarity", "Shared terms", "Terms", "Decision", "Reason",
    ]).sort_values("Similarity", ascending=False, kind="stable", ignore_index=True)
    warnings = []
    small = [f"{_period_label(p['Start'], p['End'])} ({p['Papers']})"
             for p in summaries if 0 < p["Papers"] < _SMALL_PERIOD_PAPERS]
    if small:
        warnings.append(f"Fewer than {_SMALL_PERIOD_PAPERS} papers in: {', '.join(small)}. "
                        "A single paper can change which themes connect. Check the shared terms "
                        "and supporting papers before interpreting these transitions.")
    incoming = Counter(edge["To"] for edge in links)
    outgoing = Counter(edge["From"] for edge in links)
    previous = {edge["To"]: edge["From"] for edge in links if edge["Primary"]}
    lineage = {}
    for node in nodes:
        key, i = node["Theme"], node["Period"] - 1
        lineage[key] = lineage[previous[key]] if key in previous else key
        node["Lineage"] = lineage[key]
        node["Emerging"] = not incoming[key] if i and profiles[i - 1] else None
        node["Persistent"] = key in previous if i and profiles[i - 1] else None
        node["Disappearing"] = not outgoing[key] if i + 1 < len(windows) and profiles[i + 1] else None
        node["Splitting"] = outgoing[key] > 1
        node["Merging"] = incoming[key] > 1
    for edge in links:
        kinds = []
        if outgoing[edge["From"]] > 1:
            kinds.append("Split")
        if incoming[edge["To"]] > 1:
            kinds.append("Merge")
        edge["Relationship"] = " / ".join(kinds) or "Continuation"
    return {
        "periods": pd.DataFrame(summaries), "themes": pd.DataFrame(nodes),
        "memberships": pd.DataFrame(memberships, columns=["Theme", "Period", "Term", "Papers"]),
        "transitions": pd.DataFrame(links, columns=_LINK_COLUMNS),
        "diagnostics": diagnostics, "warnings": warnings,
        "metadata": {
            **entity_metadata(data, entity, ngram, read),
            "periods": windows, "clustering": "Louvain", "seed": 42,
            "min_documents": min_documents, "max_terms": max_terms,
            "matching_mode": matching_mode,
            "matching_summary": _matching_summary(diagnostics, links, similarity, primary_threshold),
            "similarity": similarity, "primary_threshold": primary_threshold,
            "secondary_threshold": secondary_threshold, "undated_papers": int((years == 0).sum()),
        },
    }


def lineage_evidence(data: pd.DataFrame, result: dict, transition: str) -> pd.DataFrame:
    """Find papers containing shared terms on each side of a selected transition."""
    edges = result["transitions"]
    selected = edges.loc[edges["Transition"] == transition]
    if len(selected) != 1:
        raise ValueError("Select a transition from this result.")
    edge = selected.iloc[0]
    settings = result["metadata"]
    years = dated_years(data)
    read = _lineage_reader(data, years, settings["periods"], settings["entity"],
                           settings["ngram"], settings["min_documents"])
    periods = result["periods"].set_index("Period")
    themes = result["themes"].set_index("Theme")
    fields = [f for f in ("Chronotome_ID", "Publication Year", "Title", "DOI") if f in data]
    rows = []
    for side in ("From", "To"):
        theme = edge[side]
        period = periods.loc[themes.at[theme, "Period"]]
        for i in np.flatnonzero((years >= period["Start"]) & (years <= period["End"])):
            matched = read(i).intersection(edge["Terms"])
            if matched:
                rows.append((side, theme, tuple(sorted(matched)), *(data[col].iat[i] for col in fields)))
    return pd.DataFrame(rows, columns=["Side", "Theme", "Shared terms in paper", *fields])
