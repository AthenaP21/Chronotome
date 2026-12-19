"""Compare database coverage using retained paper membership and source-local metadata."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from heapq import nsmallest
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import kendalltau, spearmanr

from .cleaning_review import _key as _entry_key
from .entity_resolution import (
    ResolutionStats, clean_affiliations, extract_country, extract_institution_custom,
    _standardize_in_affiliation, unify_country_alias, validate_institution_alias_json,
)
from .export import dataframe_csv, figure_pdf, figure_png, figure_svg, release_figures
from .linked_tables import _KEYS, _SOURCE_FIELDS
from .map_term_sources import KEYWORD_FIELDS, keyword_entries
from .metadata_coverage import _present
from .preprocessing import DATABASE_ORDER, _is_missing_scalar
from .term_variants import TERM_TOKEN
from .thematic_bibliometrics import DEFAULT_NOISE_LISTS, _english_stopwords


_COMBINED = "Combined"
TERM_FIELDS = {
    "Title and abstract": ("Title", "Abstract"),
    "Title": ("Title",),
    "Author keywords": KEYWORD_FIELDS["author_keywords"],
    "Indexed keywords": KEYWORD_FIELDS["indexed_keywords"],
}
_COVERAGE = ("DOI", "Publication Year", "Title", "Abstract", "Authors", "Affiliations", "Source Title",
             "Author Keywords", "Keywords Plus", "Scopus Indexed Keywords", "Cited by")
_MAX_EDGES = 1_000_000


def _membership(data):
    """Use all contributing databases, never the chosen primary database alone."""
    if data.empty or not {"Chronotome_ID", "Databases"}.issubset(data):
        raise ValueError("Database comparison requires prepared publications with database provenance.")
    if data["Chronotome_ID"].isna().any() or not data["Chronotome_ID"].is_unique:
        raise ValueError("Database comparison requires a unique Chronotome_ID for every paper.")
    membership = {}
    for paper, values in zip(data["Chronotome_ID"], data["Databases"]):
        if (not isinstance(values, (list, tuple)) or not values
                or not all(source in DATABASE_ORDER for source in values)):
            raise ValueError("Each paper needs a list of recognized contributing databases.")
        membership[paper] = tuple(db for db in DATABASE_ORDER if db in values)
    return membership


def _overlap(membership):
    counts = Counter(membership.values())
    sources = [db for db in DATABASE_ORDER if any(db in group for group in counts)]
    sizes = {db: sum(n for group, n in counts.items() if db in group) for db in sources}
    intersections = pd.DataFrame([
        {"Exact combination": " ∩ ".join(group), "Papers": n, "Share (%)": 100 * n / len(membership),
         **{db: db in group for db in sources}}
        for group, n in sorted(counts.items(), key=lambda item: (-item[1], len(item[0]), item[0]))
    ])
    pairs = []
    totals = {**sizes, _COMBINED: len(membership)}
    for a, b in combinations(totals, 2):
        shared = totals[a] if b == _COMBINED else sum(n for group, n in counts.items() if a in group and b in group)
        union = totals[a] + totals[b] - shared
        pairs.append({
            "Database A": a, "Database B": b, "Papers in A": totals[a], "Papers in B": totals[b],
            "Shared": shared, "Union": union, "Jaccard": shared / union,
            "A also in B (%)": 100 * shared / totals[a], "B also in A (%)": 100 * shared / totals[b],
        })
    return sizes, intersections, pd.DataFrame(pairs)


def _upset(sizes, intersections):
    """Exact intersections and marginal sizes, following Lex et al. (2014)."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    n, m = len(intersections), len(sizes)
    width = max(7.5, min(22, 4.2 + n * .52))
    fig = Figure(figsize=(width, 3.9 + .42 * m), facecolor="white")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.9, width - 3.8), height_ratios=(2.6, .42 * m),
                            left=1.6 / width, right=.985, bottom=.12, top=.86, wspace=.045, hspace=.06)
    bars = fig.add_subplot(grid[0, 1])
    matrix = fig.add_subplot(grid[1, 1])
    marginal = fig.add_subplot(grid[1, 0])
    ink, blue = "#15223C", "#254C79"
    fig.suptitle("Database overlap", fontsize=15, weight="bold", color=ink, y=.96)
    for axis in (bars, matrix, marginal):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelcolor=ink, labelsize=9)
        axis.set_facecolor("white")
        axis.grid(False)
    x, y = np.arange(n), np.arange(m)
    counts = intersections["Papers"].to_numpy()
    members = intersections[list(sizes)].to_numpy(dtype=bool).T
    totals = fig.add_subplot(grid[0, 0])
    totals.set_axis_off()
    for pos, value, caption in (
        (.68, counts.sum(), "Distinct papers"),
        (.32, counts[members.sum(axis=0) > 1].sum(), "In multiple databases"),
    ):
        totals.text(.20, pos, f"{value:,}", ha="center", va="baseline", fontsize=15, color=blue, weight="bold")
        totals.text(.20, pos - .11, caption, ha="center", va="baseline", fontsize=9, color=ink)
    bars.set(xlim=(-.5, n - .5), ylim=(0, counts.max() * 1.25), xticks=[])
    bars.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    bars.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    bars.set_ylabel("Papers in exact combination", fontsize=10, color=ink)
    bars.set_axisbelow(True)
    bars.grid(axis="y", color="#E4E8EC", lw=.65)
    bars.bar(x, counts, width=.68 if n > 4 else .48, color=blue)
    for col, value in enumerate(counts):
        bars.annotate(f"{value:,}", (col, value), xytext=(0, 4), textcoords="offset points",
                      ha="center", va="bottom", fontsize=8.5, rotation=90 if n > 18 else 0, color=ink)
    matrix.set(xlim=(-.5, n - .5), ylim=(m - .5, -.5), xticks=[], yticks=[])
    largest = max(sizes.values())
    marginal.set(xlim=(largest * (1.7 if largest >= 100_000 else 1.4), 0), ylim=(m - .5, -.5), xticks=[])
    marginal.set_yticks(y, list(sizes))
    marginal.set_xlabel("Papers in database", fontsize=10, color=ink)
    for row in y[::2]:
        for axis in (matrix, marginal):
            axis.axhspan(row - .5, row + .5, color="#F1F4F7", lw=0, zorder=0)
    marginal.barh(y, list(sizes.values()), height=.53, color="#64788E")
    for row, value in enumerate(sizes.values()):
        marginal.annotate(f"{value:,}", (value, row), xytext=(-4, 0), textcoords="offset points",
                          ha="right", va="center", fontsize=8.5, color=ink)
    for col in x:
        marked = y[members[:, col]]
        if len(marked) > 1:
            matrix.vlines(col, marked.min(), marked.max(), color=ink, lw=1.5)
    for enabled, color, size in [(False, "#CFD6DF", 19), (True, ink, 59)]:
        ys, xs = np.nonzero(members == enabled)
        matrix.scatter(xs, ys, c=color, s=size, linewidths=0, zorder=3)
    return fig


def _local_records(linked, membership):
    """Keep the highest-cited row and fill gaps within a paper and database only."""
    meta = linked["source_metadata"]
    obs = linked.get("citation_observations")
    if obs is None or obs.empty:
        obs = linked["provenance"].assign(**{"Cited by": np.nan})
    rows = meta.merge(obs[[*_KEYS, "Database", "Cited by"]], on=list(_KEYS), how="left",
                      validate="one_to_one", sort=False)
    if not rows["Chronotome_ID"].isin(membership).all():
        rows = rows.loc[rows["Chronotome_ID"].isin(membership)]
    if any(source not in membership[paper] for paper, source in zip(rows["Chronotome_ID"], rows["Database"])):
        raise ValueError("Source records do not match paper provenance. Run data ingestion again.")
    keys = ["Database", "Chronotome_ID"]
    if rows.duplicated(keys).any():
        rows = rows.sort_values("Cited by", ascending=False, kind="stable")
        for field in _SOURCE_FIELDS:
            if field in rows:
                rows[field] = rows[field].mask(rows[field].map(_is_missing_scalar))
        rows = rows.groupby(keys, observed=True, as_index=False, sort=False).first()
    if len(rows) != sum(map(len, membership.values())):
        raise ValueError("The collection has incomplete source records. Run data ingestion again.")
    return rows


def _resolvers(resolution):
    """Reuse the active aliases and reviewed exact-entry edits for individual sources."""
    lookup = resolution.get("alias_info", {}).get("lookup")
    if lookup is None:
        lookup = validate_institution_alias_json()["lookup"]
    credits = resolution.get("joint_affiliation_credits", {})
    replacements = {"Keyword": {}, "Institution": {}}
    edits = resolution.get("cleaning_decisions")
    if edits is not None and not edits.empty:
        for kind, original, replacement in edits[["Field", "Original", "Replacement"]].iloc[::-1].itertuples(
                index=False, name=None):
            if kind in replacements:
                mapping = replacements[kind]
                target = _entry_key(replacement)
                mapping[_entry_key(original)] = mapping[target] = mapping.get(target, replacement)
    names = replacements["Institution"]

    @lru_cache(maxsize=8192)
    def address(text):
        raw = extract_institution_custom(text, lookup)
        name = _standardize_in_affiliation(raw, text, lookup, ResolutionStats())
        country = unify_country_alias(extract_country(text), None)
        credited = [names.get(_entry_key(n), n) for n in credits.get(text, ())]
        return names.get(_entry_key(name), name), country, credited

    def identify(value):
        countries, institutions, network = set(), set(), set()
        for segment in (clean_affiliations(value) or "").split(";"):
            if not segment.strip():
                continue
            name, country, credited = address(segment.strip())
            if country:
                countries.add(country)
            if name:
                network.add(name)
            institutions.update(credited)
        return countries, institutions | network, network

    return identify, replacements["Keyword"]


def _vocabulary(fields, replacements):
    if "Title" not in fields:
        return lambda values: {_entry_key(replacements.get(term, term)) for term in keyword_entries(values)}
    noise = _english_stopwords().union(*DEFAULT_NOISE_LISTS.values())

    def terms(values):
        seen = set()
        for value in values:
            if not isinstance(value, str) or not value.strip():
                continue
            seen.update(word for word in TERM_TOKEN.findall(value.lower()) if len(word) > 1 and word not in noise)
        return seen

    return terms


class _Network:
    """Pack source membership in a bit mask for each distinct undirected edge."""

    def __init__(self, labels):
        self.bits = {label: 1 << i for i, label in enumerate(labels)}
        self.nodes = {}
        self.edges = {}

    def add(self, label, nodes):
        if self.edges is None or len(nodes) < 2:
            return
        indices = sorted(self.nodes.setdefault(name, len(self.nodes)) for name in set(nodes))
        for a, b in combinations(indices, 2):
            key = (a << 32) | b
            self.edges[key] = self.edges.get(key, 0) | self.bits[label]
            if len(self.edges) > _MAX_EDGES:
                self.edges = None
                return

    def compare(self):
        if self.edges is None:
            return pd.DataFrame()
        counts = Counter(self.edges.values())
        rows = []
        for a, b in combinations(self.bits, 2):
            bit_a, bit_b = self.bits[a], self.bits[b]
            n_a = sum(n for mask, n in counts.items() if mask & bit_a)
            n_b = sum(n for mask, n in counts.items() if mask & bit_b)
            shared = sum(n for mask, n in counts.items() if mask & bit_a and mask & bit_b)
            rows.append({"Database A": a, "Database B": b, "Edges in A": n_a, "Edges in B": n_b,
                         "Shared edges": shared,
                         "A retained in B (%)": 100 * shared / n_a if n_a else None,
                         "B retained in A (%)": 100 * shared / n_b if n_b else None})
        return pd.DataFrame(rows)


def _profile(rows, label, identify, fields, vocabulary, graph, limit):
    empty = pd.Series(None, index=rows.index, dtype=object)
    if label == _COMBINED and {"Countries_Extracted", "Institutions_Extracted"}.issubset(rows):
        affiliations = zip(rows["Countries_Extracted"], rows["Institutions_Extracted"],
                           rows.get("Institutions_Network_Eligible", rows["Institutions_Extracted"]))
    else:
        affiliations = map(identify, rows.get("Affiliations", empty))
    texts = zip(*(rows.get(field, empty) for field in fields))
    countries, institutions, terms = Counter(), Counter(), Counter()
    known = international = with_terms = excluded = 0
    for (places, names, network), text in zip(affiliations, texts):
        countries.update(set(places))
        institutions.update(set(names))
        known += bool(places)
        international += len(set(places)) > 1
        if len(network) <= limit:
            graph.add(label, network)
        else:
            excluded += 1
        items = vocabulary(text)
        terms.update(items)
        with_terms += bool(items)
    summary = {
        "Papers with country": known, "International papers": international,
        "International collaboration (%)": 100 * international / known if known else None,
        "Papers with terms": with_terms, "Papers above network limit": excluded,
    }
    return summary, {"Institution": institutions, "Country": countries, "Term": terms}


def _rank_agreement(first, second, top_a, top_b):
    shared = first.keys() & second.keys()
    result = {"Common entries": len(shared), "Spearman rho": None, "Kendall tau-b": None}
    if len(shared) >= 2:
        x = np.fromiter((first[name] for name in shared), dtype=np.int64)
        y = np.fromiter((second[name] for name in shared), dtype=np.int64)
        if x.min() != x.max() and y.min() != y.max():
            result.update({"Spearman rho": float(spearmanr(x, y).statistic),
                           "Kendall tau-b": float(kendalltau(x, y, variant="b").statistic)})
    for k in (10, 50):
        size = min(k, len(first), len(second))
        shared_n = len(set(top_a[:size]).intersection(top_b[:size]))
        result[f"Top {k} compared"] = size
        result[f"Top {k} shared"] = shared_n if size else None
        result[f"Top {k} overlap (%)"] = 100 * shared_n / size if size else None
    return result


def _vocabulary_divergence(first, second):
    if not first or not second:
        return None
    terms = first.keys() | second.keys()
    a = np.fromiter((first[term] for term in terms), dtype=float)
    b = np.fromiter((second[term] for term in terms), dtype=float)
    # SciPy returns the square root of the Jensen–Shannon divergence.
    return float(jensenshannon(a, b, base=2) ** 2)


def _rank_changes(profiles):
    result = pd.DataFrame({
        label: pd.Series(profile["Institution"], dtype=float).rank(method="min", ascending=False)
        for label, profile in profiles.items()
    }).astype("Int64")
    for db in profiles:
        if db != _COMBINED:
            result[f"Gain from {db}"] = result[db] - result[_COMBINED]
    return result.rename_axis("Institution").reset_index().sort_values(
        [_COMBINED, "Institution"], ignore_index=True)


def _compare(data, rows, summary, top_n, term_source, limit, resolution, warnings):
    identify, replacements = _resolvers(resolution)
    fields = TERM_FIELDS[term_source]
    vocabulary = _vocabulary(fields, replacements)
    graph = _Network(summary)
    profiles, rankings, coverage, leaders = {}, [], {}, {}
    for label in summary:
        papers = data if label == _COMBINED else rows.loc[rows["Database"] == label]
        indicators, profile = _profile(papers, label, identify, fields, vocabulary, graph, limit)
        profiles[label] = profile
        for group, metric in (("Institution", "Top-ranked institution"), ("Country", "Top-ranked country"),
                              ("Term", "Most prevalent term")):
            counts = profile[group]
            names = nsmallest(max(50, top_n), counts, key=lambda x: (-counts[x], x.casefold(), x))
            leaders[label, group] = names
            summary[label][metric] = names[0] if names else None
            rank = 0
            for i, name in enumerate(names[:top_n]):
                if not i or counts[names[i-1]] != counts[name]:
                    rank = i + 1
                rankings.append((label, group, rank, name, counts[name], 100 * counts[name] / len(papers)))
        summary[label].update(indicators)
        coverage[label] = {
            field: 100 * _present(papers, field, papers.columns).sum() / len(papers)
            for field in _COVERAGE
        }
    if graph.edges is None:
        warnings.append(f"Edge comparison exceeded {_MAX_EDGES:,} distinct links and was omitted. "
                        "Reduce the institution limit per paper to try again.")
    pairs, vocabulary_rows, differences = [], [], []
    for a, b in combinations(summary, 2):
        labels = {"Database A": a, "Database B": b}
        for group in profiles[a]:
            pairs.append({**labels, "Ranking": group, **_rank_agreement(
                profiles[a][group], profiles[b][group], leaders[a, group], leaders[b, group],
            )})
        first, second = profiles[a]["Term"], profiles[b]["Term"]
        vocabulary_rows.append({**labels, "Terms in A": len(first), "Terms in B": len(second),
                                "Shared terms": len(first.keys() & second.keys()),
                                "Jensen–Shannon divergence (bits)": _vocabulary_divergence(first, second)})
        for field in _COVERAGE:
            x, y = coverage[a][field], coverage[b][field]
            differences.append({**labels, "Field": field, "A (%)": x, "B (%)": y, "B − A (pp)": y - x})
    return {
        "rank_agreement": pd.DataFrame(pairs), "institution_rank_changes": _rank_changes(profiles),
        "top_rankings": pd.DataFrame(rankings, columns=["Database", "Ranking", "Rank", "Name", "Papers", "Share (%)"]),
        "vocabulary_divergence": pd.DataFrame(vocabulary_rows), "edge_retention": graph.compare(),
        "metadata_coverage": pd.DataFrame(coverage).rename_axis("Field").reset_index(),
        "coverage_differences": pd.DataFrame(differences),
    }


def _methods(term_source, limit, membership_only):
    notes = [
        ("Publications", "Each retained paper counts once in each contributing database and once in Combined."),
        ("Unique publications", "Papers in one database only. Combined counts all singly indexed papers."),
        ("Jaccard", "Shared publications divided by the union. Pairwise counts include papers also indexed elsewhere."),
        ("UpSet", "Each bar represents one exact combination of databases. Lex et al. (2014), doi:10.1109/TVCG.2014.2346248."),
    ]
    if not membership_only:
        notes.extend([
            ("Source metadata", "Within a database the most cited record takes priority. Fill gaps only from that database."),
            ("Combined", "Resolved, fused records. No citation counts are summed across databases."),
            ("International collaboration", "Papers with at least two countries divided by papers with a known country."),
            ("Terms", f"{term_source}. Each term counts once per paper. " + (
                "Lowercase unigrams, excluding single letters, English stopwords and Chronotome's default noise terms."
                if "Title" in TERM_FIELDS[term_source] else "Complete, case-normalized keyword entries.")),
            ("Ranks", "Descending paper counts. Ties share rank; alphabetical order breaks ties for displayed leaders and cutoffs."),
            ("Rank agreement", "Spearman rho and Kendall tau-b compare common entries. Constant or insufficient samples are blank."),
            ("Top lists", "Shared entries divided by the smaller of K and both available list lengths. Effective sizes are reported."),
            ("Institutional gain", "Source rank minus Combined rank. Positive means a rise after combining; absent ranks stay blank."),
            ("Vocabulary divergence", "Base-2 Jensen–Shannon divergence on normalized term document frequencies: 0 identical, 1 disjoint."),
            ("Edges", f"Distinct undirected institution pairs. Exclude papers with over {limit} network-eligible institutions."),
            ("Edge retention", "A retained in B = shared links divided by distinct links in A. No starting links means undefined."),
            ("Metadata coverage", "Percent of distinct papers with a value, including observed zero citations. Differences in percentage points."),
        ])
    return pd.DataFrame(notes, columns=["Measure", "Definition"])


def _exports(tables, sizes, include_archive):
    from .runner import _attach_archive, _regional_workbook

    files = {f"Results/{name}.csv": dataframe_csv(table) for name, table in tables.items() if not table.empty}
    files["Results/database_sensitivity.xlsx"] = _regional_workbook(tables, max_rows=1_048_575)
    fig = _upset(sizes, tables["intersections"])
    try:
        files["Plots/database_overlap.png"] = figure_png(fig, dpi=300)
        files["Plots/database_overlap.svg"] = figure_svg(fig)
        files["Plots/database_overlap.pdf"] = figure_pdf(fig)
    finally:
        release_figures([fig])
    _attach_archive(files, "chronotome_database_sensitivity.zip", include_archive)
    return files


def database_sensitivity(data: pd.DataFrame, *, ingestion: dict, top_n: int = 10,
                         term_source: str = "Title and abstract", max_institutions_per_paper: int = 50,
                         resolution: dict | None = None, include_archive: bool = True) -> dict:
    """Compare each selected provider with the others and the resolved, combined corpus."""
    if type(top_n) is not int or not 1 <= top_n <= 100:
        raise ValueError("Choose 1 to 100 ranking entries.")
    if type(max_institutions_per_paper) is not int or not 2 <= max_institutions_per_paper <= 500:
        raise ValueError("Choose a network limit of 2 to 500 institutions per paper.")
    if term_source not in TERM_FIELDS:
        raise ValueError("Choose a recognized vocabulary source.")
    membership = _membership(data)
    sizes, intersections, overlap = _overlap(membership)
    if len(sizes) < 2:
        raise ValueError("Include at least two databases in one collection to compare them.")
    unique = Counter(group[0] for group in membership.values() if len(group) == 1)
    unique[_COMBINED] = sum(unique.values())
    summary = {db: {"Database": db, "Publications": n, "Unique publications": unique[db]}
               for db, n in {**sizes, _COMBINED: len(data)}.items()}
    tables = {"intersections": intersections, "publication_overlap": overlap}
    warnings = []
    linked = ingestion.get("linked_tables", {})
    source_data = linked.get("source_metadata")
    membership_only = source_data is None or source_data.empty
    if membership_only:
        warnings.append("Only database membership is available. Re-import the original exports to compare "
                        "rankings, terms, collaboration and metadata coverage.")
    else:
        rows = _local_records(linked, membership)
        tables.update(_compare(data, rows, summary, top_n, term_source, max_institutions_per_paper,
                               resolution or {}, warnings))
        del rows
    tables = {"summary": pd.DataFrame(summary.values()), **tables,
              "methods": _methods(term_source, max_institutions_per_paper, membership_only)}
    return {"tables": tables, "warnings": warnings, "exports": _exports(tables, sizes, include_archive),
            "metadata": {"databases": tuple(sizes), "membership_only": membership_only, "top_n": top_n,
                         "term_source": term_source, "max_institutions_per_paper": max_institutions_per_paper}}
