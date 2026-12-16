"""Subject diversity and cross-community participation within one classification system."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import comb
from numbers import Integral

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from .institutional_bibliometrics import _collaboration_graph, _network_papers, prepare_institutional_dataset
from .network_periods import publication_year
from .vocabulary import vocabulary_frame
from .wos_categories import wos_categories


_DIRECT = ("WoS Categories", "Research Areas")
_LINKED = ("Fields of Research", "OpenAlex Topics", "Primary OpenAlex Topic", "MeSH", "SDGs")
CLASSIFICATION_SYSTEMS = _DIRECT + _LINKED
_PARTICIPATION = ["Institution", "Community", "Partners", "Partner communities", "Participation coefficient"]
_INDICES = ["Categories", "Shannon entropy", "Simpson diversity", "Effective categories", "Rao–Stirling"]


def classification_systems(data: pd.DataFrame, linked_tables=None) -> list[str]:
    """Only offer labels from explicit classifications, never keywords or model fits."""
    present = [name for name in _DIRECT if name in data and any(
        isinstance(label, str) and label.strip() for value in data[name].array
        for label in (value if isinstance(value, (list, tuple)) else (value,))
    )]
    table = (linked_tables or {}).get("classifications")
    if table is not None and not table.empty and "Chronotome_ID" in data:
        labels = set(table.loc[table["Chronotome_ID"].isin(data["Chronotome_ID"]), "Vocabulary"])
        present.extend(name for name in _LINKED if name in labels)
    return present


def _assignments(data, linked_tables, system):
    """Binary paper-by-category membership; duplicate source observations count once."""
    if system not in classification_systems(data, linked_tables):
        raise ValueError("Choose a classification system present in this dataset.")
    if system in _DIRECT:
        values = data[system]
    else:
        if data["Chronotome_ID"].isna().any() or not data["Chronotome_ID"].is_unique:
            raise ValueError("Each publication needs a unique Chronotome_ID.")
        values = vocabulary_frame(data, linked_tables, [system])[system]
    labels, index = [], {}
    indices, pointers = [], [0]
    for cell in values.array:
        items = set()
        if system in _DIRECT and isinstance(cell, str):
            cell = wos_categories(cell) if system == "WoS Categories" else cell.split(";")
        if isinstance(cell, (list, tuple)):
            for name in cell:
                if not isinstance(name, str):
                    continue
                label = " ".join(name.split())
                if label:
                    code = index.setdefault(label.casefold(), len(index))
                    if code == len(labels):
                        labels.append(label)
                    items.add(code)
        indices.extend(sorted(items))
        pointers.append(len(indices))
    if not labels:
        raise ValueError("No classified papers in the selected system.")
    return labels, sparse.csr_matrix((np.ones(len(indices)), indices, pointers), shape=(len(data), len(labels)))


def _indices(size, classified, weights, unit_profiles):
    result = {"Papers": size, "Classified": classified, "Coverage (%)": 100 * classified / size}
    if not classified:
        return {**result, **dict.fromkeys(_INDICES, np.nan)}
    p = weights / classified
    nonzero = p[p > 0]
    entropy = float(-nonzero @ np.log(nonzero))
    # With d_ij = 1 - cosine, sum(p_i p_j d_ij) = 1 - ||U p||².
    # U contains unit-length category profiles across all papers, held fixed over time.
    # No category-by-category distance matrix is materialized.
    projection = unit_profiles @ p
    rao = float(np.clip(1 - projection @ projection, 0, 1))
    return {**result, "Categories": len(nonzero), "Shannon entropy": entropy,
            "Simpson diversity": max(0., 1 - float(nonzero @ nonzero)),
            "Effective categories": np.exp(entropy), "Rao–Stirling": rao if rao > 1e-14 else 0.}


def _participation(data, limit, warnings):
    """Guimerà–Amaral coefficient on distinct partners; weights inform community detection."""
    if "Institutions_Extracted" not in data:
        return pd.DataFrame(columns=_PARTICIPATION)
    frame, _ = prepare_institutional_dataset(data.filter(items=[
        "Institutions_Extracted", "Institutions_Network_Eligible",
    ]))
    pairs = sum(comb(len(names), 2) for names in _network_papers(frame, limit) if names)
    if pairs > 500_000:
        warnings.append("Participation skipped: more than 500,000 paper–pair observations. "
                        "Lower the institutions-per-paper limit to reduce the network.")
        return pd.DataFrame(columns=_PARTICIPATION)
    graph, _, excluded, _ = _collaboration_graph(frame, limit)
    if excluded:
        warnings.append(f"Participation excludes {excluded:,} papers above the {limit}-institution limit.")
    if not graph.number_of_edges():
        return pd.DataFrame(columns=_PARTICIPATION)
    groups = nx.community.louvain_communities(graph, weight="weight", seed=42)
    membership = {node: i for i, group in enumerate(sorted(groups, key=lambda g: (-len(g), min(g))), 1)
                  for node in group}
    rows = []
    for node in graph:
        counts = Counter(membership[partner] for partner in graph[node])
        degree = len(graph[node])
        score = 1 - sum((k / degree) ** 2 for k in counts.values())
        rows.append((node, membership[node], degree, len(counts), score))
    return pd.DataFrame(rows, columns=_PARTICIPATION).sort_values(
        ["Participation coefficient", "Partners", "Institution"], ascending=[False, False, True],
        ignore_index=True,
    )


def run_diversity(data: pd.DataFrame, *, system: str, linked_tables=None,
                  max_institutions_per_paper: int = 50, participation: bool = True) -> dict:
    """Give each classified paper one unit divided equally among its distinct labels."""
    if (isinstance(max_institutions_per_paper, bool) or not isinstance(max_institutions_per_paper, Integral)
            or max_institutions_per_paper < 2):
        raise ValueError("The institutions-per-paper limit must be at least two.")
    labels, matrix = _assignments(data, linked_tables, system)
    counts = matrix.getnnz(axis=1)
    observed = counts > 0
    n = int(observed.sum())
    weights = np.asarray(matrix.T @ (1 / np.maximum(1, counts))).ravel()
    frequencies = matrix.getnnz(axis=0)
    profiles = matrix.multiply(1 / np.sqrt(frequencies)).tocsr()
    summary = _indices(len(data), n, weights, profiles)
    summary["Multi-category papers"] = int((counts > 1).sum())
    categories = pd.DataFrame({"Category": labels, "Papers": frequencies, "Fractional papers": weights,
                               "Share (%)": weights * 100 / n}).sort_values(
        ["Fractional papers", "Category"], ascending=[False, True], ignore_index=True)
    by_year = defaultdict(list)
    if "Publication Year" in data:
        for i, value in enumerate(data["Publication Year"].array):
            year = publication_year(value)
            if year:
                by_year[year].append(i)
    annual = []
    for year, positions in sorted(by_year.items()):
        subset = matrix[positions]
        mass = np.asarray(subset.T @ (1 / np.maximum(1, counts[positions]))).ravel()
        annual.append({"Year": year, **_indices(len(positions), int(observed[positions].sum()), mass, profiles)})
    warnings = []
    if n < len(data):
        warnings.append(f"{len(data) - n:,} papers have no {system} assignments and are excluded from the indices.")
    if not summary["Multi-category papers"]:
        warnings.append("No categories occur together on a paper. All distinct categories are therefore "
                        "at distance one, so Rao–Stirling equals Simpson diversity.")
    partners = (_participation(data.loc[observed, data.columns.intersection([
        "Institutions_Extracted", "Institutions_Network_Eligible",
    ])], max_institutions_per_paper, warnings) if participation else pd.DataFrame(columns=_PARTICIPATION))
    tables = {"summary": pd.DataFrame([{"Classification": system, **summary}]), "categories": categories,
              "annual": pd.DataFrame(annual), "participation": partners}
    metadata = {"classification": system, "classification_weight": "1 / distinct labels per paper",
                "distance": "1 − cosine of binary paper profiles across the classified corpus",
                "undated_papers": len(data) - sum(map(len, by_year.values())),
                "participation": participation, "max_institutions_per_paper": max_institutions_per_paper}
    if system == "WoS Categories":
        metadata["category_delimiters"] = "Semicolons and commas outside recognized WoS category names"
    return {"tables": tables, "warnings": warnings, "metadata": metadata}


def category_papers(data, *, system, categories, linked_tables=None):
    """Return original publication evidence for a category or intersection of categories."""
    labels, matrix = _assignments(data, linked_tables, system)
    if not categories or not set(categories).issubset(labels):
        raise ValueError("Select categories from the same classification system.")
    columns = [labels.index(name) for name in set(categories)]
    rows = matrix[:, columns].getnnz(axis=1) == len(columns)
    return data.loc[rows, data.columns.intersection([
        "Chronotome_ID", "Publication Year", "Title", "Source Title", "DOI",
    ])].reset_index(drop=True)
