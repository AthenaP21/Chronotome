"""Explore unlinked institutions using publication metadata, not cited references."""

from __future__ import annotations

from collections import Counter, defaultdict
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .institutional_bibliometrics import _institution_list, _network_institutions
from .network_periods import publication_year
from .topic_evidence import _MODELS, topic_weights


_TEXT = ("Title", "Abstract", "Author Keywords", "Keywords Plus", "Scopus Indexed Keywords")


def _records(data, cutoff, maximum):
    """Keep row positions distinct from article IDs and pandas index labels."""
    if "Institutions_Extracted" not in data:
        raise ValueError("Resolve institutional affiliations before exploring partnerships.")
    eligible = data.get("Institutions_Network_Eligible")
    years = data.get("Publication Year")
    for i, cell in enumerate(data["Institutions_Extracted"].array):
        if cutoff is not None:
            year = publication_year(years.iat[i]) if years is not None else None
            if year is None or year > cutoff:
                continue
        credit = _institution_list(cell)
        names = credit if eligible is None else _network_institutions(eligible.iat[i], credit)
        yield i, credit, names if len(names) <= maximum else []


def institution_counts(data, *, cutoff_year=None, max_institutions_per_paper=50):
    """Eligible publications per institution, for the historical or current chooser."""
    return Counter(name for _, _, names in _records(data, cutoff_year, max_institutions_per_paper)
                   for name in names)


def _text(data, positions, fields):
    arrays = [data[field].array for field in fields]
    for i in positions:
        yield " ".join(str(a[i]) for a in arrays if isinstance(a[i], (list, tuple)) or pd.notna(a[i]))


def _cosines(incidence, vectors):
    """Cosine to one focal profile; never form an institution-by-institution matrix."""
    profiles = normalize(incidence @ vectors)
    if not profiles[0].nnz:
        return None, None
    score = (profiles @ profiles[0].T).toarray().ravel()
    score[profiles.getnnz(axis=1) == 0] = np.nan
    return score, profiles


def _profile_signals(data, positions, incidence, historical):
    # Corpus-wide preprocessing and topic assignments can incorporate future
    # vocabulary. Historical scores use only the original training metadata.
    fields = [f for f in _TEXT if f in data]
    if not historical and "Processed_Text" in data:
        fields = ["Processed_Text"]
    signals, features = {}, {}
    if fields:
        vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", dtype=np.float32)
        try:
            vectors = vectorizer.fit_transform(_text(data, positions, fields))
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
        else:
            cosine, profiles = _cosines(incidence, vectors)
            if cosine is not None:
                signals["TF-IDF cosine"] = cosine
                features["Term"] = (profiles, vectorizer.get_feature_names_out())
    if not historical:
        for model, (column, weights) in _MODELS.items():
            if column not in data:
                continue
            if weights in data:
                assigned = topic_weights(data[[column, weights]].iloc[positions], model)
                if not len(assigned.positions):
                    continue
                # L2 normalization of a sum gives the same direction as a mean.
                cosine, profiles = _cosines(incidence[:, assigned.positions], csr_matrix(assigned.weights))
                labels = np.arange(1, assigned.weights.shape[1] + 1)
            else:
                ids = pd.to_numeric(data[column].iloc[positions], errors="coerce")
                valid = (ids.gt(0) & ids.mod(1).eq(0)).fillna(False)
                codes, labels = pd.factorize(ids[valid], sort=True)
                if not len(labels):
                    continue
                votes = csr_matrix((np.ones(len(codes)), (np.flatnonzero(valid), codes)),
                                   shape=(len(positions), len(labels)))
                cosine, profiles = _cosines(incidence, votes)
            if cosine is not None:
                signals[f"{model} cosine"] = cosine
                features[model] = (profiles, labels.astype(int))
    return fields, signals, features


def _backtest(data, focus, cutoff, maximum, ranked, popularity):
    """Score only after both shortlists are fixed; later labels cannot feed ranking."""
    size = len(ranked)
    lists = {"Metadata": ranked, "Popularity": popularity[:size]}
    selected = set(ranked).union(lists["Popularity"])
    observed, future = defaultdict(list), 0
    for i, _, names in _records(data, None, maximum):
        year = publication_year(data["Publication Year"].iat[i])
        if year is None or year <= cutoff:
            continue
        future += 1
        if focus in names:
            for other in selected.intersection(names):
                observed[other].append(i)
    if not future:
        raise ValueError("Choose a cutoff with dated papers after it.")
    rows = []
    for method, candidates in lists.items():
        for rank, name in enumerate(candidates, 1):
            papers = observed[name]
            rows.append({"Ranking": method, "Rank": rank, "Institution": name,
                         "Later shared papers": len(papers),
                         "First shared year": min((publication_year(data["Publication Year"].iat[i])
                                                    for i in papers), default=None)})
    return pd.DataFrame(rows), pd.DataFrame([
        {"Ranking": method, "K": size, "New links": (hits := sum(bool(observed[n]) for n in candidates)),
         "Precision at K": hits / size if size else np.nan}
        for method, candidates in lists.items()
    ])


def discover_partnerships(data: pd.DataFrame, institution: str, *, min_papers: int = 2,
                          top_k: int = 10, cutoff_year: int | None = None,
                          max_institutions_per_paper: int = 50) -> dict:
    """Rank possible research overlaps for a single institution, not probabilities.

    All credited co-publications veto a candidate, even an excluded consortium
    or credit-only address. Only independent, network-eligible affiliations
    support profiles and shared-partner evidence. An optional cutoff excludes
    undated papers and uses later papers only for retrospective evaluation.
    """
    for option in (min_papers, top_k, max_institutions_per_paper):
        if not isinstance(option, Integral) or isinstance(option, bool) or option < 1:
            raise ValueError("Paper, suggestion and consortium limits must be positive integers.")
    if cutoff_year is not None and (not isinstance(cutoff_year, Integral) or publication_year(cutoff_year) is None):
        raise ValueError("Choose a valid cutoff year.")
    if top_k > 100:
        raise ValueError("Choose at most 100 suggestions.")
    counts, excluded, neighbors, by_paper = Counter(), set(), set(), {}
    for i, credit, names in _records(data, cutoff_year, max_institutions_per_paper):
        if institution in credit:
            excluded.update(credit)
        if names:
            counts.update(names)
            by_paper[i] = names
            if institution in names:
                neighbors.update(names)
    if not counts[institution]:
        raise ValueError("No eligible papers for the chosen institution and years.")
    neighbors.discard(institution)
    candidates = sorted((n for n, count in counts.items() if count >= min_papers and n not in excluded),
                        key=lambda n: (-counts[n], n))
    names = [institution, *candidates]
    ids = {n: i for i, n in enumerate(names)}
    positions, rows, columns = [], [], []
    # Only the degrees of focal neighbors enter resource allocation.
    partners = defaultdict(set)
    for i, members in by_paper.items():
        for bridge in neighbors.intersection(members):
            partners[bridge].update(members)
        active = [ids[n] for n in members if n in ids]
        if active:
            rows.extend(active)
            columns.extend([len(positions)] * len(active))
            positions.append(i)
    del by_paper
    incidence = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)),
                           shape=(len(names), len(positions)))
    fields, signals, features = _profile_signals(data, positions, incidence, cutoff_year is not None)
    ra = np.zeros(len(names))
    shared = Counter()
    for bridge in sorted(partners):
        network = partners[bridge]
        network.discard(bridge)
        for name in network:
            if name in ids:
                ra[ids[name]] += 1 / len(network)
                shared[name] += 1

    scores = pd.DataFrame({"Institution": names, "Papers": [counts[n] for n in names],
                           "Common partners": [shared[n] for n in names],
                           "Resource allocation": ra, **signals})
    components = [ra / (1 + ra)] if neighbors else []
    if "TF-IDF cosine" in signals:
        components.append(signals["TF-IDF cosine"])
    topic_columns = [c for c in signals if c in ("LDA cosine", "NMF cosine")]
    if topic_columns:
        components.append(scores[topic_columns].mean(axis=1).to_numpy())
    # No credit for absent evidence. Keep unavailable raw cosines missing.
    scores.insert(1, "Overlap score", np.nan_to_num(components).mean(axis=0) if components else 0.0)
    ranking = scores.iloc[1:].loc[lambda t: t["Overlap score"] > 0].sort_values(
        ["Overlap score", "Institution"], ascending=[False, True], ignore_index=True,
    ).head(top_k)
    ranked = ranking["Institution"].tolist()
    details = []
    for name in ranked:
        for bridge in sorted(partners):
            if name in partners[bridge]:
                details.append((name, "Common partner", bridge, 1 / len(partners[bridge])))
        for kind, (profiles, labels) in features.items():
            overlap = profiles[ids[name]].multiply(profiles[0]).tocoo()
            items = sorted(zip(overlap.data, overlap.col), key=lambda x: (-x[0], x[1]))
            for value, j in (items[:20] if kind == "Term" else items):
                details.append((name, kind, str(labels[j]), float(value)))
    tables = {"suggestions": ranking, "evidence": pd.DataFrame(
        details, columns=["Institution", "Signal", "Shared item", "Contribution to signal"])}
    if cutoff_year is not None:
        tables["later_links"], tables["backtest"] = _backtest(
            data, institution, cutoff_year, max_institutions_per_paper, ranked, candidates)
    return {"tables": tables, "metadata": {
        "institution": institution, "cutoff_year": cutoff_year, "max_institutions_per_paper": max_institutions_per_paper,
        "min_papers": min_papers, "top_k": top_k, "candidate_count": len(candidates),
        "prior_partners_excluded": len(excluded - {institution}), "focal_papers": counts[institution],
        "text_fields": fields, "signals": list(signals), "network_signal": bool(neighbors),
    }}


def partnership_papers(data: pd.DataFrame, result: dict, candidate: str) -> pd.DataFrame:
    """Retrieve original profile papers on demand, with their matching signals."""
    meta = result["metadata"]
    if candidate not in set(result["tables"]["suggestions"]["Institution"]):
        raise ValueError("Choose an institution in the current shortlist.")
    focus = meta["institution"]
    evidence = result["tables"]["evidence"]
    shared = {kind: set(rows["Shared item"]) for kind, rows in
              evidence[evidence["Institution"] == candidate].groupby("Signal")}
    positions, institutions, bridges = [], [], []
    for i, credit, names in _records(data, meta["cutoff_year"], meta["max_institutions_per_paper"]):
        if focus in credit and candidate in credit:
            raise ValueError("The pair already has a shared paper. Regenerate suggestions for this dataset.")
        if focus in names or candidate in names:
            positions.append(i)
            institutions.append(focus if focus in names else candidate)
            bridges.append("; ".join(sorted(shared.get("Common partner", set()).intersection(names))))
    papers = pd.DataFrame({"Institution": institutions, "Paper": np.array(positions) + 1})
    for field in ("Chronotome_ID", "Publication Year", "Title", "DOI", "Source Title", "Affiliations"):
        if field in data:
            papers[field] = data[field].iloc[positions].array
    papers["Common partners"] = bridges
    analyzer = TfidfVectorizer(stop_words="english").build_analyzer()
    terms = shared.get("Term", set())
    papers["Shared terms"] = [
        "; ".join(sorted(terms.intersection(analyzer(text))))
        for text in _text(data, positions, meta["text_fields"])
    ]
    for model, (column, weights) in _MODELS.items():
        if model in shared:
            if weights in data:
                assigned = topic_weights(data[[column, weights]].iloc[positions], model)
                for topic in sorted(map(int, shared[model])):
                    papers.loc[assigned.positions, f"{model} {topic} weight"] = assigned.weights[:, topic - 1]
            else:
                ids = pd.to_numeric(data[column].iloc[positions], errors="coerce")
                papers[f"Shared {model} topic"] = ids.where(ids.isin(map(int, shared[model]))).array
    return papers
