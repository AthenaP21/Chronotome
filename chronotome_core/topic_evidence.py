"""Paper-level evidence behind topic agreement and co-occurrence matrices."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd


_MODELS = {
    "LDA": ("Dominant_Topic", "Topic_Distribution"),
    "NMF": ("NMF_Dominant_Topic", "NMF_Relative_Weights"),
}
_PAPER_COLUMNS = ("Title", "Publication Year", "DOI", "Authors", "Source Title")


def _columns(model: str) -> tuple[str, str]:
    if model not in _MODELS:
        raise ValueError("Choose LDA or NMF.")
    return _MODELS[model]


def topic_labels(descriptions: pd.DataFrame, model: str) -> dict[int, str]:
    """Keep distinct numeric IDs even when models give topics similar words."""
    _columns(model)
    labels = {0: f"{model} · Unassigned"}
    for topic, terms in descriptions[["Topic", "Top Terms"]].itertuples(index=False, name=None):
        words = [term.strip() for term in str(terms).split("|") if term.strip()][:3]
        labels[int(topic)] = f"{model} {int(topic)} · " + ", ".join(words)
    return labels


def _assignment_ids(data: pd.DataFrame, model: str) -> np.ndarray:
    column, _ = _columns(model)
    values = pd.to_numeric(data[column], errors="raise")
    assigned = values.dropna()
    if not (assigned.ge(1) & assigned.mod(1).eq(0)).all():
        raise ValueError(f"{model} dominant topic IDs must be positive integers.")
    return values.fillna(0).to_numpy(dtype=np.int64)


def agreement_counts(data: pd.DataFrame, lda_k: int, nmf_k: int) -> pd.DataFrame:
    """Cross-tabulate existing dominant assignments; 0 means unassigned on that axis."""
    lda, nmf = _assignment_ids(data, "LDA"), _assignment_ids(data, "NMF")
    if lda_k < 1 or nmf_k < 1 or (lda > lda_k).any() or (nmf > nmf_k).any():
        raise ValueError("Topic counts do not match the final dominant assignments.")
    counts = np.zeros((lda_k + 1, nmf_k + 1), dtype=np.int64)
    np.add.at(counts, (lda, nmf), 1)
    rows = [*range(1, lda_k + 1), *([0] if (lda == 0).any() else [])]
    cols = [*range(1, nmf_k + 1), *([0] if (nmf == 0).any() else [])]
    return pd.DataFrame(counts[np.ix_(rows, cols)], index=pd.Index(rows, name="LDA"), columns=pd.Index(cols, name="NMF"))


def _paper_rows(data: pd.DataFrame, positions: np.ndarray) -> pd.DataFrame:
    result = pd.DataFrame({
        column: data[column].iloc[positions].array for column in _PAPER_COLUMNS if column in data
    }, index=pd.RangeIndex(len(positions)))
    result.insert(0, "Paper", positions + 1)
    return result


def agreement_papers(data: pd.DataFrame, lda_topic: int, nmf_topic: int) -> pd.DataFrame:
    """Return records at a cross-model intersection, in original corpus order."""
    lda, nmf = _assignment_ids(data, "LDA"), _assignment_ids(data, "NMF")
    return _paper_rows(data, np.flatnonzero((lda == lda_topic) & (nmf == nmf_topic)))


def nmf_relative_weights(document_weights: np.ndarray, components: np.ndarray) -> np.ndarray:
    """Share of each paper's reconstructed term mass, invariant to rescaling W/H.

    Contribution of topic k to paper i is W[i,k] * sum(H[k,:]). Normalize
    these contributions within each paper. They are descriptive weights, not
    posterior probabilities. Zero-mass rows have no defined shares.
    """
    mass = document_weights * components.sum(axis=1, dtype=np.float64)
    row_mass = mass.sum(axis=1, keepdims=True)
    valid = np.isfinite(mass).all(axis=1, keepdims=True) & (row_mass > 0) & np.isfinite(row_mass)
    np.divide(mass, row_mass, out=mass, where=valid)
    mass[~valid.ravel()] = np.nan
    return mass


def _threshold(value: float) -> float:
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError("The topic co-occurrence threshold must be between 0 and 1.")
    return value


@dataclass(frozen=True)
class TopicWeights:
    """Valid document positions and their original-order, one-row-per-paper weights."""

    positions: np.ndarray
    weights: np.ndarray

    def counts(self, threshold: float) -> pd.DataFrame:
        threshold = _threshold(threshold)
        k = self.weights.shape[1]
        counts = np.zeros((k, k), dtype=np.int64)
        # Bound peak memory. Int64 avoids the overflow of bool/uint8 dot products.
        for start in range(0, len(self.weights), 4096):
            present = (self.weights[start:start + 4096] > threshold).astype(np.int64)
            counts += present.T @ present
        np.fill_diagonal(counts, 0)
        topics = pd.RangeIndex(1, k + 1, name="Topic")
        return pd.DataFrame(counts, index=topics, columns=topics)


def topic_weights(data: pd.DataFrame, model: str) -> TopicWeights:
    """Load retained simplex-valued evidence, excluding unassigned/invalid rows."""
    column, weights_column = _columns(model)
    if column not in data or weights_column not in data:
        raise ValueError(f"Final {model} topic weights are missing. Run automatic topic modeling first.")
    topic_ids = _assignment_ids(data, model)
    candidates = np.flatnonzero(topic_ids)
    valid_positions = np.empty_like(candidates)
    weights = None
    n = 0
    for pos, entry in zip(candidates, data[weights_column].iloc[candidates]):
        try:
            values = np.asarray(json.loads(entry) if isinstance(entry, str) else entry, dtype=np.float64)
        except (ValueError, TypeError):
            continue
        if values.ndim != 1 or not values.size or (values < 0).any() or not abs(values.sum() - 1) <= 1e-5:
            continue
        if weights is None:
            weights = np.empty((len(candidates), len(values)), dtype=np.float64)
        elif weights.shape[1] != len(values):
            raise ValueError(f"{model} weights have inconsistent dimensions. Rerun the final topic models.")
        if topic_ids[pos] <= len(values):
            valid_positions[n], weights[n] = pos, values
            n += 1
    return TopicWeights(valid_positions[:n], weights[:n] if weights is not None else np.empty((0, 0)))


def topic_pair_counts(data: pd.DataFrame, model: str, threshold: float) -> pd.DataFrame:
    """Count papers with two distinct topic weights strictly above the cutoff."""
    return topic_weights(data, model).counts(threshold)


def topic_pair_papers(data: pd.DataFrame, model: str, threshold: float,
                      topic_a: int, topic_b: int) -> pd.DataFrame:
    """Return exactly the papers counted by a cell, showing both unrounded weights."""
    threshold = _threshold(threshold)
    if topic_a == topic_b:
        raise ValueError("Select two different topics.")
    evidence = topic_weights(data, model)
    if min(topic_a, topic_b) < 1 or max(topic_a, topic_b) > evidence.weights.shape[1]:
        raise ValueError("The selected topics are not available in this model.")
    a, b = evidence.weights[:, topic_a - 1], evidence.weights[:, topic_b - 1]
    matches = np.flatnonzero((a > threshold) & (b > threshold))
    # Highest joint support first, with original paper order as tie-breaker.
    matches = matches[np.argsort(-np.minimum(a[matches], b[matches]), kind="stable")]
    papers = _paper_rows(data, evidence.positions[matches])
    papers[f"{model} {topic_a} weight"] = a[matches]
    papers[f"{model} {topic_b} weight"] = b[matches]
    return papers
