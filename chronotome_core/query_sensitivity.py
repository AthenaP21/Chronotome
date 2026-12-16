"""Paired lexical comparisons: change the exclusion rule, not the corpus."""

from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .lexical_stats import iter_ngrams


def _measure(runs, missing, shortlist):
    """Recount terms below a reporting threshold and accumulate short, binary link blocks."""
    tf, df = Counter(), Counter()
    indices = {term: i for i, term in enumerate(shortlist)}
    links = np.zeros((len(indices), len(indices)), dtype=np.int64)
    rows, cols = [], []
    for row, segments in enumerate(runs):
        hits, seen = set(), set()
        for term in iter_ngrams(segments):
            if term in missing:
                tf[term] += 1
                seen.add(term)
            if term in indices:
                hits.add(indices[term])
        df.update(seen)
        rows.extend([row % 1024] * len(hits))
        cols.extend(hits)
        if row % 1024 == 1023 or row == len(runs) - 1:
            if cols:
                binary = csr_matrix((np.ones(len(cols), dtype=np.int64), (rows, cols)),
                                    shape=(1024, len(indices)))
                links += (binary.T @ binary).toarray()
                rows.clear()
                cols.clear()
    return tf, df, links


def query_sensitivity_tables(baseline, conditioned):
    """Compare every term eligible in either run; links use a fixed, bounded vocabulary."""
    before, after = (r["tables"]["combined_ngram_frequency"].set_index("ngram")
                     for r in (baseline, conditioned))
    documents = len(baseline["data"])
    if not documents or documents != len(conditioned["data"]):
        raise ValueError("Query sensitivity requires the same nonempty corpus in both runs.")
    vocab = before.index.union(after.index, sort=False)
    def top(table):
        # Stable alphabetical tie-breaker, independent of the word cloud ranking.
        return table.sort_index().nlargest(30, "document_frequency").index if len(table) else ()

    shortlist = sorted(set(top(before)) | set(top(after)))
    terms = pd.DataFrame(index=vocab)
    adjacency = []
    for tag, table, result in (("before", before, baseline), ("after", after, conditioned)):
        missing = set(vocab.difference(table.index))
        tf, df, links = _measure(result["data"]["Lexical_Segments"], missing, shortlist)
        adjacency.append(links)
        terms[f"eligible_{tag}"] = vocab.isin(table.index)
        for label, column, observed in (("tf", "count", tf), ("df", "document_frequency", df)):
            values = table[column].reindex(vocab)
            if missing:
                values = values.fillna(pd.Series(observed, dtype="int64"))
            terms[f"{label}_{tag}"] = values.fillna(0).astype("int64")
        terms[f"prevalence_{tag}_pct"] = terms[f"df_{tag}"] * (100.0 / documents)
    for metric in ("tf", "df"):
        terms[f"{metric}_change"] = terms[f"{metric}_after"] - terms[f"{metric}_before"]
    terms["prevalence_change_pp"] = terms["df_change"] * (100.0 / documents)
    terms = terms.rename_axis("ngram").reset_index().sort_values(
        ["df_change", "tf_change", "ngram"], ascending=[True, True, True], ignore_index=True,
    )
    a, b = adjacency
    i, j = np.nonzero(np.triu((a > 0) | (b > 0), 1))
    labels = np.asarray(shortlist, dtype=object)
    links = pd.DataFrame({"term_1": labels[i], "term_2": labels[j],
                          "papers_before": a[i, j], "papers_after": b[i, j],
                          "change": b[i, j] - a[i, j]}).sort_values(
                              ["change", "term_1", "term_2"], ignore_index=True)
    summary = pd.DataFrame([{
        "papers": documents, "eligible_terms_before": len(before), "eligible_terms_after": len(after),
        "eligible_in_both": len(before.index.intersection(after.index)), "terms_in_link_comparison": len(labels),
        "observed_links_before": int((a[i, j] > 0).sum()), "observed_links_after": int((b[i, j] > 0).sum()),
        "links_with_changed_paper_counts": int((a[i, j] != b[i, j]).sum()),
    }])
    return {"query_sensitivity_terms": terms, "query_sensitivity_links": links, "query_sensitivity_summary": summary}
