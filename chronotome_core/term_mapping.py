# ==============================================================================
# TERM MAP TOOLKIT: co-occurrence network, VOS map, VOSviewer files, figure
# ------------------------------------------------------------------------------
# 1) build_term_network(): counts Chronotome words/ngrams with binary or
#    frequency-product link counting (see the documented equivalence limits).
# 2) create_vos_map(): association strength normalization, VOS layout and
#    VOS clustering with VOSviewer defaults (uses the VOS engine cell).
# 3) export_vosviewer(): VOSviewer map and network files, VOSviewer Online JSON.
# 4) plot_vos_network(): network visualization with the drawing rules of
#    VOSviewer Online (utils/variables.js, utils/drawing.js and
#    store/visualization/index.js in https://github.com/neesjanvaneck/VOSviewer-Online).
#    Cluster colors default to Cividis, with Okabe–Ito and VOSviewer alternatives.
#
# Third-party material in this cell:
# - Drawing constants used by plot_vos_network() are ported from
#   VOSviewer Online, Copyright (c) 2021-2024 Centre for Science and Technology
#   Studies (CWTS), Leiden University, under the MIT License below.
# - The sRGB to CIELAB conversion (_to_lab, _from_lab) is ported from d3-color
#   3.1.0, Copyright 2010-2022 Mike Bostock, under the ISC License below.
# - _ROBOTO_ADVANCE holds character widths measured from the Roboto typeface
#   (Google, open font license). No font file is included.
#
# MIT License (VOSviewer Online)
#
# Copyright (c) 2021-2024 Centre for Science and Technology Studies (CWTS), Leiden University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# ISC License (d3-color)
#
# Copyright 2010-2022 Mike Bostock
#
# Permission to use, copy, modify, and/or distribute this software for any purpose
# with or without fee is hereby granted, provided that the above copyright notice
# and this permission notice appear in all copies.
#
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
# REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
# FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
# INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
# OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
# TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
# THIS SOFTWARE.
#
# ==============================================================================
import json
import io
import zipfile
from collections import Counter
from collections.abc import Mapping
from colorsys import hls_to_rgb, rgb_to_hls
from functools import lru_cache
from itertools import islice
from numbers import Integral, Real

from .vos_engine import (
    NUMBA_AVAILABLE, VOSNetwork, identify_components, normalize_network,
    run_leiden, run_vos_layout,
)
from .descriptive_bibliometrics import add_internal_mncs
from .export import dataframe_csv, figure_pdf, figure_png, figure_svg, release_figures
from .concepts import prepare_concepts
from .lexical_stats import phrase_words
from .map_term_sources import KEYWORD_FIELDS, TERM_SOURCE_LABELS, document_source, raw_field_fragments, resolve_map_thesaurus

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colormaps, font_manager, patheffects
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.image import AxesImage
from matplotlib.patches import Circle
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from sklearn.feature_extraction.text import CountVectorizer


# ------------------------------------------------------------------------------
# 1) Co-occurrence network of terms
# ------------------------------------------------------------------------------
def build_term_network(texts, min_occurrences=10, max_doc_share=0.90, n_terms=None,
                       ngram_range=(1, 1), counting="binary",
                       token_pattern=r"(?u)\b\w[\w-]*\w\b",
                       years=None, citations=None, normalized_citations=None):
    """Build frequency-ranked term links and preserve undefined document scores.

    Binary links count documents containing both terms. Full links sum products
    of within-document term frequencies; this is a documented Chronotome rule,
    not a claim of equivalence to VOSviewer's closed text-mining implementation.
    """
    settings = resolve_term_map_config({
        "min_occurrences": min_occurrences, "max_doc_share": max_doc_share,
        "n_terms": n_terms, "ngram_range": ngram_range, "counting": counting,
        "token_pattern": token_pattern,
    })
    texts = pd.Series(texts, dtype=object).reset_index(drop=True)
    if texts.empty or not any(next(raw_field_fragments(text), None) is not None for text in texts):
        raise ValueError("No non-empty text is available for a term map. Check the selected text field and preprocessing.")
    vectorizer_options = {"ngram_range": settings["ngram_range"], "token_pattern": settings["token_pattern"]}
    analyze = CountVectorizer(**vectorizer_options).build_analyzer()
    return _count_document_links(
        lambda: ((term for part in raw_field_fragments(text) for term in analyze(part)) for text in texts),
        len(texts), settings,
        years=years, citations=citations, normalized_citations=normalized_citations,
    )


def _minimum_count(n_documents, settings):
    threshold = settings["min_occurrences"]
    if threshold is None:
        threshold = min(n_documents, max(5, int(n_documents * 0.01)))
    return threshold


def _count_document_links(document_factory, n_documents, settings, *, years, citations, normalized_citations):
    """Choose terms first, then multiply blocks with only the retained columns."""
    threshold = _minimum_count(n_documents, settings)
    counting, n_terms = settings["counting"], settings["n_terms"]
    frequencies: Counter[str] = Counter()
    documents: Counter[str] = Counter()
    nonempty = 0
    # Rank the vocabulary first. Retain term counts, not a corpus-wide matrix
    # that could hold millions of entries which the term limit will discard.
    for terms_in_document in document_factory():
        document_terms = Counter(terms_in_document)
        nonempty += bool(document_terms)
        documents.update(document_terms.keys())
        if len(documents) > MAX_CANDIDATE_TERMS:
            raise ValueError(
                f"More than {MAX_CANDIDATE_TERMS:,} candidate terms were found. "
                "Choose a shorter text field or reduce the maximum n-gram length."
            )
        if counting == "full":
            frequencies.update(document_terms)
    if not documents:
        raise ValueError("No terms remain for mapping. Check the token pattern, text field, and preprocessing exclusions.")
    if counting == "binary":
        frequencies = documents
    terms = np.asarray(sorted(documents))
    occurrences = np.fromiter((frequencies[term] for term in terms), dtype=np.int64, count=len(terms))
    document_frequency = np.fromiter((documents[term] for term in terms), dtype=np.int64, count=len(terms))
    del frequencies, documents
    status = np.full(len(terms), "selected", dtype=object)
    status[occurrences < threshold] = "below_min_occurrences"
    status[document_frequency > settings["max_doc_share"] * n_documents] = "above_max_doc_share"
    keep = np.flatnonzero(status == "selected")
    if n_terms is not None and len(keep) > n_terms:
        ranked = sorted(keep, key=lambda j: (-occurrences[j], terms[j]))
        status[ranked[n_terms:]] = "outside_term_limit"
        keep = np.asarray(ranked[:n_terms], dtype=np.int64)
    if len(keep) > MAX_TERM_MAP_TERMS:
        raise ValueError(f"{len(keep):,} terms remain. Limit the map to {MAX_TERM_MAP_TERMS:,} terms or raise the minimum occurrence count.")
    keep.sort()
    if not len(keep):
        raise ValueError("No terms meet the selection thresholds. Lower minimum occurrences or raise maximum document share.")
    chosen_terms = terms[keep].tolist()
    vectorizer = CountVectorizer(analyzer=lambda tokens: tokens, vocabulary=chosen_terms, binary=counting == "binary")
    def document_values(values, name):
        series = pd.to_numeric(pd.Series(values).reset_index(drop=True), errors="coerce")
        if len(series) != n_documents:
            raise ValueError(f"{name} must contain one value for each of the {n_documents} documents.")
        return series.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float, na_value=np.nan, copy=True)
    score_inputs = {}
    yrs = document_values(years, "years") if years is not None else None
    cits = document_values(citations, "citations") if citations is not None else None
    if yrs is not None:
        yrs[yrs <= 0] = np.nan
        score_inputs["Avg. pub. year"] = yrs
    if cits is not None:
        cits[cits < 0] = np.nan
        score_inputs["Avg. citations"] = cits
    if normalized_citations is not None:
        norm = document_values(normalized_citations, "normalized_citations")
        norm[norm < 0] = np.nan
        score_inputs["Avg. norm. citations"] = norm
    elif yrs is not None and cits is not None:
        scored, _, _ = add_internal_mncs(pd.DataFrame({"Publication Year": yrs, "Cited by": cits}))
        score_inputs["Avg. norm. citations"] = scored["MNCS"].to_numpy(dtype=float)

    totals = {name: np.zeros(len(keep)) for name in score_inputs}
    coverage = {name: np.zeros(len(keep), dtype=np.int64) for name in score_inputs}
    docs = iter(document_factory())
    co = None
    for start in range(0, n_documents, 256):
        size = min(256, n_documents - start)
        counts = vectorizer.transform(islice(docs, size))
        product = counts.T @ counts
        co = product if co is None else co + product
        if counting == "full":
            counts.data.fill(1)
        for name, values in score_inputs.items():
            block = values[start:start + size]
            valid = np.isfinite(block)
            present = counts[valid]
            totals[name] += np.asarray(present.T @ block[valid]).ravel()
            coverage[name] += np.asarray(present.sum(axis=0)).ravel()
    co = co.tocoo()
    if np.any(co.data < 0):
        raise ValueError("Term-frequency multiplication overflowed; use binary counting or shorter input text.")
    upper = co.row < co.col
    scores = {name: np.divide(total, coverage[name], out=np.full(len(keep), np.nan), where=coverage[name] > 0)
              for name, total in totals.items()}
    return {
        "terms": chosen_terms, "occurrences": occurrences[keep],
        "source": co.row[upper], "target": co.col[upper], "strength": co.data[upper].astype(np.float64),
        "counting": counting, "n_documents": n_documents, "n_nonempty_documents": nonempty,
        "min_occurrences": int(threshold), "scores": scores, "score_coverage": coverage,
        "selection": pd.DataFrame({"term": terms, "occurrences": occurrences, "documents": document_frequency,
                                   "document_prevalence_pct": 100 * document_frequency / n_documents,
                                   "status": status}),
    }


# ------------------------------------------------------------------------------
# 2) VOS map: normalization, layout, clustering (VOSviewer defaults)
# ------------------------------------------------------------------------------
def create_vos_map(term_net, normalization="association_strength", attraction=2, repulsion=1,
                   resolution=1.0, min_cluster_size=1, merge_small_clusters=True,
                   largest_component_only=True, layout_random_starts=1,
                   clustering_random_starts=10, clustering_iterations=10,
                   randomness=0.01, seed=0, layout_max_iterations=1000):
    """Apply the ported VOS layout and Leiden clustering to a term network.

    Returns {"items": map table, "links": network table, "info": parameters}.
    Item ids follow the alphabetical order of the terms, and cluster 1 is the
    largest cluster, as in VOSviewer map files.
    """
    labels = list(term_net["terms"])
    occurrences = np.asarray(term_net["occurrences"], dtype=float)
    src = np.asarray(term_net["source"], dtype=np.int64)
    dst = np.asarray(term_net["target"], dtype=np.int64)
    strength = np.asarray(term_net["strength"], dtype=float)
    scores = {k: np.asarray(v, dtype=float) for k, v in term_net.get("scores", {}).items()}

    n = len(labels)
    original_n = n
    original_links = len(strength)
    if n < 3:
        raise ValueError("Fewer than three terms remain. Lower the minimum occurrence count or raise the maximum document share.")
    if not np.all(np.isfinite(strength)) or np.any(strength <= 0):
        raise ValueError("Network links must have finite positive strengths.")
    if len(strength) == 0:
        raise ValueError("The selected terms never co-occur. Broaden the text fields or adjust term selection.")
    if n > MAX_TERM_MAP_TERMS:
        raise ValueError(f"Maps are limited to {MAX_TERM_MAP_TERMS} selected terms in this environment.")
    network = VOSNetwork.from_edge_list(n, src, dst, strength)
    components, n_components = identify_components(network)
    keep = np.arange(n)
    if largest_component_only and n_components > 1:
        keep = np.flatnonzero(components == 0)
        remap = -np.ones(n, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        inside = (remap[src] >= 0) & (remap[dst] >= 0)
        src, dst, strength = remap[src[inside]], remap[dst[inside]], strength[inside]
        labels = [labels[i] for i in keep]
        occurrences = occurrences[keep]
        scores = {k: v[keep] for k, v in scores.items()}
        n = len(labels)
        network = VOSNetwork.from_edge_list(n, src, dst, strength)
    if n < 3:
        raise ValueError("The largest connected component has fewer than three terms. Adjust term selection or include all components.")

    if normalization == "linlog_modularity":
        layout_net = network  # node weights = total link strength, raw link strengths
        cluster_net = network
        total_link_strength = network.edge_weights.sum() / 2
        cluster_resolution = resolution / (2 * total_link_strength)  # modularity
    else:
        layout_net = normalize_network(network, normalization)
        cluster_net = layout_net
        cluster_resolution = resolution

    x, y, layout_quality = run_vos_layout(layout_net, attraction=attraction, repulsion=repulsion,
                                          n_random_starts=layout_random_starts, seed=seed,
                                          max_n_iterations=layout_max_iterations)
    clusters, n_clusters, clustering_quality = run_leiden(
        cluster_net, resolution=cluster_resolution, n_iterations=clustering_iterations,
        randomness=randomness, n_random_starts=clustering_random_starts, seed=seed,
        min_cluster_size=min_cluster_size, merge_small_clusters=merge_small_clusters)

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("The terms could not be positioned on the map. Try mapping only the largest connected component.")

    def as_int_if_whole(values):
        values = np.asarray(values, dtype=float)
        return values.astype(np.int64) if np.all(values == np.round(values)) else values

    n_links = np.bincount(np.concatenate([src, dst]), minlength=n)
    tls = np.bincount(np.concatenate([src, dst]), weights=np.concatenate([strength, strength]), minlength=n)
    occurrences, tls, strength = as_int_if_whole(occurrences), as_int_if_whole(tls), as_int_if_whole(strength)
    items = pd.DataFrame({
        "id": np.arange(1, n + 1),
        "label": labels,
        "x": x,
        "y": y,
        "cluster": np.where(clusters >= 0, clusters + 1, 0),
        "weight<Links>": n_links,
        "weight<Total link strength>": tls,
        "weight<Occurrences>": occurrences,
    })
    for name, values in scores.items():
        items[f"score<{name}>"] = values
    links = pd.DataFrame({"source_id": src + 1, "target_id": dst + 1, "strength": strength})
    links = links.sort_values(["source_id", "target_id"]).reset_index(drop=True)
    info = {
        "normalization": normalization, "attraction": attraction, "repulsion": repulsion,
        "resolution": resolution, "min_cluster_size": min_cluster_size,
        "merge_small_clusters": merge_small_clusters, "seed": seed,
        "n_clusters": int(n_clusters), "layout_quality": float(layout_quality),
        "clustering_quality_before_size_filter": float(clustering_quality), "counting": term_net.get("counting"),
        "selected_terms": original_n, "mapped_terms": n, "components_before_selection": int(n_components),
        "terms_removed_by_component_selection": original_n - n,
        "links_before_component_selection": original_links, "mapped_links": len(links),
        "largest_component_only": bool(largest_component_only),
        "layout_random_starts": layout_random_starts, "layout_max_iterations": layout_max_iterations,
        "clustering_random_starts": clustering_random_starts, "clustering_iterations": clustering_iterations,
        "randomness": randomness,
    }
    return {"items": items, "links": links, "info": info}


# ------------------------------------------------------------------------------
# 3) Export: VOSviewer map + network files, VOSviewer Online JSON
# ------------------------------------------------------------------------------
VOSVIEWER_CREDIT = (
    "VOSviewer was developed by Nees Jan van Eck and Ludo Waltman at CWTS, Leiden University. "
    "https://doi.org/10.1007/s11192-009-0146-3"
)


def _vos_map_text(items):
    """Write one item per line. VOSviewer also treats commas and semicolons as delimiters."""
    columns = ["id", "label", "x", "y"]
    if items["cluster"].gt(0).any():
        columns.append("cluster")
    columns.extend(c for c in items if c.startswith("weight<") or (c.startswith("score<") and items[c].notna().any()))
    lines = ["\t".join(columns)]
    for row in items[columns].to_dict("records"):
        label = row["label"]
        if any(c in label for c in ',;"'):
            row["label"] = '"' + label.replace('"', '""') + '"'
        if row.get("cluster") == 0:
            row["cluster"] = None
        lines.append("\t".join("" if pd.isna(row[c]) else str(row[c]) for c in columns))
    return ("\n".join(lines) + "\n").encode("utf-8")


def export_vosviewer(vos_map, prefix="vos_term_map", cluster_colors="chronotome", saturation=1.0):
    """Return desktop map/network and Online JSON as in-memory bytes.

    Undefined scores are blank in the map and omitted from Online item scores.
    No file is written and no information is sent to an external service.
    """
    items = vos_map["items"].copy()
    links = vos_map["links"][["source_id", "target_id", "strength"]]
    ids = items["id"]
    if (ids.empty or not ids.is_unique or ids.isna().any() or not pd.api.types.is_integer_dtype(ids)
            or not np.isfinite(items[["x", "y"]].to_numpy(dtype=float)).all()):
        raise ValueError("Each term needs a unique numeric ID and two finite map coordinates.")
    if not items["cluster"].isin(range(1001)).all():
        raise ValueError("VOSviewer cluster numbers must be between 1 and 1000, or unassigned.")
    items["cluster"] = items["cluster"].astype(int)
    items["label"] = items["label"].str.replace(r"[\t\r\n]+", " ", regex=True).str.strip()
    if items["label"].isna().any() or items["label"].eq("").any():
        raise ValueError("Every term needs a label.")
    if any(not pd.api.types.is_integer_dtype(links[col]) or not links[col].isin(ids).all()
           for col in ("source_id", "target_id")) or links["source_id"].eq(links["target_id"]).any():
        raise ValueError("Each network link must join two different IDs in the VOSviewer map.")
    if not (np.isfinite(links["strength"]) & links["strength"].gt(0)).fillna(False).all():
        raise ValueError("VOSviewer link strengths must be finite and positive.")
    files = {
        f"{prefix}_map.txt": _vos_map_text(items),
        f"{prefix}_network.txt": links.to_csv(sep="\t", index=False, header=False).encode("utf-8"),
    }
    def clean(value):
        value = float(value)
        return int(value) if value.is_integer() else value
    json_items = []
    for row in items.to_dict("records"):
        item = {"id": int(row["id"]), "label": row["label"],
                "x": float(row["x"]), "y": float(row["y"])}
        if int(row["cluster"]) > 0:
            item["cluster"] = int(row["cluster"])
        item["weights"] = {key[7:-1]: clean(value) for key, value in row.items()
                           if key.startswith("weight<") and np.isfinite(float(value))}
        item["scores"] = {key[6:-1]: clean(value) for key, value in row.items()
                          if key.startswith("score<") and pd.notna(value) and np.isfinite(float(value))}
        json_items.append(item)
    json_links = [{"source_id": int(a), "target_id": int(b), "strength": clean(strength)}
                  for a, b, strength in links[["source_id", "target_id", "strength"]].itertuples(index=False)]
    result = {"network": {"items": json_items, "links": json_links},
              "info": {"title": "Chronotome term co-occurrence map", "description": VOSVIEWER_CREDIT}}
    n_clusters = int(items["cluster"].max()) if len(items) else 0
    if n_clusters:
        result["config"] = {"color_schemes": {"cluster_colors": [
            {"cluster": i + 1, "color": color}
            for i, color in enumerate(resolve_cluster_colors(cluster_colors, n_clusters, saturation))]}}
    files[f"{prefix}.json"] = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return files


# ------------------------------------------------------------------------------
# 4) Network visualization (VOSviewer Online drawing rules)
# ------------------------------------------------------------------------------
VOSVIEWER_PALETTE = ["#d62728", "#2ca02c", "#1f77b4", "#bcbd22", "#9467bd", "#17becf",
                      "#ff7f0e", "#8c564b", "#e377c2", "#ff9896", "#98df8a", "#aec7e8",
                      "#dbdb8d", "#c5b0d5", "#9edae5", "#ffbb78", "#c49c94", "#f7b6d2"]
VOS_NO_CLUSTER_COLOR = "#bfbfbf"
TERM_MAP_PALETTES = {
    "chronotome": "Cividis",
    "okabe_ito": "Okabe–Ito",
    "vosviewer": "VOSviewer",
}
OKABE_ITO_PALETTE = (
    "#0072b2", "#e69f00", "#009e73", "#cc79a7", "#d55e00", "#56b4e9", "#f0e442", "#000000",
)


def chronotome_cluster_colors(n_clusters):
    """Chronotome cluster colors: the Cividis colormap from navy to gold.

    Same rule as the community networks of Section 32: n colors sampled evenly
    between 0.10 and 0.90 of Cividis (0.60 for a single cluster). Cluster 1,
    the largest, is navy. Up to 4 clusters stay easy to tell apart (smallest
    OKLab difference between any two colors: 57.6, 28.0 and 18.1 for 2, 3 and 4
    clusters, 13.5 for 5). Cividis keeps these differences for readers with
    red-green color vision deficiency.
    """
    cmap = colormaps["cividis"]
    points = [0.60] if n_clusters == 1 else np.linspace(0.10, 0.90, max(int(n_clusters), 0))
    return [to_hex(cmap(p)) for p in points]


def resolve_cluster_colors(palette, n_clusters, saturation=1.0):
    """Hex colors for clusters 1 to n_clusters.

    Use a named palette or supply a list of colors. Named qualitative
    palettes repeat when there are more clusters than colors. Clusters
    beyond the end of a custom list are drawn in VOSviewer's neutral gray.
    Saturation scales each color's HSL saturation while retaining lightness.
    """
    if palette is None:
        palette = "chronotome"
    if isinstance(palette, str):
        name = palette.lower()
        if name == "chronotome":
            colors = chronotome_cluster_colors(n_clusters)
        elif name in {"okabe_ito", "vosviewer"}:
            base = OKABE_ITO_PALETTE if name == "okabe_ito" else VOSVIEWER_PALETTE
            colors = [base[i % len(base)] for i in range(n_clusters)]
        else:
            raise ValueError("Unknown cluster palette: " + palette)
    else:
        colors = [to_hex(color) for color in palette[:n_clusters]]
        colors.extend([VOS_NO_CLUSTER_COLOR] * (n_clusters - len(colors)))
    if saturation == 1.0:
        return colors
    adjusted = []
    for color in colors:
        hue, lightness, original_saturation = rgb_to_hls(*to_rgb(color))
        adjusted.append(to_hex(hls_to_rgb(hue, lightness, original_saturation * saturation)))
    return adjusted

# Visualization constants of VOSviewer Online (pixels at scale 1)
_CANVAS_MARGIN = 40
_CIRCLE_MIN_DIAMETER = 5
_CIRCLE_AVG_DIAMETER = 20
_LINE_MIN_WIDTH = 0.1
_LINE_AVG_WIDTH = 0.9
_LABEL_MIN_FONT_SIZE = 9
_LABEL_FONT_SCALING = 4
_CIRCLE_ALPHA = 0.96
_LINE_LIGHTENING = 0.25
_CURVATURE = 0.26
_PT_PER_PX = 0.72  # figure dpi 100: 1 px = 0.72 pt
_LETTER_SPACING = 0.05  # em, VOSviewer Online label letter spacing

# Advance widths (in em) of Roboto, the label font of VOSviewer Online.
# Used alongside actual font measurements for conservative label clearance.
_ROBOTO_CHARS = (' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`'
                 'abcdefghijklmnopqrstuvwxyz{|}~áàâäãåçéèêëíìîïñóòôöõúùûüýÿæœßøÁÉÍÓÚÑÇÖÜ–—’“”…·°')
_ROBOTO_ADVANCE = dict(zip(_ROBOTO_CHARS, (
    0.24756, 0.25732, 0.31982, 0.61572, 0.56152, 0.73242, 0.62158, 0.17432, 0.3418, 0.34766,
    0.43066, 0.56689, 0.19629, 0.27588, 0.26318, 0.41211, 0.56152, 0.56152, 0.56152, 0.56152,
    0.56152, 0.56152, 0.56152, 0.56152, 0.56152, 0.56152, 0.24219, 0.21143, 0.5083, 0.54883,
    0.52246, 0.47217, 0.89795, 0.65234, 0.62256, 0.65088, 0.65576, 0.56836, 0.55273, 0.68115,
    0.71289, 0.27197, 0.55176, 0.62695, 0.53809, 0.87305, 0.71289, 0.6875, 0.63086, 0.6875, 0.61572,
    0.59326, 0.59668, 0.64844, 0.63623, 0.88721, 0.62695, 0.60059, 0.59863, 0.26514, 0.41016,
    0.26514, 0.41797, 0.45117, 0.30908, 0.54395, 0.56104, 0.52344, 0.56396, 0.52979, 0.34717,
    0.56104, 0.55078, 0.24268, 0.23877, 0.50684, 0.24268, 0.87646, 0.55176, 0.57031, 0.56104,
    0.56836, 0.33838, 0.51562, 0.32666, 0.55127, 0.48438, 0.75146, 0.49561, 0.47314, 0.49561,
    0.33838, 0.24365, 0.33838, 0.68018, 0.54395, 0.54395, 0.54395, 0.54395, 0.54395, 0.54395,
    0.52344, 0.52979, 0.52979, 0.52979, 0.52979, 0.24707, 0.24707, 0.24707, 0.24707, 0.55176,
    0.57031, 0.57031, 0.57031, 0.57031, 0.57031, 0.55127, 0.55127, 0.55127, 0.55127, 0.47314,
    0.47314, 0.84424, 0.9082, 0.59473, 0.56641, 0.65234, 0.56836, 0.27197, 0.6875, 0.64844, 0.71289,
    0.65088, 0.6875, 0.64844, 0.65625, 0.78076, 0.19971, 0.35352, 0.35693, 0.66895, 0.26074, 0.37354)))


# --- sRGB <-> CIELAB as in d3-color (used for the lighter link colors) --------
_T0, _T1 = 4 / 29, 6 / 29
_T2, _T3 = 3 * _T1 * _T1, _T1 ** 3
_XN, _YN, _ZN = 0.96422, 1.0, 0.82521


def _rgb2lrgb(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lrgb2rgb(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _to_lab(rgb):
    r, g, b = (_rgb2lrgb(c) for c in rgb)
    f = lambda t: t ** (1 / 3) if t > _T3 else t / _T2 + _T0
    y = f((0.2225045 * r + 0.7168786 * g + 0.0606169 * b) / _YN)
    if r == g == b:
        x = z = y
    else:
        x = f((0.4360747 * r + 0.3850649 * g + 0.1430804 * b) / _XN)
        z = f((0.0139322 * r + 0.0971045 * g + 0.7141733 * b) / _ZN)
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


def _from_lab(l, a, b):
    finv = lambda t: t ** 3 if t > _T1 else _T2 * (t - _T0)
    y = (l + 16) / 116
    x, z = y + a / 500, y - b / 200
    x, y, z = _XN * finv(x), _YN * finv(y), _ZN * finv(z)
    rgb = (_lrgb2rgb(3.1338561 * x - 1.6168667 * y - 0.4906146 * z),
           _lrgb2rgb(-0.9787684 * x + 1.9161415 * y + 0.0334540 * z),
           _lrgb2rgb(0.0719453 * x - 0.2289914 * y + 1.4052427 * z))
    return tuple(min(max(round(c * 255), 0), 255) / 255 for c in rgb)


def _lighten(rgb, strength):
    l, a, b = _to_lab(rgb)
    return _from_lab((1 - strength) * l + strength * 100, a, b)


def _lighter(rgb, strength, mixing):
    """Lighter color for lines and gradients. "lab" raises CIELAB lightness and
    keeps a* and b* (VOSviewer Online). "rgb" mixes the color with white, which
    keeps navy and gold tints in their own family."""
    if mixing == "lab":
        return _lighten(rgb, strength)
    return tuple((1 - strength) * c + strength for c in rgb)


_MEASURE = RendererAgg(100, 100, 100)


def _vos_label_box(label, font_px, font):
    """Measure the selected font and leave room around its outline."""
    prop = FontProperties(family=font, size=font_px * _PT_PER_PX)
    width, height, _ = _MEASURE.get_text_width_height_descent(label, prop, ismath=False)
    line_height = _MEASURE.get_text_width_height_descent("lp", prop, ismath=False)[1]
    if all(ch in _ROBOTO_ADVANCE for ch in label):
        # Leave room for slight differences in glyph widths between backends.
        roboto_width = font_px * sum(_ROBOTO_ADVANCE[ch] for ch in label)
        width = max(width, roboto_width + _LETTER_SPACING * font_px * len(label))
    padding = max(8.0, font_px * 0.16)
    return width + padding, max(height, line_height, font_px) + padding


def _pick_font(preferred):
    for name in preferred:
        try:
            font_manager.findfont(FontProperties(family=name), fallback_to_default=False)
            return name
        except ValueError:
            continue
    return "DejaVu Sans"


def _place_vos_labels(centers, radii, label_sizes, order, width, height, title_clearance):
    """Place every label, using side columns when the area around a node is full."""
    positions = np.empty_like(centers)
    placed, overflow = [], []
    directions = np.array([
        (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1),
    ])
    gaps = np.array([5, 15, 29, 49, 75])[:, None, None]
    lower, upper = np.array([10, title_clearance]), np.array([width - 10, height - 10])
    half_sizes = label_sizes / 2
    for index in order:
        center, half = centers[index], half_sizes[index]
        offsets = directions * (half + radii[index] + gaps)
        candidates = center + np.vstack(([0, 0], offsets.reshape(-1, 2)))
        fits = ((candidates - half >= lower) & (candidates + half <= upper)).all(axis=1)
        if placed:
            label_dist = np.abs(candidates[:, None] - positions[placed])
            fits &= ~(label_dist < half + half_sizes[placed]).all(axis=2).any(axis=1)
        node_dist = np.abs(candidates[:, None] - centers) - half
        touches_node = (np.maximum(node_dist, 0.0) ** 2).sum(axis=2) < (radii + 2) ** 2
        touches_node[0, index] = False  # A centered label may cover its own node.
        fits &= ~touches_node.any(axis=1)
        choices = np.flatnonzero(fits)
        if choices.size:
            positions[index] = candidates[choices[0]]
            placed.append(index)
        else:
            overflow.append(index)

    # Keep the layout coordinates fixed. Fit remaining labels beside the
    # network in top-to-bottom order and expand the canvas when necessary.
    side_indices = [[], []]
    side_heights = np.zeros(2)
    for index in overflow:
        x = centers[index, 0]
        distance = np.array([x, width - x])
        # Favor the nearest side while balancing the space used by each column.
        side_index = np.argmin(distance + side_heights)
        side_indices[side_index].append(index)
        side_heights[side_index] += label_sizes[index, 1]

    bottom = height
    for side_index, side in enumerate(side_indices):
        if not side:
            continue
        side.sort(key=lambda index: (centers[index, 1], index))
        half_heights = half_sizes[side, 1]
        packed_offsets = np.cumsum(np.r_[half_heights[0], half_heights[:-1] + half_heights[1:]])
        last_edge = max(height - 10, title_clearance + packed_offsets[-1] + half_heights[-1])
        latest = last_edge - half_heights[-1] - packed_offsets[-1] + packed_offsets
        earliest = title_clearance + packed_offsets
        target_y = np.clip(centers[side, 1], earliest, latest)
        positions[side, 0] = -20 - half_sizes[side, 0] if side_index == 0 else width + 20 + half_sizes[side, 0]
        positions[side, 1] = np.maximum.accumulate(target_y - packed_offsets) + packed_offsets
        bottom = max(bottom, last_edge + 10)

    left = min(0.0, (positions[:, 0] - half_sizes[:, 0]).min() - 10)
    right = max(width, (positions[:, 0] + half_sizes[:, 0]).max() + 10)
    return positions, (left, right, bottom)


@lru_cache(maxsize=64)
def _matte_node_sprite(color):
    """Small RGBA sphere with diffuse upper-left light and feathered edge pixels."""
    half_size = 32
    axis = (np.arange(half_size * 2) + 0.5) / half_size - 1
    x, y = np.meshgrid(axis, axis)
    distance = np.hypot(x, y)
    z = np.sqrt(np.maximum(1 - distance**2, 0.0))
    # A direction-facing sphere adds smooth highlights while keeping the
    # deepest tones traceable to the same cluster color (no rim or shadow).
    facing_light = np.clip(-0.43 * x - 0.51 * y + 0.74 * z, 0, 1)
    tint = (0.10 + 0.50 * facing_light)[..., None]
    rgb = np.asarray(color) * (1 - tint) + tint
    coverage = np.clip((1 - distance) * half_size + 0.5, 0, 1)
    rgba = np.dstack((rgb, coverage * _CIRCLE_ALPHA))
    return np.rint(255 * rgba).astype(np.uint8)


def _draw_shaded_nodes(ax, cx, cy, radius, colors, draw):
    """Paint reusable node sprites while text and network arcs remain vector."""
    for index in draw:
        x, y, r = cx[index], cy[index], radius[index]
        sprite = AxesImage(
            ax, extent=(x - r, x + r, y + r, y - r), origin="upper",
            interpolation="none", zorder=2, gid=f"vos-shaded-node-{index}",
        )
        sprite.set_data(_matte_node_sprite(colors[index]))
        ax.add_image(sprite)


def plot_vos_network(vos_map, weight="Occurrences", width_px=1600, height_px=None, scale=1.0,
                     size_variation=0.5, max_label_length=30, line_size_variation=0.5,
                     min_line_strength=0, max_lines=900, colored_lines=True, curved_lines=True,
                     gradient_circles=True, cluster_colors="chronotome", label_halo=False,
                     color_mixing=None, font_family=None, title=None,
                     saturation=1.0, label_scale=1.35, link_opacity=0.35):
    """Draws the VOSviewer network visualization of `vos_map` (from create_vos_map).

    The figure is a canvas of width_px x height_px pixels (height follows the
    map's aspect ratio when None). Circle and label sizes, line widths, line
    curvature are based on VOSviewer Online. Every item gets a label. Labels
    that would collide are moved, keeping the network coordinates fixed.
    Label size, cluster color, and link visibility only change the drawing.

    cluster_colors: a named palette or a list of colors.
    gradient_circles: shade nodes with smooth, rimless gradients.
    label_halo: optional white outline around text, off by default.
    color_mixing: how links get lighter colors, "lab" (VOSviewer
        Online) or "rgb" (tints). None gives "lab" for "vosviewer", else "rgb".
    Returns (fig, ax, n_labels).
    """
    items = vos_map["items"].reset_index(drop=True)
    links = vos_map["links"]
    n = len(items)
    x = items["x"].to_numpy(float)
    y = items["y"].to_numpy(float)

    # Size and measure labels before setting the canvas margins.
    w = items[f"weight<{weight}>"].to_numpy(float)
    mean_w = w.mean()
    w_norm = w / mean_w if mean_w > 0 else np.ones(n)
    radius = scale * np.maximum(_CIRCLE_AVG_DIAMETER * w_norm ** size_variation, _CIRCLE_MIN_DIAMETER) / 2
    font_px = label_scale * (scale * _LABEL_MIN_FONT_SIZE + _LABEL_FONT_SCALING * w_norm ** size_variation)
    font = font_family or _pick_font(["Roboto", "Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"])
    labels = items["label"].astype(str).str.replace(r"\s+", " ", regex=True).str.slice(0, max_label_length).tolist()
    label_sizes = np.array([_vos_label_box(label, size, font) for label, size in zip(labels, font_px)])
    margin_x = max(_CANVAS_MARGIN, min(width_px * 0.20, label_sizes[:, 0].max() / 2 + 8))

    # --- canvas and coordinate transform (y axis pointing down, as on screen)
    min_x, max_x, min_y, max_y = x.min(), x.max(), y.min(), y.max()
    if height_px is None:
        aspect = (max_y - min_y) / max(max_x - min_x, 1e-12)
        height_px = int(round(np.clip(aspect, 0.45, 1.6) * (width_px - 2 * _CANVAS_MARGIN) + 2 * _CANVAS_MARGIN))
    margin_y = max(_CANVAS_MARGIN, min(height_px * 0.20, np.max(radius + font_px) + 12))
    pw, ph = width_px - 2 * margin_x, height_px - 2 * margin_y
    k = min(pw / max(max_x - min_x, 1e-12), ph / max(max_y - min_y, 1e-12))
    dx, dy = (pw - k * (max_x - min_x)) / 2, (ph - k * (max_y - min_y)) / 2
    cx = margin_x + dx + k * (x - min_x)
    cy = margin_y + dy + k * (max_y - y)
    centers = np.column_stack([cx, cy])
    order = np.argsort(-radius, kind="stable")
    label_positions, (left, right, bottom) = _place_vos_labels(
        centers, radius, label_sizes, order, width_px, height_px, 38 if title else 10,
    )
    canvas_width = right - left
    figure_scale = min(1.0, 4_800 / max(canvas_width, bottom))

    # --- colors
    clusters = items["cluster"].to_numpy(int) if "cluster" in items else np.zeros(n, int)
    palette = resolve_cluster_colors(cluster_colors, int(clusters.max()) if n else 0, saturation)
    vosviewer_style = isinstance(cluster_colors, str) and cluster_colors.lower() == "vosviewer"
    if color_mixing is None:
        color_mixing = "lab" if vosviewer_style else "rgb"
    col = [to_rgb(palette[c - 1]) if 1 <= c <= len(palette) else to_rgb(VOS_NO_CLUSTER_COLOR) for c in clusters]

    fig = plt.figure(figsize=(canvas_width * figure_scale / 100, bottom * figure_scale / 100), dpi=100)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, 0)
    ax.set_axis_off()

    # --- links: draw bridges softly so stronger links within clusters stand out
    id_to_idx = {v: i for i, v in enumerate(items["id"].to_numpy())}
    lk = links[links["strength"] >= min_line_strength].sort_values("strength", ascending=False, kind="mergesort")
    mean_strength = links["strength"].nlargest(1000).mean() if len(links) else 1.0
    lk = lk.head(max_lines if link_opacity else 0).iloc[::-1]
    segs, seg_cols, seg_widths = [], [], []
    t = np.linspace(0, 1, 19)
    gradient_spans = list(zip(range(0, 18, 3), range(3, 19, 3)))
    tm = (t[:-1:3] + t[3::3]) / 2
    link_colors = np.array([
        _lighter(color, _LINE_LIGHTENING, color_mixing) if colored_lines else to_rgb("#b9c2d0")
        for color in col
    ])
    for a_id, b_id, s in lk[["source_id", "target_id", "strength"]].itertuples(index=False):
        i, j = id_to_idx.get(a_id), id_to_idx.get(b_id)
        if i is None or j is None:
            continue
        if a_id > b_id:
            i, j = j, i
        x1, y1, x2, y2 = cx[i], cy[i], cx[j], cy[j]
        if curved_lines:
            xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
            px_, py_ = xm - _CURVATURE * (y2 - y1), ym + _CURVATURE * (x2 - x1)
            bx = (1 - t) ** 2 * x1 + 2 * t * (1 - t) * px_ + t ** 2 * x2
            by = (1 - t) ** 2 * y1 + 2 * t * (1 - t) * py_ + t ** 2 * y2
        else:
            bx, by = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
        relative_strength = s / mean_strength
        width = scale * np.clip(_LINE_AVG_WIDTH * relative_strength ** line_size_variation, _LINE_MIN_WIDTH, 3.0)
        within_cluster = clusters[i] > 0 and clusters[i] == clusters[j]
        opacity = link_opacity * (0.35 + 0.65 * min(1.0, np.sqrt(relative_strength)))
        if not within_cluster:
            opacity *= 0.78
        c1, c2 = link_colors[i], link_colors[j]
        pts = np.column_stack([bx, by])
        if np.array_equal(c1, c2):
            segs.append(pts)
            seg_cols.append((*c1, opacity))
            seg_widths.append(width * _PT_PER_PX * figure_scale)
        else:
            segs.extend(pts[start:end + 1] for start, end in gradient_spans)
            seg_cols.extend([(*((1 - u) * c1 + u * c2), opacity) for u in tm])
            seg_widths.extend([width * _PT_PER_PX * figure_scale] * len(tm))
    if segs:
        ax.add_collection(LineCollection(segs, colors=seg_cols, linewidths=seg_widths,
                                         capstyle="butt", zorder=1))

    # --- circles: largest drawn last (on top)
    draw = order[::-1]
    if gradient_circles:
        _draw_shaded_nodes(ax, cx, cy, radius, col, draw)
    else:
        for i in draw:
            ax.add_patch(Circle((cx[i], cy[i]), radius[i], facecolor=(*col[i], _CIRCLE_ALPHA),
                                edgecolor="none", zorder=2, gid=f"vos-flat-node-{i}"))
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, 0)

    # Light strokes associate moved labels with their original circles.
    moved = np.flatnonzero(np.any(label_positions != centers, axis=1))
    leaders = []
    for i in moved:
        offset = label_positions[i] - centers[i]
        start = centers[i] + offset * radius[i] / np.linalg.norm(offset)
        box_fraction = 1 / np.max(2 * np.abs(offset) / label_sizes[i])
        finish = label_positions[i] - offset * box_fraction
        leaders.append((start, finish))
    if leaders:
        ax.add_collection(LineCollection(leaders, colors=[(*col[i], 0.48) for i in moved],
                                         linewidths=0.6 * figure_scale, zorder=2.5))
    for i in draw:
        font_size = font_px[i] * _PT_PER_PX * figure_scale
        txt = ax.text(*label_positions[i], labels[i], fontsize=font_size, family=font,
                      ha="center", va="center", color="#172033", parse_math=False, zorder=3,
                      gid=f"vos-term-label-{i}")
        if label_halo:
            txt.set_path_effects([patheffects.withStroke(
                linewidth=max(1.2 * figure_scale, 0.12 * font_size), foreground="white")])

    if title:
        ax.text(_CANVAS_MARGIN, _CANVAS_MARGIN / 2, title, fontsize=14 * figure_scale, family=font,
                ha="left", va="center", color="#333333", zorder=4)
    return fig, ax, n


# Explicit analytical and drawing choices shared by notebooks and Streamlit.
# Layout time increases rapidly with the number of terms. Dense exports also
# grow quadratically even when the compiled layout is available.
MAX_TERM_MAP_TERMS = 500 if NUMBA_AVAILABLE else 150
MAX_CANDIDATE_TERMS = 200_000
TERM_MAP_APPEARANCE_KEYS = (
    "weight", "width_px", "height_px", "scale", "size_variation", "max_label_length",
    "line_size_variation", "min_line_strength", "max_lines", "colored_lines", "curved_lines",
    "gradient_circles", "saturation", "label_scale", "link_opacity", "palette", "dpi",
)
DEFAULT_TERM_MAP_CONFIG = {
    "term_source": "raw_text",
    "term_thesaurus": {},
    "split_phrases": (),
    "min_occurrences": None,
    "max_doc_share": 0.90,
    "n_terms": 80,
    "ngram_range": (1, 1),
    "counting": "binary",
    "token_pattern": r"(?u)\b\w[\w-]*\w\b",
    "normalization": "association_strength",
    "attraction": 2,
    "repulsion": 1,
    "resolution": 1.0,
    "min_cluster_size": 1,
    "merge_small_clusters": True,
    "largest_component_only": True,
    "layout_random_starts": 1,
    "layout_max_iterations": 300,
    "clustering_random_starts": 5,
    "clustering_iterations": 10,
    "randomness": 0.01,
    "seed": 0,
    "width_px": 1600,
    "height_px": None,
    "scale": 1.0,
    "weight": "Occurrences",
    "size_variation": 0.5,
    "line_size_variation": 0.5,
    "max_label_length": 30,
    "min_line_strength": 0.0,
    "max_lines": 900,
    "curved_lines": True,
    "colored_lines": True,
    "gradient_circles": True,
    "palette": "chronotome",
    "saturation": 1.0,
    "label_scale": 1.35,
    "link_opacity": 0.35,
    "dpi": 300,
    "make_figure": True,
}


def resolve_term_map_config(config=None):
    """Validate shared options without performing analysis or changing defaults."""
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("Term-map config must be a mapping of setting names to values.")
    supplied = dict(config or {})
    unknown = sorted(set(supplied) - set(DEFAULT_TERM_MAP_CONFIG), key=str)
    if unknown:
        raise ValueError("Unknown term-map configuration key(s): " + ", ".join(map(str, unknown)))
    result = {**DEFAULT_TERM_MAP_CONFIG, **supplied}
    if result["term_source"] == "concepts" and "ngram_range" not in supplied:
        result["ngram_range"] = (1, 3)
    def integer(key, low, high, optional=False):
        value = result[key]
        if optional and value is None:
            return
        if isinstance(value, bool) or not isinstance(value, Integral) or not low <= value <= high:
            raise ValueError(f"{key} must be an integer from {low} to {high}" + (" or None." if optional else "."))
        result[key] = int(value)
    def real(key, low, high=None, exclusive_low=False):
        value = result[key]
        if (isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value)
                or (value <= low if exclusive_low else value < low)
                or (high is not None and value > high)):
            relation = ">" if exclusive_low else ">="
            raise ValueError(f"{key} must be finite and {relation} {low}" + (f" and <= {high}." if high is not None else "."))
        result[key] = float(value)
    integer("min_occurrences", 1, 10**9, optional=True)
    integer("n_terms", 3, MAX_TERM_MAP_TERMS, optional=True)
    integer("attraction", -9, 10)
    integer("repulsion", -10, 9)
    integer("min_cluster_size", 1, MAX_TERM_MAP_TERMS)
    integer("layout_random_starts", 1, 5)
    integer("layout_max_iterations", 1, 1000)
    integer("clustering_random_starts", 1, 20)
    integer("clustering_iterations", 1, 50)
    integer("seed", 0, 2**63 - 1)
    integer("width_px", 400, 8000)
    integer("height_px", 300, 8000, optional=True)
    integer("max_label_length", 1, 200)
    integer("max_lines", 0, 5000)
    integer("dpi", 150, 600)
    real("max_doc_share", 0, 1, exclusive_low=True)
    real("resolution", 0)
    real("randomness", 0, 1, exclusive_low=True)
    real("scale", 0.1, 10)
    real("size_variation", 0, 2)
    real("line_size_variation", 0, 2)
    real("min_line_strength", 0)
    real("saturation", 0, 1)
    real("label_scale", 0.75, 2)
    real("link_opacity", 0, 1)
    if result["attraction"] <= result["repulsion"]:
        raise ValueError("attraction must be greater than repulsion.")
    for key in ("merge_small_clusters", "largest_component_only", "curved_lines", "colored_lines",
                "gradient_circles", "make_figure"):
        if not isinstance(result[key], (bool, np.bool_)):
            raise ValueError(f"{key} must be True or False.")
        result[key] = bool(result[key])
    options = {
        "term_source": set(TERM_SOURCE_LABELS),
        "counting": {"binary", "full"},
        "normalization": {"association_strength", "fractionalization", "linlog_modularity", "none"},
        "weight": {"Occurrences", "Links", "Total link strength"},
    }
    for key, allowed in options.items():
        if not isinstance(result[key], str) or result[key] not in allowed:
            raise ValueError(f"{key} must be one of: {', '.join(sorted(allowed))}.")
    result["term_thesaurus"] = resolve_map_thesaurus(result["term_thesaurus"])
    if result["term_thesaurus"] and result["term_source"] not in {*KEYWORD_FIELDS, "noun_phrases"}:
        raise ValueError("term_thesaurus applies only to whole keywords or extracted noun phrases.")
    if result["term_source"] in KEYWORD_FIELDS and result["counting"] != "binary":
        raise ValueError("Whole keywords use binary counting: one occurrence per keyword per document.")
    ngrams = result["ngram_range"]
    if (not isinstance(ngrams, (tuple, list)) or len(ngrams) != 2
            or any(isinstance(value, bool) or not isinstance(value, Integral) for value in ngrams)
            or not 1 <= ngrams[0] <= ngrams[1] <= 4):
        raise ValueError("ngram_range must contain two integers with 1 <= minimum <= maximum <= 4.")
    result["ngram_range"] = tuple(int(value) for value in ngrams)
    if result["term_source"] == "concepts" and (ngrams[0] != 1 or ngrams[1] < 2):
        raise ValueError("Concept mapping requires ngram_range (1, 2), (1, 3) or (1, 4).")
    split = result["split_phrases"]
    if not isinstance(split, (list, tuple, set, frozenset)) or (split and result["term_source"] != "concepts"):
        raise ValueError("split_phrases must be a collection of phrases for concept mapping only.")
    phrases = {phrase_words(value) for value in split}
    if any(not 2 <= len(words) <= ngrams[1] for words in phrases):
        raise ValueError("Each phrase to split must have between two words and the maximum concept length.")
    result["split_phrases"] = tuple(sorted(" ".join(words) for words in phrases))
    import re
    pattern = result["token_pattern"]
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("token_pattern must be a non-empty regular-expression string.")
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid token_pattern: {exc}") from exc
    if compiled.groups > 1:
        raise ValueError("token_pattern may contain at most one capturing group.")
    palette = result["palette"]
    palette_error = f"palette must be one of: {', '.join(TERM_MAP_PALETTES)}, or a non-empty list of colors."
    if isinstance(palette, str):
        if palette not in TERM_MAP_PALETTES:
            raise ValueError(palette_error)
    elif isinstance(palette, (list, tuple)) and palette:
        try:
            result["palette"] = [to_hex(color) for color in palette]
        except (TypeError, ValueError) as exc:
            raise ValueError("Each custom palette entry must be a valid color.") from exc
    else:
        raise ValueError(palette_error)
    return result


def render_term_map_figure(items, links, settings):
    """Draw the stored network with the selected appearance."""
    draw_arguments = {
        key: settings[key] for key in TERM_MAP_APPEARANCE_KEYS if key not in {"dpi", "palette"}
    }
    figure, _, n_labels = plot_vos_network(
        {"items": items, "links": links}, **draw_arguments, cluster_colors=settings["palette"],
    )
    return figure, n_labels


def _concept_inputs(data, vocabulary, upstream, settings):
    return prepare_concepts(
        data, vocabulary, settings=settings, lexical_settings=upstream,
        threshold=_minimum_count(len(data), settings), candidate_limit=MAX_CANDIDATE_TERMS,
    )


def review_concept_map(data, *, lexical_vocabulary, lexical_settings=None, config=None):
    """Preview overlapping source mentions without generating any network or layout."""
    settings = resolve_term_map_config({"term_source": "concepts", **(config or {})})
    if settings["term_source"] != "concepts":
        raise ValueError("Vocabulary review requires concept mapping.")
    _, review = _concept_inputs(data, lexical_vocabulary, lexical_settings, settings)
    return review


def run_term_map(data, *, text_column="Processed_Text", config=None, lexical_vocabulary=None,
                 lexical_settings=None, include_archive=True):
    """Create a VOS term map with one core workflow and in-memory downloads.

    Concept and overlapping lexical maps take Lexical_Segments and the retained
    thematic vocabulary. Whole-keyword and English noun-phrase modes read
    their own original fields. Explicit raw_text maps one field as supplied.
    None of these modes fits a topic model or uses VOSviewer relevance scores.
    """
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("A term map requires a non-empty publication DataFrame.")
    if (config is None or isinstance(config, Mapping) and "term_source" not in config) and (
        lexical_vocabulary is not None or (text_column == "Processed_Text" and "Lexical_Segments" in data)
    ):
        config = {**(config or {}), "term_source": "concepts"}
    settings = resolve_term_map_config(config)
    source = settings["term_source"]
    if lexical_settings is not None and (source not in {"concepts", "lexical"} or not isinstance(lexical_settings, Mapping)):
        raise ValueError("lexical_settings must be a mapping describing the upstream lexical vocabulary.")
    if source == "raw_text" and (not isinstance(text_column, str) or text_column not in data.columns):
        raise ValueError(f"Text column {text_column!r} is unavailable. Run thematic preprocessing or select an existing text field.")
    warnings = []
    score_inputs = {}
    for column in ("Publication Year", "Cited by"):
        if column in data:
            numeric = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            invalid = numeric.le(0) if column == "Publication Year" else numeric.lt(0)
            if invalid.any():
                warnings.append(f"{int(invalid.sum())} invalid {column} value(s) were left undefined for term scores.")
            score_inputs[column] = numeric.mask(invalid)
    mncs = None
    if "MNCS" in data:
        mncs = pd.to_numeric(data["MNCS"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        mncs = mncs.where(mncs.ge(0))
        if "MNCS_Defined" in data:
            defined = data["MNCS_Defined"].astype(str).str.strip().str.casefold().eq("true")
            mncs = mncs.where(defined)
        mncs_source = "Supplied document MNCS; undefined values excluded from term averages"
    elif len(score_inputs) == 2:
        scored, _, score_warnings = add_internal_mncs(pd.DataFrame(score_inputs))
        mncs = scored["MNCS"]
        warnings.extend(score_warnings)
        mncs_source = "Chronotome add_internal_mncs: retained-corpus publication-year mean"
    else:
        mncs_source = "Unavailable without publication year and citation columns"
    term_arguments = {key: settings[key] for key in (
        "min_occurrences", "max_doc_share", "n_terms", "ngram_range", "counting", "token_pattern")}
    score_arguments = dict(years=score_inputs.get("Publication Year"), citations=score_inputs.get("Cited by"),
                           normalized_citations=mncs)
    if source == "concepts":
        index, review = _concept_inputs(data, lexical_vocabulary, lexical_settings, settings)
        fields = ("Lexical_Segments",)
        segments = data["Lexical_Segments"].array
        term_net = _count_document_links(
            lambda: (index.terms(runs) for runs in segments), len(data), settings, **score_arguments,
        )
        if len(term_net["terms"]) < 3 or not len(term_net["strength"]):
            raise ValueError("Not enough linked concepts for a map. Review the vocabulary, split a phrase "
                             "or lower the minimum occurrences. The map needs at least three concepts and a link.")
    elif source == "raw_text":
        input_column = "Lexical_Segments" if text_column == "Processed_Text" and "Lexical_Segments" in data else text_column
        fields = (input_column,)
        term_net = build_term_network(data[input_column], **term_arguments, **score_arguments)
    else:
        factory, fields = document_source(data, source, settings, lexical_vocabulary)
        term_net = _count_document_links(factory, len(data), settings, **score_arguments)
    settings["min_occurrences"] = term_net["min_occurrences"]
    map_arguments = {key: settings[key] for key in (
        "normalization", "attraction", "repulsion", "resolution", "min_cluster_size",
        "merge_small_clusters", "largest_component_only", "layout_random_starts",
        "layout_max_iterations", "clustering_random_starts", "clustering_iterations", "randomness", "seed")}
    vos_map = create_vos_map(term_net, **map_arguments)
    selection = term_net["selection"].copy()
    kept_labels = set(vos_map["items"]["label"])
    selection.loc[selection["status"].eq("selected") & ~selection["term"].isin(kept_labels), "status"] = "outside_largest_component"
    if vos_map["info"]["terms_removed_by_component_selection"]:
        warnings.append(f"The largest connected component retains {len(kept_labels)} of {len(term_net['terms'])} selected terms; see the term-selection table.")
    if vos_map["info"]["n_clusters"] == 0:
        warnings.append("No communities reached the minimum cluster size; terms remain on the map without a cluster.")
    if settings["counting"] == "full":
        warnings.append("Full counting multiplies the two term frequencies in each paper and adds the products. "
                        "This can differ from VOSviewer’s text counts.")
    coverage = pd.DataFrame({"term": term_net["terms"], **term_net["score_coverage"]})
    coverage = coverage[coverage["term"].isin(kept_labels)].reset_index(drop=True)
    metadata = {
        "method": "Chronotome term selection with CWTS VOS layout and Leiden clustering",
        "vosviewer_credit": VOSVIEWER_CREDIT,
        "engine_source": "Python implementation of CWTSLeiden/networkanalysis 1.3.0",
        "validation_scope": "CWTS karate network reference example",
        "source_fields": list(fields), "term_source": source, "settings": settings,
        "n_documents": term_net["n_documents"], "n_nonempty_documents": term_net["n_nonempty_documents"],
        "candidate_terms": len(selection), "mncs_source": mncs_source,
        "numba_acceleration": NUMBA_AVAILABLE,
        "selection_counts": {str(key): int(value) for key, value in selection["status"].value_counts().items()},
        **vos_map["info"],
    }
    if source in {"concepts", "lexical"} and lexical_settings is not None:
        metadata["lexical_settings"] = dict(lexical_settings)
    tables = {
        "terms": vos_map["items"], "links": vos_map["links"],
        "term_selection": selection, "score_coverage": coverage,
    }
    if source == "concepts":
        tables["concept_review"] = review
        metadata["concept_matching"] = "Protected phrases first, then longest non-overlapping matches, leftmost on ties"
        metadata["concept_labels"] = index.labels
    result = _term_map_result(tables, metadata, warnings, include_archive)
    if source == "concepts":
        result["concept_index"] = index
    return result


def restyle_term_map(result, appearance, *, include_archive=True):
    """Regenerate map figures and exports from the calculated term and link tables."""
    if not isinstance(appearance, Mapping):
        raise ValueError("Term-map appearance must be a mapping of drawing settings.")
    unexpected = sorted(set(appearance) - set(TERM_MAP_APPEARANCE_KEYS), key=str)
    if unexpected:
        raise ValueError("These settings require regenerating the term map: " + ", ".join(map(str, unexpected)))
    settings = resolve_term_map_config({**result["metadata"]["settings"], **appearance})
    metadata = {**result["metadata"], "settings": settings}
    updated = _term_map_result(result["tables"], metadata, result["warnings"], include_archive)
    if "concept_index" in result:
        updated["concept_index"] = result["concept_index"]
    return updated


def _term_map_result(tables, metadata, warnings, include_archive):
    """Prepare the tables, manifest and publication files for a fixed network."""
    settings = metadata["settings"]
    parameters = {**settings, "source_fields": metadata["source_fields"]}
    if "lexical_settings" in metadata:
        parameters["upstream_lexical_settings"] = metadata["lexical_settings"]
    tables = {**tables, "parameters": pd.DataFrame([
        {"Parameter": key, "Value": json.dumps(value, ensure_ascii=False)} for key, value in parameters.items()
    ])}
    items, links = tables["terms"], tables["links"]
    exports = export_vosviewer(
        {"items": items, "links": links}, cluster_colors=settings["palette"], saturation=settings["saturation"],
    )
    for name, table in tables.items():
        exports[f"term_map_{name}.csv"] = dataframe_csv(table)
    workbook_buffer = io.BytesIO()
    workbook = Workbook(write_only=True)
    for name, table in tables.items():
        worksheet = workbook.create_sheet(name.replace("_", " ").title())
        worksheet.append(list(table.columns))
        for row in table.itertuples(index=False, name=None):
            cells = []
            for value in row:
                if isinstance(value, str) and value.startswith("="):
                    cell = WriteOnlyCell(worksheet, value=value)
                    cell.data_type = "s"
                    cells.append(cell)
                else:
                    cells.append(None if pd.isna(value) else value)
            worksheet.append(cells)
    workbook.save(workbook_buffer)
    exports["term_map_tables.xlsx"] = workbook_buffer.getvalue()
    figures = {}
    if settings["make_figure"]:
        figure, n_labels = render_term_map_figure(items, links, settings)
        figures["term_map"] = figure
        metadata["labels_displayed"] = int(n_labels)
        try:
            exports["term_map.png"] = figure_png(figure, dpi=settings["dpi"])
            exports["term_map.svg"] = figure_svg(figure)
            exports["term_map.pdf"] = figure_pdf(figure)
        finally:
            release_figures(figures.values())
    exports["term_map_manifest.json"] = json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    if include_archive:
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
            for name, content in exports.items():
                handle.writestr(name, content)
        exports["chronotome_term_map_outputs.zip"] = archive.getvalue()
    return {"tables": tables, "figures": figures, "warnings": warnings,
            "metadata": metadata, "exports": exports}
