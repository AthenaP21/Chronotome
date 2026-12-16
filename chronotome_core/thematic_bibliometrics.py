"""Notebook-faithful thematic preprocessing, topic evaluation, and evolution."""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Mapping
from functools import lru_cache
from numbers import Integral, Real

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer

from .descriptive_bibliometrics import add_internal_mncs
from .entity_resolution import canonicalize_country_name
from .lexical_stats import (
    NGRAM_MODES, QUERY_MODES, RANKINGS, PhraseIndex, frequency_table,
    normalize_thesaurus, phrase_words, query_patterns, source_runs,
)
from .preprocessing import DATABASE_DISPLAY_NAMES, select_author_text
from .topic_evidence import agreement_counts, nmf_relative_weights, topic_labels, topic_weights
from .term_variants import (
    TERM_TOKEN, is_protected_term,
    normalize_term_merges, suggest_term_variants, thematic_field_text,
)
from .vocabulary import vocabulary_frame


DEFAULT_NOISE_LISTS = {
    "Generic academic terms": {
        "article", "study", "paper", "analysis", "method", "result", "conclusion", "introduction",
        "background", "approach", "review", "survey", "case", "example",
        "framework", "research", "issue", "problem", "purpose", "abstract", "objective", "methodology",
        "discussion", "finding", "limitation", "implication", "contribution", "scope", "field", "literature",
        "chapter", "report", "document", "project", "activity", "process", "high", "low",
        "small", "recent", "new", "old", "current", "future", "previous", "different",
        "difference", "significant", "significantly", "several", "various", "multiple", "certain",
        "individual", "particular", "good", "better", "best", "effective", "efficient", "novel", "general",
        "specific", "main", "major", "important", "possible", "potential",
    },
    "Bibliometric and publisher noise": {
        "scopus", "elsevier", "web of science", "wos", "clarivate", "pubmed", "journal of informetrics",
        "bibliometric", "bibliometrix", "vosviewer", "citespace", "incites", "researcherid",
        "orcid", "ieee", "springer", "wiley", "mdpi", "database", "index", "publication", "author",
        "journal", "conference", "proceeding", "university", "institute", "society", "nature", "switzerland",
        "ag", "license", "exclusive", "taylor", "francis", "group", "oxford", "press", "behalf", "reserved",
        "right", "publishing", "ltd", "copyright", "homepage", "visit", "download", "online",
        "creative", "commons", "attribution", "distribution", "reproduction", "medium", "american", "japan",
        "japanese", "chinese", "european",
    },
    "LaTeX and mathematical artifacts": {
        "amsbsy", "mathrsfs", "upgreek", "minimal", "amsmath", "wasysym", "amsfonts", "amssymb",
        "document", "mathrm", "mathbf", "mathcal", "text", "begin", "end", "equation", "array", "comment",
    },
    "Extended stopwords": {
        "whether", "also", "still", "every", "across", "through", "however", "although", "maybe", "could",
        "would", "may", "without", "among", "amongst", "various", "well", "within", "often", "mainly",
        "rather", "either", "neither", "another", "already", "always", "due", "first", "second", "third",
        "one", "two", "three", "fig", "figure", "table", "et", "al", "etal", "inc", "ltd", "corp", "via",
        "around",
    },
    "Non-substantive verbs": {
        "use", "using", "used", "show", "provide", "propose", "suggest", "present", "train", "training",
        "trained", "implement", "implementing", "implemented", "perform", "performing", "performed", "apply",
        "applying", "applied", "develop", "developing", "developed", "allow", "base", "include", "require",
        "achieve", "identify", "evaluate", "compare", "demonstrate", "find", "found", "describe", "consider",
        "investigate", "explore", "aim", "obtain", "report", "change", "contain", "occur", "observe", "exist",
        "remain", "seem", "appear", "indicate", "associate", "relate", "consist", "compose", "comprise",
        "increase", "measure", "take",
    },
}

DEFAULT_BLOCKLIST_PHRASES = {
    "nature switzerland ag", "license nature switzerland", "exclusive license nature",
    "taylor francis", "taylor francis group", "oxford press",
}


def thematic_resource_status() -> dict[str, bool]:
    try:
        import nltk
    except ImportError:
        return {"nltk_package": False, "wordnet": False, "stopwords": False, "punkt": False, "tagger": False}
    resources = {
        "wordnet": ("corpora/wordnet", "corpora/wordnet.zip"),
        "stopwords": ("corpora/stopwords",),
        "punkt": ("tokenizers/punkt", "tokenizers/punkt_tab"),
        "tagger": ("taggers/averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger"),
    }
    status = {"nltk_package": True}
    for key, paths in resources.items():
        status[key] = any(_nltk_find(nltk, path) for path in paths)
    return status


def _nltk_find(nltk, path: str) -> bool:
    try:
        nltk.data.find(path)
        return True
    except LookupError:
        return False


def install_nltk_resources() -> dict[str, bool]:
    import nltk
    for resource in ("wordnet", "stopwords", "omw-1.4", "punkt", "punkt_tab",
                     "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
        nltk.download(resource, quiet=True)
    return thematic_resource_status()


def parse_search_string(query: str, mode: str = "exact_phrase") -> set[str]:
    return {" ".join(term) for term in query_patterns(query, mode)}


def _english_stopwords() -> set[str]:
    try:
        from nltk.corpus import stopwords
        words = set(stopwords.words("english"))
    except (ImportError, LookupError):
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        words = set(ENGLISH_STOP_WORDS)
    # sklearn's fallback, for example, treats "system" as a stop word.
    # Neither backend should suppress these substantive domain terms by default.
    return words - {"data", "system", "information", "model", "open", "access", "large", "scientometrics"}


def _simple_lemma(word: str) -> str:
    """Apply conservative plural reduction when POS resources are unavailable.

    Keep -ing and -ed endings: without POS tags these may be substantive
    terms such as learning, sequencing, or embedded, rather than verbs.
    """
    if is_protected_term(word) or word.endswith(("ss", "us", "is", "ics")):
        return word
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("s"):
        return word[:-1]
    return word


def _preprocessor(
    noise_terms: set[str],
    term_merges: Mapping[str, str] | None = None,
    review_pairs: Mapping[str, str] | None = None,
    *,
    surface_forms: dict[str, set[str]] | None = None,
    concept_endings: dict[str, set[str]] | None = None,
    merged_occurrences: Counter[str] | None = None,
    ngram_mode="source_adjacent", query_terms=(), protected=(), replacements=None,
    phrase_aliases=None,
):
    """Compile the cleaning rules once. Output run boundaries survive normalization."""
    term_merges, review_pairs = term_merges or {}, review_pairs or {}
    replacements = replacements or {}
    single_noise = {term for term in noise_terms if " " not in term}
    verbatim = set(review_pairs) | set(review_pairs.values()) | set(term_merges.values())
    blocked_merges = {singular for plural, singular in term_merges.items() if plural in single_noise}
    aliases = PhraseIndex(source for source, target in replacements.items() if target)
    # Explicit exclusions always win, even when they begin inside a protected phrase.
    exclusions = PhraseIndex(set(query_terms) | {source for source, target in replacements.items() if not target})
    phrase_noise = PhraseIndex(phrase_words(term) for term in noise_terms if " " in term)
    canonical_targets = {target for target in replacements.values() if target}
    preserve = PhraseIndex(set(protected) | canonical_targets)

    try:
        from nltk import pos_tag
        from nltk.stem import WordNetLemmatizer
        from nltk.tokenize import word_tokenize
        lemmatizer = WordNetLemmatizer()
        word_tokenize("resource check")
        pos_tag(["resource", "check"])
        lemmatizer.lemmatize("checks")
    except (ImportError, LookupError):
        def tags(words):
            return ((word, "") for word in words)

        def lemma_for(word, tag):
            return _simple_lemma(word)

        method = "deterministic regex fallback (NLTK resources unavailable)"
    else:
        tags = pos_tag
        def lemma_for(word, tag):
            return lemmatizer.lemmatize(word, "v" if tag.startswith("VB") else "n")

        method = "Source-boundary tokenization, NLTK POS tagging and WordNet lemmatization"

    @lru_cache(maxsize=16384)
    def normalize(word, tag):
        if word in term_merges:
            return term_merges[word]
        if word in verbatim or is_protected_term(word):
            return word
        return lemma_for(word, tag)

    class Processor:
        def segments(self, text):
            """Yield only eligible token runs, with no synthetic delimiters in labels."""
            for words in source_runs(str(text)):
                lemmas = [normalize(word, tag) for word, tag in tags(words)]
                explicit = exclusions.mask(words)
                discard = phrase_noise.mask(words) | phrase_noise.mask(lemmas)
                run = []
                i = 0
                while i < len(words):
                    word, lemma = words[i], lemmas[i]
                    if i not in explicit and i not in discard:
                        source = aliases.match(words, i)
                        if source and not any(k in explicit or k in discard for k in range(i, i + len(source))):
                            target = replacements[source]
                            run.extend(target)
                            if phrase_aliases is not None:
                                phrase_aliases.setdefault(" ".join(target), set()).add(" ".join(source))
                            i += len(source)
                            continue
                        protected = max(preserve.match(words, i), preserve.match(lemmas, i), key=len)
                        if protected and not any(k in explicit or k in discard for k in range(i, i + len(protected))):
                            # Do not let a verb POS tag turn protected "machine
                            # learning" into "machine learn". Explicit plural decisions
                            # still apply unless a thesaurus replacement sets the label.
                            output = (protected if protected in canonical_targets else
                                      [term_merges.get(words[i+j], token) for j, token in enumerate(protected)])
                            for raw, token in zip(words[i:i+len(protected)], output):
                                self.record(raw, token)
                            run.extend(output)
                            i += len(protected)
                            continue
                        if (len(lemma) >= 2 and word not in single_noise and review_pairs.get(word) not in single_noise
                                and lemma not in single_noise and lemma not in blocked_merges):
                            self.record(word, lemma)
                            run.append(lemma)
                            i += 1
                            continue
                    if run and ngram_mode == "source_adjacent":
                        yield " ".join(run)
                        run = []
                    i += 1
                if run:
                    yield " ".join(run)

        def record(self, raw, token):
            if surface_forms is not None and raw != token:
                surface_forms.setdefault(token, set()).add(raw)
            if concept_endings is not None and raw != token and raw.endswith("ing"):
                concept_endings.setdefault(token, set()).add(raw)
            if merged_occurrences is not None and term_merges.get(raw) == token:
                merged_occurrences[raw] += 1

        def __call__(self, text):
            return " ".join(self.segments(text))

    return Processor(), method


def _wordcloud(freq: pd.DataFrame, title: str, weight: str = "count"):
    if freq.empty:
        return None
    try:
        from wordcloud import WordCloud
    except ImportError:
        return None
    cloud = WordCloud(width=1600, height=800, background_color="white", colormap="cividis",
                      collocations=False, random_state=42)
    cloud.generate_from_frequencies(dict(zip(freq["ngram"], freq[weight])))
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(cloud, interpolation="bilinear").set_gid("chronotome-wordcloud-image")
    # Keep lightweight hit targets for the guided preview. The exported figure still
    # draws the original cloud; no invisible artists or second layout are needed.
    from PIL import ImageFont
    regions = []
    for (term, _), size, (y, x), orientation, _ in cloud.layout_:
        font = ImageFont.TransposedFont(ImageFont.truetype(cloud.font_path, size), orientation=orientation)
        _, _, w, h = font.getbbox(term)
        regions.append((term, x / cloud.width, y / cloud.height, w / cloud.width, h / cloud.height))
    fig._chronotome_cloud_regions = regions
    ax.axis("off")
    ax.set_title(title, fontsize=20)
    fig.tight_layout()
    return fig


def thematic_preprocessing(data: pd.DataFrame, search_string: str, noise_lists: dict[str, set[str]],
                           blocklist: set[str], min_df: int | None = None, max_df: float = 0.90,
                           *, term_merges: Mapping[str, str] | None = None,
                           variant_candidates: pd.DataFrame | None = None,
                           include_outputs: bool = True, ngram_mode: str = "source_adjacent",
                           query_mode: str = "exact_phrase", protected_phrases=(),
                           ranking: str = "term_frequency", thesaurus: Mapping[str, str] | None = None,
                           make_figures: bool = True, need_vocabulary: bool = False,
                           text_input: pd.DataFrame | None = None, prose_sources: Mapping | None = None) -> dict:
    """Measure lexical occurrences and paper-level prevalence, without fitting topic models.

    The denominator is all input papers, including papers without usable text.
    In both n-gram modes fields, keyword entries and punctuation bound the units;
    only filtered_tokens permits a window to bridge a removed word within a run.
    """
    if data is None or data.empty:
        raise ValueError("The thematic-analysis dataset is empty.")
    if text_input is None:
        text_input = vocabulary_frame(data)
    if not text_input.index.equals(data.index):
        raise ValueError("The thematic text rows must match the publication rows.")
    text_columns = list(text_input.columns)
    if ngram_mode not in NGRAM_MODES or ranking not in RANKINGS or query_mode not in QUERY_MODES:
        raise ValueError("Invalid n-gram mode, ranking or query mode.")
    if (isinstance(max_df, bool) or not isinstance(max_df, Real) or not 0 < max_df <= 1
            or min_df is not None and (isinstance(min_df, bool) or not isinstance(min_df, Integral) or min_df < 1)):
        raise ValueError("Minimum DF must be a positive whole number and maximum DF a fraction in (0, 1].")
    if isinstance(protected_phrases, str):
        raise ValueError("Pass protected expressions as a collection of phrases, not a single string.")
    protected = {phrase_words(term) for term in protected_phrases}
    replacements = normalize_thesaurus(thesaurus)
    query = query_patterns(search_string, query_mode)
    noise = _english_stopwords() | {x.lower().strip() for x in blocklist if x.strip()}
    for values in noise_lists.values():
        noise.update(term.lower().strip() for term in values if term.strip())
    candidates = suggest_term_variants(text_input) if variant_candidates is None else variant_candidates
    if not {"Plural", "Singular"}.issubset(candidates.columns) or candidates["Plural"].duplicated().any():
        raise ValueError("Use the singular/plural candidates detected for this dataset.")
    review_pairs = normalize_term_merges(dict(zip(candidates["Plural"], candidates["Singular"])))
    term_merges = review_pairs if term_merges is None else normalize_term_merges(term_merges)
    excluded = [(p, s) for p, s in review_pairs.items() if term_merges.get(p) != s]
    surface_forms, phrase_aliases, concept_endings = {}, {}, {}
    merged_occurrences: Counter[str] = Counter()
    processor, method = _preprocessor(noise, term_merges, review_pairs,
                                      surface_forms=surface_forms if include_outputs or need_vocabulary else None,
                                      concept_endings=concept_endings,
                                      merged_occurrences=merged_occurrences if include_outputs else None,
                                      ngram_mode=ngram_mode, query_terms=query, protected=protected,
                                      replacements=replacements, phrase_aliases=phrase_aliases)
    # Only new columns are assigned; reset_index has already produced a separate frame.
    work = data.reset_index(drop=True)
    work["Combined_Raw_Text"] = [
        " ".join(map(thematic_field_text, fields))
        for fields in text_input.itertuples(index=False, name=None)
    ]
    origins = prose_sources or {}
    wos = DATABASE_DISPLAY_NAMES["WoS"]
    primary_wos = (work["Primary Database"].eq(wos).fillna(False).array
                   if "Primary Database" in work else None)
    ids = work["Chronotome_ID"].array if "Chronotome_ID" in work else None

    def cleaned_runs(fields, i):
        for name, field in zip(text_columns, fields):
            for entry in field if isinstance(field, (tuple, list)) else (field,):
                if isinstance(entry, str) and entry:
                    # Excel drops quotation marks that tagged WoS retains. Keep
                    # the original for excerpts, and never join two bare words.
                    if name in ("Title", "Abstract") and '"' in entry:
                        source = origins.get((ids[i], name, entry)) if ids is not None else None
                        if source == wos or (source is None and primary_wos is not None and primary_wos[i]):
                            entry = re.sub(r'(?<![\w"])"+|(?<!")"+(?![\w"])', "", entry)
                    yield from processor.segments(entry)

    work["Lexical_Segments"] = [
        "\n".join(cleaned_runs(fields, i))
        for i, fields in enumerate(text_input.itertuples(index=False, name=None))
    ]
    work["Processed_Text"] = work["Lexical_Segments"].str.replace("\n", " ", regex=False)
    # Keep display hints out of the lexical counts and model input.
    work.attrs["ngram_mode"] = ngram_mode
    work.attrs["concept_priority"] = tuple(sorted(
        " ".join(term) for term in protected | set(replacements.values()) if term
    ))
    work.attrs["concept_endings"] = {term: tuple(sorted(forms)) for term, forms in concept_endings.items()}
    warnings = []
    if "fallback" in method:
        warnings.append("NLTK resources were unavailable; preprocessing used the documented regex fallback.")
    n_docs = len(work)
    threshold = int(min_df) if min_df else max(5, int(n_docs * 0.01))
    threshold = max(1, min(threshold, n_docs))
    settings = {
        "ngram_mode": ngram_mode, "query_mode": query_mode, "ranking": ranking,
        "protected_phrases": sorted(" ".join(term) for term in protected),
        "thesaurus": {" ".join(k): " ".join(v) for k, v in replacements.items()},
        "document_denominator": n_docs, "text_fields": text_columns, "normalization": method,
        "min_df_papers": threshold, "max_df_share": max_df, "retrieval_query": search_string,
        "effective_query_terms": sorted(" ".join(term) for term in query),
        "effective_noise_terms": sorted(noise), "blocklist": sorted(blocklist),
        "term_merges": term_merges, "kept_separate": dict(excluded),
    }
    result = {
        "data": work, "tables": {}, "figures": {}, "warnings": warnings,
        "term_surface_forms": {term: sorted(forms) for term, forms in surface_forms.items()},
        "term_phrase_aliases": {term: sorted(forms) for term, forms in phrase_aliases.items()},
        "search_terms": sorted(" ".join(term) for term in query), "noise_terms": sorted(noise),
        "preprocessing_method": method, "min_df": threshold, "max_df": max_df, "lexical_settings": settings,
    }
    if not include_outputs:
        if need_vocabulary:
            result["lexical_vocabulary"] = frequency_table(
                work["Lexical_Segments"], threshold, max_df, ranking, vocabulary_only=True,
            )
        return result
    combined = frequency_table(work["Lexical_Segments"], threshold, max_df, ranking)
    if need_vocabulary:
        result["lexical_vocabulary"] = tuple(combined["ngram"].sort_values())
    if combined.empty:
        warnings.append("No n-gram met the selected document-frequency thresholds and cleaning rules.")
    tables = {
        "combined_ngram_frequency": combined,
        "term_variant_merges": pd.DataFrame(
            ((p, s, merged_occurrences[p]) for p, s in term_merges.items()),
            columns=["Plural", "Singular", "Merged occurrences"],
        ),
        "term_variant_exclusions": pd.DataFrame(excluded, columns=["Plural", "Singular"]),
    }
    labels = {1: "unigram", 2: "bigram", 3: "trigram", 4: "quadgram"}
    figures = {}
    weight, weight_label = (("count", "occurrences") if ranking == "term_frequency"
                            else ("document_frequency", "papers containing term"))
    for size, label in labels.items():
        table = combined[combined["n_tokens"] == size].reset_index(drop=True)
        tables[f"{label}_frequency"] = table
        figure = (_wordcloud(table.head(150), f"Top 150 {label.title()}s by {weight_label} (N={n_docs} articles)",
                             weight) if make_figures else None)
        if figure is not None:
            figures[f"wordcloud_{label}s"] = figure
    combined_figure = (_wordcloud(combined.head(150), f"Top 150 Combined N-grams by {weight_label} (N={n_docs} articles)",
                                 weight) if make_figures else None)
    if combined_figure is not None:
        figures["wordcloud_combined_ngrams"] = combined_figure
    if make_figures and not figures and not combined.empty:
        warnings.append("The wordcloud package is unavailable; frequency tables were still generated.")
    return {**result, "tables": tables, "figures": figures}


def _topic_coherence(model, feature_names, tokenized, top_n=20):
    topics = []
    for component in model.components_:
        topics.append([feature_names[index] for index in component.argsort()[:-top_n - 1:-1]])
    try:
        from gensim.corpora.dictionary import Dictionary
        from gensim.models import CoherenceModel
        dictionary = Dictionary(tokenized)
        corpus = [dictionary.doc2bow(text) for text in tokenized]
        score = CoherenceModel(topics=topics, texts=tokenized, dictionary=dictionary,
                               corpus=corpus, coherence="c_v", processes=1).get_coherence()
        return float(score), "c_v (Gensim)"
    except Exception:
        documents = [set(tokens) for tokens in tokenized]
        scores = []
        for topic in topics:
            for i in range(1, len(topic)):
                for j in range(i):
                    both = sum(topic[i] in doc and topic[j] in doc for doc in documents)
                    base = sum(topic[j] in doc for doc in documents)
                    scores.append(np.log((both + 1) / max(1, base)))
        return float(np.mean(scores)) if scores else np.nan, "UMass fallback"


def topic_model_evaluation(data: pd.DataFrame, k_values, min_df: int = 2, max_df: float = 0.95,
                           max_iter: int = 500, *, include_outputs: bool = True) -> dict:
    dtm, features, positions, _, _, warnings = _topic_model_inputs(data, min_df, max_df)
    tokenized = [str(text).split() for text in data["Processed_Text"].iloc[positions]]
    maximum_k = _topic_count_limit(dtm)
    values = sorted({int(k) for k in k_values if 2 <= int(k) <= maximum_k})
    if not values:
        values = [maximum_k]
        warnings.append(f"No requested topic count fit the available data. Automatic evaluation used k={maximum_k}.")
    rows, coherence_method = [], None
    for k in values:
        lda = LatentDirichletAllocation(n_components=k, random_state=42, learning_method="batch")
        lda.fit(dtm)
        lda_coherence, coherence_method = _topic_coherence(lda, features, tokenized)
        nmf = NMF(n_components=k, random_state=42, max_iter=max_iter, init="nndsvda")
        nmf.fit(dtm)
        nmf_coherence, _ = _topic_coherence(nmf, features, tokenized)
        rows.append({"k": k, "LDA_Perplexity": lda.perplexity(dtm),
                     "LDA_Coherence": lda_coherence, "NMF_Coherence": nmf_coherence})
    evaluation = pd.DataFrame(rows)
    def best_topic_count(column, model):
        scores = evaluation[column].replace([np.inf, -np.inf], np.nan)
        if scores.notna().any():
            return int(evaluation.loc[scores.idxmax(), "k"])
        warnings.append(f"{model} coherence was undefined for all candidates. The lowest feasible count was selected.")
        return values[0]

    best_lda = best_topic_count("LDA_Coherence", "LDA")
    best_nmf = best_topic_count("NMF_Coherence", "NMF")
    if not coherence_method.startswith("c_v"):
        warnings.append("Gensim c_v coherence was unavailable; evaluation used a UMass fallback.")
    result = {"tables": {}, "figures": {}, "warnings": warnings, "best_k": best_lda, "best_nmf_k": best_nmf,
              "coherence_method": coherence_method, "min_df": min_df, "max_df": max_df}
    if not include_outputs:
        return result
    colors = {"perplexity": "#00204d", "coherence": "#b9ac70", "nmf": "#414d6b", "mid": "#666666"}
    fig_lda, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()
    ax1.plot(evaluation["k"], evaluation["LDA_Perplexity"], marker="o", color=colors["perplexity"], linewidth=2)
    ax2.plot(evaluation["k"], evaluation["LDA_Coherence"], marker="s", color=colors["coherence"], linewidth=2)
    ax1.set_xlabel("Number of Topics (k)", fontsize=12, fontweight="medium")
    ax1.set_ylabel("Perplexity (lower is better)", color=colors["perplexity"], fontsize=12, fontweight="medium")
    ax2.set_ylabel("Coherence (higher is better)", color=colors["coherence"], fontsize=12, fontweight="medium")
    ax1.tick_params(axis="y", labelcolor=colors["perplexity"]); ax2.tick_params(axis="y", labelcolor=colors["coherence"])
    ax1.axvline(best_lda, color=colors["mid"], linestyle="--", alpha=0.7)
    ax2.annotate(f"Optimal k = {best_lda}", xy=(best_lda, evaluation.loc[evaluation["k"] == best_lda, "LDA_Coherence"].iloc[0]),
                 xytext=(10, -20), textcoords="offset points", arrowprops=dict(arrowstyle="->", color=colors["mid"]),
                 bbox=dict(boxstyle="round,pad=0.3", fc="#f8f8f8", ec=colors["mid"]), fontsize=10)
    ax1.set_title(f"LDA Topic Model Evaluation Metrics (N={len(positions)} articles)", fontsize=16, fontweight="bold", pad=20)
    ax1.grid(alpha=0.3, linestyle="--"); fig_lda.tight_layout()
    fig_nmf, ax = plt.subplots(figsize=(10, 6))
    ax.plot(evaluation["k"], evaluation["NMF_Coherence"], marker="o", color=colors["nmf"], linewidth=2, markersize=8)
    ax.axvline(best_nmf, color=colors["mid"], linestyle="--", alpha=0.7)
    ax.annotate(f"Best NMF k = {best_nmf}",
                xy=(best_nmf, evaluation.loc[evaluation["k"] == best_nmf, "NMF_Coherence"].iloc[0]),
                xytext=(10, -20), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color=colors["mid"]),
                bbox=dict(boxstyle="round,pad=0.3", fc="#f8f8f8", ec=colors["mid"]), fontsize=10)
    ax.set_xlabel("Number of Topics (k)", fontsize=12, fontweight="medium")
    ax.set_ylabel("Coherence", fontsize=12, fontweight="medium")
    ax.set_title(f"NMF Model Coherence by Number of Topics (N={len(positions)} articles)",
                 fontsize=16, fontweight="bold", pad=20)
    ax.grid(alpha=0.3, linestyle="--"); fig_nmf.tight_layout()
    return {**result, "tables": {"topic_model_evaluation": evaluation},
            "figures": {"LDA_Evaluation_Metrics": fig_lda, "NMF_Coherence": fig_nmf}}


def _topic_model_inputs(data: pd.DataFrame, min_df: int, max_df: float):
    """Fit the vocabulary on tokenizable text and omit empty vectors from modelling."""
    if data.empty or "Processed_Text" not in data:
        raise ValueError("Run thematic preprocessing on a non-empty corpus before topic modelling.")
    texts = data["Processed_Text"].fillna("").astype(str)
    vectorizer = CountVectorizer(max_df=max_df, min_df=min_df)
    token_pattern = re.compile(vectorizer.token_pattern)
    has_tokens = texts.map(lambda text: token_pattern.search(text.lower()) is not None).to_numpy(dtype=bool)
    positions = np.flatnonzero(has_tokens)
    if not len(positions):
        raise ValueError("No documents contain usable terms. Check the selected text fields and preprocessing exclusions.")
    try:
        matrix = vectorizer.fit_transform(texts if has_tokens.all() else texts.iloc[positions])
    except ValueError as exc:
        raise ValueError(f"Topic-model vocabulary is empty: {exc}") from exc
    retained_counts = np.zeros(len(data), dtype=np.int64)
    retained_counts[positions] = np.asarray(matrix.sum(axis=1)).ravel()
    nonzero = retained_counts[positions] > 0
    if not nonzero.all():
        matrix = matrix[nonzero]
        positions = positions[nonzero]
    if min(matrix.shape) < 2:
        raise ValueError("Topic modelling requires at least two documents with retained vocabulary and two retained terms.")
    excluded = len(data) - len(positions)
    warnings = [
        f"{excluded:,} document(s) have no retained topic-model terms. They remain in the corpus with undefined topic assignments."
    ] if excluded else []
    return matrix, vectorizer.get_feature_names_out(), positions, has_tokens, retained_counts, warnings


def _topic_count_limit(matrix):
    # Preserve the released headroom rule and its two-topic small-corpus fallback.
    return max(2, min(matrix.shape) - 1)


def _topic_descriptions(model, features, top_words):
    rows = []
    for index, component in enumerate(model.components_, 1):
        words = features[component.argsort()[:-top_words - 1:-1]]
        rows.append({"Topic": index, "Top Terms": " | ".join(words)})
    return pd.DataFrame(rows)


def final_topic_models(data: pd.DataFrame, lda_k: int, nmf_k: int, bin_duration: int = 5,
                       top_words: int = 15, min_df: int = 2, max_df: float = 0.95, *,
                       include_outputs: bool = True, include_agreement: bool = False) -> dict:
    dtm, features, positions, has_tokens, retained_counts, warnings = _topic_model_inputs(data, min_df, max_df)
    maximum_k = _topic_count_limit(dtm)
    lda_k, nmf_k = min(int(lda_k), maximum_k), min(int(nmf_k), maximum_k)
    lda = LatentDirichletAllocation(n_components=lda_k, random_state=42, learning_method="batch", max_iter=50)
    lda_output = lda.fit_transform(dtm)
    nmf = NMF(n_components=nmf_k, random_state=42, max_iter=500, init="nndsvda")
    nmf_output = nmf.fit_transform(dtm)
    work = data.reset_index(drop=True)
    work["Dominant_Topic"] = pd.Series(np.argmax(lda_output, axis=1) + 1, index=positions, dtype="Int64")
    distributions = pd.Series(None, index=work.index, dtype=object)
    distributions.iloc[positions] = pd.Series(list(lda_output), dtype=object).to_numpy()
    work["Topic_Distribution"] = distributions
    nmf_assigned = np.isfinite(nmf_output).all(axis=1) & (nmf_output.sum(axis=1) > 0)
    nmf_dominant = np.argmax(nmf_output, axis=1) + 1
    work["NMF_Dominant_Topic"] = pd.Series(
        nmf_dominant[nmf_assigned], index=positions[nmf_assigned], dtype="Int64",
    )
    relative = nmf_relative_weights(nmf_output, nmf.components_)
    del nmf_output
    relative_valid = nmf_assigned & np.isfinite(relative).all(axis=1)
    relative_column = pd.Series(None, index=work.index, dtype=object)
    relative_column.iloc[positions[relative_valid]] = pd.Series(
        list(relative if relative_valid.all() else relative[relative_valid]), dtype=object,
    ).to_numpy()
    work["NMF_Relative_Weights"] = relative_column
    if not nmf_assigned.all():
        warnings.append(f"{int((~nmf_assigned).sum()):,} fitted document(s) had no usable NMF weights and were left unassigned by NMF.")
    years = pd.to_numeric(
        work["Publication Year"].iloc[positions] if "Publication Year" in work else pd.Series(np.nan, index=positions),
        errors="coerce",
    )
    lda_dated = years.between(1, 9999).fillna(False).to_numpy()
    valid_years = years.iloc[lda_dated].astype(int)
    time_slices = valid_years.map(
        lambda year: f"{(year//bin_duration)*bin_duration}-{(year//bin_duration)*bin_duration+bin_duration-1}"
    )
    if not valid_years.empty:
        work["Time_Slice"] = time_slices
    result = {"data": work, "tables": {}, "figures": {}, "warnings": warnings,
              "best_k": lda_k, "best_nmf_k": nmf_k, "bin_duration": bin_duration}
    if not (include_outputs or include_agreement):
        return result
    # Agreement needs the top words while the fitted models are still available,
    # but not the evolution charts, the full audit, or another fit.
    tables = result["tables"]
    tables["lda_topic_descriptions"] = _topic_descriptions(lda, features, top_words)
    tables["nmf_topic_descriptions"] = _topic_descriptions(nmf, features, top_words)
    if include_outputs:
        tables["topic_document_audit"] = pd.DataFrame({
            "Input_Row": np.arange(len(work)),
            "Has_Tokenizable_Text": has_tokens,
            "Retained_Term_Count": retained_counts,
            "LDA_Topic_Assigned": work["Dominant_Topic"].notna(),
            "NMF_Topic_Assigned": work["NMF_Dominant_Topic"].notna(),
            "Exclusion_Reason": np.where(
                retained_counts > 0, "", np.where(has_tokens, "all_terms_filtered", "empty_or_tokenless_text"),
            ),
        })
    agreement = agreement_counts(work, lda_k, nmf_k)
    tables["topic_model_agreement"] = agreement.rename(
        index=topic_labels(tables["lda_topic_descriptions"], "LDA"),
        columns=topic_labels(tables["nmf_topic_descriptions"], "NMF"),
    ).reset_index()
    if not include_outputs:
        return result
    figures = {}
    if not lda_dated.any():
        warnings.append("No modelled papers have a publication year; topic-evolution figures were skipped.")
    else:
        start = (valid_years.min() // bin_duration) * bin_duration
        end = (valid_years.max() // bin_duration) * bin_duration
        slices = [f"{year}-{year+bin_duration-1}" for year in range(start, end + bin_duration, bin_duration)]
        dated_weights = lda_output if lda_dated.all() else lda_output[lda_dated]
        props = pd.DataFrame(dated_weights, columns=[f"Topic {i}" for i in range(1, lda_k + 1)])
        props["Time_Slice"] = time_slices.to_numpy()
        avg = props.groupby("Time_Slice").mean().reindex(slices)
        assigned = work.loc[time_slices.index, ["Dominant_Topic", "NMF_Dominant_Topic"]].assign(Time_Slice=time_slices)
        counts = assigned.groupby(["Time_Slice", "Dominant_Topic"]).size().unstack(fill_value=0).reindex(slices, fill_value=0)
        nmf_counts = assigned.groupby(["Time_Slice", "NMF_Dominant_Topic"]).size().unstack(fill_value=0).reindex(slices, fill_value=0)
        denominators = time_slices.value_counts().reindex(slices, fill_value=0).rename_axis("Time_Slice")
        tables.update({"topic_evolution_proportions": avg.reset_index(),
                       "topic_publication_counts": counts.reset_index(),
                       "nmf_topic_publication_counts": nmf_counts.reset_index(),
                       "topic_evolution_denominators": denominators.reset_index(name="LDA_Assigned_Documents")})
        colors_lda = plt.cm.cividis(np.linspace(0, 0.9, lda_k)); colors_nmf = plt.cm.cividis(np.linspace(0, 0.9, nmf_k))
        fig, ax = plt.subplots(figsize=(12, 8))
        for i, column in enumerate(avg.columns): ax.plot(avg.index, avg[column], marker="o", linewidth=2, color=colors_lda[i], label=column)
        ax.set(xlabel=f"Time Period ({bin_duration}-Year Bins)", ylabel="Average Topic Proportion")
        ax.set_title(f"Evolution of Research Topics Over Time (Proportional)\n(N={lda_k} topics, N={len(assigned)} articles)", fontsize=16, fontweight="bold", pad=20)
        ax.legend(title="Topics", bbox_to_anchor=(1.05, 1), loc="upper left"); ax.tick_params(axis="x", rotation=45); ax.grid(alpha=0.3, linestyle="--"); fig.tight_layout()
        figures["Topic_Evolution_Proportion"] = fig
        def count_plot(table, k, colors, title, legend):
            figure, axis = plt.subplots(figsize=(14, 8))
            for topic in range(1, k + 1):
                if topic in table: axis.plot(table.index, table[topic], marker="o", linewidth=2, label=f"Topic {topic}", color=colors[topic-1])
            axis.set(xlabel=f"Time Period ({bin_duration}-Year Bins)", ylabel="Number of Publications")
            axis.set_title(title, fontsize=16, fontweight="bold", pad=20)
            if axis.lines:
                axis.legend(title=legend, bbox_to_anchor=(1.05, 1), loc="upper left")
            axis.tick_params(axis="x", rotation=45); axis.grid(alpha=0.3, linestyle="--"); figure.tight_layout(); return figure
        figures["Topic_Publication_Trends"] = count_plot(counts, lda_k, colors_lda, f"Publication Counts by Topic Over Time\n(N={lda_k} topics, N={len(assigned)} articles)", "Topics")
        n_nmf_dated = int(assigned["NMF_Dominant_Topic"].notna().sum())
        if n_nmf_dated:
            figures["NMF_Topic_Trends"] = count_plot(nmf_counts, nmf_k, colors_nmf, f"NMF Topic Distribution Over Time\n(N={nmf_k} topics, N={n_nmf_dated} articles)", "NMF Topics")
    tables["article_topic_assignments"] = work[[column for column in ("Title", "Publication Year", "Dominant_Topic", "NMF_Dominant_Topic") if column in work]]
    return {**result, "tables": tables, "figures": figures}


def _country_list(value):
    if isinstance(value, (list, tuple, set)):
        values = value
    elif isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            parsed = [value]
        values = parsed if isinstance(parsed, (list, tuple, set)) else [parsed]
    else:
        values = []
    if isinstance(values, set):
        values = sorted(values, key=lambda item: str(item).casefold())
    canonical = (canonicalize_country_name(item) for item in values)
    return list(dict.fromkeys(country for country in canonical if country))


def advanced_thematic_analysis(data: pd.DataFrame, cooccurrence_threshold: float = 0.1,
                               min_country_documents: int = 10, top_countries: int = 20, *,
                               cooccurrence_model: str = "LDA") -> dict:
    """Run notebook Section 25 topic impact, intersections, canonical papers, and specialization."""
    if "Dominant_Topic" not in data or "Topic_Distribution" not in data:
        raise ValueError("Final LDA topic assignments and distributions are required.")
    warnings, tables, figures = [], {}, {}
    if "MNCS" not in data or "MNCS_Defined" not in data:
        # An unassigned paper is still part of the retained same-year corpus.
        full_work, _, mncs_warnings = add_internal_mncs(data)
        full_work.index = pd.RangeIndex(len(full_work))
        warnings.extend(mncs_warnings)
    else:
        full_work = data.reset_index(drop=True)
    full_work["Cited by"] = pd.to_numeric(full_work.get("Cited by", np.nan), errors="coerce")
    full_work["MNCS"] = pd.to_numeric(full_work["MNCS"], errors="coerce").where(
        full_work["Cited by"].notna() & full_work["MNCS_Defined"]
    )
    full_work["Publication Year"] = pd.to_numeric(full_work.get("Publication Year", np.nan), errors="coerce")
    lda_weights = topic_weights(full_work, "LDA")
    if not lda_weights.positions.size:
        raise ValueError("No valid LDA topic assignments are available for advanced thematic analysis.")
    positions = lda_weights.positions
    pair_weights = lda_weights if cooccurrence_model == "LDA" else topic_weights(full_work, cooccurrence_model)
    topics = pd.to_numeric(full_work["Dominant_Topic"])
    included = np.zeros(len(full_work), dtype=bool)
    included[positions] = True
    if not included.all():
        warnings.append(f"{int((~included).sum()):,} paper(s) without valid LDA topic assignments were excluded from the LDA indicators.")
    eligible_for_pairs = np.zeros(len(full_work), dtype=bool)
    eligible_for_pairs[pair_weights.positions] = True
    tables["topic_analysis_document_audit"] = pd.DataFrame({
        "Input_Row": np.arange(len(full_work)),
        "Included_In_Topic_Analysis": included | eligible_for_pairs,
        "Included_In_LDA_Indicators": included,
        f"Eligible_For_{cooccurrence_model}_Cooccurrence": eligible_for_pairs,
    })
    full_work["Selected Author Names"] = select_author_text(full_work)
    columns = [column for column in (
        "Dominant_Topic", "MNCS", "Title", "Authors", "Author Full Names", "Selected Author Names",
        "Publication Year", "OriginalTitle", "Source Title", "Cited by", "DOI", "Countries_Extracted",
    ) if column in full_work]
    work = full_work.loc[included, columns]
    work["Dominant_Topic"] = topics.loc[included].astype(int)
    impact = work.groupby("Dominant_Topic").agg(**{
        "Topic_MNCS": ("MNCS", "mean"),
        "Number_of_Documents": ("Dominant_Topic", "size"),
        "Papers with citation data": ("Cited by", "count"),
        "Papers with MNCS": ("MNCS", "count"),
    }).reset_index().sort_values("Topic_MNCS", ascending=False)
    impact["Citation coverage (%)"] = (
        100 * impact["Papers with citation data"] / impact["Number_of_Documents"]
    ).round(2)
    impact["Topic_Label"] = "Topic " + impact["Dominant_Topic"].astype(int).astype(str)
    tables["topic_citation_impact_mncs"] = impact
    plot = impact.dropna(subset=["Topic_MNCS"]).sort_values("Topic_MNCS")
    if plot.empty:
        warnings.append("Topic impact could not be plotted because MNCS is undefined for all topics.")
    else:
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(plot["Topic_Label"], plot["Topic_MNCS"], color="#00204d")
        ax.axvline(
            1.0, color="#b9ac70", linestyle="--", linewidth=2,
            label="Same-year corpus baseline (1.0)",
        )
        ax.set_title(f"Relative Citation Impact of Research Topics (MNCS)\n"
                     f"(N={len(plot)} topics, N={work['MNCS'].count()} articles)",
                     fontsize=14, fontweight="bold", pad=20)
        ax.set_xlabel("Corpus-internal year-normalized citation score (MNCS)", fontsize=12); ax.set_ylabel(None)
        ax.spines[["top", "right", "left"]].set_visible(False); ax.grid(axis="x", linestyle="--", alpha=0.6)
        ax.legend(loc="lower right"); maximum = plot["Topic_MNCS"].max()
        ax.set_xlim(0, max(1.1, maximum * 1.15))
        for bar in bars:
            ax.annotate(f" {bar.get_width():.2f}", xy=(bar.get_width(), bar.get_y()+bar.get_height()/2),
                        xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=10)
        fig.tight_layout(); figures["topic_citation_impact_mncs"] = fig

    cooccurrence_df = pair_weights.counts(cooccurrence_threshold).rename(
        index=lambda topic: f"T{topic}", columns=lambda topic: f"T{topic}",
    )
    n_topics = len(cooccurrence_df)
    n_pair_papers = len(pair_weights.positions)
    basis = "LDA probability" if cooccurrence_model == "LDA" else "NMF share of reconstructed term mass"
    tables["topic_cooccurrence_matrix"] = cooccurrence_df.reset_index(names="Topic")
    tables["topic_cooccurrence_settings"] = pd.DataFrame([{
        "Model": cooccurrence_model, "Weight definition": basis,
        "Strict lower threshold": float(cooccurrence_threshold), "Eligible papers": n_pair_papers,
    }])
    import seaborn as sns
    if n_topics:
        fig, ax = plt.subplots(figsize=(max(8, n_topics * 0.8), max(6, n_topics * 0.7)))
        sns.heatmap(cooccurrence_df, annot=n_topics <= 12, fmt=".0f", cmap="cividis", linewidths=.5,
                    linecolor="white", cbar_kws={"label": "Co-occurring Documents"}, ax=ax)
        ax.set_title(f"{cooccurrence_model} Topic Co-occurrence Matrix\n({basis} > {cooccurrence_threshold}, N={n_topics} topics, N={n_pair_papers} articles)",
                     fontsize=14, fontweight="bold", pad=20)
        ax.set_xlabel("Topic", fontsize=12); ax.set_ylabel("Topic", fontsize=12)
        ax.tick_params(axis="x", rotation=0); ax.tick_params(axis="y", rotation=0)
        fig.tight_layout(); figures["topic_cooccurrence_heatmap"] = fig
    else:
        warnings.append(f"No papers have usable {cooccurrence_model} weights for co-occurrence.")

    article_columns = [column for column in (
        "Dominant_Topic", "Title", "Authors", "Author Full Names", "Selected Author Names",
        "Publication Year", "OriginalTitle", "Source Title", "Cited by", "DOI"
    ) if column in work]
    articles = work[article_columns].copy().sort_values("Cited by", ascending=False, kind="stable")
    if "OriginalTitle" not in articles and "Source Title" in articles:
        articles["OriginalTitle"] = articles["Source Title"]
    articles = articles.rename(columns={"Dominant_Topic": "Topic", "OriginalTitle": "Source", "Cited by": "Citations"})
    tables["all_articles_by_topic_and_citation"] = articles
    canonical = articles.dropna(subset=["Citations"]).drop_duplicates("Topic", keep="first").sort_values("Topic").copy()
    canonical["First Author"] = canonical["Selected Author Names"].fillna("N/A").astype(str).str.split(";").str[0].str.strip()
    canonical["Title (Short)"] = canonical.get("Title", pd.Series("N/A", index=canonical.index)).astype(str).map(
        lambda title: title[:50] + "..." if len(title) > 50 else title
    )
    display_columns = [column for column in ("Topic", "Title (Short)", "First Author", "Publication Year", "Citations") if column in canonical]
    tables["most_cited_article_per_topic"] = canonical[display_columns]

    if "Countries_Extracted" not in work:
        warnings.append("Countries_Extracted is unavailable; country specialization was skipped.")
    else:
        country_topic = work[["Dominant_Topic", "Countries_Extracted"]].copy()
        country_topic["Countries"] = country_topic["Countries_Extracted"].map(_country_list)
        exploded = country_topic.explode("Countries").dropna(subset=["Countries"])
        exploded = exploded[exploded["Countries"].astype(str).str.strip().ne("")]
        if exploded.empty:
            warnings.append("No valid country metadata was available for specialization analysis.")
        else:
            pivot = pd.pivot_table(exploded, index="Countries", columns="Dominant_Topic", aggfunc="size", fill_value=0)
            pivot.columns = [f"Topic {int(column)}" for column in pivot.columns]
            counts = pivot.sum(axis=1); valid = counts[counts >= int(min_country_documents)].index
            filtered = pivot.loc[valid]
            global_distribution = pivot.sum(axis=0) / max(1, pivot.to_numpy().sum())
            activity = filtered.div(filtered.sum(axis=1), axis=0).div(global_distribution, axis=1).fillna(0)
            tables["topic_country_activity_index"] = activity.reset_index(names="Country")
            selected = counts.loc[valid].nlargest(int(top_countries)).index
            plot_activity = activity.loc[selected]
            if plot_activity.empty:
                warnings.append(f"No country met the minimum of {int(min_country_documents)} documents; specialization heatmap skipped.")
            else:
                fig, ax = plt.subplots(figsize=(10, max(6, len(plot_activity) * 0.4)))
                sns.heatmap(plot_activity, annot=False, cmap="cividis", linewidths=.5, linecolor="white",
                            cbar_kws={"label": "Activity Index (AI)"}, ax=ax)
                ax.set_title(f"Topic Specialization by Country (Activity Index)\n(N={len(plot_activity)} countries, N={len(plot_activity.columns)} topics)",
                             fontsize=14, fontweight="bold", pad=20)
                ax.set_xlabel("Topic", fontsize=12); ax.set_ylabel("Country", fontsize=12)
                ax.tick_params(axis="x", rotation=45); ax.tick_params(axis="y", rotation=0)
                fig.tight_layout(); figures["topic_country_specialization_heatmap"] = fig
    return {"data": full_work, "tables": tables, "figures": figures, "warnings": warnings,
            "cooccurrence_model": cooccurrence_model,
            "cooccurrence_threshold": float(cooccurrence_threshold),
            "min_country_documents": int(min_country_documents)}
