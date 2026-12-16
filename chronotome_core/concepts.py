"""Non-overlapping mentions for concept maps and time-based discovery."""
from collections import Counter
from collections.abc import Mapping

import pandas as pd

from .lexical_stats import frequency_table, iter_ngrams, source_runs


class ConceptIndex:
    """Match protected phrases first, then longest first, left to right on ties."""

    def __init__(self, vocabulary, *, labels=None, protected=()):
        vocabulary = frozenset(vocabulary)
        self.phrases = frozenset(term for term in vocabulary if " " in term)
        self.words = vocabulary - self.phrases
        priority = self.phrases.intersection(protected)
        self._passes = [
            (group, sorted({phrase.count(" ") + 1 for phrase in group}, reverse=True))
            for group in (priority, self.phrases - priority) if group
        ]
        self.labels = dict(labels or {})
        self._normalized = {label: term for term, label in self.labels.items()}

    def normalized(self, label):
        return self._normalized.get(label, label)

    def spans(self, words):
        """Yield (start, exclusive end, label) within one contiguous source run."""
        taken = [False] * len(words)
        selected = {}
        for group, lengths in self._passes:
            for n in lengths:
                for start in range(len(words) - n + 1):
                    end = start + n
                    if any(taken[start:end]):
                        continue
                    term = " ".join(words[start:end])
                    if term in group:
                        selected[start] = (end, self.labels.get(term, term))
                        taken[start:end] = [True] * n
        for start, word in enumerate(words):
            if start in selected:
                yield start, *selected[start]
            elif not taken[start] and word in self.words:
                yield start, start + 1, word

    def terms(self, segments):
        if isinstance(segments, str):
            for segment in segments.splitlines():
                for _, _, label in self.spans(segment.split()):
                    yield label


def _check_input(data, settings):
    if "Lexical_Segments" not in data:
        raise ValueError("Run thematic preprocessing before mapping concepts.")
    if settings.get("ngram_mode") == "filtered_tokens" or data.attrs.get("ngram_mode") == "filtered_tokens":
        raise ValueError("Concepts require words adjacent in the source. Rerun thematic preprocessing "
                         "with source_adjacent or choose overlapping n-grams.")


def _protected(data, settings):
    return set(settings.get("protected_phrases", ())) | set(settings.get("thesaurus", {}).values()) | set(
        data.attrs.get("concept_priority", ())
    )


def _display_labels(data, positions, phrases, protected):
    """Restore observed -ing endings in phrases, never rename isolated lemmas."""
    forms = data.attrs.get("concept_endings", {})
    if not forms or not phrases or "Combined_Raw_Text" not in data:
        return {}
    alternatives = {}
    for phrase in sorted(phrases - protected):
        prefix, word = phrase.rsplit(" ", 1)
        for ending in forms.get(word, ()):
            label = f"{prefix} {ending}"
            if label not in phrases:
                alternatives.setdefault(label, set()).add(phrase)
    if not alternatives:
        return {}
    lengths = {label.count(" ") + 1 for label in alternatives}
    raw, segments = data["Combined_Raw_Text"].array, data["Lexical_Segments"].array
    observed = Counter()
    for pos in positions:
        if not isinstance(raw[pos], str) or not isinstance(segments[pos], str):
            continue
        present = {term for term in iter_ngrams(segments[pos], 2, max(lengths)) if term in phrases}
        for words in source_runs(raw[pos]):
            for n in lengths:
                for i in range(len(words) - n + 1):
                    label = " ".join(words[i:i+n])
                    if label in present or (label in alternatives and alternatives[label] & present):
                        observed[label] += 1
    labels = {}
    for label, terms in alternatives.items():
        if len(terms) == 1:
            term = next(iter(terms))
            if observed[label] > observed[labels.get(term, term)]:
                labels[term] = label
    return labels


def _shorter(phrase, vocabulary):
    return tuple(term for term in iter_ngrams(phrase, 1, phrase.count(" ")) if term in vocabulary)


_REVIEW = ["term", "phrase", "label", "documents", "inside_phrase", "outside_phrase",
           "independent_documents", "recommendation"]


def _review(segments, index, vocabulary, documents, maximum):
    """Count papers, not mentions. One paper can have both inside and outside uses."""
    parts = {phrase: _shorter(phrase, vocabulary) for phrase in index.phrases}
    inside, only, independent = Counter(), Counter(), Counter()
    for runs in segments:
        selected = Counter(index.normalized(label) for label in index.terms(runs))
        independent.update(selected.keys())
        parents = selected.keys() & index.phrases
        if not parents:
            continue
        counts = Counter(iter_ngrams(runs, 1, maximum - 1))
        inside.update(parents)
        for phrase in parents:
            for term in parts[phrase]:
                if counts[term] == selected[phrase]:
                    only[term, phrase] += 1
    rows = (
        (term, phrase, index.labels.get(phrase, phrase), documents[term], inside[phrase],
         documents[term] - only[term, phrase], independent[term],
         "Keep independent uses" if independent[term] else "Phrase only")
        for phrase in sorted(inside, key=lambda p: (-inside[p], p)) for term in parts[phrase]
    )
    return pd.DataFrame.from_records(rows, columns=_REVIEW)


def prepare_concepts(data, vocabulary, *, settings, lexical_settings, threshold, candidate_limit):
    """Only eligible retained phrases may claim tokens; score the actual mentions afterward."""
    if lexical_settings is not None and not isinstance(lexical_settings, Mapping):
        raise ValueError("lexical_settings must describe thematic preprocessing.")
    upstream = lexical_settings or {}
    _check_input(data, upstream)
    if vocabulary is None or isinstance(vocabulary, (str, bytes)):
        raise ValueError("Concept mapping requires the retained vocabulary from thematic preprocessing.")
    maximum = settings["ngram_range"][1]
    allowed = set()
    for term in vocabulary:
        if isinstance(term, str) and 1 <= len(term.split()) <= maximum:
            allowed.add(term)
            if len(allowed) > candidate_limit:
                raise ValueError("Too many candidate terms. Raise the thematic minimum document frequency.")
    documents, frequencies = Counter(), Counter()
    segments = data["Lexical_Segments"].array
    for runs in segments:
        if isinstance(runs, str):
            counts = Counter(term for term in iter_ngrams(runs, 1, maximum) if term in allowed)
            documents.update(counts.keys())
            if settings["counting"] == "full":
                frequencies.update(counts)
    if settings["counting"] == "binary":
        frequencies = documents
    phrases = {term for term, count in frequencies.items() if " " in term and count >= threshold
               and documents[term] <= len(data) * settings["max_doc_share"]}
    phrases.difference_update(settings["split_phrases"])
    protected = _protected(data, upstream)
    labels = _display_labels(data, range(len(data)), phrases, protected)
    index = ConceptIndex(phrases | {word for word in documents if " " not in word},
                         labels=labels, protected=protected)
    return index, _review(segments, index, allowed, documents, maximum)


def discovery_concept_reader(data, *, max_words, min_documents, positions):
    """Select one phrase vocabulary over the dated analysis sample, not one per period."""
    _check_input(data, {})
    segments = data["Lexical_Segments"]
    vocabulary = frequency_table(segments.iloc[positions].fillna(""), min_documents, 1.0,
                                 "term_frequency", vocabulary_only=True)
    retained = {term for term in vocabulary if term.count(" ") < max_words}
    protected = _protected(data, {})
    labels = _display_labels(data, positions, {term for term in retained if " " in term}, protected)
    index = ConceptIndex(retained, labels=labels, protected=protected)
    rows = segments.array

    def read(position):
        return set(index.terms(rows[position]))

    read.metadata = {"concept_max_words": max_words, "concept_candidate_phrases": len(index.phrases),
                     "concept_labels": labels, "protected_phrases": sorted(index.phrases & protected),
                     "concept_matching": "Protected first, then longest non-overlapping source phrases"}
    return read
