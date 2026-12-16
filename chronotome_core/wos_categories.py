"""Separate Web of Science assignments without breaking names containing commas."""

# Only the compound names need to be known. New single-part labels pass through.
# https://webofscience.zendesk.com/hc/en-us/articles/27505726032017-Web-of-Science-Subject-Categories
_QUALIFIERS = {
    "agriculture": "dairy & animal science|multidisciplinary",
    "business": "finance",
    "chemistry": "analytical|applied|inorganic & nuclear|medicinal|multidisciplinary|organic|physical",
    "computer science": (
        "artificial intelligence|cybernetics|hardware & architecture|information systems|"
        "interdisciplinary applications|software engineering|theory & methods"
    ),
    "dentistry": "oral surgery & medicine",
    "education": "scientific disciplines|special",
    "engineering": (
        "aerospace|biomedical|chemical|civil|electrical & electronic|environmental|geological|"
        "industrial|manufacturing|marine|mechanical|multidisciplinary|ocean|petroleum"
    ),
    "film": "radio, television",
    "geography": "physical",
    "geosciences": "multidisciplinary",
    "hospitality": "leisure, sport & tourism",
    "humanities": "multidisciplinary",
    "literature": (
        "african, australian, canadian|american|british isles|german, dutch, scandinavian|romance|"
        "slavic"
    ),
    "materials science": (
        "biomaterials|ceramics|characterization & testing|coatings & films|composites|"
        "multidisciplinary|paper & wood|textiles"
    ),
    "mathematics": "applied|interdisciplinary applications",
    "medicine": "general & internal|legal|research & experimental",
    "physics": (
        "applied|atomic, molecular & chemical|condensed matter|fluids & plasmas|mathematical|"
        "multidisciplinary|nuclear|particles & fields"
    ),
    "psychology": (
        "applied|biological|clinical|developmental|educational|experimental|mathematical|"
        "multidisciplinary|psychoanalysis|social"
    ),
    "public": "environmental & occupational health",
    "radiology": "nuclear medicine & medical imaging",
    "social sciences": "biomedical|interdisciplinary|mathematical methods",
}
_COMPOUNDS = {
    (subject, *qualifier.split(", "))
    for subject, qualifiers in _QUALIFIERS.items()
    for qualifier in qualifiers.split("|")
}
_MAX_PARTS = max(map(len, _COMPOUNDS))


def wc_continuation_separator(previous: str, following: str) -> str:
    """Do not add a delimiter in the middle of a wrapped WC category."""
    if previous.endswith((",", ";")) or following.startswith((",", ";")):
        return " "
    left = previous.rpartition(";")[2]
    joined = left + " " + following.partition(";")[0]
    key = tuple(" ".join(part.split()).casefold() for part in joined.split(","))
    # Other comma-separated categories can precede or follow the wrapped one.
    # Check only names containing the fragment that straddles the line break.
    boundary = left.count(",")
    for start in range(max(0, boundary - _MAX_PARTS + 1), boundary + 1):
        for end in range(boundary + 1, min(len(key), start + _MAX_PARTS) + 1):
            if key[start:end] in _COMPOUNDS:
                return " "
    return "; "


def wos_categories(value: str) -> tuple[str, ...]:
    """A semicolon is a hard boundary; resolve comma runs by longest known name."""
    labels = []
    for group in value.split(";"):
        parts = [" ".join(part.strip().strip('"').split()) for part in group.split(",")]
        keys = tuple(part.casefold() for part in parts)
        start = 0
        while start < len(parts):
            end = min(start + _MAX_PARTS, len(parts))
            while end > start + 1 and keys[start:end] not in _COMPOUNDS:
                end -= 1
            if parts[start]:
                labels.append(", ".join(parts[start:end]))
            start = end
    return tuple(labels)
