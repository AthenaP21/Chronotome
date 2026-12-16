# VOS term mapping: third-party attribution and validation scope

Chronotome's development term-map path extracts the Python implementation supplied in the user's `fork-of-chronotome-17bcb1(1).ipynb`, cells 78 and 79 (zero-based indexes). It retains the ported engine's arithmetic and random-number generator.

## Upstream material

- **CWTSLeiden/networkanalysis 1.3.0**: network normalization, Leiden clustering and VOS layout. Copyright (c) 2018 Centre for Science and Technology Studies (CWTS), Leiden University. MIT License. Source: <https://github.com/CWTSLeiden/networkanalysis>. The license is retained in `chronotome_core/vos_engine.py`.
- **VOSviewer Online**: drawing constants and label selection. Copyright (c) 2021–2024 Centre for Science and Technology Studies (CWTS), Leiden University. MIT License. Source: <https://github.com/neesjanvaneck/VOSviewer-Online>. The license is retained in `chronotome_core/term_mapping.py`.
- **d3-color 3.1.0**: sRGB/CIELAB conversion. Copyright 2010–2022 Mike Bostock. ISC License. Source: <https://github.com/d3/d3-color>. The license is retained in `chronotome_core/term_mapping.py`.
- The source notebook's Roboto character-width table is retained. No font file is distributed.

## Scope

The shared engine is a Python port of the cited methods. It does not include VOSviewer's noun-phrase extractor or relevance-based term selection. Chronotome selects cleaned words and n-grams by occurrence. Full counting uses within-document frequency products for links; equivalence to VOSviewer full-count text links has not been established here. Fractionalization normalizes network weights and is distinct from fractional document counting.

`tests/test_term_mapping.py` exercises the bundled 34-node karate-club reference fixture: four coordinates, layout quality, all cluster assignments and clustering quality. It also checks exact small-corpus counts, normalization, missing-score semantics, parameters, component filtering and exports. Broader parity claims recorded in the source notebook are not treated as independent validation by this distribution because the corresponding external fixtures were not supplied.

Chronotome defaults to 80 selected terms. The preview caps the Python layout at 150 terms and allows up to 500 when optional Numba is available. A bounded, two-pass vocabulary selection avoids materializing a document–term matrix for unselected terms. Terms in clusters below the requested minimum remain visible with no cluster if they cannot be merged into a sufficiently large group.

This distribution has no affiliation with, or endorsement from, the VOSviewer authors. Run settings and retained/excluded terms are exported in the term-map manifest and tables.
