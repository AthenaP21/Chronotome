# Chronotome

Chronotome prepares and analyzes bibliographic exports from Scopus, Web of Science, PubMed, Dimensions, OpenAlex and custom sources. The local Streamlit application and Python API share a workflow for data preparation, descriptive bibliometrics, geographic and thematic analysis, and institutional collaboration networks.

- PyPI: [pypi.org/project/chronotome](https://pypi.org/project/chronotome/)
- Source code: [github.com/AthenaP21/Chronotome](https://github.com/AthenaP21/Chronotome)
- Hosted application: [chronotome.aptivium.com](https://chronotome.aptivium.com/)
- Technical guide: [Download the PDF for Chronotome 2.0.0](https://github.com/AthenaP21/Chronotome/raw/v2.0.1/chronotome_ui/Chronotome_Technical_Guide.pdf)
- Zenodo software record (all versions): [10.5281/zenodo.22646134](https://doi.org/10.5281/zenodo.22646134)

## Install Chronotome

Chronotome supports Python 3.11 and 3.12. Python 3.11 is used in the examples below.

### 1. Verify Python 3.11

On macOS or Linux:

```bash
python3.11 --version
```

On Windows PowerShell:

```powershell
py -3.11 --version
```

The result should begin with:

```text
Python 3.11
```

If the command is unavailable, install Python 3.11 from [python.org/downloads](https://www.python.org/downloads/), reopen the terminal, and run the version command again.

### 2. Create a virtual environment

A virtual environment keeps Chronotome and its dependencies separate from other Python installations.

On macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python --version
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python --version
```

After activation, `python --version` should report Python 3.11.x.

If PowerShell blocks activation, run the following command in the same terminal and activate the environment again:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

### 3. Verify and update pip

```bash
python -m pip --version
python -m pip install --upgrade pip
```

### 4. Install Chronotome from PyPI

```bash
python -m pip install chronotome
```

Confirm the installed version and location:

```bash
python -m pip show chronotome
chronotome --help
```

### 5. Start Chronotome

```bash
chronotome
```

Chronotome opens at `http://127.0.0.1:8501`. If the browser does not open, enter that address manually. Keep the terminal open while the application is running and press `Ctrl+C` to stop it.

Alternative commands:

```bash
python -m chronotome
chronotome --port 8502
chronotome --no-browser
```

### Open Chronotome again later

Activate the same virtual environment before starting the application.

On macOS or Linux:

```bash
source .venv/bin/activate
chronotome
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
chronotome
```

### Upgrade Chronotome

```bash
python -m pip install --upgrade chronotome
```

### Uninstall Chronotome

```bash
python -m pip uninstall chronotome
```

## Application pages

In the guided workflow, upload your database exports in **Data ingestion**. Each analysis uses the completed dataset from an earlier step, and the sidebar disables pages whose prerequisites are not ready. After **Entity resolution**, choose **Corpus & production** if you need geographic results, or go straight to **Thematic analysis** or **Institutional networks**. **Full workflow** is available as a separate batch run.

### Home

Choose guided analysis or a batch run. Download the bundled 42-page technical guide for Chronotome 2.0.0 or copy the all-versions software citation. The guide is available offline after installation.

### Local installation

Lists the PyPI installation, update, launch, and removal commands for macOS, Linux, and Windows. This page is the second item in the sidebar.

### Data ingestion

Upload your exports together and select **Inspect uploaded files**. Review the [detected sources, field mappings and collections](#input-files), then select **Harmonize and deduplicate**. Check metadata coverage and PRISMA-style counts before continuing to Entity resolution.

**Potential duplicate review** appears if automatic matching leaves similar papers from different databases. Compare the records side by side, expand **Compare abstracts** and check which year and DOI a merge would retain. Choose **Merge records** or **Keep separate** for each pair. Use **Compare a pair** to revisit a choice, then select **Apply decisions and finish ingestion**. Full workflow shows the same review for new uploads and reuses the decisions in a completed ingestion.

**Dataset readiness** counts usable papers for each analysis. Partial coverage leaves a report available; an absent input disables the affected choices. Funding and bibliographic coupling rows describe available evidence, not network results. A reference count alone does not identify any shared references. Geographic and institutional inputs are checked again after entity resolution. Full workflow checks all reviewed rows before fusion, not only the sample displayed in the editor.

**Metadata coverage by database** reports the percentage of usable values by field. Source columns use the input records contributing to retained publications, including multiple records for one paper. **After fusion** counts each retained publication once. A dash means the field was not supplied; 0% means it was supplied but empty. The heatmap (PNG, PDF and SVG) and numeric tables (Excel and CSV) are included in the ingestion ZIP. Different source populations and duplicate rates affect this comparison.

### Entity resolution

Resolves affiliation strings into institution and country fields. It uses the bundled institution alias file or a user-supplied `institutions.json`, reports alias conflicts and unresolved values, and exports affiliation-level and article-level tables.

Some institutions share the same abbreviated name. For example, `Univ Engn & Technol` can refer to universities in Lahore, Taxila, Peshawar or Hanoi. Chronotome checks the city and country together, using postal, campus, parent or department details where needed. When the evidence is insufficient, it keeps the reported country and lists unresolved addresses in `unresolved_institutions.csv`.

In **Cleaning report → Combined addresses to verify**, check the paper title, authors, DOI and original affiliation text against the selected institution. The same evidence appears in `combined_affiliation_review.csv`. A missing separator or several names in one address can indicate a joint laboratory, a parent institution or a formatting error. A flag alone does not award credit or create a network link.

Review exact author, institution, and keyword mappings against the resolved articles before applying them. The preview shows affected records, so you can check the scope of a change first. You can undo the most recent decision and download the decisions used for the current dataset. Applying or undoing a decision invalidates dependent results. Regenerate those analyses to use the revised dataset.

Review combined addresses under **Review joint affiliations**. When the source supports affiliation with an additional recognized institution, approve that name for publication credit. This applies to exact repeats of the cleaned address in the current dataset. Unreviewed names do not get credit just because they appear in the same address. A parent, host or partner name can be present without identifying a separate affiliation.

The affiliation CSV keeps the parser's primary label in `Institution_Extracted` and lists the names credited in `Institutions_Credited`. The article summary deduplicates the credited names in `Institutions_Extracted` and keeps the separate `Institutions_Network_Eligible` list for network analysis. The joint-address audit records the candidates and approvals. Country counts are unchanged by a credit decision.

Affiliations from Taiwan and China are counted separately. Chronotome uses **Taiwan** as its English display label.

### Corpus & production

Uses the current entity-resolved article dataset. Configure the corpus settings and select **Generate corpus analysis** to calculate corpus descriptors, MNCS, document types, author indicators, annual production, citation dynamics, and source indicators.

Under **Source productivity and citation impact**, choose **Customize title and labels** → **Customize this graph** and set **Wrap labels at (characters)** to a positive number to display full journal names over multiple lines. Use 0 to restore the original labels. The PNG, SVG and PDF buttons under the figure save your edits. The complete ZIP keeps the original figures.

**Citation source** is available here and in Full workflow. The default uses the primary record. Choose a database to restrict impact calculations to its observed counts, **Maximum observed** to use the largest count for each paper, or **Side-by-side comparison** for per-source counts, annual baselines, reference set sizes and MNCS. Comparison keeps the primary count for other reports. Repeated observations from one database use its highest recorded count. Original values and dates remain in `linked_tables/citation_observations.csv`. The selection does not change primary metadata or add counts across databases.

### Countries & collaboration

Uses the current corpus dataset. Configure the country settings and select **Generate geographic analysis** to calculate country output, SCP/MCP collaboration, country impact, citation distributions, the performance matrix, and the international collaboration network. Open **Country case study** to examine one country. The Back buttons above and below the profile return to the same country settings and results.

**Publications and authors** lists each paper with an affiliation in the selected country once, in corpus order. The list includes the title, the full byline (abbreviated names when full names are unavailable), year and available identifiers. It includes coauthors from every country on the paper. Download the CSV directly or find the list in the CSV, Excel and text reports in each country ZIP and Full Workflow.

### Citation & source analyses

Uses the current geographic dataset, or the completed corpus when geographic data is unavailable. Chronotome generates the dataset summary and available reports on article and author impact, Bradford scattering, recent highly cited papers, team size and source performance.

### Thematic analysis

Uses the latest completed dataset from Countries & collaboration, Corpus & production, or Entity resolution, in that order. You can start immediately after Entity resolution. Word counts and term maps do **not** require LDA or NMF. Topic modelling, topic evolution and topic impact are separate analyses.

**Which vocabulary?** In Thematic analysis or Full workflow, **Vocabulary source** defaults to titles, abstracts, author keywords, WoS Keywords Plus and Scopus indexed keywords. Choose a preset such as **Controlled vocabularies** or use **Custom combination** to study specific fields. PubMed MeSH, OpenAlex topics and other database classifications stay separate from author keywords. Papers without the selected vocabulary still count in the prevalence denominator.

**What is counted?** Each frequency table reports `count` (total occurrences), `document_frequency` (distinct papers) and `prevalence_pct` (100 × distinct papers / all input papers, including papers without text). Eight mentions of *transit photometry* across the title, abstract and keywords of one paper contribute eight occurrences but only one paper. Rank the table and size words in its cloud by occurrences or by papers. Document-frequency thresholds determine eligibility in either case.

**Which words form a phrase?** By default, n-grams use adjacent source tokens. In *network for intrusion detection*, removing *for* does not create *network intrusion*. Choose **Adjacent after filtering** if that is the statistic you want. Neither mode joins sentences, fields or separate keyword entries. Labels can still be normalized by lemmatization, approved spellings or a replacement rule; they are not necessarily verbatim quotations.

Enter multiword noise to exclude a whole expression, or protect an expression such as *large language model* from individual stopword removal. A thesaurus entry such as `CNN -> convolutional neural network` combines spellings before counting; leaving the replacement empty excludes the expression. Titles, abstracts and keyword metadata remain unchanged. The stage ZIP includes the effective settings and the normalization method; the optional NLTK resources and the regex fallback can produce different vocabularies.

**What changes when retrieval terms are removed?** Leave exclusions off to describe all vocabulary in the retrieved corpus. With a search string, choose exact words and phrases, individual constituent words, or wildcard-aware matching. Exact exclusion of `"machine learning"` leaves *virtual machine* alone. Use wildcard mode for a stem such as `comput*`. Paste only the topical part of the query, without date, language or document-type restrictions. The query supplies vocabulary to exclude; it does not rerun the database search.

Select **Compare results with and without query exclusions** to hold the papers, thresholds and other cleaning choices fixed. The tables show TF, DF and prevalence changes for terms eligible in either run, including actual counts when a term falls below a threshold. The link table compares joint paper counts for a fixed union of the 30 most widespread eligible terms in each run (at most 60 terms). This comparison changes the vocabulary representation, not the selection bias of the corpus.

Text preprocessing automatically counts detected singular/plural pairs under the singular spelling. For example, if both *exoplanet* and *exoplanets* occur, they count as *exoplanet* in the cleaned text. Original titles, abstracts and keywords are unchanged.

Open **Singular and plural terms (automatic)** to compare examples. Add a pair to **Pairs to keep separate** to opt out; remove it from that list to restore the merge. Run text preprocessing to apply your choices. The stage downloads list the merge rules and any exceptions. The Full Workflow detects pairs automatically in its own input. In Python, omitting `term_merges` from `run_thematic_preprocessing()` uses the automatic rules; passing a mapping applies only those rules, and `term_merges={}` keeps all detected pairs separate.

Papers without retained topic-model vocabulary remain in the dataset with no topic assignment. The topic exports include an eligibility audit.

**Words in context.** Click a word-cloud term to inspect its original wording; click it again to close. Keyword-only matches are shown separately. Chronotome highlights the wording it finds, including attested aliases, rather than inventing a quotation from filtered tokens.

**Where do LDA and NMF agree?** After automatic topic modeling, read across an LDA row to see which NMF topics its papers received. Topics are labelled with their top terms; LDA topic 1 need not correspond to NMF topic 1. Select a count to see the papers. Every paper appears in exactly one cell, including an *Unassigned* row or column when needed. The final model workbook includes the same counts.

**Which papers connect two topics?** Under **Topic overlap, citation impact and country specialization**, choose LDA or NMF and a cutoff. Each off-diagonal cell counts papers whose weights for **both** topics are strictly above that cutoff. Select it to see the papers and both weights. Changing the model or cutoff updates the matrix without training again. Select **Run advanced thematic analyses** to export the chosen matrix, figure and settings. The report uses each paper’s dominant LDA topic for mean citation impact (MNCS), most-cited papers and country specialization.

For LDA, the weight is the fitted topic probability. For NMF, it is the fraction of reconstructed term weight attributable to that topic within the paper, **not a probability**. Using [scikit-learn’s NMF factors](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.NMF.html#sklearn.decomposition.NMF.fit_transform), multiply each document coefficient by the sum of that topic’s term weights, then divide by the total across topics for that paper. Papers with no reconstructed weight have no NMF shares. This does not change Chronotome’s existing dominant NMF assignments. In Python, select the intersection model with `run_advanced_thematic_analysis(final["data"], cooccurrence_model="NMF", cooccurrence_threshold=0.1)`.

Lexical analysis counts overlapping expressions. One mention of *artificial intelligence* contributes to both unigrams and the bigram, subject to your filters. Choose **Continue to VOS term mapping** to count non-overlapping concepts instead. The map does not change frequency tables, word clouds, LDA or NMF.

### VOS term mapping

**Concept-aware mapping** is the default in guided and Full workflow maps. In *artificial intelligence and human intelligence*, the first mention of *intelligence* belongs to the phrase. The second can count independently if it is not part of another selected phrase. A paper mentioning only *artificial intelligence* does not create links between that phrase and its own words.

Use **Adjacent in the source** in Thematic analysis. The map selects phrases from the retained vocabulary that meet its occurrence and document-share thresholds. Eligible protected expressions and thesaurus targets take priority, then longer phrases, then the leftmost match on a tie. A phrase can contain up to three words by default (choose two to four). No match crosses a break in the cleaned source text. The map applies the thresholds again to the resulting counts. These are rule-based phrases, not inferred topics or grammatical classifications.

Select **Review vocabulary** before generating a map. **Inside** counts papers with a shorter term inside the matched phrase; **Outside** counts papers with another use outside it. A paper can count in both. **Independent** counts papers where the shorter term remains after resolving all phrases. To break up a phrase, copy its normalized form into **Phrases to split**, one per line. The ZIP includes the review as CSV and an Excel sheet, and records the settings in the manifest. Click a node to inspect its evidence.

Choose **Overlapping thematic n-grams** to connect the lexical units directly. Set **Words per term** to 1–2 for unigrams and bigrams together. You can also map whole author keywords, indexed keywords, both keyword sources, English noun phrases, or n-grams from a single field. Keyword and noun-phrase modes read the original fields independently and can use their own whole-label thesaurus. Noun phrases require the English NLTK POS tagger and WordNet; Chronotome does not reproduce VOSviewer's OpenNLP extraction and relevance scoring. See the [VOSviewer manual, “Identification and selection of terms”](https://www.vosviewer.com/documentation/Manual_VOSviewer_1.6.19.pdf).

In binary counting a link's raw strength is the **number of papers containing both terms**, even if either is repeated. Two terms can retain the same individual frequencies while their link changes. Raw link counts are distinct from the normalized weights used for layout and clustering. The download includes the network, settings, tables and figures. In Python the stage is `chronotome_core.term_mapping.run_term_map`.

**Open in VOSviewer.** [Nees Jan van Eck and Ludo Waltman](https://doi.org/10.1007/s11192-009-0146-3) developed VOSviewer at CWTS, Leiden University. For the desktop application, download **Map (TXT)** and **Network (TXT)** and [open the two files together](https://app.vosviewer.com/docs/file-types/map-and-network-file-type/). The map stores term IDs, labels and positions. The network uses those IDs for the full set of links, including links hidden in the preview. For VOSviewer Online, use the [single JSON file](https://app.vosviewer.com/docs/file-types/json-file-type/). After changing the appearance, prepare the downloads again to refresh these files. **Institutional networks** at the bottom of the page takes you to the collaboration maps.

Every node gets a label. Labels that need more room are placed nearby with a guide line back to their node.

Click a term or its node to read the original wording beneath the map. Drag to pan without selecting a term. Click the map and scroll to zoom, or use the zoom buttons. **Fit map** returns to the full network. The viewport also supports the arrow keys, plus and minus, and Home.

Under **Map appearance**, choose Okabe–Ito, Cividis, or VOSviewer colors and adjust saturation, node shading, label size, link opacity, or the number of links drawn. The map and its SVG download update as you change the controls. Use **Prepare ZIP and Excel for this appearance** to package the current figure and settings.

### Institutional networks

Uses the latest completed dataset from Countries & collaboration, Corpus & production, or Entity resolution. Choose **All publications**, **multi-country publications (MCP)**, or **single-country domestic production (SCP)** for the global network. Select **Generate institutional network** to produce the institution ranking and collaboration graph. Community views are available on the same page. Topic-specific networks require completed topic models for the same dataset. For an EU-27 or other group network, open **Regional networks**.

Institution rankings count each credited institution at most once per paper. Network edges use institutions selected from separate source affiliation entries on the same paper. An approved name from a joint address can gain publication credit, but it does not create an edge unless it also appears as a selected institution in a separate affiliation entry. This measures address co-occurrence, not who collaborated with whom at the author level.

The static map and its downloads stay visible. Turn on **Explore this network** below the downloads to open a separate interactive map with the same layout. Hover over a link for its institutions and shared-paper count. Click it, or choose it under **Inspect a link**, to see the papers; select a paper to read both institutions’ resolved affiliation entries.

Inside the explorer, **Time Machine** compares two non-overlapping publication periods on the same map. Rates use all papers in the chosen global scope (All, MCP or SCP) in each period, including single-institution and oversized papers. Oversized papers do not contribute to links. Undated papers appear only in the all-years view. Figure downloads keep the original all-years map.

On both the global and regional maps, Time Machine opens on **Biggest changes**. It highlights up to five links with the largest increases or decreases in the share of papers listing both institutions. All other links from the original map remain faint gray for context, even if neither period contains a shared paper for that pair. A link needs at least three shared papers in one period and a change of at least one percentage point to qualify. These are display thresholds, not a statistical significance test. **All links** restores the full comparison; **Change periods** lets you adjust the years.

### Regional networks

Opens after **Entity resolution** and appears after **Institutional networks** in the sidebar. Select EU-27, OECD, UN member states, NATO, G7, EMEA, an official statistical geography, or a custom scope. Expand the membership list to see what is included, and follow the source link for preset definitions. EMEA is defined here as Europe, Africa, Western Asia and Iran.

Choose **All publications**, **MCP**, or **SCP**, then select **Generate regional analysis**. These filters use the affiliations on the whole paper, not just the ones inside the selection. Each institution is included based on the location of its own resolved affiliation. You can include external collaborators without adding them to the regional ranking, and raise the minimum number of shared papers to focus the network. Additional names approved solely for joint-affiliation publication credit are not used as independent regional affiliation evidence.

Regional charts use the same layout as global institutional networks with a separate palette. Network labels show institution names. The download includes the scope, membership, rankings, network files, and PNG, SVG and PDF figures. The same stage is available as `chronotome_core.run_regional_analysis()` and takes the resolved affiliation table.

As on the global map, **Explore this network** opens a separate interactive map below the static figure and its downloads. Hover for link details, or click to inspect the supporting papers and affiliation entries. A paper counts once, even when it lists several addresses for an institution. These links document institutions appearing on the same publication; they do not establish a contractual partnership.

Inside the explorer, turn on **Time Machine** to choose two non-overlapping publication periods. Switch between A, B, and their changes without moving the institutions. Both views use the nodes and links already displayed on the all-years map; link thresholds are not reapplied separately to each period. Compare shared-paper counts alongside rates per 100 regional papers meeting the publication filter. The denominator includes single-institution and oversized papers; oversized papers do not count toward a link. Papers without a usable year remain in the all-years view. Figure downloads and the side-by-side network comparison retain the original all-years map.

At the bottom of the page, **Compare research networks** shows any two completed maps side by side. Generate two regional scopes, two global scopes, or one of each. Comparison keeps only recent regional SVG previews and does not rerun the analyses. Select **Research discovery** below the comparison to explore potential partners and changes over time.

### Research discovery

Open **Research discovery** after **Entity resolution**. Scroll to any of the five numbered reports. Each runs separately and has its own download. Running another report keeps your earlier results on the page. You do not need a reference list, citation counts or fitted topic models. If you have already run Thematic analysis, the radar, lineages and partnership reports can reuse its cleaned text. Topic weights and assignments are matched by Chronotome_ID.

**Research partnerships.** Select an institution and choose **Find research partners**. Select a row to inspect shared terms, common collaborators, topic contributions and the papers behind both profiles. Any earlier joint publication in the collection rules a pair out, including reviewed credits and papers above the consortium limit. Only eligible affiliations contribute to the signals.

The score averages available text similarity (cosine of summed paper TF–IDF vectors), topic similarity (cosine of mean assigned weight vectors, averaged across available models) and a shared-partner score. Each mutual collaborator contributes the reciprocal of its partner count to the [resource allocation index](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.link_prediction.resource_allocation_index.html) R, transformed to R/(1+R). Missing candidate evidence earns no points. These are research leads, not probabilities.

Turn on **Historical backtest** to rank candidates through a cutoff year. Chronotome fits text weights on historical records only and omits undated publications, corpus-wide text cleaning and fitted topics. It checks later joint papers against the same number of candidates ranked by earlier publication counts. Precision at K is the share of the shortlist that subsequently co-published in this collection.

**Database sensitivity.** Import at least two databases into one collection. **Compare databases** shows the individual sources alongside the combined corpus. The [UpSet diagram](https://upset.app/) counts exact intersections; pairwise Jaccard overlap also includes papers found in other sources. Each paper counts once per contributing database and once overall. International collaboration uses papers with known countries. The report compares institutions, countries and vocabulary by shared-entry Spearman and Kendall tau-b correlations and top-10/50 overlap, plus rank changes, Jensen–Shannon vocabulary divergence, directional network edge retention and metadata coverage.

For multi-source collections, the ingestion ZIP includes `linked_tables/source_metadata.csv`. It stores selected fields from the individual records before enrichment so one source cannot borrow another's abstract or addresses. Source comparisons use the retained publication identities, not independent retrievals. Projects without this table can show publication overlap; re-import the original files for the other comparisons.

**Emerging research radar.** Look for bursts in annual paper shares for terms of one to four words, keywords, authors, institutions, countries, journals or assigned LDA/NMF topics. Each paper counts once per entry. [Kleinberg’s batched burst model](https://www.cs.cornell.edu/home/kleinber/kdd02.html) compares the baseline share with an elevated state. Strength is the log-likelihood gain during the burst. The multiplier sets the elevated share; entries that would exceed 100% cannot be tested at that setting. The timeline marks incomplete years. The current year and later years are excluded by default; adjust the list for your collection. “Ongoing” means active in the last included year.

**Research lineages.** Choose non-overlapping periods. Louvain groups co-occurring terms separately in each period. Weighted Jaccard, cosine or one minus Jensen–Shannon divergence compares their relative term frequencies. A maximum-weight one-to-one assignment links primary continuations; secondary links show splits and mergers. Select a ribbon to inspect the shared terms and papers on either side. Its width counts shared terms. Emergence and disappearance depend on the vocabulary and thresholds; an empty period is a gap in evidence.

Choose a matching mode in Research discovery or Full workflow. The thresholds change links, not the themes within each period.

| Matching mode | Primary minimum | Secondary minimum |
|---|---:|---:|
| Standard (default) | 0.25 | 0.15 |
| Exploratory | 0.10 | 0.08 |
| Custom | Set both values | 0 < secondary ≤ primary ≤ 1 |

A secondary link must share a theme with a primary link between the same two periods. For example, if the highest similarity is 0.15, Standard draws no links. Open **Matching diagnostics** to see overlapping theme pairs ranked by similarity, their shared terms and the reason each was kept or excluded. If two periods have no terms in common, their score is zero. If either has no themes, the comparison is unavailable. The download includes the diagnostics and the settings used.

Chronotome flags nonempty periods with fewer than ten papers because a single paper can change a connection. This is a reminder to inspect the evidence, not a significance test. Chronotome never lowers a threshold automatically. Use Exploratory to inspect weaker connections and report which settings you used.

In Python, pass `matching_mode="exploratory"` to `run_lineages` or set it in `discovery_settings["lineages"]` for Full workflow. For Custom, pass `matching_mode="custom", primary_threshold=0.15, secondary_threshold=0.10`. The report includes `diagnostics`, `warnings` and the effective thresholds in `metadata`.

In both Radar and Research lineages, **Concept mapping** uses a single vocabulary across the included years, with the report's own paper minimum. Run Thematic analysis first with **Adjacent in the source**; Full workflow prepares the text automatically. In Python, set `entity="concepts"` and use `ngram` for the maximum phrase length (2–4, default 3). For `entity="terms"`, `ngram` is the exact word count. The map's manual splits apply only to that map.

**Knowledge diversity.** Choose a single classification: WoS categories, research areas, Fields of Research, OpenAlex topics, primary OpenAlex topics, MeSH or SDGs. One paper's weight is divided equally between its distinct labels. Unclassified papers count toward coverage only. Compare Shannon entropy (natural log), its exponential (effective categories), Simpson diversity and [Rao–Stirling diversity](https://pmc.ncbi.nlm.nih.gov/articles/PMC6096662/). Distances are one minus cosine between binary category profiles over the whole collection, held fixed across years. These are within-corpus distances, not an external taxonomy. Select two categories to read the papers assigned to both. The optional [participation coefficient](https://amaral.northwestern.edu/media/publication_pdfs/Guimera-2005-Nature-433-895.pdf) measures the spread of distinct institutional partners across weighted Louvain communities on classified papers.

In **WoS Categories**, semicolons and commas separate assignments. Chronotome keeps commas inside recognized [Web of Science subject category names](https://webofscience.zendesk.com/hc/en-us/articles/27505726032017-Web-of-Science-Subject-Categories). For example, *Computer Science, Artificial Intelligence, Robotics* assigns half a paper to *Computer Science, Artificial Intelligence* and half to *Robotics*. The original field is unchanged.

**Network backbone.** In **Institutional networks** or **Regional networks**, generate a map, open **Explore this network** and leave Time Machine off. Choose the original network, strongest collaborations, locally significant backbone or backbone with faint contextual links. The [disparity filter](https://doi.org/10.1073/pnas.0808904106) tests each link's weight relative to each endpoint's full generated neighbourhood. A link passes if either endpoint with more than one partner passes the unadjusted threshold. The original map and downloads stay unchanged.

### Full workflow

Reuse a completed ingestion or upload exports through the same review screen as Data ingestion. Data preparation and entity resolution are always included. Under **Select reports**, keep the standard selection or clear it and tick the reports you need. The preview above **Run selected workflow** shows what will go into the ZIP. Leave all optional outputs unchecked to download just the prepared data, affiliation records and manifest.

- **Corpus and geography:** select the corpus or geographic report. For country case studies, choose countries or leave the list empty to profile the country with the most papers. You can request case studies without the full geographic report.
- **Citation and source analyses:** select individual reports such as most-cited papers or Bradford’s law.
- **Terms and topics:** choose term frequencies, word clouds, a VOS term map, topic models, LDA and NMF agreement, advanced thematic results or institutional networks by topic. For topic co-occurrence, choose an LDA probability or a relative NMF weight threshold. Reports that need topic assignments share one model fit. A term map alone needs no topic model.
- **Research networks:** choose global all-publication, multi-country (MCP) or single-country (SCP) networks, with or without community maps. For regional networks, choose each region and its publication scopes separately. For example, select **EU-27 → MCP** and **OECD → All** to generate just those two regional networks. Regional maps are off by default.
- **Network backbone & Time Machine:** select at least one global or regional network. Add a backbone to highlight locally significant or strongest links, or compare two periods on the same layout. The ZIP includes static figures and link tables alongside the original maps.
- **Research discovery:** choose Research partnerships, Database sensitivity, Emerging research radar, Research lineages or Knowledge diversity. **Select all available discovery reports** selects the reports together. To run just these, start with **Clear optional outputs**. No cited-reference list is required. Database sensitivity needs multiple sources, diversity needs subject classifications, and time comparisons need dated records from multiple years.

Review the settings under **Analysis settings**. The ZIP contains the selected outputs available for your corpus. The manifest identifies required preparation and reports that could not be produced, for example when there are too few terms to fit a topic model. The same summary folder contains `selected_outputs.json`: the exact output choices, including each region and publication scope. You can reuse this JSON object as part of the Python API configuration.

Enable **VOS term map** and choose the term source. A keyword-only or noun-phrase-only batch reads the resolved metadata directly. Concept and lexical maps prepare text even if you leave term frequencies and word clouds unchecked.

## Input files

AutoDetect reads exported files locally. It does not query databases or require API keys. The file contents determine the format; identifiers and field names help identify the source. Renaming a file does not change either decision.

The local app defaults to 1 GiB (1,024 MiB) per bibliographic file in both Data ingestion and Full workflow. Set `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` in MiB before launching `chronotome` to change this limit. Large files can require several times their size in memory. The Python API does not use Streamlit's upload limit. Separate safety limits apply to saved ingestion ZIPs (256 MiB) and XLSX contents (512 MiB uncompressed).

| Source | Export examples |
|---|---|
| Scopus | CSV, native plain text (TXT), BibTeX, RIS |
| Web of Science | Tab-delimited text, Excel, tagged plain text |
| PubMed | MEDLINE (NBIB or TXT), PubMed XML, CSV |
| Dimensions | Full record or bibliometric mapping tables |
| OpenAlex | Work objects in JSON or JSON Lines, tables, WoS-style tagged text with OpenAlex work IDs |
| Other or unknown | RIS, BibTeX, or a custom table (CSV, TSV, XLS, XLSX) |

Use uncompressed bibliographic files. BibTeX imports read literal field values, not macros. Missing affiliations limit network analysis and missing citation counts limit impact measures.

For Scopus plain text, keep the English `Scopus` and `EXPORT DATE:` header and the original blank lines. Chronotome reads the EID either from the `EID:` line at the end of each record or from the `eid` parameter in the Scopus publication link before the metadata. It reads the link locally without opening it. A missing source title stays blank. If you have the same records in TXT and CSV, upload one format per batch.

Leave the header in Scopus BibTeX files too. Choose CSV for explicit author–affiliation details. Scopus RIS combines keywords in one field, so Chronotome keeps them under **Other Keywords**. Citation counts in Scopus RIS and BibTeX notes are distinct from cited-reference lists.

- **Web of Science:** for thematic analysis, choose **Plain Text File** and include the full record. Some Excel exports omit parts of abstracts around mathematical symbols, even when the publication IDs match. Use one format per batch. In tagged text, line wrapping does not split Author Keywords (`DE`) or Keywords Plus (`ID`). Semicolons and repeated tags separate entries. Thematic analysis ignores typographic double quotes in WoS titles and abstracts but keeps them in the original excerpts. In mixed collections, pass the ingestion result’s `linked_tables` to `run_thematic_preprocessing` to trace text supplied by another database. Without this information, Chronotome uses the primary database.
- **PubMed:** choose NBIB or PubMed XML for abstracts and affiliations when available. The CSV `Citation` field is a formatted citation, not a count of citations received.
- **OpenAlex:** check the review notices for repeated work IDs, incomplete authorships and possible truncation of long reference lists. Referenced work IDs are retained separately from raw citation text.

### Review an import

1. **Check the source.** Confirmed and Probable files have a suggested database. For Generic or Ambiguous files, choose a source or **Custom / unknown**. Replace or exclude Invalid files. A PMID alone does not establish that an export came from PubMed.
2. **Check the fields.** Open **Detection evidence and field mapping**. Map a column to `Title` in every file. Download a JSON mapping template to reuse on another export with the same headers. Unmapped columns are kept separately in `additional_fields/`.
3. **Organize collections.** Give parts of the same search the same collection name, even across databases. Choose a different name for each separate search. Confirm the file order and analyze one collection at a time. Split exports need no matching names or numbered suffixes.
4. **Review overlap.** Identical files (SHA-256) are excluded by default after the first copy. The comparison also flags equivalent records in a different order. Identifier overlap is the Jaccard percentage: 100 × shared distinct IDs / all distinct IDs across both files, using the identifier type shown. A blank means no comparable IDs. Even 100% overlap can hide differences in citation counts, abstracts or references.

### Combining Dimensions exports

When a collection contains both **Full record** and **Bibliometric mapping** tables, review the **Dimensions exports** choice:

- **Combine by Publication ID** (preselected in the app) fills missing full-record fields from the matching mapping record before deduplication. Each ID (for example, `pub.1234567890`) must be unique within its profile, including across split files. Conflicting DOIs stop the join. Unmatched records remain in the corpus for normal processing.
- **Import independently** skips the ID join. Normal DOI and title-year deduplication still applies.

The Python API combines profiles only when you pass `combine_dimensions=True` to `review_imports`. The combined import includes `dimensions_enrichment.csv` with the match status, source rows and paper ID.

## Workflow

Chronotome combines file inspection and collection review with the preparation and analysis steps below:

1. File verification and source detection.
2. Collection selection and file overlap review.
3. Field mapping and schema harmonization.
4. Author-name preprocessing and row-level full-name fallback.
5. Cited-reference preservation and reference counting.
6. DOI normalization.
7. Citation-prioritized duplicate fusion.
8. Exact title-year matching for records missing a DOI, including matches to a unique DOI across databases.
9. Collection-year filtering for indexing lag.
10. PRISMA-style record accounting.
11. Institution and country resolution.
12. Corpus characteristics and production trends.
13. Corpus-internal year-normalized citation scores.
14. Document-type, author, source, and citation indicators.
15. Country productivity, SCP/MCP collaboration, impact, and networks.
16. Final corpus summary and article, author, source, Bradford, hot-paper, and team-size analyses.
17. N-gram extraction and word clouds.
18. Automatic LDA and NMF topic-count evaluation.
19. Topic assignment, evolution, impact, co-occurrence, representative papers, and country specialization.
20. Global and regional institutional networks for All, MCP, and SCP publications.
21. Topic-specific institutional networks.
22. Seeded single-pass institutional community figures.

Tables are exported as CSV and Excel files. Figures retain the notebook layouts and are exported as PNG, SVG, and PDF where applicable. Institutional networks also include GraphML, node tables, and edge tables.

## Notebook parallels

The bundled [`chronotome.ipynb`](chronotome.ipynb) remains the complete notebook edition. The application organizes its implemented methods as follows:

| Application page | Notebook sections |
|---|---|
| Data ingestion | Phase 1, Sections 1-7 |
| Entity resolution | Section 8 |
| Corpus & production | Part 2, Sections 9-16 |
| Countries & collaboration | Sections 17-18 and the country-profile elements of Section 20 |
| Citation & source analyses | Final Summary, Core Impact Analyses, and Advanced Visualizations |
| Thematic analysis | Part 3, Sections 21-25 |
| Institutional networks | Part 4, Sections 26-27, thematic-institutional networks, and community visualization |
| Full workflow | Batch execution of the selected reports and networks, with their prerequisites |

The notebook also contains analyses that remain notebook-only:

- longitudinal country productivity cohorts;
- standalone statistical country-report generation;
- repeated institutional network validation, consensus clustering, resampling, null models, stability statistics, and NMI analysis.

These notebook sections can be used when their additional computational requirements and manual controls are appropriate for a study.

## Data preparation details

### Database and file provenance

The processed dataset has one row per retained paper:

- `Chronotome_ID`: the key joining the paper to its source observations;
- `Primary Database`: the source of the record selected during duplicate fusion;
- `Databases`: all databases represented in a fused record;
- `Source Files`: the input filenames represented in a fused record.

Only filename basenames are retained. Local directory paths are not included in exported provenance. The ingestion archive includes `import_manifest.csv` with file IDs, fingerprints, detection and review decisions, `dataset_readiness.csv` with field coverage, and `import_overlap.csv` when file pairs are available.

### Linked source tables

In **Data ingestion**, select **Download all ingestion outputs (ZIP)**. The `linked_tables/` folder contains a CSV for each nonempty table. The article CSV or Excel file alone does not include these tables.

Use `Chronotome_ID` to find all observations for a paper. `File ID` and `Source row` locate each original record, even when two files have the same name. The paper ID follows the normalized DOI, or the title-year key for papers without a DOI. Incomplete records receive distinct IDs. If a matching key changes, the ID may change.

For example, one paper indexed by two databases can have two rows in `citation_observations`. Compare these values by source; do not sum them or count the rows as separate papers. Other tables retain provenance, identifiers, authors, affiliations, references, funding, keywords, classifications and corrections when supplied. Separate author and address lists do not establish which author worked at which institution.

### Duplicate fusion

Chronotome normalizes DOI resolver prefixes, labels, case, whitespace and trailing citation punctuation. Records with the same normalized DOI are grouped together. Records without a DOI can match each other only when the normalized title and publication year are both present and agree.

If a title and year occur across databases and identify exactly one distinct DOI, records missing that DOI join the same paper. For example, a Web of Science record without a DOI can match a Scopus record with one, or vice versa. A match confined to one database cannot supply a missing DOI. When multiple DOIs share a title and year, Chronotome does not automatically merge those DOIs or assign any of them to records without a DOI.

Standalone headings such as *Editorial*, *Foreword*, *Preface*, *Correction*, *Corrigendum* or *Erratum* are too general to identify a paper by year. The title is retained, but automatic matching for these records requires a shared DOI.

Review cross-database matches and conflicts in **Data ingestion → Duplicates** or in `title_year_review.csv` in the ingestion ZIP. The PRISMA report counts each record linked this way as a title/year removal, not a second DOI removal.

Within a duplicate group, the record with the highest citation count is selected first. Original row order resolves citation ties. Missing fields in that record may be filled from other records in the same group.

After automatic matching and before year exclusions, Chronotome compares papers that each come from a single, different database. Both abstracts must contain at least 20 distinct words. A pair goes to review when at least 80% of the distinct words across the two abstracts occur in both (case-insensitive Jaccard similarity). This measures vocabulary overlap, not the probability of a match. If there are more than 10,000 candidates, Chronotome warns you and skips manual matching.

Only an explicit **Merge records** combines a candidate pair. A paper can take part in one approved merge. The same primary-record rule applies, and the year filter uses the resulting year. The linked tables preserve both sources, their identifiers and their citation observations for retained papers. Download the pair evidence and choices from **Duplicates** or see `potential_duplicates.csv` in the ingestion ZIP. The PRISMA report counts manual merges separately.

### Cited references

`Cited References Raw` retains the exported reference text. `Cited Reference Count` retains a valid database count or derives the number of non-empty semicolon-delimited references when a count is unavailable.

A count alone does not supply a reference list. To identify which database supplied each reference, join `linked_tables/references.csv` to `linked_tables/provenance.csv` on `Chronotome_ID`, `File ID` and `Source row`. A paper's primary database can differ from the source of its references.

### MNCS

Chronotome defines `MNCS` as the corpus-internal year-normalized citation score:

> A paper's citation count divided by the mean citation count of retained Chronotome corpus papers from the same publication year.

Zero-citation papers are included in the yearly mean. MNCS is undefined when the publication year or citation count is missing, or when the same-year citation mean is zero. Undefined values remain missing in tables and exports.

Only observed citations enter the denominator, independently for each selected source. For example, 20, 10 and one missing count give an average of 15 and coverage of 66.7% (2 of 3). The third paper still counts toward productivity. With partial coverage, citation rankings and indices describe only the observed counts.

### Authors and entities

For each paper, Chronotome uses `Author Full Names` when available and falls back to `Authors` for that row. Institution names are standardized during entity resolution. Country aliases are resolved consistently throughout the workflow; for example, `Czech Republic`, `Czech Rep.`, and `Czechia` are reported as `Czechia`.

## Python API

The full workflow is available through:

```python
from chronotome import run_chronotome
```

Signature:

```python
def run_chronotome(
    *,
    scopus_files=None,
    wos_files=None,
    modes=None,
    config=None,
    ingestion_result=None,
    files=None,
    import_plan=None,
    duplicate_decisions=None,
    progress_callback=None,
) -> dict:
    ...
```

For one recognized export, pass a binary stream to `files`:

```python
from pathlib import Path
from chronotome import run_chronotome

with Path("scopus_export.csv").open("rb") as scopus:
    result = run_chronotome(
        files=[scopus],
        config={"collection_year": 2026},
    )

processed_data = result["processed_data"]
workflow_zip = result["exports"]["chronotome_complete_background_workflow.zip"]
```

For multiple exports or a source requiring confirmation, inspect the files first. This example combines two databases for the same search:

```python
from pathlib import Path
from chronotome import inspect_imports, review_imports, inspect_duplicates, run_ingestion, run_chronotome

with Path("batch.csv").open("rb") as a, Path("citations.ris").open("rb") as b:
    inspection = inspect_imports([a, b])
for item in inspection["files"]:
    print(item["id"], item["status"], item["evidence"], item["mapping"])
print(inspection["overlaps"])

decisions = {
    "FILE_0001": {"collection": "Study A", "order": 1},
    "FILE_0002": {"collection": "Study A", "order": 2, "database": "WoS"},
}
plan = review_imports(inspection, decisions, collection="Study A")
review = inspect_duplicates(plan)
choices = {}
for pair in review["pairs"].to_dict("records"):
    papers = review["papers"].loc[[pair["Left ID"], pair["Right ID"]]]
    print(papers[["Primary Database", "Title", "Authors", "Author Full Names",
                  "Publication Year", "DOI", "Cited by", "Abstract"]].T.to_string())
    print(pair["Reason"], f"{pair['Abstract overlap']:.1%} abstract overlap")
    choices[pair["Pair ID"]] = input("Merge records or Keep separate: ").strip()
ingestion = run_ingestion(import_plan=plan, duplicate_decisions=choices)
result = run_chronotome(ingestion_result=ingestion)
```

In Python, omitting `duplicate_decisions` leaves potential duplicates separate and unreviewed. To apply choices, pass a complete mapping of pair IDs to `"Merge records"` or `"Keep separate"` to `run_ingestion` or directly to `run_chronotome` with the original inputs. Inspect again if the records change. A completed `ingestion_result` already includes the effect of the decisions.

Use `"database": "Custom"` for an unknown source, `"mapping": {"paper_name": "Title", "year": "Publication Year"}` to supply a field map, or `"include": False` to skip a file. The `chronotome` package provides `mapping_template(mapping)` and `read_mapping_template(json_bytes, columns)` to save and load the same JSON templates used by the app.

Both `run_ingestion` and `run_chronotome` accept one input route per call: `files`, a reviewed `import_plan`, or explicit `scopus_files` and/or `wos_files`. For explicit inputs, the default is one file per source; use `modes={"Scopus": "appendage"}` for multiple Scopus files or `"WoS": "appendage"` for Web of Science. Explicit inputs form one collection. Only `run_chronotome` can also reuse an `ingestion_result`.

To inspect source observations directly, use the result of `run_ingestion`:

```python
papers = ingestion["processed_data"]
tables = ingestion["linked_tables"]
print({name: len(table) for name, table in tables.items() if not table.empty})
paper_id = papers.iloc[0]["Chronotome_ID"]
provenance = tables["provenance"]
print(provenance.loc[provenance["Chronotome_ID"] == paper_id])
```

To continue in another session, use **Data ingestion → Reopen a prepared Chronotome project** or pass the ZIP bytes to `open_project`. This restores the prepared dataset and linked observations, not a saved browser session or fitted models. Use the ingestion archive, not the full workflow results ZIP:

```python
from pathlib import Path
from chronotome import open_project, run_chronotome

prepared = open_project(Path("chronotome_ingestion_outputs.zip").read_bytes())
result = run_chronotome(
    ingestion_result=prepared,
    config={"thematic_vocabulary_sources": ["Title", "Abstract"]},
)
```

`thematic_vocabulary_sources` accepts a nonempty list or tuple of field labels: `Title`, `Abstract`, `Author Keywords`, `Keywords Plus`, `Scopus Indexed Keywords`, `MeSH`, `Other Keywords`, `OpenAlex Keywords`, `OpenAlex Topics`, `Primary OpenAlex Topic`, `Fields of Research` and `SDGs`. Choose fields present in your exports.

The full workflow result contains:

| Key | Contents |
|---|---|
| `processed_data` | Enriched article-level pandas DataFrame |
| `stages` | Status and resource summaries for completed stages |
| `manifest` | Workflow stage manifest |
| `warnings` | Data-quality and availability warnings |
| `exports` | Downloadable files stored as bytes |
| `metadata` | Workflow and input metadata |
| `config` | Resolved configuration values |

### Configuration keys

| Key | Default | Purpose |
|---|---:|---|
| `enable_time_filter` | `True` | Keep records before the collection year |
| `citation_source` | `"primary"` | `"primary"`, `"maximum"`, `"comparison"`, or a database name such as `"Scopus"`, `"Web of Science"`, `"Dimensions"` or `"OpenAlex"` |
| `collection_year` | `None` | Collection-year cutoff; `None` uses the current year |
| `top_n` | `10` | Number of records in applicable rankings |
| `min_source_papers` | `5` | Minimum papers in source-impact rankings |
| `max_source_title_length` | `30` | Maximum source-title length used in source plots |
| `country_min_papers` | `5` | Minimum papers in country-impact rankings |
| `institutional_top_n_plot` | `30` | Institutions shown in an institutional network |
| `max_institutions_per_paper` | `50` | Institution threshold for collaboration-edge construction |
| `topic_k_values` | `3` through `10` | Topic counts evaluated for LDA and NMF |
| `thematic_vocabulary_sources` | `None` | Use the standard title, abstract and keyword fields, or select labels listed above |
| `thematic_min_df` | `None` | Automatic n-gram document-frequency threshold |
| `thematic_max_df` | `0.90` | Maximum fraction of papers containing an eligible n-gram |
| `thematic_ngram_mode` | `source_adjacent` | Use adjacent source tokens or `filtered_tokens` within each source span |
| `thematic_ranking` | `term_frequency` | Rank and weight the cloud by TF or `document_frequency` |
| `thematic_search_string`, `thematic_query_mode` | empty; `exact_phrase` | Query for vocabulary exclusion; alternatives: `constituent_words`, `wildcard`, `off` |
| `thematic_protected_phrases`, `thematic_thesaurus` | `()`; `None` | Protected expressions and a source-to-replacement mapping; an empty target excludes |
| `thematic_compare_query` | `False` | Compare the chosen exclusions against no query exclusion on the same papers; requires a query and lexical report |
| `term_map_config` | `None` | Defaults to `{"term_source": "concepts", "ngram_range": (1, 3), "split_phrases": ()}`. For overlapping words and bigrams choose `{"term_source": "lexical", "ngram_range": (1, 2)}`. |
| `term_map_text_field` | `Processed_Text` | Field for a single-field (`raw_text`) map; select `Title`, `Abstract`, `Author Keywords` or `Keywords Plus` to read original wording |
| `topic_model_min_df` | `2` | Topic-model document-frequency threshold |
| `topic_bin_duration` | `5` | Years in each topic-evolution interval |
| `run_corpus`, `run_geographic` | both `True` | Include the corpus and geographic report bundles independently |
| `advanced_analyses` | All seven | Choose from `summary`, `articles`, `authors`, `bradford`, `hot`, `team`, `landscape`; use an empty list for none |
| `run_thematic_preprocessing` | `True` | Include n-gram tables and word clouds; other text analyses can still prepare the text without this report |
| `run_topic_models` | `True` | Include automatic topic evaluation, assignments and evolution reports |
| `run_advanced_thematic` | `True` | Include topic impact, co-occurrence and specialization |
| `institutional_networks` | All three | Choose from `Global_All`, `Global_MCP`, `Global_SCP`; use an empty list for none |
| `run_communities` | `True` | Generate a community map for each selected global network |
| `regional_networks` | `()` | Exact (preset name, publication scope) pairs, e.g. `[("EU-27", "MCP"), ("OECD", "All")]`; scopes are `All`, `MCP`, `SCP` |
| `run_topic_institutional` | `True` | Run topic-specific institutional analysis when topic results are available |
| `community_top_n_global` | `50` | Institutions shown in global community figures |
| `run_term_map` | `False` | Include VOS term mapping in the workflow ZIP |
| `country_case_studies` | `()` | Country names, e.g. `["Japan", "Taiwan"]`, or `["Top country"]` for automatic selection |
| `run_topic_agreement` | `False` | Compare dominant LDA and NMF assignments in a labelled matrix |
| `topic_cooccurrence_model` | `"LDA"` | Choose `LDA` or `NMF` for co-occurrence in the advanced thematic report |
| `topic_cooccurrence_threshold` | `0.1` | Both LDA probabilities or relative NMF weights must exceed this value |
| `run_network_backbone` | `False` | Add a backbone for each selected global or regional map |
| `backbone_method` | `"disparity"` | Choose `disparity` or `strongest` |
| `backbone_alpha` | `0.05` | Significance threshold for the disparity filter |
| `backbone_top_n` | `10` | Number of strongest links to highlight |
| `run_time_machine` | `False` | Compare collaboration weights across periods on each selected map |
| `time_machine_periods` | `None` | Automatic split or two non-overlapping inclusive year ranges, e.g. `[[2010, 2015], [2016, 2022]]` |
| `discovery_reports` | `()` | Choose from `partnerships`, `database_sensitivity`, `radar`, `lineages`, `diversity` |
| `discovery_settings` | `None` | Options keyed by discovery report name |

Unknown configuration keys raise `ValueError`.

### Discovery reports in Python

To include all five reports in a workflow ZIP, add these options to the configuration passed to `run_chronotome`:

```python
config = {
    "discovery_reports": ["partnerships", "database_sensitivity", "radar", "lineages", "diversity"],
    "discovery_settings": {
        "radar": {"entity": "terms", "ngram": 2},
        "lineages": {"periods": [[2010, 2015], [2016, 2022]]},
    },
}
```

Use the resolved article table and the original ingestion result for source comparisons. For example, with Scopus and Web of Science exports from the same search:

```python
from chronotome import run_ingestion
from chronotome_core import run_entity_resolution
from chronotome_core.database_sensitivity import database_sensitivity
from chronotome_core.radar import run_radar

with open("scopus.csv", "rb") as scopus, open("wos.txt", "rb") as wos:
    ingestion = run_ingestion(scopus_files=[scopus], wos_files=[wos])
resolved = run_entity_resolution(ingestion["processed_data"])
papers = resolved["article_summary"]
comparison = database_sensitivity(papers, ingestion=ingestion, resolution=resolved)
print(comparison["tables"]["summary"])
bursts = run_radar(papers, entity="terms", ngram=2, min_documents=3)
print(bursts["bursts"].head())
```

For the other reports, use `discover_partnerships` and `partnership_papers` in `chronotome_core.partnerships`, `run_lineages` and `lineage_evidence` in `chronotome_core.lineages`, and `run_diversity` and `category_papers` in `chronotome_core.diversity`. Pass `linked_tables=ingestion["linked_tables"]` for linked classifications. For an existing institutional network, pass its full graph and displayed map edges to `network_backbone` in `chronotome_core.network_backbone`.

## Cite Chronotome (all versions)

[Popescu, Lilia](https://orcid.org/0009-0000-0276-2285), & [Iosupescu, Mihai-Sorin](https://orcid.org/0009-0009-2248-9875). (2026). *Chronotome: An open-source Python library for bibliometric analysis and network visualization* [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.22646134](https://doi.org/10.5281/zenodo.22646134)

Zenodo published v1 on September 7, 2026. This DOI covers all versions of the software.

## Security

The packaged launcher binds Streamlit to `127.0.0.1`. Uploaded bibliographic files and generated outputs are processed by the local Python process. See [SECURITY.md](SECURITY.md) for the project security policy.
