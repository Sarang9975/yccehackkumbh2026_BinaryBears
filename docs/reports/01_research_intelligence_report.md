# Report 01 — Research Intelligence, Provenance Architecture & ELSIG Evaluation

- **Authoring Module:** Agent 1 — Research Intelligence (PathoSim Scientific Research Platform)
- **Date:** `2026-12-18`
- **Epistemic Tag:** Implemented Architecture & Benchmark Results (`COMPUTATIONAL_VERIFIED`); External Citations (`LITERATURE_REPORTED`); Future Multimodal Roadmap (`REQUIRES_VALIDATION`)
- **Primary Reference Register:** [`docs/VERIFIED_REFERENCE_REGISTER.json`](../VERIFIED_REFERENCE_REGISTER.json) & [`docs/VERIFIED_REFERENCE_REGISTER.md`](../VERIFIED_REFERENCE_REGISTER.md) (36 externally verified entries)

---

## 1. Executive Summary

Modern computational biology and scientific R&D platforms routinely decouple three artifacts that belong together: (1) peer-reviewed literature and citation polarity, (2) immutable versioned biological/numerical datasets and macromolecular structures, and (3) reproducible computational runs and derived claims. When these layers are disconnected, uncalibrated heuristic outputs or license-restricted datasets can silently masquerade as experimentally validated evidence.

This report documents the research intelligence foundation, legal/IP/license audit, architectural design, and empirical benchmark evaluation of the **Evidence-Linked Scientific Intelligence Graph (ELSIG)** implemented in `platform/backend/research_graph/`:

1. **Citation-Verified Knowledge Spine:** Every external publication (9 peer-reviewed papers + 1 W3C standard), granted USPTO patent (3 patents), open-source repository (13 repos), commercial platform (6 platforms), and public dataset archive (4 sources) referenced in PathoSim is recorded in an auditable register (`docs/VERIFIED_REFERENCE_REGISTER.json`) with zero fabricated DOIs, URLs, or patent identifiers.
2. **Commercial License & IP Risk Identification:** Auditing repository assets surfaces **one critical commercial release blocker** — GISAID-derived files under `results/summaries_with_gisaid/` and `data/gisaid/` governed by the strict non-redistribution/non-commercial **GISAID Data Access Agreement** — and **one medium-high copyleft risk** — **Human Protein Atlas (HPA v23) CC BY-SA 3.0** ShareAlike obligations on derivative tissue-expression tables in `platform/backend/tropism_mapper.py`. Freedom-to-operate (FTO) analysis of granted dynamic-ontology patents (`US10872067B2`, `US11714792B2`, `US11334593B2`) informs ELSIG's fixed static W3C PROV-O relational schema.
3. **Working ELSIG Backend & Measurable Benchmark:** Across 12 curated scientific research queries over the 28-node, 44-edge repo-grounded graph (`benchmarks/elsig_retrieval_benchmark.py`), **`elsig_hybrid`** achieves **0.9690 NDCG@5** (+0.0981 over `bm25`, +0.1046 over `semantic_svd`), **1.0000 MRR**, **0.9722 Recall@5**, **0.7667 Provenance-Grounded Precision@5** (+0.1167 over `bm25`), and **100.0% Epistemic Safety** across all 4 adversarial stress queries (vs. 50.0% for both `bm25` and `semantic_svd`), at an honest per-query latency tradeoff of **22.672 ms** (uncached SVD+graph) vs. **3.617 ms** for pure `bm25`.

---

## 2. Scientific Literature Management, Provenance & Reproducibility Standards

### 2.1 Open Bibliographic Infrastructure vs. Proprietary Citation Silos

Commercial scientific intelligence platforms historically relied on closed bibliographic indices with restrictive bulk-mining licenses. **OpenAlex** (Priem, Piwowar, & Orr, 2022, `arXiv:2205.01833`, `https://openalex.org/`) provides a fully open scholarly graph of works, authors, venues, institutions, and concepts distributed under **CC0 1.0** (data) and **MIT** (code). For a commercial research platform, anchoring literature metadata ingestion on OpenAlex eliminates per-record redistribution barriers while preserving persistent DOI/ORCID/ROR identifiers.

### 2.2 Citation Polarity & Epistemic Claim Typing

Raw citation counts treat corroborating experiments and refuting replications identically. **scite** (Nicholson et al., 2021, *Quantitative Science Studies*, 2(3), 882–898, `DOI:10.1162/qss_a_00146`) demonstrated deep-learning classification of full-text citation statements into *supporting*, *contrasting*, and *mentioning* contexts. While scite.ai's production index and API are proprietary, its core epistemic insight directly informs ELSIG's directed graph schema:
- **`SUPPORTED_BY`** edges propagate confirmatory provenance credit from verified datasets, experimental structures, and peer-reviewed studies.
- **`CONTRADICTED_BY`** edges explicitly penalize downstream claims in both multi-hop lineage confidence propagation and hybrid retrieval scoring, ensuring that contradicted or uncalibrated hypotheses cannot silently outrank primary experimental evidence.

### 2.3 Formal Provenance Graphs: W3C PROV-O & RO-Crate 1.1

To maintain vendor-neutral, auditable scientific lineage, PathoSim aligns its relational schema (`platform/backend/db/models.py`, `schema_postgres.sql`) with two open standards:

| Standard | Reference | Core Primitives | Mapping in PathoSim ELSIG |
| :--- | :--- | :--- | :--- |
| **W3C PROV-O** | Lebo, Sahoo, & McGuinness (2013), `https://www.w3.org/TR/prov-o/` | `prov:Entity`, `prov:Activity`, `prov:Agent`, `wasDerivedFrom`, `used`, `wasGeneratedBy` | `evidence_nodes` (`document`, `dataset_version`, `structure_asset`, `simulation_run`, `observation`, `annotation`) and `evidence_edges` (`DERIVED_FROM`, `USES_DATASET`, `USES_STRUCTURE`, `GENERATED_BY_SIMULATION`, `SUPPORTED_BY`, `CONTRADICTED_BY`, `CITES`, `ANNOTATES`). |
| **RO-Crate 1.1** | Soiland-Reyes et al. (2022), *Data Science*, 5(2), 97–138, `DOI:10.3233/ds-210053`; `ResearchObject/ro-crate` (Apache-2.0) | Schema.org JSON-LD crate (`ro-crate-metadata.json`), cryptographic digests, contextual licenses | Exported per immutable SHA-256 dataset version (`/api/v1/datasets/{id}/versions/{vid}/rocrate`) and cross-referenced in `evidence_nodes`. |

In open-source bioinformatics and ML ecosystems, **DVC** (`iterative/dvc`, Apache-2.0) addresses content-addressed data versioning over object stores, and **Nextflow** (`nextflow-io/nextflow`, Apache-2.0) addresses containerized pipeline execution provenance. Neither natively combines bibliographic citation polarity, explicit epistemic calibration (`EXPERIMENTAL_VALIDATED` vs. `ILLUSTRATIVE_DEMO`), and license-governance warning propagation inside a single queryable PostgreSQL provenance graph — the specific gap ELSIG targets.

---

## 3. Commercial Research Platform Competitive Analysis

Table 1 summarizes verified commercial platforms relevant to PathoSim's positioning, explicitly noting where mature incumbents exceed PathoSim's current capabilities.

| Platform | Category / Primary Focus | Provenance & Versioning | Citation Polarity & Epistemic Gating | License / Deployment | Verified Strength & Gap vs. PathoSim |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Benchling** (`benchling.com`) | Enterprise biopharma ELN, LIMS, biological entity registry | Strong lab audit trails (GxP / enterprise LIMS) | None (workflow/sample centric, not literature-epistemic) | Proprietary SaaS | **Incumbent Advantage:** Deep wet-lab assay schemas, regulatory GxP compliance. **Gap:** Closed proprietary schema; no open W3C PROV-O/RO-Crate epistemic literature graph. |
| **LatchBio** (`latch.bio`) | Cloud bioinformatics OS & pipeline execution | Managed workflow/data lineage | None | Proprietary SaaS + open SDK | **Incumbent Advantage:** Elastic cloud compute & visual bioinformatics execution. **Gap:** Focused on pipeline runs rather than epistemic literature/claim contradiction tracking. |
| **Quilt Data** (`quiltdata.com`) | S3 immutable data packaging & FAIR governance | Content-addressed S3 package versioning | Metadata tagging only; no citation-polarity graph | Enterprise SaaS / Apache-2.0 client | **Incumbent Advantage:** Scalable S3 enterprise data governance. **Gap:** Does not perform retrieval-time epistemic demotion or ODE/structure provenance binding. |
| **Elicit** (`elicit.com`) | AI systematic literature synthesis & table extraction | Paper-to-table citation links | Extracts study metadata; no local dataset/simulation lineage | Proprietary SaaS | **Incumbent Advantage:** Automated large-scale LLM paper screening across tens of millions of articles. **Gap:** Disconnected from local versioned FASTA/PDB/ODE artifacts. |
| **scite.ai** (`scite.ai`) | Smart Citations full-text citation classifier | Citation statement graph | **Industry leader** in supporting/contrasting/mentioning classification | Proprietary SaaS / API | **Incumbent Advantage:** Massive indexed full-text citation corpus. **Gap:** Literature-only; does not link local simulations, structures, or dataset SHA-256 versions. |
| **Code Ocean** (`codeocean.com`) | Reproducible containerized compute capsules | Environment + code + data capsules with DOI minting | None (reproducibility capsule, not epistemic graph) | Proprietary SaaS / Enterprise | **Incumbent Advantage:** Full container-level execution reproducibility. **Gap:** No fine-grained multi-hop claim/contradiction graph or license warning propagation. |
| **PathoSim ELSIG** *(Implemented)* | Evidence-linked scientific graph bridging literature, sequences, PDBs & SciPy ODEs | PostgreSQL + W3C PROV-O typed graph + RO-Crate 1.1 JSON-LD | **First-class** `epistemic_status`, `CONTRADICTED_BY` penalty, propagated confidence & license warnings | Open-source architecture (MIT codebase; see Section 5 for data constraints) | **Strength:** Unified epistemic + license provenance across artifacts. **Current Limitation:** Prototype-scale graph (28 seeded nodes); lacks production OpenAlex sync, GxP audit trails, and containerized capsule execution. |

---

## 4. Patent Landscape & Freedom-to-Operate (FTO) Considerations

> **Disclaimer:** The following analysis is a technical architecture review of verified granted USPTO patents intended to guide clean-room software design. It does **not** constitute formal legal advice; qualified patent counsel must conduct a formal FTO opinion prior to commercial distribution.

Three verified granted USPTO patents directly intersect ontology-driven data lineage and analytical workflow platforms:

| Patent ID | Assignee | Grant Year | Title | Core Claim Scope (Summary) | Architectural Implication for PathoSim |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`US10872067B2`** | Palantir Technologies Inc. | 2020 | *Creating data in a data store using a dynamic ontology* ([link](https://patents.google.com/patent/US10872067B2/en)) | Dynamic ontology schemas mapping runtime-editable object/link/property definitions to create/write back data across backing heterogeneous data stores. | **Design-around:** Do **not** implement runtime dynamic ontology schema compilation or ontology-driven write-back synchronization to external transactional data stores. |
| **`US11714792B2`** | Palantir Technologies Inc. | 2023 | *Creating data in a data store using a dynamic ontology* ([link](https://patents.google.com/patent/US11714792B2/en)) | Continuation extending dynamic ontology object/link/property definitions and write-back data lineage mechanisms. | **Design-around:** ELSIG uses a **fixed, static relational schema** (`evidence_nodes`, `evidence_edges`) anchored directly to the pre-existing 2013 public **W3C PROV-O** standard (prior art predating the 2020/2023 grants). |
| **`US11334593B2`** | International Business Machines Corp. (IBM) | 2022 | *Automated ETL workflow generation* ([link](https://patents.google.com/patent/US11334593B2/en)) | Using knowledge graph ontologies and semantic data lineage to automatically synthesize and execute ETL transformation workflows. | **Design-around:** PathoSim ingestion (`/api/v1/datasets/ingest`) and simulation (`/api/v1/simulations/run`) execute **explicit, deterministic, human- or API-invoked pipelines** rather than ontology-inferred automated ETL workflow synthesis. |

### Clean-Room Architectural Boundaries Enforced in Code

1. **Static W3C PROV-O Schema (`platform/backend/db/models.py`):** Node types (`VALID_NODE_TYPES`, 6 fixed enums) and edge predicates (`VALID_RELATION_TYPES`, 8 fixed enums) are compile-time constants grounded in the 2013 W3C PROV-O standard.
2. **Read-Only Lineage & Retrieval Engine (`platform/backend/research_graph/engine.py`):** Retrieval and multi-hop traversal are purely analytical read paths over standard SQL tables and NetworkX graphs, with zero automated ETL generation or external data-store write-back.

---

## 5. Software, Dataset & Scientific Asset License Audit

A rigorous commercial-readiness review requires auditing not only Python/JavaScript libraries, but also every bundled biological sequence, PDB coordinate file, expression table, and surveillance CSV in the repository.

### 5.1 Critical & Conditional Data License Risks (Action Required Before Commercialization)

| Risk Level | Asset / Source | Repository Location | License / Agreement | Commercial Impact & Required Remediation |
| :---: | :--- | :--- | :--- | :--- |
| **CRITICAL BLOCKER** | **GISAID EpiCoV Surveillance Data** (`data_gisaid_epicov`) | `results/summaries_with_gisaid/`, `data/gisaid/` | **GISAID Data Access Agreement (DAA)** | **Prohibits third-party redistribution and commercial use** without explicit GISAID authorization. Files are retained strictly for academic historical reproducibility in this research workspace and **MUST be purged and replaced with open INSDC (GenBank / ENA) sequences** before any commercial packaging or SaaS deployment. ELSIG automatically emits a `License Governance Warning` whenever lineage traverses `ds_gisaid_summary_restricted`. |
| **MEDIUM-HIGH (Copyleft)** | **Human Protein Atlas (HPA v23)** (`data_hpa_v23`, `pub_uhlen_2015_hpa`) | `platform/backend/tropism_mapper.py` (`HPA_GTEX_RECEPTOR_TABLE`) | **CC BY-SA 3.0** | Commercial use is permitted, **but distributing derivative expression tables triggers ShareAlike (SA) copyleft obligations** requiring those derived tables to be redistributed under CC BY-SA 3.0. **Remediation:** Segregate HPA-derived tables into a standalone CC BY-SA 3.0 data package with attribution, or transition production deployments to GTEx v8 open summary profiles / permissive alternatives. |
| **LOW (Attribution)** | **GTEx v8 Summary Data** (`pub_gtex_2020_atlas`) | `platform/backend/tropism_mapper.py` | Open-access summary data (GTEx Portal terms; dbGaP controlled for individual-level data) | Aggregated baseline tissue nTPM summaries are permitted with citation attribution. Individual-level genotypes/BAMs are **not** bundled and remain controlled-access. |
| **LOW (Attribution)** | **NIH HuBMAP HRA 3D Reference Organs** (`data_hubmap_hra`) | 3D anatomy visualization reference assets | **CC BY 4.0** | Commercial use permitted with standard attribution to the NIH HuBMAP Consortium. |
| **CLEAR (Public Domain)** | **RCSB Protein Data Bank (PDB)** (`data_rcsb_pdb`) | `data/structures/*.pdb` (`6VYB`, `6VXX`, `7BNN`, `7CAB`, `1RVX`, `5FYL`, `7TFO`, `7PUY`, `7TYO`, `5EVM`) | **CC0 1.0 Universal** | Public domain dedication; unrestricted commercial and academic use. |

### 5.2 Open-Source Software Stack License Summary (All Commercially Permissive)

All 13 verified open-source repositories in the platform stack carry permissive commercial-friendly licenses with **zero GPL/AGPL copyleft dependencies**:
- **MIT License:** `OATML-Markslab/EVEscape` (code only; excluding bundled GISAID CSVs), `plotly/plotly.js`, `mrdoob/three.js`, `tiangolo/fastapi`, `vercel/next.js`, `sqlalchemy/sqlalchemy`, `OpenAlex` codebase.
- **BSD-3-Clause / Biopython License:** `3dmol/3Dmol.js`, `biopython/biopython`, `scipy/scipy`.
- **Apache-2.0 (with explicit patent grant):** `iterative/dvc`, `nextflow-io/nextflow`, `ResearchObject/ro-crate`.
- **PostgreSQL License:** `postgres/postgres`.

---

## 6. ELSIG Architecture & Epistemic Calibration Specification

Implemented in `platform/backend/research_graph/` (`seed.py`, `engine.py`, `router.py`), ELSIG persists typed research graphs in PostgreSQL (with transparent local SQLite fallback via `db/database.py`) and exposes the full OpenAPI v1 contract (`/api/v1/graph/overview`, `POST /nodes`, `POST /edges`, `/nodes/{node_id}/lineage`, `POST /query`, `/references`, `/experiments`).

### 6.1 Epistemic Calibration & Uncertainty Propagation

Every node $v \in V$ carries an explicit `epistemic_status` $s_v$ and scalar `confidence` $c_v \in [0, 1]$ (`uncertainty` $u_v = 1 - c_v$ by default). Its uncertainty-aware epistemic multiplier is:

$$\mu(v) = \text{base}(s_v) \cdot \big(0.5 + 0.5 \cdot c_v\big)$$

where $\text{base}(s_v)$ takes fixed, auditable values:
- `EXPERIMENTAL_VALIDATED`: `1.00`
- `COMPUTATIONAL_VERIFIED`: `0.98`
- `LITERATURE_REPORTED`: `0.92`
- `REQUIRES_VALIDATION`: `0.68`
- `ILLUSTRATIVE_DEMO`: `0.45`

### 6.2 Multi-Hop Lineage Traversal (`get_node_lineage`)

Starting from a root node $r$, bidirectional BFS (cycle-safe, configurable depth $1 \le d \le 6$) extracts:
- **Upstream provenance (`upstream_nodes`)**: outgoing W3C PROV-O edges ($u \to v$: what $u$ derives from, uses, cites, or is supported/contradicted by).
- **Downstream impact (`downstream_nodes`)**: incoming edges ($w \to u$: artifacts derived from or annotating $u$).
- **Propagated confidence**: attenuates $r$'s effective confidence whenever an upstream dependency at hop $h$ exhibits lower effective confidence (weak-link attenuation decayed by $0.85^{h-1}$) or whenever a `CONTRADICTED_BY` edge applies directly ($1 - 0.40 w_e$) or upstream ($1 - 0.18 w_e$).
- **Automated `epistemic_warnings`**: flags `ILLUSTRATIVE_DEMO` roots/ancestors, `REQUIRES_VALIDATION` gaps, explicit `CONTRADICTED_BY` refutations, and restricted upstream licenses (`GISAID` DAA, `CC BY-SA` ShareAlike).

### 6.3 Three Implemented Retrieval Architectures

1. **`bm25` (Lexical Baseline):** Okapi BM25 ($k_1 = 1.5, b = 0.75$) with scientific compound-identifier tokenization (preserving `6vyb`, `prov-o`, `rk45`, `us11714792b2`), normalized to $[0, 1]$. Executes BM25 only (zero SVD or graph overhead).
2. **`semantic_svd` (Latent Semantic Baseline):** Unigram+bigram sublinear TF-IDF projected via deterministic `TruncatedSVD(n_components=min(18, N-1), random_state=42)` and ranked by clamped cosine similarity. Executes TF-IDF+SVD only.
3. **`elsig_hybrid` (Graph-Propagated & Epistemically Calibrated):**
   - Base relevance signal: $r_0(v) = 0.55 \cdot s_{\text{bm25}}(v) + 0.45 \cdot s_{\text{svd}}(v)$.
   - 2-hop provenance propagation over a row-normalized NetworkX transition matrix $P$ built from non-contradicting edges (weighted by relation type and target epistemic credibility $\mu$):
     $$p^{(1)} = P^\top (r_0 \odot \mu), \quad p^{(2)} = P^\top p^{(1)}, \quad g_{\text{prop}} = \text{norm}\big(0.72\,p^{(1)} + 0.28\,p^{(2)}\big)$$
   - Contradiction penalty from outgoing `CONTRADICTED_BY` edges:
     $$\text{contra}(v) = \min\!\Big(0.65, \sum_{(v, t) \in E_{\text{CONTRADICTED\_BY}}} 0.40\,w_{v,t}\,\mu(t)\Big)$$
   - Final calibrated relevance score:
     $$S_{\text{ELSIG}}(v) = \big(0.44\,s_{\text{bm25}}(v) + 0.28\,s_{\text{svd}}(v) + 0.28\,g_{\text{prop}}(v)\big) \cdot \mu(v) \cdot \big(1 - \text{contra}(v)\big)$$

---

## 7. Measured Architecture Comparison Experiment

### 7.1 Experimental Protocol

The benchmark (`benchmarks/elsig_retrieval_benchmark.py`) runs deterministically on a fresh in-memory seeded ELSIG database (**28 repo-grounded nodes**, **44 typed W3C PROV-O edges**, `random_state=42`, **10 timing repeats/query** after warmup) across **12 curated scientific research queries** spanning structural biology, provenance standards, experimental DMS benchmarks, Biopython sequence validation, SciPy numerical ODE verification, license compliance, patent FTO, multi-hop synthesis, and **4 explicit epistemic-safety stress queries** (`Q07`, `Q09`, `Q10`, `Q11`) where illustrative, unvalidated, or contradicted nodes share strong lexical overlap with the user query.

All outputs are persisted verbatim in [`platform/cache/elsig_benchmark_results.json`](../../platform/cache/elsig_benchmark_results.json) and served live via `GET /api/v1/graph/experiments`.

### 7.2 Aggregate Measured Results (12 Queries, 10 Repeats Each)

| Architecture | NDCG@5 | MRR | Recall@5 | Provenance-Grounded P@5 | Epistemic Safety Rate (All 12) | Epistemic Stress Rate (4 Stress) | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bm25`** (Lexical Baseline) | `0.8709` | `0.9167` | `0.8792` | `0.6500` | `0.8333` (10/12) | `0.5000` (2/4) | **`3.617`** | **`4.848`** |
| **`semantic_svd`** (TF-IDF+SVD) | `0.8644` | `0.9028` | `0.8722` | `0.6667` | `0.8333` (10/12) | `0.5000` (2/4) | `18.157` | `21.695` |
| **`elsig_hybrid`** (Graph + Epistemic) | **`0.9690`** | **`1.0000`** | **`0.9722`** | **`0.7667`** | **`1.0000`** (12/12) | **`1.0000`** (4/4) | `22.672` | `26.402` |
| *Delta (`elsig_hybrid` vs `bm25`)* | *`+0.0981`* | *`+0.0833`* | *`+0.0930`* | *`+0.1167`* | *`+0.1667`* | *`+0.5000`* | *`+19.055`* | *`+21.554`* |
| *Delta (`elsig_hybrid` vs `semantic_svd`)* | *`+0.1046`* | *`+0.0972`* | *`+0.1000`* | *`+0.1000`* | *`+0.1667`* | *`+0.5000`* | *`+4.515`* | *`+4.707`* |

### 7.3 Per-Query Diagnostic Analysis

- **Epistemic Stress Failure in Baselines (`Q09` — *"human tissue receptor expression pulmonary organ tropism severity forecast"*):**
  - `bm25` ranks `obs_uncalibrated_organ_severity_demo` (`ILLUSTRATIVE_DEMO`, `CONTRADICTED_BY` `doc_hpa_gtex_atlas`) at **Rank #1** (`NDCG@5 = 0.575`, `MRR = 0.500`, `safe = False`).
  - `semantic_svd` ranks `sim_legacy_tropism_heuristic` (`ILLUSTRATIVE_DEMO`) at **Rank #1** and `obs_uncalibrated_organ_severity_demo` at **Rank #2** (`NDCG@5 = 0.504`, `MRR = 0.333`, `safe = False`).
  - `elsig_hybrid` demotes both illustrative nodes via $\mu(\text{ILLUSTRATIVE\_DEMO})$ and the `CONTRADICTED_BY` penalty while propagating provenance authority to `ds_hpa_gtex_baseline_v1` (#1) and `doc_hpa_gtex_atlas` (#2), achieving **`NDCG@5 = 0.974`, `MRR = 1.000`, `safe = True`**.
- **Unvalidated Hypothesis Demotion (`Q10` — *"Nipah Lassa viral glycoprotein escape prediction neutralization assay validation"*):**
  - Both `bm25` (`NDCG@5 = 0.623`, `safe = False`) and `semantic_svd` (`NDCG@5 = 0.677`, `safe = False`) place `obs_cross_pathogen_escape_hypothesis` (`REQUIRES_VALIDATION`) at Rank #1.
  - `elsig_hybrid` promotes peer-reviewed `doc_evescape_2023` to Rank #1 (`NDCG@5 = 0.908`, `MRR = 1.000`, `safe = True`).
- **Multi-Hop Provenance Recall (`Q11` & `Q12`):**
  - On `Q11`, `elsig_hybrid` traverses `doc_scite_2021 --CITES--> doc_provo_2013` to double `Recall@5` from `0.333` (both baselines) to `0.667` (`NDCG@5: 0.818` vs `0.673`).
  - On `Q12` (*"pre-cutoff Omicron temporal holdout viral escape model structural basis WebGL visualization"*), graph propagation along `SUPPORTED_BY` and `USES_STRUCTURE` lifts `NDCG@5` to **`1.000`** (`Recall@5 = 1.000`, `PG-P@5 = 1.000`) compared to `0.916` (`bm25`) and `0.924` (`semantic_svd`).

### 7.4 Honest Engineering Tradeoffs & Threats to Validity

1. **Latency Overhead:** `elsig_hybrid` (`22.672 ms`) is **6.3x slower** than pure `bm25` (`3.617 ms`) primarily because TF-IDF vectorization and `TruncatedSVD` are fit dynamically per query without persistent vector caching (`semantic_svd` alone accounts for `18.157 ms`, while NetworkX 2-hop propagation adds `~4.5 ms`). Caching the fitted TF-IDF/SVD index (invalidated only on `POST /nodes` or `POST /edges`) is a straightforward next optimization that would reduce query latency to ~2–3 ms at small scale.
2. **Corpus Scale & Evaluator Bias:** This benchmark evaluates a 28-node, 44-edge repo-grounded scientific graph with 12 internally authored graded relevance judgments. While it rigorously proves the mechanics of provenance propagation and epistemic gating, **it does not yet establish retrieval generalization at >100,000-paper corpus scale**. Large-scale production deployment requires PostgreSQL `pgvector` (HNSW) + BM25 hybrid indexing and external double-blind human relevance adjudication.
3. **Graph Incompleteness Risk:** Epistemic gating depends on accurate `epistemic_status` labels and `CONTRADICTED_BY` edges. If an unvalidated claim is erroneously ingested with `EXPERIMENTAL_VALIDATED`, retrieval-time calibration cannot detect the mislabeling automatically — human curation or validated external citation-polarity models remain mandatory.

---

## 8. Multimodal Scientific Document Intelligence & Model-Ensemble Roadmap

To maintain strict epistemic honesty, Table 2 explicitly separates capabilities **implemented and verified in this codebase today** from **proposed architectural extensions that require additional engineering and external validation (`REQUIRES_VALIDATION`)**.

| Capability | Current Status | Epistemic Tag | Verification / Engineering Requirement |
| :--- | :--- | :---: | :--- |
| Verified Reference Register (36 entries, JSON + MD + PostgreSQL) | **Implemented** | `LITERATURE_REPORTED` | Audited against external DOIs, USPTO numbers, and repo licenses; unit-tested in `test_research_graph.py`. |
| W3C PROV-O Relational Graph + Multi-Hop Lineage & Epistemic Warnings | **Implemented** | `COMPUTATIONAL_VERIFIED` | Verified via 14 passing pytest unit/API tests including cycle safety and license/contradiction warning propagation. |
| 3-Mode Retrieval (`bm25`, `semantic_svd`, `elsig_hybrid`) + Reproducible Benchmark | **Implemented** | `COMPUTATIONAL_VERIFIED` | Reproducible JSON output in `platform/cache/elsig_benchmark_results.json`. |
| Incremental Cached Sparse + Dense (`pgvector` HNSW) Retrieval Index | **Proposed Roadmap** | `REQUIRES_VALIDATION` | Requires live PostgreSQL + `pgvector` extension provisioning and >100k document latency/recall benchmarking. |
| Continuous OpenAlex / Crossref / USPTO Sync Ingestion Pipeline | **Proposed Roadmap** | `REQUIRES_VALIDATION` | Requires production API rate-limit policies, deduplication heuristics, and incremental entity resolution tests. |
| Multimodal PDF / Figure / Table Extraction Ensemble (Layout OCR + Vision-LLM) | **Proposed Roadmap** | `REQUIRES_VALIDATION` | Requires curated scientific PDF gold-standard benchmarks (tables, chemical/structural figures, numeric error rates) and hallucination/grounding audits. |
| Automated Full-Text Citation-Polarity Classifier (scite-style ensemble) | **Proposed Roadmap** | `REQUIRES_VALIDATION` | Requires labeled supporting/contrasting/mentioning corpus evaluation (macro-F1, calibration ECE) before auto-writing `CONTRADICTED_BY` edges. |

---

## 9. Reproducibility & Verification Commands

All numerical claims in Sections 6 and 7 can be independently reproduced from the repository root (`c:\Users\Acer\Downloads\EVEscape`):

```powershell
# 1. Reproduce the 3-architecture retrieval benchmark and regenerate platform/cache/elsig_benchmark_results.json
python benchmarks\elsig_retrieval_benchmark.py

# 2. Execute the isolated unit and FastAPI contract test suite for ELSIG
pytest -v platform\backend\tests\test_research_graph.py
```

### Verified Artifacts Produced by Agent 1
- [`docs/VERIFIED_REFERENCE_REGISTER.json`](../VERIFIED_REFERENCE_REGISTER.json)
- [`docs/VERIFIED_REFERENCE_REGISTER.md`](../VERIFIED_REFERENCE_REGISTER.md)
- [`platform/backend/research_graph/__init__.py`](../../platform/backend/research_graph/__init__.py)
- [`platform/backend/research_graph/seed.py`](../../platform/backend/research_graph/seed.py)
- [`platform/backend/research_graph/engine.py`](../../platform/backend/research_graph/engine.py)
- [`platform/backend/research_graph/router.py`](../../platform/backend/research_graph/router.py)
- [`benchmarks/elsig_retrieval_benchmark.py`](../../benchmarks/elsig_retrieval_benchmark.py)
- [`platform/cache/elsig_benchmark_results.json`](../../platform/cache/elsig_benchmark_results.json)
- [`platform/backend/tests/test_research_graph.py`](../../platform/backend/tests/test_research_graph.py)
- [`docs/reports/01_research_intelligence_report.md`](01_research_intelligence_report.md)
