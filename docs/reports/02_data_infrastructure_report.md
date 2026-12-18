# PathoSim Engineering & Research Report 02: Reproducible Biological Data Infrastructure

**Author:** Agent 2 — Data Infrastructure Engineering  
**Platform:** PathoSim Evidence-Linked Scientific Intelligence Platform (`v2.0.0`)  
**Owned Implementation:** `platform/backend/data_infra/` · `platform/backend/tests/test_data_infra.py`  
**API Surface:** `/api/v1/datasets/*` (conforms to `docs/API_CONTRACTS.md` Section 3)

---

## 1. Executive Summary & Scope Boundary

Reproducible computational biology fails most frequently at the data ingestion boundary: silently accepted malformed FASTA files, untracked edits to sequence panels, inconsistent handling of IUPAC ambiguity codes across tools, and broken provenance between raw sequence snapshots and downstream analyses.

The **PathoSim Data Infrastructure** module (`platform/backend/data_infra/`) provides a deterministic, PostgreSQL-first sequence ingestion, validation, descriptive analytics, content-addressed versioning, structural diffing, and standards-compliant provenance export layer tightly coupled to the **Evidence-Linked Scientific Intelligence Graph (ELSIG)**.

### Critical Scope Boundary

> Biological sequence processing in `data_infra/` is **strictly limited** to data handling, format validation, header metadata extraction, descriptive sequence statistics (length distributions, canonical/ambiguous residue composition, GC%, molecular weight, aromaticity, instability index, isoelectric point, GRAVY hydropathy, Shannon entropy, SHA-256 deduplication), immutable dataset versioning, version diffing, and W3C PROV-O / RO-Crate 1.1 provenance generation. No predictive biological hazard, virulence, immune-escape forecasting, or pathogen engineering logic exists anywhere in this module.

### Delivered Artifacts

| File | Responsibility |
| :--- | :--- |
| `platform/backend/data_infra/parser.py` | Biopython-backed FASTA pre-validator & parser (`Bio.SeqIO`), IUPAC alphabet detector, UniProt/NCBI/custom header extractor, descriptive sequence analytics (`gc_fraction`, `ProteinAnalysis`, Shannon entropy), canonical SHA-256 digest, and Plotly obsidian-theme figure builders. |
| `platform/backend/data_infra/rocrate.py` | W3C PROV-O & RO-Crate 1.1 JSON-LD (`@context: "https://w3id.org/ro/crate/1.1/context"`) provenance manifest builder capturing dataset snapshots, SHA-256 digests, `prov:wasDerivedFrom` version lineage, software agents, and licenses. |
| `platform/backend/data_infra/versioning.py` | SQLAlchemy 2.0 immutable dataset versioning, no-op duplicate ingest detection, rollback recording, structural sequence/metric diffing, and automatic ELSIG `dataset_version` node + `DERIVED_FROM` edge persistence. |
| `platform/backend/data_infra/seed.py` | Idempotent seeder ingesting all 6 real public UniProt FASTA files from `data/sequences/` into 4 versioned datasets (5 immutable snapshots, including a real `v1 -> v2` multi-version glycoprotein panel). |
| `platform/backend/data_infra/router.py` | FastAPI `APIRouter` mounted at `/api/v1/datasets` implementing all 8 contract endpoints (`GET /`, `POST /validate`, `POST /ingest`, `POST /ingest-file`, `GET /{id}/versions`, `GET /{id}/versions/{vid}`, `GET /{id}/diff`, `GET /{id}/versions/{vid}/rocrate`). |
| `platform/backend/tests/test_data_infra.py` | 20-test automated `pytest` verification suite covering parsing, edge cases, header extraction, SHA-256 determinism, versioning, diffing, RO-Crate 1.1, ELSIG lineage, seeder idempotency, PostgreSQL DDL, and HTTP router endpoints. |

---

## 2. FASTA Parsing Standards, Validation Hardening & Header Metadata Extraction

### 2.1 Why `Bio.SeqIO` Alone Is Insufficient for Strict Ingestion

The FASTA text format (originally introduced by Pearson & Lipman, 1988) lacks a single formal RFC grammar, leading standard bioinformatics parsers—including Biopython's `Bio.SeqIO.parse(..., "fasta")`—to adopt permissive behaviors that can mask upstream data corruption:

1. **Silent preamble skipping:** `Bio.SeqIO.parse` ignores any non-comment text appearing before the first `>` line rather than raising an error, which silently drops truncated files missing their opening header.
2. **Permissive empty records:** Headers followed immediately by another `>` or EOF yield zero-length `SeqRecord` objects without raising exceptions.
3. **Unchecked character alphabets:** `Bio.SeqIO` accepts arbitrary ASCII strings (digits, punctuation, HTML error pages accidentally saved as `.fasta`) inside sequence lines.

To combine Biopython's battle-tested sequence parsing with strict data-quality guarantees, `parser.py` executes a two-stage pipeline:

```mermaid
flowchart LR
    RAW["Raw FASTA Text / UploadFile"] --> PRE["Stage 1: Structural Pre-Validator\n(non-empty, leading '>', non-empty ID,\nno inline '>', no zero-length records)"]
    PRE -->|Structural Errors| REJ["Structured Rejection\nvalid=false + errors[]"]
    PRE -->|Valid Structure| SEQIO["Stage 2: Biopython Bio.SeqIO.parse\n+ Gap/Whitespace Normalization"]
    SEQIO --> ALPHA["IUPAC Alphabet Detector\n(auto | protein | dna | rna)"]
    SEQIO --> HDR["Multi-Standard Header Extractor\n(SwissProt / TrEMBL / NCBI / Custom)"]
    ALPHA --> STATS["Descriptive Analytics\n(gc_fraction / ProteinAnalysis / Entropy)"]
    STATS --> HASH["Canonical Sorted SHA-256\n+ Duplicate Sequence & ID Checks"]
    HASH --> OUT["Validation Payload + Plotly Figures"]
```

### 2.2 IUPAC Alphabet Validation & Deterministic Auto-Detection

The validator enforces standard IUPAC symbol sets:

- **Canonical DNA:** `{A, C, G, T}` · **Ambiguous DNA:** `{R, Y, W, S, K, M, B, D, H, V, N}`
- **Canonical RNA:** `{A, C, G, U}` · **Ambiguous RNA:** `{R, Y, W, S, K, M, B, D, H, V, N}`
- **Canonical Protein (20 AA):** `{A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y}`
- **Ambiguous / Extended Protein:** `{B, Z, J, U, O, X, *}`

Because all four canonical DNA bases `{A, C, G, T}` are a proper subset of the 20 canonical amino acids, naïve set-subset checks misclassify short A/C/G/T-rich peptides or degenerate DNA sequences. `parser.py` resolves this deterministically:

1. If an explicit `alphabet_hint` (`protein`, `dna`, or `rna`) is supplied, every symbol is validated strictly against that IUPAC set (e.g., `U` in `dna` or `T` in `rna` triggers an immediate error).
2. In `alphabet_hint="auto"` mode:
   - Any character outside `VALID_PROTEIN | VALID_DNA | VALID_RNA` (e.g., digits `0-9`, symbols `@#$%!`) fails validation.
   - Alignment gap characters (`-`) are stripped with an explicit provenance warning so aligned FASTAs can be ingested without silently distorting residue frequencies or crashing `ProteinAnalysis`.
   - Any protein-exclusive residue (`E, F, I, L, P, Q, Z, J, O, X, *`) immediately classifies the record as `protein`.
   - Otherwise, nucleotide vs. peptide identity is decided using `T`/`U` exclusivity combined with canonical nucleotide fraction thresholds (`>= 0.80` for `{A,C,G,T/U,N}` or `>= 0.50` canonical bases within `VALID_DNA`/`VALID_RNA`).
   - Across multi-record files, if all records share one alphabet, `detected_alphabet` equals that alphabet; if multiple alphabets coexist, `detected_alphabet = "mixed"` with an explicit warning.

### 2.3 Multi-Standard FASTA Header Metadata Extraction

`parse_fasta_header()` normalizes heterogeneous biological database conventions into a uniform metadata record (`record_id`, `accession`, `database`, `description`, `organism`, `gene_name`, `metadata_kv`):

| Convention | Example Input Header | Extracted `database` / `accession` / Key Fields |
| :--- | :--- | :--- |
| **UniProtKB / Swiss-Prot** | `>sp\|P0DTC2\|SPIKE_SARS2 Spike glycoprotein OS=Severe acute respiratory syndrome coronavirus 2 OX=2697049 GN=S PE=1 SV=1` | `SwissProt` · `P0DTC2` · `organism="Severe acute respiratory syndrome coronavirus 2"` · `gene_name="S"` · `OX/PE/SV/entry_name` in `metadata_kv` |
| **UniProtKB / TrEMBL** | `>tr\|Q2N0S6\|Q2N0S6_9HIV1 Envelope glycoprotein gp160 OS=Human immunodeficiency virus 1 OX=11676 GN=env PE=1 SV=1` | `TrEMBL` · `Q2N0S6` · `organism="Human immunodeficiency virus 1"` · `gene_name="env"` |
| **NCBI RefSeq / GenBank** | `>ref\|YP_009724390.1\| surface glycoprotein [Severe acute respiratory syndrome coronavirus 2]` | `RefSeq` · `YP_009724390.1` · trailing `[Organism]` stripped cleanly into `organism` |
| **Legacy NCBI GI + DB** | `>gi\|1796318598\|gb\|QHD43416.1\| surface glycoprotein [SARS-CoV-2]` | `GenBank` · `QHD43416.1` · `gi="1796318598"` preserved in `metadata_kv` |
| **NCBI Bracketed KV** | `>lcl\|NC_045512.2_cds_1 [gene=ORF1ab] [protein=ORF1ab polyprotein] [organism=SARS-CoV-2]` | `NCBI-Local` · `gene_name="ORF1ab"` · `organism="SARS-CoV-2"` |
| **Custom Pipe / KV** | `>lab_clone_04\|organism=Escherichia_coli\|gene=lacZ\|batch=2026Q1 Beta-galactosidase fragment` | `Custom` · `accession="lab_clone_04"` · `organism`, `gene_name`, `batch` extracted |

---

## 3. Biopython Descriptive Sequence Analytics Methodology

All descriptive calculations rely on verified Biopython `1.89` implementations plus standard information-theoretic formulations:

1. **Sequence Length & Composition Distributions:** Exact per-record length, pooled residue/base relative frequency table, canonical vs. ambiguous residue counts, and dataset-level min, max, mean, median, and total residues.
2. **Shannon Sequence Entropy ($H$):** Computed in bits over observed symbol frequencies $p_i = n_i / L$:
   $$H = -\sum_{i} p_i \log_2(p_i)$$
   Bounded by $0 \le H \le 2.0$ bits for canonical 4-base DNA/RNA and $0 \le H \le \log_2(20) \approx 4.3219$ bits for canonical 20-AA proteins. Low entropy flags low-complexity or homopolymer regions during data QC.
3. **Nucleotide GC% and AT/AU Ratio (`dna`/`rna`):** Uses `Bio.SeqUtils.gc_fraction(seq, ambiguous="remove") * 100.0` so ambiguous IUPAC bases (`N`, `R`, `Y`, etc.) neither inflate nor dilute the denominator. When all bases are ambiguous, `gc_percent` is explicitly `null` with a warning. `at_au_ratio` reports $(n_A + n_{T/U}) / (n_G + n_C)$ when $n_G + n_C > 0$.
4. **Canonical 20-AA Protein Projection (`Bio.SeqUtils.ProtParam.ProteinAnalysis`):**
   Biopython's `ProteinAnalysis` tables (average residue masses, Guruprasad dipeptide instability weights, Bjellqvist $\text{p}K_a$ values, Kyte-Doolittle hydropathy values) are rigorously defined only for the 20 canonical amino acids. Rather than raising an unhandled `KeyError` or silently substituting arbitrary masses for `X`, `B`, `Z`, `J`, `U`, `O`, or `*`, `parser.py` projects the sequence onto `CANONICAL_AA`, computes:
   - **Molecular Weight (Da):** Sum of monoisotopic/average residue masses minus water loss per peptide bond (`pa.molecular_weight()`).
   - **Aromaticity:** Relative frequency of Phe + Trp + Tyr (Lobry & Gautier, 1994; `pa.aromaticity()`).
   - **Instability Index:** Dipeptide stability weight sum (Guruprasad et al., 1990; `pa.instability_index()`, guarded for $L \ge 2$).
   - **Isoelectric Point (pI):** Iterative charge-neutrality bisection using Bjellqvist et al. (1993) $\text{p}K_a$ parameters (`pa.isoelectric_point()`).
   - **GRAVY Hydropathy:** Mean Kyte & Doolittle (1982) hydropathy score (`pa.gravy()`).
   Whenever non-canonical residues are excluded from the projection, an explicit warning enumerating the excluded symbol count and types is attached to the validation response and persisted with the dataset version.

### 3.1 Measured Descriptive Analytics on Real Repository FASTAs (`data/sequences/`)

All six public UniProt FASTA files stored in `data/sequences/` were processed directly through `validate_and_analyze_fasta()`:

| File (`data/sequences/`) | DB | Accession | Length (aa) | MW (Da) | pI | GRAVY | Instability | Aromaticity | Entropy (bits) | Seq SHA-256 (16-hex) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `SPIKE_SARS2.fasta` | SwissProt | `P0DTC2` | 1,273 | 141,176.82 | 6.24 | -0.0792 | 33.01 | 0.1123 | 4.1591 | `794d56c4e53ad151` |
| `Q2N0S6_9HIV1.fasta` | TrEMBL | `Q2N0S6` | 860 | 97,305.71 | 9.04 | -0.2017 | 38.10 | 0.0884 | 4.1897 | `589bb7237e6979c2` |
| `GLYCP_NIPAV.fasta` | SwissProt | `Q9IH62` | 602 | 67,038.26 | 8.58 | -0.1781 | 34.56 | 0.0880 | 4.1455 | `4e1ca38e38fcdb87` |
| `A0A2Z5U3Z0_9INFA.fasta` | Custom | `A0A2Z5U3Z0_9INFA` | 565 | 63,398.93 | 6.41 | -0.3650 | 37.69 | 0.1009 | 4.1753 | `dd59e044f454224e` |
| `FUS_NIPAV.fasta` | SwissProt | `Q9IH63` | 546 | 60,281.28 | 5.85 | +0.1947 | 38.00 | 0.0696 | 4.0518 | `0096e836b52fc241` |
| `GLYC_LASSJ.fasta` | SwissProt | `P08669` | 491 | 55,812.87 | 7.54 | -0.0992 | 38.03 | 0.1018 | 4.2108 | `240ea81aacb55bf9` |

All six sequences are 100% canonical 20-AA proteins (`ambiguous_count = 0`), with Shannon entropies spanning `4.0518–4.2108` bits (near the 4.3219-bit uniform ceiling) and zero duplicate sequences.

---

## 4. Content-Addressed Dataset Versioning vs. DVC, Quilt, and LakeFS

### 4.1 Canonical Content Addressing

Raw file-byte hashing (such as Git blob SHA or `sha256sum` on raw `.fasta` files) produces spurious version churn whenever line-wrapping widths change (60 vs. 80 columns), Windows CRLF line endings convert to Unix LF, sequence case changes, or FASTA record order is permuted.

`compute_content_sha256()` instead hashes the **canonicalized semantic representation**:

```text
sorted_pairs = sort_lexicographically([(record_id, upper_no_ws_seq), ...])
canonical_bytes = "\n".join(f">{rid}\n{seq}" for rid, seq in sorted_pairs).encode("utf-8")
content_sha256 = SHA256(canonical_bytes).hexdigest()
```

This guarantees three invariants verified in `test_data_infra.py`:
1. **Order & formatting invariance:** Permuting record order, changing `\r\n` to `\n`, or re-wrapping lines produces the exact same 64-character hex digest.
2. **Cryptographic sensitivity:** Any single-residue substitution, insertion, deletion, or identifier edit changes `content_sha256`.
3. **Clean duplicate & rollback semantics:**
   - Re-ingesting content whose `content_sha256` matches the **latest** version of a dataset is treated as a **no-op duplicate ingest** (no redundant immutable row is created; the existing snapshot is returned with an explicit warning).
   - Re-ingesting content matching an **earlier** non-latest version (`v1 -> v2 -> v1`) appends a new immutable version `v3` whose `parent_version_id = v2` with a rollback warning, preserving strict append-only audit history.

### 4.2 Architectural Comparison with Industry Data-Versioning Systems

| Capability | **PathoSim Data Infrastructure** | **DVC (Data Version Control)** | **Quilt Data** | **LakeFS / Git LFS** |
| :--- | :--- | :--- | :--- | :--- |
| **Content Granularity** | Sequence-record semantic hash (`(id, seq)` canonical SHA-256) | File/directory MD5/SHA-256 | S3 object/package top-hash | File/object-level commit hash |
| **Biological Domain Validation** | Native Biopython FASTA validation, IUPAC alphabets, ProtParam stats | Format-agnostic (requires custom CI hooks) | Schema/metadata JSON hooks; no built-in FASTA parser | Format-agnostic |
| **Structural Diffing** | Sequence-level (`added_ids`, `removed_ids`, `modified_ids` w/ length & SHA-256 deltas + metric deltas) | Byte/file-level diff | Package manifest file diff | File/blob diff |
| **Provenance Standard** | Native W3C PROV-O + RO-Crate 1.1 JSON-LD + ELSIG graph edges | `.dvc` / `dvc.yaml` DAG (custom YAML) | Package JSON manifest | Git commit graph |
| **Large Binary Scale (>10 GB)** | Relational metadata + JSONB (requires external object store for multi-GB FASTQ/FASTA) | Excellent (S3/GCS/Azure/SSH remotes) | Excellent (native S3) | Excellent (S3/GCS/MinIO) |
| **Primary Niche** | Curated reference panels, sequence QC, auditable knowledge-graph linkage | ML pipeline artifacts & large file tracking | Enterprise S3 data cataloging | Data-lake Git-like branching |

**Engineering takeaway:** PathoSim Data Infrastructure does not try to replace object-store blob managers like DVC or LakeFS for multi-terabyte raw sequencing reads (FASTQ/BAM); instead, it fills the semantic, biologically aware, provenance-graph-integrated versioning gap for curated sequence datasets, reference panels, and analytical inputs.

---

## 5. W3C PROV-O & RO-Crate 1.1 Provenance & ELSIG Integration

Every persisted `DatasetVersion` automatically produces two synchronized provenance artifacts:

### 5.1 RO-Crate 1.1 JSON-LD Export (`rocrate.py`)

Served at `GET /api/v1/datasets/{dataset_id}/versions/{version_id}/rocrate`, each manifest strictly conforms to **RO-Crate 1.1** (`"@context": "https://w3id.org/ro/crate/1.1/context"`) with embedded **W3C PROV-O** typing and predicates:

- **Metadata Descriptor (`ro-crate-metadata.json`):** Declares `conformsTo: {"@id": "https://w3id.org/ro/crate/1.1"}` and `about: {"@id": "./"}`.
- **Root Dataset Entity (`./`):** Typed `["Dataset", "prov:Entity"]`, carrying deterministic URN `urn:PathoSim:dataset:{dataset_id}:version:{version_id}`, `sha256`, `version`, `license`, `url`/`isBasedOn`, `prov:wasGeneratedBy` (`#ingest-activity`), `prov:wasDerivedFrom` (parent version URN for `v >= 2`, or external source entity for `v1`), and Schema.org `PropertyValue` descriptors for alphabet, record count, residue count, Shannon entropy, GC%/MW, and `epistemic_status`.
- **Sequence Snapshot File Entity:** Typed `["File", "prov:Entity"]` with `encodingFormat: "text/x-fasta"` and `sha256`.
- **Ingestion Activity (`#ingest-activity`):** Typed `["CreateAction", "prov:Activity"]` recording execution timestamp and linking `prov:wasAssociatedWith` to both `#software-PathoSim-data-infra` (`v2.0.0`) and `#software-biopython` (`v1.89`, BSD-3-Clause / Biopython License).

### 5.2 Automatic ELSIG Provenance Graph Registration (`versioning.py`)

During `ingest_dataset_version()`, inside the same ACID database transaction:

1. An `EvidenceNode` (`node_type = "dataset_version"`, `artifact_ref_id = version_id`) is upserted into `evidence_nodes` with explicit epistemic transparency (`LITERATURE_REPORTED` for curated external-URI databases such as UniProtKB; `COMPUTATIONAL_VERIFIED` for format/checksum-verified user uploads without external citation URI).
2. Whenever `parent_version_id` is non-null, a directed W3C PROV-O `EvidenceEdge` (`source_node_id = child_node`, `target_node_id = parent_node`, `relation_type = "DERIVED_FROM"`, `weight = 1.0`) is upserted into `evidence_edges`.

Consequently, every dataset version ingested via API, file upload, or seeder becomes immediately queryable, traceable, and confidence-propagated inside ELSIG without manual graph wiring.

---

## 6. PostgreSQL-First Relational Schema Design

The persistence layer uses the shared SQLAlchemy 2.0 ORM in `platform/backend/db/models.py` paired with native PostgreSQL 16+ DDL in `platform/backend/db/schema_postgres.sql`:

```mermaid
erDiagram
    datasets ||--o{ dataset_versions : "has immutable snapshots"
    dataset_versions ||--o| dataset_versions : "parent_version_id"
    dataset_versions ||--o| evidence_nodes : "elsig_node_id / artifact_ref_id"
    evidence_nodes ||--o{ evidence_edges : "source / target (DERIVED_FROM)"

    datasets {
        varchar64 dataset_id PK
        varchar128 slug UK
        varchar256 name
        varchar256 organism
        varchar512 source_uri
        varchar128 source_license
        jsonb tags_json
        timestamptz created_at
        timestamptz updated_at
    }
    dataset_versions {
        varchar64 version_id PK
        varchar64 dataset_id FK
        int version_number
        varchar64 parent_version_id FK
        varchar64 content_sha256
        varchar32 detected_alphabet
        int record_count
        int duplicate_sequence_count
        jsonb summary_metrics_json
        jsonb records_json
        jsonb validation_warnings_json
        jsonb rocrate_json
        varchar96 elsig_node_id
        timestamptz created_at
    }
```

Key PostgreSQL engineering properties (verified via `compile_postgresql_ddl()` in `test_data_infra.py`):
- **Native `JSONB` with transparent SQLite fallback:** `JSON().with_variant(JSONB(), "postgresql")` compiles to native binary JSONB on PostgreSQL 16+ (supporting GIN indexing and sub-document queries) while seamlessly running against local SQLite when no PostgreSQL server is active.
- **Immutability & Integrity Constraints:**
  - `UNIQUE (dataset_id, version_number)` (`uq_dataset_version_number`) prevents version collisions.
  - `FOREIGN KEY (parent_version_id) REFERENCES dataset_versions(version_id) ON DELETE SET NULL` guarantees valid version trees.
  - `INDEX ix_dataset_versions_sha256 (content_sha256)` enables $O(\log N)$ content-hash lookups across versions.
  - Raw megabyte sequence strings are **not** duplicated inside `records_json`; each record persists its 64-hex `sequence_sha256`, extracted metadata, and descriptive statistics, keeping JSONB payloads compact and diff operations fast.

---

## 7. Benchmarked Parse & Descriptive Analytics Throughput

All benchmarks below were executed directly on this workstation (**Python 3.10.10, Biopython 1.89, Windows x64**) using the real repository FASTA files in `data/sequences/` and scaled unique-ID panels built from those exact sequences (`include_plotly=False`, warm JIT/module cache, `time.perf_counter()`).

### 7.1 End-to-End Throughput Across Real & Scaled Workloads

| Benchmark Workload | Records | Total Residues | Payload Size | Median Latency | Mean Latency | Latency per MB (`ms/MB`) | Throughput (`MB/s`) | Record Rate (`rec/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Real Repo Panel (1x, `data/sequences/*.fasta`)** | 6 | 4,337 aa | 4,959 B (0.0047 MB) | **4.71 ms** | 4.64 ms | 995.02 ms/MB | 1.01 MB/s | 1,275.0 rec/s |
| **Scaled Real Protein Panel (50x)** | 300 | 216,850 aa | 250,650 B (0.2390 MB) | **185.79 ms** | 179.77 ms | 777.24 ms/MB | 1.29 MB/s | 1,614.7 rec/s |
| **Scaled Real Protein Panel (220x, ~1 MB)** | 1,320 | 954,140 aa | 1,102,860 B (1.0518 MB) | **699.05 ms** | 702.10 ms | **664.64 ms/MB** | **1.50 MB/s** | **1,888.3 rec/s** |
| **DNA Calibration Panel (1,000 × 1,000 nt)** | 1,000 | 986,000 nt | 1,064,890 B (1.0156 MB) | **232.09 ms** | 237.15 ms | **228.54 ms/MB** | **4.38 MB/s** | **4,308.6 rec/s** |

### 7.2 Stage-by-Stage Profiling Breakdown (1.0518 MB / 1,320 Protein Sequences)

| Pipeline Stage | Measured Time | Normalized Cost (`ms/MB`) | Share of ~699 ms End-to-End |
| :--- | ---: | ---: | ---: |
| Biopython `Bio.SeqIO.parse` | 8.61 ms | 8.2 ms/MB | 1.2% |
| Canonical Sorted SHA-256 Digest | 3.29 ms | 3.1 ms/MB | 0.5% |
| Strict Structural Pre-Validation Scan | 83.63 ms | 79.5 ms/MB | 12.0% |
| Biopython `ProteinAnalysis` (MW, aromaticity, instability, pI, GRAVY) | **423.08 ms** | **402.3 ms/MB** | **60.5%** |
| Remainder (header regex, alphabet check, Counter/entropy, dict assembly) | ~180.44 ms | 171.6 ms/MB | 25.8% |

**Performance Engineering Diagnosis:**
1. Raw FASTA parsing (`Bio.SeqIO`) and canonical SHA-256 hashing together take under **12 ms per MB** (~85+ MB/s).
2. The dominant bottleneck for protein panels (~60.5% of total time) is pure-Python per-dipeptide lookup inside `ProteinAnalysis.instability_index()` and iterative charge bisection inside `ProteinAnalysis.isoelectric_point()`. Consequently, DNA workloads (using `gc_fraction` without `ProteinAnalysis`) run **2.91× faster** (**228.54 ms/MB** vs. **664.64 ms/MB**).
3. For interactive web uploads up to ~5–10 MB (5,000–12,000 proteins), synchronous single-core latency remains well within interactive SLA bounds (~0.7–7 s). For enterprise proteomes (>25 MB / >50,000 records), offloading `ProteinAnalysis` to a multiprocessing worker pool or vectorized Cython/NumPy lookup table would yield an immediate 6–15× speedup without changing any API contract.

---

## 8. Verification Summary & Explicit Validation Boundaries

### 8.1 Automated Test Suite Verification

`pytest -v platform/backend/tests/test_data_infra.py` executed **20 tests — 20 passed, 0 failed (2.00 s)**:
- Real `SPIKE_SARS2.fasta` Biopython analytics & Plotly dark obsidian theme (`#09090B`, `#2DD4BF`).
- Exact DNA GC% and AT/GC ratio verification with ambiguous `N` exclusion, plus RNA `U` detection.
- Mixed-alphabet detection and `alphabet_hint` enforcement (`dna`, `rna`, `protein`).
- 8 parameterized malformed/empty FASTA rejection cases (empty input, whitespace, missing `>`, empty header, empty sequence, inline `>`, illegal non-IUPAC characters).
- Ambiguous amino acids (`X, B, Z, U, O, *`) canonical 20-AA projection warnings + alignment gap `-` handling.
- UniProt SwissProt, TrEMBL, NCBI RefSeq, GenBank, GI, bracketed KV, and custom pipe/KV header extraction.
- Deterministic canonical SHA-256 invariance across record permutation/CRLF/case and duplicate sequence/ID detection.
- Multi-version lineage, no-op duplicate ingest, rollback re-ingest, structural diffing, RO-Crate 1.1 JSON-LD validation, and ELSIG `dataset_version` + `DERIVED_FROM` persistence.
- Idempotent real-file seeding (`4 datasets`, `5 versions`, `0` new rows on repeated runs).
- End-to-end HTTP verification across all 8 `/api/v1/datasets/*` FastAPI endpoints (including multipart `ingest-file`, 400 validation errors, and 404 missing resources).
- PostgreSQL DDL compilation check confirming native `JSONB` and uniqueness constraints.

### 8.2 Explicit Boundaries & Dependencies Requiring Additional Validation

1. **No Raw FASTA Blob Storage in Relational DB:** `dataset_versions` stores canonical hashes, metadata, and descriptive metrics rather than duplicating multi-megabyte raw sequences in JSONB. Production deployments requiring raw FASTA re-download should pair `content_sha256` with an immutable content-addressed object store (e.g., S3 / MinIO bucket keyed by `content_sha256`).
2. **Checksum Diff vs. Pairwise Sequence Alignment:** `GET /api/v1/datasets/{id}/diff` performs $O(N)$ deterministic ID-and-SHA-256 structural diffing (added/removed/modified IDs, length deltas, and summary metric deltas). Residue-by-residue alignment diffs (e.g., Myers/Needleman-Wunsch edit scripts) are intentionally out of scope for v2.0 and should be added as an optional on-demand descriptive viewer if required.
3. **Live PostgreSQL Integration:** SQLAlchemy ORM compilation against `postgresql.dialect()` is unit-tested; production rollout requires executing the test suite against a live PostgreSQL 16+ instance (provided via `docker-compose.yml`).
4. **Strict Descriptive Scope:** Descriptive sequence properties (MW, pI, GRAVY, instability index, GC%, entropy) characterize physicochemical and compositional statistics only and must never be interpreted as functional, clinical, or biological-risk predictions.
