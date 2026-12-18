# Scientific Research Platform — System Architecture

## 1. Executive Summary

This document defines the unified commercial-grade architecture transforming the upstream EVEscape repository into **PathoSim**, an **Evidence-Linked Scientific Intelligence Platform** combining:

1. **Evidence-Linked Scientific Intelligence Graph (ELSIG)** — W3C PROV-O aligned, uncertainty-aware provenance graph linking publications, patents, versioned biological sequence datasets, public 3D macromolecular structures, reproducible numerical simulations, and structured research claims.
2. **Reproducible Biological Data Infrastructure** — Biopython-backed FASTA ingestion, validation, descriptive sequence analytics (strictly limited to data handling and descriptive analysis), metadata extraction, SHA-256 content-addressed dataset versioning, version diffing, and RO-Crate 1.1 JSON-LD provenance export.
3. **Interactive Scientific Visualization Suite** — Next.js + React + TypeScript application integrating `3Dmol.js` for public RCSB PDB structures, `Three.js` for 3D NIH Human Reference Atlas anatomy and reference tissue-expression exploration, and `Plotly.js` for interactive scientific plotting.
4. **Reusable Mathematical Computing Framework** — SciPy numerical ODE/DAE solver engine demonstrated on non-biological documented systems (Damped Driven Harmonic Oscillator, Lorenz-63 Atmospheric Convection, Conservative 3-Node Thermal Diffusion Network) with analytical validation, conservation checks, OAT + Sobol/LHS global sensitivity analysis, and solver convergence benchmarking.
5. **Preserved EVEscape & PathoSim Core Capabilities** — All existing `/api/*` endpoints and the Vite client remain intact and bug-free alongside the new `/api/v1/*` architecture and Next.js web application.

## 2. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Client["Next.js / React / TypeScript (platform/web)"]
        UI_ELSIG["Evidence Graph & Literature Studio"]
        UI_DATA["Sequence Data & Versioning Studio"]
        UI_VIZ["3Dmol.js Protein + Three.js Anatomy + Tissue Atlas"]
        UI_MATH["SciPy Numerical Computing Workbench (Plotly)"]
        UI_LEG["PathoSim Core & EVEscape Explorer"]
    end

    subgraph API["Python / FastAPI Backend (platform/backend)"]
        R_SYS["/api/v1/system/* Health & License Audit"]
        R_GRAPH["/api/v1/graph/* ELSIG Provenance & Retrieval"]
        R_DATA["/api/v1/datasets/* Biopython Parsing & Versioning"]
        R_VIZ["/api/v1/structures/* & /api/v1/anatomy/*"]
        R_MATH["/api/v1/simulations/* SciPy Solver & Sensitivity"]
        R_LEG["/api/* Preserved Legacy EVEscape Endpoints"]
    end

    subgraph Persistence["PostgreSQL-First Data Layer (SQLAlchemy 2.0 + Alembic)"]
        PG["PostgreSQL 16/18 (Primary via DATABASE_URL)"]
        SQLITE["Local SQLite Fallback (Dev / Offline Only, Explicitly Reported)"]
        FS["Immutable Local Scientific Assets (PDB, FASTA, GLB, RO-Crate)"]
    end

    Client --> API
    API --> Persistence
```

## 3. Epistemic Transparency & Scientific Integrity Rules

Every datum, claim, dataset, or simulation persisted in the platform carries an explicit `epistemic_status`:

| Status | Meaning | Example |
| :--- | :--- | :--- |
| `EXPERIMENTAL_VALIDATED` | Directly measured in peer-reviewed experimental assays or crystal structures | RCSB PDB `6VYB`, Bloom Lab RBD DMS escape measurements |
| `LITERATURE_REPORTED` | Curated from published reference databases or peer-reviewed studies with verified DOI/URL | HPA v23 / GTEx v8 baseline tissue expression nTPM, published patents |
| `COMPUTATIONAL_VERIFIED` | Numerical computation verified against an exact analytical solution or conservation law | SciPy RK45/Radau error `< 1e-6` vs closed-form harmonic oscillator |
| `ILLUSTRATIVE_DEMO` | Synthetic, heuristic, or pedagogical demonstration output requiring external validation | Heuristic pathway score multipliers, demo non-biological parameter presets |
| `REQUIRES_VALIDATION` | Hypothesis or derived computational signal lacking prospective experimental validation | Cross-source literature synthesis hypotheses |

**Non-negotiable rule:** Illustrative or heuristic outputs are explicitly labeled in API responses and UI badges and can never be misrepresented as experimentally validated findings.

## 4. Database Architecture (PostgreSQL-First)

- Primary target: **PostgreSQL 16+** (`psycopg2`, native JSONB, UUID/string primary keys, foreign-key lineage constraints, indexed timestamps and content hashes).
- Reference DDL maintained in `platform/backend/db/schema_postgres.sql`, ORM models in `platform/backend/db/models.py`, and containerized Postgres deployment in `docker-compose.yml`.
- When `DATABASE_URL` is configured to PostgreSQL, all reads/writes execute against PostgreSQL. When running in an environment without an active PostgreSQL daemon, the persistence layer transparently falls back to a local SQLite file (`platform/cache/research_platform.db`) and explicitly reports `"database_dialect": "sqlite_fallback"` and `"is_postgresql_live": false` on `/api/v1/system/health`.

### Core Relational Tables
1. `datasets` — Logical dataset registry (slug, title, organism, source_uri, license, created_at).
2. `dataset_versions` — Immutable SHA-256 versioned snapshots (`parent_version_id`, `version_number`, `record_count`, `alphabet`, `summary_metrics_json`, `records_json`, `rocrate_json`).
3. `simulation_runs` — Deterministic SciPy simulation artifacts (`run_hash`, `system_id`, `method`, `parameters_json`, `initial_conditions_json`, `validation_json`, `results_summary_json`, `created_at`).
4. `evidence_nodes` — ELSIG graph nodes (`node_id`, `node_type`, `title`, `summary`, `epistemic_status`, `confidence`, `uncertainty`, `source_uri`, `citation_key`, `license`, `artifact_ref_id`, `metadata_json`).
5. `evidence_edges` — W3C PROV-O typed directed edges (`edge_id`, `source_node_id`, `target_node_id`, `relation_type`, `weight`, `rationale`, `created_at`).
6. `verified_references` — Auditable reference register (`ref_id`, `category`, `title`, `authors_or_org`, `year`, `identifier`, `url`, `license`, `commercial_use_status`, `verified_at`, `notes`).

## 5. Multi-Agent Engineering Ownership

| Agent | Module Ownership | Primary Deliverables |
| :--- | :--- | :--- |
| **1. Research Intelligence** | `platform/backend/research_graph/`, `benchmarks/elsig_retrieval_benchmark.py`, `docs/VERIFIED_REFERENCE_REGISTER.*` | Literature/patent/commercial review, verified reference register, ELSIG retrieval & graph-propagation engine, measurable architecture comparison experiment |
| **2. Data Infrastructure** | `platform/backend/data_infra/`, `platform/backend/tests/test_data_infra.py` | Biopython FASTA parser & validator, descriptive sequence statistics, header metadata extraction, SHA-256 dataset versioning, version diffing, RO-Crate provenance export |
| **3. Scientific Visualization** | `platform/web/` (Next.js App Router + React + TypeScript) | 3Dmol.js protein structure studio, Three.js interactive 3D anatomy & HPA/GTEx tissue explorer, Plotly scientific visualizations, ELSIG explorer, Sequence & Math workbenches |
| **4. Mathematical Computing** | `platform/backend/math_engine/`, `platform/backend/tests/test_math_engine.py` | SciPy reusable ODE framework, 3 non-biological systems (Harmonic Oscillator, Lorenz-63, 3-Node Thermal Network), analytical/conservation validation, OAT + Sobol sensitivity, solver convergence benchmarks |
| **5. Independent Architecture Reviewer** | `docs/reports/05_independent_architecture_review.md`, `platform/backend/tests/test_integration_acceptance.py` | Critical architecture evaluation, license & commercial-readiness audit, challenge of innovation claims, independent end-to-end integration tests & benchmarks |

## 6. Dependencies Requiring Additional Validation

- **Live PostgreSQL Integration Verification**: The SQLAlchemy ORM and native PostgreSQL DDL are compiled and dialect-verified via `postgresql.dialect()`; production deployment requires provisioning PostgreSQL 16+ (provided via `docker-compose.yml`) and running integration tests against a live server.
- **External Literature API Sync**: Local benchmark evaluation operates on verified reference snapshots; live continuous synchronization with OpenAlex, Crossref, and USPTO APIs requires production API credentials and rate-limit policies.
- **Tissue Expression & Legacy Tropism Models**: Reference HPA v23 / GTEx v8 nTPM values reflect public baseline transcriptomic atlases; downstream derived organ-susceptibility heuristics in the preserved legacy PathoSim module are computational models and require wet-lab or clinical validation before any translational use.

