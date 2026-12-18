# Independent Architecture Review & Technical Due Diligence Report (Report 05)

- **Reviewer Role:** Agent 5 — Independent Architecture Reviewer
- **Date:** `2026-12-18`
- **Review Scope:** Full-stack audit of PathoSim (`v2.0.0`) across `platform/backend/`, `platform/web/`, `platform/frontend/`, `platform/backend/db/`, `benchmarks/`, `docker-compose.yml`, `docs/VERIFIED_REFERENCE_REGISTER.json`, and Reports `01`–`04`.
- **Epistemic Posture:** Skeptical technical due diligence. Every claim is checked against executable code, live test output, and verified external licenses/standards.

---

## 1. Executive Verdict & Commercial Credibility Assessment

**Verdict: STRONG TECHNICAL PROTOTYPE / PRE-PRODUCTION COMMERCIAL FOUNDATION (CONDITIONAL PASS — P0 REMEDIATIONS IDENTIFIED & EXECUTED)**

The repository has been successfully transformed from an academic EVEscape/PathoSim prototype with two breaking regressions (`tropism_mapper.py` syntax corruption and a `App.tsx`/`ForecasterPanel.tsx` TypeScript mismatch) and an empty `README.md` into a cohesive, multi-module scientific research platform (`PathoSim v2.0.0`) while preserving 100% of legacy `/api/*` endpoints and the legacy Vite UI.

At the same time, an honest commercial due-diligence review must separate **verified engineering execution** from **enterprise SaaS readiness**:
- **Engineering & Scientific Rigor (High):** Biopython FASTA validation & SHA-256 versioning, RO-Crate 1.1 JSON-LD manifests, SciPy analytical/conservation-verified ODE computing with Sobol QMC sensitivity, 10 public RCSB PDB structures in `3Dmol.js`, NIH HRA 3D organs in `Three.js` with `Plotly` tissue expression, and ELSIG epistemic gating are real, working, and backed by **61 automated tests** and reproducible benchmarks.
- **Commercial Production Gaps (Must Be Addressed Before SaaS Launch):** Live PostgreSQL provisioning (currently falling back to local SQLite in dev), authentication/RBAC/multi-tenancy, removal of non-commercial GISAID summary CSVs from commercial distribution bundles, HPA CC BY-SA 3.0 data-table isolation, and runtime Next.js API proxying in containerized deployments.

---

## 2. Ruthless Challenge of Innovation Claims

### 2.1 What Is Standard Integration vs. Genuinely Differentiated?

| Claimed Capability | Skeptical Assessment | Verdict |
| :--- | :--- | :--- |
| **FASTA parsing, SHA-256 versioning, RO-Crate 1.1 export** | High-quality implementation, but standard open-source capabilities exist in **DVC** (`Apache-2.0`), **Quilt Data**, and **`ResearchObject/ro-crate`**. Value here is tight relational coupling to Biopython validation + ELSIG nodes rather than novel storage primitives. | **Solid Engineering Integration** |
| **SciPy ODE solver + Sobol sensitivity + Plotly** | Uses standard `scipy.integrate.solve_ivp` and `scipy.stats.qmc.Sobol`. The value is **automated analytical/conservation gating** (`COMPUTATIONAL_VERIFIED` vs. automatic downgrade to `REQUIRES_VALIDATION` on failed checks) plus deterministic `run_hash` provenance linking into ELSIG. | **Strong Verification Discipline** |
| **3Dmol.js PDB viewer + Three.js NIH HRA anatomy** | Reuses established WebGL libraries (`3Dmol.js`, `Three.js`) and public NIH/RCSB assets. The cross-linked Plotly tissue heatmap + Cα distance tool provide strong scientific UX, not a novel rendering algorithm. | **High-Craft Scientific UX** |
| **Evidence-Linked Scientific Intelligence Graph (ELSIG)** | **Genuinely differentiated architectural core** when evaluated as a unified schema: existing tools split literature polarity (**scite.ai**, **Elicit**), data versioning (**Quilt**, **DVC**), and simulation provenance (**Code Ocean**). Binding `dataset_version`, `structure_asset`, `simulation_run`, `document`, and `observation` into one **epistemic-state-aware** W3C PROV-O graph that demotes `ILLUSTRATIVE_DEMO` / `CONTRADICTED_BY` claims at retrieval time is a credible, defensible product wedge. | **Differentiated Workflow (Early Scale)** |

### 2.2 Critical Critique of the ELSIG Retrieval Benchmark

Agent 1's benchmark (`benchmarks/elsig_retrieval_benchmark.py`) reports `elsig_hybrid` achieving **0.9690 NDCG@5** vs. `bm25` (**0.8709**) and `semantic_svd` (**0.8644**), and **100% Epistemic Safety** across 4 stress queries (vs. **50%** for baselines). While the code and numbers are reproducible and honest, **two major methodological caveats apply**:
1. **Small Internal Corpus & Author-Judged Queries:** The benchmark evaluates **28 seeded nodes, 44 edges, and 12 internally authored queries** where epistemic tags and `CONTRADICTED_BY` edges were authored within the same project. It verifies **system mechanics** (that graph propagation and epistemic multipliers behave as designed), **not** generalization across external 100k+ paper corpora.
2. **Uncached SVD Latency Penalty:** `elsig_hybrid` runs at **22.67 ms** mean latency (**6.3× slower** than `bm25`'s **3.62 ms**) because TF-IDF/SVD matrices are re-fit on every query. Production scale requires persistent `pgvector` HNSW + cached sparse/dense indexes.

---

## 3. Code-Level Defects & Architectural Gaps Discovered

Independent inspection across backend, frontend, and deployment files uncovered **4 concrete P0 issues** and **5 P1/P2 gaps**:

### P0 Issues (Blocking Clean Commercial/Containerized Handoff)
1. **P0-1 — Unmodeled Cryo-EM Residue Default in `StructureStudio.tsx`:**
   - `platform/web/src/components/StructureStudio.tsx` defaulted the 3D Cα distance tool on `6VYB` and `6VXX` to residues `484` and `501`. Independent coordinate verification confirmed residue `484` lies in an unmodeled flexible RBM loop in both `6vyb.pdb` and `6vxx.pdb`, triggering an immediate **HTTP 404** if a user clicks "Measure Cα Distance" on the default view. (Resolved residues `417` and `501` yield `20.463 Å` in `6VYB` and `20.476 Å` in `6VXX`.)
2. **P0-2 — Next.js Build-Time Rewrite Trap in `next.config.mjs` & `docker-compose.yml`:**
   - `next.config.mjs` baked `process.env.BACKEND_ORIGIN || 'http://127.0.0.1:8000'` into `.next/routes-manifest.json` at `next build` time, AND `docker-compose.yml` passed `NEXT_PUBLIC_API_BASE_URL: http://localhost:8000` instead of `BACKEND_ORIGIN: http://backend:8000`. In a pre-built Docker image, API calls from the `web` container would fail to reach `backend:8000` at runtime. Fix requires a runtime Next.js App Router proxy (`src/app/api/[...path]/route.ts`) reading `process.env.BACKEND_ORIGIN` per request + updating `docker-compose.yml`.
3. **P0-3 — Invalid CORS Combination & Deprecated Startup Hook in `platform/backend/main.py`:**
   - `CORSMiddleware` combined `allow_origins=["*"]` with `allow_credentials=True` (rejected by strict browser CORS rules / security scanners), and `@app.on_event("startup")` emitted FastAPI `DeprecationWarning` on every test run.
4. **P0-4 — Empty Root `README.md` (`0 bytes`):**
   - A commercial-grade scientific repository cannot ship with a 0-byte `README.md` (missing attribution, architecture overview, PostgreSQL provisioning instructions, license disclaimers, and test commands).

### P1 / P2 Production Hardening Gaps (Documented for Next Phase)
- **P1-1 — Live PostgreSQL Daemon Not Active on Host:** `C:\Program Files\PostgreSQL\18\data` exists on the workstation without a running PostgreSQL service or `postgres.exe` binary on PATH; thus live runtime currently executes on `sqlite_fallback` (reported transparently via `/api/v1/system/health`). Native PostgreSQL DDL (`19` statements, `JSONB`, GIN index) is compiled and verified, and `docker-compose.yml` provisions `postgres:16-alpine`, but **live PostgreSQL integration testing remains a required deployment gate**.
- **P1-2 — Authentication, Multi-Tenancy & Audit Logging:** Currently there is no JWT/OAuth2/OIDC auth, RBAC, or workspace tenant isolation on `POST /nodes`, `POST /datasets/ingest`, or `POST /simulations/run`. Required before multi-user SaaS hosting.
- **P1-3 — Raw FASTA & Trajectory Blob Offloading:** `dataset_versions.records_json` stores per-record hashes/metrics cleanly, and `simulation_runs` avoids storing full time-series arrays (replaying deterministically on demand). However, users wanting raw multi-MB FASTA download require S3/MinIO object storage keyed by `content_sha256`.
- **P1-4 — HPA CC BY-SA 3.0 & GISAID Commercial Data Scrubbing:** See Section 4 below.
- **P2-1 — Automated Headless Browser / WebGL E2E CI:** `platform/web` is verified via `tsc --noEmit`, `npm run build`, and live HTTP API checks, but Playwright WebGL visual regression tests are not yet wired into CI.

---

## 4. License, Patent & Commercial-Use Legal Audit

| Asset / Dependency | License | Commercial SaaS Impact | Action Required |
| :--- | :--- | :--- | :--- |
| **Platform Codebase** (`FastAPI`, `Next.js`, `SQLAlchemy`, `Plotly.js`, `Three.js`, `EVEscape` code) | MIT | **Clear** | Retain copyright notices. |
| **Scientific Python / Bio / MolViz** (`SciPy`, `NumPy`, `3Dmol.js`, `Biopython`) | BSD-3-Clause / Biopython | **Clear** | Retain BSD notices & citations. |
| **Data Standards & Tooling** (`RO-Crate`, `DVC`, `Nextflow`) | Apache-2.0 | **Clear** (explicit patent grant) | Retain NOTICE/LICENSE. |
| **PostgreSQL** | PostgreSQL License | **Clear** | None. |
| **RCSB PDB Structures (`data/structures/*.pdb`)** | CC0 1.0 Universal | **Clear** (public domain) | Cite PDB IDs as scientific convention. |
| **NIH HuBMAP HRA `.glb` Meshes** | CC BY 4.0 | **Permitted w/ Attribution** | Display NIH HuBMAP attribution in UI/docs (already present). |
| **Human Protein Atlas (`HPA v23`)** | **CC BY-SA 3.0** | **ShareAlike Copyleft on Data Tables** | Segregate HPA-derived tables into a standalone CC BY-SA 3.0 artifact or replace with permissive GTEx/open-licensed tables for proprietary commercial data bundles. |
| **GISAID Summary CSVs (`results/summaries_with_gisaid/`)** | **GISAID Data Access Agreement** | **COMMERCIAL BLOCKER** | **MUST NOT** be redistributed or exposed in a commercial SaaS product without explicit GISAID licensing; replace with open INSDC (GenBank/ENA) tables before commercial release. |
| **USPTO Patents (`US10872067B2`, `US11714792B2`, `US11334593B2`)** | Granted US Patents (Palantir, IBM) | **FTO Design-Around** | ELSIG uses static 2013 W3C PROV-O predicates without runtime dynamic ontology write-back or automated ETL workflow synthesis. Formal patent counsel FTO review recommended prior to enterprise launch. |

---

## 5. Independent Acceptance Criteria & Test Verification Matrix

Executed independently via `pytest -v platform/backend/tests/` (`61` tests total across 4 test modules) plus `tsc` / `next build` / `vite build`:

| Acceptance Criterion | Verification Method | Result | Evidence |
| :--- | :--- | :---: | :--- |
| **ELSIG Graph, Lineage & Retrieval** | `test_research_graph.py` (14 tests) + `elsig_retrieval_benchmark.py` | **PASS** | 14/14 passed; `elsig_hybrid` NDCG@5 = `0.9690` vs BM25 `0.8709`; 100% epistemic stress safety |
| **Biopython Data Infra & Versioning** | `test_data_infra.py` (20 tests) | **PASS** | 20/20 passed; strict IUPAC validation, SHA-256 invariance, diff, RO-Crate 1.1 |
| **SciPy Non-Biological Math Engine** | `test_math_engine.py` (21 tests) + `math_solver_benchmark.py` | **PASS** | 21/21 passed; DHO errors `4.9e-9`–`1.3e-6`; Thermal conservation drift `2.87e-16` |
| **Cross-Module Integration & Legacy Preservation** | `test_integration_acceptance.py` (6 tests) | **PASS** | 6/6 passed; FASTA v1→v2 + SciPy sim → ELSIG 3-hop lineage; all 8 legacy `/api/*` endpoints OK |
| **PostgreSQL Schema & Dialect Transparency** | `compile_postgresql_ddl()` + `/api/v1/system/health` | **CONDITIONAL PASS** | 19 PG DDL statements compiled cleanly (`JSONB`); live host PG daemon not running (`sqlite_fallback` honestly reported) |
| **Next.js (`platform/web`) Build** | `npx tsc --noEmit && npm run build` | **PASS** | Exit code 0; 0 TS errors, 0 ESLint warnings |
| **Legacy Vite (`platform/frontend`) Build** | `tsc -b && vite build` | **PASS** | Exit code 0 |

---

## 6. Prioritized Remediation Summary

- **P0 (Executed in Step 7 immediately following this review):**
  1. Update `StructureStudio.tsx` default Spike Cα distance pair from `(484, 501)` to `(417, 501)` so default `6VYB`/`6VXX` distance queries succeed (`20.463 Å`).
  2. Add runtime Next.js API proxy route `platform/web/src/app/api/[...path]/route.ts` and update `docker-compose.yml` to pass `BACKEND_ORIGIN: http://backend:8000`.
  3. Fix `CORSMiddleware` and migrate `@app.on_event("startup")` to FastAPI `lifespan` in `platform/backend/main.py` (eliminating `DeprecationWarning` and invalid wildcard+credentials CORS).
  4. Author a complete, honest root `README.md`.
- **P1 (Before Production Deployment):** Provision live PostgreSQL 16+ in CI and run full pytest suite against `DATABASE_URL=postgresql+psycopg2://...`; scrub GISAID-derived CSVs from commercial artifacts; add JWT/RBAC authentication; cache ELSIG TF-IDF/SVD index.
- **P2 (Commercial Scale):** Add `pgvector` HNSW indexing, S3/MinIO raw FASTA blob store, Draco-compressed GLB delivery, KaTeX math rendering, and Playwright WebGL E2E CI checks.
