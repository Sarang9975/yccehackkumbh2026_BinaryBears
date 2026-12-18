# PathoSim — Pathogen Escape, 3D Tropism & Scientific Research Platform

> Built on top of the open-source [EVEscape](https://github.com/OATML-Markslab/EVEscape) repository (Thadani et al., *Nature* 2023, MIT License), **PathoSim v2.0** is an end-to-end pathogen escape, organ-tropism, within-host ODE kinetics, and provenance-first scientific research platform.

---

## What PathoSim Does (End-to-End Pipeline)

1. **Sequence Intake & Auto-Detection** (`platform/backend/forecaster.py`) — Accepts protein or DNA/RNA FASTA sequences (6-frame ORF translation), auto-detects the closest reference pathogen (`sars2_spike`, `flu_h1`, `hiv_env`, `lassa_gp`, `nipah_g`, `mtb_rpob_amr`), and extracts substitutions against wild-type via exact matching or semi-global `PairwiseAligner`.
2. **Escape, Viability & Epistasis Scoring** (`forecaster.py`, `esm_engine.py`) — Combines precomputed EVEscape features (`fitness_eve`, `accessibility_wcn`, `dissimilarity_charge_hydro`, antibody footprints) with **ESM2-8M** (`esm2_t6_8M_UR50D`, PyTorch/CUDA with persistent disk cache) masked-marginal grammaticality, semantic change, Shannon entropy, and pairwise 3D contact epistasis.
3. **3D Protein Structure Viewer** (`structures_service.py`, `3Dmol.js`) — Interactive molecular viewer over public RCSB PDB structures with mutation highlighting, antibody footprints, and Cα 3D distance measurement.
4. **5-Organ Human Body Digital Twin** (`tropism_mapper.py`, `Three.js`) — Maps mutation effects onto baseline Human Protein Atlas (`HPA v23`) / `GTEx v8` receptor expression (`ACE2`, `TMPRSS2`, `CTSL`, `FURIN`, `NRP1`, etc.) across **Upper Airway (Nasal), Lungs, GI Tract, CNS/Brain, and Liver**, rendered on **NIH Human Reference Atlas (HRA)** 3D anatomy GLB models.
5. **16-Equation Coupled Within-Host ODE Simulator** (`ode_simulator.py`) — Integrates target-cell-limited compartment dynamics $5 \times (T_k, I_k, V_k) + A(t)$ using `scipy.integrate.solve_ivp` with inter-organ viral trafficking, adaptive immunity, and antibiotic Hill PK/PD kinetics to map the **Mutant Selection Window (MSW)**.
6. **Evolutionary Trap Countermeasure Optimizer** (`countermeasure_advisor.py`) — Ranks conserved, surface-accessible vulnerability pockets and selects spatially separated (`≥ 25 Å` Cα distance) multi-target cocktails.

---

## Verified Benchmark Highlights (`EVAL_REPORT.md`)

Strict zero-leakage temporal holdout calibrated pre-Omicron (`< 2021-11`):

| Benchmark | Key Result | Baseline / Comparison |
| :--- | :---: | :---: |
| **Future Omicron VOC mutations** (`42 / 10,019`) | **0.8357 AUROC / 0.0918 AUPRC** (PathoSim Panel-Meta Fusion) | EVEscape `0.7689` / `0.0198`, Random `0.5004` / `0.0042` |
| **Post-cutoff newly emerged variants** (`891 / 8,293`) | **0.6761 AUROC** (PathoSim Panel-Meta) | EVEscape `0.6526`, Random `0.5002` |
| **SARS-CoV-2 RBD (Bloom DMS)** | **0.8312 AUROC** (`2.93×` lift @ 20%) | Random `0.4999` |
| **Influenza A H1 HA (Doud DMS)** | **0.8965 AUROC** (`4.0×` lift @ 20%) | Random `0.5021` |
| **HIV-1 Env BG505 (Dingens DMS)** | **0.7852 AUROC** (`2.65×` lift @ 20%) | Random `0.5034` |
| **Cross-Assay Transfer (Xie → Bloom)** | **0.9428 AUROC / 0.7990 AUPRC** | EVEscape `0.8312` / `0.5066` |
| **M. tuberculosis RpoB Rifampicin AMR** | **1.0000 AUROC** (`12 / 11,381`) | Random `0.5000` |
| **5-Organ Coupled ODE Sanity Check** | **PASS** (monotonic in affinity & neutralization) | — |

See [`EVAL_REPORT.md`](EVAL_REPORT.md) for the full breakdown.

---

## Platform Architecture & Modules

| Module | Stack | Purpose |
| :--- | :--- | :--- |
| **Backend API (`platform/backend/`)** | Python 3.10, FastAPI, SciPy, PyTorch, Biopython, SQLAlchemy | Serves `/api/*` PathoSim pipeline endpoints plus `/api/v1/*` modular services (`research_graph/`, `data_infra/`, `math_engine/`, `structures_service.py`, `system_router.py`). |
| **EPIFIELD / Panel-Meta Engine (`platform/backend/aegis_escape/`)** | PyTorch, ProteinMPNN, SolubleMPNN, ThermoMPNN, ESM2 | PathoSim's epistatic panel-informed field learning (EPIFIELD) fusion network, structural geometry, and multiscale PLM feature/benchmark suite. |
| **PathoSim Interactive App (`platform/frontend/`)** | React 18, TypeScript, Vite, Tailwind CSS, Three.js, 3Dmol.js, Recharts | Guided 5-stage pathogen analysis workspace (`Intake → Triage → 3D Structure → Body Twin → ODE Kinetics → Defense & Proof`). |
| **Scientific Research Suite (`platform/web/`)** | Next.js 14 (App Router), React 18, TypeScript, Tailwind CSS, Plotly.js, 3Dmol.js, Three.js | Evidence-Linked Scientific Intelligence Graph (ELSIG), RO-Crate 1.1 dataset provenance, RCSB PDB viewer, and reusable SciPy ODE/Sobol solver studio. |
| **Persistence Layer (`platform/backend/db/`)** | PostgreSQL 16+ (primary), SQLAlchemy 2.0, SQLite fallback | Native PostgreSQL `JSONB` + GIN-indexed DDL (`schema_postgres.sql`) with transparent SQLite fallback when no PostgreSQL daemon is running. |

---

## Repository Layout

- `platform/backend/` — FastAPI server (`main.py`), PathoSim core (`forecaster.py`, `esm_engine.py`, `tropism_mapper.py`, `ode_simulator.py`, `countermeasure_advisor.py`, `run_temporal_eval.py`), EPIFIELD/Panel-Meta fusion (`aegis_escape/`), external MPNN weights (`models_ext/`), and modular v2 services (`db/`, `research_graph/`, `data_infra/`, `math_engine/`, `structures_service.py`).
- `platform/frontend/` — Vite + React PathoSim interactive 5-stage UI.
- `platform/web/` — Next.js 14 scientific research suite.
- `platform/sample_data/` — Blind FASTA test suites and ground-truth evaluation fixtures.
- `benchmarks/` — Reproducible benchmarks (`elsig_retrieval_benchmark.py`, `math_solver_benchmark.py`).
- `docs/` — [`ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`API_CONTRACTS.md`](docs/API_CONTRACTS.md), [`VERIFIED_REFERENCE_REGISTER.md`](docs/VERIFIED_REFERENCE_REGISTER.md), and technical reports in [`docs/reports/`](docs/reports/).
- `EVAL_REPORT.md` — Temporal holdout, DMS, AMR, blind FASTA, and ODE monotonicity validation report.
- `docker-compose.yml` — Multi-container PostgreSQL 16 (`pathosim-postgres`) + FastAPI (`pathosim-backend`) + Next.js (`pathosim-web`) stack.

---

## Quick Start

### Option A: Local Development (Backend + PathoSim UI)
```powershell
# 1. Start FastAPI Backend (uses PostgreSQL if DATABASE_URL is set, otherwise SQLite fallback)
cd platform\backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000

# 2. Start PathoSim Interactive Frontend (in a second terminal)
cd platform\frontend
npm install
npm run dev
```
- PathoSim Interactive UI: `http://localhost:5173`
- FastAPI OpenAPI Docs: `http://localhost:8000/docs`

### Option B: Docker Compose (with PostgreSQL 16 + Next.js Suite)
```bash
docker compose up --build
```
- PathoSim Next.js Web Suite: `http://localhost:3000`
- FastAPI OpenAPI Docs: `http://localhost:8000/docs`

---

## Verification, Tests & Benchmarks

```powershell
# Run backend unit + integration + acceptance test suite
pytest -v platform\backend\tests\

# Reproduce ELSIG retrieval & SciPy solver benchmarks
python benchmarks\elsig_retrieval_benchmark.py
python benchmarks\math_solver_benchmark.py

# Build frontends
cd platform\frontend; npm run build
cd ..\web; npx tsc --noEmit; npm run build
```

---

## Epistemic Transparency & Commercial License Notice

1. **Epistemic Tagging:** Every artifact carries an explicit status (`EXPERIMENTAL_VALIDATED`, `COMPUTATIONAL_VERIFIED`, `LITERATURE_REPORTED`, `REQUIRES_VALIDATION`, or `ILLUSTRATIVE_DEMO`). Heuristic organ-tropism indices and within-host ODE simulations are computational research models and must not be presented as experimentally validated clinical findings.
2. **Data License Governance (Read Before Commercial Deployment):**
   - Platform software dependencies (FastAPI, Next.js, Vite, SQLAlchemy, SciPy, Biopython, 3Dmol.js, Three.js, Plotly.js, EVEscape code) are permissive open-source (`MIT`, `BSD-3-Clause`, `Apache-2.0`, `PostgreSQL`).
   - **GISAID Commercial Blocker:** Upstream EVEscape summary files in `results/summaries_with_gisaid/` and `data/gisaid/` are subject to the **GISAID Data Access Agreement** (no commercial redistribution) and must be purged/replaced with open INSDC data prior to commercial SaaS distribution.
   - **HPA ShareAlike:** Human Protein Atlas v23 reference expression values carry **CC BY-SA 3.0** obligations on redistributed derivative tables.
   - **RCSB PDB (`CC0 1.0`) & NIH HuBMAP HRA 3D Models (`CC BY 4.0`)** permit commercial use (with attribution for NIH HRA).

See [`docs/reports/05_independent_architecture_review.md`](docs/reports/05_independent_architecture_review.md) for the full technical and legal due-diligence audit.
