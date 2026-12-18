# Agent 3 Report: Scientific Visualization & Frontend Architecture (`platform/web/`)

**Author:** Agent 3 (Scientific Visualization & Frontend Architecture)  
**Platform:** PathoSim — Evidence-Linked Scientific Intelligence Platform v2.0  
**Scope:** Next.js (App Router) + React 18 + TypeScript + Tailwind CSS web application in `platform/web/`  
**Legacy Isolation:** `platform/frontend/` and `platform/backend/` left completely unmodified.

---

## 1. Executive Summary

We designed, implemented, and build-verified a commercially credible Next.js 14 (App Router) + TypeScript + Tailwind CSS scientific research workstation in `platform/web/` uniting six specialized workspaces under one precision instrumentation shell:

1. **Overview & Evidence-Linked Scientific Intelligence Graph (ELSIG)** (`src/components/ElsigWorkspace.tsx`)
2. **Sequence Data Infrastructure & Versioning Studio** (`src/components/DatasetsWorkspace.tsx`)
3. **3D Molecular Structure Studio (`3Dmol.js`)** (`src/components/StructureStudio.tsx`)
4. **3D Human Anatomy & Reference Tissue Expression Explorer (`Three.js` + `Plotly`)** (`src/components/AnatomyExplorer.tsx`)
5. **Mathematical Computing & Numerical Simulation Workbench (`SciPy` + `Plotly`)** (`src/components/MathWorkbench.tsx`)
6. **Preserved Legacy EVEscape / PathoSim Explorer (`/api/*`)** (`src/components/LegacyExplorer.tsx`)

All browser API calls route seamlessly through Next.js rewrites (`/api/:path*` → `${BACKEND_ORIGIN || 'http://127.0.0.1:8000'}/api/:path*`), avoiding CORS configuration drift across local development and containerized deployments. Production verification (`npx tsc --noEmit` and `npm run build`) succeeded with **0 TypeScript errors, 0 ESLint warnings, and exit code 0**.

---

## 2. Tactical Laboratory UX & Epistemic Transparency Design System

Guided by `tactical-frontend-design`, the interface replaces generic card clutter with a low-glare scientific instrumentation aesthetic inspired by Linear.app, Palantir Foundry, and Anduril Lattice:

- **Surface Elevation Ladder:** Obsidian base canvas (`#050811`), Surface 1 structural panels (`#0c101b`), Surface 2 interactive cards (`#111726`), hairline 1px borders (`border-white/[0.08]`), and luminous top rim highlights (`inset 0 1px 0 0 rgba(255,255,255,0.05)`).
- **Typography Hierarchy:**
  - Editorial headers in **Instrument Serif** (`font-serif`)
  - UI copy in **Plus Jakarta Sans / Inter** (`font-sans`)
  - Every numerical metric, SHA-256 hash, Cα Cartesian coordinate, Ångström distance, AUROC, tolerance, error norm, and timestamp in **JetBrains Mono** (`font-mono tabular-nums`).
- **Offline-Safe Font Loading:** Fonts are loaded via `<link>` stylesheets with deterministic local system fallbacks rather than `next/font/google` build-time network fetches, ensuring `npm run build` succeeds even in air-gapped CI environments.
- **Global Navigation & Instrumentation:**
  - Persistent collapsible left sidebar with live badge counts from `/api/v1/system/health`.
  - Top telemetry command bar displaying live API status, artifact counters, honest database dialect reporting (`POSTGRESQL LIVE` in emerald vs `SQLITE_FALLBACK` in amber), `Cmd+K` / `Ctrl+K` Command Palette (`CommandPalette.tsx`, including direct jump to all 10 RCSB PDB structures), and a slide-over SPDX License Compliance Audit Drawer (`LicenseAuditDrawer.tsx`).
- **Mandatory Epistemic Transparency Badges (`EpistemicBadge.tsx`):** Every workspace, figure, dataset, simulation, and legacy output carries explicit color-coded badges (`EXPERIMENTAL_VALIDATED`, `COMPUTATIONAL_VERIFIED`, `LITERATURE_REPORTED`, `REQUIRES_VALIDATION`, `ILLUSTRATIVE_DEMO`) alongside `ProvenanceBadge` source/license chips. Illustrative heuristic projections in the preserved legacy PathoSim view are visually demarcated in rose/amber and explicitly distinguished from peer-reviewed DMS/EVEscape benchmarks.

---

## 3. Scientific Visualization Architecture & Engineering Decisions

### 3.1 `3Dmol.js` Molecular Structure Studio (`StructureStudio.tsx`)
- **Asset & Script Reliability:** Copied `3Dmol-min.js` (`537.8 KB`) into `platform/web/public/3Dmol-min.js`, loaded via Next.js `<Script strategy="afterInteractive" />` in `src/app/layout.tsx`, and guarded by an asynchronous `ensure3DmolLoaded()` hydration promise in `StructureStudio.tsx` so immediate navigation to the 3D tab never encounters race conditions.
- **Full 10-Structure RCSB PDB Catalog:** Consumes `GET /api/v1/structures`, `GET /api/v1/structures/{id}/analysis`, `GET /api/v1/structures/{id}/pdb?mode=...`, and `POST /api/v1/structures/{id}/distance` across all 10 local PDB assemblies (`6VYB`, `6VXX`, `7BNN`, `7CAB`, `1RVX`, `5FYL`, `7TFO`, `7PUY`, `7TYO`, `5EVM`).
- **Interactive Controls (Floating Frosted HUD):**
  - **Representations:** Cartoon, Surface (VDW solvent surface), Stick (licorice + backbone guide), and Hybrid (Cartoon + translucent VDW surface).
  - **Property Coloring:** Experimental B-Factor (`roygb` scaled to actual PDB min/max), Kyte-Doolittle Hydropathy (`bwr`), Polypeptide Chain Assembly (distinct categorical palette), EVEscape Score (`rwb`), and Evolutionary Trap Score (`roygb`), gracefully disabling pathogen-linked modes for structures without an EVEscape mapping (e.g., `5EVM`).
  - **Structural Tools:** Per-chain visibility toggles, functional domain quick-zoom & highlight pills, camera reset, continuous spin, and high-res PNG screenshot export (`viewer.pngURI()`).
  - **Residue Picker & Pairwise 3D Cα Distance Measurement:** Clicking any atom surfaces `resn`, `resi`, `chain`, `atom`, and B-factor telemetry. In **2-Click Pick Mode** (or manual Chain/Residue input), selecting two residues calls `POST /api/v1/structures/{id}/distance`, verifies exact Euclidean Cα–Cα distance from raw PDB coordinates, and draws a 3D dashed cyan cylinder, endpoint spheres, and Ångström midpoint label directly inside the WebGL scene.

### 3.2 `Three.js` 3D Human Anatomy & Reference Tissue Atlas (`AnatomyExplorer.tsx`)
- **Local NIH HuBMAP HRA 3D Assets:** Copied all 7 `.glb` anatomical assemblies (`brain.glb`, `gut.glb`, `heart.glb`, `larynx.glb`, `liver.glb`, `lung.glb`, `skin.glb`) into `platform/web/public/models/`.
- **Physically Based Rendering & Custom Fresnel Shader:** Preserves the exact calibrated Visible Human Male anatomical coordinates, camera fly-to vectors, 3-point surgical lighting rig, `RoomEnvironment` PMREM reflections, realistic lub-dub heart pivot pulse, and custom GLSL additive Fresnel X-Ray glass shader (`skin.glb`) with live opacity control and Y-axis cross-section clipping (`renderer.localClippingEnabled = true`).
- **Dynamic 13-Gene Thermal Expression Mapping:** Consumes `GET /api/v1/anatomy/tissues` (HPA v23 / GTEx v8 nTPM). Selecting any of the 13 curated reference genes (`ACE2`, `TMPRSS2`, `CTSL`, `FURIN`, `NRP1`, `ST6GAL1`, `ST3GAL4`, `CD4`, `CCR5`, `CXCR4`, `DAG1`, `EFNB2`, `TLR2`) or `PANEL_MEAN` recolors the 3D organs in real time using a `log1p`-normalized teal → cyan → amber → rose continuous expression ramp without rebuilding the WebGL scene (synchronized via React refs into the `requestAnimationFrame` loop).
- **Bidirectional Plotly ↔ Three.js Cross-Linking:** Clicking any cell in the interactive Plotly Gene × Tissue Expression Heatmap simultaneously switches the active 3D expression gene AND triggers a smooth Three.js camera fly-to onto the corresponding organ. Clicking a 3D organ mesh focuses that organ, exposes the cross-section dissection plane slider, and updates the organ-level Plotly bar chart and extracted GLB anatomical substructure tags.

### 3.3 SSR-Safe Interactive `Plotly.js` Wrapper (`PlotlyChart.tsx`)
- Dynamically imports `plotly.js-dist-min` inside `useEffect` (with module type declaration in `src/types/plotly.d.ts`), preventing Next.js SSR `window is not defined` failures while keeping the initial route bundle compact (`First Load JS: 299 kB` on `/`, with Plotly loaded lazily on demand).
- Automatically merges dark tactical styling defaults for both 2D axes and 3D `scene` layouts (preserving rotatable **3D Lorenz-63 strange attractors** and **3D thermal equilibration trajectories**), attaches a `ResizeObserver` for responsive `Plotly.Plots.resize()`, exposes `onPointClick` callbacks, enables 2× PNG image export in the modebar, and cleanly calls `Plotly.purge()` on unmount.

### 3.4 ELSIG Graph, Sequence Versioning & Math Computing Workspaces
- **ELSIG Workspace (`ElsigWorkspace.tsx`):** Renders a deterministic semantic-layered interactive SVG provenance graph (zoomable, filterable by `node_type` and `epistemic_status`, directional arrowheads, dashed rose `CONTRADICTED_BY` edges) linked to a 2-hop Lineage Inspector (`/nodes/{id}/lineage`), a live 3-mode Retrieval Studio (`elsig_hybrid` vs `semantic_svd` vs `bm25` with 4-component score decomposition bars and `include_illustrative` gating), an Experiments Dashboard (Plotly grouped bar comparison across NDCG@5, MRR, Recall@5, Provenance Precision@5, and Epistemic Safety Rate), a searchable Verified Reference Register, and a live modal to persist new Evidence Nodes and PROV-O Edges.
- **Sequence Data Infrastructure (`DatasetsWorkspace.tsx`):** Implements Biopython dry-run validation (`POST /validate`), immutable SHA-256 versioning via text or `.fasta` upload (`POST /ingest`, `/ingest-file`), chronological version lineage timeline with ELSIG cross-links, interactive Plotly descriptive charts (composition bar, length histogram, MW vs pI/GRAVY/Shannon entropy scatter), structural Version Diff Viewer (`/diff` supporting added, removed, and modified sequence length/SHA deltas), and an RO-Crate 1.1 JSON-LD inspector with `.jsonld` download.
- **Mathematical Computing Workbench (`MathWorkbench.tsx`):** Drives all 3 strictly non-biological SciPy verification systems (`damped_harmonic_oscillator`, `lorenz_63`, `thermal_network_3node`) with interactive parameter/IC sliders, solver (`RK23`, `RK45`, `DOP853`, `Radau`, `BDF`) and tolerance controls, live analytical/conservation validation banners (`L_inf`, `L_2`, drift, NFEV, SHA-256 `run_hash`, ELSIG node link), 2D/3D Plotly trajectories & phase portraits, OAT Tornado + Saltelli/Sobol QMC + 2D Contour Sensitivity Studio, log-log Convergence & NFEV Pareto benchmarks, and a replayable Persisted Run History ledger.

---

## 4. Asset Provenance & Commercial Licensing Summary

| Asset / Library | Role in `platform/web/` | License | Commercial Readiness & Obligations |
| :--- | :--- | :--- | :--- |
| **Next.js 14 / React 18 / Tailwind CSS / Lucide** | Application framework, UI & icons | MIT / ISC | Permissive commercial use; preserve copyright notices. |
| **Three.js (`0.170.0`)** | 3D anatomy WebGL renderer & GLTF loader | MIT | Permissive commercial use. |
| **Plotly.js (`plotly.js-dist-min 2.35.2`)** | Interactive 2D/3D scientific plotting | MIT | Permissive commercial use. |
| **3Dmol.js (`public/3Dmol-min.js`)** | WebGL macromolecular PDB viewer | BSD-3-Clause | Permissive commercial use; retain BSD notice & Rego/Koes citation. |
| **RCSB PDB Structures (10 files)** | Experimental protein coordinates | CC0 1.0 Public Domain | Unrestricted commercial use; cite original PDB depositions. |
| **NIH HuBMAP HRA 3D Models (7 `.glb`)** | Anatomical organ & body meshes | CC BY 4.0 | Commercial use allowed with mandatory attribution to NIH HuBMAP HRA. |
| **Human Protein Atlas v23 & GTEx v8** | Reference baseline tissue nTPM | CC BY-SA 3.0 / GTEx Terms | **Attention:** HPA ShareAlike requires CC BY-SA compliance on redistributed derivative tables; surfaced in License Audit Drawer. |

---

## 5. Created Files Inventory (`platform/web/`)

| Category | Files Created |
| :--- | :--- |
| **Configuration** | `package.json`, `next.config.mjs`, `tsconfig.json`, `tailwind.config.ts`, `postcss.config.mjs`, `.eslintrc.json`, `src/types/plotly.d.ts` |
| **Static Assets (`public/`)** | `public/3Dmol-min.js`, `public/models/{brain,gut,heart,larynx,liver,lung,skin}.glb` |
| **App Shell & Styling** | `src/app/layout.tsx`, `src/app/globals.css`, `src/app/page.tsx` |
| **Typed API & Epistemic Lib** | `src/lib/types.ts`, `src/lib/api.ts`, `src/lib/epistemic.ts` |
| **Shared Components** | `src/components/EpistemicBadge.tsx`, `src/components/PlotlyChart.tsx`, `src/components/CommandPalette.tsx`, `src/components/LicenseAuditDrawer.tsx` |
| **6 Scientific Workspaces** | `src/components/ElsigWorkspace.tsx`, `src/components/DatasetsWorkspace.tsx`, `src/components/StructureStudio.tsx`, `src/components/AnatomyExplorer.tsx`, `src/components/MathWorkbench.tsx`, `src/components/LegacyExplorer.tsx` |

---

## 6. Build & Type Verification Output

Executed inside `platform/web/`:

```powershell
Set-Location platform\web; npx tsc --noEmit; if ($LASTEXITCODE -eq 0) { npm run build }
```

**Observed Output (Exit Code `0`, Duration `33s`):**

```text
> PathoSim-web@2.0.0 build
> next build

  ▲ Next.js 14.2.35

   Creating an optimized production build ...
 ✓ Compiled successfully
   Linting and checking validity of types ...
   Collecting page data ...
   Generating static pages (0/4) ...
   Generating static pages (4/4)
 ✓ Generating static pages (4/4)
   Finalizing page optimization ...
   Collecting build traces ...

Route (app)                              Size     First Load JS
┌ ○ /                                    211 kB          299 kB
└ ○ /_not-found                          873 B          88.1 kB
+ First Load JS shared by all            87.3 kB
  ├ chunks/117-1739f9219a4e1ce7.js       31.7 kB
  ├ chunks/fd9d1056-d17313c03983f67e.js  53.6 kB
  └ other shared chunks (total)          1.9 kB

○  (Static)  prerendered as static content
```

- **TypeScript Strict Check (`tsc --noEmit`):** 0 errors.
- **ESLint (`next/core-web-vitals`):** 0 warnings, 0 errors.
- **Cross-Contract Verification:** Verified payload shapes directly against `platform/backend/structures_service.py`, `platform/backend/data_infra/{router,versioning}.py`, `platform/backend/math_engine/{systems,sensitivity,plotly_builders,router}.py`, `platform/backend/research_graph/router.py`, and `benchmarks/elsig_retrieval_benchmark.py`.

---

## 7. Honest Limitations & Production Hardening Recommendations

1. **GLB Asset Payload Size (~49 MB raw):** The 7 NIH HRA `.glb` models (`skin.glb` 19.9 MB, `brain.glb` 12.0 MB, `lung.glb` 10.9 MB) stream cleanly over localhost, but production internet deployment should apply `gltf-transform` Draco/Meshopt compression and HTTP Brotli/CDN caching to cut transfer size by ~70–80%.
2. **WebGL Context-Loss Recovery:** Both `3Dmol.js` and `Three.js` instantiate WebGL contexts cleanly and dispose resources on unmount; adding explicit `webglcontextlost` / `webglcontextrestored` banner handlers is recommended for long multi-tab research sessions on GPU-constrained laptops.
3. **LaTeX Typesetting:** Governing ODE equations in `MathWorkbench.tsx` currently render verbatim LaTeX/symbolic strings in styled monospace blocks; integrating `katex` (MIT) in a follow-up sprint will render publication-grade mathematical notation without runtime latency.
4. **Live Browser End-to-End Verification:** While TypeScript, ESLint, Next.js static bundling, and backend contract alignment were rigorously verified, automated Playwright headless WebGL rendering tests against a live `uvicorn` + PostgreSQL instance should be added to CI before commercial release.
