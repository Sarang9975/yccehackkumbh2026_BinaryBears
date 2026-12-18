# Shared API Contracts (OpenAPI v1)

All new endpoints are mounted under `/api/v1` on the FastAPI server (`http://127.0.0.1:8000`). All legacy `/api/*` endpoints are preserved unchanged for backward compatibility.

---

## 1. System & Provenance Health

### `GET /api/v1/system/health`
```json
{
  "status": "ok",
  "platform": "PathoSim Scientific Research Platform",
  "version": "2.0.0",
  "database_dialect": "postgresql | sqlite_fallback",
  "is_postgresql_live": true,
  "legacy_esm2_mode": "esm2_cuda | esm2_cpu | analytical_fallback",
  "counts": {
    "datasets": 4,
    "dataset_versions": 5,
    "simulation_runs": 3,
    "evidence_nodes": 28,
    "evidence_edges": 42,
    "verified_references": 22
  }
}
```

### `GET /api/v1/system/license-audit`
Returns an array of third-party packages, datasets, structures, and 3D assets with `name`, `category`, `license`, `commercial_use_allowed`, `attribution_required`, `copyleft_risk`, and `source_url`.

---

## 2. Evidence-Linked Scientific Intelligence Graph (`/api/v1/graph`)

### `GET /api/v1/graph/overview`
Returns:
```json
{
  "nodes": [
    {
      "node_id": "doc_evescape_2023",
      "node_type": "document | dataset_version | structure_asset | simulation_run | observation | annotation",
      "title": "string",
      "summary": "string",
      "epistemic_status": "EXPERIMENTAL_VALIDATED | LITERATURE_REPORTED | COMPUTATIONAL_VERIFIED | ILLUSTRATIVE_DEMO | REQUIRES_VALIDATION",
      "confidence": 0.95,
      "uncertainty": 0.05,
      "source_uri": "https://...",
      "citation_key": "Thadani2023",
      "license": "MIT",
      "artifact_ref_id": "optional_id",
      "metadata": {},
      "created_at": "ISO-8601"
    }
  ],
  "edges": [
    {
      "edge_id": "edge_001",
      "source_node_id": "string",
      "target_node_id": "string",
      "relation_type": "DERIVED_FROM | SUPPORTED_BY | CONTRADICTED_BY | USES_DATASET | USES_STRUCTURE | GENERATED_BY_SIMULATION | CITES | ANNOTATES",
      "weight": 0.9,
      "rationale": "string",
      "created_at": "ISO-8601"
    }
  ],
  "stats": {
    "node_count": 0,
    "edge_count": 0,
    "by_type": {},
    "by_epistemic_status": {},
    "provenance_grounded_ratio": 0.0,
    "mean_confidence": 0.0
  }
}
```

### `POST /api/v1/graph/nodes`
Request body: `{ node_id?, node_type, title, summary, epistemic_status, confidence, uncertainty?, source_uri?, citation_key?, license?, artifact_ref_id?, metadata? }` -> returns created node (`201`).

### `POST /api/v1/graph/edges`
Request body: `{ source_node_id, target_node_id, relation_type, weight?, rationale? }` -> returns created edge (`201`).

### `GET /api/v1/graph/nodes/{node_id}/lineage?depth=2`
Returns `{ root_node, upstream_nodes, downstream_nodes, edges, propagated_confidence, epistemic_warnings }`.

### `POST /api/v1/graph/query`
Request body:
```json
{
  "query": "provenance graph reproducibility FASTA versioning",
  "mode": "elsig_hybrid",
  "top_k": 8,
  "include_illustrative": true
}
```
Response:
```json
{
  "query": "string",
  "mode": "bm25 | semantic_svd | elsig_hybrid",
  "elapsed_ms": 2.4,
  "results": [
    {
      "node": { "...EvidenceNode..." },
      "final_score": 0.873,
      "score_components": {
        "lexical_bm25": 0.72,
        "semantic_svd": 0.68,
        "graph_propagation": 0.81,
        "epistemic_multiplier": 1.0
      },
      "supporting_neighbors": [{ "node_id": "...", "title": "...", "relation_type": "SUPPORTED_BY" }],
      "contradicting_neighbors": []
    }
  ]
}
```

### `GET /api/v1/graph/references`
Returns `{ total, categories, items: [VerifiedReference] }`.

### `GET /api/v1/graph/experiments`
Returns reproducible benchmark comparison of `bm25`, `semantic_svd`, and `elsig_hybrid` across NDCG@5, MRR, Recall@5, Provenance-Grounded Precision@5, and Epistemic Safety Rate.

---

## 3. Data Infrastructure & Sequence Versioning (`/api/v1/datasets`)

*Strictly limited to biological sequence file parsing, validation, descriptive analysis, metadata extraction, versioning, and provenance tracking.*

### `POST /api/v1/datasets/validate`
Request: `{ "fasta_text": ">id ...\nACDEFG...", "alphabet_hint": "auto" }`
Response:
```json
{
  "valid": true,
  "detected_alphabet": "protein | dna | rna | mixed",
  "record_count": 6,
  "duplicate_sequence_count": 0,
  "content_sha256": "hex64",
  "errors": [],
  "warnings": [],
  "summary_metrics": {
    "total_residues": 3600,
    "min_length": 491,
    "max_length": 1273,
    "mean_length": 750.2,
    "median_length": 600.0,
    "mean_shannon_entropy": 4.12,
    "composition": { "A": 0.072, "..." : 0.0 },
    "mean_gc_percent": null,
    "mean_molecular_weight_da": 84210.5,
    "mean_gravy": -0.142
  },
  "records": [
    {
      "record_id": "sp|P0DTC2|SPIKE_SARS2",
      "accession": "P0DTC2",
      "database": "SwissProt | GenBank | Custom",
      "description": "string",
      "organism": "Severe acute respiratory syndrome coronavirus 2",
      "gene_name": "S",
      "metadata_kv": {},
      "alphabet": "protein",
      "length": 1273,
      "sequence_sha256": "hex64",
      "ambiguous_count": 0,
      "shannon_entropy": 4.14,
      "gc_percent": null,
      "molecular_weight_da": 141178.4,
      "aromaticity": 0.108,
      "instability_index": 33.01,
      "isoelectric_point": 6.24,
      "gravy": -0.079,
      "composition": {}
    }
  ]
}
```

### `POST /api/v1/datasets/ingest` & `POST /api/v1/datasets/ingest-file`
Creates a new dataset or appends an immutable version to `parent_dataset_id`. Automatically registers a `dataset_version` node in ELSIG. Returns `{ dataset, version, validation, elsig_node_id }`.

### `GET /api/v1/datasets`
Returns list of datasets with latest version metadata, version count, and SHA-256 fingerprint.

### `GET /api/v1/datasets/{dataset_id}/versions`
Returns chronological version history (`version_id`, `version_number`, `parent_version_id`, `content_sha256`, `record_count`, `change_note`, `created_at`).

### `GET /api/v1/datasets/{dataset_id}/versions/{version_id}`
Returns full version record including descriptive analytics, per-sequence metrics, and Plotly-ready chart payloads (`composition_bar`, `length_histogram`, `property_scatter`).

### `GET /api/v1/datasets/{dataset_id}/diff?from_version={v1}&to_version={v2}`
Returns `{ from_version, to_version, added_ids, removed_ids, modified_ids, unchanged_count, metric_deltas }`.

### `GET /api/v1/datasets/{dataset_id}/versions/{version_id}/rocrate`
Returns W3C PROV-O / RO-Crate 1.1 JSON-LD provenance manifest.

---

## 4. Public Structures & Tissue Expression (`/api/v1/structures`, `/api/v1/anatomy`)

### `GET /api/v1/structures`
Returns catalog of all public RCSB PDB files available in `data/structures/`:
```json
{
  "structures": [
    {
      "structure_id": "6vyb",
      "pdb_id": "6VYB",
      "filename": "6vyb.pdb",
      "title": "SARS-COV-2 SPIKE ECTODOMAIN STRUCTURE (OPEN STATE)",
      "classification": "VIRAL PROTEIN",
      "deposition_date": "25-FEB-20",
      "chains": ["A", "B", "C"],
      "residue_count": 2916,
      "atom_count": 23000,
      "linked_pathogen_id": "sars2_spike",
      "source_url": "https://www.rcsb.org/structure/6VYB",
      "license": "CC0 1.0 Universal (RCSB PDB)",
      "epistemic_status": "EXPERIMENTAL_VALIDATED"
    }
  ]
}
```

### `GET /api/v1/structures/{structure_id}/pdb?mode=bfactor|hydropathy|chain|evescape|trap`
Returns plain-text PDB with optional B-factor annotation for 3Dmol.js coloring.

### `GET /api/v1/structures/{structure_id}/analysis`
Returns chain spans, residue count per chain, B-factor quartiles, Kyte-Doolittle hydropathy summary, and bounding box.

### `POST /api/v1/structures/{structure_id}/distance`
Request: `{ "chain_a": "A", "resi_a": 484, "chain_b": "A", "resi_b": 501 }`
Response: `{ "distance_angstrom": 18.42, "atom_a": "CA", "atom_b": "CA", "coords_a": [x,y,z], "coords_b": [x,y,z] }`.

### `GET /api/v1/anatomy/tissues`
Returns verified HPA v23 / GTEx v8 reference baseline tissue-expression dataset across 5 anatomical regions (`nasal`, `lung`, `gut`, `cns`, `liver`), receptor gene annotations, Plotly heatmap specification, provenance URLs, licenses, and epistemic boundary disclaimer.

---

## 5. Mathematical Computing & Numerical Simulation (`/api/v1/simulations`)

*Non-biological documented mathematical systems.*

### `GET /api/v1/simulations/systems`
Returns metadata, LaTeX equations, parameter bounds & defaults, initial conditions, and analytical validation criteria for:
- `damped_harmonic_oscillator`
- `lorenz_63`
- `thermal_network_3node`

### `POST /api/v1/simulations/run`
Request:
```json
{
  "system_id": "damped_harmonic_oscillator",
  "parameters": { "mass": 1.0, "damping": 0.25, "stiffness": 4.0, "drive_amp": 1.2, "drive_freq": 1.5 },
  "initial_conditions": { "x0": 1.0, "v0": 0.0 },
  "t_span": [0.0, 20.0],
  "n_points": 400,
  "method": "RK45",
  "rtol": 1e-6,
  "atol": 1e-9,
  "persist": true,
  "label": "Underdamped Forced Resonance Baseline"
}
```
Response:
```json
{
  "run_id": "sim_...",
  "run_hash": "sha256...",
  "system_id": "damped_harmonic_oscillator",
  "method": "RK45",
  "epistemic_status": "COMPUTATIONAL_VERIFIED",
  "elapsed_ms": 4.2,
  "solver_stats": { "nfev": 302, "njev": 0, "status": 0, "success": true },
  "t": [0.0, "..."],
  "series": { "x": [], "v": [], "x_analytical": [], "energy_total": [] },
  "summary_metrics": { "peak_amplitude": 1.18, "final_value": 0.21, "rms_displacement": 0.54 },
  "validation": {
    "validation_type": "exact_analytical_solution | conservation_law | phase_space_divergence",
    "max_abs_error": 1.2e-7,
    "l2_rel_error": 3.4e-8,
    "conservation_drift": null,
    "passed": true,
    "details": "RK45 agrees with exact analytical solution within 1.20e-07 (threshold 1e-4)."
  },
  "plotly_figures": {
    "trajectory": { "data": [], "layout": {} },
    "phase_portrait": { "data": [], "layout": {} },
    "error_or_energy": { "data": [], "layout": {} }
  },
  "elsig_node_id": "sim_node_..."
}
```

### `POST /api/v1/simulations/sensitivity`
Request: `{ "system_id", "base_parameters", "initial_conditions", "t_span", "output_metric", "perturbation_frac": 0.15, "n_samples": 128, "sweep_params"?: ["param_a", "param_b"], "sweep_grid_size"?: 12 }`
Response: `{ oat_sensitivities, sobol_indices, sweep_2d?, plotly_figures: { tornado, sobol_bars, sweep_heatmap? }, elapsed_ms }`.

### `POST /api/v1/simulations/convergence`
Request: `{ "system_id": "damped_harmonic_oscillator", "parameters", "initial_conditions", "t_span", "methods": ["RK23", "RK45", "DOP853", "Radau"], "tolerances": [1e-3, 1e-5, 1e-7, 1e-9] }`
Response: `{ records: [{ method, rtol, max_abs_error, l2_rel_error, nfev, elapsed_ms }], plotly_figures: { convergence_error_vs_tol, efficiency_error_vs_nfev } }`.

### `GET /api/v1/simulations/runs` & `GET /api/v1/simulations/runs/{run_id}`
Retrieves persisted reproducible simulation runs from the database.

