"""Idempotent seeder for Verified References and repo-grounded ELSIG nodes & W3C PROV-O edges."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from db.models import (
    VALID_EPISTEMIC_STATUSES,
    VALID_NODE_TYPES,
    VALID_RELATION_TYPES,
    EvidenceEdge,
    EvidenceNode,
    VerifiedReference,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
REFERENCE_REGISTER_PATH = REPO_ROOT / "docs" / "VERIFIED_REFERENCE_REGISTER.json"


def load_verified_references_from_disk() -> List[Dict[str, Any]]:
    """Load the verified reference register from docs/VERIFIED_REFERENCE_REGISTER.json."""
    if not REFERENCE_REGISTER_PATH.exists():
        return []
    payload = json.loads(REFERENCE_REGISTER_PATH.read_text(encoding="utf-8"))
    return list(payload.get("references", []))


# 28 real, repo-grounded ELSIG nodes covering all 6 node types and all 5 epistemic statuses.
SEED_NODES: List[Dict[str, Any]] = [
    # --- Documents (9, LITERATURE_REPORTED) ---
    {
        "node_id": "doc_evescape_2023",
        "node_type": "document",
        "title": "Thadani et al. (2023) EVEscape: Learning from prepandemic data to forecast viral escape",
        "summary": (
            "Peer-reviewed Nature (622:818-825) framework predicting viral antibody escape mutations from "
            "pre-pandemic evolutionary fitness, structural surface accessibility, and physicochemical dissimilarity "
            "without requiring prospective pandemic surveillance sequences."
        ),
        "epistemic_status": "LITERATURE_REPORTED",
        "confidence": 0.95,
        "uncertainty": 0.05,
        "source_uri": "https://doi.org/10.1038/s41586-023-06617-0",
        "citation_key": "Thadani2023",
        "license": "CC BY 4.0 (article) / MIT License (code)",
        "artifact_ref_id": "pub_thadani_2023_evescape",
        "metadata_json": {
            "doi": "10.1038/s41586-023-06617-0",
            "journal": "Nature",
            "year": 2023,
            "repo_url": "https://github.com/OATML-Markslab/EVEscape",
            "keywords": ["EVEscape", "viral escape", "antibody escape", "prepandemic", "fitness", "accessibility", "SARS-CoV-2"],
        },
    },
    {
        "node_id": "doc_rocrate_2022",
        "node_type": "document",
        "title": "Soiland-Reyes et al. (2022) RO-Crate: Packaging research artefacts with FAIR JSON-LD",
        "summary": (
            "Defines RO-Crate 1.1 specification for packaging scientific datasets, code, workflows, and "
            "cryptographic checksums in Schema.org JSON-LD crates aligned with FAIR reproducibility principles."
        ),
        "epistemic_status": "LITERATURE_REPORTED",
        "confidence": 0.95,
        "uncertainty": 0.05,
        "source_uri": "https://doi.org/10.3233/ds-210053",
        "citation_key": "SoilandReyes2022",
        "license": "CC BY 4.0 / Apache-2.0 (spec repo)",
        "artifact_ref_id": "pub_soiland_reyes_2022_rocrate",
        "metadata_json": {
            "doi": "10.3233/ds-210053",
            "journal": "Data Science",
            "year": 2022,
            "keywords": ["RO-Crate", "JSON-LD", "FAIR", "reproducibility", "research object", "packaging", "dataset versioning"],
        },
    },
    {
        "node_id": "doc_provo_2013",
        "node_type": "document",
        "title": "W3C PROV-O Recommendation (Lebo et al., 2013): The Provenance Ontology",
        "summary": (
            "W3C formal provenance data model specifying Entity, Activity, Agent, and directed lineage predicates "
            "(wasDerivedFrom, used, wasGeneratedBy) for auditable scientific data provenance graphs."
        ),
        "epistemic_status": "LITERATURE_REPORTED",
        "confidence": 0.97,
        "uncertainty": 0.03,
        "source_uri": "https://www.w3.org/TR/prov-o/",
        "citation_key": "W3C_PROVO_2013",
        "license": "W3C Document / Software License",
        "artifact_ref_id": "std_w3c_2013_provo",
        "metadata_json": {
            "standard_id": "W3C-REC-prov-o-20130430",
            "year": 2013,
            "keywords": ["W3C", "PROV-O", "provenance", "ontology", "lineage", "wasDerivedFrom", "reproducibility", "audit trail"],
        },
    },
    {
        "node_id": "doc_scite_2021",
        "node_type": "document",
        "title": "Nicholson et al. (2021) scite: Smart citation index classifying supporting and contrasting citations",
        "summary": (
            "Peer-reviewed Quantitative Science Studies paper introducing deep-learning classification of "
            "scientific citation statements into supporting, contrasting, and mentioning evidence contexts."
        ),
        "epistemic_status": "LITERATURE_REPORTED",
        "confidence": 0.93,
        "uncertainty": 0.07,
        "source_uri": "https://doi.org/10.1162/qss_a_00146",
        "citation_key": "Nicholson2021",
        "license": "CC BY 4.0 (article)",
        "artifact_ref_id": "pub_nicholson_2021_scite",
        "metadata_json": {
            "doi": "10.1162/qss_a_00146",
            "journal": "Quantitative Science Studies",
            "year": 2021,
            "keywords": ["scite", "smart citations", "supporting", "contrasting", "citation classification", "scientific evidence"],
        },
    },
    {
        "node_id": "doc_biopython_2009",
        "node_type": "document",
        "title": "Cock et al. (2009) Biopython: Open-source Python tools for biological sequence parsing & analysis",
        "summary": (
            "Canonical Bioinformatics reference for Biopython SeqIO FASTA parsing, alphabet validation, "
            "header accession extraction, and descriptive protein physicochemical property metrics."
        ),
        "epistemic_status": "LITERATURE_REPORTED",
        "confidence": 0.96,
        "uncertainty": 0.04,
        "source_uri": "https://doi.org/10.1093/bioinformatics/btp163",
        "citation_key": "Cock2009",
        "license": "Biopython License / BSD-3-Clause",
        "artifact_ref_id": "pub_cock_2009_biopython",
        "metadata_json": {
            "doi": "10.1093/bioinformatics/btp163",
            "journal": "Bioinformatics",
            "year": 2009,
            "keywords": ["Biopython", "FASTA", "SeqIO", "sequence validation", "protein", "accession", "descriptive statistics"],
        },
    },
    {
        "node_id": "doc_3dmol_2015",
        "node_type": "document",
        "title": "Rego & Koes (2015) 3Dmol.js: Hardware-accelerated WebGL molecular structure visualization",
        "summary": (
            "Peer-reviewed Bioinformatics paper describing 3Dmol.js client-side WebGL rendering of PDB "
            "macromolecular coordinates, secondary structure cartoons, surface representations, and B-factor coloring."
        ),
        "epistemic_status": "LITERATURE_REPORTED",
        "confidence": 0.95,
        "uncertainty": 0.05,
        "source_uri": "https://doi.org/10.1093/bioinformatics/btu829",
        "citation_key": "Rego2015",
        "license": "BSD-3-Clause",
        "artifact_ref_id": "pub_rego_2015_3dmol",
        "metadata_json": {
            "doi": "10.1093/bioinformatics/btu829",
            "journal": "Bioinformatics",
            "year": 2015,
            "keywords": ["3Dmol.js", "WebGL", "molecular visualization", "PDB", "3D structure", "B-factor", "cartoon"],
        },
    },
    {
        "node_id": "doc_scipy_2020",
        "node_type": "document",
        "title": "Virtanen et al. (2020) SciPy 1.0: Fundamental numerical ODE solvers and scientific computing",
        "summary": (
            "Nature Methods reference for SciPy adaptive numerical integration algorithms including RK23, RK45, "
            "DOP853, and implicit Radau solvers used in reproducible mathematical verification and sensitivity analysis."
        ),
        "epistemic_status": "LITERATURE_REPORTED",
        "confidence": 0.97,
        "uncertainty": 0.03,
        "source_uri": "https://doi.org/10.1038/s41592-019-0686-2",
        "citation_key": "Virtanen2020",
        "license": "BSD-3-Clause",
        "artifact_ref_id": "pub_virtanen_2020_scipy",
        "metadata_json": {
            "doi": "10.1038/s41592-019-0686-2",
            "journal": "Nature Methods",
            "year": 2020,
            "keywords": ["SciPy", "solve_ivp", "RK45", "DOP853", "Radau", "ODE", "numerical integration", "sensitivity"],
        },
    },
    {
        "node_id": "doc_hpa_gtex_atlas",
        "node_type": "document",
        "title": "Uhlén et al. (2015) Human Protein Atlas & GTEx Consortium (2020) Baseline Human Tissue Expression Atlases",
        "summary": (
            "Foundational Science atlases establishing healthy baseline human tissue transcriptomic and proteomic "
            "expression profiles (nTPM) across major organs. Healthy baseline nTPM alone does not establish clinical "
            "pathogen virulence or organ severity without experimental validation; HPA carries CC BY-SA 3.0 ShareAlike terms."
        ),
        "epistemic_status": "LITERATURE_REPORTED",
        "confidence": 0.93,
        "uncertainty": 0.07,
        "source_uri": "https://doi.org/10.1126/science.1260419",
        "citation_key": "Uhlen2015_GTEx2020",
        "license": "CC BY-SA 3.0 (HPA) / Open Summary (GTEx)",
        "artifact_ref_id": "pub_uhlen_2015_hpa",
        "metadata_json": {
            "dois": ["10.1126/science.1260419", "10.1126/science.aaz1776"],
            "journal": "Science",
            "years": [2015, 2020],
            "keywords": ["Human Protein Atlas", "HPA", "GTEx", "tissue expression", "nTPM", "ACE2", "TMPRSS2", "CC BY-SA 3.0", "organ receptor"],
        },
    },
    {
        "node_id": "doc_patent_ontology_landscape",
        "node_type": "document",
        "title": "Granted Patent Landscape: Dynamic Ontology & Analytical Data Lineage (Palantir & IBM)",
        "summary": (
            "Freedom-to-operate (FTO) synthesis of granted USPTO patents US10872067B2 (Palantir 2020), "
            "US11714792B2 (Palantir 2023) on dynamic ontology data stores and write-back lineage, and "
            "US11334593B2 (IBM 2022) on ontology-driven automated ETL workflow generation. PathoSim avoids "
            "dynamic ontology write-back claims by using a static W3C PROV-O relational schema."
        ),
        "epistemic_status": "LITERATURE_REPORTED",
        "confidence": 0.91,
        "uncertainty": 0.09,
        "source_uri": "https://patents.google.com/patent/US11714792B2/en",
        "citation_key": "USPTO_Ontology_FTO",
        "license": "Granted USPTO Patents (FTO Analysis)",
        "artifact_ref_id": "pat_palantir_us11714792b2",
        "metadata_json": {
            "patent_ids": ["US10872067B2", "US11714792B2", "US11334593B2"],
            "assignees": ["Palantir Technologies Inc.", "IBM"],
            "keywords": ["patent", "Palantir", "IBM", "US10872067B2", "US11714792B2", "US11334593B2", "dynamic ontology", "ETL", "freedom to operate", "data lineage"],
        },
    },
    # --- Structure Assets (5, EXPERIMENTAL_VALIDATED) ---
    {
        "node_id": "struct_pdb_6vyb",
        "node_type": "structure_asset",
        "title": "RCSB PDB 6VYB: SARS-CoV-2 Spike Ectodomain Open State (1-RBD Up)",
        "summary": (
            "Experimental cryo-EM 3D atomic coordinates of the SARS-CoV-2 spike glycoprotein trimer in the "
            "open receptor-accessible conformation (chains A, B, C; 21,539 ATOM records in data/structures/6vyb.pdb), "
            "used for surface accessibility (WCN) and 3Dmol.js structural inspection."
        ),
        "epistemic_status": "EXPERIMENTAL_VALIDATED",
        "confidence": 0.98,
        "uncertainty": 0.02,
        "source_uri": "https://www.rcsb.org/structure/6VYB",
        "citation_key": "PDB_6VYB",
        "license": "CC0 1.0 Universal (RCSB PDB)",
        "artifact_ref_id": "6vyb",
        "metadata_json": {
            "pdb_id": "6VYB",
            "repo_path": "data/structures/6vyb.pdb",
            "chains": ["A", "B", "C"],
            "atom_count": 21539,
            "conformation": "Open (1-RBD up)",
            "keywords": ["6VYB", "PDB", "SARS-CoV-2", "spike", "open conformation", "RBD", "3D structure", "cryo-EM"],
        },
    },
    {
        "node_id": "struct_pdb_6vxx",
        "node_type": "structure_asset",
        "title": "RCSB PDB 6VXX: SARS-CoV-2 Spike Glycoprotein Closed State (3-RBD Down)",
        "summary": (
            "Experimental cryo-EM 3D coordinates of the SARS-CoV-2 spike ectodomain trimer in the closed "
            "conformation (chains A, B, C; 22,812 ATOM records in data/structures/6vxx.pdb) serving as a "
            "paired conformational reference alongside open-state PDB 6VYB."
        ),
        "epistemic_status": "EXPERIMENTAL_VALIDATED",
        "confidence": 0.98,
        "uncertainty": 0.02,
        "source_uri": "https://www.rcsb.org/structure/6VXX",
        "citation_key": "PDB_6VXX",
        "license": "CC0 1.0 Universal (RCSB PDB)",
        "artifact_ref_id": "6vxx",
        "metadata_json": {
            "pdb_id": "6VXX",
            "repo_path": "data/structures/6vxx.pdb",
            "chains": ["A", "B", "C"],
            "atom_count": 22812,
            "conformation": "Closed (3-RBD down)",
            "keywords": ["6VXX", "PDB", "SARS-CoV-2", "spike", "closed conformation", "RBD", "3D structure"],
        },
    },
    {
        "node_id": "struct_pdb_7cab",
        "node_type": "structure_asset",
        "title": "RCSB PDB 7CAB: SARS-CoV-2 Spike Neutralizing Antibody Complex",
        "summary": (
            "Experimental cryo-EM structure capturing neutralizing antibody recognition of the SARS-CoV-2 "
            "spike RBD epitope (chains A, B, C; 24,138 ATOM records in data/structures/7cab.pdb)."
        ),
        "epistemic_status": "EXPERIMENTAL_VALIDATED",
        "confidence": 0.97,
        "uncertainty": 0.03,
        "source_uri": "https://www.rcsb.org/structure/7CAB",
        "citation_key": "PDB_7CAB",
        "license": "CC0 1.0 Universal (RCSB PDB)",
        "artifact_ref_id": "7cab",
        "metadata_json": {
            "pdb_id": "7CAB",
            "repo_path": "data/structures/7cab.pdb",
            "chains": ["A", "B", "C"],
            "atom_count": 24138,
            "keywords": ["7CAB", "PDB", "SARS-CoV-2", "antibody complex", "RBD", "neutralization", "epitope"],
        },
    },
    {
        "node_id": "struct_pdb_1rvx",
        "node_type": "structure_asset",
        "title": "RCSB PDB 1RVX: Influenza A H1N1 1934 Hemagglutinin Structure",
        "summary": (
            "Experimental X-ray crystal structure of Influenza A H1 hemagglutinin trimer (6 chains A-F; "
            "11,512 ATOM records in data/structures/1rvx_no_HETATM.pdb) supporting H1 HA accessibility calculations."
        ),
        "epistemic_status": "EXPERIMENTAL_VALIDATED",
        "confidence": 0.96,
        "uncertainty": 0.04,
        "source_uri": "https://www.rcsb.org/structure/1RVX",
        "citation_key": "PDB_1RVX",
        "license": "CC0 1.0 Universal (RCSB PDB)",
        "artifact_ref_id": "1rvx_no_HETATM",
        "metadata_json": {
            "pdb_id": "1RVX",
            "repo_path": "data/structures/1rvx_no_HETATM.pdb",
            "chains": ["A", "B", "C", "D", "E", "F"],
            "atom_count": 11512,
            "keywords": ["1RVX", "PDB", "Influenza", "H1N1", "hemagglutinin", "3D structure"],
        },
    },
    {
        "node_id": "struct_pdb_5fyl",
        "node_type": "structure_asset",
        "title": "RCSB PDB 5FYL: HIV-1 Env BG505 SOSIP.664 Trimer Structure",
        "summary": (
            "Experimental crystal structure of the HIV-1 BG505 Env glycoprotein trimer (6 chains A/B/C/X/Y/Z; "
            "13,698 ATOM records in data/structures/5FYL_Env_trimer.pdb) used for Env structural escape benchmarks."
        ),
        "epistemic_status": "EXPERIMENTAL_VALIDATED",
        "confidence": 0.96,
        "uncertainty": 0.04,
        "source_uri": "https://www.rcsb.org/structure/5FYL",
        "citation_key": "PDB_5FYL",
        "license": "CC0 1.0 Universal (RCSB PDB)",
        "artifact_ref_id": "5FYL_Env_trimer",
        "metadata_json": {
            "pdb_id": "5FYL",
            "repo_path": "data/structures/5FYL_Env_trimer.pdb",
            "chains": ["A", "B", "C", "X", "Y", "Z"],
            "atom_count": 13698,
            "keywords": ["5FYL", "PDB", "HIV-1", "Env", "BG505", "trimer", "3D structure"],
        },
    },
    # --- Dataset Versions (4: 2 EXPERIMENTAL_VALIDATED, 1 LITERATURE_REPORTED, 1 REQUIRES_VALIDATION) ---
    {
        "node_id": "ds_spike_fasta_p0dtc2_v1",
        "node_type": "dataset_version",
        "title": "UniProt P0DTC2 Reference SARS-CoV-2 Spike FASTA Snapshot (v1)",
        "summary": (
            "Canonical 1,273-amino-acid SARS-CoV-2 Spike reference protein sequence (sp|P0DTC2|SPIKE_SARS2) "
            "stored in data/sequences/SPIKE_SARS2.fasta and validated via Biopython SeqIO parsing, SHA-256 "
            "content hashing, and RO-Crate 1.1 provenance metadata."
        ),
        "epistemic_status": "EXPERIMENTAL_VALIDATED",
        "confidence": 0.99,
        "uncertainty": 0.01,
        "source_uri": "https://www.uniprot.org/uniprotkb/P0DTC2",
        "citation_key": "UniProt_P0DTC2",
        "license": "CC BY 4.0 (UniProt)",
        "artifact_ref_id": "SPIKE_SARS2.fasta",
        "metadata_json": {
            "accession": "P0DTC2",
            "repo_path": "data/sequences/SPIKE_SARS2.fasta",
            "length_aa": 1273,
            "alphabet": "protein",
            "keywords": ["FASTA", "P0DTC2", "Biopython", "sequence validation", "versioning", "SHA-256", "RO-Crate", "UniProt"],
        },
    },
    {
        "node_id": "ds_bloom_rbd_dms_v1",
        "node_type": "dataset_version",
        "title": "Bloom Lab Experimental SARS-CoV-2 RBD Deep Mutational Scanning Escape Dataset",
        "summary": (
            "Wet-lab deep mutational scanning (DMS) antibody escape measurements across 3,819 single amino-acid "
            "substitutions in the SARS-CoV-2 Spike RBD (635 measured escape positives in data/experiments/bloom_rbd_escape/ "
            "and results/summaries_with_scores/spike_rbd_evescape.csv)."
        ),
        "epistemic_status": "EXPERIMENTAL_VALIDATED",
        "confidence": 0.95,
        "uncertainty": 0.05,
        "source_uri": "https://github.com/jbloomlab/SARS2_RBD_Ab_escape_maps",
        "citation_key": "BloomRBD_DMS",
        "license": "MIT / Public Research Dataset",
        "artifact_ref_id": "bloom_rbd_escape",
        "metadata_json": {
            "repo_path": "data/experiments/bloom_rbd_escape/",
            "escape_positives": 635,
            "total_mutations": 3819,
            "keywords": ["DMS", "deep mutational scanning", "Bloom lab", "RBD", "antibody escape", "experimental benchmark"],
        },
    },
    {
        "node_id": "ds_hpa_gtex_baseline_v1",
        "node_type": "dataset_version",
        "title": "Curated 5-Organ HPA v23 / GTEx v8 Baseline Tissue Receptor Expression Table",
        "summary": (
            "Reference normalized Transcripts Per Million (nTPM) baseline expression matrix across 5 human "
            "anatomical regions (nasal, lung, gut, cns, liver) and 13 host genes (ACE2, TMPRSS2, FURIN, CTSL, "
            "NRP1, etc.) curated in platform/backend/tropism_mapper.py. Subject to HPA CC BY-SA 3.0 ShareAlike terms."
        ),
        "epistemic_status": "LITERATURE_REPORTED",
        "confidence": 0.89,
        "uncertainty": 0.11,
        "source_uri": "https://www.proteinatlas.org/",
        "citation_key": "HPAv23_GTExv8",
        "license": "CC BY-SA 3.0 (HPA ShareAlike) / GTEx Open Summary",
        "artifact_ref_id": "hpa_gtex_5organ_table",
        "metadata_json": {
            "repo_path": "platform/backend/tropism_mapper.py",
            "organs": ["nasal", "lung", "gut", "cns", "liver"],
            "gene_count": 13,
            "license_warning": "CC BY-SA 3.0 ShareAlike applies to redistributed HPA-derived tables",
            "keywords": ["HPA", "GTEx", "nTPM", "tissue expression", "receptor", "ACE2", "TMPRSS2", "pulmonary", "CC BY-SA 3.0"],
        },
    },
    {
        "node_id": "ds_gisaid_summary_restricted",
        "node_type": "dataset_version",
        "title": "GISAID-Linked SARS-CoV-2 Mutation Frequency Summary (Restricted Non-Commercial Archive)",
        "summary": (
            "Historical GISAID EpiCoV surveillance count tables in results/summaries_with_gisaid/ "
            "(spike_dist_one_scores_gisaid.csv). Subject to strict GISAID Data Access Agreement prohibiting "
            "commercial use and third-party redistribution; exhibits observational sequencing sampling bias."
        ),
        "epistemic_status": "REQUIRES_VALIDATION",
        "confidence": 0.62,
        "uncertainty": 0.38,
        "source_uri": "https://gisaid.org/",
        "citation_key": "GISAID_EpiCoV_2023",
        "license": "GISAID Data Access Agreement (Restricted / Non-Commercial)",
        "artifact_ref_id": "spike_dist_one_scores_gisaid.csv",
        "metadata_json": {
            "repo_path": "results/summaries_with_gisaid/spike_dist_one_scores_gisaid.csv",
            "commercial_blocker": True,
            "keywords": ["GISAID", "non-redistribution", "commercial restriction", "surveillance", "sampling bias", "license"],
        },
    },
    # --- Simulation Runs (4: 3 COMPUTATIONAL_VERIFIED, 1 ILLUSTRATIVE_DEMO) ---
    {
        "node_id": "sim_harmonic_oscillator_rk45",
        "node_type": "simulation_run",
        "title": "SciPy RK45 Damped Driven Harmonic Oscillator Verification Run",
        "summary": (
            "Deterministic non-biological ODE benchmark solving m*x'' + c*x' + k*x = F0*cos(omega*t) with "
            "SciPy solve_ivp RK45 (rtol=1e-6, atol=1e-9), analytically verified against the exact closed-form "
            "transient + steady-state solution with max absolute error < 1e-6."
        ),
        "epistemic_status": "COMPUTATIONAL_VERIFIED",
        "confidence": 0.98,
        "uncertainty": 0.02,
        "source_uri": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html",
        "citation_key": "SciPy_DHO_RK45",
        "license": "MIT (PathoSim) / BSD-3-Clause (SciPy)",
        "artifact_ref_id": "damped_harmonic_oscillator",
        "metadata_json": {
            "system_id": "damped_harmonic_oscillator",
            "method": "RK45",
            "validation_type": "exact_analytical_solution",
            "keywords": ["SciPy", "RK45", "damped harmonic oscillator", "ODE", "analytical solution", "verification", "error"],
        },
    },
    {
        "node_id": "sim_thermal_network_3node",
        "node_type": "simulation_run",
        "title": "SciPy Conservative 3-Node Thermal Diffusion Network Verification Run",
        "summary": (
            "Deterministic 3-node coupled heat-conduction ODE system verified via exact total thermal energy "
            "conservation (sum C_i * T_i = const) and closed-form matrix exponential solution using SciPy integrators."
        ),
        "epistemic_status": "COMPUTATIONAL_VERIFIED",
        "confidence": 0.97,
        "uncertainty": 0.03,
        "source_uri": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html",
        "citation_key": "SciPy_Thermal3Node",
        "license": "MIT (PathoSim) / BSD-3-Clause (SciPy)",
        "artifact_ref_id": "thermal_network_3node",
        "metadata_json": {
            "system_id": "thermal_network_3node",
            "method": "Radau",
            "validation_type": "conservation_law",
            "keywords": ["thermal diffusion", "network", "energy conservation", "ODE", "Radau", "SciPy", "verification"],
        },
    },
    {
        "node_id": "sim_lorenz63_dop853",
        "node_type": "simulation_run",
        "title": "SciPy DOP853 Lorenz-63 Atmospheric Convection Chaotic Attractor Run",
        "summary": (
            "High-order Dormand-Prince DOP853 numerical integration of the classical Lorenz-63 convective "
            "ODE system (sigma=10, rho=28, beta=8/3) verified via exact phase-space volume contraction "
            "divergence (div f = -(sigma + 1 + beta)) and multi-tolerance convergence benchmarks."
        ),
        "epistemic_status": "COMPUTATIONAL_VERIFIED",
        "confidence": 0.95,
        "uncertainty": 0.05,
        "source_uri": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html",
        "citation_key": "SciPy_Lorenz63",
        "license": "MIT (PathoSim) / BSD-3-Clause (SciPy)",
        "artifact_ref_id": "lorenz_63",
        "metadata_json": {
            "system_id": "lorenz_63",
            "method": "DOP853",
            "validation_type": "phase_space_divergence",
            "keywords": ["Lorenz", "chaotic attractor", "DOP853", "atmospheric convection", "ODE", "divergence", "SciPy"],
        },
    },
    {
        "node_id": "sim_legacy_tropism_heuristic",
        "node_type": "simulation_run",
        "title": "Illustrative Legacy 5-Organ Receptor Tropism & Within-Host ODE Parameterization",
        "summary": (
            "Pedagogical heuristic model in platform/backend/tropism_mapper.py and ode_simulator.py combining "
            "baseline HPA/GTEx receptor expression with uncalibrated synthetic pathway multipliers. Explicitly "
            "labeled ILLUSTRATIVE_DEMO; not clinically validated for organ tropism or severity forecasting."
        ),
        "epistemic_status": "ILLUSTRATIVE_DEMO",
        "confidence": 0.45,
        "uncertainty": 0.55,
        "source_uri": "platform/backend/tropism_mapper.py",
        "citation_key": "LegacyPathoSim_Demo",
        "license": "MIT (code) / HPA CC BY-SA 3.0 (input table)",
        "artifact_ref_id": "legacy_tropism_ode",
        "metadata_json": {
            "repo_path": "platform/backend/ode_simulator.py",
            "illustrative_disclaimer": "Heuristic pedagogical demonstration; requires clinical and wet-lab validation.",
            "keywords": ["tropism", "organ", "receptor", "pulmonary", "severity", "within-host ODE", "illustrative", "heuristic"],
        },
    },
    # --- Observations (4: 1 EXPERIMENTAL_VALIDATED, 1 COMPUTATIONAL_VERIFIED, 1 REQUIRES_VALIDATION, 1 ILLUSTRATIVE_DEMO) ---
    {
        "node_id": "obs_bloom_dms_escape_benchmark",
        "node_type": "observation",
        "title": "Experimental DMS Escape Validation: EVEscape Achieves 0.8312 AUROC on Bloom Lab RBD Assay",
        "summary": (
            "Recorded repository benchmark (EVAL_REPORT.md): pre-2020 EVEscape scoring discriminates 635/3,819 "
            "experimentally measured SARS-CoV-2 RBD antibody escape mutations with AUROC 0.8312 vs 0.4999 random "
            "(58.43% Recall@20%, 2.93x enrichment lift) and 0.8965 AUROC on Influenza H1 HA Doud DMS."
        ),
        "epistemic_status": "EXPERIMENTAL_VALIDATED",
        "confidence": 0.94,
        "uncertainty": 0.06,
        "source_uri": "EVAL_REPORT.md",
        "citation_key": "EvalReport_DMS",
        "license": "MIT License",
        "artifact_ref_id": "eval_metrics.json",
        "metadata_json": {
            "repo_path": "EVAL_REPORT.md",
            "bloom_auroc": 0.8312,
            "bloom_enrichment_20pct": 2.93,
            "flu_h1_auroc": 0.8965,
            "hiv_env_auroc": 0.7852,
            "keywords": ["DMS", "Bloom lab", "RBD", "antibody escape", "AUROC", "0.8312", "experimental validation"],
        },
    },
    {
        "node_id": "obs_precutoff_omicron_eval",
        "node_type": "observation",
        "title": "Pre-Cutoff Temporal Holdout Evaluation: Pre-2021-11 EVEscape+ESM2 Ensemble on Held-Out Omicron VOCs",
        "summary": (
            "Zero-leakage pre-Omicron (<2021-11) temporal holdout benchmark in EVAL_REPORT.md: EVEscape+ESM2 "
            "ensemble achieves 0.7716 AUROC (59.52% Recall@20%) on 42 held-out Omicron spike mutations vs 0.5004 "
            "random baseline, using GISAID emergence dates strictly for retrospective evaluation."
        ),
        "epistemic_status": "COMPUTATIONAL_VERIFIED",
        "confidence": 0.88,
        "uncertainty": 0.12,
        "source_uri": "EVAL_REPORT.md",
        "citation_key": "EvalReport_Temporal",
        "license": "MIT (code) / GISAID DAA (evaluation dates)",
        "artifact_ref_id": "run_temporal_eval.py",
        "metadata_json": {
            "repo_path": "platform/backend/run_temporal_eval.py",
            "omicron_auroc": 0.7716,
            "omicron_recall_20pct": 0.5952,
            "cutoff_date": "2021-11",
            "keywords": ["Omicron", "pre-cutoff", "temporal holdout", "EVEscape", "ESM2", "AUROC", "0.7716", "escape model"],
        },
    },
    {
        "node_id": "obs_cross_pathogen_escape_hypothesis",
        "node_type": "observation",
        "title": "Unvalidated Cross-Pathogen Escape Ranking Hypothesis for Nipah G (7TYO) and Lassa GPC (7PUY)",
        "summary": (
            "Computational site-level escape predictions computed for Nipah glycoprotein G and Lassa GPC "
            "(results/summaries_with_scores/nipah_glycoprotein_evescape.csv, lassa_glycoprotein_evescape.csv) "
            "lack comprehensive prospective neutralization DMS assays and strictly require wet-lab validation."
        ),
        "epistemic_status": "REQUIRES_VALIDATION",
        "confidence": 0.58,
        "uncertainty": 0.42,
        "source_uri": "results/summaries_with_scores/nipah_glycoprotein_evescape.csv",
        "citation_key": "Hypothesis_NipahLassa",
        "license": "MIT License",
        "artifact_ref_id": "nipah_lassa_scores",
        "metadata_json": {
            "repo_paths": [
                "results/summaries_with_scores/nipah_glycoprotein_evescape.csv",
                "results/summaries_with_scores/lassa_glycoprotein_evescape.csv",
            ],
            "validation_gap": "No prospective neutralization DMS validation dataset bundled for Nipah/Lassa",
            "keywords": ["Nipah", "Lassa", "viral glycoprotein", "escape prediction", "neutralization", "hypothesis", "requires validation"],
        },
    },
    {
        "node_id": "obs_uncalibrated_organ_severity_demo",
        "node_type": "observation",
        "title": "Illustrative Uncalibrated Pulmonary & CNS Organ Severity Tropism Forecast Claim",
        "summary": (
            "Synthetic pedagogical claim projecting elevated pulmonary and CNS organ tropism severity directly "
            "from heuristic HPA/GTEx receptor expression multipliers. Uncalibrated against clinical cohorts and "
            "contradicted by methodological requirements for experimental receptor-binding and host-immunity validation."
        ),
        "epistemic_status": "ILLUSTRATIVE_DEMO",
        "confidence": 0.35,
        "uncertainty": 0.65,
        "source_uri": "platform/backend/tropism_mapper.py",
        "citation_key": "DemoClaim_OrganSeverity",
        "license": "MIT (Illustrative Demo Only)",
        "artifact_ref_id": "demo_organ_severity",
        "metadata_json": {
            "warning": "ILLUSTRATIVE_DEMO claim; explicitly contradicted as a clinical severity predictor.",
            "keywords": ["pulmonary", "organ severity", "tropism forecast", "human tissue receptor expression", "CNS", "illustrative"],
        },
    },
    # --- Annotations (2: 1 COMPUTATIONAL_VERIFIED, 1 REQUIRES_VALIDATION) ---
    {
        "node_id": "ann_gisaid_hpa_license_audit",
        "node_type": "annotation",
        "title": "Commercial License & Compliance Risk Audit: GISAID Non-Redistribution & HPA CC BY-SA 3.0",
        "summary": (
            "Structured legal-technical audit identifying two commercial release blockers in repository assets: "
            "(1) GISAID Data Access Agreement forbids commercial redistribution of files in results/summaries_with_gisaid/ "
            "and data/gisaid/; (2) Human Protein Atlas (HPA v23) carries CC BY-SA 3.0 ShareAlike copyleft obligations on "
            "derivative tables, whereas RCSB PDB (CC0), HuBMAP (CC BY 4.0), and core libraries (MIT/BSD/Apache-2.0) are commercially clear."
        ),
        "epistemic_status": "COMPUTATIONAL_VERIFIED",
        "confidence": 0.96,
        "uncertainty": 0.04,
        "source_uri": "docs/VERIFIED_REFERENCE_REGISTER.md",
        "citation_key": "PathoSim_LicenseAudit_2026",
        "license": "MIT License",
        "artifact_ref_id": "license_audit_2026",
        "metadata_json": {
            "critical_blockers": ["GISAID Data Access Agreement"],
            "copyleft_warnings": ["HPA CC BY-SA 3.0"],
            "clear_sources": ["RCSB PDB CC0", "NIH HuBMAP CC BY 4.0", "OpenAlex CC0"],
            "keywords": ["GISAID", "non-redistribution", "commercial restriction", "Human Protein Atlas", "CC BY-SA", "ShareAlike", "license audit"],
        },
    },
    {
        "node_id": "ann_multimodal_ensemble_roadmap",
        "node_type": "annotation",
        "title": "Planned Multimodal Scientific PDF/Figure/Table Extraction & Model-Ensemble Roadmap (Unvalidated)",
        "summary": (
            "Engineering architecture proposal for future multimodal scientific document extraction combining "
            "layout-aware PDF OCR, figure/table parsing, OpenAlex bibliographic sync, and citation-intent "
            "classification ensembles. Marked REQUIRES_VALIDATION: not yet implemented or benchmarked on clinical PDFs."
        ),
        "epistemic_status": "REQUIRES_VALIDATION",
        "confidence": 0.55,
        "uncertainty": 0.45,
        "source_uri": "docs/reports/01_research_intelligence_report.md",
        "citation_key": "PathoSim_MultimodalRoadmap",
        "license": "MIT License",
        "artifact_ref_id": "multimodal_roadmap",
        "metadata_json": {
            "status": "architecture_proposal_only",
            "requires_engineering": True,
            "keywords": ["multimodal", "PDF extraction", "figure", "table", "OCR", "citation classification", "ensemble", "roadmap"],
        },
    },
]

# 44 W3C PROV-O typed directed edges covering all 8 VALID_RELATION_TYPES.
# Convention: source_node_id --RELATION--> target_node_id (source depends on / references / is supported or contradicted by target).
SEED_EDGES: List[Tuple[str, str, str, str, float, str]] = [
    # (edge_id, source, target, relation_type, weight, rationale)
    # Provenance & literature citation backbone
    ("edge_001", "doc_rocrate_2022", "doc_provo_2013", "CITES", 0.92, "RO-Crate JSON-LD provenance maps research object lineage onto W3C PROV-O predicates."),
    ("edge_002", "doc_scite_2021", "doc_provo_2013", "CITES", 0.78, "Smart citation provenance complements W3C PROV-O derivation chains with claim polarity."),
    ("edge_003", "doc_patent_ontology_landscape", "doc_provo_2013", "CITES", 0.88, "FTO analysis contrasts static W3C PROV-O relational graphs against dynamic ontology patents."),
    ("edge_004", "doc_evescape_2023", "struct_pdb_6vyb", "USES_STRUCTURE", 0.95, "EVEscape accessibility computes weighted contact number on open SARS-CoV-2 spike PDB 6VYB."),
    ("edge_005", "doc_evescape_2023", "struct_pdb_6vxx", "USES_STRUCTURE", 0.93, "EVEscape structural accessibility incorporates closed SARS-CoV-2 spike conformation PDB 6VXX."),
    ("edge_006", "doc_evescape_2023", "struct_pdb_1rvx", "USES_STRUCTURE", 0.90, "EVEscape evaluates Influenza H1 hemagglutinin escape using experimental structure PDB 1RVX."),
    ("edge_007", "doc_evescape_2023", "struct_pdb_5fyl", "USES_STRUCTURE", 0.90, "EVEscape evaluates HIV-1 Env BG505 escape using experimental trimer structure PDB 5FYL."),
    ("edge_008", "doc_evescape_2023", "ds_bloom_rbd_dms_v1", "USES_DATASET", 0.94, "EVEscape benchmarks pre-pandemic escape predictions against Bloom Lab RBD DMS escape maps."),
    ("edge_009", "doc_evescape_2023", "ds_spike_fasta_p0dtc2_v1", "USES_DATASET", 0.96, "EVEscape indexes SARS-CoV-2 spike mutations against reference sequence UniProt P0DTC2."),
    # Dataset & structure grounding
    ("edge_010", "ds_spike_fasta_p0dtc2_v1", "doc_biopython_2009", "DERIVED_FROM", 0.92, "FASTA ingestion, alphabet verification, and sequence metrics are parsed with Biopython."),
    ("edge_011", "ds_spike_fasta_p0dtc2_v1", "doc_rocrate_2022", "SUPPORTED_BY", 0.90, "Immutable dataset version exports a FAIR RO-Crate 1.1 JSON-LD manifest with SHA-256 digest."),
    ("edge_012", "ds_spike_fasta_p0dtc2_v1", "doc_provo_2013", "SUPPORTED_BY", 0.90, "Dataset snapshot lineage follows W3C PROV-O entity derivation semantics."),
    ("edge_013", "struct_pdb_6vyb", "doc_3dmol_2015", "SUPPORTED_BY", 0.86, "Interactive WebGL inspection and B-factor mapping of PDB 6VYB is rendered via 3Dmol.js."),
    ("edge_014", "struct_pdb_6vxx", "doc_3dmol_2015", "SUPPORTED_BY", 0.85, "Closed-state spike PDB 6VXX is interactively rendered and measured with 3Dmol.js."),
    ("edge_015", "struct_pdb_7cab", "doc_3dmol_2015", "SUPPORTED_BY", 0.85, "Antibody-RBD complex PDB 7CAB interface visualization uses 3Dmol.js."),
    ("edge_016", "struct_pdb_7cab", "struct_pdb_6vyb", "SUPPORTED_BY", 0.84, "Antibody binding epitope in 7CAB structurally corroborates exposed RBD loops in 6VYB."),
    ("edge_017", "ds_bloom_rbd_dms_v1", "struct_pdb_7cab", "USES_STRUCTURE", 0.88, "Experimental RBD antibody escape sites map directly onto neutralizing epitopes in PDB 7CAB."),
    ("edge_018", "ds_bloom_rbd_dms_v1", "ds_spike_fasta_p0dtc2_v1", "DERIVED_FROM", 0.95, "RBD DMS substitution coordinates align to canonical P0DTC2 spike residue numbering."),
    # Experimental DMS validation observation
    ("edge_019", "obs_bloom_dms_escape_benchmark", "ds_bloom_rbd_dms_v1", "USES_DATASET", 0.97, "AUROC 0.8312 benchmark is directly measured on the Bloom Lab experimental RBD DMS dataset."),
    ("edge_020", "obs_bloom_dms_escape_benchmark", "doc_evescape_2023", "DERIVED_FROM", 0.95, "Benchmark evaluates pre-2020 EVEscape composite scores defined in Thadani et al. (2023)."),
    ("edge_021", "obs_bloom_dms_escape_benchmark", "struct_pdb_6vyb", "USES_STRUCTURE", 0.90, "Surface accessibility component of the evaluated EVEscape score uses open spike PDB 6VYB."),
    ("edge_022", "obs_bloom_dms_escape_benchmark", "struct_pdb_1rvx", "USES_STRUCTURE", 0.86, "Included Influenza H1 DMS benchmark (0.8965 AUROC) uses H1 HA structure PDB 1RVX."),
    ("edge_023", "obs_bloom_dms_escape_benchmark", "struct_pdb_5fyl", "USES_STRUCTURE", 0.86, "Included HIV-1 Env DMS benchmark (0.7852 AUROC) uses BG505 trimer structure PDB 5FYL."),
    # Pre-cutoff Omicron temporal holdout observation
    ("edge_024", "obs_precutoff_omicron_eval", "doc_evescape_2023", "DERIVED_FROM", 0.94, "Temporal holdout ensemble builds on pre-2020 EVEscape evolutionary escape scores."),
    ("edge_025", "obs_precutoff_omicron_eval", "ds_gisaid_summary_restricted", "USES_DATASET", 0.78, "Retrospective post-2021-11 emergence dates are derived from GISAID summary tables (restricted license)."),
    ("edge_026", "obs_precutoff_omicron_eval", "struct_pdb_6vyb", "USES_STRUCTURE", 0.88, "Spike RBD structural accessibility features in the ensemble originate from PDB 6VYB."),
    ("edge_027", "obs_precutoff_omicron_eval", "obs_bloom_dms_escape_benchmark", "SUPPORTED_BY", 0.87, "Retrospective Omicron VOC lift aligns with experimental Bloom Lab RBD DMS escape discrimination."),
    # Numerical SciPy verification runs
    ("edge_028", "sim_harmonic_oscillator_rk45", "doc_scipy_2020", "DERIVED_FROM", 0.97, "Adaptive Runge-Kutta RK45 integration uses SciPy 1.0 solve_ivp."),
    ("edge_029", "sim_harmonic_oscillator_rk45", "doc_provo_2013", "SUPPORTED_BY", 0.88, "Deterministic run hash and parameter provenance conform to W3C PROV-O activity tracking."),
    ("edge_030", "sim_thermal_network_3node", "doc_scipy_2020", "DERIVED_FROM", 0.97, "Implicit Radau solver and energy conservation checks execute via SciPy 1.0."),
    ("edge_031", "sim_lorenz63_dop853", "doc_scipy_2020", "DERIVED_FROM", 0.96, "High-order Dormand-Prince DOP853 chaotic attractor integration uses SciPy 1.0."),
    ("edge_032", "sim_thermal_network_3node", "sim_harmonic_oscillator_rk45", "SUPPORTED_BY", 0.82, "Shares the reusable PathoSim SciPy solver convergence & tolerance verification harness."),
    ("edge_033", "sim_lorenz63_dop853", "sim_harmonic_oscillator_rk45", "SUPPORTED_BY", 0.82, "Shares deterministic hashing and convergence benchmarking harness with harmonic oscillator run."),
    # Tissue expression, heuristic tropism, and explicit epistemic CONTRADICTED_BY boundary
    ("edge_034", "ds_hpa_gtex_baseline_v1", "doc_hpa_gtex_atlas", "DERIVED_FROM", 0.94, "5-organ baseline nTPM table is curated from published HPA v23 and GTEx v8 atlases."),
    ("edge_035", "sim_legacy_tropism_heuristic", "ds_hpa_gtex_baseline_v1", "USES_DATASET", 0.80, "Heuristic 5-organ tropism calculator reads baseline receptor nTPM from HPA/GTEx table."),
    ("edge_036", "sim_legacy_tropism_heuristic", "doc_scipy_2020", "DERIVED_FROM", 0.75, "Within-host coupled ODE trajectories are integrated numerically with SciPy."),
    ("edge_037", "obs_uncalibrated_organ_severity_demo", "sim_legacy_tropism_heuristic", "GENERATED_BY_SIMULATION", 0.85, "Illustrative organ severity forecast is generated by the uncalibrated heuristic tropism ODE."),
    ("edge_038", "obs_uncalibrated_organ_severity_demo", "doc_hpa_gtex_atlas", "CONTRADICTED_BY", 0.92, "Baseline healthy tissue nTPM expression alone does not establish clinical organ virulence or severity without experimental validation."),
    # Unvalidated cross-pathogen hypothesis
    ("edge_039", "obs_cross_pathogen_escape_hypothesis", "doc_evescape_2023", "DERIVED_FROM", 0.82, "Nipah G and Lassa GPC escape scores apply the computational EVEscape pipeline without prospective DMS assays."),
    ("edge_040", "obs_cross_pathogen_escape_hypothesis", "obs_bloom_dms_escape_benchmark", "CONTRADICTED_BY", 0.72, "Unlike SARS-CoV-2 RBD (validated by Bloom DMS), Nipah/Lassa predictions lack prospective experimental neutralization benchmarks."),
    # License audit & multimodal roadmap annotations
    ("edge_041", "ann_gisaid_hpa_license_audit", "ds_gisaid_summary_restricted", "ANNOTATES", 0.98, "Flags GISAID Data Access Agreement as a critical commercial non-redistribution blocker."),
    ("edge_042", "ann_gisaid_hpa_license_audit", "ds_hpa_gtex_baseline_v1", "ANNOTATES", 0.95, "Flags Human Protein Atlas CC BY-SA 3.0 ShareAlike copyleft obligation on redistributed derivative tables."),
    ("edge_043", "ann_gisaid_hpa_license_audit", "doc_patent_ontology_landscape", "CITES", 0.86, "Integrates software/data licensing audit with granted ontology patent FTO boundaries."),
    ("edge_044", "ann_multimodal_ensemble_roadmap", "doc_scite_2021", "CITES", 0.80, "Proposed future citation-polarity ensemble builds on scite smart citation methodology; unvalidated."),
]


def seed_research_graph(db: Session) -> Dict[str, int]:
    """Idempotently seed verified references, ELSIG nodes, and W3C PROV-O edges."""
    refs_added = 0
    nodes_added = 0
    edges_added = 0

    existing_ref_ids = set(db.scalars(select(VerifiedReference.ref_id)).all())
    for ref in load_verified_references_from_disk():
        if ref["ref_id"] not in existing_ref_ids:
            db.add(
                VerifiedReference(
                    ref_id=ref["ref_id"],
                    category=ref["category"],
                    title=ref["title"],
                    authors_or_org=ref["authors_or_org"],
                    year=ref.get("year"),
                    identifier=ref.get("identifier", ""),
                    url=ref["url"],
                    license=ref.get("license", "Unspecified"),
                    commercial_use_status=ref.get("commercial_use_status", "Verify terms"),
                    notes=ref.get("notes", ""),
                    verified_at=ref.get("verified_at", ""),
                )
            )
            existing_ref_ids.add(ref["ref_id"])
            refs_added += 1

    existing_node_ids = set(db.scalars(select(EvidenceNode.node_id)).all())
    for n in SEED_NODES:
        if n["node_id"] not in existing_node_ids:
            db.add(
                EvidenceNode(
                    node_id=n["node_id"],
                    node_type=n["node_type"],
                    title=n["title"],
                    summary=n["summary"],
                    epistemic_status=n["epistemic_status"],
                    confidence=float(n["confidence"]),
                    uncertainty=float(n["uncertainty"]),
                    source_uri=n.get("source_uri", ""),
                    citation_key=n.get("citation_key", ""),
                    license=n.get("license", "Unspecified"),
                    artifact_ref_id=n.get("artifact_ref_id"),
                    metadata_json=dict(n.get("metadata_json", {})),
                )
            )
            existing_node_ids.add(n["node_id"])
            nodes_added += 1

    # Flush nodes before edges for foreign-key consistency
    db.flush()

    existing_edge_triples = {
        (row[0], row[1], row[2])
        for row in db.execute(
            select(
                EvidenceEdge.source_node_id,
                EvidenceEdge.target_node_id,
                EvidenceEdge.relation_type,
            )
        ).all()
    }
    existing_edge_ids = set(db.scalars(select(EvidenceEdge.edge_id)).all())

    for edge_id, src, tgt, rel, weight, rationale in SEED_EDGES:
        if (src, tgt, rel) not in existing_edge_triples and edge_id not in existing_edge_ids:
            if src in existing_node_ids and tgt in existing_node_ids:
                db.add(
                    EvidenceEdge(
                        edge_id=edge_id,
                        source_node_id=src,
                        target_node_id=tgt,
                        relation_type=rel,
                        weight=float(weight),
                        rationale=rationale,
                    )
                )
                existing_edge_triples.add((src, tgt, rel))
                existing_edge_ids.add(edge_id)
                edges_added += 1

    db.commit()
    return {
        "references_added": refs_added,
        "nodes_added": nodes_added,
        "edges_added": edges_added,
    }


def register_artifact_node(
    db: Session,
    *,
    node_id: str,
    node_type: str,
    title: str,
    summary: str,
    epistemic_status: str = "COMPUTATIONAL_VERIFIED",
    confidence: float = 0.9,
    uncertainty: Optional[float] = None,
    source_uri: str = "",
    citation_key: str = "",
    license_name: str = "MIT License",
    artifact_ref_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    links: Optional[Sequence[Dict[str, Any]]] = None,
    commit: bool = True,
) -> EvidenceNode:
    """Reusable helper allowing other modules (data_infra, math_engine) to register artifacts in ELSIG.

    Each item in ``links`` may specify:
        {"target_node_id": str, "relation_type": str, "weight": float (optional), "rationale": str (optional)}
    """
    if node_type not in VALID_NODE_TYPES:
        raise ValueError(f"Invalid node_type: {node_type!r}. Expected one of {VALID_NODE_TYPES}.")
    if epistemic_status not in VALID_EPISTEMIC_STATUSES:
        raise ValueError(
            f"Invalid epistemic_status: {epistemic_status!r}. Expected one of {VALID_EPISTEMIC_STATUSES}."
        )
    conf = max(0.0, min(1.0, float(confidence)))
    unc = round(1.0 - conf, 4) if uncertainty is None else max(0.0, min(1.0, float(uncertainty)))

    existing = db.get(EvidenceNode, node_id)
    if existing is None:
        node = EvidenceNode(
            node_id=node_id,
            node_type=node_type,
            title=title[:320],
            summary=summary,
            epistemic_status=epistemic_status,
            confidence=conf,
            uncertainty=unc,
            source_uri=source_uri[:512],
            citation_key=citation_key[:128],
            license=license_name[:128],
            artifact_ref_id=artifact_ref_id,
            metadata_json=dict(metadata or {}),
        )
        db.add(node)
        db.flush()
    else:
        node = existing

    if links:
        for idx, link in enumerate(links):
            target_id = link.get("target_node_id")
            rel = link.get("relation_type", "DERIVED_FROM")
            if not target_id or target_id == node_id or rel not in VALID_RELATION_TYPES:
                continue
            if db.get(EvidenceNode, target_id) is None:
                continue
            dup = db.execute(
                select(EvidenceEdge).where(
                    EvidenceEdge.source_node_id == node_id,
                    EvidenceEdge.target_node_id == target_id,
                    EvidenceEdge.relation_type == rel,
                )
            ).scalar_one_or_none()
            if dup is not None:
                continue
            edge_id = f"edge_{node_id[:36]}_{rel[:8].lower()}_{idx}"[:96]
            if db.get(EvidenceEdge, edge_id) is not None:
                edge_id = f"edge_{abs(hash((node_id, target_id, rel))) % 10**12}"
            db.add(
                EvidenceEdge(
                    edge_id=edge_id,
                    source_node_id=node_id,
                    target_node_id=target_id,
                    relation_type=rel,
                    weight=max(0.0, min(1.0, float(link.get("weight", 0.85)))),
                    rationale=str(link.get("rationale", "")),
                )
            )

    if commit:
        db.commit()
        db.refresh(node)
    else:
        db.flush()
    return node
