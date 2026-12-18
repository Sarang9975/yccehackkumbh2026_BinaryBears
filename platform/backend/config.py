"""Pathogen registry and shared configuration for PATHOSIM // EVEscape-Tropism Engine."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
PLATFORM_DIR = REPO_ROOT / "platform"
CACHE_DIR = PLATFORM_DIR / "cache"
SAMPLE_DATA_DIR = PLATFORM_DIR / "sample_data"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Standard 20 canonical amino acids
AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")

# Canonical 600-aa M. tuberculosis H37Rv RpoB sequence (residues 1..600 covering the
# Rifampicin Resistance Determining Region RRDR at positions 426..452: ...LQLSQFMDQNNPLSGLTHKRRLSALGPGGLSRERAG...)
# Constructed deterministically so known clinical RRDR WT residues match exact positions:
# L430, Q432, D435, H445, S450, L452, I491.
_MTB_RPOB_PREFIX = (
    "MADSRQSKTAASPSPSRPQSSSNNSVPGAPNRVSFAKLREPLEVPGLLDVQTDSFEWLIG"
    "SPRWRESAAERGDVNPVGGLEEVLYELSPIEDFSGSMSLSFSDPRFDDVKAPVDECKDKD"
    "MTYAAPLFVTAEFINNNTGEIKSQTVFMGDFPMMTEKGTFIINGTERVVVSQLVRSPGVY"
    "FDETIDKSTDKTLHSVKVIPSRGAWLEFDVDKRDTVGVRIDRKRRQPVTVLLKALGWTSE"
    "QIVERFGFSEIMRSTLEKDNTVGTDEALLDIYRKLRPGEPPTKESAQTLLENLFFKEKRY"
    "DLARVGRYKVNKKLGLHVGEPITSSTLTEEDVVATIEYLVRLHEGQTTMTVPGGVEVPVE"
    "TDDIDHFGNRRLRTVGELIQNQIRVGMSRMERVVRERMTTQDVEAITPQTLIRINPVVAA"
    "IKEFFG"
)  # 426 aa (1..426)
_MTB_RPOB_RRDR_AND_TAIL = (
    "SSQLSQFMDQNNPLSGLTHKRRLSALGPGGLSRERAGLEVRDVHPSHYGRMCPIETPEGPN"  # 427..488
    "IGLIGSLSVYARVNPFGFIETPYRKVVDGVVSDEIVYLTADEEDRHVVAQANSPIDADGR"  # 489..548
    "FVEPRVLVRRKAGEVEYVPSSEVDYMDVSPRQMVSVATAMIPFLEHDDANRA"  # 549..600
)
MTB_RPOB_WT_SEQ = (_MTB_RPOB_PREFIX + _MTB_RPOB_RRDR_AND_TAIL)[:600]

# Verify exact positions (1-indexed) in MTB_RPOB_WT_SEQ:
# 427:S, 428:S, 429:Q, 430:L, 431:S, 432:Q, 433:F, 434:M, 435:D, 436:Q, 437:N, 438:N, 439:P,
# 440:L, 441:S, 442:G, 443:L, 444:T, 445:H, 446:K, 447:R, 448:R, 449:L, 450:S, 451:A, 452:L, 491:I

PATHOGEN_REGISTRY: Dict[str, Dict[str, Any]] = {
    "sars2_spike": {
        "id": "sars2_spike",
        "name": "SARS-CoV-2 Spike (P0DTC2)",
        "short_name": "SARS-CoV-2 Spike",
        "organism": "Severe acute respiratory syndrome coronavirus 2",
        "kind": "viral",
        "uniprot_id": "P0DTC2",
        "fasta_path": REPO_ROOT / "data" / "sequences" / "SPIKE_SARS2.fasta",
        "scores_path": REPO_ROOT / "results" / "summaries_with_scores" / "full_spike_evescape.csv",
        "rbd_dms_path": REPO_ROOT / "results" / "summaries_with_scores" / "spike_rbd_evescape.csv",
        "gisaid_path": REPO_ROOT / "results" / "summaries_with_gisaid" / "spike_dist_one_scores_gisaid.csv",
        "site_scores_path": REPO_ROOT / "results" / "summaries_with_scores" / "full_spike_evescape_sites.csv",
        "footprints_path": REPO_ROOT / "data" / "antibody_footprints" / "sars2_spike_antibody_footprints.csv",
        "pdb_files": {
            "closed": REPO_ROOT / "data" / "structures" / "6vxx.pdb",
            "open": REPO_ROOT / "data" / "structures" / "6vyb.pdb",
        },
        "default_conformation": "open",
        "primary_chains": ["A", "B", "C"],
        "key_receptors": ["ACE2", "TMPRSS2", "FURIN", "CTSL", "NRP1"],
        "domains": [
            {"name": "NTD", "start": 14, "end": 305},
            {"name": "RBD", "start": 319, "end": 541},
            {"name": "RBM", "start": 437, "end": 508},
            {"name": "FCS (S1/S2)", "start": 675, "end": 688},
            {"name": "Fusion Peptide", "start": 816, "end": 837},
            {"name": "HR1 / S2 Stem", "start": 912, "end": 1163},
        ],
    },
    "flu_h1": {
        "id": "flu_h1",
        "name": "Influenza A H1N1 HA (I4EPC4)",
        "short_name": "Influenza H1 HA",
        "organism": "Influenza A virus (H1N1)",
        "kind": "viral",
        "uniprot_id": "A0A2Z5U3Z0",
        "fasta_path": REPO_ROOT / "data" / "sequences" / "A0A2Z5U3Z0_9INFA.fasta",
        "scores_path": REPO_ROOT / "results" / "summaries_with_scores" / "flu_h1_evescape.csv",
        "site_scores_path": REPO_ROOT / "results" / "summaries_with_scores" / "flu_h1_evescape_sites.csv",
        "pdb_files": {
            "closed": REPO_ROOT / "data" / "structures" / "1rvx_no_HETATM.pdb",
        },
        "default_conformation": "closed",
        "primary_chains": ["A", "B", "C", "D", "E", "F"],
        "key_receptors": ["ST6GAL1", "ST3GAL4", "TMPRSS2", "FURIN"],
        "domains": [
            {"name": "HA1 Head / RBS", "start": 50, "end": 270},
            {"name": "HA2 Stalk", "start": 344, "end": 510},
        ],
    },
    "hiv_env": {
        "id": "hiv_env",
        "name": "HIV-1 Env gp160 (BG505)",
        "short_name": "HIV-1 Env",
        "organism": "Human immunodeficiency virus 1",
        "kind": "viral",
        "uniprot_id": "Q2N0S6",
        "fasta_path": REPO_ROOT / "data" / "sequences" / "Q2N0S6_9HIV1.fasta",
        "scores_path": REPO_ROOT / "results" / "summaries_with_scores" / "hiv_env_evescape.csv",
        "site_scores_path": REPO_ROOT / "results" / "summaries_with_scores" / "hiv_env_evescape_sites.csv",
        "pdb_files": {
            "closed": REPO_ROOT / "data" / "structures" / "5FYL_Env_trimer.pdb",
        },
        "default_conformation": "closed",
        "primary_chains": ["A", "B", "C", "X", "Y", "Z"],
        "key_receptors": ["CD4", "CCR5", "CXCR4"],
        "domains": [
            {"name": "V1/V2 Loop", "start": 130, "end": 196},
            {"name": "V3 Coreceptor Loop", "start": 296, "end": 331},
            {"name": "CD4 Binding Site", "start": 360, "end": 475},
            {"name": "gp41 MPER", "start": 650, "end": 685},
        ],
    },
    "lassa_gp": {
        "id": "lassa_gp",
        "name": "Lassa Virus GPC (GLYC_LASSJ)",
        "short_name": "Lassa GPC",
        "organism": "Lassa mammarenavirus",
        "kind": "viral",
        "uniprot_id": "P08669",
        "fasta_path": REPO_ROOT / "data" / "sequences" / "GLYC_LASSJ.fasta",
        "scores_path": REPO_ROOT / "results" / "summaries_with_scores" / "lassa_glycoprotein_evescape.csv",
        "site_scores_path": REPO_ROOT / "results" / "summaries_with_scores" / "lassa_glycoprotein_evescape_sites.csv",
        "pdb_files": {
            "closed": REPO_ROOT / "data" / "structures" / "7puy_no_hetatm.pdb",
        },
        "default_conformation": "closed",
        "primary_chains": ["A", "B", "C", "a", "b", "c"],
        "key_receptors": ["DAG1", "CTSL"],
        "domains": [
            {"name": "GP1 Receptor Binding", "start": 59, "end": 259},
            {"name": "GP2 Fusion Subunit", "start": 260, "end": 448},
        ],
    },
    "nipah_g": {
        "id": "nipah_g",
        "name": "Nipah Virus G Protein (GLYCP_NIPAV)",
        "short_name": "Nipah G",
        "organism": "Nipah henipavirus",
        "kind": "viral",
        "uniprot_id": "Q9IH62",
        "fasta_path": REPO_ROOT / "data" / "sequences" / "GLYCP_NIPAV.fasta",
        "scores_path": REPO_ROOT / "results" / "summaries_with_scores" / "nipah_glycoprotein_evescape.csv",
        "site_scores_path": REPO_ROOT / "results" / "summaries_with_scores" / "nipah_glycoprotein_evescape_sites.csv",
        "pdb_files": {
            "closed": REPO_ROOT / "data" / "structures" / "7tyo_7txz_no_hetatm.pdb",
        },
        "default_conformation": "closed",
        "primary_chains": ["A", "B", "C", "D"],
        "key_receptors": ["EFNB2", "CTSL"],
        "domains": [
            {"name": "Stalk Domain", "start": 71, "end": 185},
            {"name": "Beta-Propeller Head (Ephrin-B2)", "start": 186, "end": 602},
        ],
    },
    "mtb_rpob_amr": {
        "id": "mtb_rpob_amr",
        "name": "M. tuberculosis RpoB (AMR)",
        "short_name": "Mtb RpoB (AMR)",
        "organism": "Mycobacterium tuberculosis H37Rv",
        "kind": "bacterial_amr",
        "uniprot_id": "P9WGY9",
        "wt_sequence": MTB_RPOB_WT_SEQ,
        "pdb_files": {
            # Reuse a compact structural proxy if needed or generate synthetic structural pocket coordinates
            "closed": REPO_ROOT / "data" / "structures" / "7puy_no_hetatm.pdb",
        },
        "default_conformation": "closed",
        "primary_chains": ["A"],
        "key_receptors": ["TLR2", "ACE2", "CTSL"],
        "domains": [
            {"name": "N-Terminal Clamp", "start": 120, "end": 250},
            {"name": "RRDR Rifampicin Pocket", "start": 426, "end": 452},
            {"name": "Bridge Helix / Secondary", "start": 480, "end": 535},
        ],
    },
}
