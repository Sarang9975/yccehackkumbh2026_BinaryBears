"""Biopython-powered FASTA format validator, metadata extractor, and descriptive sequence analyzer.

CRITICAL SCOPE BOUNDARY:
Strictly limited to biological sequence data handling, format validation, metadata extraction,
descriptive sequence analytics (length distributions, residue/nucleotide composition, GC%,
canonical ProtParam physicochemical properties, Shannon entropy, SHA-256 deduplication),
and Plotly descriptive visualizations. No predictive hazard or biological enhancement logic.
"""
from __future__ import annotations

import hashlib
import math
import re
import statistics
from collections import Counter
from io import StringIO
from typing import Any, Dict, List, Optional, Tuple

from Bio import SeqIO
from Bio.SeqUtils import gc_fraction
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# Standard IUPAC biological sequence alphabets
CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AA = frozenset("BZJUOX*")
VALID_PROTEIN = CANONICAL_AA | AMBIGUOUS_AA

CANONICAL_DNA = frozenset("ACGT")
CANONICAL_RNA = frozenset("ACGU")
AMBIGUOUS_NT = frozenset("RYWSKMBDHVN")
VALID_DNA = CANONICAL_DNA | AMBIGUOUS_NT
VALID_RNA = CANONICAL_RNA | AMBIGUOUS_NT

# Symbols that never occur in IUPAC nucleotide alphabets and uniquely signal protein sequences
PROTEIN_EXCLUSIVE = frozenset("EFILPQZJOX*")
ALL_VALID_BIO_CHARS = VALID_PROTEIN | VALID_DNA | VALID_RNA
VALID_ALPHABET_HINTS = frozenset({"auto", "protein", "dna", "rna"})

# Ordered canonical symbols for consistent composition bar charts
AA_DISPLAY_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
DNA_DISPLAY_ORDER = list("ACGTN")
RNA_DISPLAY_ORDER = list("ACGUN")

# Precompiled regexes for FASTA header metadata extraction
_UNIPROT_PREFIX_RE = re.compile(r"^(sp|tr)\|([^|\s]+)\|([^\s|]+)$")
_UNIPROT_KV_SPLIT_RE = re.compile(r"(?:^|\s)(OS|OX|GN|PE|SV)=")
_NCBI_DB_MAP = {
    "ref": "RefSeq",
    "gb": "GenBank",
    "emb": "EMBL",
    "dbj": "DDBJ",
    "pir": "PIR",
    "prf": "PRF",
    "pdb": "PDB",
    "lcl": "NCBI-Local",
    "tpg": "GenBank-TPA",
    "tpe": "EMBL-TPA",
    "tpd": "DDBJ-TPA",
}
_REFSEQ_ACC_RE = re.compile(r"^(?:NC|NM|NR|NP|XM|XR|XP|WP|YP|AP|AC|NZ)_\d+(?:\.\d+)?$")
_GENBANK_ACC_RE = re.compile(r"^(?:[A-Z]{1,2}\d{5,8}|[A-Z]{3}\d{5,7})(?:\.\d+)?$")
_BRACKET_KV_RE = re.compile(r"\[([A-Za-z0-9_.-]+)=([^\]]+)\]")
_BRACKET_ORG_RE = re.compile(r"\[([^=\]]+)\]\s*$")
_GENERIC_KV_RE = re.compile(r"(?:^|[\s|;])([A-Za-z][A-Za-z0-9_.-]{0,31})=([^\s|;]+)")


def _shannon_entropy(seq: str) -> float:
    """Compute Shannon sequence entropy in bits: H = -sum(p_i * log2(p_i))."""
    n = len(seq)
    if n == 0:
        return 0.0
    counts = Counter(seq)
    entropy = 0.0
    for count in counts.values():
        p = count / n
        if p > 0.0:
            entropy -= p * math.log2(p)
    return round(entropy, 4)


def compute_content_sha256(record_pairs: List[Tuple[str, str]]) -> str:
    """Deterministic SHA-256 over canonicalized sorted (record_id, clean_sequence) pairs."""
    sorted_pairs = sorted(record_pairs, key=lambda item: (item[0], item[1]))
    payload = "\n".join(f">{rid}\n{seq}" for rid, seq in sorted_pairs).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_fasta_header(raw_header: str) -> Dict[str, Any]:
    """Extract structured metadata from UniProt, TrEMBL, NCBI/GenBank, or custom FASTA headers.

    Returns:
        {
            "record_id": str,
            "accession": str,
            "database": str,
            "description": str,
            "organism": Optional[str],
            "gene_name": Optional[str],
            "metadata_kv": Dict[str, str],
        }
    """
    cleaned = raw_header.strip()
    if cleaned.startswith(">"):
        cleaned = cleaned[1:].strip()

    parts = cleaned.split(None, 1)
    record_id = parts[0] if parts else ""
    rest = parts[1].strip() if len(parts) > 1 else ""

    accession = record_id
    database = "Custom"
    description = rest
    organism: Optional[str] = None
    gene_name: Optional[str] = None
    metadata_kv: Dict[str, str] = {}

    # 1. UniProt SwissProt (sp|) and TrEMBL (tr|) headers
    uniprot_match = _UNIPROT_PREFIX_RE.match(record_id)
    if uniprot_match:
        prefix, acc, entry_name = uniprot_match.groups()
        database = "SwissProt" if prefix == "sp" else "TrEMBL"
        accession = acc
        metadata_kv["entry_name"] = entry_name

        # Split UniProt description and OS=/OX=/GN=/PE=/SV= tags cleanly
        tokens = _UNIPROT_KV_SPLIT_RE.split(rest)
        if tokens:
            description = tokens[0].strip()
            for i in range(1, len(tokens) - 1, 2):
                k = tokens[i].strip()
                v = tokens[i + 1].strip()
                if v:
                    metadata_kv[k] = v
            organism = metadata_kv.get("OS")
            gene_name = metadata_kv.get("GN")

        return {
            "record_id": record_id,
            "accession": accession,
            "database": database,
            "description": description or record_id,
            "organism": organism,
            "gene_name": gene_name,
            "metadata_kv": metadata_kv,
        }

    # 2. Pipe-delimited NCBI / GenBank / RefSeq / PDB / custom headers
    if "|" in record_id:
        pipe_tokens = [tok for tok in record_id.split("|") if tok != ""]
        # Check for gi|<num>|<db>|<acc> or <db>|<acc>
        idx = 0
        if len(pipe_tokens) >= 2 and pipe_tokens[0].lower() == "gi":
            metadata_kv["gi"] = pipe_tokens[1]
            idx = 2

        if idx < len(pipe_tokens) and pipe_tokens[idx].lower() in _NCBI_DB_MAP:
            db_code = pipe_tokens[idx].lower()
            database = _NCBI_DB_MAP[db_code]
            if idx + 1 < len(pipe_tokens):
                accession = pipe_tokens[idx + 1]
            if db_code == "pdb" and idx + 2 < len(pipe_tokens):
                metadata_kv["chain"] = pipe_tokens[idx + 2]
        else:
            # Custom pipe-delimited header possibly carrying key=value tokens
            first_plain = None
            for tok in pipe_tokens:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    k_clean, v_clean = k.strip(), v.strip()
                    if k_clean and v_clean:
                        metadata_kv[k_clean] = v_clean
                elif first_plain is None:
                    first_plain = tok
            if first_plain:
                accession = first_plain
    else:
        # Bare RefSeq or GenBank accession check
        if _REFSEQ_ACC_RE.match(record_id):
            database = "RefSeq"
            accession = record_id
        elif _GENBANK_ACC_RE.match(record_id):
            database = "GenBank"
            accession = record_id

    # 3. Extract NCBI bracketed key=value annotations ([gene=S], [organism=...], [protein=...])
    working_desc = rest
    bracket_kvs = _BRACKET_KV_RE.findall(working_desc)
    if bracket_kvs:
        for k, v in bracket_kvs:
            metadata_kv[k.strip()] = v.strip()
        working_desc = _BRACKET_KV_RE.sub("", working_desc).strip()

    # 4. Extract trailing NCBI organism bracket: `... [Organism Name]`
    org_match = _BRACKET_ORG_RE.search(working_desc)
    if org_match:
        organism = org_match.group(1).strip()
        working_desc = working_desc[: org_match.start()].strip()
        metadata_kv.setdefault("organism", organism)

    # 5. Extract UniProt-style or custom space-separated key=value tags in description
    if _UNIPROT_KV_SPLIT_RE.search(working_desc):
        tokens = _UNIPROT_KV_SPLIT_RE.split(working_desc)
        working_desc = tokens[0].strip()
        for i in range(1, len(tokens) - 1, 2):
            k = tokens[i].strip()
            v = tokens[i + 1].strip()
            if v:
                metadata_kv[k] = v
    else:
        generic_kvs = _GENERIC_KV_RE.findall(working_desc)
        if generic_kvs:
            for k, v in generic_kvs:
                metadata_kv.setdefault(k, v)
            working_desc = _GENERIC_KV_RE.sub(" ", working_desc)
            working_desc = re.sub(r"\s+", " ", working_desc).strip()

    # Resolve organism and gene_name from normalized keys if not yet populated
    lower_kv = {k.lower(): v for k, v in metadata_kv.items()}
    if not organism:
        organism = lower_kv.get("os") or lower_kv.get("organism") or lower_kv.get("org")
    if not gene_name:
        gene_name = lower_kv.get("gn") or lower_kv.get("gene") or lower_kv.get("gene_name")

    if not working_desc and "protein" in lower_kv:
        working_desc = lower_kv["protein"]

    description = working_desc or rest or record_id

    return {
        "record_id": record_id,
        "accession": accession,
        "database": database,
        "description": description,
        "organism": organism,
        "gene_name": gene_name,
        "metadata_kv": metadata_kv,
    }


def _detect_record_alphabet(
    seq: str,
    record_id: str,
    alphabet_hint: str,
) -> Tuple[Optional[str], List[str], List[str]]:
    """Detect biological alphabet for a cleaned uppercase sequence and validate characters."""
    errors: List[str] = []
    warnings: List[str] = []
    chars = set(seq)

    if alphabet_hint == "dna":
        invalid = sorted(chars - VALID_DNA)
        if invalid:
            errors.append(
                f"Record '{record_id}': invalid DNA character(s) {invalid} for alphabet_hint='dna'."
            )
            return None, errors, warnings
        return "dna", errors, warnings

    if alphabet_hint == "rna":
        invalid = sorted(chars - VALID_RNA)
        if invalid:
            errors.append(
                f"Record '{record_id}': invalid RNA character(s) {invalid} for alphabet_hint='rna'."
            )
            return None, errors, warnings
        return "rna", errors, warnings

    if alphabet_hint == "protein":
        invalid = sorted(chars - VALID_PROTEIN)
        if invalid:
            errors.append(
                f"Record '{record_id}': invalid protein character(s) {invalid} for alphabet_hint='protein'."
            )
            return None, errors, warnings
        return "protein", errors, warnings

    # Auto-detection mode
    illegal = sorted(chars - ALL_VALID_BIO_CHARS)
    if illegal:
        errors.append(
            f"Record '{record_id}': illegal non-IUPAC symbol(s) {illegal} in sequence."
        )
        return None, errors, warnings

    # Any protein-exclusive letter immediately identifies a protein sequence
    if chars & PROTEIN_EXCLUSIVE:
        invalid_prot = sorted(chars - VALID_PROTEIN)
        if invalid_prot:
            errors.append(
                f"Record '{record_id}': ambiguous symbol mix {invalid_prot} invalid for protein."
            )
            return None, errors, warnings
        return "protein", errors, warnings

    n = len(seq)
    counts = Counter(seq)
    has_t = "T" in chars
    has_u = "U" in chars
    acgt_n = sum(counts[c] for c in "ACGTN")
    acgu_n = sum(counts[c] for c in "ACGUN")
    acgt_only = sum(counts[c] for c in "ACGT")
    acgu_only = sum(counts[c] for c in "ACGU")

    if has_u and not has_t:
        if chars <= VALID_RNA and (acgu_n / n >= 0.80 or acgu_only / n >= 0.50 or chars <= (CANONICAL_RNA | {"N"})):
            return "rna", errors, warnings
        return "protein", errors, warnings

    if has_t and not has_u:
        if chars <= VALID_DNA and (acgt_n / n >= 0.80 or acgt_only / n >= 0.50 or chars <= (CANONICAL_DNA | {"N"})):
            return "dna", errors, warnings
        return "protein", errors, warnings

    if not has_t and not has_u:
        if chars <= {"A", "C", "G", "N"} or (chars <= VALID_DNA and acgt_n / n >= 0.85):
            return "dna", errors, warnings
        return "protein", errors, warnings

    # Both T and U are present without protein-exclusive residues
    if (acgt_n + counts["U"]) / n >= 0.85:
        warnings.append(
            f"Record '{record_id}': contains both 'T' and 'U' nucleotide symbols; classified by majority base."
        )
        return ("dna" if counts["T"] >= counts["U"] else "rna"), errors, warnings

    return "protein", errors, warnings


def _prevalidate_fasta_structure(fasta_text: str) -> Tuple[str, List[str], List[str]]:
    """Pre-validate raw FASTA formatting before handing off to Biopython Bio.SeqIO.

    Bio.SeqIO.parse silently skips preamble lines before the first '>' and yields 0 records
    on malformed headers. This pre-check catches structural violations deterministically.
    """
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(fasta_text, str) or not fasta_text.strip():
        return "", ["FASTA input is empty."], warnings

    normalized = fasta_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    seen_header = False
    current_header: Optional[str] = None
    current_seq_len = 0
    internal_ws_warned = False

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        if stripped.startswith(">"):
            if seen_header and current_seq_len == 0:
                errors.append(
                    f"Empty sequence for FASTA record '{current_header}' before line {line_no}."
                )
            header_body = stripped[1:].strip()
            if not header_body:
                errors.append(f"Malformed FASTA: empty header identifier at line {line_no}.")
                current_header = f"<empty@line{line_no}>"
            else:
                current_header = header_body.split(None, 1)[0]
            seen_header = True
            current_seq_len = 0
        else:
            if not seen_header:
                errors.append(
                    f"Malformed FASTA: expected '>' header on first non-empty line (line {line_no})."
                )
                return normalized, errors, warnings
            if ">" in stripped:
                errors.append(
                    f"Malformed FASTA: unexpected '>' character inside sequence data at line {line_no}."
                )
            if any(ch.isspace() for ch in stripped) and not internal_ws_warned:
                warnings.append(
                    "Whitespace characters detected inside sequence lines and stripped during normalization."
                )
                internal_ws_warned = True
            current_seq_len += len(re.sub(r"\s+", "", stripped))

    if seen_header and current_seq_len == 0:
        errors.append(f"Empty sequence for FASTA record '{current_header}'.")
    elif not seen_header:
        errors.append("Malformed FASTA: no '>' header lines found.")

    return normalized, errors, warnings


def _dark_layout(
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Consistent dark obsidian scientific Plotly theme (#09090B background, #2DD4BF accents)."""
    layout: Dict[str, Any] = {
        "title": {"text": title, "font": {"color": "#F4F4F5", "size": 14}},
        "paper_bgcolor": "#09090B",
        "plot_bgcolor": "#09090B",
        "font": {"family": "Inter, ui-sans-serif, system-ui, sans-serif", "color": "#E4E4E7", "size": 11},
        "margin": {"l": 56, "r": 24, "t": 44, "b": 48},
        "xaxis": {
            "title": xaxis_title,
            "gridcolor": "#27272A",
            "zerolinecolor": "#3F3F46",
            "linecolor": "#3F3F46",
        },
        "yaxis": {
            "title": yaxis_title,
            "gridcolor": "#27272A",
            "zerolinecolor": "#3F3F46",
            "linecolor": "#3F3F46",
        },
        "hoverlabel": {"bgcolor": "#18181B", "bordercolor": "#2DD4BF", "font": {"color": "#F4F4F5"}},
    }
    if extra:
        layout.update(extra)
    return layout


def build_dataset_plotly_figures(
    records: List[Dict[str, Any]],
    summary_metrics: Dict[str, Any],
    detected_alphabet: str,
) -> Dict[str, Dict[str, Any]]:
    """Build Plotly-ready descriptive chart specifications using dark obsidian theme."""
    composition: Dict[str, float] = summary_metrics.get("composition") or {}

    # 1. Composition Bar Chart
    if detected_alphabet == "dna":
        ordered_keys = [k for k in DNA_DISPLAY_ORDER if k in composition]
    elif detected_alphabet == "rna":
        ordered_keys = [k for k in RNA_DISPLAY_ORDER if k in composition]
    else:
        ordered_keys = [k for k in AA_DISPLAY_ORDER if k in composition]
    remaining_keys = sorted(k for k in composition.keys() if k not in ordered_keys)
    comp_labels = ordered_keys + remaining_keys
    comp_pcts = [round(composition[k] * 100.0, 3) for k in comp_labels]

    composition_bar = {
        "data": [
            {
                "type": "bar",
                "x": comp_labels,
                "y": comp_pcts,
                "marker": {
                    "color": "#2DD4BF",
                    "line": {"color": "#0F766E", "width": 1},
                },
                "hovertemplate": "Symbol %{x}: %{y:.2f}%<extra></extra>",
                "name": "Composition (%)",
            }
        ],
        "layout": _dark_layout(
            title=f"Pooled {detected_alphabet.upper()} Residue Composition",
            xaxis_title="Residue / Base Symbol",
            yaxis_title="Frequency (%)",
        ),
    }

    # 2. Sequence Length Distribution Histogram
    lengths = [int(r["length"]) for r in records]
    mean_len = summary_metrics.get("mean_length")
    median_len = summary_metrics.get("median_length")
    hist_shapes: List[Dict[str, Any]] = []
    hist_annotations: List[Dict[str, Any]] = []
    if mean_len is not None and lengths:
        hist_shapes.append(
            {
                "type": "line",
                "x0": mean_len,
                "x1": mean_len,
                "y0": 0,
                "y1": 1,
                "yref": "paper",
                "line": {"color": "#F59E0B", "width": 1.5, "dash": "dash"},
            }
        )
        hist_annotations.append(
            {
                "x": mean_len,
                "y": 1.0,
                "yref": "paper",
                "text": f"Mean: {mean_len:.1f} | Median: {median_len:.1f}",
                "showarrow": False,
                "font": {"color": "#F59E0B", "size": 10},
                "yanchor": "bottom",
            }
        )

    unit_label = "aa" if detected_alphabet == "protein" else "nt"
    length_histogram = {
        "data": [
            {
                "type": "histogram",
                "x": lengths,
                "nbinsx": min(24, max(6, len(set(lengths)))),
                "marker": {
                    "color": "rgba(45, 212, 191, 0.78)",
                    "line": {"color": "#2DD4BF", "width": 1.2},
                },
                "hovertemplate": f"Length: %{{x}} {unit_label}<br>Records: %{{y}}<extra></extra>",
                "name": "Sequence Length",
            }
        ],
        "layout": _dark_layout(
            title="Sequence Length Distribution",
            xaxis_title=f"Sequence Length ({unit_label})",
            yaxis_title="Record Count",
            extra={"shapes": hist_shapes, "annotations": hist_annotations, "bargap": 0.12},
        ),
    }

    # 3. Descriptive Property Scatter (ProtParam pI vs GRAVY for proteins; Length vs GC% for DNA/RNA)
    protein_recs = [
        r for r in records if r.get("alphabet") == "protein" and r.get("isoelectric_point") is not None and r.get("gravy") is not None
    ]
    nt_recs = [
        r for r in records if r.get("alphabet") in ("dna", "rna") and r.get("gc_percent") is not None
    ]

    if protein_recs and (detected_alphabet in ("protein", "mixed") or not nt_recs):
        x_vals = [float(r["isoelectric_point"]) for r in protein_recs]
        y_vals = [float(r["gravy"]) for r in protein_recs]
        c_vals = [
            float(r["instability_index"]) if r.get("instability_index") is not None else 0.0
            for r in protein_recs
        ]
        sizes = [
            max(10.0, min(26.0, 8.0 + math.log10(max(r["length"], 10)) * 5.0))
            for r in protein_recs
        ]
        hover_texts = [
            (
                f"<b>{r['record_id']}</b><br>"
                f"Organism: {r.get('organism') or 'Unspecified'}<br>"
                f"Length: {r['length']} aa | MW: {(r.get('molecular_weight_da') or 0.0) / 1000.0:.2f} kDa<br>"
                f"pI: {r['isoelectric_point']:.2f} | GRAVY: {r['gravy']:.3f}<br>"
                f"Instability: {r.get('instability_index') if r.get('instability_index') is not None else 'N/A'} | "
                f"Entropy: {r['shannon_entropy']:.3f} bits"
            )
            for r in protein_recs
        ]
        property_scatter = {
            "data": [
                {
                    "type": "scatter",
                    "mode": "markers",
                    "x": x_vals,
                    "y": y_vals,
                    "text": hover_texts,
                    "hovertemplate": "%{text}<extra></extra>",
                    "marker": {
                        "size": sizes,
                        "color": c_vals,
                        "colorscale": [
                            [0.0, "#2DD4BF"],
                            [0.5, "#38BDF8"],
                            [1.0, "#F59E0B"],
                        ],
                        "showscale": True,
                        "colorbar": {
                            "title": {"text": "Instability", "font": {"color": "#E4E4E7", "size": 10}},
                            "tickfont": {"color": "#A1A1AA", "size": 10},
                        },
                        "line": {"color": "#09090B", "width": 1.2},
                    },
                    "name": "Protein Physicochemical Profile",
                }
            ],
            "layout": _dark_layout(
                title="Descriptive Protein Profile: Isoelectric Point (pI) vs GRAVY Hydropathy",
                xaxis_title="Isoelectric Point (pI)",
                yaxis_title="GRAVY Hydropathy Index",
            ),
        }
    elif nt_recs:
        x_vals = [int(r["length"]) for r in nt_recs]
        y_vals = [float(r["gc_percent"]) for r in nt_recs]
        c_vals = [float(r["shannon_entropy"]) for r in nt_recs]
        hover_texts = [
            (
                f"<b>{r['record_id']}</b><br>"
                f"Organism: {r.get('organism') or 'Unspecified'}<br>"
                f"Length: {r['length']} nt | GC%: {r['gc_percent']:.2f}%<br>"
                f"Shannon Entropy: {r['shannon_entropy']:.3f} bits"
            )
            for r in nt_recs
        ]
        property_scatter = {
            "data": [
                {
                    "type": "scatter",
                    "mode": "markers",
                    "x": x_vals,
                    "y": y_vals,
                    "text": hover_texts,
                    "hovertemplate": "%{text}<extra></extra>",
                    "marker": {
                        "size": 12,
                        "color": c_vals,
                        "colorscale": [
                            [0.0, "#38BDF8"],
                            [0.5, "#2DD4BF"],
                            [1.0, "#F59E0B"],
                        ],
                        "showscale": True,
                        "colorbar": {
                            "title": {"text": "Entropy (bits)", "font": {"color": "#E4E4E7", "size": 10}},
                            "tickfont": {"color": "#A1A1AA", "size": 10},
                        },
                        "line": {"color": "#09090B", "width": 1.2},
                    },
                    "name": "Nucleotide Profile",
                }
            ],
            "layout": _dark_layout(
                title="Descriptive Nucleotide Profile: Length vs GC Content (%)",
                xaxis_title="Sequence Length (nt)",
                yaxis_title="GC Content (%)",
            ),
        }
    else:
        property_scatter = {
            "data": [],
            "layout": _dark_layout(
                title="Descriptive Sequence Property Scatter",
                xaxis_title="Property X",
                yaxis_title="Property Y",
            ),
        }

    return {
        "composition_bar": composition_bar,
        "length_histogram": length_histogram,
        "property_scatter": property_scatter,
    }


def validate_and_analyze_fasta(
    fasta_text: str,
    alphabet_hint: str = "auto",
    include_plotly: bool = True,
) -> Dict[str, Any]:
    """Strictly parse, validate, extract metadata, and compute descriptive stats on FASTA text.

    Uses Biopython `Bio.SeqIO`, `Bio.SeqUtils.gc_fraction`, and
    `Bio.SeqUtils.ProtParam.ProteinAnalysis`.
    """
    hint = (alphabet_hint or "auto").strip().lower()
    errors: List[str] = []
    warnings: List[str] = []

    if hint not in VALID_ALPHABET_HINTS:
        errors.append(
            f"Unsupported alphabet_hint '{alphabet_hint}'. Expected one of: {sorted(VALID_ALPHABET_HINTS)}."
        )
        return _empty_validation_result(fasta_text, errors, warnings, include_plotly=include_plotly)

    normalized, pre_errors, pre_warnings = _prevalidate_fasta_structure(fasta_text)
    errors.extend(pre_errors)
    warnings.extend(pre_warnings)

    if errors:
        return _empty_validation_result(fasta_text, errors, warnings, include_plotly=include_plotly)

    parsed_records: List[Dict[str, Any]] = []
    canonical_pairs: List[Tuple[str, str]] = []
    pooled_counter: Counter[str] = Counter()
    seen_record_ids: Counter[str] = Counter()
    seen_seq_hashes: Counter[str] = Counter()
    record_alphabets: List[str] = []

    for seq_record in SeqIO.parse(StringIO(normalized), "fasta"):
        raw_header = seq_record.description or seq_record.id
        header_meta = parse_fasta_header(raw_header)
        record_id = header_meta["record_id"] or seq_record.id

        raw_seq = re.sub(r"\s+", "", str(seq_record.seq)).upper()
        gap_count = raw_seq.count("-")
        if gap_count > 0:
            warnings.append(
                f"Record '{record_id}': {gap_count} alignment gap character(s) ('-') removed prior to descriptive analysis."
            )
            clean_seq = raw_seq.replace("-", "")
        else:
            clean_seq = raw_seq

        if not clean_seq:
            errors.append(f"Record '{record_id}': sequence contains zero residues after normalization.")
            continue

        detected_rec_alpha, alpha_errors, alpha_warnings = _detect_record_alphabet(
            clean_seq, record_id, hint
        )
        errors.extend(alpha_errors)
        warnings.extend(alpha_warnings)
        if detected_rec_alpha is None:
            continue

        record_alphabets.append(detected_rec_alpha)
        seen_record_ids[record_id] += 1

        seq_sha256 = hashlib.sha256(clean_seq.encode("utf-8")).hexdigest()
        seen_seq_hashes[seq_sha256] += 1
        canonical_pairs.append((record_id, clean_seq))

        seq_len = len(clean_seq)
        counts = Counter(clean_seq)
        pooled_counter.update(counts)
        composition = {sym: round(cnt / seq_len, 6) for sym, cnt in sorted(counts.items())}
        entropy = _shannon_entropy(clean_seq)

        # Alphabet-specific canonical/ambiguous counts & descriptive statistics
        gc_percent: Optional[float] = None
        at_au_ratio: Optional[float] = None
        mw_da: Optional[float] = None
        aromaticity: Optional[float] = None
        instability: Optional[float] = None
        pi: Optional[float] = None
        gravy: Optional[float] = None

        if detected_rec_alpha in ("dna", "rna"):
            canon_set = CANONICAL_DNA if detected_rec_alpha == "dna" else CANONICAL_RNA
            canonical_count = sum(counts[c] for c in canon_set)
            ambiguous_count = seq_len - canonical_count

            if canonical_count > 0:
                gc_val = float(gc_fraction(clean_seq, ambiguous="remove")) * 100.0
                gc_percent = round(gc_val, 4)
                gc_cnt = counts["G"] + counts["C"]
                at_au_cnt = counts["A"] + (counts["T"] if detected_rec_alpha == "dna" else counts["U"])
                if gc_cnt > 0:
                    at_au_ratio = round(at_au_cnt / gc_cnt, 4)
            else:
                warnings.append(
                    f"Record '{record_id}': contains only ambiguous nucleotide symbols; GC% set to null."
                )
        else:
            canonical_count = sum(counts[c] for c in CANONICAL_AA)
            ambiguous_count = seq_len - canonical_count

            if ambiguous_count > 0:
                excluded_syms = sorted(set(clean_seq) - CANONICAL_AA)
                warnings.append(
                    f"Record '{record_id}': {ambiguous_count} ambiguous/non-canonical residue(s) "
                    f"{excluded_syms} excluded from Biopython ProteinAnalysis canonical 20-AA projection."
                )

            canonical_proj = "".join(c for c in clean_seq if c in CANONICAL_AA)
            if canonical_proj:
                pa = ProteinAnalysis(canonical_proj)
                mw_da = round(float(pa.molecular_weight()), 4)
                aromaticity = round(float(pa.aromaticity()), 6)
                pi = round(float(pa.isoelectric_point()), 4)
                gravy = round(float(pa.gravy()), 6)
                if len(canonical_proj) >= 2:
                    instability = round(float(pa.instability_index()), 4)
                else:
                    warnings.append(
                        f"Record '{record_id}': fewer than 2 canonical amino acids; instability index set to null."
                    )
            else:
                warnings.append(
                    f"Record '{record_id}': zero canonical amino acids available for ProteinAnalysis."
                )

        parsed_records.append(
            {
                "record_id": record_id,
                "accession": header_meta["accession"],
                "database": header_meta["database"],
                "description": header_meta["description"],
                "organism": header_meta["organism"],
                "gene_name": header_meta["gene_name"],
                "metadata_kv": header_meta["metadata_kv"],
                "alphabet": detected_rec_alpha,
                "length": seq_len,
                "sequence_sha256": seq_sha256,
                "canonical_count": canonical_count,
                "ambiguous_count": ambiguous_count,
                "shannon_entropy": entropy,
                "gc_percent": gc_percent,
                "at_au_ratio": at_au_ratio,
                "molecular_weight_da": mw_da,
                "aromaticity": aromaticity,
                "instability_index": instability,
                "isoelectric_point": pi,
                "gravy": gravy,
                "composition": composition,
            }
        )

    if errors or not parsed_records:
        if not parsed_records and not errors:
            errors.append("No valid FASTA records could be parsed.")
        return _empty_validation_result(fasta_text, errors, warnings, include_plotly=include_plotly)

    # Duplicate record_id and duplicate sequence checks
    dup_ids = {rid: cnt for rid, cnt in seen_record_ids.items() if cnt > 1}
    for rid, cnt in sorted(dup_ids.items()):
        warnings.append(f"Duplicate record_id '{rid}' detected ({cnt} occurrences).")

    duplicate_sequence_count = len(parsed_records) - len(seen_seq_hashes)
    if duplicate_sequence_count > 0:
        warnings.append(
            f"Detected {duplicate_sequence_count} duplicate identical sequence(s) via SHA-256 deduplication."
        )

    distinct_alphabets = set(record_alphabets)
    if len(distinct_alphabets) == 1:
        detected_alphabet = next(iter(distinct_alphabets))
    else:
        detected_alphabet = "mixed"
        warnings.append(
            f"Mixed biological alphabets detected across records: {sorted(distinct_alphabets)}."
        )

    # Aggregate summary metrics
    lengths = [r["length"] for r in parsed_records]
    total_residues = sum(lengths)
    canonical_total = sum(r["canonical_count"] for r in parsed_records)
    ambiguous_total = sum(r["ambiguous_count"] for r in parsed_records)
    pooled_comp = {
        sym: round(cnt / total_residues, 6)
        for sym, cnt in sorted(pooled_counter.items())
    } if total_residues > 0 else {}

    def _mean_or_none(field: str, ndigits: int = 4) -> Optional[float]:
        vals = [r[field] for r in parsed_records if r[field] is not None]
        if not vals:
            return None
        return round(float(statistics.mean(vals)), ndigits)

    summary_metrics: Dict[str, Any] = {
        "total_residues": total_residues,
        "canonical_residues": canonical_total,
        "ambiguous_residues": ambiguous_total,
        "min_length": min(lengths),
        "max_length": max(lengths),
        "mean_length": round(float(statistics.mean(lengths)), 4),
        "median_length": round(float(statistics.median(lengths)), 4),
        "mean_shannon_entropy": round(
            float(statistics.mean(r["shannon_entropy"] for r in parsed_records)), 4
        ),
        "composition": pooled_comp,
        "mean_gc_percent": _mean_or_none("gc_percent", 4),
        "mean_at_au_ratio": _mean_or_none("at_au_ratio", 4),
        "mean_molecular_weight_da": _mean_or_none("molecular_weight_da", 4),
        "mean_aromaticity": _mean_or_none("aromaticity", 6),
        "mean_instability_index": _mean_or_none("instability_index", 4),
        "mean_isoelectric_point": _mean_or_none("isoelectric_point", 4),
        "mean_gravy": _mean_or_none("gravy", 6),
    }

    content_sha256 = compute_content_sha256(canonical_pairs)

    result: Dict[str, Any] = {
        "valid": True,
        "detected_alphabet": detected_alphabet,
        "record_count": len(parsed_records),
        "duplicate_sequence_count": duplicate_sequence_count,
        "content_sha256": content_sha256,
        "errors": [],
        "warnings": warnings,
        "summary_metrics": summary_metrics,
        "records": parsed_records,
    }
    if include_plotly:
        result["plotly_figures"] = build_dataset_plotly_figures(
            parsed_records, summary_metrics, detected_alphabet
        )
    return result


def _empty_validation_result(
    fasta_text: str,
    errors: List[str],
    warnings: List[str],
    include_plotly: bool = True,
) -> Dict[str, Any]:
    raw_bytes = (fasta_text or "").strip().encode("utf-8")
    summary_metrics: Dict[str, Any] = {
        "total_residues": 0,
        "canonical_residues": 0,
        "ambiguous_residues": 0,
        "min_length": 0,
        "max_length": 0,
        "mean_length": 0.0,
        "median_length": 0.0,
        "mean_shannon_entropy": 0.0,
        "composition": {},
        "mean_gc_percent": None,
        "mean_at_au_ratio": None,
        "mean_molecular_weight_da": None,
        "mean_aromaticity": None,
        "mean_instability_index": None,
        "mean_isoelectric_point": None,
        "mean_gravy": None,
    }
    result: Dict[str, Any] = {
        "valid": False,
        "detected_alphabet": "unknown",
        "record_count": 0,
        "duplicate_sequence_count": 0,
        "content_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "errors": errors,
        "warnings": warnings,
        "summary_metrics": summary_metrics,
        "records": [],
    }
    if include_plotly:
        result["plotly_figures"] = build_dataset_plotly_figures([], summary_metrics, "unknown")
    return result
