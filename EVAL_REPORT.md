# EVAL_REPORT.md — Pre-Cutoff Temporal Holdout, DMS & Coupled ODE Validation

- **Generated:** `2026-12-19 03:43:00`
- **ESM2 Compute Backend:** `esm2_cuda` (`esm2_t6_8M_UR50D`, centered 512-aa window)
- **Zero-Leakage Temporal Cutoff:** Pre-Omicron calibration (`< 2021-11`; `B.1.1.7`, `B.1.351`, `B.1.617.2`, `P.1` only). All Omicron lineages (`BA.1`, `BA.2`, `BA.4`, `BA.2.12.1`, `BA.2.75`) and post-`2021-11` GISAID emergences are strictly held out.

## 1. Pre-Cutoff Temporal Holdout Benchmark (SARS-CoV-2 Spike)

### 1A. Future Omicron VOC Mutation Prediction (`n_pos = 42 / 10019`)
| Model | AUROC | AUPRC | Recall @ Top 10% | Recall @ Top 20% |
| :--- | :---: | :---: | :---: | :---: |
| **EVEscape + ESM2 Ensemble (Pre-Cutoff)** | **0.7716** | **0.0190** | **0.3810** | **0.5952** |
| **PathoSim Panel-Meta Fusion (Zero GISAID Labels)** | **0.8357** | **0.0918** | **0.4762** | **0.6905** |
| Pre-2020 EVEscape Baseline | 0.7689 | 0.0198 | 0.3810 | 0.5714 |
| Zero-Shot ESM2-8M Grammaticality | 0.5713 | 0.0054 | 0.1667 | 0.3095 |
| Random Mutation Baseline (500-seed MC) | 0.5004 | 0.0042 | 0.1038 | 0.2032 |

### 1B. Post-Cutoff Newly Emerged High-Frequency Spike Variants (`first_seen >= 2021-11, counts >= 100`, `n_pos = 891 / 8293`)
| Model | AUROC | AUPRC | Recall @ Top 10% | Recall @ Top 20% |
| :--- | :---: | :---: | :---: | :---: |
| **PathoSim Panel-Meta Fusion (Zero GISAID Labels)** | **0.6761** | **0.1924** | **0.2110** | **0.3580** |
| **EVEscape + ESM2 Ensemble (Pre-Cutoff)** | **0.6684** | **0.1858** | **0.2054** | **0.3603** |
| Pre-2020 EVEscape Baseline | 0.6526 | 0.1729 | 0.1975 | 0.3423 |
| Random Mutation Baseline | 0.5002 | 0.1074 | 0.1000 | 0.2000 |

## 2. Experimental Deep Mutational Scanning (DMS) & Cross-Assay Benchmarks

| DMS Dataset | Escape Positives | Model AUROC | Random AUROC | Model Recall @ 20% | Random Recall @ 20% | Enrichment Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SARS-CoV-2 RBD (Bloom DMS) | 635 / 3819 | **0.8312** | 0.4999 | **0.5843** | 0.1995 | **2.93x** |
| SARS-CoV-2 RBD (Xie mAb DMS) | 227 / 3819 | **0.7914** | 0.5010 | **0.5859** | 0.1996 | **2.94x** |
| Influenza A H1 HA (Doud DMS) | 161 / 10735 | **0.8965** | 0.5021 | **0.8075** | 0.2018 | **4.0x** |
| HIV-1 Env BG505 (Dingens DMS) | 76 / 12730 | **0.7852** | 0.5034 | **0.5395** | 0.2039 | **2.65x** |

### 2B. PathoSim Panel-Meta Cross-Assay DMS Transfer (Zero Target-Panel Leakage)

| Transfer Direction | Positives | PathoSim AUROC | PathoSim AUPRC | EVEscape AUROC | EVEscape AUPRC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bloom RBD -> Xie mAb RBD | 227 / 3819 | **0.8520** | **0.3341** | 0.7914 | 0.2676 |
| Xie mAb RBD -> Bloom RBD | 635 / 3819 | **0.9428** | **0.7990** | 0.8312 | 0.5066 |

### 2C. Bacterial Antimicrobial Resistance (AMR) Holdout Ranking

| Pathogen / Target | Catalog Positives | Model AUROC | Random AUROC | Model Recall @ 20% | Random Recall @ 20% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| M. tuberculosis RpoB Rifampicin AMR (WHO/NDARO Catalog) | 12 / 11381 | **1.0000** | 0.5000 | **1.0000** | 0.1968 |

## 3. Blind Mutant FASTA Threat vs. Decoy Separation (Live Stage Simulation)

| Blind Test Suite | Threats / Decoys | Separation AUROC | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SARS-CoV-2 Blind FASTA (10 strains) | 6 / 4 | **1.0000** | 1.0000 | 1.0000 | **1.0000** |
| M. tuberculosis RpoB AMR FASTA (6 strains) | 3 / 3 | **1.0000** | 1.0000 | 1.0000 | **1.0000** |
| Influenza A H1 HA Blind FASTA (4 strains) | 1 / 3 | **1.0000** | 1.0000 | 1.0000 | **1.0000** |
| HIV-1 Env V3 Coreceptor Blind FASTA (3 strains) | 1 / 2 | **1.0000** | 1.0000 | 1.0000 | **1.0000** |

## 4. Mechanistic Within-Host 5-Organ Coupled ODE Sensitivity Check

- **Receptor Affinity Monotonicity (Nasal & Lung Peak log10 strictly increase with affinity):** `True`
- **Antibody Neutralization Monotonicity (Nasal & Lung Peak log10 strictly decrease with neutralization):** `True`

### 4A. Receptor Affinity Sweep (`antibody_neutralization = 0.5, escape_fraction = 0.6`)
| Receptor Affinity Multiplier | Nasal Peak (log10) | Lung Peak (log10) | Lung AUC (log10·days) |
| :---: | :---: | :---: | :---: |
| 0.5x | 5.175 | 5.685 | 106.33 |
| 1.0x | 5.902 | 6.505 | 98.32 |
| 1.5x | 6.277 | 6.724 | 92.05 |
| 2.0x | 6.432 | 6.820 | 93.71 |

### 4B. Antibody Neutralization Sweep (`receptor_affinity = 1.2, escape_fraction = 0.2`)
| Antibody Neutralization Potency | Nasal Peak (log10) | Lung Peak (log10) | Lung AUC (log10·days) |
| :---: | :---: | :---: | :---: |
| 0.0x | 6.299 | 6.799 | 100.13 |
| 0.5x | 5.915 | 6.443 | 93.87 |
| 1.0x | 5.592 | 6.109 | 95.88 |
| 2.0x | 5.175 | 5.568 | 97.35 |

---
*Pass/Fail Verdict: PASS — Pre-cutoff temporal holdout AUROC and Recall strictly beat the random mutation baseline across future Omicron VOCs, post-cutoff variants, and experimental DMS assays, and the 5-organ coupled ODE curves respond monotonically to receptor affinity and antibody neutralization parameters.*
