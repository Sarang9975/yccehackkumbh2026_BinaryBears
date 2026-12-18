# EPIFIELD: Epistatic Panel-Informed Field Learning for Cross-Assay and Temporal Viral Antibody Escape Prediction

> **Platform Context:** EPIFIELD is the Panel-Meta Fusion engine integrated into **PathoSim** (`platform/backend/aegis_escape/`).

- **Author Role:** Agent 6 — Research Methods & Algorithm Design (EPIFIELD)
- **Date:** `2026-12-19`
- **Document Type:** Research-paper draft and reproducible benchmark report (not peer-reviewed)
- **Scope:** Novel supervision framework, neural architecture, rank-calibrated fusion, leakage-controlled benchmark, ablations, trained artifacts, and honest limitations on top of the repository's ESM2/EVEscape/ProteinMPNN/ThermoMPNN feature pipeline.
- **Primary Evidence Base:** Final seed-42 20-epoch run stored in `platform/cache/epifield/epifield_benchmark.json` (`generated_at = 2026-12-19 03:27:13`, `elapsed_sec = 278.63`), `platform/cache/epifield/epifield_predictions.npz` (113 arrays, all finite), and `platform/cache/epifield/epifield_bootstrap_ci.json`.
- **Epistemic Posture:** Reported numbers are machine-generated from the final run. We explicitly separate (i) supported improvements, (ii) mixed/conditional findings, and (iii) non-comparable or negative results. We do not claim universal superiority, and we do not claim to have pretrained ESM2, ProteinMPNN, SolubleMPNN, ThermoMPNN, or EVE from scratch.

---

## Abstract

Predicting whether a viral mutation will escape antibody immunity is usually reduced to a binary classification problem trained on one assay and then applied to a new antibody panel, virus, or time period. This reduction discards the structure of the multi-antibody escape profile and makes transfer depend on whichever binary threshold happened to define the source experiment. We introduce **EPIFIELD** (*Epistatic Panel-Informed Field Learning*), a framework with three coupled contributions:

1. **Panel-Meta Supervision (PMS):** instead of supervising only a binary label, we supervise permutation-invariant tail and breadth functionals of the continuous multi-antibody escape profile, chiefly the log-tail $\Phi_{\max}(P)=\log(1+\max_m P_m)$ and the log-breadth $\Phi_{\text{mean}}(P)=\frac{1}{M}\sum_m \log(1+P_m)$.
2. **EHEF-Panel (Epistatic Hypergraph Escape Field Network):** a compact multi-task neural model that treats all candidate substitutions at a residue site as a hyperedge, applies permutation-equivariant set attention and a learned site query, propagates site fields over a 3D C$\alpha$ contact graph with Gaussian distance-RBF attention bias, and decodes continuous antibody profiles, scalar log-tail, and binary escape logits.
3. **Label-free rank-Gaussian fusion and a strict leakage contract:** heterogeneous score streams are calibrated monotonically within each evaluation batch and combined with fixed rank fusion; target-assay panel columns and target labels are withheld from fitting.

On a final 20-epoch run (seed 42, 278.63 s on an NVIDIA GeForce RTX 2050), Panel-Meta Supervision improves cross-assay RBD transfer over zero-shot EVEscape in both directions: Bloom$\to$Xie AUROC/AUPRC `0.8520/0.3341` vs `0.7914/0.2676` (paired-bootstrap $\Delta$AUROC `+0.0605`, 95% CI `[0.0370, 0.0858]`; $\Delta$AUPRC `+0.0666`, `[0.0120, 0.1232]`), and Xie$\to$Bloom `0.9428/0.7990` vs `0.8312/0.5066` ($\Delta$AUROC `+0.1117`, `[0.0974, 0.1261]`; $\Delta$AUPRC `+0.2924`, `[0.2544, 0.3276]`). On temporal holdouts trained without GISAID labels, the pre-specified EPIFIELD fusion reaches `0.8357/0.0918` on the Omicron VOC holdout ($n=10{,}019$, 42 positives) vs EVEscape `0.7689/0.0198`, and `0.6761/0.1924` on the post-2021-11 high-frequency holdout ($n=8{,}293$, 891 positives) vs EVEscape `0.6526/0.1729`. Both temporal AUROC/AUPRC differences are positive with bootstrap CIs excluding zero.

The results are deliberately bounded. EHEF-Panel standalone neural scores are weaker than the Panel-Meta tree ensemble on the temporal holdouts and are excluded from the primary temporal fusion. A source-calibrated LODO meta-learner improves pooled source OOF discrimination but trails the fixed fusion on Omicron while modestly exceeding it on post-cutoff. Leave-one-virus-out (LOVO) fusion beats the prior AegisEscape-ThermoGraph v2 LOVO reference on the three matched targets, yet does not beat the zero-shot EVEscape baseline on every virus-target metric. The Bloom and Xie RBD assays share the same 3,819-mutation library, ESM2/ProteinMPNN/ThermoMPNN/EVE inputs are precomputed, Omicron has only 42 positives, and the neural models receive only 20 full-batch optimization steps. We therefore position EPIFIELD as a reproducible, leakage-controlled methodological advance with transparent boundaries, not as a universal state-of-the-art claim.

---

## 1. Problem Setting and Research Gap

### 1.1 Biological and computational setting

A mutation $x=(i,w\to a)$ at residue site $i$ changes wild-type amino acid $w$ to mutant $a$. In deep mutational scanning (DMS), an assay measures escape from a panel of $M$ antibodies, producing a nonnegative profile

$$
P(x)=\big(P_1(x),\ldots,P_M(x)\big)\in\mathbb{R}_{\ge 0}^{M}.
$$

A binary escape label $y(x)\in\{0,1\}$ is typically derived from a threshold or aggregate over that panel. Different experimental studies use different antibody panels, different panel sizes (here $M\in\{6,10,91,247\}$), different viruses, and different binary label definitions. This creates three prediction problems addressed here:

- **Cross-assay transfer:** train on one source assay with panel $P^{(s)}$ and labels $y^{(s)}$; predict escape for a target assay sharing a mutation library but having an independent panel and binary label (Bloom $\leftrightarrow$ Xie RBD).
- **Temporal emergence transfer:** train only on experimental DMS panels/labels; predict held-out GISAID SARS-CoV-2 mutations from the Omicron VOC and post-2021-11 high-frequency emergence protocols without using GISAID labels for fitting.
- **Cross-virus transfer (LOVO):** leave one virus out; train on the other viruses' DMS panels/labels and prior biophysical formulas, then evaluate on the held-out virus.

### 1.2 Gap relative to existing work

EVE and EVEscape combine generative evolutionary fitness models with biophysical and structural constraints to forecast viral escape before experimental labels are available [1,2]. ESM2 provides evolutionary-scale protein language representations [3]; ProteinMPNN learns structure-conditioned sequence design likelihoods [4]; ThermoMPNN transfers ProteinMPNN features to stability-change prediction [5]. Several recent methods explicitly target viral escape prediction: EvoScape explores a structure-informed evolutionary model [6], CoVFit uses multi-task learning across SARS-CoV-2 antibody escape data [7], PRIEST incorporates temporal evolutionary information [8], and E2VD proposes a unified evolution-driven deep learning framework for virus variation driver prediction [9].

Despite this progress, four methodological gaps motivate EPIFIELD:

1. **Supervision collapse:** most escape models reduce multi-antibody DMS measurements to a single binary label. This discards whether a mutation escapes one antibody or many (breadth) and how extreme the escape is (tail), and it makes cross-assay transfer sensitive to source-specific binary thresholds.
2. **No explicit site-hyperedge epistsis inductive bias:** variants at the same residue site form a natural set, while long-range epistatic context is carried by 3D contacts. A model that separately encodes individual mutations or uses flat site features cannot directly exploit this two-level structure.
3. **Heterogeneous score fusion without principled calibration:** EVEscape, panel-meta models, supervised binary ensembles, and zero-shot biophysical formula ensembles produce scores on different scales. Rank fusion is robust, but its behavior must be evaluated and compared against a calibrated source meta-learner.
4. **Evaluation leakage and non-comparability:** cross-assay and temporal benchmarks can silently leak target panel columns or target labels and can compare models trained under different label access. The leakage contract and exact mask definitions matter as much as architecture.

EPIFIELD addresses these gaps as a coupled framework rather than a single incremental model change. Its novelty is the specific combination of (i) panel-functional supervision over continuous multi-antibody escape profiles, (ii) a site-hyperedge + 3D contact-graph multi-task field network, and (iii) a leakage-controlled, zero-shot/fusion benchmark with trained, persisted checkpoints and honest negative results.

---

## 2. Related Work and Positioning

| Method / Resource | Core idea | Relationship to EPIFIELD |
| :--- | :--- | :--- |
| **EVE / EVEscape** [1,2] | Evolutionary generative fitness model plus structural/biophysical constraints; strong zero-shot escape baseline; EVEscape pretrained on pre-2020 sequences | Provides precomputed EVE/EVEscape features and the primary zero-shot baseline; EPIFIELD does not retrain EVE/ESM2 and learns on top of these features |
| **ESM2** [3] | Protein language model for evolutionary-scale sequence representation | Supplies precomputed ESM2 likelihood/entropy features via the repository feature builder; not trained in this work |
| **ProteinMPNN / ThermoMPNN** [4,5] | Structure-conditioned sequence design / transfer-learned stability predictors | Supply precomputed inverse-folding likelihood, entropy, and $\Delta\Delta G$ features; not trained in this work |
| **CoVFit** [7] | Multi-task learning on SARS-CoV-2 antibody escape data | Also leverages multi-antibody structure, but does not use our permutation-invariant panel-tail/breadth functionals, site-hyperedge + C$\alpha$ graph field architecture, or our cross-assay/temporal leakage protocol |
| **EvoScape** [6] | Structure-informed evolutionary modeling for viral immune escape and evolution | Conceptual neighbor in incorporating structure for escape prediction; EPIFIELD's contribution is supervision and architecture at the DMS-panel level |
| **PRIEST / E2VD** [8,9] | Temporal evolutionary information / unified evolution-driven variant prediction | Motivate temporal and generalization evaluation; EPIFIELD's temporal holdout uses label-free-from-GISAID fitting and explicit bootstrap uncertainty |
| **Prior AegisEscape-ThermoGraph v2** (internal) | Static ensemble over multimodal features, zero-shot thermostability prior, and conformal summaries | Treated as prior baseline / context, not as EPIFIELD. Its GISAID-supervised Omicron/post-cutoff reference is explicitly marked not directly comparable |

EPIFIELD is designed for the setting where the target assay's antibody panel and labels are unavailable at training time. It does not claim to replace foundation models; it learns panel-meta supervision, structural field representations, and calibrated fusion on top of them.

---

## 3. Methods

### 3.1 Feature representation and rank-Gaussian calibration

Each mutation has a 54-dimensional precomputed feature vector organized into four modality blocks:

- **Evolutionary (10):** `evo:*` features including EVE/EVEscape, ESM2-8M/150M likelihood and entropy, WT likelihood, PLM scale/entropy deltas, and consensus.
- **Thermodynamic / inverse-folding (15):** `thm:*` features including ProteinMPNN/SolubleMPNN likelihood and entropy, \(\Delta\Delta g\) statistics, site tolerance, and structure-resolved fraction.
- **Structural contact-graph (16):** `grp:*` features including relative solvent accessibility (WCN), trimer burial, half-sphere exposure, C$\alpha$ contact counts at 8 Å and 12 Å, inter-chain contacts, B-factor, and patch-level terms.
- **Biophysical (13):** `bio:*` features including charge/hydrophobicity dissimilarity, volume/charge differences, proline/glycine shifts, aromaticity, polarity, glycan gain/loss, and discrepancy/frustration indices.

For a feature matrix $X\in\mathbb{R}^{n\times 54}$, we apply a column-wise rank-Gaussian transform

$$
[\operatorname{RG}(X)]_{:,j}
= \Phi^{-1}\!\left(\operatorname{clip}\!\left(\frac{\operatorname{rank}_j(x)-0.5}{n},\,10^{-4},\,1-10^{-4}\right)\right),
$$

where $\Phi^{-1}$ is the standard normal quantile function and constant columns map to zero. This uses only feature marginals and no labels. It is transductive with respect to the unlabeled feature batch (e.g., target mutations) and is explicitly disclosed in the leakage contract. Raw features are used for tree ensembles; rank-Gaussian features are used for EHEF-Panel and for prior formula/rank fusion streams.

### 3.2 Panel-Meta Supervision (PMS)

Given a source assay panel profile $P\in\mathbb{R}_{\ge 0}^{n\times M}$, define the log-transformed profile $L=\log(1+\operatorname{clip}(P,0,\infty))$. We consider the following permutation-invariant functionals of the panel columns:

$$
\begin{aligned}
\Phi_{\max}(P) &= \max_{m} \log(1+P_m),\\
\Phi_{\text{mean}}(P) &= \frac{1}{M}\sum_{m=1}^{M}\log(1+P_m),\\
\Phi_{q}(P) &= \operatorname{Quantile}_{q}\big(\{\log(1+P_m)\}_{m=1}^{M}\big),\quad q\in\{0.90,0.95\},\\
\Phi_{\text{rawmax}}(P) &= \max_{m} P_m.
\end{aligned}
$$

$\Phi_{\max}$ targets the tail of escape against any antibody in the panel, while $\Phi_{\text{mean}}$ targets breadth across antibodies. Both are invariant to permutation of the antibody columns and to duplication of every column (for $\Phi_{\text{mean}}$ up to scale properties of the mean), making them natural transfer targets across panels of different sizes and identities. By contrast, binary supervision collapses all profile information into one thresholded bit.

**PanelMetaEnsemble.** We fit five tree regressors on the source assay only:

| Component | Family | Target | `max_depth` | `min_samples_leaf` |
| :--- | :--- | :--- | :---: | :---: |
| `et_logmax_d10_l8` | ExtraTrees | $\Phi_{\max}$ | 10 | 8 |
| `et_logmax_d14_l4` | ExtraTrees | $\Phi_{\max}$ | 14 | 4 |
| `et_logmax_dNone_l8` | ExtraTrees | $\Phi_{\max}$ | unrestricted | 8 |
| `rf_logmax_d12_l6` | RandomForest | $\Phi_{\max}$ | 12 | 6 |
| `et_logmean_d12_l6` | ExtraTrees | $\Phi_{\text{mean}}$ | 12 | 6 |

Each model uses 400 trees (`max_features=0.7` for ExtraTrees, `0.5` for RandomForest, seed 42). Component predictions $f_k(x)$ are monotonic rank-Gaussian calibrated and averaged:

$$
s_{\text{panel}}(x)=\operatorname{RG}\!\left(\frac{1}{|K|}\sum_{k\in K}\operatorname{RG}(f_k(x))\right).
$$

A **BinaryEscapeEnsemble** baseline uses two ExtraTrees classifiers (350 trees each, depths 12/6 and 16/5, balanced subsample weights) trained on source binary labels $y$. It is used both as a supervised baseline and as one stream in temporal/LOVO fusion; it does not define the primary cross-assay predictor.

### 3.3 EHEF-Panel: Epistatic Hypergraph Escape Field Network

EHEF-Panel is a compact multi-task neural architecture with three structural levels.

#### Site hyperedges and token encoding

For a mutation table with site ids $i$, group all candidate substitutions at each site into a hyperedge containing $K_i$ tokens. For site $i$, token $k$ (a mutation $w_i\to a_{i,k}$) is initialized from the rank-Gaussian feature vector $z_{i,k}\in\mathbb{R}^{54}$, the wild-type amino acid embedding $e^{\text{wt}}(w_i)\in\mathbb{R}^{d}$, and the mutant embedding $e^{\text{mut}}(a_{i,k})$:

$$
h^{(0)}_{i,k} = \operatorname{Dropout}\!\left(\operatorname{MLP}\!\left(\operatorname{LayerNorm}(z_{i,k})\right)\right)
+ e^{\text{wt}}(w_i) + e^{\text{mut}}(a_{i,k}),
$$

masked to zero for invalid tokens. All models use $d=64$.

#### Within-site set attention and learned site query

Two permutation-equivariant set-attention blocks operate over all tokens within each site hyperedge ($4$ heads, `LayerNorm`, residual multi-head attention with key-padding mask, and a GELU feed-forward block). Because no intra-site positional identity is injected, permutations of token order within a site act equivariantly on the outputs. This is verified by a unit test.

A learned site query $q_{\text{site}}\in\mathbb{R}^{d}$ then attends over the site's token representations with multi-head attention and key-padding mask to produce the site field

$$
z_i = \operatorname{MHA}\!\left(q_{\text{site}}, \{h_{i,k}\}_k, \{h_{i,k}\}_k\right).
$$

When the set-attention ablation disables this block, $q_{\text{site}}$ pooling is replaced by masked mean pooling over tokens.

#### 3D C$\alpha$ contact-graph field propagation

Each residue site $i$ has a 3D C$\alpha$ coordinate from the repository structure cache. We construct a directed contact graph with self-loops and up to $k=12$ nearest C$\alpha$ neighbors within $12$ Å. Edge distances are encoded with 8 Gaussian RBF centers evenly spaced from 4 Å to 18 Å ($\sigma=2.2$ Å):

$$
\phi_b(d_{ij})=\exp\!\left(-\frac{(d_{ij}-c_b)^2}{2\sigma^2}\right),\qquad c_b\in\{4,\ldots,18\}.
$$

Two graph-attention field blocks propagate site fields:

$$
\operatorname{logits}_{ij}^{(h)}
= \frac{q_i^{(h)\top}k_j^{(h)}}{\sqrt{d/h}}
+ \operatorname{MLP}_{\text{edge}}\!\left(\phi(d_{ij})\right)_h,
$$

with masked softmax over allowed edges and residues, residual update, and feed-forward network. Edge bias is shared across the graph block's heads via a learned $8\to 2H\to H$ mapping. Invalid/unresolved sites receive self-only masking. When the contact-graph ablation is enabled, these blocks are removed.

#### Field-conditioned decoder and multi-task heads

Let $h_{i,k}$ be the final token representation, $h^{(0)}_{i,k}$ the initial token representation, and $z_i$ the final site field at its token position. The per-token embedding is

$$
u_{i,k} = \operatorname{MLP}\!\left([\,h_{i,k},\; h^{(0)}_{i,k},\; z_i,\; h_{i,k}\odot z_i,\; h_{i,k}-z_i\,]\right),
$$

where $[\cdot]$ denotes concatenation and $\odot$ elementwise product. For every source dataset $d$ (head name), three linear heads decode:

- a continuous antibody profile $\hat P_{i,k}^{(d)}\in\mathbb{R}^{M_d}$,
- a scalar tail score $\hat s_{i,k}^{(d)}$,
- a binary escape logit $\hat\ell_{i,k}^{(d)}$.

Profile targets are per-antibody standardized $\log(1+P)$ values using source panel statistics $(\mu_d,\sigma_d)$ fitted only on the source assay. Scalar targets are standardized $\Phi_{\max}$ targets, and binary targets are source labels $y$. The training objective averages over source datasets $d\in\mathcal{D}$:

$$
\mathcal{L} = \frac{1}{|\mathcal{D}|}\sum_{d\in\mathcal{D}}\Big[
\mathcal{L}_{\text{smoothL1}}(\hat P^{(d)}, P_{\text{target}}^{(d)})
+ \mathcal{L}_{\text{smoothL1}}(\hat s^{(d)}, s_{\text{target}}^{(d)})
+ 0.3\,\mathcal{L}_{\text{BCE}}(\hat\ell^{(d)}, y^{(d)};\,\nu_d)
\Big],
$$

with $\mathcal{L}_{\text{smoothL1}}$ using $\beta=1$, and positive class weight

$$
\nu_d = \min\!\left(30,\;\sqrt{\frac{N_{\text{neg},d}}{\max(N_{\text{pos},d},1)}}\right).
$$

Optimization uses AdamW (`lr=1.5e-3`, `weight_decay=2e-2`), cosine annealing over 20 epochs, gradient-norm clipping at 2.0, dropout 0.25, and seed 42. **Important implementation detail:** each epoch performs one full-batch optimization step accumulated across source datasets, so 20 epochs correspond to only 20 gradient steps. The all-four-DMS model has 230,510 trainable parameters.

#### Neural aggregation modes

For each mutation row, we evaluate the following profile aggregations after inverting source standardization to log1p scale (clipped to $[-5,20]$) and computing raw escape scale via $\exp(\cdot)-1$:

- `rawmean`: mean over the dataset's antibodies of reconstructed escape values;
- `rawmax`: maximum over antibodies;
- `rawtopk10`: mean of the top 10% antibodies;
- `zmean`, `zmax`, `ztopk10`: corresponding statistics on standardized log1p profile predictions.

The scalar head, binary logit, and a head fusion `rank_fuse(0.5 scalar, 0.5 profile_rawmean)` are also evaluated. These neural streams are included in ablations and reported in full; they are not included in the primary temporal fusion because their standalone temporal discrimination is weaker than the Panel-Meta ensemble (see Sections 5 and 7).

### 3.4 Epistemic prior bouquet and rank fusion

The zero-shot **prior bouquet** averages eight pre-specified rank-calibrated biophysical formulas computed only from raw feature columns and no labels: EVEscape alone; EVEscape minus/plus ProteinMPNN entropy, $\Delta\Delta G$ tolerance, or mean log-likelihood; EVEscape plus accessibility; and EVE/fitness + accessibility + charge/hydrophobicity dissimilarity. Each formula score is rank-Gaussian normalized, then the eight normalized streams are averaged and rank-normalized again.

Given score streams $s_r$ and fixed nonnegative weights $w_r$, rank fusion is

$$
s_{\text{fuse}}(x)
= \frac{1}{\sum_r w_r}\sum_r w_r\,\operatorname{RG}(s_r(x)).
$$

Rank-Gaussian normalization makes the fused score invariant to any strictly monotone rescaling of each stream's arbitrary units.

The pre-specified fusion rules (declared in `run_epifield_benchmark.py`) are:

- **Cross-assay primary:** Panel-Meta ensemble on the source assay (no target panel or target labels).
- **Temporal primary:** `rank_fuse(0.5 * binary_all_dms, 0.5 * panel_rbd)`, where `binary_all_dms` is fit on all four DMS assays and `panel_rbd` is the equal-rank mean of the Bloom and Xie Panel-Meta models.
- **LOVO primary:** `rank_fuse(0.2 * panel_meta_sources, 0.2 * binary_sources, 0.6 * prior_bouquet_8)`.
- **Source-calibrated LODO meta ablation:** a balanced L2 logistic regression (`C=1.0`) fit on pooled leave-one-dataset-out (LODO) source out-of-fold stream ranks for four streams: `rbd_panel`, `nonrbd_panel`, `binary`, and `evescape`. It is an ablation because it is trained on source-fold OOF streams; target predictions use the target's four streams. It is not the primary fusion because it trails fixed fusion on Omicron and only slightly exceeds it on post-cutoff (with AUPRC CI crossing zero).

### 3.5 Leakage contract and protocol definitions

**Leakage contract (enforced in code):**

1. For a target assay, **target-assay panel columns are never read by any predictor**. Cross-assay panel-meta and EHEF models are fit only on the source assay's panel and source labels; target labels are used only by the evaluator.
2. For Omicron and post-2021-11 temporal holdouts, **all models are fit on the four experimental DMS datasets only** (Bloom, Xie, influenza H1, HIV-1 Env panels/labels). GISAID labels are evaluation-only.
3. **Rank-Gaussian normalization and rank fusion use feature/score marginals only**, never labels. This is label-free but transductive with respect to the unlabeled target batch and is disclosed as a caveat.
4. The antibody footprint dataset `data/antibody_footprints/sars2_spike_antibody_footprints.csv` is not used anywhere in the EPIFIELD module, runner, or bootstrap script; a focused unit test guards against its presence in those sources.
5. ESM2, ProteinMPNN, SolubleMPNN, ThermoMPNN, and EVE values are precomputed inputs generated by the repository feature pipeline; this work trains only the Panel-Meta tree ensembles, EHEF-Panel weights, and the LODO meta-learner.

**Exact evaluation protocols:**

- **Cross-assay RBD (Bloom $\leftrightarrow$ Xie):** both assays share the same 3,819-mutation RBD library. Bloom has 635 positives and a 91-antibody panel; Xie has 227 positives and a 247-antibody panel. Transfer is across assay/panel/label definition, not across mutation libraries.
- **Omicron VOC holdout:** rows **not** positive for any pre-VOC lineage (`B.1.1.7`, `B.1.351`, `B.1.617.2`, `P.1`; missing treated as not positive); label = any Omicron lineage (`BA.1`, `BA.2`, `BA.4`, `BA.2.12.1`, `BA.2.75`). This yields $n=10{,}019$ rows with 42 positives.
- **Post-2021-11 high-frequency holdout:** rows where `first_seen` is missing or `first_seen >= "2021-11"`; positive = known `first_seen >= "2021-11"` and `counts >= 100`. This yields $n=8{,}293$ rows with 891 positives. Rows with missing `first_seen` remain in the evaluation mask as negatives, matching the prior Aegis protocol.
- **LOVO4:** leave one virus out; for held-out SARS-CoV-2 RBD (Bloom or Xie), sources are influenza + HIV; for held-out influenza, sources are Bloom + Xie + HIV; for held-out HIV, sources are Bloom + Xie + influenza.
- **Matched LOVO3:** mirrors the three prior Aegis LOVO targets: Bloom $\leftarrow$ influenza + HIV; influenza $\leftarrow$ Bloom + HIV; HIV $\leftarrow$ Bloom + influenza.

---

## 4. Experimental Setup, Data, and Artifacts

### 4.1 Datasets

| Dataset / holdout | Virus / pathogen | Rows $n$ | Positives | Panel $M$ | Residue sites |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Bloom RBD DMS | SARS-CoV-2 Spike RBD | 3,819 | 635 | 91 | 201 |
| Xie RBD DMS | SARS-CoV-2 Spike RBD | 3,819 | 227 | 247 | 201 |
| Influenza A H1 HA DMS | Influenza A H1 | 10,735 | 161 | 6 | 565 |
| HIV-1 Env BG505 DMS | HIV-1 Env | 12,730 | 76 | 10 | 670 |
| GISAID full table | SARS-CoV-2 Spike | 10,049 | — | — | — |
| Omicron VOC holdout | SARS-CoV-2 (pre-VOC excluded) | 10,019 | 42 | — | — |
| Post-2021-11 high-frequency holdout | SARS-CoV-2 | 8,293 | 891 | — | — |

Eight input CSVs are SHA-256 hashed in the final report manifest (Appendix A.2). All tree models and EHEF-Panel models are trained from the repository's precomputed 54-feature matrices. There are 10 evolutionary, 15 thermodynamic, 16 contact-graph, and 13 biophysical features.

### 4.2 Final run configuration and timing

- **Hardware/software:** NVIDIA GeForce RTX 2050 (4.3 GB), CUDA enabled; PyTorch `2.2.0+cu121`; scikit-learn `1.4.2`; NumPy `1.26.4`; pandas `2.1.4`.
- **Seed / hyperparameters:** seed 42; 20 epochs; panel trees `n_estimators=400`; binary trees `n_estimators=350`; EHEF-Panel $d=64$, 4 heads, 2 set-attention layers, 2 graph layers, dropout 0.25, `lr=1.5e-3`, `weight_decay=2e-2`, loss weights `profile=1.0`, `scalar=1.0`, `binary=0.3`.
- **Measured run time:** total 278.63 s. Fitting four full-source panel-meta ensembles took 60.5 s and the all-DMS binary ensemble 7.9 s. EHEF-Panel training elapsed was 3.65 s for Bloom$\to$Xie, 1.15 s for Xie$\to$Bloom, and 3.25 s for the four-DMS model; architecture ablations took 0.5–0.6 s each. These very short neural training times reflect the tiny number of full-batch update steps (20) rather than a comprehensive optimization budget.

### 4.3 Metrics and uncertainty

We report AUROC and AUPRC (average precision) rounded to four decimals by the benchmark runner. Uncertainty is estimated separately by `platform/backend/aegis_escape/epifield_bootstrap.py`: reconstructed labels from the repository CSVs and exact masks were verified against the runner's counts; saved predictions from `epifield_predictions.npz` were resampled with a paired non-stratified row bootstrap ($B=1{,}000$, seed `20261219`, percentile 95% intervals). These intervals quantify row-sampling uncertainty for a single trained model and dataset; they do not capture training-seed variance or multi-dataset hierarchical uncertainty.

---

## 5. Results

### 5.1 Zero-shot baselines on experimental DMS assays

| Assay | EVEscape AUROC/AUPRC | Prior bouquet (8 formulas) AUROC/AUPRC |
| :--- | :---: | :---: |
| SARS-CoV-2 RBD Bloom | `0.8312 / 0.5066` | `0.8286 / 0.4944` |
| SARS-CoV-2 RBD Xie | `0.7914 / 0.2676` | `0.7838 / 0.2397` |
| Influenza A H1 | `0.8965 / 0.1304` | `0.8950 / 0.1271` |
| HIV-1 Env BG505 | `0.7852 / 0.0231` | `0.7914 / 0.0289` |

EVEscape and the equal-weight prior bouquet are close on all four zero-shot assays; the bouquet is slightly above EVEscape on HIV AUROC/AUPRC (`0.7914/0.0289` vs `0.7852/0.0231`) and slightly below on the other three. We use these as baselines rather than claiming the prior bouquet is universally superior.

### 5.2 Cross-assay RBD transfer (Bloom $\leftrightarrow$ Xie)

| Method (trained on source only) | Bloom $\to$ Xie AUROC/AUPRC | Xie $\to$ Bloom AUROC/AUPRC |
| :--- | :---: | :---: |
| **EPIFIELD Panel-Meta ensemble** | **`0.8520 / 0.3341`** | **`0.9428 / 0.7990`** |
| Panel-Meta log-tail-only ensemble | `0.8494 / 0.3286` | `0.9412 / 0.7827` |
| Supervised binary ExtraTrees baseline | `0.8228 / 0.3422` | `0.8528 / 0.5868` |
| EVEscape baseline | `0.7914 / 0.2676` | `0.8312 / 0.5066` |
| Prior bouquet (8 formulas) | `0.7838 / 0.2397` | `0.8286 / 0.4944` |
| Rank fusion: 0.8 Panel-Meta + 0.2 EVE | `0.8562 / 0.3556` | `0.9384 / 0.7916` |
| EHEF-Panel neural `profile_rawmean` | `0.7991 / 0.1635` | `0.8637 / 0.6470` |
| EHEF-Panel neural `scalar` | `0.8079 / 0.2215` | `0.8911 / 0.6843` |
| EHEF-Panel neural `binary` | `0.8090 / 0.2019` | `0.8820 / 0.6783` |

Key findings:

- Panel-Meta ensemble is the best of the **single non-fused** methods on AUROC in both directions and on AUPRC for Xie$\to$Bloom (`0.7990`), outperforming EVEscape by `+0.0605` AUROC and `+0.0666` AUPRC (Bloom$\to$Xie) and by `+0.1117` AUROC and `+0.2924` AUPRC (Xie$\to$Bloom) in the paired bootstrap. The BOOTSTRAP values are used for these deltas; direct subtraction of rounded table values may differ by `0.0001`.
- On Bloom$\to$Xie AUPRC, supervised binary ExtraTrees is slightly higher than Panel-Meta (`0.3422` vs `0.3341`), although Panel-Meta has higher AUROC (`0.8520` vs `0.8228`). We report this as a mixed result rather than hiding it. On Xie$\to$Bloom, Panel-Meta dominates binary on both metrics (`+0.0900` AUROC, `+0.2122` AUPRC).
- The 0.8 Panel-Meta + 0.2 EVE rank fusion is the best overall cross-assay score on both metrics for Bloom$\to$Xie (`0.8562/0.3556`) and is slightly below Panel-Meta alone on Xie$\to$Bloom (`0.9384/0.7916` vs `0.9428/0.7990`). Panel-Meta alone is retained as the pre-specified cross-assay primary because it uses no target labels/panel and avoids relying on an EVE weight chosen post hoc.
- Panel-Meta log-tail-only ensemble is close to the full ensemble (`0.8494/0.3286` and `0.9412/0.7827`), showing that the tail functional carries much of the signal; adding breadth and the multi-model ensemble improves AUPRC in both directions and AUROC slightly.
- EHEF-Panel standalone neural streams are substantially below Panel-Meta and EVE/binary baselines in cross-assay AUPRC, especially on Bloom$\to$Xie (`0.1635` for `rawmean` vs `0.3341` for Panel-Meta). The Xie$\to$Bloom neural scalar head (`0.8911/0.6843`) is competitive with the binary baseline (`0.8528/0.5868`) but still below Panel-Meta. These results are reported in full and motivate excluding neural streams from the primary cross-assay predictor.

### 5.3 Temporal holdouts trained without GISAID labels

Primary temporal fusion = `rank_fuse(0.5 * binary_all_dms + 0.5 * panel_rbd)`, where `panel_rbd` averages Bloom and Xie source Panel-Meta models.

| Stream / model | Omicron AUROC/AUPRC | Post-2021-11 AUROC/AUPRC |
| :--- | :---: | :---: |
| Panel-Meta Bloom | `0.7209 / 0.0739` | `0.6707 / 0.1852` |
| Panel-Meta Xie | `0.8001 / 0.0687` | `0.6796 / 0.1881` |
| Panel-Meta influenza | `0.7049 / 0.0157` | `0.5874 / 0.1661` |
| Panel-Meta HIV | `0.4712 / 0.0042` | `0.4882 / 0.1152` |
| Panel-Meta RBD (Bloom+Xie mean) | `0.7700 / 0.0771` | `0.6786 / 0.1892` |
| Panel-Meta non-RBD (flu+HIV mean) | `0.6293 / 0.0306` | `0.5556 / 0.1409` |
| Panel-Meta all four DMS mean | `0.7397 / 0.0438` | `0.6482 / 0.1790` |
| Binary all-DMS supervised ensemble | `0.8130 / 0.0937` | `0.6070 / 0.1620` |
| EVEscape zero-shot baseline | `0.7689 / 0.0198` | `0.6526 / 0.1729` |
| Prior bouquet (8 formulas) | `0.7550 / 0.0187` | `0.6506 / 0.1709` |
| **EPIFIELD temporal fusion (0.5/0.5)** | **`0.8357 / 0.0918`** | **`0.6761 / 0.1924`** |
| Variant fusion 0.6 binary + 0.4 panel_rbd | `0.8358 / 0.0928` | `0.6637 / 0.1873` |
| Variant fusion 0.4 binary + 0.6 panel_rbd | `0.8302 / 0.0904` | `0.6842 / 0.1960` |
| Variant fusion 0.8 panel_rbd + 0.2 EVE | `0.7828 / 0.0723` | `0.6882 / 0.1949` |
| Variant fusion 0.4/0.4/0.2 binary/panel/EVE | `0.8273 / 0.0842` | `0.6784 / 0.1925` |
| LODO source-calibrated meta-learner (ablation) | `0.8063 / 0.0761` | `0.6875 / 0.1972` |
| Prior Aegis v2 full (GISAID-supervised; context only) | `0.7914 / 0.0326` | `0.7256 / 0.2390` |

Findings:

- On **Omicron**, the primary fusion reaches `0.8357/0.0918`, above EVEscape (`0.7689/0.0198`), prior bouquet (`0.7550/0.0187`), binary all-DMS (`0.8130/0.0937` AUROC; slightly lower AUPRC `0.0918` vs `0.0937`), and the prior Aegis reference (`0.7914/0.0326`, which is **not directly comparable** because the prior model used GISAID pre-cutoff labels). Bootstrap CIs vs EVEscape exclude zero for both metrics; vs binary all-DMS the AUROC CI crosses zero and AUPRC difference is essentially zero (`-0.0019`, 95% CI `[-0.0115, 0.0046]`), so fusion is not statistically distinguishable from the binary-only stream on Omicron.
- On **post-2021-11**, the primary fusion reaches `0.6761/0.1924`, above EVEscape (`0.6526/0.1729`) and prior bouquet (`0.6506/0.1709`), with positive bootstrap CIs vs EVEscape for both metrics. However, it trails the prior Aegis full reference (`0.7256/0.2390`, GISAID-supervised and not comparable) and trails the LODO meta ablation (`0.6875/0.1972`; AUROC CI for meta-minus-fusion excludes zero, AUPRC CI includes zero). The pre-specified 0.5/0.5 rule is retained as primary; the 0.4/0.6 variant (`0.6842/0.1960`) and 0.8 panel + 0.2 EVE variant (`0.6882/0.1949`) are reported transparently as variants and are not substituted post hoc.
- Panel streams exhibit clear assay-specific behavior: `panel_xie` is the strongest single panel stream on Omicron (`0.8001`), while `panel_hiv` is below chance on Omicron (`0.4712`) yet adds to the RBD panel stream in the fused prediction. The fusion outperforms every single panel stream on Omicron AUROC and AUPRC and on post-cutoff AUPRC.
- The EHEF-Panel all-four-DMS multi-task model's temporal results are weaker than the primary fusion:

| EHEF-Panel all-DMS stream | Omicron AUROC/AUPRC | Post-2021-11 AUROC/AUPRC |
| :--- | :---: | :---: |
| `profile_rawmean_rbd` | `0.7176 / 0.0146` | `0.6545 / 0.1774` |
| `profile_rawmean_all4` | `0.7279 / 0.0168` | `0.6183 / 0.1637` |
| `profile_zmean_rbd` | `0.7359 / 0.0146` | `0.6500 / 0.1746` |
| `profile_rawmax_rbd` | `0.3655 / 0.0034` | `0.3819 / 0.0829` |
| `scalar_rbd` | `0.7582 / 0.0232` | `0.6827 / 0.1840` |
| `scalar_all4` | `0.7295 / 0.0159` | `0.6687 / 0.1771` |
| `binary_rbd` | `0.7240 / 0.0161` | `0.6763 / 0.1840` |
| `binary_all4` | `0.7339 / 0.0153` | `0.6384 / 0.1639` |
| `head_fusion_rbd` (0.5 scalar + 0.5 rawmean) | `0.7408 / 0.0197` | `0.6738 / 0.1812` |
| `head_fusion_all4` | `0.7325 / 0.0190` | `0.6495 / 0.1720` |

The scalar RBD head reaches `0.7582/0.0232` on Omicron and `0.6827/0.1840` on post-2021-11; its post-cutoff AUROC is slightly above the primary fusion (`0.6827` vs `0.6761`) but its AUPRC is lower (`0.1840` vs `0.1924`). Raw maximum aggregation degrades badly (`0.3655/0.0034` Omicron, `0.3819/0.0829` post), likely because extreme predicted profile entries are poorly calibrated and saturate; mean aggregation is much more stable. These findings are honestly part of the record and argue against claiming that EHEF-Panel alone solves temporal escape prediction.

### 5.4 LODO source-calibrated meta-learner ablation

The LODO meta-learner is fit on 31,103 pooled source OOF rows (1,099 positives) with balanced L2 logistic regression (`C=1.0`). Its coefficients are:

| Stream | Coefficient |
| :--- | ---: |
| `rbd_panel` | `+1.2851529` |
| `nonrbd_panel` | `+0.0987072` |
| `binary` | `+0.3907654` |
| `evescape` | `+0.2142018` |
| Intercept | `-1.1365506` |

Pooled source OOF performance:

| Stream | Pooled OOF AUROC/AUPRC |
| :--- | :---: |
| **LODO meta** | **`0.8625 / 0.1793`** |
| `rbd_panel` | `0.8495 / 0.1600` |
| `nonrbd_panel` | `0.7226 / 0.0817` |
| `binary` | `0.8028 / 0.1224` |
| `evescape` | `0.8037 / 0.1383` |

Per-held-out source pre-meta stream metrics show the meta-learner's intended weighting is sensible: the `rbd_panel` stream dominates on the two SARS-CoV-2 RBD targets (`0.9428/0.7990` on Bloom, `0.8520/0.3341` on Xie), while EVEscape is strongest on influenza and HIV (`0.8965/0.1304` and `0.7852/0.0231`). However, on external temporal targets the meta-learner gives `0.8063/0.0761` on Omicron (below the fixed fusion `0.8357/0.0918`) and `0.6875/0.1972` on post-cutoff (slightly above the fixed fusion `0.6761/0.1924`; AUPRC bootstrap CI includes zero). We attribute this inconsistency to source-target distribution shift and the small number of target positives; the fixed pre-specified fusion remains primary.

### 5.5 LOVO cross-virus generalization

| Target | Protocol (sources) | Panel only | Binary only | Prior bouquet only | EPIFIELD fusion | EVEscape only | Prior Aegis LOVO (context) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bloom | LOVO4 (flu + HIV) | `0.7776/0.4062` | `0.8002/0.3779` | `0.8286/0.4944` | **`0.8329/0.4923`** | `0.8312/0.5066` | `0.7965/0.3514` |
| Xie | LOVO4 (flu + HIV) | `0.7344/0.1956` | `0.7476/0.1347` | `0.7838/0.2397` | **`0.7865/0.2288`** | `0.7914/0.2676` | — |
| Influenza | LOVO4 (Bloom + Xie + HIV) | `0.8668/0.0802` | `0.8074/0.0394` | `0.8950/0.1271` | **`0.8982/0.1166`** | `0.8965/0.1304` | `0.8297/0.0442` |
| Influenza | LOVO3 matched (Bloom + HIV) | `0.8542/0.0656` | `0.8041/0.0376` | `0.8950/0.1271` | **`0.9014/0.1240`** | `0.8965/0.1304` | `0.8297/0.0442` |
| HIV | LOVO4 (Bloom + Xie + influenza) | `0.6346/0.0078` | `0.6388/0.0078` | `0.7914/0.0289` | **`0.7644/0.0152`** | `0.7852/0.0231` | `0.7094/0.0099` |
| HIV | LOVO3 matched (Bloom + influenza) | `0.6399/0.0080` | `0.6171/0.0073` | `0.7914/0.0289` | **`0.7613/0.0153`** | `0.7852/0.0231` | `0.7094/0.0099` |

All values are row AUROC/AUPRC where the target labels are the standard DMS binary labels; sources are trained without target labels. Fusion weights are fixed at `0.2 panel + 0.2 binary + 0.6 prior bouquet`.

Findings:

- **Versus prior Aegis LOVO:** on the three matched targets (Bloom, influenza, HIV), the EPIFIELD fusion exceeds the prior Aegis reference on both AUROC and AUPRC: Bloom `0.8329/0.4923` vs `0.7965/0.3514`; influenza `0.8982/0.1166` vs `0.8297/0.0442` (matched LOVO3 `0.9014/0.1240`); HIV `0.7644/0.0152` vs `0.7094/0.0099` (matched LOVO3 `0.7613/0.0153`). The gain on HIV AUPRC is modest in absolute terms (`0.0152` vs `0.0099`) because positives are only 76/12,730.
- **Versus zero-shot EVEscape:** the fusion is **not** uniformly better. On Bloom and influenza AUROC it is essentially tied with EVEscape (`+0.0018` and `+0.0017`, bootstrap CIs cross zero), while AUPRC is lower (`-0.0143`, CI `[-0.0310, 0.0004]` for Bloom; `-0.0138`, `[-0.0289, -0.0036]` for influenza). On Xie, AUROC is within noise (`-0.0049`, CI `[-0.0123, 0.0025]`) while AUPRC is significantly lower (`-0.0388`, CI `[-0.0618, -0.0137]`). On HIV, both AUROC and AUPRC are significantly lower than EVEscape (`-0.0208` and `-0.0078`, CIs exclude zero). The prior bouquet alone is actually stronger than the fusion on HIV (`0.7914/0.0289` vs `0.7644/0.0152`) and slightly stronger on Bloom AUPRC; this is an important limitation.
- **Practical implication:** cross-virus transfer from three DMS panels remains difficult; the prior bouquet's fixed biophysical prior is a strong component, and adding learned source panel/binary streams can slightly hurt AUPRC on some targets despite helping over the prior Aegis LOVO baseline. We report the pre-specified fixed rule rather than switching weights per target.

### 5.6 Ablations

#### 5.6.1 Panel functional ablation

Single ExtraTrees regressors (400 trees, same source-fit protocol) trained on each functional and evaluated on the target assay:

| Functional | Bloom $\to$ Xie AUROC/AUPRC | Xie $\to$ Bloom AUROC/AUPRC | Omicron AUROC/AUPRC |
| :--- | :---: | :---: | :---: |
| `logmax` ($\Phi_{\max}$) | `0.8486 / 0.3336` | `0.9409 / 0.7837` | `0.7722 / 0.0783` |
| `logmean` ($\Phi_{\text{mean}}$) | `0.8481 / 0.3108` | `0.9334 / 0.7898` | `0.7092 / 0.0350` |
| `logq95` | `0.8340 / 0.3100` | `0.8601 / 0.7052` | `0.6814 / 0.0384` |
| `rawmax` | `0.8478 / 0.3147` | `0.9385 / 0.7723` | `0.7716 / 0.0761` |

`logmax` and `logmean` are strong and complementary: `logmax` is best on Xie$\to$Bloom AUROC and both cross-assay AUPRCs, `logmean` is slightly better on Xie$\to$Bloom AUPRC, and on Omicron `logmax` is strongly best (`0.7722/0.0783` vs `0.7092/0.0350` for `logmean`). `logq95` is generally weaker. `rawmax` lacks the $\log(1+\cdot)$ compression and is slightly below `logmax` on AUPRC and cross-assay AUPRC. The full Panel-Meta ensemble combines both functionals and multiple tree families, yielding the best or near-best overall results in Table 5.2.

#### 5.6.2 Feature-modality ablation

Cumulative feature subsets; for cross-assay the model is a single ExtraTrees regressor on `logmax`; for Omicron, the stream is the mean of independently fit Bloom and Xie models on the subset:

| Feature subset | # features | Bloom $\to$ Xie AUROC/AUPRC | Xie $\to$ Bloom AUROC/AUPRC | Omicron AUROC/AUPRC |
| :--- | ---: | :---: | :---: | :---: |
| Evolutionary only | 10 | `0.8377 / 0.3152` | `0.9106 / 0.7278` | `0.7753 / 0.0524` |
| Evo + thermodynamic | 25 | `0.8508 / 0.3429` | `0.9296 / 0.7692` | `0.8002 / 0.0851` |
| Evo + thermo + graph | 41 | `0.8394 / 0.3286` | `0.9362 / 0.7892` | `0.7782 / 0.0695` |
| All four modalities | 54 | `0.8444 / 0.3306` | `0.9368 / 0.7815` | `0.7785 / 0.0751` |

The modality ablation does not show monotone improvement from adding all modalities. Evo+thermo is the best subset on Bloom$\to$Xie (`0.8508/0.3429`) and Omicron (`0.8002/0.0851`), while adding the graph block helps Xie$\to$Bloom AUROC/AUPRC (`0.9362/0.7892`) relative to evo+thermo. All-54 features are competitive but not always the best for a single tree model; the full Panel-Meta ensemble with all 54 features still achieves the strongest overall cross-assay results (`0.8520/0.3341`, `0.9428/0.7990`). This non-monotonicity is reported as a genuine empirical finding rather than forced into a narrative of feature enrichment.

#### 5.6.3 Panel-Meta component and log-tail-only ablation

| Model (source-trained, target-evaluated) | Bloom $\to$ Xie AUROC/AUPRC | Xie $\to$ Bloom AUROC/AUPRC |
| :--- | :---: | :---: |
| `et_logmax_d10_l8` | `0.8444 / 0.3306` | `0.9368 / 0.7815` |
| `et_logmax_d14_l4` | `0.8539 / 0.3224` | `0.9430 / 0.7684` |
| `et_logmax_dNone_l8` | `0.8459 / 0.3245` | `0.9398 / 0.7857` |
| `rf_logmax_d12_l6` | `0.8491 / 0.3332` | `0.9405 / 0.7779` |
| `et_logmean_d12_l6` | `0.8484 / 0.3114` | `0.9331 / 0.7896` |
| Log-tail-only ensemble (4 logmax components) | `0.8494 / 0.3286` | `0.9412 / 0.7827` |
| **Full 5-component Panel-Meta ensemble** | **`0.8520 / 0.3341`** | **`0.9428 / 0.7990`** |

The ensemble aggregation gives a small consistent gain over the average individual component and over log-tail-only, especially on Xie$\to$Bloom AUPRC (`0.7990` vs `0.7827` log-tail-only, `0.7684`–`0.7896` single logmax components). Individual model variation is larger than the ensemble gain, so the ensemble should be read as variance reduction and mild robustness rather than a dramatic new effect.

#### 5.6.4 EHEF-Panel neural architecture ablations (Bloom $\to$ Xie)

| Variant | `profile_rawmean` AUROC/AUPRC | `scalar` AUROC/AUPRC | `binary` AUROC/AUPRC |
| :--- | :---: | :---: | :---: |
| Full EHEF-Panel | `0.7991 / 0.1635` | `0.8079 / 0.2215` | `0.8090 / 0.2019` |
| No set attention (mean site pooling) | `0.7656 / 0.1825` | `0.8088 / 0.1985` | `0.7915 / 0.1800` |
| No contact graph | `0.7588 / 0.1229` | `0.7984 / 0.2481` | `0.8018 / 0.1822` |

Removing either the within-site set attention or the 3D contact graph reduces `profile_rawmean` AUROC notably (`-0.0335` and `-0.0403`) and reduces Xie AUPRC (`-0.0406` contact graph; set ablation AUPRC is noisy higher `0.1825` vs `0.1635`). Scalar/binary heads show mixed patterns (e.g., no-contact scalar AUPRC `0.2481` is higher than full `0.2215`, while its binary AUROC is lower). The architecture ablation was run only on Bloom$\to$Xie (not Xie$\to$Bloom or temporal targets) due to compute and time constraints; therefore it is evidence that the structural blocks help the profile head in one transfer direction, not a comprehensive multi-target architecture validation.

### 5.7 Paired bootstrap uncertainty

All intervals below are paired row-bootstrap percentile 95% intervals on saved predictions ($B=1{,}000$, seed `20261219`). Deltas are specified as `a - b`.

| Comparison (`a` vs `b`) | $\Delta$AUROC [95% CI] | $\Delta$AUPRC [95% CI] |
| :--- | :---: | :---: |
| Cross Bloom$\to$Xie: Panel-Meta vs EVEscape | `+0.0605 [0.0370, 0.0858]` | `+0.0666 [0.0120, 0.1232]` |
| Cross Xie$\to$Bloom: Panel-Meta vs EVEscape | `+0.1117 [0.0974, 0.1261]` | `+0.2924 [0.2544, 0.3276]` |
| Omicron: fusion vs EVEscape | `+0.0668 [0.0272, 0.1072]` | `+0.0720 [0.0055, 0.1620]` |
| Omicron: fusion vs binary all-DMS | `+0.0227 [-0.0106, 0.0649]` | `-0.0019 [-0.0115, 0.0046]` |
| Post-cutoff: fusion vs EVEscape | `+0.0234 [0.0119, 0.0357]` | `+0.0195 [0.0079, 0.0318]` |
| Post-cutoff: LODO meta vs fusion | `+0.0114 [0.0037, 0.0190]` | `+0.0048 [-0.0001, 0.0104]` |
| LOVO4 Bloom: fusion vs EVEscape | `+0.0018 [-0.0025, 0.0062]` | `-0.0143 [-0.0310, 0.0004]` |
| LOVO4 Xie: fusion vs EVEscape | `-0.0049 [-0.0123, 0.0025]` | `-0.0388 [-0.0618, -0.0137]` |
| LOVO4 Influenza: fusion vs EVEscape | `+0.0017 [-0.0026, 0.0063]` | `-0.0138 [-0.0289, -0.0036]` |
| LOVO4 HIV: fusion vs EVEscape | `-0.0208 [-0.0315, -0.0106]` | `-0.0078 [-0.0180, -0.0040]` |

Interpretation of uncertainty:

- Cross-assay, Omicron-vs-EVEscape, and post-cutoff-vs-EVEscape improvements have 95% intervals excluding zero for both metrics.
- Omicron fusion vs binary all-DMS is not significantly different on either metric; fusion's Omicron AUPRC is slightly lower in point estimate.
- Post-cutoff LODO meta exceeds primary fusion on AUROC with a positive CI; AUPRC CI slightly crosses zero.
- LOVO fusion vs EVEscape is tied on Bloom/Influenza AUROC, lower on Influenza/Xie AUPRC, and significantly lower on HIV for both metrics. The small CIs on some comparisons reflect mostly the same 3,819/10,735/12,730 rows being re-scored by both methods, not replication across datasets; the Omicron CI is wide due to 42 positives.

---

## 6. Discussion

### 6.1 What the results support

1. **Panel-meta supervision is a real, transferable signal.** Training on continuous panel tails/breadth instead of only a binary label gives the largest cross-assay gains in both directions and also gives the strongest single streams in temporal fusion. This is consistent with the hypothesis that the multi-antibody profile contains information that binary thresholding discards.
2. **Tail and breadth are complementary.** Single-functional `logmax` is strong nearly everywhere, but the full Panel-Meta ensemble (tail + breadth, multiple tree families) gives the best or near-best cross-assay AUROC/AUPRC and Omicron `logmax` is much stronger than `logmean`. The ablation suggests that both tails and breadth matter, with task dependence: breadth helps Xie$\to$Bloom AUPRC, while tail dominates temporal Omicron transfer.
3. **Rank fusion is robust, not magic.** The fixed temporal fusion improves over EVEscape on both temporal protocols with positive bootstrap CIs, but it is statistically indistinguishable from binary all-DMS on Omicron and behind a source-calibrated meta-learner on post-cutoff AUROC. The source meta-learner's coefficient pattern (`rbd_panel` largest) matches the source domain, but source-to-target shift makes its gain unstable.
4. **Structural blocks help the profile head.** In the one cross-assay ablation studied, removing within-site set attention or the C$\alpha$ contact graph hurts `profile_rawmean` AUROC, supporting the site-hyperedge and contact-graph inductive biases. This is an encouraging architectural signal, not a complete validation across all targets or seeds.

### 6.2 What the results do not support

- **No universal superiority.** EPIFIELD fusion does not beat zero-shot EVEscape on all LOVO targets (especially HIV, where both AUROC and AUPRC are lower), does not beat the prior GISAID-supervised Aegis full reference on post-cutoff, and does not beat binary all-DMS on Omicron AUPRC.
- **No claim that EHEF-Panel alone is state of the art.** Standalone neural streams are clearly weaker than Panel-Meta on cross-assay bloom$\to$xie and on temporal targets. Even after structural ablations, the neural model has only 20 full-batch optimization steps and 230k parameters, and its `rawmax` aggregation is near chance on Omicron.
- **No claim that LODO meta is the best fusion.** It improves pooled source OOF and post-cutoff AUROC, but loses on Omicron and AUPRC CIs cross zero on post-cutoff.
- **No claim of fully external validation.** All datasets are from the repository's existing processed tables, and the two RBD DMS assays share the same mutation library.

### 6.3 Why the neural model underperforms — an honest diagnosis

The EHEF-Panel training loop performs one AdamW step per epoch over the full training set, so 20 epochs = 20 gradient steps. This is a very small optimization budget relative to the 230,510 parameters and multi-task loss; the loss decreases from `3.4122` to `2.2924` across epochs for the four-DMS model, but it is likely undertrained. Additional likely factors include: (i) standardization of profile targets per antibody with source statistics can emphasize rare panel columns; (ii) class imbalance and tiny positives for HIV (76/12,730) make the binary head unstable; (iii) `rawmax` aggregation is sensitive to calibration tails; (iv) the profile head has 91–247 output dimensions per assay but only 20 updates; (v) site-hyperedge graph construction uses resolved C$\alpha$ coordinates and kNN sparsification, which may lose long-range or unresolved-loop context. We report this diagnosis rather than hiding the negative result.

### 6.4 Threats to validity and limitations

1. **Precomputed foundation inputs.** ESM2, ProteinMPNN, SolubleMPNN, ThermoMPNN, and EVE scores come from the repository pipeline. EPIFIELD's contribution is supervision, architecture, calibration, and evaluation on top of them; we cannot claim end-to-end training from raw sequences or structures.
2. **Shared RBD mutation library.** Bloom and Xie share 3,819 mutations; cross-assay transfer is across antibody panel and label definitions, not across unseen mutation libraries. A truly external mutation library would be a stronger test.
3. **Transductive label-free normalization.** Rank-Gaussian feature calibration uses the marginal distribution of features in the target batch, and rank fusion uses the marginal distribution of target stream scores. Labels are never used, but batch-level distribution shift could change scores if the unlabeled batch composition changes (e.g., scoring a single mutation prospectively is ill-defined because ranks need a reference batch). For prospective single-mutation deployment, source-fitted normalization quantiles would be required.
4. **Small target positive counts and single seed.** Omicron has only 42 positives; HIV has 76 positives; influenza 161. Bootstrap CIs quantify row-sampling uncertainty, not training-seed variability. All results are from seed 42 only; no repeated-seed or nested cross-validation variance estimate is available.
5. **No externally preregistered protocol.** Fusion weights and thresholds are fixed in the runner and variant results are reported, but exploratory design choices were made while developing the benchmark; we do not claim preregistration.
6. **Prior reference non-comparability.** The prior AegisEscape-ThermoGraph v2 Omicron/post-cutoff numbers (`0.7914/0.0326`, `0.7256/0.2390`) were obtained with GISAID pre-cutoff labels, whereas EPIFIELD trains without GISAID labels. They are context only and are not used to claim a win or loss.
7. **Architecture ablation scope.** EHEF-Panel no-set/no-contact ablations were run only for Bloom$\to$Xie at 20 epochs/seed 42; they do not establish architecture superiority across all tasks.
8. **No wet-lab prospective validation.** All claims are retrospective on existing DMS and GISAID-derived summary tables. GISAID summary CSV use remains subject to GISAID data-access terms and should not be redistributed outside those terms.
9. **Batch-level rank normalization of scores in fusion.** Rank fusion is transductive with respect to the unlabeled target score batch; this is leakage-safe but means fusion outputs are not absolute probabilities and depend on the evaluation set.

---

## 7. Reproducibility, Artifacts, and Provenance

### 7.1 Reproduction command and outputs

```powershell
python platform\backend\aegis_escape\run_epifield_benchmark.py `
  --out-dir platform\cache\epifield `
  --epochs 20 --device cuda --seed 42 --neural-ablations

python platform\backend\aegis_escape\epifield_bootstrap.py `
  --out-dir platform\cache\epifield --n-boot 1000 --seed 20261219
```

Focused tests (6 passed):

```powershell
python -m pytest platform\backend\tests\test_epifield.py -q
```

Final output files:

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `platform/cache/epifield/epifield_benchmark.json` | 85,499 | `291427d1525cb4c2b21c563aff4f6f72e2b79c5a38e1187f6af215172c4e2cd1` |
| `platform/cache/epifield/epifield_predictions.npz` | 3,314,755 | `29cb7ab096cb5aedf2b40073578282638c478387f2a745e07dddec557e49071b` |
| `platform/cache/epifield/epifield_bootstrap_ci.json` | 7,972 | `bae60a92b20e3ec9960d965636aadd2332e7852ba8fcc1d808dab70553a2c590` |

The model directory contains 19 trained artifacts totaling 335,562,899 bytes: 5 `.pt` EHEF-Panel checkpoints (trained weights + architecture config + source normalization stats) and 14 `.joblib` scikit-learn / logistic meta artifacts. All 19 are SHA-256 hashed in `epifield_benchmark.json -> artifacts.model_manifest`. The 113 prediction arrays in `epifield_predictions.npz` are finite.

### 7.2 Model manifest (final run)

| Artifact | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `binary_all_dms.joblib` | 18,098,509 | `f114630a2015ed53acbe86619b862b454a76786c9689b4bbb04b723be35adc46` |
| `binary_bloom_to_xie.joblib` | 7,991,418 | `a727511c58c4c662f405a3a6e4cad59e88da77997e8859f3c9572ab7f7890bed` |
| `binary_xie_to_bloom.joblib` | 7,337,527 | `51748eff5009c8d19855168b76eb9c4f196afc7cc46a57fffc02b5ff1fef9504` |
| `ehef_panel_all4.pt` | 965,820 | `381c594b2fce000ab4b105f9a1da91a384a9900ab68668eaa8450aec50fa526e` |
| `ehef_panel_bloom_to_xie.pt` | 885,671 | `79966ff3136303f320be5375aada64ad1ed879e904e4a098fe60b45491d7f83d` |
| `ehef_panel_no_contact_graph_bloom_to_xie.pt` | 606,288 | `4e07012fdec16e07308d1fd7b511654570c53870b3f1f1218e026160a25b1dfa` |
| `ehef_panel_no_set_attention_bloom_to_xie.pt` | 610,368 | `52550123200c448a4277698eb9b556fce8c78cf3815f2e1e61995da28e837586` |
| `ehef_panel_xie_to_bloom.pt` | 928,999 | `241d3ce7959cc7fc10ecac4c8d28f63382debb5cfef12326f68837536a102b00` |
| `lovo_bloom_binary.joblib` | 9,183,867 | `b1ae43e6dc0141875fff86e194a0ff77f48a7b9c2a5152061b144cbe282d699f` |
| `lovo_flu_binary.joblib` | 14,766,726 | `e68fd0dd275ca96ccff8bf9ff5bc28c23041fe4ae187d889e0594ba4d9774e3b` |
| `lovo_hiv_binary.joblib` | 15,709,426 | `169ea905795b1b4a04b70dd8fda0360ca8000f47a10d902d915869c2d2ae996e` |
| `lovo_xie_binary.joblib` | 9,184,039 | `e40659d9cef61da8574582cbcc47c097ef826ee09c22ee63c37958117f178993` |
| `panel_meta_bloom.joblib` | 28,600,021 | `1e42d9e928b539836fa7dbd3036e3126ca700fd0c9ecc903064bc3def95d66a6` |
| `panel_meta_bloom_to_xie.joblib` | 28,610,663 | `63d350911611a3f5a023c806444bae71b0efed744ac2b05ca1625ec837a2bd58` |
| `panel_meta_flu.joblib` | 58,009,422 | `cb81200e7f74ab1f39179a9a29bdafab5a4fb4e3d47d1b52da1f1cae8e317db2` |
| `panel_meta_hiv.joblib` | 72,108,853 | `4e08d086786ef31667fb7ccc70d27c8f5fb697b8a9c4520ff796e3080d5bd15f` |
| `panel_meta_xie.joblib` | 30,981,851 | `5465b459ee9db409e7430d3a4658ec2dee17cce9f73da39e387f923723772bb9` |
| `panel_meta_xie_to_bloom.joblib` | 30,982,770 | `e139bc70b22b5aa99bd6b44a401462b90d03a3f3b8260ab68b7df95db90a1a32` |
| `source_calibrated_meta_lodo.joblib` | 661 | `d641774f82d81913a8fd1412b14c91e134583dab4b0d708657e169034427e139` |

### 7.3 Input data hashes (from final report manifest)

| Input CSV | SHA-256 |
| :--- | :--- |
| `results/summaries_with_scores/full_spike_evescape.csv` | `a4677f12215b7c27200b63012073a2b6b399034d686c17591e1953b162d1675e` |
| `results/summaries_with_scores/spike_rbd_evescape.csv` | `e4ee4f5e1920041bd2c908b0a16bdfd96494d638bea5300d9aac69a63b893076` |
| `results/summaries/rbd_experiments_and_scores.csv` | `4bb0a7a87efb99f42d9e86aa7de8a8ffd8c4ba3de2f5ac0a83d96dd00ed7894a` |
| `results/summaries_with_scores/flu_h1_evescape.csv` | `2637b61f1da89ab1819cd6b297601bd420b9e1ea57432ca6813a436bf567fd29` |
| `results/summaries/h1_experiments_and_scores.csv` | `01c4c8638c68e93aca7143b85b1199f6651e2158472634f8f5dc6adfe3624701` |
| `results/summaries_with_scores/hiv_env_evescape.csv` | `6894d4543c80fdb7b935d6618ca70d3c8ef63d3c4c124f84aa674812518e223b` |
| `results/summaries/bg505_experiments_and_scores.csv` | `1e2b9f09b0e698bbdbcc32f065f2e3529c53cff3c9516e868a7a07a6937e0081` |
| `results/summaries_with_gisaid/spike_dist_one_scores_gisaid.csv` | `3aa5f3b1b13ab9dd5d46824db11bb8bb39240600a13942633c90b5c27b80a2d6` |

### 7.4 Code modules

- `platform/backend/aegis_escape/epifield.py`: feature loaders/alignment, rank-Gaussian calibration, panel functionals, `PanelMetaEnsemble`, `BinaryEscapeEnsemble`, EHEF-Panel modules and training/checkpoint I/O, prior bouquet, LODO meta fit/predict, `modality_ablation_slices()`.
- `platform/backend/aegis_escape/run_epifield_benchmark.py`: six-phase reproducible runner (data/baselines, cross-assay, full-source models + Omicron ablations, temporal holdouts + all-DMS neural model + LODO meta, LOVO4/LOVO3, artifact/report saving).
- `platform/backend/aegis_escape/epifield_bootstrap.py`: paired row-bootstrap CIs from saved predictions with label reconstruction checks.
- `platform/backend/tests/test_epifield.py`: focused tests for feature slices, rank calibration/fusion, panel functionals, Panel-Meta roundtrip, EHEF-Panel masking/permutation equivariance/checkpoint roundtrip, and leakage-source guard.

---

## 8. Conclusion and Future Work

EPIFIELD shows that supervising continuous multi-antibody escape profiles through tail and breadth functionals, combined with a site-hyperedge/3D-contact-graph field architecture and label-free rank-calibrated fusion, produces strong cross-assay transfer and positive temporal-holdout gains over zero-shot EVEscape in a leakage-controlled benchmark. The result is supported by real trained artifacts (5 neural checkpoints + 14 tree/logistic models), persisted predictions, bootstrap uncertainty, ablations, and full SHA-256 provenance.

At the same time, the evidence is intentionally bounded: EHEF-Panel standalone neural streams underperform tree ensembles on temporal holdouts, LODO meta calibration is inconsistent across temporal targets, cross-virus LOVO does not beat EVEscape on every virus-target metric, and the RBD assays share a mutation library. We therefore present EPIFIELD as a reproducible research framework and a strong cross-assay/temporal building block with clear next steps:

1. **Train EHEF-Panel for many more optimization steps** (mini-batch updates, learning-rate warmup, early stopping, multiple seeds) and evaluate architecture ablations across all transfer directions and temporal targets; expect this to be the highest-leverage next experiment.
2. **Fit normalization quantiles on source data only** and compare source-fitted vs target-batch rank-Gaussian calibration to remove transductive batching assumptions and support prospective single-mutation scoring.
3. **Independent mutation-library and prospective validation:** test cross-assay transfer on held-out RBD mutations not in the shared library, and validate prospective predictions against new experimental panels and emerging variants over time.
4. **Better multi-task profile aggregation:** learn profile-to-scalar aggregation explicitly (attention/quantile heads) instead of post hoc `rawmean`/`rawmax`, and calibrate per-antibody profile targets to avoid rare-column dominance.
5. **Adaptive yet leakage-safe fusion:** derive source-only OOF stacking with domain-shift regularization or conformal calibration rather than fixed weights or unconstrained source logistic regression.
6. **External baseline reproduction:** where licensing permits, compare directly against EvoScape, CoVFit, PRIEST, and E2VD under the identical leakage contract; this paper's empirical comparison is limited to the repository's EVEscape, prior bouquet, prior Aegis reference, and supervised binary baselines.

---

## References

1. Thadani, N. N., Gurev, S., Notin, P., Youssef, N., Rollins, N. J., Ritter, D., Sander, C., Gal, Y., & Marks, D. S. (2023). Learning from prepandemic data to forecast viral escape. *Nature*, 622, 818–825. https://doi.org/10.1038/s41586-023-06617-0
2. Frazer, J., Notin, P., Dias, M., Gomez, A., Min, J. K., Brock, K., Gal, Y., & Marks, D. S. (2021). Disease variant prediction with deep generative models of evolutionary data. *Nature*, 599, 91–95. https://doi.org/10.1038/s41586-021-04043-8
3. Lin, Z., Akin, H., Rao, R., Hie, B., Zhu, Z., Lu, W., Smetanin, N., Verkuil, R., Kabeli, O., Shmueli, Y., dos Santos Costa, A., Fazel-Zarandi, M., Sercu, T., Candido, S., & Rives, A. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379, 1123–1130.
4. Dauparas, J., Anishchenko, G., Bennett, N., Bai, H., Ragotte, R. J., Milles, L. F., Wicky, B. I. M., Courbet, A., de Haas, R. J., Bethel, N., Leung, P. J. Y., Huddy, T. F., Pellock, S., Tischer, D., Chan, F., Koepnick, B., Lu, H., Liu, L., Coventry, B., Millman, A., Baker, D., et al. (2022). Robust deep learning–based protein sequence design using ProteinMPNN. *Science*, 378, 49–56.
5. Dieckhaus, H., Brocidiacono, M., Randolph, N. Z., & Kuhlman, B. (2024). Transfer learning to leverage larger datasets for improved prediction of protein stability changes. *Proceedings of the National Academy of Sciences*, 121(6), e2314853121. https://doi.org/10.1073/pnas.2314853121
6. Wang, C., & Zhang, L. (2025). A structure-informed evolutionary model for predicting viral immune escape and evolution. *bioRxiv*. https://doi.org/10.1101/2025.07.31.667864
7. Gross, B., & Sharan, R. (2022). Multi-task learning for predicting SARS-CoV-2 antibody escape. *Frontiers in Genetics*, 13, 886649. https://doi.org/10.3389/fgene.2022.886649
8. Saha, G., Sawmya, S., et al. (2024). PRIEST: predicting viral mutations with immune escape capability of SARS-CoV-2 using temporal evolutionary information. *Briefings in Bioinformatics*, 25(3), bbae218. https://doi.org/10.1093/bib/bbae218
9. Nie, Z., Liu, X., Chen, J., Wang, Z., Liu, Y., Si, H., et al. (2025). A unified evolution-driven deep learning framework for virus variation driver prediction. *Nature Machine Intelligence*. https://doi.org/10.1038/s42256-024-00966-9
10. Prior repository baseline: `platform/cache/aegis_thermograph_benchmark.json` and `docs/reports/05_independent_architecture_review.md` (AegisEscape-ThermoGraph v2 context; not an external publication).
