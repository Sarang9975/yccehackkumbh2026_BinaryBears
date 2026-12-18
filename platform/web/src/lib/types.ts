import type { EpistemicStatus } from './epistemic';

// ─── System & Health ──────────────────────────────────────────────────────────

export interface SystemHealth {
  status: string;
  platform: string;
  version: string;
  database_dialect: 'postgresql' | 'sqlite_fallback' | string;
  is_postgresql_live: boolean;
  legacy_esm2_mode: string;
  counts: {
    datasets: number;
    dataset_versions: number;
    simulation_runs: number;
    evidence_nodes: number;
    evidence_edges: number;
    verified_references: number;
  };
}

export interface LicenseAuditItem {
  name: string;
  category: string;
  license: string;
  commercial_use_allowed: boolean | string;
  attribution_required: boolean;
  copyleft_risk: string;
  source_url: string;
  notes?: string;
}

// ─── ELSIG Research Graph ─────────────────────────────────────────────────────

export type EvidenceNodeType =
  | 'document'
  | 'dataset_version'
  | 'structure_asset'
  | 'simulation_run'
  | 'observation'
  | 'annotation';

export type EvidenceRelationType =
  | 'DERIVED_FROM'
  | 'SUPPORTED_BY'
  | 'CONTRADICTED_BY'
  | 'USES_DATASET'
  | 'USES_STRUCTURE'
  | 'GENERATED_BY_SIMULATION'
  | 'CITES'
  | 'ANNOTATES';

export interface EvidenceNode {
  node_id: string;
  node_type: EvidenceNodeType | string;
  title: string;
  summary: string;
  epistemic_status: EpistemicStatus | string;
  confidence: number;
  uncertainty: number;
  source_uri: string;
  citation_key: string;
  license: string;
  artifact_ref_id?: string | null;
  metadata?: Record<string, unknown>;
  created_at?: string;
}

export interface EvidenceEdge {
  edge_id: string;
  source_node_id: string;
  target_node_id: string;
  relation_type: EvidenceRelationType | string;
  weight: number;
  rationale: string;
  created_at?: string;
}

export interface GraphOverview {
  nodes: EvidenceNode[];
  edges: EvidenceEdge[];
  stats: {
    node_count: number;
    edge_count: number;
    by_type: Record<string, number>;
    by_epistemic_status: Record<string, number>;
    provenance_grounded_ratio: number;
    mean_confidence: number;
  };
}

export interface NodeLineage {
  root_node: EvidenceNode;
  upstream_nodes: EvidenceNode[];
  downstream_nodes: EvidenceNode[];
  edges: EvidenceEdge[];
  propagated_confidence: number;
  epistemic_warnings: string[];
}

export type RetrievalMode = 'bm25' | 'semantic_svd' | 'elsig_hybrid';

export interface GraphQueryNeighbor {
  node_id: string;
  title: string;
  relation_type: string;
  epistemic_status?: string;
  weight?: number;
}

export interface GraphQueryResultItem {
  node: EvidenceNode;
  final_score: number;
  score_components: {
    lexical_bm25: number;
    semantic_svd: number;
    graph_propagation: number;
    epistemic_multiplier: number;
  };
  supporting_neighbors: GraphQueryNeighbor[];
  contradicting_neighbors: GraphQueryNeighbor[];
}

export interface GraphQueryResponse {
  query: string;
  mode: RetrievalMode;
  elapsed_ms: number;
  results: GraphQueryResultItem[];
}

export interface VerifiedReference {
  ref_id: string;
  category: string;
  title: string;
  authors_or_org: string;
  year?: number | null;
  identifier: string;
  url: string;
  license: string;
  commercial_use_status: string;
  verified_at?: string;
  notes?: string;
}

export interface ReferencesResponse {
  total: number;
  categories: Record<string, number> | string[];
  items: VerifiedReference[];
}

export interface ExperimentModeMetrics {
  mode: string;
  ndcg_at_5: number;
  mrr: number;
  recall_at_5: number;
  provenance_precision_at_5?: number;
  provenance_grounded_precision_at_5: number;
  epistemic_safety_rate: number;
  epistemic_safety_stress_rate?: number;
  mean_latency_ms?: number;
  p95_latency_ms?: number;
}

export interface GraphExperimentsResponse {
  experiment_name?: string;
  benchmark_name?: string;
  generated_at?: string;
  epistemic_status?: string;
  corpus?: {
    node_count: number;
    edge_count: number;
    query_count: number;
    epistemic_stress_query_count?: number;
    timing_repeats_per_query?: number;
  };
  architectures?: ExperimentModeMetrics[];
  summary_by_mode?: Record<string, ExperimentModeMetrics>;
  summary?: Record<string, ExperimentModeMetrics>;
  modes?: Record<string, ExperimentModeMetrics>;
  comparisons?: Record<string, Record<string, number>>;
  per_query_results?: Array<Record<string, unknown>>;
  methodology_notes?: {
    reproducibility?: string;
    limitations?: string;
  };
  plotly_figure?: PlotlyFigure;
}

// ─── Plotly Generic Spec ──────────────────────────────────────────────────────

export interface PlotlyFigure {
  data: Array<Record<string, unknown>>;
  layout?: Record<string, unknown>;
}

// ─── Sequence Data Infrastructure ─────────────────────────────────────────────

export interface SequenceRecordAnalytics {
  record_id: string;
  accession: string;
  database: string;
  description: string;
  organism: string;
  gene_name: string;
  metadata_kv?: Record<string, string>;
  alphabet: string;
  length: number;
  sequence_sha256: string;
  ambiguous_count: number;
  shannon_entropy: number;
  gc_percent: number | null;
  molecular_weight_da: number | null;
  aromaticity: number | null;
  instability_index: number | null;
  isoelectric_point: number | null;
  gravy: number | null;
  composition?: Record<string, number>;
}

export interface SequenceSummaryMetrics {
  total_residues: number;
  min_length: number;
  max_length: number;
  mean_length: number;
  median_length: number;
  mean_shannon_entropy: number;
  composition: Record<string, number>;
  mean_gc_percent: number | null;
  mean_molecular_weight_da: number | null;
  mean_gravy: number | null;
}

export interface DatasetValidationResponse {
  valid: boolean;
  detected_alphabet: string;
  record_count: number;
  duplicate_sequence_count: number;
  content_sha256: string;
  errors: string[];
  warnings: string[];
  summary_metrics: SequenceSummaryMetrics;
  records: SequenceRecordAnalytics[];
}

export interface DatasetSummaryItem {
  dataset_id: string;
  slug: string;
  name: string;
  description?: string;
  organism: string;
  source_uri?: string;
  source_license?: string;
  tags?: string[];
  version_count: number;
  latest_version_id?: string | null;
  latest_version_number?: number | null;
  latest_sha256?: string | null;
  latest_content_sha256?: string | null;
  latest_record_count?: number | null;
  detected_alphabet?: string | null;
  latest_alphabet?: string | null;
  latest_elsig_node_id?: string | null;
  latest_version?: DatasetVersionSummary | null;
  created_at?: string;
  updated_at?: string;
}

export interface DatasetVersionSummary {
  version_id: string;
  dataset_id: string;
  version_number: number;
  parent_version_id?: string | null;
  content_sha256: string;
  detected_alphabet: string;
  record_count: number;
  duplicate_sequence_count?: number;
  change_note: string;
  source_filename?: string;
  elsig_node_id?: string | null;
  created_at: string;
}

export interface DatasetVersionDetail extends DatasetVersionSummary {
  summary_metrics: SequenceSummaryMetrics;
  records: SequenceRecordAnalytics[];
  validation_warnings?: string[];
  charts?: {
    composition_bar?: PlotlyFigure;
    length_histogram?: PlotlyFigure;
    property_scatter?: PlotlyFigure;
  };
  plotly_figures?: {
    composition_bar?: PlotlyFigure;
    length_histogram?: PlotlyFigure;
    property_scatter?: PlotlyFigure;
  };
}

export interface ModifiedRecordDiff {
  record_id: string;
  old_length?: number;
  new_length?: number;
  length_delta?: number;
  old_sha256?: string;
  new_sha256?: string;
  old_alphabet?: string;
  new_alphabet?: string;
}

export interface DatasetDiffResponse {
  dataset_id?: string;
  from_version: string | DatasetVersionSummary;
  to_version: string | DatasetVersionSummary;
  content_changed?: boolean;
  added_ids: string[];
  removed_ids: string[];
  modified_ids: Array<string | ModifiedRecordDiff>;
  unchanged_count: number;
  metric_deltas: Record<string, number | null | { from?: number; to?: number; delta?: number }>;
}

export interface DatasetIngestResponse {
  dataset: DatasetSummaryItem;
  version: DatasetVersionSummary;
  validation: DatasetValidationResponse;
  elsig_node_id?: string | null;
}

// ─── Public RCSB PDB Structures & 3D Anatomy ──────────────────────────────────

export interface StructureChainDetail {
  chain: string;
  residue_count: number;
  min_resi: number;
  max_resi: number;
}

export interface StructureCatalogItem {
  structure_id: string;
  pdb_id: string;
  filename: string;
  file_size_kb: number;
  title: string;
  classification: string;
  deposition_date: string;
  conformation_note: string;
  chains: string[];
  chain_details: StructureChainDetail[];
  residue_count: number;
  atom_count: number;
  bfactor_stats: {
    min: number;
    median: number;
    max: number;
    mean: number;
  };
  hydropathy_mean_kd: number;
  bounding_box: {
    x_span_angstrom: number;
    y_span_angstrom: number;
    z_span_angstrom: number;
  } | null;
  linked_pathogen_id: string | null;
  source_url: string;
  license: string;
  epistemic_status: EpistemicStatus | string;
}

export interface StructureAnalysis extends StructureCatalogItem {
  domains: Array<{ name: string; start: number; end: number }>;
}

export interface StructureCatalogResponse {
  count: number;
  source_repository: string;
  license: string;
  structures: StructureCatalogItem[];
}

export interface StructureDistanceResponse {
  structure_id: string;
  residue_a: string;
  residue_b: string;
  distance_angstrom: number;
  coords_a: [number, number, number];
  coords_b: [number, number, number];
  epistemic_status: EpistemicStatus | string;
}

export type OrganKey = 'nasal' | 'lung' | 'gut' | 'cns' | 'liver';

export interface AnatomyOrganItem {
  organ: OrganKey;
  label: string;
  model_glb_path: string;
  expression_ntpm: Record<string, number>;
  top_expressed_genes: Array<{ gene: string; ntpm: number }>;
  mean_panel_ntpm: number;
}

export interface AnatomyGeneAnnotation {
  symbol: string;
  full_name: string;
  function: string;
}

export interface AnatomyTissuesResponse {
  epistemic_status: EpistemicStatus | string;
  provenance: {
    primary_sources: Array<{ name: string; url: string; license: string }>;
    validation_note: string;
  };
  organs: AnatomyOrganItem[];
  genes: AnatomyGeneAnnotation[];
  plotly_heatmap: PlotlyFigure;
}

// ─── Mathematical Computing & Numerical Simulation ────────────────────────────

export interface SimulationParamSpec {
  name?: string;
  label?: string;
  symbol?: string;
  default: number;
  min: number;
  max: number;
  step?: number;
  unit?: string;
  units?: string;
  description?: string;
}

export interface SimulationOutputMetricSpec {
  name: string;
  label?: string;
  units?: string;
  description?: string;
}

export interface SimulationSystemMeta {
  system_id: string;
  name: string;
  short_name?: string;
  domain?: string;
  description: string;
  latex_equations?: string[];
  equations_latex?: string | string[];
  equations_text?: string | string[];
  state_variables?: string[];
  parameters: Record<string, SimulationParamSpec> | SimulationParamSpec[];
  initial_conditions: Record<string, SimulationParamSpec | number> | SimulationParamSpec[];
  default_t_span: [number, number];
  default_output_metric?: string;
  default_method?: string;
  supported_methods?: string[];
  output_metrics?: Array<string | SimulationOutputMetricSpec>;
  validation_description?: string;
  validation_criterion?: string;
  validation_criteria?: string;
  references?: string[];
  epistemic_note?: string;
  is_non_biological?: boolean;
  non_biological_verification_system?: boolean;
}

export interface SimulationValidation {
  validation_type: string;
  max_abs_error: number | null;
  l2_rel_error: number | null;
  conservation_drift: number | null;
  passed: boolean;
  details: string;
}

export interface SimulationRunResponse {
  run_id: string;
  run_hash: string;
  system_id: string;
  label?: string;
  method: string;
  epistemic_status: EpistemicStatus | string;
  elapsed_ms: number;
  solver_stats: {
    nfev: number;
    njev?: number;
    status: number;
    success: boolean;
    message?: string;
  };
  t: number[];
  series: Record<string, number[]>;
  summary_metrics: Record<string, number>;
  validation: SimulationValidation;
  plotly_figures?: {
    trajectory?: PlotlyFigure;
    phase_portrait?: PlotlyFigure;
    error_or_energy?: PlotlyFigure;
  };
  elsig_node_id?: string | null;
  parameters?: Record<string, number>;
  initial_conditions?: Record<string, number>;
  rtol?: number;
  atol?: number;
  created_at?: string;
}

export interface SensitivityResponse {
  system_id?: string;
  output_metric?: string;
  baseline_output?: number;
  perturbation_frac?: number;
  n_samples_used?: number;
  total_evaluations?: number;
  oat_sensitivities?: Array<{
    parameter: string;
    symbol?: string;
    label?: string;
    elasticity?: number;
    low_value?: number;
    high_value?: number;
    delta_low?: number;
    delta_high?: number;
    delta_output?: number;
    swing?: number;
    normalized_sensitivity?: number;
  }>;
  sobol_indices?: Array<{
    parameter: string;
    symbol?: string;
    label?: string;
    S1?: number;
    ST?: number;
    S1_conf?: number;
    ST_conf?: number;
    interaction?: number;
    s1?: number;
    st?: number;
  }>;
  sweep_2d?: Record<string, unknown>;
  plotly_figures?: {
    tornado?: PlotlyFigure;
    sobol_bars?: PlotlyFigure;
    sweep_heatmap?: PlotlyFigure;
  };
  elapsed_ms?: number;
}

export interface ConvergenceRecord {
  method: string;
  rtol: number;
  atol?: number;
  max_abs_error: number | null;
  l2_rel_error: number | null;
  conservation_drift?: number | null;
  nfev: number;
  njev?: number;
  elapsed_ms: number;
  success?: boolean;
}

export interface ConvergenceResponse {
  system_id?: string;
  reference_type?: string;
  records: ConvergenceRecord[];
  method_summaries?: Array<{
    method: string;
    error_vs_rtol_slope?: number | null;
    empirical_order_vs_nfev?: number | null;
    tightest_rtol?: number | null;
    tightest_max_abs_error?: number | null;
    tightest_nfev?: number | null;
    tightest_elapsed_ms?: number | null;
  }>;
  plotly_figures?: {
    convergence_error_vs_tol?: PlotlyFigure;
    efficiency_error_vs_nfev?: PlotlyFigure;
  };
  elapsed_ms?: number;
}

// ─── Preserved Legacy EVEscape / PathoSim Types ───────────────────────────────

export type PathogenId =
  | 'sars2_spike'
  | 'flu_h1'
  | 'hiv_env'
  | 'lassa_gp'
  | 'nipah_g'
  | 'mtb_rpob_amr';

export interface LegacyPathogenMeta {
  id: PathogenId;
  name: string;
  short_name: string;
  organism: string;
  kind: 'viral' | 'bacterial_amr';
  uniprot_id: string;
  sequence_length: number;
  conformations: string[];
  default_conformation: string;
  key_receptors: string[];
  domains: Array<{ name: string; start: number; end: number }>;
}

export interface LegacyMutationDetail {
  mutation: string;
  wt: string;
  pos: number;
  mut: string;
  viability_score: number;
  escape_risk: number;
  evescape_raw: number;
  fold_mic: number;
  classification: string;
  is_threat: boolean;
  evidence_tags: string[];
}

export interface LegacyAnalyzedStrain {
  strain_id: string;
  description: string;
  pathogen: PathogenId;
  sequence_length: number;
  mutation_codes: string[];
  mutations: LegacyMutationDetail[];
  mutation_count: number;
  threat_mutation_count: number;
  strain_threat_score: number;
  strain_viability_score: number;
  strain_verdict: string;
  is_threat: boolean;
  epistatic_synergy_score: number;
  input_alphabet?: string;
  ode_preset?: {
    receptor_affinity: number;
    antibody_neutralization: number;
    escape_fraction: number;
    viability_factor: number;
    antibiotic_dose: number;
    fold_mic: number;
    organ_tropism: Record<string, number>;
  };
  tropism: {
    pathogen: string;
    organs: Array<{
      organ: OrganKey;
      label: string;
      wt_score: number;
      mutant_score: number;
      delta_pct: number;
    }>;
    pathway_profile: {
      tmprss2_share: number;
      ctsl_share: number;
      furin_charge_delta: number;
      ace2_delta_log10_kd: number;
      receptor_affinity_mult: number;
    };
    tropism_alerts: Array<{ severity: string; organ: string; title: string; detail: string }>;
  };
}

export interface LegacyFastaAnalyzeResponse {
  detected_pathogen: PathogenId;
  total_strains: number;
  threats_flagged: number;
  decoys_filtered: number;
  strains: LegacyAnalyzedStrain[];
}

export interface LegacyCountermeasureResponse {
  pathogen: string;
  durable_targets: Array<{
    id: string;
    name: string;
    start: number;
    end: number;
    sequence: string;
    modality: string;
    trap_score: number;
    escape_barrier_pct: number;
    fitness_constraint_pct: number;
    surface_exposure_pct: number;
    mutant_status: string;
  }>;
  spatial_cocktails: Array<{
    cocktail_size: number;
    label: string;
    targets: string[];
    min_3d_distance_angstrom: number;
    joint_escape_probability_pct: number;
    durable_barrier_pct: number;
  }>;
}

export interface LegacyOdeResponse {
  t_days: number[];
  wt_curves: Record<string, number[]>;
  mutant_curves: Record<string, number[]>;
  wt_immune: number[];
  mutant_immune: number[];
  wt_metrics: Record<string, { peak_log10: number; time_to_peak_days: number; auc_log10_days: number; clearance_day: number }>;
  mutant_metrics: Record<string, { peak_log10: number; time_to_peak_days: number; auc_log10_days: number; clearance_day: number }>;
  organ_peak_deltas: Record<string, number>;
  systemic_burden_delta_pct: number;
  msw?: {
    msw_status: string;
    sweep_parameter: string;
    selective_advantage: Record<string, number>;
    source_sink_alert: string | null;
    mutant_frequency_pct: Record<string, number[]>;
    msw_sweep: Array<{ pressure: number; wt_reff: number; mutant_reff: number; selective_advantage: number }>;
  };
}

export interface LegacyBenchmarksResponse {
  generated_at: string;
  esm2_backend: string;
  elapsed_sec: number;
  temporal_holdout_omicron: {
    n_pos: number;
    n_total: number;
    random_baseline: { auroc: number; auprc: number; recall_at_10pct: number; recall_at_20pct: number };
    esm2_only: { auroc: number; auprc: number; recall_at_10pct: number; recall_at_20pct: number };
    evescape_pre2020: { auroc: number; auprc: number; recall_at_10pct: number; recall_at_20pct: number };
    ensemble_pre_cutoff: { auroc: number; auprc: number; recall_at_10pct: number; recall_at_20pct: number };
    epifield_panel_meta_fusion?: { auroc: number; auprc: number; recall_at_10pct: number; recall_at_20pct: number } | null;
    roc_curves: {
      ensemble: Array<{ fpr: number; tpr: number }>;
      evescape: Array<{ fpr: number; tpr: number }>;
      esm2: Array<{ fpr: number; tpr: number }>;
      epifield?: Array<{ fpr: number; tpr: number }>;
    };
  };
  cross_assay_dms_transfer?: Array<{
    direction: string;
    n_pos: number;
    n_total: number;
    epifield_auroc: number;
    epifield_auprc: number;
    evescape_auroc: number;
    evescape_auprc: number;
  }>;
  amr_benchmark?: {
    benchmark: string;
    n_pos: number;
    n_total: number;
    model_auroc: number;
    model_auprc: number;
    model_recall_10pct: number;
    model_recall_20pct: number;
    random_auroc: number;
    random_recall_20pct: number;
  };
  dms_benchmarks: Array<{
    benchmark: string;
    n_pos: number;
    n_total: number;
    evescape_auroc: number;
    evescape_recall_20pct: number;
    random_auroc: number;
    lift_vs_random: number;
  }>;
  blind_fasta_benchmarks: Array<{
    benchmark: string;
    n_threats: number;
    n_decoys: number;
    auroc: number;
    precision: number;
    recall: number;
    f1: number;
  }>;
}
