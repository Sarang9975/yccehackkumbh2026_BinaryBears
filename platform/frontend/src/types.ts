export type PathogenId =
  | 'sars2_spike'
  | 'flu_h1'
  | 'hiv_env'
  | 'lassa_gp'
  | 'nipah_g'
  | 'mtb_rpob_amr';

export interface PathogenMeta {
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
  domains: { name: string; start: number; end: number }[];
}

export interface MutationDetail {
  mutation: string;
  wt: string;
  pos: number;
  mut: string;
  viability_score: number;
  escape_risk: number;
  grammaticality: number;
  semantic_change: number;
  entropy: number;
  evescape_raw: number;
  fitness_eve: number;
  accessibility_wcn: number;
  dissimilarity: number;
  ace2_binding_delta: number | null;
  fold_mic: number;
  classification:
    | 'CRITICAL_ESCAPE'
    | 'CRITICAL_AMR'
    | 'TROPISM_SHIFT'
    | 'ELEVATED_WATCH'
    | 'NEUTRAL_DECOY'
    | 'DELETERIOUS_DECOY';
  is_threat: boolean;
  evidence_tags: string[];
}

export interface EpistaticPair {
  pair: string;
  ca_distance_angstrom: number | null;
  synergy_type: string;
  note: string;
}

export interface OrganTropismItem {
  organ: 'nasal' | 'lung' | 'gut' | 'cns' | 'liver';
  label: string;
  wt_score: number;
  mutant_score: number;
  delta_pct: number;
  receptors: Record<string, number>;
}

export interface TropismResult {
  pathogen: string;
  organs: OrganTropismItem[];
  pathway_profile: {
    tmprss2_share: number;
    ctsl_share: number;
    furin_charge_wt: number;
    furin_charge_mut: number;
    furin_charge_delta: number;
    ace2_delta_log10_kd: number;
    receptor_affinity_mult: number;
  };
  tropism_alerts: {
    severity: 'critical' | 'warning';
    organ: string;
    title: string;
    detail: string;
  }[];
}

export interface OdePreset {
  receptor_affinity: number;
  antibody_neutralization: number;
  escape_fraction: number;
  viability_factor: number;
  antibiotic_dose: number;
  fold_mic: number;
  organ_tropism: Record<string, number>;
}

export interface AnalyzedStrain {
  strain_id: string;
  description: string;
  pathogen: PathogenId;
  sequence_length: number;
  mutation_codes: string[];
  mutations: MutationDetail[];
  mutation_count: number;
  threat_mutation_count: number;
  strain_threat_score: number;
  strain_viability_score: number;
  strain_verdict:
    | 'HIGH_THREAT'
    | 'MODERATE_WATCH'
    | 'NEUTRAL_DECOY'
    | 'DELETERIOUS_DECOY'
    | 'WILD_TYPE_REFERENCE';
  is_threat: boolean;
  epistatic_synergy_score: number;
  epistatic_delta_esm2: number;
  epistatic_pairs: EpistaticPair[];
  tropism: TropismResult;
  ode_preset: OdePreset;
}

export interface FastaAnalyzeResponse {
  detected_pathogen: PathogenId;
  total_strains: number;
  threats_flagged: number;
  decoys_filtered: number;
  strains: AnalyzedStrain[];
}

export interface OdeOrganMetrics {
  peak_log10: number;
  time_to_peak_days: number;
  auc_log10_days: number;
  clearance_day: number;
}

export interface OdeSimulationResponse {
  t_days: number[];
  wt_curves: Record<string, number[]>;
  mutant_curves: Record<string, number[]>;
  wt_immune: number[];
  mutant_immune: number[];
  wt_metrics: Record<string, OdeOrganMetrics>;
  mutant_metrics: Record<string, OdeOrganMetrics>;
  organ_peak_deltas: Record<string, number>;
  systemic_burden_delta_pct: number;
  msw?: {
    msw_status: string;
    sweep_parameter: string;
    selective_advantage: Record<string, number>;
    source_sink_alert: string | null;
    mutant_frequency_pct: Record<string, number[]>;
    wt_coinfection_curves: Record<string, number[]>;
    mutant_coinfection_curves: Record<string, number[]>;
    msw_sweep: {
      pressure: number;
      wt_reff: number;
      mutant_reff: number;
      selective_advantage: number;
    }[];
  };
}

export interface DurableTarget {
  id: string;
  name: string;
  start: number;
  end: number;
  center_pos: number;
  sequence: string;
  modality: string;
  trap_score: number;
  escape_barrier_pct: number;
  single_escape_prob: number;
  fitness_constraint_pct: number;
  surface_exposure_pct: number;
  mutant_status: '100% INTACT' | 'COMPROMISED';
  overlapping_mutations: number[];
}

export interface CountermeasureResponse {
  pathogen: string;
  durable_targets: DurableTarget[];
  spatial_cocktails: {
    cocktail_size: number;
    label: string;
    targets: string[];
    target_ranges: [number, number][];
    min_3d_distance_angstrom: number;
    joint_escape_probability_pct: number;
    durable_barrier_pct: number;
  }[];
  decoy_deimmunization_sites: {
    pos: number;
    wt: string;
    escape_propensity_pct: number;
    surface_exposure_pct: number;
    footprint_fraction: number;
    recommendation: string;
  }[];
  top_trap_residues: {
    pos: number;
    wt: string;
    trap_score: number;
    escape_norm: number;
    fitness_constraint_pct: number;
    surface_exposure_pct: number;
  }[];
}

export interface BenchmarksResponse {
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
      ensemble: { fpr: number; tpr: number }[];
      evescape: { fpr: number; tpr: number }[];
      esm2: { fpr: number; tpr: number }[];
      epifield?: { fpr: number; tpr: number }[];
    };
  };
  temporal_holdout_post_2021_11: {
    n_pos: number;
    n_total: number;
    random_baseline: { auroc: number; auprc: number; recall_at_10pct: number; recall_at_20pct: number };
    evescape_pre2020: { auroc: number; auprc: number; recall_at_10pct: number; recall_at_20pct: number };
    ensemble_pre_cutoff: { auroc: number; auprc: number; recall_at_10pct: number; recall_at_20pct: number };
  };
  dms_benchmarks: {
    benchmark: string;
    n_pos: number;
    n_total: number;
    evescape_auroc: number;
    evescape_recall_20pct: number;
    random_auroc: number;
    random_recall_20pct: number;
    lift_vs_random: number;
  }[];
  blind_fasta_benchmarks: {
    benchmark: string;
    n_threats: number;
    n_decoys: number;
    auroc: number;
    precision: number;
    recall: number;
    f1: number;
  }[];
  ode_sensitivity: {
    affinity_monotonic_increase: boolean;
    neutralization_monotonic_decrease: boolean;
    receptor_affinity_sweep: {
      receptor_affinity: number;
      nasal_peak_log10: number;
      lung_peak_log10: number;
      lung_auc: number;
    }[];
    antibody_neutralization_sweep: {
      antibody_neutralization: number;
      nasal_peak_log10: number;
      lung_peak_log10: number;
      lung_auc: number;
    }[];
  };
  eval_report_md: string;
}
