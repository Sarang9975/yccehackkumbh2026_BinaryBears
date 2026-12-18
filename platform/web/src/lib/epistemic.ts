export type EpistemicStatus =
  | 'EXPERIMENTAL_VALIDATED'
  | 'LITERATURE_REPORTED'
  | 'COMPUTATIONAL_VERIFIED'
  | 'ILLUSTRATIVE_DEMO'
  | 'REQUIRES_VALIDATION';

export interface EpistemicStyle {
  label: string;
  shortLabel: string;
  description: string;
  badgeClass: string;
  dotClass: string;
  hex: string;
}

export const EPISTEMIC_META: Record<EpistemicStatus, EpistemicStyle> = {
  EXPERIMENTAL_VALIDATED: {
    label: 'EXPERIMENTAL VALIDATED',
    shortLabel: 'EXP VALIDATED',
    description: 'Directly measured in peer-reviewed experimental assays or deposited crystal/cryo-EM structures.',
    badgeClass: 'bg-emerald-500/12 text-emerald-300 border-emerald-500/30',
    dotClass: 'bg-emerald-400',
    hex: '#10b981',
  },
  COMPUTATIONAL_VERIFIED: {
    label: 'COMPUTATIONAL VERIFIED',
    shortLabel: 'COMP VERIFIED',
    description: 'Numerical computation verified against an exact analytical solution, conservation law, or deterministic hash.',
    badgeClass: 'bg-cyan-500/12 text-cyan-300 border-cyan-500/30',
    dotClass: 'bg-cyan-400',
    hex: '#22d3ee',
  },
  LITERATURE_REPORTED: {
    label: 'LITERATURE REPORTED',
    shortLabel: 'LIT REPORTED',
    description: 'Curated from published peer-reviewed studies, patents, or public consensus reference atlases with verifiable DOI/URL.',
    badgeClass: 'bg-amber-500/12 text-amber-300 border-amber-500/30',
    dotClass: 'bg-amber-400',
    hex: '#f59e0b',
  },
  REQUIRES_VALIDATION: {
    label: 'REQUIRES VALIDATION',
    shortLabel: 'REQ VALIDATION',
    description: 'Derived computational hypothesis or cross-source synthesis requiring prospective experimental validation.',
    badgeClass: 'bg-orange-500/12 text-orange-300 border-orange-500/30',
    dotClass: 'bg-orange-400',
    hex: '#fb923c',
  },
  ILLUSTRATIVE_DEMO: {
    label: 'ILLUSTRATIVE DEMO',
    shortLabel: 'ILLUSTRATIVE',
    description: 'Synthetic, heuristic, or pedagogical demonstration output — never misrepresented as experimental evidence.',
    badgeClass: 'bg-rose-500/12 text-rose-300 border-rose-500/35',
    dotClass: 'bg-rose-400',
    hex: '#f43f5e',
  },
};

export function normalizeEpistemicStatus(raw?: string | null): EpistemicStatus {
  const key = (raw || '').toUpperCase().trim() as EpistemicStatus;
  if (key in EPISTEMIC_META) return key;
  return 'REQUIRES_VALIDATION';
}

export const NODE_TYPE_COLORS: Record<string, { label: string; hex: string; pillClass: string }> = {
  document: {
    label: 'Document',
    hex: '#f59e0b',
    pillClass: 'bg-amber-500/12 text-amber-300 border-amber-500/30',
  },
  dataset_version: {
    label: 'Dataset Version',
    hex: '#38bdf8',
    pillClass: 'bg-sky-500/12 text-sky-300 border-sky-500/30',
  },
  structure_asset: {
    label: '3D Structure',
    hex: '#10b981',
    pillClass: 'bg-emerald-500/12 text-emerald-300 border-emerald-500/30',
  },
  simulation_run: {
    label: 'Simulation Run',
    hex: '#22d3ee',
    pillClass: 'bg-cyan-500/12 text-cyan-300 border-cyan-500/30',
  },
  observation: {
    label: 'Observation',
    hex: '#a78bfa',
    pillClass: 'bg-violet-500/12 text-violet-300 border-violet-500/30',
  },
  annotation: {
    label: 'Annotation',
    hex: '#f472b6',
    pillClass: 'bg-pink-500/12 text-pink-300 border-pink-500/30',
  },
};

export const RELATION_TYPE_COLORS: Record<string, string> = {
  DERIVED_FROM: '#38bdf8',
  SUPPORTED_BY: '#10b981',
  CONTRADICTED_BY: '#f43f5e',
  USES_DATASET: '#60a5fa',
  USES_STRUCTURE: '#2dd4bf',
  GENERATED_BY_SIMULATION: '#22d3ee',
  CITES: '#f59e0b',
  ANNOTATES: '#c084fc',
};
