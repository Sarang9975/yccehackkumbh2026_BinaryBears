import type {
  BenchmarksResponse,
  CountermeasureResponse,
  FastaAnalyzeResponse,
  OdeSimulationResponse,
  PathogenMeta,
  TropismResult,
} from './types';

const API_BASE = '/api';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`API ${res.status}: ${txt}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    requestJson<{ status: string; esm2_mode: string; esm2_model: string; device: string; pathogens_loaded: number }>(
      '/health'
    ),

  getPathogens: () => requestJson<PathogenMeta[]>('/pathogens'),

  getSampleFasta: (kind: 'sars2' | 'mtb_amr') =>
    requestJson<{ kind: string; pathogen: string; filename: string; fasta_text: string }>(`/sample-fasta/${kind}`),

  analyzeFasta: (fasta_text: string, pathogen = 'auto') =>
    requestJson<FastaAnalyzeResponse>('/analyze-fasta', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fasta_text, pathogen }),
    }),

  analyzeFastaFile: async (file: File, pathogen = 'auto'): Promise<FastaAnalyzeResponse> => {
    const form = new FormData();
    form.append('file', file);
    form.append('pathogen', pathogen);
    const res = await fetch(`${API_BASE}/analyze-fasta-file`, { method: 'POST', body: form });
    if (!res.ok) throw new Error(await res.text());
    return res.json() as Promise<FastaAnalyzeResponse>;
  },

  getTopMutations: (pathogen: string, limit = 120) =>
    requestJson<{ pathogen: string; mutations: any[] }>(`/mutations/${pathogen}?limit=${limit}`),

  computeTropism: (pathogen: string, mutations: string[], viability_factor = 1.0) =>
    requestJson<TropismResult>('/tropism', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pathogen, mutations, viability_factor }),
    }),

  simulateOde: (params: {
    receptor_affinity: number;
    antibody_neutralization: number;
    escape_fraction: number;
    viability_factor: number;
    preexisting_immunity: number;
    inoculum_log10: number;
    antibiotic_dose: number;
    fold_mic: number;
    organ_tropism: Record<string, number>;
    duration_days: number;
    include_msw: boolean;
  }) =>
    requestJson<OdeSimulationResponse>('/simulate-ode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    }),

  getCountermeasures: (pathogen: string, mutations: string[] = []) => {
    const q = mutations.length > 0 ? `?mutations=${encodeURIComponent(mutations.join(','))}` : '';
    return requestJson<CountermeasureResponse>(`/countermeasures/${pathogen}${q}`);
  },

  getStructurePdb: async (pathogen: string, mode: 'escape' | 'trap', conformation?: string) => {
    const params = new URLSearchParams({ mode });
    if (conformation) params.set('conformation', conformation);
    const res = await fetch(`${API_BASE}/structure/${pathogen}/pdb?${params.toString()}`);
    if (!res.ok) throw new Error(await res.text());
    return res.text();
  },

  getBenchmarks: () => requestJson<BenchmarksResponse>('/benchmarks'),
};
