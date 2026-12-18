import type {
  AnatomyTissuesResponse,
  ConvergenceResponse,
  DatasetDiffResponse,
  DatasetIngestResponse,
  DatasetSummaryItem,
  DatasetValidationResponse,
  DatasetVersionDetail,
  DatasetVersionSummary,
  EvidenceEdge,
  EvidenceNode,
  GraphExperimentsResponse,
  GraphOverview,
  GraphQueryResponse,
  LegacyBenchmarksResponse,
  LegacyCountermeasureResponse,
  LegacyFastaAnalyzeResponse,
  LegacyOdeResponse,
  LegacyPathogenMeta,
  LicenseAuditItem,
  NodeLineage,
  ReferencesResponse,
  RetrievalMode,
  SensitivityResponse,
  SimulationRunResponse,
  SimulationSystemMeta,
  StructureAnalysis,
  StructureCatalogResponse,
  StructureDistanceResponse,
  SystemHealth,
} from './types';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    cache: 'no-store',
  });
  if (!res.ok) {
    let detail = '';
    try {
      const text = await res.text();
      try {
        const parsed = JSON.parse(text);
        detail = parsed?.detail || text;
      } catch {
        detail = text;
      }
    } catch {
      detail = res.statusText;
    }
    throw new Error(`HTTP ${res.status}: ${detail || 'Request failed'}`);
  }
  return res.json() as Promise<T>;
}

async function requestText(url: string): Promise<string> {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.text();
}

export const api = {
  // ─── System ─────────────────────────────────────────────────────────────────
  getSystemHealth: () => requestJson<SystemHealth>('/api/v1/system/health'),

  getLicenseAudit: async (): Promise<LicenseAuditItem[]> => {
    const raw = await requestJson<LicenseAuditItem[] | { items?: LicenseAuditItem[]; assets?: LicenseAuditItem[] }>(
      '/api/v1/system/license-audit'
    );
    if (Array.isArray(raw)) return raw;
    return raw.items || raw.assets || [];
  },

  // ─── ELSIG Research Graph ───────────────────────────────────────────────────
  getGraphOverview: () => requestJson<GraphOverview>('/api/v1/graph/overview'),

  getNodeLineage: (nodeId: string, depth = 2) =>
    requestJson<NodeLineage>(`/api/v1/graph/nodes/${encodeURIComponent(nodeId)}/lineage?depth=${depth}`),

  createGraphNode: (payload: {
    node_id?: string;
    node_type: string;
    title: string;
    summary: string;
    epistemic_status: string;
    confidence: number;
    uncertainty?: number;
    source_uri?: string;
    citation_key?: string;
    license?: string;
    artifact_ref_id?: string;
    metadata?: Record<string, unknown>;
  }) =>
    requestJson<EvidenceNode>('/api/v1/graph/nodes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  createGraphEdge: (payload: {
    source_node_id: string;
    target_node_id: string;
    relation_type: string;
    weight?: number;
    rationale?: string;
  }) =>
    requestJson<EvidenceEdge>('/api/v1/graph/edges', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  queryGraph: (payload: {
    query: string;
    mode: RetrievalMode;
    top_k?: number;
    include_illustrative?: boolean;
  }) =>
    requestJson<GraphQueryResponse>('/api/v1/graph/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  getReferences: () => requestJson<ReferencesResponse>('/api/v1/graph/references'),

  getExperiments: () => requestJson<GraphExperimentsResponse>('/api/v1/graph/experiments'),

  // ─── Sequence Data Infrastructure ───────────────────────────────────────────
  listDatasets: async (): Promise<DatasetSummaryItem[]> => {
    const raw = await requestJson<DatasetSummaryItem[] | { datasets?: DatasetSummaryItem[]; items?: DatasetSummaryItem[] }>(
      '/api/v1/datasets'
    );
    if (Array.isArray(raw)) return raw;
    return raw.datasets || raw.items || [];
  },

  validateFasta: (fasta_text: string, alphabet_hint = 'auto') =>
    requestJson<DatasetValidationResponse>('/api/v1/datasets/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fasta_text, alphabet_hint }),
    }),

  ingestDataset: (payload: {
    name?: string;
    title?: string;
    description?: string;
    organism?: string;
    source_uri?: string;
    source_license?: string;
    license?: string;
    change_note?: string;
    parent_dataset_id?: string | null;
    fasta_text: string;
    alphabet_hint?: string;
  }) =>
    requestJson<DatasetIngestResponse>('/api/v1/datasets/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  ingestDatasetFile: async (formData: FormData): Promise<DatasetIngestResponse> =>
    requestJson<DatasetIngestResponse>('/api/v1/datasets/ingest-file', {
      method: 'POST',
      body: formData,
    }),

  getDatasetVersions: async (datasetId: string): Promise<DatasetVersionSummary[]> => {
    const raw = await requestJson<
      DatasetVersionSummary[] | { versions?: DatasetVersionSummary[]; items?: DatasetVersionSummary[] }
    >(`/api/v1/datasets/${encodeURIComponent(datasetId)}/versions`);
    if (Array.isArray(raw)) return raw;
    return raw.versions || raw.items || [];
  },

  getDatasetVersionDetail: (datasetId: string, versionId: string) =>
    requestJson<DatasetVersionDetail>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/versions/${encodeURIComponent(versionId)}`
    ),

  diffDatasetVersions: (datasetId: string, fromVersion: string, toVersion: string) =>
    requestJson<DatasetDiffResponse>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/diff?from_version=${encodeURIComponent(
        fromVersion
      )}&to_version=${encodeURIComponent(toVersion)}`
    ),

  getDatasetRoCrate: (datasetId: string, versionId: string) =>
    requestJson<Record<string, unknown>>(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/versions/${encodeURIComponent(versionId)}/rocrate`
    ),

  // ─── Structures & Anatomy ───────────────────────────────────────────────────
  getStructures: () => requestJson<StructureCatalogResponse>('/api/v1/structures'),

  getStructureAnalysis: (structureId: string) =>
    requestJson<StructureAnalysis>(`/api/v1/structures/${encodeURIComponent(structureId)}/analysis`),

  getStructurePdb: (
    structureId: string,
    mode: 'bfactor' | 'hydropathy' | 'chain' | 'evescape' | 'trap' = 'bfactor'
  ) =>
    requestText(
      `/api/v1/structures/${encodeURIComponent(structureId)}/pdb?mode=${encodeURIComponent(mode)}`
    ),

  measureStructureDistance: (
    structureId: string,
    payload: { chain_a: string; resi_a: number; chain_b: string; resi_b: number }
  ) =>
    requestJson<StructureDistanceResponse>(
      `/api/v1/structures/${encodeURIComponent(structureId)}/distance`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ),

  getAnatomyTissues: () => requestJson<AnatomyTissuesResponse>('/api/v1/anatomy/tissues'),

  // ─── Mathematical Computing Workbench ───────────────────────────────────────
  getSimulationSystems: async (): Promise<SimulationSystemMeta[]> => {
    const raw = await requestJson<
      SimulationSystemMeta[] | { systems?: SimulationSystemMeta[] | Record<string, SimulationSystemMeta> }
    >('/api/v1/simulations/systems');
    if (Array.isArray(raw)) return raw;
    if (Array.isArray(raw.systems)) return raw.systems;
    if (raw.systems && typeof raw.systems === 'object') return Object.values(raw.systems);
    return [];
  },

  runSimulation: (payload: {
    system_id: string;
    parameters: Record<string, number>;
    initial_conditions: Record<string, number>;
    t_span: [number, number];
    n_points: number;
    method: string;
    rtol: number;
    atol: number;
    persist: boolean;
    label?: string;
  }) =>
    requestJson<SimulationRunResponse>('/api/v1/simulations/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  runSensitivity: (payload: {
    system_id: string;
    base_parameters: Record<string, number>;
    initial_conditions: Record<string, number>;
    t_span: [number, number];
    output_metric?: string;
    perturbation_frac?: number;
    n_samples?: number;
    sweep_params?: [string, string];
    sweep_grid_size?: number;
  }) =>
    requestJson<SensitivityResponse>('/api/v1/simulations/sensitivity', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  runConvergence: (payload: {
    system_id: string;
    parameters: Record<string, number>;
    initial_conditions: Record<string, number>;
    t_span: [number, number];
    methods: string[];
    tolerances: number[];
  }) =>
    requestJson<ConvergenceResponse>('/api/v1/simulations/convergence', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  listSimulationRuns: async (): Promise<SimulationRunResponse[]> => {
    const raw = await requestJson<
      SimulationRunResponse[] | { runs?: SimulationRunResponse[]; items?: SimulationRunResponse[] }
    >('/api/v1/simulations/runs');
    if (Array.isArray(raw)) return raw;
    return raw.runs || raw.items || [];
  },

  getSimulationRun: (runId: string) =>
    requestJson<SimulationRunResponse>(`/api/v1/simulations/runs/${encodeURIComponent(runId)}`),

  // ─── Preserved Legacy EVEscape / PathoSim Endpoints ─────────────────────────
  legacyGetPathogens: () => requestJson<LegacyPathogenMeta[]>('/api/pathogens'),

  legacyGetSampleFasta: (kind: 'sars2' | 'mtb_amr' | 'flu_h1' | 'hiv_env') =>
    requestJson<{ kind: string; pathogen: string; filename: string; fasta_text: string }>(
      `/api/sample-fasta/${kind}`
    ),

  legacyAnalyzeFasta: (fasta_text: string, pathogen = 'auto') =>
    requestJson<LegacyFastaAnalyzeResponse>('/api/analyze-fasta', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fasta_text, pathogen }),
    }),

  legacyAnalyzeFastaFile: (file: File, pathogen = 'auto') => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('pathogen', pathogen);
    return requestJson<LegacyFastaAnalyzeResponse>('/api/analyze-fasta-file', {
      method: 'POST',
      body: fd,
    });
  },

  legacySimulateOde: (payload: {
    receptor_affinity: number;
    antibody_neutralization: number;
    escape_fraction: number;
    viability_factor: number;
    preexisting_immunity?: number;
    inoculum_log10?: number;
    antibiotic_dose: number;
    fold_mic: number;
    organ_tropism?: Record<string, number>;
    duration_days?: number;
    include_msw?: boolean;
  }) =>
    requestJson<LegacyOdeResponse>('/api/simulate-ode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  legacyGetStructurePdb: (pathogen: string, mode: 'escape' | 'trap' = 'escape', conformation?: string) => {
    const q = new URLSearchParams({ mode });
    if (conformation) q.set('conformation', conformation);
    return requestText(`/api/structure/${encodeURIComponent(pathogen)}/pdb?${q.toString()}`);
  },

  legacyGetBenchmarks: () => requestJson<LegacyBenchmarksResponse>('/api/benchmarks'),

  legacyGetCountermeasures: (pathogen: string, mutations: string[] = []) => {
    const q = mutations.length > 0 ? `?mutations=${encodeURIComponent(mutations.join(','))}` : '';
    return requestJson<LegacyCountermeasureResponse>(`/api/countermeasures/${encodeURIComponent(pathogen)}${q}`);
  },
};
