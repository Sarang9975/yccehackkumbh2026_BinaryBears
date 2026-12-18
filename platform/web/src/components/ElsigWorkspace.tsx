'use client';

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  BookMarked,
  ExternalLink,
  GitFork,
  Network,
  Plus,
  RefreshCw,
  Search,
  ShieldAlert,
  Sparkles,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { api } from '@/lib/api';
import {
  EPISTEMIC_META,
  NODE_TYPE_COLORS,
  RELATION_TYPE_COLORS,
  normalizeEpistemicStatus,
} from '@/lib/epistemic';
import type {
  EvidenceEdge,
  EvidenceNode,
  GraphExperimentsResponse,
  GraphOverview,
  GraphQueryResponse,
  NodeLineage,
  PlotlyFigure,
  ReferencesResponse,
  RetrievalMode,
  SystemHealth,
} from '@/lib/types';
import { EpistemicBadge, ProvenanceBadge } from './EpistemicBadge';
import { PlotlyChart } from './PlotlyChart';

type ElsigSubTab = 'graph' | 'retrieval' | 'experiments' | 'references';

interface ElsigWorkspaceProps {
  systemHealth: SystemHealth | null;
  focusedNodeId?: string | null;
  onClearFocusedNode?: () => void;
}

const EXAMPLE_QUERIES = [
  'provenance graph reproducibility FASTA versioning',
  'human tissue receptor expression pulmonary organ tropism severity forecast',
  'pre-cutoff Omicron temporal holdout viral escape structural basis WebGL',
  'scientific citation intent classification supporting contrasting evidence',
  'SciPy ODE numerical solver analytical verification sensitivity',
];

const LAYER_ORDER = [
  'document',
  'structure_asset',
  'dataset_version',
  'simulation_run',
  'observation',
  'annotation',
];

interface LayoutNode extends EvidenceNode {
  x: number;
  y: number;
}

function computeDeterministicGraphLayout(
  nodes: EvidenceNode[],
  edges: EvidenceEdge[]
): LayoutNode[] {
  if (nodes.length === 0) return [];
  // Group nodes cleanly into semantic horizontal bands by node_type and sort by degree
  const degree = new Map<string, number>();
  edges.forEach((e) => {
    degree.set(e.source_node_id, (degree.get(e.source_node_id) || 0) + 1);
    degree.set(e.target_node_id, (degree.get(e.target_node_id) || 0) + 1);
  });

  const buckets = new Map<string, EvidenceNode[]>();
  nodes.forEach((n) => {
    const key = LAYER_ORDER.includes(n.node_type) ? n.node_type : 'observation';
    const arr = buckets.get(key) || [];
    arr.push(n);
    buckets.set(key, arr);
  });

  const activeLayers = LAYER_ORDER.filter((k) => (buckets.get(k)?.length || 0) > 0);
  const width = 940;
  const height = 560;
  const padX = 76;
  const padY = 58;
  const layerGap =
    activeLayers.length > 1 ? (height - padY * 2) / (activeLayers.length - 1) : 0;

  const positioned: LayoutNode[] = [];
  activeLayers.forEach((layerKey, rowIdx) => {
    const rowNodes = (buckets.get(layerKey) || []).sort(
      (a, b) => (degree.get(b.node_id) || 0) - (degree.get(a.node_id) || 0)
    );
    const n = rowNodes.length;
    const stepX = n > 1 ? (width - padX * 2) / (n - 1) : 0;
    const yBase = activeLayers.length > 1 ? padY + rowIdx * layerGap : height / 2;

    rowNodes.forEach((node, colIdx) => {
      const x = n > 1 ? padX + colIdx * stepX : width / 2;
      // Subtle vertical stagger so horizontal edges between same-row nodes never collide
      const stagger = n > 3 ? (colIdx % 2 === 0 ? -12 : 12) : 0;
      positioned.push({
        ...node,
        x,
        y: yBase + stagger,
      });
    });
  });

  return positioned;
}

export const ElsigWorkspace: React.FC<ElsigWorkspaceProps> = ({
  systemHealth,
  focusedNodeId,
  onClearFocusedNode,
}) => {
  const [subTab, setSubTab] = useState<ElsigSubTab>('graph');

  const [overview, setOverview] = useState<GraphOverview | null>(null);
  const [loadingGraph, setLoadingGraph] = useState(true);
  const [graphError, setGraphError] = useState<string | null>(null);

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [lineage, setLineage] = useState<NodeLineage | null>(null);
  const [loadingLineage, setLoadingLineage] = useState(false);

  // Graph filter & zoom state
  const [typeFilter, setTypeFilter] = useState<string>('ALL');
  const [statusFilter, setStatusFilter] = useState<string>('ALL');
  const [zoom, setZoom] = useState<number>(1.0);

  // Retrieval Studio state
  const [queryText, setQueryText] = useState<string>(EXAMPLE_QUERIES[0]);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>('elsig_hybrid');
  const [includeIllustrative, setIncludeIllustrative] = useState<boolean>(true);
  const [queryResult, setQueryResult] = useState<GraphQueryResponse | null>(null);
  const [queryLoading, setQueryLoading] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);

  // Experiments & References state
  const [experiments, setExperiments] = useState<GraphExperimentsResponse | null>(null);
  const [loadingExp, setLoadingExp] = useState(false);
  const [references, setReferences] = useState<ReferencesResponse | null>(null);
  const [loadingRefs, setLoadingRefs] = useState(false);
  const [refCategory, setRefCategory] = useState<string>('ALL');
  const [refSearch, setRefSearch] = useState<string>('');

  // Create Node / Edge Modal state
  const [modalOpen, setModalOpen] = useState(false);
  const [modalMode, setModalMode] = useState<'node' | 'edge'>('node');
  const [newNodeType, setNewNodeType] = useState('observation');
  const [newTitle, setNewTitle] = useState('');
  const [newSummary, setNewSummary] = useState('');
  const [newStatus, setNewStatus] = useState('REQUIRES_VALIDATION');
  const [newConfidence, setNewConfidence] = useState(0.75);
  const [newSourceUri, setNewSourceUri] = useState('');
  const [newCitationKey, setNewCitationKey] = useState('');
  const [newLicense, setNewLicense] = useState('CC BY 4.0');

  const [edgeSource, setEdgeSource] = useState('');
  const [edgeTarget, setEdgeTarget] = useState('');
  const [edgeRelation, setEdgeRelation] = useState('SUPPORTED_BY');
  const [edgeWeight, setEdgeWeight] = useState(0.85);
  const [edgeRationale, setEdgeRationale] = useState('');
  const [submittingModal, setSubmittingModal] = useState(false);
  const [modalError, setModalError] = useState<string | null>(null);

  const loadGraphOverview = useCallback(async () => {
    setLoadingGraph(true);
    setGraphError(null);
    try {
      const data = await api.getGraphOverview();
      setOverview(data);
      if (data.nodes.length > 0) {
        setSelectedNodeId((prev) => prev || data.nodes[0].node_id);
        setEdgeSource((prev) => prev || data.nodes[0].node_id);
        setEdgeTarget((prev) => prev || (data.nodes[1]?.node_id || data.nodes[0].node_id));
      }
    } catch (err: any) {
      setGraphError(err?.message || 'Failed to load ELSIG provenance graph');
    } finally {
      setLoadingGraph(false);
    }
  }, []);

  useEffect(() => {
    void loadGraphOverview();
  }, [loadGraphOverview]);

  // Honor external focus requests (e.g. clicking ELSIG link from Datasets or Math Workbench)
  useEffect(() => {
    if (focusedNodeId) {
      setSubTab('graph');
      setSelectedNodeId(focusedNodeId);
      onClearFocusedNode?.();
    }
  }, [focusedNodeId, onClearFocusedNode]);

  // Load lineage when selectedNodeId changes
  useEffect(() => {
    if (!selectedNodeId) return;
    let cancelled = false;
    setLoadingLineage(true);
    api
      .getNodeLineage(selectedNodeId, 2)
      .then((res) => {
        if (!cancelled) setLineage(res);
      })
      .catch(() => {
        if (!cancelled) setLineage(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingLineage(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedNodeId]);

  // Execute retrieval query
  const runRetrieval = useCallback(
    async (q = queryText, mode = retrievalMode, incIll = includeIllustrative) => {
      if (!q.trim()) return;
      setQueryLoading(true);
      setQueryError(null);
      try {
        const res = await api.queryGraph({
          query: q.trim(),
          mode,
          top_k: 8,
          include_illustrative: incIll,
        });
        setQueryResult(res);
      } catch (err: any) {
        setQueryError(err?.message || 'Retrieval query failed');
      } finally {
        setQueryLoading(false);
      }
    },
    [queryText, retrievalMode, includeIllustrative]
  );

  // Lazy load Retrieval, Experiments, References when entering their sub-tabs
  useEffect(() => {
    if (subTab === 'retrieval' && !queryResult) {
      void runRetrieval();
    }
    if (subTab === 'experiments' && !experiments) {
      setLoadingExp(true);
      api
        .getExperiments()
        .then((res) => setExperiments(res))
        .catch(() => {})
        .finally(() => setLoadingExp(false));
    }
    if (subTab === 'references' && !references) {
      setLoadingRefs(true);
      api
        .getReferences()
        .then((res) => setReferences(res))
        .catch(() => {})
        .finally(() => setLoadingRefs(false));
    }
  }, [subTab, queryResult, experiments, references, runRetrieval]);

  // Filtered graph nodes & edges
  const filteredGraph = useMemo(() => {
    const allNodes = overview?.nodes || [];
    const allEdges = overview?.edges || [];
    const nodes = allNodes.filter((n) => {
      if (typeFilter !== 'ALL' && n.node_type !== typeFilter) return false;
      if (statusFilter !== 'ALL' && n.epistemic_status !== statusFilter) return false;
      return true;
    });
    const nodeSet = new Set(nodes.map((n) => n.node_id));
    const edges = allEdges.filter(
      (e) => nodeSet.has(e.source_node_id) && nodeSet.has(e.target_node_id)
    );
    const layoutNodes = computeDeterministicGraphLayout(nodes, edges);
    const posMap = new Map(layoutNodes.map((ln) => [ln.node_id, ln]));
    return { layoutNodes, edges, posMap };
  }, [overview, typeFilter, statusFilter]);

  // Build Plotly grouped bar chart for Experiments
  const experimentArchitectures = useMemo(() => {
    if (!experiments) return [];
    if (Array.isArray(experiments.architectures) && experiments.architectures.length > 0) {
      return experiments.architectures;
    }
    const mapObj = experiments.summary_by_mode || experiments.summary || experiments.modes;
    if (mapObj) {
      return Object.entries(mapObj).map(([k, v]) => ({ ...v, mode: v.mode || k }));
    }
    return [];
  }, [experiments]);

  const experimentsPlotlyFigure = useMemo<PlotlyFigure | null>(() => {
    if (experiments?.plotly_figure) return experiments.plotly_figure;
    if (experimentArchitectures.length === 0) return null;

    const metrics = [
      { key: 'ndcg_at_5', label: 'NDCG@5' },
      { key: 'mrr', label: 'MRR' },
      { key: 'recall_at_5', label: 'Recall@5' },
      { key: 'provenance_grounded_precision_at_5', label: 'Provenance Prec@5' },
      { key: 'epistemic_safety_rate', label: 'Epistemic Safety' },
      { key: 'epistemic_safety_stress_rate', label: 'Stress Safety' },
    ];
    const modeColors: Record<string, string> = {
      bm25: '#94a3b8',
      semantic_svd: '#f59e0b',
      elsig_hybrid: '#22d3ee',
    };

    return {
      data: experimentArchitectures.map((arch) => ({
        type: 'bar',
        name: arch.mode.toUpperCase(),
        x: metrics.map((m) => m.label),
        y: metrics.map((m) => {
          const val = (arch as unknown as Record<string, number | undefined>)[m.key];
          if (val !== undefined) return val;
          if (m.key === 'provenance_grounded_precision_at_5') {
            return arch.provenance_precision_at_5 ?? 0;
          }
          return 0;
        }),
        marker: { color: modeColors[arch.mode] || '#34d399' },
        hovertemplate: '<b>%{fullData.name}</b><br>%{x}: %{y:.4f}<extra></extra>',
      })),
      layout: {
        title: {
          text:
            experiments?.experiment_name ||
            'Architecture Comparison: BM25 vs Semantic SVD vs ELSIG Hybrid',
          font: { size: 13, color: '#e2e8f0' },
        },
        barmode: 'group',
        yaxis: { title: 'Score (0.0 – 1.0)', range: [0, 1.08] },
        margin: { l: 55, r: 20, t: 46, b: 56 },
      },
    };
  }, [experiments, experimentArchitectures]);

  const handleSubmitModal = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmittingModal(true);
    setModalError(null);
    try {
      if (modalMode === 'node') {
        const created = await api.createGraphNode({
          node_type: newNodeType,
          title: newTitle.trim(),
          summary: newSummary.trim(),
          epistemic_status: newStatus,
          confidence: newConfidence,
          uncertainty: Number((1 - newConfidence).toFixed(3)),
          source_uri: newSourceUri.trim(),
          citation_key: newCitationKey.trim(),
          license: newLicense.trim() || 'Unspecified',
        });
        setNewTitle('');
        setNewSummary('');
        setNewSourceUri('');
        setNewCitationKey('');
        await loadGraphOverview();
        setSelectedNodeId(created.node_id);
        setModalOpen(false);
      } else {
        await api.createGraphEdge({
          source_node_id: edgeSource,
          target_node_id: edgeTarget,
          relation_type: edgeRelation,
          weight: edgeWeight,
          rationale: edgeRationale.trim(),
        });
        setEdgeRationale('');
        await loadGraphOverview();
        setSelectedNodeId(edgeSource);
        setModalOpen(false);
      }
    } catch (err: any) {
      setModalError(err?.message || 'Failed to persist graph update');
    } finally {
      setSubmittingModal(false);
    }
  };

  const refCategories = useMemo(() => {
    if (!references?.categories) return [];
    if (Array.isArray(references.categories)) return references.categories;
    return Object.keys(references.categories);
  }, [references]);

  const filteredRefs = useMemo(() => {
    const items = references?.items || [];
    const q = refSearch.trim().toLowerCase();
    return items.filter((item) => {
      if (refCategory !== 'ALL' && item.category !== refCategory) return false;
      if (!q) return true;
      return (
        item.title.toLowerCase().includes(q) ||
        item.authors_or_org.toLowerCase().includes(q) ||
        item.identifier.toLowerCase().includes(q) ||
        item.license.toLowerCase().includes(q)
      );
    });
  }, [references, refCategory, refSearch]);

  const activeFocusId = hoveredNodeId || selectedNodeId;

  return (
    <div className="space-y-4 workspace-enter">
      {/* Header Row */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-cyan-400">
              W3C PROV-O Uncertainty-Aware Knowledge Architecture
            </span>
            <EpistemicBadge status="COMPUTATIONAL_VERIFIED" />
            <ProvenanceBadge source="ELSIG Hybrid Engine" license="Epistemic Gating Active" />
          </div>
          <h1 className="font-serif text-3xl text-slate-50 tracking-tight mt-1">
            Evidence-Linked Scientific Intelligence Graph (ELSIG)
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setModalError(null);
              setModalOpen(true);
            }}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/45 text-xs font-mono font-semibold text-cyan-100 active:scale-95 transition-all"
          >
            <Plus className="w-3.5 h-3.5" />
            Add Node / Edge
          </button>

          <div className="flex flex-wrap items-center gap-1 p-1 rounded-xl bg-[#0c101b] border border-white/[0.08]">
            {(
              [
                { id: 'graph', label: 'Evidence Graph', icon: Network },
                { id: 'retrieval', label: 'Retrieval Studio', icon: Search },
                { id: 'experiments', label: 'Experiments', icon: BarChart3 },
                { id: 'references', label: 'References', icon: BookMarked },
              ] as const
            ).map((t) => {
              const Icon = t.icon;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setSubTab(t.id)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono transition-all ${
                    subTab === t.id
                      ? 'bg-cyan-500/18 text-cyan-200 border border-cyan-400/35'
                      : 'text-slate-400 hover:text-slate-100 border border-transparent'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {t.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Platform Telemetry Overview KPI Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 font-mono tabular-nums">
        <div className="surface-card rounded-xl p-3">
          <div className="text-[9px] uppercase text-slate-500">Evidence Nodes</div>
          <div className="text-xl font-semibold text-cyan-300 mt-0.5">
            {overview?.stats?.node_count ?? systemHealth?.counts?.evidence_nodes ?? '—'}
          </div>
        </div>
        <div className="surface-card rounded-xl p-3">
          <div className="text-[9px] uppercase text-slate-500">PROV-O Edges</div>
          <div className="text-xl font-semibold text-sky-300 mt-0.5">
            {overview?.stats?.edge_count ?? systemHealth?.counts?.evidence_edges ?? '—'}
          </div>
        </div>
        <div className="surface-card rounded-xl p-3">
          <div className="text-[9px] uppercase text-slate-500">Provenance Grounded</div>
          <div className="text-xl font-semibold text-emerald-300 mt-0.5">
            {overview?.stats
              ? `${(overview.stats.provenance_grounded_ratio * 100).toFixed(1)}%`
              : '—'}
          </div>
        </div>
        <div className="surface-card rounded-xl p-3">
          <div className="text-[9px] uppercase text-slate-500">Mean Confidence</div>
          <div className="text-xl font-semibold text-slate-100 mt-0.5">
            {overview?.stats ? overview.stats.mean_confidence.toFixed(3) : '—'}
          </div>
        </div>
        <div className="surface-card rounded-xl p-3">
          <div className="text-[9px] uppercase text-slate-500">Dataset Versions</div>
          <div className="text-xl font-semibold text-violet-300 mt-0.5">
            {systemHealth?.counts?.dataset_versions ?? '—'}
          </div>
        </div>
        <div className="surface-card rounded-xl p-3">
          <div className="text-[9px] uppercase text-slate-500">Verified Refs</div>
          <div className="text-xl font-semibold text-amber-300 mt-0.5">
            {systemHealth?.counts?.verified_references ?? references?.total ?? '—'}
          </div>
        </div>
      </div>

      {/* SUB-TAB 1: INTERACTIVE EVIDENCE GRAPH + LINEAGE INSPECTOR */}
      {subTab === 'graph' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          {/* Left: Interactive SVG Evidence Network */}
          <div className="xl:col-span-8 surface-panel rounded-2xl p-3.5 flex flex-col space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <select
                  value={typeFilter}
                  onChange={(e) => setTypeFilter(e.target.value)}
                  className="px-2.5 py-1 rounded-lg bg-[#070b15] border border-white/[0.08] text-[11px] font-mono text-slate-300 outline-none"
                >
                  <option value="ALL">All Node Types</option>
                  {Object.entries(NODE_TYPE_COLORS).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v.label}
                    </option>
                  ))}
                </select>

                <select
                  value={statusFilter}
                  onChange={(e) => setStatusFilter(e.target.value)}
                  className="px-2.5 py-1 rounded-lg bg-[#070b15] border border-white/[0.08] text-[11px] font-mono text-slate-300 outline-none"
                >
                  <option value="ALL">All Epistemic Statuses</option>
                  {Object.keys(EPISTEMIC_META).map((st) => (
                    <option key={st} value={st}>
                      {st}
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.max(0.7, Number((z - 0.15).toFixed(2))))}
                  className="p-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-slate-300 hover:text-white"
                  title="Zoom Out"
                >
                  <ZoomOut className="w-3.5 h-3.5" />
                </button>
                <span className="text-[10px] font-mono text-slate-400 tabular-nums px-1.5">
                  {Math.round(zoom * 100)}%
                </span>
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.min(1.8, Number((z + 0.15).toFixed(2))))}
                  className="p-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-slate-300 hover:text-white"
                  title="Zoom In"
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => void loadGraphOverview()}
                  className="p-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-slate-300 hover:text-cyan-300 ml-1"
                  title="Refresh Graph"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            {graphError && (
              <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
                {graphError}
              </div>
            )}

            <div className="relative flex-1 min-h-[540px] rounded-xl bg-[#050811] border border-white/[0.06] overflow-auto tactical-grid">
              {loadingGraph ? (
                <div className="absolute inset-0 flex items-center justify-center text-xs font-mono text-cyan-400 animate-pulse">
                  LOADING W3C PROV-O EVIDENCE GRAPH...
                </div>
              ) : (
                <svg
                  viewBox="0 0 940 560"
                  className="w-full h-[540px]"
                  style={{
                    transform: `scale(${zoom})`,
                    transformOrigin: 'center center',
                    transition: 'transform 150ms ease-out',
                  }}
                >
                  <defs>
                    <marker
                      id="arrow-default"
                      viewBox="0 0 10 10"
                      refX="20"
                      refY="5"
                      markerWidth="5"
                      markerHeight="5"
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 1 L 10 5 L 0 9 z" fill="rgba(148,163,184,0.65)" />
                    </marker>
                    <marker
                      id="arrow-contra"
                      viewBox="0 0 10 10"
                      refX="20"
                      refY="5"
                      markerWidth="5.5"
                      markerHeight="5.5"
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 1 L 10 5 L 0 9 z" fill="#f43f5e" />
                    </marker>
                  </defs>

                  {/* Layer labels along left margin */}
                  {LAYER_ORDER.map((lt, idx) => {
                    const y = 58 + idx * ((560 - 116) / (LAYER_ORDER.length - 1));
                    return (
                      <text
                        key={lt}
                        x={10}
                        y={y + 3}
                        fill="rgba(148,163,184,0.35)"
                        fontSize={8.5}
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {lt.replace('_', ' ').toUpperCase()}
                      </text>
                    );
                  })}

                  {/* Directed PROV-O Edges */}
                  {filteredGraph.edges.map((edge) => {
                    const src = filteredGraph.posMap.get(edge.source_node_id);
                    const tgt = filteredGraph.posMap.get(edge.target_node_id);
                    if (!src || !tgt) return null;

                    const isContra = edge.relation_type === 'CONTRADICTED_BY';
                    const isIncident =
                      activeFocusId === edge.source_node_id ||
                      activeFocusId === edge.target_node_id;
                    const strokeColor =
                      RELATION_TYPE_COLORS[edge.relation_type] || '#64748b';
                    const mx = (src.x + tgt.x) / 2;
                    const my = (src.y + tgt.y) / 2 - (Math.abs(src.y - tgt.y) < 30 ? 22 : 0);

                    return (
                      <g key={edge.edge_id}>
                        <path
                          d={`M ${src.x} ${src.y} Q ${mx} ${my} ${tgt.x} ${tgt.y}`}
                          fill="none"
                          stroke={strokeColor}
                          strokeWidth={isIncident ? 2.1 : 1.05}
                          strokeDasharray={isContra ? '5 3' : undefined}
                          strokeOpacity={activeFocusId ? (isIncident ? 0.92 : 0.14) : 0.42}
                          markerEnd={isContra ? 'url(#arrow-contra)' : 'url(#arrow-default)'}
                        />
                        {isIncident && (
                          <text
                            x={mx}
                            y={my - 4}
                            textAnchor="middle"
                            fill={strokeColor}
                            fontSize={8}
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {edge.relation_type}
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {/* Nodes */}
                  {filteredGraph.layoutNodes.map((node) => {
                    const epStyle = EPISTEMIC_META[normalizeEpistemicStatus(node.epistemic_status)];
                    const ntStyle = NODE_TYPE_COLORS[node.node_type] || { hex: '#38bdf8' };
                    const isSelected = selectedNodeId === node.node_id;
                    const isHovered = hoveredNodeId === node.node_id;
                    const shortTitle =
                      node.title.length > 22 ? `${node.title.slice(0, 20)}…` : node.title;

                    return (
                      <g
                        key={node.node_id}
                        transform={`translate(${node.x}, ${node.y})`}
                        className="cursor-pointer"
                        onClick={() => setSelectedNodeId(node.node_id)}
                        onMouseEnter={() => setHoveredNodeId(node.node_id)}
                        onMouseLeave={() => setHoveredNodeId(null)}
                      >
                        {(isSelected || isHovered) && (
                          <circle
                            r={18}
                            fill={epStyle.hex}
                            fillOpacity={0.18}
                            stroke={epStyle.hex}
                            strokeWidth={1}
                            strokeOpacity={0.65}
                          />
                        )}
                        <circle
                          r={isSelected ? 11.5 : 9.5}
                          fill="#0c101b"
                          stroke={epStyle.hex}
                          strokeWidth={isSelected ? 2.8 : 2}
                        />
                        <circle r={4.2} fill={ntStyle.hex} />
                        <text
                          y={21}
                          textAnchor="middle"
                          fill={isSelected || isHovered ? '#f8fafc' : '#94a3b8'}
                          fontSize={8.5}
                          fontFamily="JetBrains Mono, monospace"
                          fontWeight={isSelected ? 600 : 400}
                        >
                          {shortTitle}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              )}
            </div>

            {/* Graph Legend */}
            <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-slate-400">
              <div className="flex flex-wrap items-center gap-3">
                {Object.entries(EPISTEMIC_META).map(([key, meta]) => (
                  <span key={key} className="inline-flex items-center gap-1">
                    <span
                      className="w-2 h-2 rounded-full"
                      style={{ backgroundColor: meta.hex }}
                    />
                    {meta.shortLabel}
                  </span>
                ))}
              </div>
              <span className="text-rose-300">--- CONTRADICTED_BY</span>
            </div>
          </div>

          {/* Right: Provenance Lineage Inspector */}
          <div className="xl:col-span-4 surface-panel rounded-2xl p-4 flex flex-col space-y-3 max-h-[640px] overflow-y-auto">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-mono uppercase tracking-wider text-cyan-400 flex items-center gap-1.5">
                <GitFork className="w-3.5 h-3.5" />
                Provenance Lineage Inspector
              </span>
              {lineage && (
                <span className="text-[10px] font-mono text-slate-400 tabular-nums">
                  Prop Conf: <strong className="text-cyan-300">{lineage.propagated_confidence.toFixed(3)}</strong>
                </span>
              )}
            </div>

            {loadingLineage ? (
              <div className="py-12 text-center text-xs font-mono text-cyan-400 animate-pulse">
                TRAVERSING 2-HOP PROV-O LINEAGE...
              </div>
            ) : lineage?.root_node ? (
              <>
                <div className="space-y-2 pb-3 border-b border-white/[0.08]">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <EpistemicBadge status={lineage.root_node.epistemic_status} />
                    <span className="px-2 py-0.5 rounded bg-white/[0.05] text-[10px] font-mono text-slate-300 uppercase">
                      {lineage.root_node.node_type}
                    </span>
                  </div>
                  <h2 className="text-base font-semibold text-slate-100 leading-snug">
                    {lineage.root_node.title}
                  </h2>
                  <div className="text-[10px] font-mono text-slate-500">
                    ID: {lineage.root_node.node_id}
                    {lineage.root_node.citation_key ? ` • Cite: ${lineage.root_node.citation_key}` : ''}
                  </div>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    {lineage.root_node.summary}
                  </p>

                  {/* Confidence & Uncertainty Bar */}
                  <div className="grid grid-cols-2 gap-2 pt-1 font-mono text-[10px] tabular-nums">
                    <div className="p-2 rounded-lg bg-[#070b15] border border-white/[0.06]">
                      <div className="text-slate-500">DIRECT CONFIDENCE</div>
                      <div className="text-sm text-emerald-300 font-semibold">
                        {(lineage.root_node.confidence * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="p-2 rounded-lg bg-[#070b15] border border-white/[0.06]">
                      <div className="text-slate-500">PROPAGATED CONF.</div>
                      <div className="text-sm text-cyan-300 font-semibold">
                        {(lineage.propagated_confidence * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>

                  {/* Provenance & License */}
                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <ProvenanceBadge
                      source={lineage.root_node.citation_key || 'Source'}
                      license={lineage.root_node.license}
                      url={lineage.root_node.source_uri || undefined}
                    />
                  </div>
                </div>

                {/* Epistemic Warnings */}
                {lineage.epistemic_warnings?.length > 0 && (
                  <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 space-y-1.5">
                    <div className="flex items-center gap-1.5 text-[10px] font-mono uppercase font-semibold text-rose-300">
                      <ShieldAlert className="w-3.5 h-3.5" />
                      Epistemic Warnings ({lineage.epistemic_warnings.length})
                    </div>
                    {lineage.epistemic_warnings.map((w, i) => (
                      <div key={i} className="text-[11px] text-rose-200 leading-relaxed">
                        • {w}
                      </div>
                    ))}
                  </div>
                )}

                {/* Upstream Provenance Hops */}
                <div className="space-y-1.5">
                  <div className="text-[10px] font-mono uppercase text-slate-400">
                    Upstream Supporting / Source Lineage ({lineage.upstream_nodes.length})
                  </div>
                  {lineage.upstream_nodes.length === 0 ? (
                    <div className="text-[11px] font-mono text-slate-500">Primary root artifact.</div>
                  ) : (
                    lineage.upstream_nodes.map((n) => (
                      <button
                        key={n.node_id}
                        type="button"
                        onClick={() => setSelectedNodeId(n.node_id)}
                        className="w-full text-left p-2 rounded-xl bg-[#070b15] hover:bg-[#111726] border border-white/[0.06] transition-colors"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-medium text-slate-200 truncate">
                            {n.title}
                          </span>
                          <EpistemicBadge status={n.epistemic_status} compact />
                        </div>
                      </button>
                    ))
                  )}
                </div>

                {/* Downstream Consumers */}
                <div className="space-y-1.5">
                  <div className="text-[10px] font-mono uppercase text-slate-400">
                    Downstream Derived Claims &amp; Runs ({lineage.downstream_nodes.length})
                  </div>
                  {lineage.downstream_nodes.length === 0 ? (
                    <div className="text-[11px] font-mono text-slate-500">Leaf evidence node.</div>
                  ) : (
                    lineage.downstream_nodes.map((n) => (
                      <button
                        key={n.node_id}
                        type="button"
                        onClick={() => setSelectedNodeId(n.node_id)}
                        className="w-full text-left p-2 rounded-xl bg-[#070b15] hover:bg-[#111726] border border-white/[0.06] transition-colors"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-medium text-slate-200 truncate">
                            {n.title}
                          </span>
                          <EpistemicBadge status={n.epistemic_status} compact />
                        </div>
                      </button>
                    ))
                  )}
                </div>
              </>
            ) : (
              <div className="py-12 text-center text-xs font-mono text-slate-500">
                Click any node in the graph to inspect its W3C PROV-O lineage, propagated confidence, and epistemic warnings.
              </div>
            )}
          </div>
        </div>
      )}

      {/* SUB-TAB 2: MULTI-MODE EVIDENCE RETRIEVAL STUDIO */}
      {subTab === 'retrieval' && (
        <div className="space-y-4">
          <div className="surface-panel rounded-2xl p-4 space-y-3">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void runRetrieval();
              }}
              className="flex flex-wrap items-center gap-2"
            >
              <div className="flex-1 min-w-[260px] flex items-center gap-2 px-3 py-2 rounded-xl bg-[#070b15] border border-white/[0.1] focus-within:border-cyan-400/50">
                <Search className="w-4 h-4 text-cyan-400 shrink-0" />
                <input
                  type="text"
                  value={queryText}
                  onChange={(e) => setQueryText(e.target.value)}
                  placeholder="Query verified literature, datasets, structures, simulations & claims..."
                  className="w-full bg-transparent text-sm text-slate-100 placeholder-slate-500 outline-none"
                />
              </div>
              <button
                type="submit"
                disabled={queryLoading}
                className="px-4 py-2 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/45 text-xs font-mono font-semibold text-cyan-100"
              >
                {queryLoading ? 'RETRIEVING...' : 'Execute Query'}
              </button>
            </form>

            <div className="flex flex-wrap items-center justify-between gap-3">
              {/* Retrieval Mode Switcher */}
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[10px] font-mono uppercase text-slate-400">
                  Retrieval Architecture:
                </span>
                {(
                  [
                    { id: 'elsig_hybrid', label: 'ELSIG Hybrid (Graph + Epistemic)' },
                    { id: 'semantic_svd', label: 'Semantic SVD' },
                    { id: 'bm25', label: 'Lexical BM25' },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      setRetrievalMode(m.id);
                      void runRetrieval(queryText, m.id, includeIllustrative);
                    }}
                    className={`px-2.5 py-1 rounded-lg text-[11px] font-mono border transition-all ${
                      retrievalMode === m.id
                        ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/45'
                        : 'bg-[#070b15] text-slate-400 border-white/[0.08] hover:text-slate-200'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              {/* Epistemic Safety Filter Toggle */}
              <label className="inline-flex items-center gap-2 cursor-pointer text-xs font-mono text-slate-300">
                <input
                  type="checkbox"
                  checked={includeIllustrative}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setIncludeIllustrative(next);
                    void runRetrieval(queryText, retrievalMode, next);
                  }}
                  className="accent-cyan-400"
                />
                <span>Include ILLUSTRATIVE_DEMO nodes</span>
              </label>
            </div>

            {/* Quick Example Research Queries */}
            <div className="flex flex-wrap items-center gap-1.5 pt-1">
              <span className="text-[10px] font-mono uppercase text-slate-500">Presets:</span>
              {EXAMPLE_QUERIES.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => {
                    setQueryText(q);
                    void runRetrieval(q, retrievalMode, includeIllustrative);
                  }}
                  className="px-2 py-0.5 rounded-md bg-white/[0.04] hover:bg-white/[0.09] border border-white/[0.06] text-[10px] text-slate-300 truncate max-w-[260px]"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>

          {queryError && (
            <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs font-mono text-rose-300">
              {queryError}
            </div>
          )}

          {queryResult && (
            <div className="space-y-2.5">
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-400 px-1">
                <span>
                  Mode: <strong className="text-cyan-300 uppercase">{queryResult.mode}</strong> •{' '}
                  {queryResult.results.length} ranked artifacts
                </span>
                <span className="tabular-nums">Latency: {queryResult.elapsed_ms.toFixed(2)} ms</span>
              </div>

              {queryResult.results.map((item, rank) => {
                const sc = item.score_components;
                return (
                  <div
                    key={item.node.node_id}
                    className="surface-panel rounded-2xl p-4 space-y-3 hover:border-cyan-500/30 transition-colors"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="space-y-1 flex-1 min-w-[260px]">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-mono text-xs font-semibold text-cyan-400 tabular-nums">
                            #{rank + 1}
                          </span>
                          <EpistemicBadge status={item.node.epistemic_status} compact />
                          <span className="px-1.5 py-0.5 rounded bg-white/[0.05] text-[10px] font-mono text-slate-400 uppercase">
                            {item.node.node_type}
                          </span>
                        </div>
                        <h3 className="text-sm font-semibold text-slate-100">{item.node.title}</h3>
                        <p className="text-xs text-slate-400 leading-relaxed">{item.node.summary}</p>
                      </div>

                      <div className="text-right shrink-0">
                        <div className="text-[9px] font-mono uppercase text-slate-500">Final Score</div>
                        <div className="text-2xl font-mono font-semibold text-cyan-300 tabular-nums">
                          {item.final_score.toFixed(3)}
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedNodeId(item.node.node_id);
                            setSubTab('graph');
                          }}
                          className="mt-1 inline-flex items-center gap-1 text-[10px] font-mono text-violet-300 hover:underline"
                        >
                          Inspect Lineage <ArrowRight className="w-3 h-3" />
                        </button>
                      </div>
                    </div>

                    {/* 4-Component Score Decomposition Bars */}
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 pt-2 border-t border-white/[0.06]">
                      {[
                        { label: 'Lexical BM25', val: sc.lexical_bm25, color: 'bg-sky-400' },
                        { label: 'Semantic SVD', val: sc.semantic_svd, color: 'bg-amber-400' },
                        { label: 'Graph Prop.', val: sc.graph_propagation, color: 'bg-cyan-400' },
                        {
                          label: 'Epistemic Mult.',
                          val: sc.epistemic_multiplier,
                          color: sc.epistemic_multiplier >= 0.85 ? 'bg-emerald-400' : 'bg-rose-400',
                        },
                      ].map((bar) => (
                        <div key={bar.label} className="space-y-1">
                          <div className="flex items-center justify-between text-[10px] font-mono tabular-nums">
                            <span className="text-slate-400">{bar.label}</span>
                            <span className="text-slate-200">{bar.val.toFixed(3)}</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-white/[0.07] overflow-hidden">
                            <div
                              className={`h-full rounded-full ${bar.color}`}
                              style={{ width: `${Math.min(100, Math.max(2, bar.val * 100))}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>

                    {/* Supporting & Contradicting Neighbors */}
                    {(item.supporting_neighbors.length > 0 ||
                      item.contradicting_neighbors.length > 0) && (
                      <div className="flex flex-wrap gap-2 text-[10px] font-mono pt-1">
                        {item.supporting_neighbors.slice(0, 3).map((nb) => (
                          <span
                            key={nb.node_id}
                            className="px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/25"
                          >
                            ✓ {nb.relation_type}: {nb.title.slice(0, 34)}
                          </span>
                        ))}
                        {item.contradicting_neighbors.map((nb) => (
                          <span
                            key={nb.node_id}
                            className="px-2 py-0.5 rounded bg-rose-500/12 text-rose-300 border border-rose-500/30"
                          >
                            ⚠ CONTRADICTED_BY: {nb.title.slice(0, 34)}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* SUB-TAB 3: ARCHITECTURE COMPARISON EXPERIMENTS */}
      {subTab === 'experiments' && (
        <div className="space-y-4">
          {loadingExp ? (
            <div className="surface-panel rounded-2xl p-12 text-center text-xs font-mono text-cyan-400 animate-pulse">
              LOADING REPRODUCIBLE ARCHITECTURE COMPARISON BENCHMARKS...
            </div>
          ) : experiments ? (
            <>
              <div className="surface-panel rounded-2xl p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">
                      {experiments.experiment_name || 'ELSIG Retrieval Architecture Comparison'}
                    </h2>
                    {experiments.corpus && (
                      <p className="text-[11px] font-mono text-slate-400 tabular-nums">
                        Corpus: {experiments.corpus.node_count} nodes • {experiments.corpus.edge_count} edges •{' '}
                        {experiments.corpus.query_count} annotated queries (
                        {experiments.corpus.epistemic_stress_query_count ?? 0} epistemic stress tests)
                      </p>
                    )}
                  </div>
                  <EpistemicBadge status={experiments.epistemic_status || 'COMPUTATIONAL_VERIFIED'} />
                </div>

                {experimentsPlotlyFigure && <PlotlyChart figure={experimentsPlotlyFigure} height={360} />}
              </div>

              <div className="surface-panel rounded-2xl p-4 overflow-x-auto">
                <table className="w-full text-left text-xs font-mono tabular-nums">
                  <thead className="text-[10px] uppercase text-slate-400 border-b border-white/[0.08]">
                    <tr>
                      <th className="py-2 pr-3">Architecture</th>
                      <th className="py-2 pr-3">NDCG@5</th>
                      <th className="py-2 pr-3">MRR</th>
                      <th className="py-2 pr-3">Recall@5</th>
                      <th className="py-2 pr-3">Prov. Prec@5</th>
                      <th className="py-2 pr-3">Epistemic Safety</th>
                      <th className="py-2 pr-3">Stress Safety</th>
                      <th className="py-2">Latency (ms)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05] text-slate-200">
                    {experimentArchitectures.map((arch) => (
                      <tr
                        key={arch.mode}
                        className={arch.mode === 'elsig_hybrid' ? 'bg-cyan-500/[0.07]' : ''}
                      >
                        <td className="py-2 pr-3 font-semibold text-cyan-300 uppercase">
                          {arch.mode}
                        </td>
                        <td className="py-2 pr-3">{arch.ndcg_at_5.toFixed(4)}</td>
                        <td className="py-2 pr-3">{arch.mrr.toFixed(4)}</td>
                        <td className="py-2 pr-3">{arch.recall_at_5.toFixed(4)}</td>
                        <td className="py-2 pr-3">
                          {(
                            arch.provenance_grounded_precision_at_5 ??
                            arch.provenance_precision_at_5 ??
                            0
                          ).toFixed(4)}
                        </td>
                        <td className="py-2 pr-3 text-emerald-300">
                          {(arch.epistemic_safety_rate * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 pr-3 text-amber-300">
                          {arch.epistemic_safety_stress_rate != null
                            ? `${(arch.epistemic_safety_stress_rate * 100).toFixed(1)}%`
                            : '—'}
                        </td>
                        <td className="py-2 text-slate-400">
                          {arch.mean_latency_ms != null ? `${arch.mean_latency_ms.toFixed(2)} ms` : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                {experiments.methodology_notes?.limitations && (
                  <div className="mt-4 p-3 rounded-xl bg-amber-500/8 border border-amber-500/25 text-[11px] text-amber-200/90 leading-relaxed flex items-start gap-2">
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                    <span>
                      <strong>Methodological Scope &amp; Limitations:</strong>{' '}
                      {experiments.methodology_notes.limitations}
                    </span>
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="surface-panel rounded-2xl p-10 text-center text-xs font-mono text-slate-500">
              Experiment benchmark data unavailable.
            </div>
          )}
        </div>
      )}

      {/* SUB-TAB 4: VERIFIED REFERENCE REGISTER */}
      {subTab === 'references' && (
        <div className="surface-panel rounded-2xl p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => setRefCategory('ALL')}
                className={`px-2.5 py-1 rounded-lg text-[10px] font-mono uppercase border ${
                  refCategory === 'ALL'
                    ? 'bg-cyan-500/18 text-cyan-200 border-cyan-400/40'
                    : 'bg-[#070b15] text-slate-400 border-white/[0.08]'
                }`}
              >
                All ({references?.total ?? 0})
              </button>
              {refCategories.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setRefCategory(cat)}
                  className={`px-2.5 py-1 rounded-lg text-[10px] font-mono uppercase border ${
                    refCategory === cat
                      ? 'bg-cyan-500/18 text-cyan-200 border-cyan-400/40'
                      : 'bg-[#070b15] text-slate-400 border-white/[0.08]'
                  }`}
                >
                  {cat.replace(/_/g, ' ')}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08]">
              <Search className="w-3.5 h-3.5 text-slate-400" />
              <input
                type="text"
                value={refSearch}
                onChange={(e) => setRefSearch(e.target.value)}
                placeholder="Search DOI, patent, platform, license..."
                className="bg-transparent text-xs font-mono text-slate-200 placeholder-slate-500 outline-none w-56"
              />
            </div>
          </div>

          {loadingRefs ? (
            <div className="py-10 text-center text-xs font-mono text-cyan-400 animate-pulse">
              LOADING VERIFIED REFERENCE REGISTER...
            </div>
          ) : (
            <div className="overflow-x-auto max-h-[540px] rounded-xl border border-white/[0.06] bg-[#070b15]">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-[#0c101b] text-[10px] font-mono uppercase text-slate-400 border-b border-white/[0.06]">
                  <tr>
                    <th className="px-3 py-2">Category</th>
                    <th className="px-3 py-2">Title &amp; Authors / Org</th>
                    <th className="px-3 py-2">Identifier</th>
                    <th className="px-3 py-2">License &amp; Commercial Status</th>
                    <th className="px-3 py-2">Link</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.04]">
                  {filteredRefs.map((ref) => (
                    <tr key={ref.ref_id} className="hover:bg-white/[0.03]">
                      <td className="px-3 py-2.5 font-mono text-[10px] uppercase text-cyan-300 whitespace-nowrap">
                        {ref.category.replace(/_/g, ' ')}
                        {ref.year ? <div className="text-slate-500">{ref.year}</div> : null}
                      </td>
                      <td className="px-3 py-2.5 max-w-md">
                        <div className="font-medium text-slate-100">{ref.title}</div>
                        <div className="text-[11px] text-slate-400">{ref.authors_or_org}</div>
                        {ref.notes && (
                          <div className="text-[10px] text-slate-500 mt-0.5 line-clamp-1">
                            {ref.notes}
                          </div>
                        )}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-slate-300 whitespace-nowrap">
                        {ref.identifier || '—'}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[10px]">
                        <div className="text-emerald-300">{ref.license}</div>
                        <div className="text-slate-400 mt-0.5">{ref.commercial_use_status}</div>
                      </td>
                      <td className="px-3 py-2.5">
                        <a
                          href={ref.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-white/[0.05] hover:bg-cyan-500/20 text-cyan-300 font-mono text-[10px]"
                        >
                          Open <ExternalLink className="w-3 h-3" />
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* ADD EVIDENCE NODE / PROV-O EDGE MODAL */}
      {modalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[#03050a]/80 backdrop-blur-md"
          onClick={() => setModalOpen(false)}
        >
          <div
            className="w-full max-w-xl rounded-2xl bg-[#0c101b] border border-white/[0.12] p-5 space-y-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h2 className="font-serif text-2xl text-slate-100">
                Persist Evidence Artifact to ELSIG
              </h2>
              <button
                type="button"
                onClick={() => setModalOpen(false)}
                className="p-1.5 rounded-lg bg-white/[0.05] text-slate-300 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex gap-1 p-1 rounded-xl bg-[#070b15] border border-white/[0.08]">
              <button
                type="button"
                onClick={() => setModalMode('node')}
                className={`flex-1 py-1.5 rounded-lg text-xs font-mono ${
                  modalMode === 'node'
                    ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/35'
                    : 'text-slate-400'
                }`}
              >
                + Evidence Node
              </button>
              <button
                type="button"
                onClick={() => setModalMode('edge')}
                className={`flex-1 py-1.5 rounded-lg text-xs font-mono ${
                  modalMode === 'edge'
                    ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/35'
                    : 'text-slate-400'
                }`}
              >
                + W3C PROV-O Edge
              </button>
            </div>

            <form onSubmit={handleSubmitModal} className="space-y-3">
              {modalMode === 'node' ? (
                <>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                        Node Type
                      </label>
                      <select
                        value={newNodeType}
                        onChange={(e) => setNewNodeType(e.target.value)}
                        className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                      >
                        <option value="observation">observation</option>
                        <option value="annotation">annotation</option>
                        <option value="document">document</option>
                        <option value="dataset_version">dataset_version</option>
                        <option value="structure_asset">structure_asset</option>
                        <option value="simulation_run">simulation_run</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                        Epistemic Status
                      </label>
                      <select
                        value={newStatus}
                        onChange={(e) => setNewStatus(e.target.value)}
                        className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                      >
                        {Object.keys(EPISTEMIC_META).map((st) => (
                          <option key={st} value={st}>
                            {st}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                      Title *
                    </label>
                    <input
                      required
                      type="text"
                      value={newTitle}
                      onChange={(e) => setNewTitle(e.target.value)}
                      placeholder="e.g., Independent replication of RBD escape contact distance"
                      className="w-full px-3 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs text-slate-100 outline-none focus:border-cyan-400/45"
                    />
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                      Summary / Evidence Claim
                    </label>
                    <textarea
                      rows={3}
                      value={newSummary}
                      onChange={(e) => setNewSummary(e.target.value)}
                      placeholder="Describe methodology, measurement conditions, or citation context..."
                      className="w-full px-3 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs text-slate-100 outline-none focus:border-cyan-400/45"
                    />
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[10px] font-mono">
                      <span className="text-slate-400 uppercase">Confidence Score</span>
                      <span className="text-cyan-300 tabular-nums">{newConfidence.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.05}
                      max={1.0}
                      step={0.05}
                      value={newConfidence}
                      onChange={(e) => setNewConfidence(Number(e.target.value))}
                      className="w-full lab-slider"
                    />
                  </div>

                  <div className="grid grid-cols-3 gap-2">
                    <input
                      type="text"
                      value={newSourceUri}
                      onChange={(e) => setNewSourceUri(e.target.value)}
                      placeholder="Source DOI / URL"
                      className="px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                    />
                    <input
                      type="text"
                      value={newCitationKey}
                      onChange={(e) => setNewCitationKey(e.target.value)}
                      placeholder="Citation Key"
                      className="px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                    />
                    <input
                      type="text"
                      value={newLicense}
                      onChange={(e) => setNewLicense(e.target.value)}
                      placeholder="License"
                      className="px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                    />
                  </div>
                </>
              ) : (
                <>
                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                      Source Node
                    </label>
                    <select
                      value={edgeSource}
                      onChange={(e) => setEdgeSource(e.target.value)}
                      className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                    >
                      {(overview?.nodes || []).map((n) => (
                        <option key={n.node_id} value={n.node_id}>
                          {n.title.slice(0, 56)} ({n.node_id})
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                      W3C PROV-O Relation Type
                    </label>
                    <select
                      value={edgeRelation}
                      onChange={(e) => setEdgeRelation(e.target.value)}
                      className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-cyan-200 outline-none"
                    >
                      {Object.keys(RELATION_TYPE_COLORS).map((rel) => (
                        <option key={rel} value={rel}>
                          {rel}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                      Target Node
                    </label>
                    <select
                      value={edgeTarget}
                      onChange={(e) => setEdgeTarget(e.target.value)}
                      className="w-full px-2.5 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                    >
                      {(overview?.nodes || []).map((n) => (
                        <option key={n.node_id} value={n.node_id}>
                          {n.title.slice(0, 56)} ({n.node_id})
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[10px] font-mono">
                      <span className="text-slate-400 uppercase">Edge Weight</span>
                      <span className="text-cyan-300 tabular-nums">{edgeWeight.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={1.0}
                      step={0.05}
                      value={edgeWeight}
                      onChange={(e) => setEdgeWeight(Number(e.target.value))}
                      className="w-full lab-slider"
                    />
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                      Provenance Rationale
                    </label>
                    <input
                      type="text"
                      value={edgeRationale}
                      onChange={(e) => setEdgeRationale(e.target.value)}
                      placeholder="Explain why source relates to target..."
                      className="w-full px-3 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs text-slate-100 outline-none"
                    />
                  </div>
                </>
              )}

              {modalError && (
                <div className="p-2.5 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
                  {modalError}
                </div>
              )}

              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setModalOpen(false)}
                  className="px-3.5 py-2 rounded-xl bg-white/[0.05] text-xs font-mono text-slate-300"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={submittingModal}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/45 text-xs font-mono font-semibold text-cyan-100"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  {submittingModal ? 'PERSISTING...' : 'Commit to Live Graph'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};
