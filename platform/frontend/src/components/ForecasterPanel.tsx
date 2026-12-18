import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  FileUp,
  FlaskConical,
  Layers,
  ShieldAlert,
  Sparkles,
  Upload,
} from 'lucide-react';
import {
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { AnalyzedStrain, FastaAnalyzeResponse, PathogenId, PathogenMeta } from '../types';

interface Props {
  pathogen: PathogenId;
  pathogens: PathogenMeta[];
  fastaText: string;
  setFastaText: (val: string) => void;
  analysisResult: FastaAnalyzeResponse | null;
  selectedStrain: AnalyzedStrain | null;
  loading: boolean;
  onLoadSample: (kind: 'sars2' | 'mtb_amr') => void;
  onRunAnalysis: (overrideText?: string) => void;
  onUploadFile: (file: File) => void;
  onSelectStrain: (strain: AnalyzedStrain, goToTab?: string) => void;
}

const VERDICT_STYLE: Record<string, string> = {
  HIGH_THREAT: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  MODERATE_WATCH: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  NEUTRAL_DECOY: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/25',
  DELETERIOUS_DECOY: 'bg-slate-700/40 text-slate-400 border-slate-600/40',
  WILD_TYPE_REFERENCE: 'bg-cyan-500/10 text-cyan-300 border-cyan-500/25',
};

const MUT_CLASS_STYLE: Record<string, string> = {
  CRITICAL_ESCAPE: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  CRITICAL_AMR: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  TROPISM_SHIFT: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  ELEVATED_WATCH: 'bg-amber-500/10 text-amber-200 border-amber-500/25',
  NEUTRAL_DECOY: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/20',
  DELETERIOUS_DECOY: 'bg-slate-800 text-slate-400 border-slate-700',
};

export const ForecasterPanel: React.FC<Props> = ({
  fastaText,
  setFastaText,
  analysisResult,
  selectedStrain,
  loading,
  onLoadSample,
  onRunAnalysis,
  onUploadFile,
  onSelectStrain,
}) => {
  const [dragOver, setDragOver] = useState(false);

  const scatterPoints = useMemo(() => {
    if (!analysisResult) return [];
    const pts: {
      name: string;
      strain: string;
      grammaticality: number;
      semantic: number;
      escape_risk: number;
      viability: number;
      is_threat: boolean;
      classification: string;
    }[] = [];
    for (const s of analysisResult.strains) {
      for (const m of s.mutations) {
        pts.push({
          name: m.mutation,
          strain: s.strain_id,
          grammaticality: m.grammaticality,
          semantic: m.semantic_change,
          escape_risk: m.escape_risk,
          viability: m.viability_score,
          is_threat: m.is_threat,
          classification: m.classification,
        });
      }
    }
    return pts;
  }, [analysisResult]);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onUploadFile(file);
  };

  return (
    <div className="space-y-4">
      {/* Top KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="rounded-xl bg-[#0a0f1d]/90 border border-white/[0.08] p-3.5 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)]">
          <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">Blind FASTA Batch</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold text-slate-100 tabular-nums">
              {analysisResult ? analysisResult.total_strains : '—'}
            </span>
            <span className="text-xs font-mono text-cyan-400 uppercase">
              {analysisResult ? analysisResult.detected_pathogen : 'AWAITING INPUT'}
            </span>
          </div>
        </div>

        <div className="rounded-xl bg-[#0a0f1d]/90 border border-rose-500/20 p-3.5 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)]">
          <div className="text-[10px] font-mono uppercase tracking-wider text-rose-300/80">Escape / AMR Threats</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold text-rose-400 tabular-nums">
              {analysisResult ? analysisResult.threats_flagged : '—'}
            </span>
            <span className="text-xs text-slate-400">viable threats prioritized</span>
          </div>
        </div>

        <div className="rounded-xl bg-[#0a0f1d]/90 border border-emerald-500/20 p-3.5 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)]">
          <div className="text-[10px] font-mono uppercase tracking-wider text-emerald-300/80">Harmless / Lethal Decoys</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold text-emerald-400 tabular-nums">
              {analysisResult ? analysisResult.decoys_filtered : '—'}
            </span>
            <span className="text-xs text-slate-400">filtered out automatically</span>
          </div>
        </div>

        <div className="rounded-xl bg-[#0a0f1d]/90 border border-cyan-500/20 p-3.5 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)]">
          <div className="text-[10px] font-mono uppercase tracking-wider text-cyan-300/80">Active Strain Epistasis</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold text-cyan-300 tabular-nums">
              {selectedStrain ? `+${(selectedStrain.epistatic_synergy_score * 100).toFixed(0)}%` : '—'}
            </span>
            <span className="text-xs text-slate-400">
              {selectedStrain ? `${selectedStrain.epistatic_pairs.length} 3D/coupled pairs` : 'no strain active'}
            </span>
          </div>
        </div>
      </div>

      {/* Main Split: Uploader + Ranked Triage Table */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Left: FASTA Uploader & Controls */}
        <div className="xl:col-span-4 rounded-xl bg-[#0a0f1d]/90 border border-white/[0.08] p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <FileUp className="w-4 h-4 text-cyan-400" />
              <h2 className="text-sm font-semibold tracking-tight text-slate-100">Blind Mutant FASTA Ingest</h2>
            </div>
            <span className="text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded bg-cyan-500/10 text-cyan-300 border border-cyan-500/20">
              AUTO-ALIGN
            </span>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
            className={`rounded-lg border border-dashed p-3 text-center transition-colors ${
              dragOver
                ? 'border-cyan-400 bg-cyan-500/10'
                : 'border-white/[0.12] bg-[#050811]/70 hover:border-cyan-500/40'
            }`}
          >
            <label className="cursor-pointer flex flex-col items-center gap-1.5">
              <Upload className="w-4 h-4 text-cyan-400" />
              <span className="text-xs text-slate-300 font-medium">Drop `.fasta` / `.fa` file or click to browse</span>
              <span className="text-[10px] font-mono text-slate-500">
                Supports full sequences, fragments, or header-encoded mutations
              </span>
              <input
                type="file"
                accept=".fasta,.fa,.txt"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onUploadFile(f);
                }}
              />
            </label>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => onLoadSample('sars2')}
              disabled={loading}
              className="px-2.5 py-2 rounded-lg text-[11px] font-mono font-medium bg-slate-800/80 hover:bg-slate-800 text-cyan-300 border border-cyan-500/25 active:scale-[0.98] transition-all flex items-center justify-center gap-1.5"
            >
              <Sparkles className="w-3.5 h-3.5" />
              SARS-2 Stage FASTA
            </button>
            <button
              type="button"
              onClick={() => onLoadSample('mtb_amr')}
              disabled={loading}
              className="px-2.5 py-2 rounded-lg text-[11px] font-mono font-medium bg-slate-800/80 hover:bg-slate-800 text-amber-300 border border-amber-500/25 active:scale-[0.98] transition-all flex items-center justify-center gap-1.5"
            >
              <FlaskConical className="w-3.5 h-3.5" />
              Mtb AMR Stage FASTA
            </button>
          </div>

          <textarea
            value={fastaText}
            onChange={(e) => setFastaText(e.target.value)}
            rows={9}
            spellCheck={false}
            placeholder=">BLIND_SEQ_01&#10;MFVFLVLLPLVSSQCVNLTTRTQLPPAYTNSFTRG...&#10;&#10;Or quick mutation list: E484K, N501Y, P681H"
            className="w-full rounded-lg bg-[#050811] border border-white/[0.08] focus:border-cyan-500/50 focus:outline-none p-2.5 text-[11px] font-mono text-slate-300 leading-relaxed resize-none"
          />

          <button
            type="button"
            onClick={() => onRunAnalysis()}
            disabled={loading || !fastaText.trim()}
            className="w-full py-2.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-slate-950 font-semibold text-xs tracking-wide transition-all active:scale-[0.99] flex items-center justify-center gap-2 shadow-[0_0_20px_rgba(6,182,212,0.25)]"
          >
            <Cpu className="w-4 h-4" />
            {loading ? 'RUNNING GPU ESM2 + EVESCAPE...' : 'RUN ESM2 + EVESCAPE SEPARATION'}
          </button>
        </div>

        {/* Right: Ranked Strain Triage Table */}
        <div className="xl:col-span-8 rounded-xl bg-[#0a0f1d]/90 border border-white/[0.08] p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-rose-400" />
              <h2 className="text-sm font-semibold tracking-tight text-slate-100">
                Ranked Threat vs. Decoy Triage Matrix
              </h2>
            </div>
            <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
              Click any row to inspect mutations &amp; launch digital twin
            </span>
          </div>

          <div className="overflow-x-auto max-h-[385px] overflow-y-auto rounded-lg border border-white/[0.06]">
            <table className="w-full text-left border-collapse">
              <thead className="bg-[#050811] sticky top-0 z-10">
                <tr className="border-b border-white/[0.08] text-[10px] font-mono uppercase tracking-wider text-slate-400">
                  <th className="py-2.5 px-3">Rank / Strain</th>
                  <th className="py-2.5 px-2">Verdict</th>
                  <th className="py-2.5 px-2">Threat</th>
                  <th className="py-2.5 px-2">Viability</th>
                  <th className="py-2.5 px-2">Epistasis</th>
                  <th className="py-2.5 px-2">Substitutions</th>
                  <th className="py-2.5 px-3 text-right">Twin</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05] text-xs">
                {analysisResult?.strains.map((s, idx) => {
                  const isSel = selectedStrain?.strain_id === s.strain_id;
                  return (
                    <tr
                      key={s.strain_id}
                      onClick={() => onSelectStrain(s)}
                      className={`cursor-pointer transition-colors ${
                        isSel ? 'bg-cyan-500/10' : 'hover:bg-white/[0.03]'
                      }`}
                    >
                      <td className="py-2.5 px-3 font-mono">
                        <div className="flex items-center gap-2">
                          <span className="text-[10px] text-slate-500 tabular-nums">#{idx + 1}</span>
                          <span className="font-semibold text-slate-100">{s.strain_id}</span>
                        </div>
                      </td>
                      <td className="py-2.5 px-2">
                        <span
                          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono border ${
                            VERDICT_STYLE[s.strain_verdict] || VERDICT_STYLE.NEUTRAL_DECOY
                          }`}
                        >
                          {s.is_threat ? (
                            <AlertTriangle className="w-3 h-3" />
                          ) : (
                            <CheckCircle2 className="w-3 h-3" />
                          )}
                          {s.strain_verdict}
                        </span>
                      </td>
                      <td className="py-2.5 px-2 font-mono tabular-nums">
                        <div className="flex items-center gap-2">
                          <div className="w-14 h-1.5 rounded-full bg-slate-800 overflow-hidden">
                            <div
                              className={`h-full rounded-full ${
                                s.strain_threat_score >= 55
                                  ? 'bg-rose-500'
                                  : s.strain_threat_score >= 40
                                  ? 'bg-amber-500'
                                  : 'bg-emerald-500'
                              }`}
                              style={{ width: `${Math.min(100, s.strain_threat_score)}%` }}
                            />
                          </div>
                          <span className="text-slate-200">{s.strain_threat_score.toFixed(1)}</span>
                        </div>
                      </td>
                      <td className="py-2.5 px-2 font-mono tabular-nums text-slate-300">
                        {s.strain_viability_score.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-2 font-mono tabular-nums">
                        {s.epistatic_pairs.length > 0 ? (
                          <span className="px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/25 text-[10px]">
                            +{s.epistatic_pairs.length} SYNERGY
                          </span>
                        ) : (
                          <span className="text-slate-500 text-[10px]">ADDITIVE</span>
                        )}
                      </td>
                      <td className="py-2.5 px-2 font-mono text-[11px] text-slate-300 max-w-[210px] truncate">
                        {s.mutation_codes.length > 0 ? s.mutation_codes.join(', ') : 'WT (0 muts)'}
                      </td>
                      <td className="py-2.5 px-3 text-right">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectStrain(s, 'tropism');
                          }}
                          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/30 text-[10px] font-mono transition-all"
                        >
                          Body &amp; 3D
                          <ArrowRight className="w-3 h-3" />
                        </button>
                      </td>
                    </tr>
                  );
                })}
                {!analysisResult && (
                  <tr>
                    <td colSpan={7} className="py-12 text-center text-xs text-slate-500 font-mono">
                      Load a stage FASTA or paste sequences on the left to begin threat separation.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Bottom Row: Selected Strain Per-Mutation Breakdown + ESM2 Grammaticality vs Semantic Quadrant */}
      {selectedStrain && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          {/* Per-Mutation Breakdown & Epistasis */}
          <div className="xl:col-span-7 rounded-xl bg-[#0a0f1d]/90 border border-white/[0.08] p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-cyan-400" />
                <h3 className="text-sm font-semibold text-slate-100">
                  Mutation Dissection — <span className="font-mono text-cyan-300">{selectedStrain.strain_id}</span>
                </h3>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => onSelectStrain(selectedStrain, 'structure')}
                  className="px-2.5 py-1 rounded text-[11px] font-mono bg-slate-800 hover:bg-slate-700 text-cyan-300 border border-white/[0.08]"
                >
                  Inspect 3D Structure →
                </button>
                <button
                  type="button"
                  onClick={() => onSelectStrain(selectedStrain, 'ode')}
                  className="px-2.5 py-1 rounded text-[11px] font-mono bg-slate-800 hover:bg-slate-700 text-rose-300 border border-white/[0.08]"
                >
                  Launch 5-Organ ODE →
                </button>
              </div>
            </div>

            {selectedStrain.epistatic_pairs.length > 0 && (
              <div className="rounded-lg bg-cyan-500/10 border border-cyan-500/25 p-2.5 space-y-1">
                <div className="text-[10px] font-mono uppercase tracking-wider text-cyan-300">
                  Non-Additive Epistatic Synergy Detected (ESM2 Δ = {selectedStrain.epistatic_delta_esm2})
                </div>
                {selectedStrain.epistatic_pairs.map((ep, i) => (
                  <div key={i} className="text-xs text-slate-200 flex items-center justify-between gap-2">
                    <span>
                      <span className="font-mono font-semibold text-cyan-300">{ep.pair}</span> — {ep.note}
                    </span>
                    {ep.ca_distance_angstrom !== null && (
                      <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-900 text-cyan-300 shrink-0">
                        Cα {ep.ca_distance_angstrom}Å
                      </span>
                    )}
                  </div>
                ))}
              </div>
            )}

            <div className="overflow-x-auto max-h-[260px] overflow-y-auto rounded-lg border border-white/[0.06]">
              <table className="w-full text-left border-collapse">
                <thead className="bg-[#050811] sticky top-0">
                  <tr className="border-b border-white/[0.08] text-[10px] font-mono uppercase tracking-wider text-slate-400">
                    <th className="py-2 px-2.5">Mut</th>
                    <th className="py-2 px-2">Class</th>
                    <th className="py-2 px-2">Escape</th>
                    <th className="py-2 px-2">Viability</th>
                    <th className="py-2 px-2">ESM2 LLR</th>
                    <th className="py-2 px-2">WCN Acc</th>
                    <th className="py-2 px-2">Evidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05] text-[11px]">
                  {selectedStrain.mutations.map((m) => (
                    <tr key={m.mutation} className="hover:bg-white/[0.02]">
                      <td className="py-2 px-2.5 font-mono font-semibold text-slate-100">{m.mutation}</td>
                      <td className="py-2 px-2">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-mono border ${
                            MUT_CLASS_STYLE[m.classification] || ''
                          }`}
                        >
                          {m.classification}
                        </span>
                      </td>
                      <td className="py-2 px-2 font-mono tabular-nums text-rose-300">{m.escape_risk.toFixed(1)}</td>
                      <td className="py-2 px-2 font-mono tabular-nums text-emerald-300">
                        {m.viability_score.toFixed(1)}%
                      </td>
                      <td className="py-2 px-2 font-mono tabular-nums text-slate-300">{m.grammaticality.toFixed(2)}</td>
                      <td className="py-2 px-2 font-mono tabular-nums text-slate-300">
                        {m.accessibility_wcn.toFixed(2)}
                      </td>
                      <td className="py-2 px-2">
                        <div className="flex flex-wrap gap-1">
                          {m.evidence_tags.slice(0, 2).map((t) => (
                            <span
                              key={t}
                              className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px] font-mono"
                            >
                              {t}
                            </span>
                          ))}
                        </div>
                      </td>
                    </tr>
                  ))}
                  {selectedStrain.mutations.length === 0 && (
                    <tr>
                      <td colSpan={7} className="py-6 text-center text-xs font-mono text-slate-400">
                        Exact Wild-Type match — 0 amino acid substitutions detected.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* ESM2 Grammaticality vs Semantic Change Scatter */}
          <div className="xl:col-span-5 rounded-xl bg-[#0a0f1d]/90 border border-white/[0.08] p-4 flex flex-col">
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2">
                <Activity className="w-4 h-4 text-cyan-400" />
                <h3 className="text-sm font-semibold text-slate-100">
                  ESM2 Grammaticality vs. Semantic Shift
                </h3>
              </div>
              <span className="text-[10px] font-mono text-slate-400">THREATS vs DECOYS</span>
            </div>
            <div className="text-[11px] text-slate-400 mb-2">
              Viable escape threats cluster at high grammaticality (&gt;-3.5) and elevated semantic shift; lethal decoys fall left.
            </div>
            <div className="h-[250px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 10, right: 16, bottom: 16, left: 0 }}>
                  <CartesianGrid stroke="rgba(255,255,255,0.06)" strokeDasharray="3 3" />
                  <XAxis
                    type="number"
                    dataKey="grammaticality"
                    name="ESM2 Grammaticality"
                    stroke="#94a3b8"
                    fontSize={10}
                    tickFormatter={(v) => v.toFixed(1)}
                    label={{ value: 'ESM2 Grammaticality (log P mut/wt)', position: 'bottom', fill: '#64748b', fontSize: 10 }}
                  />
                  <YAxis
                    type="number"
                    dataKey="semantic"
                    name="Semantic Change"
                    stroke="#94a3b8"
                    fontSize={10}
                    tickFormatter={(v) => v.toFixed(2)}
                    label={{ value: 'Semantic Shift', angle: -90, position: 'insideLeft', fill: '#64748b', fontSize: 10 }}
                  />
                  <ReferenceLine x={-3.5} stroke="#475569" strokeDasharray="3 3" />
                  <Tooltip
                    cursor={{ strokeDasharray: '3 3' }}
                    content={({ active, payload }) => {
                      if (!active || !payload?.length) return null;
                      const d = payload[0].payload;
                      return (
                        <div className="rounded-lg bg-slate-950/95 border border-white/10 p-2 text-[11px] font-mono shadow-xl">
                          <div className="font-semibold text-cyan-300">
                            {d.name} ({d.strain})
                          </div>
                          <div className="text-slate-300">Class: {d.classification}</div>
                          <div className="text-rose-300">Escape Risk: {d.escape_risk}</div>
                          <div className="text-emerald-300">Viability: {d.viability}%</div>
                        </div>
                      );
                    }}
                  />
                  <Scatter data={scatterPoints} fill="#06b6d4">
                    {scatterPoints.map((pt, i) => (
                      <Cell
                        key={i}
                        fill={pt.is_threat ? '#ef4444' : pt.classification === 'DELETERIOUS_DECOY' ? '#64748b' : '#10b981'}
                      />
                    ))}
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
