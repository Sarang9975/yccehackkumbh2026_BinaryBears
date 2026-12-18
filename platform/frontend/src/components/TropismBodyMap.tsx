import React, { useCallback, useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowLeft,
  BarChart3,
  Cpu,
  Dna,
  Microscope,
  ShieldAlert,
  Stethoscope,
  Zap,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { AnalyzedStrain, OdeSimulationResponse, TropismResult } from '../types';
import { HumanBody3D, type OrganKey } from './HumanBody3D';

interface Props {
  tropism: TropismResult | null;
  selectedStrain: AnalyzedStrain | null;
  odeResult: OdeSimulationResponse | null;
}

interface OrganBiologyMeta {
  anatomicalRegion: string;
  targetCells: string[];
  entryMechanism: string;
  clinicalManifestation: string;
  barrierNote: string;
}

const ORGAN_BIOLOGY: Record<OrganKey, OrganBiologyMeta> = {
  cns: {
    anatomicalRegion: 'Central Nervous System • Olfactory Bulb & Parenchyma',
    targetCells: ['Olfactory Sensory Neurons', 'Choroid Plexus Epithelium', 'BBB Endothelial Cells', 'Microglia'],
    entryMechanism: 'Trans-cribriform olfactory nerve trafficking & hematogenous BBB transcytosis',
    clinicalManifestation: 'Anosmia, neuroinflammation, microvascular encephalopathy & CNS persistence risk',
    barrierNote: 'Blood-brain barrier tight junctions normally restrict entry unless receptor affinity or neuro-tropism surges.',
  },
  nasal: {
    anatomicalRegion: 'Upper Respiratory Tract • Nasopharynx & Laryngeal Mucosa',
    targetCells: ['Multiciliated Nasal Epithelium', 'Secretory Goblet Cells', 'Sustentacular Cells'],
    entryMechanism: 'Rapid mucosal attachment & Cathepsin-L endosomal / TMPRSS2 surface fusion',
    clinicalManifestation: 'High upper-airway viral shedding, accelerated transmission kinetics & presymptomatic spread',
    barrierNote: 'Primary portal of entry; elevated tropism here directly drives R0 and airborne shedding.',
  },
  lung: {
    anatomicalRegion: 'Lower Respiratory Tract • Bronchiolar & Alveolar Parenchyma',
    targetCells: ['Type II Alveolar Pneumocytes', 'Ciliated Bronchiolar Cells', 'Alveolar Macrophages'],
    entryMechanism: 'TMPRSS2-dependent plasma membrane fusion & syncytia formation across alveolar septa',
    clinicalManifestation: 'Diffuse alveolar damage, hypoxemia, severe pneumonia & systemic inflammatory cascade',
    barrierNote: 'TMPRSS2 co-expression and positive Furin cleavage site charge (ΔQ > 0) amplify deep-lung fusogenicity.',
  },
  liver: {
    anatomicalRegion: 'Hepatobiliary System • Intrahepatic Bile Ducts & Lobules',
    targetCells: ['Biliary Cholangiocytes', 'Hepatocytes', 'Hepatic Sinusoidal Endothelium'],
    entryMechanism: 'Systemic viremic seeding & cholangiocyte receptor-mediated internalization',
    clinicalManifestation: 'Transaminitis, cholestatic biliary injury & altered hepatic drug/countermeasure clearance',
    barrierNote: 'Cholangiocytes express high entry-receptor density compared to parenchymal hepatocytes.',
  },
  gut: {
    anatomicalRegion: 'Gastrointestinal Tract • Duodenum, Jejunum & Ileal Mucosa',
    targetCells: ['Small Intestinal Enterocytes', 'Brush Border Microvilli', 'Gut-Associated Lymphoid Tissue'],
    entryMechanism: 'High-density luminal receptor binding & enteric protease-primed entry',
    clinicalManifestation: 'Enteric viral replication, mucosal barrier disruption & prolonged fecal shedding reservoir',
    barrierNote: 'Small intestinal enterocytes exhibit some of the highest baseline receptor densities in GTEx v8.',
  },
};

function severityBadge(score: number, deltaPct: number): { label: string; cls: string; hex: string } {
  if (deltaPct >= 18 || score >= 78) {
    return {
      label: 'CRITICAL TROPISM',
      cls: 'bg-rose-500/15 text-rose-300 border-rose-500/35',
      hex: '#F43F5E',
    };
  }
  if (deltaPct >= 5 || score >= 55) {
    return {
      label: 'ELEVATED WATCH',
      cls: 'bg-amber-500/15 text-amber-300 border-amber-500/35',
      hex: '#F59E0B',
    };
  }
  if (score >= 35) {
    return {
      label: 'MODERATE',
      cls: 'bg-teal-400/15 text-teal-300 border-teal-400/35',
      hex: '#2DD4BF',
    };
  }
  return {
    label: 'LOW / BASELINE',
    cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35',
    hex: '#10B981',
  };
}

export const TropismBodyMap: React.FC<Props> = ({ tropism, selectedStrain, odeResult }) => {
  const [selectedOrgan, setSelectedOrgan] = useState<OrganKey>('lung');
  const [focusedOrgan, setFocusedOrgan] = useState<OrganKey | null>(null);
  const [rightPanelMode, setRightPanelMode] = useState<'detail' | 'overview'>('overview');
  const [substructures, setSubstructures] = useState<Partial<Record<OrganKey, string[]>>>({});

  const handleSelectOrgan = useCallback((organ: OrganKey, openDetail = true) => {
    setSelectedOrgan(organ);
    if (openDetail) {
      setFocusedOrgan(organ);
      setRightPanelMode('detail');
    }
  }, []);

  const handleResetFocus = useCallback(() => {
    setFocusedOrgan(null);
    setRightPanelMode('overview');
  }, []);

  const handleSubstructuresLoaded = useCallback((organ: OrganKey, names: string[]) => {
    setSubstructures((prev) => ({ ...prev, [organ]: names }));
  }, []);

  const organOdeSeries = useMemo(() => {
    if (!odeResult?.t_days || !odeResult.mutant_curves?.[selectedOrgan]) return [];
    const wt = odeResult.wt_curves?.[selectedOrgan] || [];
    const mut = odeResult.mutant_curves?.[selectedOrgan] || [];
    return odeResult.t_days.map((day, i) => ({
      day: Number(day.toFixed(1)),
      'Wild-Type': Number((wt[i] ?? 0).toFixed(2)),
      Mutant: Number((mut[i] ?? 0).toFixed(2)),
    }));
  }, [odeResult, selectedOrgan]);

  if (!tropism) {
    return (
      <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-10 text-center text-xs font-mono text-zinc-400">
        Loading HPA/GTEx receptor tropism profile...
      </div>
    );
  }

  const activeOrgObj = tropism.organs.find((o) => o.organ === selectedOrgan) || tropism.organs[0];
  const bio = ORGAN_BIOLOGY[activeOrgObj.organ];
  const sev = severityBadge(activeOrgObj.mutant_score, activeOrgObj.delta_pct);
  const orgSubparts = substructures[activeOrgObj.organ] || [];
  const mutMetrics = odeResult?.mutant_metrics?.[activeOrgObj.organ];
  const wtMetrics = odeResult?.wt_metrics?.[activeOrgObj.organ];

  const barData = tropism.organs.map((o) => ({
    organ: o.organ.toUpperCase(),
    'WT Baseline': o.wt_score,
    'Mutant Tropism': o.mutant_score,
    delta: o.delta_pct,
  }));

  const receptorRows = Object.entries(activeOrgObj.receptors)
    .map(([gene, ntpm]) => ({ gene, ntpm }))
    .sort((a, b) => b.ntpm - a.ntpm);

  const organAlerts = tropism.tropism_alerts.filter(
    (al) => al.organ.toLowerCase() === activeOrgObj.organ.toLowerCase()
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="text-[10px] font-mono uppercase tracking-[0.16em] text-zinc-500">
            Stage 03 // Anatomical Digital Twin
          </div>
          <h1 className="font-serif text-3xl tracking-tight text-zinc-50 mt-0.5">
            In-Body Organ Tropism &amp; Pathology Atlas
          </h1>
        </div>
        <span className="text-[10px] font-mono uppercase tracking-wider text-teal-300 px-2.5 py-1 rounded-lg bg-teal-400/10 border border-teal-400/20">
          NIH HRA 3D • HPA v23 + GTEx v8
        </span>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        {/* Left: Real 3D NIH Human Reference Atlas Body & Organ Digital Twin (6 cols) */}
        <div className="xl:col-span-6 rounded-2xl bg-[#101115] border border-white/[0.08] p-4 flex flex-col gap-3">
          <div className="text-[11px] text-zinc-400">
            Click any 3D organ to zoom into its anatomical meshes, slice cross-sections, and inspect its tissue micro-environment.
          </div>

          <HumanBody3D
            organs={tropism.organs}
            odeResult={odeResult}
            selectedOrgan={selectedOrgan}
            focusedOrgan={focusedOrgan}
            onSelectOrgan={handleSelectOrgan}
            onResetFocus={handleResetFocus}
            onSubstructuresLoaded={handleSubstructuresLoaded}
          />

          {/* Protease Entry Switch & Furin Electrostatics */}
          <div className="rounded-xl bg-[#09090B] border border-white/[0.07] p-3.5 space-y-2">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-zinc-400 uppercase tracking-wider">Dual-Pathway Entry Switch</span>
              <span className="text-teal-300 tabular-nums">
                Affinity {tropism.pathway_profile.receptor_affinity_mult}x • FCS ΔQ{' '}
                {tropism.pathway_profile.furin_charge_delta >= 0 ? '+' : ''}
                {tropism.pathway_profile.furin_charge_delta}
              </span>
            </div>
            <div className="flex h-2 w-full rounded-full overflow-hidden bg-zinc-800">
              <div
                className="bg-rose-500 transition-all"
                style={{ width: `${tropism.pathway_profile.tmprss2_share * 100}%` }}
                title="TMPRSS2 Surface Fusion (Alveolar)"
              />
              <div
                className="bg-teal-400 transition-all"
                style={{ width: `${tropism.pathway_profile.ctsl_share * 100}%` }}
                title="Cathepsin-L Endosomal Entry (Upper Airway)"
              />
            </div>
            <div className="flex justify-between text-[10px] font-mono text-zinc-400">
              <span>TMPRSS2 Surface: {(tropism.pathway_profile.tmprss2_share * 100).toFixed(0)}%</span>
              <span>Endosomal CTSL: {(tropism.pathway_profile.ctsl_share * 100).toFixed(0)}%</span>
            </div>
          </div>
        </div>

        {/* Right: Dynamic Organ Deep-Dive Pathology Inspector OR Multi-Organ Overview (6 cols) */}
        <div className="xl:col-span-6 space-y-4">
          {/* Right-Panel Mode Switcher Header */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl bg-[#101115] border border-white/[0.08] px-4 py-2.5">
            <div className="flex items-center gap-2">
              {focusedOrgan && (
                <button
                  type="button"
                  onClick={handleResetFocus}
                  className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#16181F] hover:bg-[#1F222C] text-[11px] font-mono text-zinc-200 border border-white/[0.08] transition-all active:scale-95"
                >
                  <ArrowLeft className="w-3.5 h-3.5" />
                  Full Body
                </button>
              )}
              <div className="text-xs font-medium text-zinc-200">
                {rightPanelMode === 'detail'
                  ? `${activeOrgObj.label} Pathology`
                  : 'Systemic Multi-Organ Overview'}
              </div>
            </div>

            <div className="flex items-center rounded-xl bg-[#09090B] border border-white/[0.08] p-0.5">
              <button
                type="button"
                onClick={() => setRightPanelMode('detail')}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[10px] font-mono uppercase tracking-wider transition-all ${
                  rightPanelMode === 'detail'
                    ? 'bg-white/[0.09] text-teal-300'
                    : 'text-zinc-500 hover:text-zinc-300'
                }`}
              >
                <Microscope className="w-3 h-3" />
                Organ Deep-Dive
              </button>
              <button
                type="button"
                onClick={() => setRightPanelMode('overview')}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[10px] font-mono uppercase tracking-wider transition-all ${
                  rightPanelMode === 'overview'
                    ? 'bg-white/[0.09] text-teal-300'
                    : 'text-zinc-500 hover:text-zinc-300'
                }`}
              >
                <BarChart3 className="w-3 h-3" />
                All Organs
              </button>
            </div>
          </div>

          {rightPanelMode === 'detail' ? (
            /* ================= DETAILED AFFECTED ORGAN INSPECTOR ================= */
            <div className="space-y-4">
              {/* Hero Organ Pathology Banner */}
              <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-5 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.04)]">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2.5">
                      <h3 className="font-serif text-2xl tracking-tight text-zinc-50">
                        {activeOrgObj.label}
                      </h3>
                      <span className={`text-[10px] font-mono px-2 py-0.5 rounded-md border ${sev.cls}`}>
                        {sev.label}
                      </span>
                    </div>
                    <p className="text-[11px] font-mono text-zinc-400 mt-1">{bio.anatomicalRegion}</p>
                  </div>

                  {/* Numeric Vulnerability Readout */}
                  <div className="flex items-center gap-4">
                    <div className="text-right">
                      <div className="text-[10px] font-mono uppercase text-zinc-500">WT Baseline</div>
                      <div className="text-lg font-mono font-semibold text-zinc-300 tabular-nums">
                        {activeOrgObj.wt_score.toFixed(0)}
                        <span className="text-xs text-zinc-500">/100</span>
                      </div>
                    </div>
                    <div className="h-8 w-px bg-white/[0.08]" />
                    <div className="text-right">
                      <div className="text-[10px] font-mono uppercase text-zinc-500">Mutant Tropism</div>
                      <div className="flex items-baseline gap-1.5">
                        <span className="text-2xl font-mono font-bold tabular-nums" style={{ color: sev.hex }}>
                          {activeOrgObj.mutant_score.toFixed(0)}
                        </span>
                        <span
                          className={`text-xs font-mono font-semibold tabular-nums ${
                            activeOrgObj.delta_pct >= 0 ? 'text-rose-400' : 'text-emerald-400'
                          }`}
                        >
                          ({activeOrgObj.delta_pct >= 0 ? '+' : ''}
                          {activeOrgObj.delta_pct}%)
                        </span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Organ ODE Telemetry Strip */}
                {mutMetrics && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 mt-4 pt-4 border-t border-white/[0.07]">
                    <div className="rounded-xl bg-[#09090B] border border-white/[0.06] p-2.5">
                      <div className="text-[10px] font-mono uppercase text-zinc-500">Peak Load</div>
                      <div className="text-sm font-mono font-semibold text-teal-300 tabular-nums mt-0.5">
                        {mutMetrics.peak_log10.toFixed(2)} <span className="text-[10px] text-zinc-500">log10</span>
                      </div>
                      {wtMetrics && (
                        <div className="text-[10px] font-mono text-zinc-500 tabular-nums">
                          WT: {wtMetrics.peak_log10.toFixed(2)}
                        </div>
                      )}
                    </div>
                    <div className="rounded-xl bg-[#09090B] border border-white/[0.06] p-2.5">
                      <div className="text-[10px] font-mono uppercase text-zinc-500">Time to Peak</div>
                      <div className="text-sm font-mono font-semibold text-zinc-200 tabular-nums mt-0.5">
                        Day {mutMetrics.time_to_peak_days.toFixed(1)}
                      </div>
                      {wtMetrics && (
                        <div className="text-[10px] font-mono text-zinc-500 tabular-nums">
                          WT: Day {wtMetrics.time_to_peak_days.toFixed(1)}
                        </div>
                      )}
                    </div>
                    <div className="rounded-xl bg-[#09090B] border border-white/[0.06] p-2.5">
                      <div className="text-[10px] font-mono uppercase text-zinc-500">Burden (AUC)</div>
                      <div className="text-sm font-mono font-semibold text-amber-300 tabular-nums mt-0.5">
                        {mutMetrics.auc_log10_days.toFixed(1)} <span className="text-[10px] text-zinc-500">log·d</span>
                      </div>
                      {wtMetrics && (
                        <div className="text-[10px] font-mono text-zinc-500 tabular-nums">
                          WT: {wtMetrics.auc_log10_days.toFixed(1)}
                        </div>
                      )}
                    </div>
                    <div className="rounded-xl bg-[#09090B] border border-white/[0.06] p-2.5">
                      <div className="text-[10px] font-mono uppercase text-zinc-500">Clearance</div>
                      <div className="text-sm font-mono font-semibold text-emerald-300 tabular-nums mt-0.5">
                        Day {mutMetrics.clearance_day.toFixed(1)}
                      </div>
                      {wtMetrics && (
                        <div className="text-[10px] font-mono text-zinc-500 tabular-nums">
                          WT: Day {wtMetrics.clearance_day.toFixed(1)}
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>

              {/* Organ-Specific Within-Host ODE Kinetics Curve */}
              {organOdeSeries.length > 0 && (
                <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-4">
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2">
                      <Stethoscope className="w-4 h-4 text-teal-400" />
                      <h4 className="text-xs font-semibold uppercase tracking-wider font-mono text-zinc-200">
                        In-Organ Replication Kinetics ({activeOrgObj.organ.toUpperCase()})
                      </h4>
                    </div>
                    <span className="text-[10px] font-mono text-zinc-500">LOG10 LOAD VS. DAY</span>
                  </div>
                  <div className="h-[175px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={organOdeSeries} margin={{ top: 6, right: 12, left: -14, bottom: 0 }}>
                        <defs>
                          <linearGradient id="mutOrganGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor={sev.hex} stopOpacity={0.45} />
                            <stop offset="95%" stopColor={sev.hex} stopOpacity={0.02} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid stroke="rgba(255,255,255,0.05)" strokeDasharray="3 3" />
                        <XAxis dataKey="day" stroke="#71717A" fontSize={10} tickFormatter={(v) => `D${v}`} />
                        <YAxis stroke="#71717A" fontSize={10} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#09090B',
                            borderColor: 'rgba(255,255,255,0.12)',
                            fontSize: '11px',
                            fontFamily: 'JetBrains Mono, monospace',
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: '10px' }} />
                        <Area
                          type="monotone"
                          dataKey="Wild-Type"
                          stroke="#71717A"
                          fill="#52525B"
                          fillOpacity={0.14}
                          strokeDasharray="4 3"
                          strokeWidth={1.6}
                        />
                        <Area
                          type="monotone"
                          dataKey="Mutant"
                          stroke={sev.hex}
                          fill="url(#mutOrganGrad)"
                          strokeWidth={2.2}
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Cellular Micro-Environment + Receptor Co-Expression */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-4 space-y-3">
                  <div className="flex items-center gap-2">
                    <Dna className="w-4 h-4 text-teal-400" />
                    <h4 className="text-xs font-semibold uppercase tracking-wider font-mono text-zinc-200">
                      Cellular Micro-Environment
                    </h4>
                  </div>

                  <div>
                    <div className="text-[10px] font-mono uppercase text-zinc-500 mb-1.5">
                      Primary Target Cell Types
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {bio.targetCells.map((cell) => (
                        <span
                          key={cell}
                          className="px-2 py-0.5 rounded-md bg-teal-400/10 border border-teal-400/20 text-[10px] font-mono text-teal-200"
                        >
                          {cell}
                        </span>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-1.5 text-[11px] leading-relaxed">
                    <div className="rounded-xl bg-[#09090B] border border-white/[0.06] p-2.5">
                      <span className="text-[10px] font-mono uppercase text-amber-300 block mb-0.5">
                        Entry Mechanism
                      </span>
                      <span className="text-zinc-300">{bio.entryMechanism}</span>
                    </div>
                    <div className="rounded-xl bg-[#09090B] border border-white/[0.06] p-2.5">
                      <span className="text-[10px] font-mono uppercase text-rose-300 block mb-0.5">
                        Pathology &amp; Clinical Risk
                      </span>
                      <span className="text-zinc-300">{bio.clinicalManifestation}</span>
                    </div>
                  </div>

                  {orgSubparts.length > 0 && (
                    <div>
                      <div className="text-[10px] font-mono uppercase text-zinc-500 mb-1">
                        3D Mesh Sub-Structures ({orgSubparts.length})
                      </div>
                      <div className="flex flex-wrap gap-1 max-h-[64px] overflow-y-auto">
                        {orgSubparts.map((part) => (
                          <span
                            key={part}
                            className="px-1.5 py-0.5 rounded bg-white/[0.04] border border-white/[0.06] text-[9px] font-mono text-zinc-300"
                          >
                            {part}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-4 flex flex-col justify-between gap-3">
                  <div>
                    <div className="flex items-center justify-between mb-2">
                      <div className="flex items-center gap-2">
                        <Cpu className="w-4 h-4 text-teal-400" />
                        <h4 className="text-xs font-semibold uppercase tracking-wider font-mono text-zinc-200">
                          Receptor Expression
                        </h4>
                      </div>
                      <span className="text-[10px] font-mono text-zinc-500">nTPM</span>
                    </div>
                    <div className="space-y-2 max-h-[160px] overflow-y-auto pr-1">
                      {receptorRows.slice(0, 7).map((r) => (
                        <div key={r.gene} className="space-y-1">
                          <div className="flex justify-between text-[11px] font-mono">
                            <span className="text-zinc-200">{r.gene}</span>
                            <span className="text-teal-300 tabular-nums">{r.ntpm.toFixed(1)}</span>
                          </div>
                          <div className="h-1.5 w-full rounded-full bg-zinc-800 overflow-hidden">
                            <div
                              className="h-full rounded-full transition-all"
                              style={{
                                width: `${Math.min(100, (r.ntpm / 120) * 100)}%`,
                                backgroundColor: sev.hex,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="pt-2 border-t border-white/[0.06]">
                    {organAlerts.length > 0 ? (
                      organAlerts.map((al, idx) => (
                        <div
                          key={idx}
                          className={`rounded-xl p-2.5 border text-xs ${
                            al.severity === 'critical'
                              ? 'bg-rose-500/10 border-rose-500/25 text-rose-200'
                              : 'bg-amber-500/10 border-amber-500/25 text-amber-200'
                          }`}
                        >
                          <div className="font-semibold flex items-center gap-1.5">
                            <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                            <span>{al.title}</span>
                          </div>
                          <p className="mt-1 text-[11px] opacity-90 leading-relaxed">{al.detail}</p>
                        </div>
                      ))
                    ) : (
                      <div className="rounded-xl bg-[#09090B] border border-white/[0.06] p-2.5 text-[11px] text-zinc-300">
                        <span className="text-[10px] font-mono uppercase text-teal-400 block mb-0.5">
                          Tissue Barrier Note
                        </span>
                        {bio.barrierNote}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            /* ================= MULTI-ORGAN OVERVIEW MODE ================= */
            <div className="space-y-4">
              <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-4">
                <div className="flex items-center justify-between mb-3">
                  <div className="flex items-center gap-2">
                    <Zap className="w-4 h-4 text-amber-400" />
                    <h3 className="text-sm font-semibold text-zinc-100">
                      WT vs. Mutant Organ Tropism Index{' '}
                      {selectedStrain && <span className="font-mono text-teal-300">({selectedStrain.strain_id})</span>}
                    </h3>
                  </div>
                  <span className="text-[10px] font-mono text-zinc-500">0–100 SUSCEPTIBILITY</span>
                </div>
                <div className="h-[240px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={barData} margin={{ top: 6, right: 16, left: -12, bottom: 0 }}>
                      <CartesianGrid stroke="rgba(255,255,255,0.06)" strokeDasharray="3 3" />
                      <XAxis dataKey="organ" stroke="#71717A" fontSize={11} />
                      <YAxis domain={[0, 100]} stroke="#71717A" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#09090B',
                          borderColor: 'rgba(255,255,255,0.12)',
                          fontSize: '11px',
                          fontFamily: 'JetBrains Mono, monospace',
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      <Bar dataKey="WT Baseline" fill="#52525B" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Mutant Tropism" fill="#2DD4BF" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-4">
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center gap-2">
                      <Cpu className="w-4 h-4 text-teal-400" />
                      <h3 className="text-xs font-semibold uppercase tracking-wider font-mono text-zinc-200">
                        {activeOrgObj.label} Receptors
                      </h3>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleSelectOrgan(activeOrgObj.organ, true)}
                      className="text-[10px] font-mono text-teal-400 hover:text-teal-300 underline"
                    >
                      Inspect 3D →
                    </button>
                  </div>
                  <div className="space-y-2 max-h-[210px] overflow-y-auto pr-1">
                    {receptorRows.slice(0, 8).map((r) => (
                      <div key={r.gene} className="space-y-1">
                        <div className="flex justify-between text-[11px] font-mono">
                          <span className="text-zinc-200">{r.gene}</span>
                          <span className="text-teal-300 tabular-nums">{r.ntpm.toFixed(1)}</span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-zinc-800 overflow-hidden">
                          <div
                            className="h-full rounded-full bg-teal-400"
                            style={{ width: `${Math.min(100, (r.ntpm / 120) * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-4 space-y-2.5">
                  <div className="flex items-center gap-2">
                    <ShieldAlert className="w-4 h-4 text-rose-400" />
                    <h3 className="text-xs font-semibold uppercase tracking-wider font-mono text-zinc-200">
                      Tropism Shift Alerts
                    </h3>
                  </div>
                  {tropism.tropism_alerts.length > 0 ? (
                    tropism.tropism_alerts.map((al, idx) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => {
                          const key = al.organ.toLowerCase() as OrganKey;
                          if (['cns', 'nasal', 'lung', 'liver', 'gut'].includes(key)) {
                            handleSelectOrgan(key, true);
                          }
                        }}
                        className={`w-full text-left rounded-xl p-2.5 border text-xs transition-all hover:brightness-110 ${
                          al.severity === 'critical'
                            ? 'bg-rose-500/10 border-rose-500/25 text-rose-200'
                            : 'bg-amber-500/10 border-amber-500/25 text-amber-200'
                        }`}
                      >
                        <div className="font-semibold flex items-center justify-between gap-1.5">
                          <span className="flex items-center gap-1.5">
                            <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                            <span>{al.title}</span>
                          </span>
                          <span className="text-[9px] font-mono uppercase opacity-75">Zoom →</span>
                        </div>
                        <p className="mt-1 text-[11px] opacity-90 leading-relaxed">{al.detail}</p>
                      </button>
                    ))
                  ) : (
                    <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/20 p-3 text-xs text-emerald-300">
                      No major organ-tropism shift flagged relative to Wild-Type entry receptors.
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
