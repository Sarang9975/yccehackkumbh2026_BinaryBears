import React, { useMemo, useState } from 'react';
import { Activity, AlertTriangle, RotateCcw, Sliders, TrendingUp } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { OdeSimulationResponse, PathogenId } from '../types';

export interface OdeSliderState {
  receptor_affinity: number;
  antibody_neutralization: number;
  escape_fraction: number;
  viability_factor: number;
  preexisting_immunity: number;
  inoculum_log10: number;
  antibiotic_dose: number;
  fold_mic: number;
  duration_days: number;
}

interface Props {
  pathogen: PathogenId;
  params: OdeSliderState;
  setParams: React.Dispatch<React.SetStateAction<OdeSliderState>>;
  odeResult: OdeSimulationResponse | null;
  loading: boolean;
  onResetToStrainPreset: () => void;
}

const ORGAN_COLORS: Record<string, string> = {
  nasal: '#2DD4BF',
  lung: '#F43F5E',
  gut: '#F59E0B',
  cns: '#A855F7',
  liver: '#10B981',
};

export const OdeKineticsPanel: React.FC<Props> = ({
  pathogen,
  params,
  setParams,
  odeResult,
  loading,
  onResetToStrainPreset,
}) => {
  const [viewMode, setViewMode] = useState<'wt_vs_mut' | 'msw'>('wt_vs_mut');
  const [focusOrgan, setFocusOrgan] = useState<'all' | 'nasal' | 'lung' | 'gut' | 'cns' | 'liver'>('all');

  const chartData = useMemo(() => {
    if (!odeResult) return [];
    return odeResult.t_days.map((day, idx) => {
      const row: Record<string, number> = { day };
      for (const org of ['nasal', 'lung', 'gut', 'cns', 'liver']) {
        row[`${org}_mut`] = odeResult.mutant_curves[org]?.[idx] ?? 0;
        row[`${org}_wt`] = odeResult.wt_curves[org]?.[idx] ?? 0;
        if (odeResult.msw) {
          row[`${org}_freq`] = odeResult.msw.mutant_frequency_pct[org]?.[idx] ?? 0;
        }
      }
      row['immune'] = odeResult.mutant_immune?.[idx] ?? 0;
      return row;
    });
  }, [odeResult]);

  const updateSlider = (key: keyof OdeSliderState, val: number) => {
    setParams((prev) => ({ ...prev, [key]: val }));
  };

  const applyClinicalScenario = (scenario: 'high_ab' | 'naive') => {
    if (scenario === 'high_ab') {
      setParams((prev) => ({
        ...prev,
        antibody_neutralization: 1.85,
        preexisting_immunity: 1.15,
        antibiotic_dose: pathogen === 'mtb_rpob_amr' ? 2.4 : prev.antibiotic_dose,
      }));
      setViewMode('msw');
    } else {
      setParams((prev) => ({
        ...prev,
        antibody_neutralization: 0.25,
        preexisting_immunity: 0.05,
        antibiotic_dose: 0.0,
      }));
    }
  };

  const organsToPlot = focusOrgan === 'all' ? ['nasal', 'lung', 'gut', 'cns', 'liver'] : [focusOrgan];

  const entrySliders = [
    {
      key: 'receptor_affinity' as const,
      label: 'Receptor Affinity (α_rec)',
      min: 0.2,
      max: 3.0,
      step: 0.05,
      fmt: (v: number) => `${v.toFixed(2)}x`,
    },
    {
      key: 'viability_factor' as const,
      label: 'Replication Viability (β_fit)',
      min: 0.25,
      max: 1.4,
      step: 0.05,
      fmt: (v: number) => `${v.toFixed(2)}x`,
    },
    {
      key: 'inoculum_log10' as const,
      label: 'Inoculum Dose (log₁₀)',
      min: 1.0,
      max: 6.0,
      step: 0.2,
      fmt: (v: number) => `10^${v.toFixed(1)}`,
    },
  ];

  const pressureSliders = [
    {
      key: 'antibody_neutralization' as const,
      label: 'Antibody Neutralization (η_ab)',
      min: 0.0,
      max: 3.0,
      step: 0.05,
      fmt: (v: number) => `${v.toFixed(2)}x`,
    },
    {
      key: 'escape_fraction' as const,
      label: 'Mutant Immune Escape (ε)',
      min: 0.0,
      max: 0.98,
      step: 0.02,
      fmt: (v: number) => `${(v * 100).toFixed(0)}%`,
    },
    {
      key: 'preexisting_immunity' as const,
      label: 'Pre-Existing Immunity (A₀)',
      min: 0.0,
      max: 2.0,
      step: 0.05,
      fmt: (v: number) => v.toFixed(2),
    },
    {
      key: 'antibiotic_dose' as const,
      label: pathogen === 'mtb_rpob_amr' ? 'Rifampicin Dose (x WT MIC)' : 'Antiviral / Drug Dose',
      min: 0.0,
      max: 6.0,
      step: 0.2,
      fmt: (v: number) => `${v.toFixed(1)}x MIC`,
    },
  ];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="text-[10px] font-mono uppercase tracking-[0.16em] text-zinc-500">
            Stage 04 // Mechanistic Biophysical Simulator
          </div>
          <h1 className="font-serif text-3xl tracking-tight text-zinc-50 mt-0.5">
            5-Organ Coupled ODE &amp; Mutant Selection Window
          </h1>
        </div>
        {loading && (
          <span className="text-[11px] font-mono text-teal-300 animate-pulse px-2.5 py-1 rounded-lg bg-teal-400/10 border border-teal-400/25">
            SOLVING COUPLED IVP...
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        {/* Left: Precision Biophysical Instrument Controls */}
        <div className="xl:col-span-4 rounded-2xl bg-[#101115] border border-white/[0.08] p-4 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Sliders className="w-4 h-4 text-teal-400" />
              <h2 className="text-xs font-mono uppercase tracking-wider text-zinc-200">
                Parameter Instrument
              </h2>
            </div>
            <button
              type="button"
              onClick={onResetToStrainPreset}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-[#16181F] hover:bg-[#1F222C] text-[10px] font-mono text-teal-300 border border-white/[0.08] transition-colors"
            >
              <RotateCcw className="w-3 h-3" />
              Strain Preset
            </button>
          </div>

          {/* One-Click Clinical Scenario Presets */}
          <div className="grid grid-cols-3 gap-1.5">
            <button
              type="button"
              onClick={onResetToStrainPreset}
              className="px-2 py-1.5 rounded-lg bg-[#09090B] hover:bg-[#16181F] border border-white/[0.08] text-[10px] font-mono text-zinc-300 transition-colors"
            >
              Strain Baseline
            </button>
            <button
              type="button"
              onClick={() => applyClinicalScenario('high_ab')}
              className="px-2 py-1.5 rounded-lg bg-[#09090B] hover:bg-[#16181F] border border-rose-500/25 text-[10px] font-mono text-rose-300 transition-colors"
            >
              High Ab MSW
            </button>
            <button
              type="button"
              onClick={() => applyClinicalScenario('naive')}
              className="px-2 py-1.5 rounded-lg bg-[#09090B] hover:bg-[#16181F] border border-amber-500/25 text-[10px] font-mono text-amber-300 transition-colors"
            >
              Naive Host
            </button>
          </div>

          {/* Group 1: Host-Pathogen Entry */}
          <div className="space-y-3 pt-2 border-t border-white/[0.07]">
            <div className="text-[10px] font-mono uppercase tracking-[0.14em] text-zinc-500">
              Host-Pathogen Entry &amp; Fitness
            </div>
            {entrySliders.map((s) => (
              <div key={s.key} className="space-y-1.5">
                <div className="flex justify-between font-mono text-[11px]">
                  <span className="text-zinc-300">{s.label}</span>
                  <span className="text-teal-300 tabular-nums">{s.fmt(params[s.key])}</span>
                </div>
                <input
                  type="range"
                  min={s.min}
                  max={s.max}
                  step={s.step}
                  value={params[s.key]}
                  onChange={(e) => updateSlider(s.key, parseFloat(e.target.value))}
                  className="w-full instrument-slider cursor-pointer"
                />
              </div>
            ))}
          </div>

          {/* Group 2: Immune & Therapeutic Pressure */}
          <div className="space-y-3 pt-3 border-t border-white/[0.07]">
            <div className="text-[10px] font-mono uppercase tracking-[0.14em] text-zinc-500">
              Immune &amp; Therapeutic Pressure
            </div>
            {pressureSliders.map((s) => (
              <div key={s.key} className="space-y-1.5">
                <div className="flex justify-between font-mono text-[11px]">
                  <span className="text-zinc-300">{s.label}</span>
                  <span className="text-teal-300 tabular-nums">{s.fmt(params[s.key])}</span>
                </div>
                <input
                  type="range"
                  min={s.min}
                  max={s.max}
                  step={s.step}
                  value={params[s.key]}
                  onChange={(e) => updateSlider(s.key, parseFloat(e.target.value))}
                  className="w-full instrument-slider cursor-pointer"
                />
              </div>
            ))}
          </div>

          {/* Quantitative Sensitivity Readout */}
          {odeResult && (
            <div className="rounded-xl bg-[#09090B] border border-white/[0.07] p-3 space-y-2.5">
              <div className="flex items-center justify-between text-[10px] font-mono uppercase text-zinc-400">
                <span>Systemic Burden Δ vs WT</span>
                <span
                  className={`font-semibold tabular-nums ${
                    odeResult.systemic_burden_delta_pct >= 0 ? 'text-rose-400' : 'text-emerald-400'
                  }`}
                >
                  {odeResult.systemic_burden_delta_pct >= 0 ? '+' : ''}
                  {odeResult.systemic_burden_delta_pct}%
                </span>
              </div>
              <div className="grid grid-cols-5 gap-1.5 text-center font-mono">
                {(['nasal', 'lung', 'gut', 'cns', 'liver'] as const).map((o) => {
                  const pk = odeResult.mutant_metrics[o]?.peak_log10 ?? 0;
                  const d = odeResult.organ_peak_deltas[o] ?? 0;
                  return (
                    <div key={o} className="rounded-lg bg-[#101115] p-1.5 border border-white/[0.06]">
                      <div className="text-[9px] uppercase text-zinc-500">{o}</div>
                      <div className="text-xs font-semibold text-zinc-100 tabular-nums">{pk.toFixed(1)}</div>
                      <div className={`text-[9px] tabular-nums ${d >= 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                        {d >= 0 ? '+' : ''}
                        {d.toFixed(1)}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Right: Coupled 5-Organ ODE Trajectory Charts & Mutant Selection Window */}
        <div className="xl:col-span-8 rounded-2xl bg-[#101115] border border-white/[0.08] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-white/[0.07]">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-teal-400" />
              <h2 className="text-sm font-semibold text-zinc-100">
                Target-Cell-Limited Within-Host Trajectories
              </h2>
            </div>

            <div className="flex items-center rounded-xl bg-[#09090B] border border-white/[0.08] p-0.5">
              <button
                type="button"
                onClick={() => setViewMode('wt_vs_mut')}
                className={`px-3 py-1.5 rounded-lg text-[11px] font-mono transition-all ${
                  viewMode === 'wt_vs_mut'
                    ? 'bg-white/[0.09] text-teal-300'
                    : 'text-zinc-500 hover:text-zinc-300'
                }`}
              >
                Organ Viral Load (WT vs Mut)
              </button>
              <button
                type="button"
                onClick={() => setViewMode('msw')}
                className={`px-3 py-1.5 rounded-lg text-[11px] font-mono transition-all ${
                  viewMode === 'msw'
                    ? 'bg-rose-500/15 text-rose-300 border border-rose-500/30'
                    : 'text-zinc-500 hover:text-zinc-300'
                }`}
              >
                Intra-Host MSW Sweep
              </button>
            </div>
          </div>

          {viewMode === 'wt_vs_mut' ? (
            <>
              <div className="flex flex-wrap items-center gap-1.5">
                {(['all', 'nasal', 'lung', 'gut', 'cns', 'liver'] as const).map((o) => (
                  <button
                    key={o}
                    type="button"
                    onClick={() => setFocusOrgan(o)}
                    className={`px-2.5 py-1 rounded-lg text-[10px] font-mono uppercase border transition-colors ${
                      focusOrgan === o
                        ? 'bg-[#16181F] text-teal-300 border-teal-400/40'
                        : 'text-zinc-400 border-white/[0.06] hover:text-zinc-200'
                    }`}
                  >
                    {o}
                  </button>
                ))}
                <span className="ml-auto text-[10px] font-mono text-zinc-500">
                  Solid = Mutant • Dashed = WT Baseline
                </span>
              </div>

              <div className="h-[420px] w-full rounded-xl bg-[#09090B] border border-white/[0.06] p-3">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 10, right: 16, left: -8, bottom: 12 }}>
                    <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                    <XAxis
                      dataKey="day"
                      stroke="#71717A"
                      fontSize={10}
                      label={{ value: 'Days Post-Infection', position: 'insideBottom', offset: -6, fill: '#71717A', fontSize: 10 }}
                    />
                    <YAxis
                      stroke="#71717A"
                      fontSize={10}
                      domain={[0, 8.5]}
                      label={{ value: 'Pathogen Load (log10)', angle: -90, position: 'insideLeft', fill: '#71717A', fontSize: 10 }}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#09090B',
                        borderColor: 'rgba(255,255,255,0.12)',
                        fontSize: '11px',
                        fontFamily: 'JetBrains Mono, monospace',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    {organsToPlot.map((org) => (
                      <Line
                        key={`${org}_mut`}
                        type="monotone"
                        dataKey={`${org}_mut`}
                        name={`${org.toUpperCase()} (Mut)`}
                        stroke={ORGAN_COLORS[org]}
                        strokeWidth={2.3}
                        dot={false}
                      />
                    ))}
                    {focusOrgan !== 'all' && (
                      <Line
                        type="monotone"
                        dataKey={`${focusOrgan}_wt`}
                        name={`${focusOrgan.toUpperCase()} (WT)`}
                        stroke="#71717A"
                        strokeWidth={1.8}
                        strokeDasharray="5 5"
                        dot={false}
                      />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </>
          ) : (
            <div className="space-y-4">
              {odeResult?.msw?.source_sink_alert && (
                <div className="rounded-xl bg-rose-500/12 border border-rose-500/30 p-3.5 flex items-start gap-2.5 text-xs text-rose-200">
                  <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                  <div>
                    <div className="font-mono font-semibold uppercase text-[11px] text-rose-300">
                      {odeResult.msw.msw_status}
                    </div>
                    <p className="mt-0.5">{odeResult.msw.source_sink_alert}</p>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="rounded-xl bg-[#09090B] border border-white/[0.06] p-3.5">
                  <div className="text-[11px] font-mono text-zinc-300 mb-2">
                    Intra-Host Mutant Dominance (%) Under Co-Infection
                  </div>
                  <div className="h-[300px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData}>
                        <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                        <XAxis dataKey="day" stroke="#71717A" fontSize={10} />
                        <YAxis domain={[0, 100]} stroke="#71717A" fontSize={10} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#09090B',
                            borderColor: 'rgba(255,255,255,0.12)',
                            fontSize: '10px',
                            fontFamily: 'JetBrains Mono, monospace',
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: '10px' }} />
                        {(['nasal', 'lung', 'cns'] as const).map((org) => (
                          <Line
                            key={org}
                            type="monotone"
                            dataKey={`${org}_freq`}
                            name={`${org.toUpperCase()} Mut %`}
                            stroke={ORGAN_COLORS[org]}
                            strokeWidth={2}
                            dot={false}
                          />
                        ))}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-xl bg-[#09090B] border border-white/[0.06] p-3.5">
                  <div className="text-[11px] font-mono text-zinc-300 mb-2 flex items-center gap-1.5">
                    <TrendingUp className="w-3.5 h-3.5 text-amber-400" />
                    Mutant Selection Window ({odeResult?.msw?.sweep_parameter})
                  </div>
                  <div className="h-[300px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={odeResult?.msw?.msw_sweep || []}>
                        <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                        <XAxis dataKey="pressure" stroke="#71717A" fontSize={10} />
                        <YAxis stroke="#71717A" fontSize={10} />
                        <ReferenceLine y={1.0} stroke="#52525B" strokeDasharray="3 3" />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#09090B',
                            borderColor: 'rgba(255,255,255,0.12)',
                            fontSize: '10px',
                            fontFamily: 'JetBrains Mono, monospace',
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: '10px' }} />
                        <Line type="monotone" dataKey="wt_reff" name="WT R_eff" stroke="#71717A" strokeWidth={2} />
                        <Line type="monotone" dataKey="mutant_reff" name="Mutant R_eff" stroke="#F43F5E" strokeWidth={2.2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
