'use client';

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Cpu,
  Gauge,
  Hash,
  History,
  Play,
  Sliders,
  Sparkles,
  TrendingUp,
  XCircle,
} from 'lucide-react';
import { api } from '@/lib/api';
import type {
  ConvergenceResponse,
  SensitivityResponse,
  SimulationParamSpec,
  SimulationRunResponse,
  SimulationSystemMeta,
} from '@/lib/types';
import { EpistemicBadge, ProvenanceBadge } from './EpistemicBadge';
import { PlotlyChart } from './PlotlyChart';

type MathSubTab = 'trajectories' | 'sensitivity' | 'convergence' | 'history';

const ALL_SOLVERS = ['RK23', 'RK45', 'DOP853', 'Radau', 'BDF'] as const;
const ALL_TOLS = [1e-3, 1e-5, 1e-7, 1e-9] as const;

interface MathWorkbenchProps {
  onInspectElsigNode?: (nodeId: string) => void;
}

function normalizeParamSpecs(
  raw: Record<string, SimulationParamSpec> | SimulationParamSpec[] | Record<string, SimulationParamSpec | number> | undefined
): Array<SimulationParamSpec & { key: string }> {
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw.map((spec, idx) => ({
      ...spec,
      key: spec.name || `param_${idx}`,
    }));
  }
  return Object.entries(raw).map(([key, val]) => {
    if (typeof val === 'number') {
      return {
        key,
        name: key,
        label: key,
        default: val,
        min: val - 10,
        max: val + 10,
      };
    }
    return {
      ...val,
      key: val.name || key,
    };
  });
}

function normalizeEquations(sys: SimulationSystemMeta | null): string[] {
  if (!sys) return [];
  if (Array.isArray(sys.latex_equations) && sys.latex_equations.length > 0) {
    return sys.latex_equations;
  }
  if (Array.isArray(sys.equations_latex)) return sys.equations_latex;
  if (typeof sys.equations_latex === 'string') return [sys.equations_latex];
  if (Array.isArray(sys.equations_text)) return sys.equations_text;
  if (typeof sys.equations_text === 'string') return [sys.equations_text];
  return [];
}

function formatSci(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  if (val === 0) return '0.00e+0';
  if (Math.abs(val) < 1e-3 || Math.abs(val) >= 1e4) return val.toExponential(2);
  return val.toFixed(4);
}

export const MathWorkbench: React.FC<MathWorkbenchProps> = ({ onInspectElsigNode }) => {
  const [subTab, setSubTab] = useState<MathSubTab>('trajectories');

  const [systems, setSystems] = useState<SimulationSystemMeta[]>([]);
  const [loadingSystems, setLoadingSystems] = useState(true);
  const [systemsError, setSystemsError] = useState<string | null>(null);

  const [selectedSystemId, setSelectedSystemId] = useState<string>('damped_harmonic_oscillator');
  const [params, setParams] = useState<Record<string, number>>({});
  const [ics, setIcs] = useState<Record<string, number>>({});
  const [tEnd, setTEnd] = useState<number>(20);
  const [nPoints, setNPoints] = useState<number>(400);
  const [method, setMethod] = useState<string>('RK45');
  const [rtol, setRtol] = useState<number>(1e-6);
  const [atol, setAtol] = useState<number>(1e-9);
  const [runLabel, setRunLabel] = useState<string>('Verified Baseline Run');

  const [runResult, setRunResult] = useState<SimulationRunResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);

  // Sensitivity state
  const [outputMetric, setOutputMetric] = useState<string>('');
  const [perturbFrac, setPerturbFrac] = useState<number>(0.15);
  const [sobolSamples, setSobolSamples] = useState<number>(64);
  const [sweepParamX, setSweepParamX] = useState<string>('');
  const [sweepParamY, setSweepParamY] = useState<string>('');
  const [sweepGrid, setSweepGrid] = useState<number>(10);
  const [sensResult, setSensResult] = useState<SensitivityResponse | null>(null);
  const [runningSens, setRunningSens] = useState(false);
  const [sensError, setSensError] = useState<string | null>(null);

  // Convergence state
  const [convMethods, setConvMethods] = useState<string[]>(['RK23', 'RK45', 'DOP853', 'Radau']);
  const [convResult, setConvResult] = useState<ConvergenceResponse | null>(null);
  const [runningConv, setRunningConv] = useState(false);
  const [convError, setConvError] = useState<string | null>(null);

  // Persisted run history
  const [runHistory, setRunHistory] = useState<SimulationRunResponse[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(false);

  const refreshHistory = useCallback(async () => {
    setLoadingHistory(true);
    try {
      const runs = await api.listSimulationRuns();
      setRunHistory(runs);
    } catch {
      // non-fatal
    } finally {
      setLoadingHistory(false);
    }
  }, []);

  // Load 3 non-biological mathematical systems
  useEffect(() => {
    let cancelled = false;
    setLoadingSystems(true);
    api
      .getSimulationSystems()
      .then((list) => {
        if (cancelled) return;
        setSystems(list);
        if (list.length > 0) {
          setSelectedSystemId(list[0].system_id);
        }
      })
      .catch((err) => {
        if (!cancelled) setSystemsError(err?.message || 'Failed to load SciPy ODE systems');
      })
      .finally(() => {
        if (!cancelled) setLoadingSystems(false);
      });
    void refreshHistory();
    return () => {
      cancelled = true;
    };
  }, [refreshHistory]);

  const activeSystem = useMemo(
    () => systems.find((s) => s.system_id === selectedSystemId) || null,
    [systems, selectedSystemId]
  );

  const paramSpecs = useMemo(() => normalizeParamSpecs(activeSystem?.parameters), [activeSystem]);
  const icSpecs = useMemo(
    () => normalizeParamSpecs(activeSystem?.initial_conditions),
    [activeSystem]
  );

  const outputMetricOptions = useMemo(() => {
    if (!activeSystem?.output_metrics) return [];
    return activeSystem.output_metrics.map((m) =>
      typeof m === 'string' ? { name: m, label: m } : { name: m.name, label: m.label || m.name }
    );
  }, [activeSystem]);

  // Reset defaults & auto-execute preview simulation when activeSystem changes
  useEffect(() => {
    if (!activeSystem) return;
    const defaultParams: Record<string, number> = {};
    paramSpecs.forEach((p) => {
      defaultParams[p.key] = p.default;
    });
    const defaultIcs: Record<string, number> = {};
    icSpecs.forEach((ic) => {
      defaultIcs[ic.key] = ic.default;
    });
    setParams(defaultParams);
    setIcs(defaultIcs);
    setTEnd(activeSystem.default_t_span?.[1] ?? 20);
    setRunLabel(`${activeSystem.short_name || activeSystem.name} Baseline`);
    setOutputMetric(
      activeSystem.default_output_metric || outputMetricOptions[0]?.name || ''
    );
    setSweepParamX(paramSpecs[0]?.key || '');
    setSweepParamY(paramSpecs[1]?.key || paramSpecs[0]?.key || '');
    setSensResult(null);
    setConvResult(null);

    // Run non-persisted live preview immediately so plots are populated on arrival
    let cancelled = false;
    setRunning(true);
    setRunError(null);
    api
      .runSimulation({
        system_id: activeSystem.system_id,
        parameters: defaultParams,
        initial_conditions: defaultIcs,
        t_span: [activeSystem.default_t_span?.[0] ?? 0, activeSystem.default_t_span?.[1] ?? 20],
        n_points: 400,
        method: 'RK45',
        rtol: 1e-6,
        atol: 1e-9,
        persist: false,
        label: `${activeSystem.name} Preview`,
      })
      .then((res) => {
        if (!cancelled) setRunResult(res);
      })
      .catch((err) => {
        if (!cancelled) setRunError(err?.message || 'Simulation preview failed');
      })
      .finally(() => {
        if (!cancelled) setRunning(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeSystem, paramSpecs, icSpecs, outputMetricOptions]);

  const handleRunSimulation = async (persist: boolean) => {
    if (!activeSystem) return;
    setRunning(true);
    setRunError(null);
    try {
      const res = await api.runSimulation({
        system_id: activeSystem.system_id,
        parameters: params,
        initial_conditions: ics,
        t_span: [0, tEnd],
        n_points: nPoints,
        method,
        rtol,
        atol,
        persist,
        label: runLabel.trim() || `${activeSystem.name} (${method})`,
      });
      setRunResult(res);
      if (persist) {
        void refreshHistory();
      }
    } catch (err: any) {
      setRunError(err?.message || 'ODE integration failed');
    } finally {
      setRunning(false);
    }
  };

  const handleRunSensitivity = async () => {
    if (!activeSystem) return;
    setRunningSens(true);
    setSensError(null);
    try {
      const sweepPair: [string, string] | undefined =
        sweepParamX && sweepParamY && sweepParamX !== sweepParamY
          ? [sweepParamX, sweepParamY]
          : undefined;
      const res = await api.runSensitivity({
        system_id: activeSystem.system_id,
        base_parameters: params,
        initial_conditions: ics,
        t_span: [0, tEnd],
        output_metric: outputMetric || undefined,
        perturbation_frac: perturbFrac,
        n_samples: sobolSamples,
        sweep_params: sweepPair,
        sweep_grid_size: sweepGrid,
      });
      setSensResult(res);
    } catch (err: any) {
      setSensError(err?.message || 'Sensitivity analysis failed');
    } finally {
      setRunningSens(false);
    }
  };

  const handleRunConvergence = async () => {
    if (!activeSystem || convMethods.length === 0) return;
    setRunningConv(true);
    setConvError(null);
    try {
      const res = await api.runConvergence({
        system_id: activeSystem.system_id,
        parameters: params,
        initial_conditions: ics,
        t_span: [0, tEnd],
        methods: convMethods,
        tolerances: [...ALL_TOLS],
      });
      setConvResult(res);
    } catch (err: any) {
      setConvError(err?.message || 'Convergence benchmark failed');
    } finally {
      setRunningConv(false);
    }
  };

  const equations = normalizeEquations(activeSystem);

  return (
    <div className="space-y-4 workspace-enter">
      {/* Header Row */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-violet-400">
              SciPy Reusable ODE Solver &amp; Uncertainty Engine
            </span>
            <EpistemicBadge status="COMPUTATIONAL_VERIFIED" />
            <ProvenanceBadge source="Non-Biological Reference Systems" license="BSD-3 (SciPy / NumPy)" />
          </div>
          <h1 className="font-serif text-3xl text-slate-50 tracking-tight mt-1">
            Mathematical Computing &amp; Numerical Simulation Workbench
          </h1>
        </div>

        {/* Sub-tab switcher */}
        <div className="flex flex-wrap items-center gap-1 p-1 rounded-xl bg-[#0c101b] border border-white/[0.08]">
          {(
            [
              { id: 'trajectories', label: 'Trajectories & Phase', icon: Activity },
              { id: 'sensitivity', label: 'OAT & Sobol Sensitivity', icon: Sliders },
              { id: 'convergence', label: 'Solver Convergence', icon: Gauge },
              { id: 'history', label: `Run History (${runHistory.length})`, icon: History },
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

      {/* 3 Non-Biological Mathematical System Selector Cards */}
      {systemsError && (
        <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs font-mono text-rose-300">
          {systemsError}
        </div>
      )}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {loadingSystems && (
          <div className="md:col-span-3 surface-panel rounded-2xl p-6 text-center text-xs font-mono text-cyan-400 animate-pulse">
            LOADING SCIPY MATHEMATICAL VERIFICATION SYSTEMS...
          </div>
        )}
        {systems.map((sys) => {
          const active = sys.system_id === selectedSystemId;
          const eqs = normalizeEquations(sys);
          return (
            <button
              key={sys.system_id}
              type="button"
              onClick={() => setSelectedSystemId(sys.system_id)}
              className={`text-left p-4 rounded-2xl border transition-all active:scale-[0.99] ${
                active
                  ? 'bg-cyan-500/10 border-cyan-400/45 shadow-[inset_0_1px_0_0_rgba(34,211,238,0.18)]'
                  : 'bg-[#0c101b]/90 border-white/[0.08] hover:border-white/[0.16]'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-mono uppercase tracking-wider text-violet-300">
                  {sys.domain || 'Non-Biological Dynamical System'}
                </span>
                <span className="px-1.5 py-0.5 rounded bg-cyan-500/12 text-cyan-300 border border-cyan-500/25 font-mono text-[9px]">
                  EXACT VERIFIED
                </span>
              </div>
              <div className="text-sm font-semibold text-slate-100 mt-1">{sys.name}</div>
              {eqs.length > 0 && (
                <div className="mt-2 p-2 rounded-lg bg-[#070b15] border border-white/[0.06] font-mono text-[10px] text-cyan-200/90 truncate">
                  {eqs[0]}
                </div>
              )}
              <p className="text-[11px] text-slate-400 mt-1.5 line-clamp-2 leading-relaxed">
                {sys.description}
              </p>
            </button>
          );
        })}
      </div>

      {/* Main Split: Parameter & Solver Instrumentation Rail + Analytical Validation & Plotly Deck */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Left Control Panel */}
        <div className="xl:col-span-4 surface-panel rounded-2xl p-4 space-y-4 h-fit">
          {/* Governing Equations Box */}
          {activeSystem && (
            <div className="p-3 rounded-xl bg-[#070b15] border border-white/[0.08] space-y-1.5">
              <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                Governing ODE Equations
              </div>
              {equations.map((eq, i) => (
                <div key={i} className="font-mono text-[11px] text-cyan-200 break-words leading-relaxed">
                  {eq}
                </div>
              ))}
              {(activeSystem.validation_criteria || activeSystem.validation_description) && (
                <div className="pt-1.5 mt-1.5 border-t border-white/[0.06] text-[10px] text-emerald-300/90 leading-relaxed">
                  <strong>Verification:</strong>{' '}
                  {activeSystem.validation_criteria || activeSystem.validation_description}
                </div>
              )}
            </div>
          )}

          {/* Solver & Tolerance Settings */}
          <div className="space-y-2.5">
            <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
              SciPy solve_ivp Integrator
            </div>
            <div className="flex flex-wrap gap-1">
              {ALL_SOLVERS.map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setMethod(m)}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-mono border transition-colors ${
                    method === m
                      ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/45'
                      : 'bg-[#070b15] text-slate-400 border-white/[0.08] hover:text-slate-200'
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[10px] font-mono uppercase text-slate-500 mb-1">
                  rtol
                </label>
                <select
                  value={rtol}
                  onChange={(e) => setRtol(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-cyan-200 outline-none"
                >
                  {[1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10].map((v) => (
                    <option key={v} value={v}>
                      {v.toExponential(0)}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-mono uppercase text-slate-500 mb-1">
                  atol
                </label>
                <select
                  value={atol}
                  onChange={(e) => setAtol(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-cyan-200 outline-none"
                >
                  {[1e-6, 1e-8, 1e-9, 1e-10, 1e-12].map((v) => (
                    <option key={v} value={v}>
                      {v.toExponential(0)}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-mono uppercase text-slate-500 mb-1">
                  Horizon t_end
                </label>
                <input
                  type="number"
                  min={1}
                  max={200}
                  step={1}
                  value={tEnd}
                  onChange={(e) => setTEnd(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 tabular-nums outline-none"
                />
              </div>
              <div>
                <label className="block text-[10px] font-mono uppercase text-slate-500 mb-1">
                  Sample Points
                </label>
                <input
                  type="number"
                  min={50}
                  max={2000}
                  step={50}
                  value={nPoints}
                  onChange={(e) => setNPoints(Number(e.target.value))}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 tabular-nums outline-none"
                />
              </div>
            </div>
          </div>

          {/* Model Parameters Sliders */}
          <div className="space-y-2.5 pt-2 border-t border-white/[0.06]">
            <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
              System Parameters
            </div>
            {paramSpecs.map((spec) => {
              const val = params[spec.key] ?? spec.default;
              const step = spec.step ?? Number(((spec.max - spec.min) / 100).toPrecision(2));
              return (
                <div key={spec.key} className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-slate-300">
                      {spec.label || spec.key}{' '}
                      {spec.units || spec.unit ? (
                        <span className="text-slate-500">({spec.units || spec.unit})</span>
                      ) : null}
                    </span>
                    <span className="text-cyan-300 tabular-nums font-semibold">
                      {Number(val).toFixed(3)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={spec.min}
                    max={spec.max}
                    step={step > 0 ? step : 0.01}
                    value={val}
                    onChange={(e) =>
                      setParams((prev) => ({ ...prev, [spec.key]: Number(e.target.value) }))
                    }
                    className="w-full lab-slider"
                  />
                </div>
              );
            })}
          </div>

          {/* Initial Conditions Sliders */}
          <div className="space-y-2.5 pt-2 border-t border-white/[0.06]">
            <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
              Initial Conditions y(0)
            </div>
            {icSpecs.map((spec) => {
              const val = ics[spec.key] ?? spec.default;
              const step = spec.step ?? Number(((spec.max - spec.min) / 100).toPrecision(2));
              return (
                <div key={spec.key} className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-slate-300">{spec.label || spec.key}</span>
                    <span className="text-amber-300 tabular-nums font-semibold">
                      {Number(val).toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={spec.min}
                    max={spec.max}
                    step={step > 0 ? step : 0.1}
                    value={val}
                    onChange={(e) =>
                      setIcs((prev) => ({ ...prev, [spec.key]: Number(e.target.value) }))
                    }
                    className="w-full lab-slider"
                  />
                </div>
              );
            })}
          </div>

          {/* Run Label & Actions */}
          <div className="space-y-2 pt-2 border-t border-white/[0.06]">
            <input
              type="text"
              value={runLabel}
              onChange={(e) => setRunLabel(e.target.value)}
              placeholder="Run label for provenance ledger..."
              className="w-full px-3 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs text-slate-200 outline-none focus:border-cyan-400/45"
            />
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={running}
                onClick={() => void handleRunSimulation(false)}
                className="inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.12] text-xs font-mono text-slate-200 active:scale-[0.99] transition-all"
              >
                <Play className="w-3.5 h-3.5" />
                {running ? 'SOLVING...' : 'Quick Solve'}
              </button>
              <button
                type="button"
                disabled={running}
                onClick={() => void handleRunSimulation(true)}
                className="inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/45 text-xs font-mono font-semibold text-cyan-100 active:scale-[0.99] transition-all"
              >
                <Sparkles className="w-3.5 h-3.5" />
                Run &amp; Persist ELSIG
              </button>
            </div>
          </div>
        </div>

        {/* Right Workspace Deck */}
        <div className="xl:col-span-8 space-y-4">
          {/* Live Validation Telemetry Banner */}
          {runError && (
            <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs font-mono text-rose-300">
              {runError}
            </div>
          )}

          {runResult && (
            <div
              className={`rounded-2xl p-4 border space-y-3 ${
                runResult.validation?.passed
                  ? 'bg-emerald-500/[0.06] border-emerald-500/30'
                  : 'bg-amber-500/[0.07] border-amber-500/30'
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 flex-wrap">
                  {runResult.validation?.passed ? (
                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-emerald-500/15 text-emerald-300 border border-emerald-500/35 text-[11px] font-mono font-semibold">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      ANALYTICAL / CONSERVATION CHECK PASSED
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-amber-500/15 text-amber-300 border border-amber-500/35 text-[11px] font-mono font-semibold">
                      <XCircle className="w-3.5 h-3.5" />
                      TOLERANCE THRESHOLD EXCEEDED
                    </span>
                  )}
                  <EpistemicBadge status={runResult.epistemic_status} compact />
                </div>

                <div className="flex items-center gap-2 text-[10px] font-mono">
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#070b15] border border-white/[0.08] text-slate-300">
                    <Hash className="w-3 h-3 text-cyan-400" />
                    {runResult.run_hash.slice(0, 14)}
                  </span>
                  {runResult.elsig_node_id && onInspectElsigNode && (
                    <button
                      type="button"
                      onClick={() => onInspectElsigNode(runResult.elsig_node_id!)}
                      className="px-2 py-0.5 rounded bg-violet-500/15 text-violet-300 border border-violet-500/30 hover:bg-violet-500/25"
                    >
                      ELSIG: {runResult.elsig_node_id}
                    </button>
                  )}
                </div>
              </div>

              <p className="text-xs font-mono text-slate-300 leading-relaxed">
                {runResult.validation?.details}
              </p>

              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 font-mono tabular-nums">
                <div className="p-2 rounded-xl bg-[#070b15]/90 border border-white/[0.06]">
                  <div className="text-[9px] uppercase text-slate-500">Max Abs Err (L∞)</div>
                  <div className="text-xs text-cyan-300 font-semibold mt-0.5">
                    {formatSci(runResult.validation?.max_abs_error)}
                  </div>
                </div>
                <div className="p-2 rounded-xl bg-[#070b15]/90 border border-white/[0.06]">
                  <div className="text-[9px] uppercase text-slate-500">L2 Rel Error</div>
                  <div className="text-xs text-cyan-300 font-semibold mt-0.5">
                    {formatSci(runResult.validation?.l2_rel_error)}
                  </div>
                </div>
                <div className="p-2 rounded-xl bg-[#070b15]/90 border border-white/[0.06]">
                  <div className="text-[9px] uppercase text-slate-500">Conserv. Drift</div>
                  <div className="text-xs text-emerald-300 font-semibold mt-0.5">
                    {runResult.validation?.conservation_drift != null
                      ? formatSci(runResult.validation.conservation_drift)
                      : 'N/A (Open)'}
                  </div>
                </div>
                <div className="p-2 rounded-xl bg-[#070b15]/90 border border-white/[0.06]">
                  <div className="text-[9px] uppercase text-slate-500">Solver NFEV</div>
                  <div className="text-xs text-slate-100 font-semibold mt-0.5">
                    {runResult.solver_stats?.nfev?.toLocaleString() ?? '—'} ({runResult.method})
                  </div>
                </div>
                <div className="p-2 rounded-xl bg-[#070b15]/90 border border-white/[0.06]">
                  <div className="text-[9px] uppercase text-slate-500">Wall Time</div>
                  <div className="text-xs text-amber-300 font-semibold mt-0.5">
                    {runResult.elapsed_ms.toFixed(2)} ms
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 1: TRAJECTORIES, PHASE SPACE (2D/3D) & ENERGY/RESIDUAL */}
          {subTab === 'trajectories' && runResult?.plotly_figures && (
            <div className="space-y-4">
              {runResult.plotly_figures.trajectory && (
                <div className="surface-panel rounded-2xl p-3">
                  <PlotlyChart figure={runResult.plotly_figures.trajectory} height={350} />
                </div>
              )}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {runResult.plotly_figures.phase_portrait && (
                  <div className="surface-panel rounded-2xl p-3">
                    <PlotlyChart figure={runResult.plotly_figures.phase_portrait} height={370} />
                  </div>
                )}
                {runResult.plotly_figures.error_or_energy && (
                  <div className="surface-panel rounded-2xl p-3">
                    <PlotlyChart figure={runResult.plotly_figures.error_or_energy} height={370} />
                  </div>
                )}
              </div>
            </div>
          )}

          {/* TAB 2: SENSITIVITY ANALYSIS STUDIO (OAT TORNADO + SOBOL + 2D CONTOUR) */}
          {subTab === 'sensitivity' && (
            <div className="space-y-4">
              <div className="surface-panel rounded-2xl p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                    <TrendingUp className="w-4 h-4 text-cyan-400" />
                    OAT Local Elasticity + Saltelli/Sobol QMC Global Sensitivity + 2D Sweep
                  </h2>
                  <button
                    type="button"
                    disabled={runningSens}
                    onClick={() => void handleRunSensitivity()}
                    className="px-4 py-1.5 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/45 text-xs font-mono font-semibold text-cyan-100"
                  >
                    {runningSens ? 'RUNNING SOBOL QMC & SWEEP...' : 'Execute Sensitivity Studio'}
                  </button>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-500 mb-1">
                      Observable Metric
                    </label>
                    <select
                      value={outputMetric}
                      onChange={(e) => setOutputMetric(e.target.value)}
                      className="w-full px-2 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                    >
                      {outputMetricOptions.map((m) => (
                        <option key={m.name} value={m.name}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-500 mb-1">
                      Perturbation ±%
                    </label>
                    <select
                      value={perturbFrac}
                      onChange={(e) => setPerturbFrac(Number(e.target.value))}
                      className="w-full px-2 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                    >
                      {[0.05, 0.1, 0.15, 0.25, 0.35].map((f) => (
                        <option key={f} value={f}>
                          ±{Math.round(f * 100)}%
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-500 mb-1">
                      Sobol N (Base 2)
                    </label>
                    <select
                      value={sobolSamples}
                      onChange={(e) => setSobolSamples(Number(e.target.value))}
                      className="w-full px-2 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                    >
                      {[32, 64, 128, 256].map((n) => (
                        <option key={n} value={n}>
                          {n} samples
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-500 mb-1">
                      2D Sweep X
                    </label>
                    <select
                      value={sweepParamX}
                      onChange={(e) => setSweepParamX(e.target.value)}
                      className="w-full px-2 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                    >
                      {paramSpecs.map((p) => (
                        <option key={p.key} value={p.key}>
                          {p.key}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] font-mono uppercase text-slate-500 mb-1">
                      2D Sweep Y ({sweepGrid}×{sweepGrid})
                    </label>
                    <div className="flex gap-1">
                      <select
                        value={sweepParamY}
                        onChange={(e) => setSweepParamY(e.target.value)}
                        className="flex-1 px-2 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 outline-none"
                      >
                        {paramSpecs.map((p) => (
                          <option key={p.key} value={p.key}>
                            {p.key}
                          </option>
                        ))}
                      </select>
                      <select
                        value={sweepGrid}
                        onChange={(e) => setSweepGrid(Number(e.target.value))}
                        className="w-14 px-1 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-[11px] font-mono text-slate-200 outline-none"
                      >
                        {[8, 10, 12, 16].map((g) => (
                          <option key={g} value={g}>
                            {g}²
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>

                {sensError && (
                  <div className="p-2.5 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
                    {sensError}
                  </div>
                )}
              </div>

              {sensResult?.plotly_figures ? (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  {sensResult.plotly_figures.tornado && (
                    <div className="surface-panel rounded-2xl p-3">
                      <PlotlyChart figure={sensResult.plotly_figures.tornado} height={350} />
                    </div>
                  )}
                  {sensResult.plotly_figures.sobol_bars && (
                    <div className="surface-panel rounded-2xl p-3">
                      <PlotlyChart figure={sensResult.plotly_figures.sobol_bars} height={350} />
                    </div>
                  )}
                  {sensResult.plotly_figures.sweep_heatmap && (
                    <div className="lg:col-span-2 surface-panel rounded-2xl p-3">
                      <PlotlyChart figure={sensResult.plotly_figures.sweep_heatmap} height={370} />
                    </div>
                  )}
                </div>
              ) : (
                <div className="surface-panel rounded-2xl p-10 text-center text-xs font-mono text-slate-500">
                  Configure observable metric &amp; perturbation range above and click &ldquo;Execute Sensitivity Studio&rdquo; to compute Tornado elasticity, Sobol S₁/Sₜ variance decomposition, and 2D contour response surface.
                </div>
              )}
            </div>
          )}

          {/* TAB 3: SOLVER CONVERGENCE BENCHMARK */}
          {subTab === 'convergence' && (
            <div className="space-y-4">
              <div className="surface-panel rounded-2xl p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                      <Cpu className="w-4 h-4 text-cyan-400" />
                      Multi-Solver Convergence &amp; NFEV Pareto Frontier Benchmark
                    </h2>
                    <p className="text-[11px] font-mono text-slate-400">
                      Evaluates rtol ∈ {'{1e-3, 1e-5, 1e-7, 1e-9}'} against exact analytical / high-order reference.
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={runningConv || convMethods.length === 0}
                    onClick={() => void handleRunConvergence()}
                    className="px-4 py-1.5 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/45 text-xs font-mono font-semibold text-cyan-100"
                  >
                    {runningConv ? 'BENCHMARKING SOLVERS...' : 'Run Convergence Benchmark'}
                  </button>
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[10px] font-mono uppercase text-slate-400 mr-1">
                    Active Methods:
                  </span>
                  {ALL_SOLVERS.map((m) => {
                    const checked = convMethods.includes(m);
                    return (
                      <button
                        key={m}
                        type="button"
                        onClick={() =>
                          setConvMethods((prev) =>
                            checked ? prev.filter((x) => x !== m) : [...prev, m]
                          )
                        }
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-mono border transition-colors ${
                          checked
                            ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35'
                            : 'bg-[#070b15] text-slate-500 border-white/[0.06]'
                        }`}
                      >
                        {m}
                      </button>
                    );
                  })}
                </div>

                {convError && (
                  <div className="p-2.5 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
                    {convError}
                  </div>
                )}
              </div>

              {convResult ? (
                <>
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    {convResult.plotly_figures?.convergence_error_vs_tol && (
                      <div className="surface-panel rounded-2xl p-3">
                        <PlotlyChart
                          figure={convResult.plotly_figures.convergence_error_vs_tol}
                          height={360}
                        />
                      </div>
                    )}
                    {convResult.plotly_figures?.efficiency_error_vs_nfev && (
                      <div className="surface-panel rounded-2xl p-3">
                        <PlotlyChart
                          figure={convResult.plotly_figures.efficiency_error_vs_nfev}
                          height={360}
                        />
                      </div>
                    )}
                  </div>

                  {/* Benchmark Table */}
                  <div className="surface-panel rounded-2xl p-4 overflow-x-auto">
                    <table className="w-full text-left text-[11px] font-mono tabular-nums">
                      <thead className="text-[10px] uppercase text-slate-400 border-b border-white/[0.08]">
                        <tr>
                          <th className="py-2 pr-3">Method</th>
                          <th className="py-2 pr-3">rtol</th>
                          <th className="py-2 pr-3">Max Abs Error</th>
                          <th className="py-2 pr-3">L2 Rel Error</th>
                          <th className="py-2 pr-3">NFEV</th>
                          <th className="py-2">Time (ms)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.04] text-slate-300">
                        {convResult.records.map((rec, idx) => (
                          <tr key={`${rec.method}-${rec.rtol}-${idx}`}>
                            <td className="py-1.5 pr-3 text-cyan-300 font-semibold">{rec.method}</td>
                            <td className="py-1.5 pr-3">{rec.rtol.toExponential(0)}</td>
                            <td className="py-1.5 pr-3 text-emerald-300">
                              {formatSci(rec.max_abs_error)}
                            </td>
                            <td className="py-1.5 pr-3">{formatSci(rec.l2_rel_error)}</td>
                            <td className="py-1.5 pr-3">{rec.nfev}</td>
                            <td className="py-1.5 text-amber-300">{rec.elapsed_ms.toFixed(2)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <div className="surface-panel rounded-2xl p-10 text-center text-xs font-mono text-slate-500">
                  Click &ldquo;Run Convergence Benchmark&rdquo; to generate log-log Error vs. Tolerance and NFEV Pareto efficiency curves.
                </div>
              )}
            </div>
          )}

          {/* TAB 4: PERSISTED REPRODUCIBLE RUN HISTORY */}
          {subTab === 'history' && (
            <div className="surface-panel rounded-2xl p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-100">
                  Persisted Deterministic Simulation Ledger
                </h2>
                <button
                  type="button"
                  onClick={() => void refreshHistory()}
                  className="px-2.5 py-1 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] text-[10px] font-mono text-slate-300"
                >
                  Refresh
                </button>
              </div>

              {loadingHistory ? (
                <div className="py-8 text-center text-xs font-mono text-cyan-400 animate-pulse">
                  QUERYING SIMULATION_RUNS TABLE...
                </div>
              ) : runHistory.length === 0 ? (
                <div className="py-10 text-center text-xs font-mono text-slate-500">
                  No persisted simulation runs yet. Click &ldquo;Run &amp; Persist ELSIG&rdquo; to commit a deterministic artifact.
                </div>
              ) : (
                <div className="overflow-x-auto rounded-xl border border-white/[0.06] bg-[#070b15]">
                  <table className="w-full text-left text-[11px] font-mono tabular-nums">
                    <thead className="bg-[#0c101b] text-[10px] uppercase text-slate-400 border-b border-white/[0.06]">
                      <tr>
                        <th className="px-3 py-2">Label / System</th>
                        <th className="px-3 py-2">Solver</th>
                        <th className="px-3 py-2">L∞ Error</th>
                        <th className="px-3 py-2">SHA-256 Hash</th>
                        <th className="px-3 py-2">Status</th>
                        <th className="px-3 py-2">Action</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.04] text-slate-300">
                      {runHistory.map((r) => (
                        <tr key={r.run_id} className="hover:bg-white/[0.03]">
                          <td className="px-3 py-2">
                            <div className="text-slate-100 font-medium">{r.label || r.run_id}</div>
                            <div className="text-[10px] text-slate-500">{r.system_id}</div>
                          </td>
                          <td className="px-3 py-2 text-cyan-300">{r.method}</td>
                          <td className="px-3 py-2">{formatSci(r.validation?.max_abs_error)}</td>
                          <td className="px-3 py-2 text-slate-400">{r.run_hash.slice(0, 12)}</td>
                          <td className="px-3 py-2">
                            <EpistemicBadge status={r.epistemic_status} compact />
                          </td>
                          <td className="px-3 py-2">
                            <div className="flex items-center gap-2">
                              <button
                                type="button"
                                onClick={async () => {
                                  try {
                                    const full = await api.getSimulationRun(r.run_id);
                                    setRunResult(full);
                                    setSubTab('trajectories');
                                  } catch {
                                    // ignore
                                  }
                                }}
                                className="text-cyan-300 hover:underline"
                              >
                                Load
                              </button>
                              {r.elsig_node_id && onInspectElsigNode && (
                                <button
                                  type="button"
                                  onClick={() => onInspectElsigNode(r.elsig_node_id!)}
                                  className="text-violet-300 hover:underline"
                                >
                                  ELSIG
                                </button>
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
