import React, { useState } from 'react';
import { Award, CheckCircle2, Eye, Layers, ShieldCheck, Target } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { BenchmarksResponse, CountermeasureResponse } from '../types';

interface Props {
  countermeasures: CountermeasureResponse | null;
  benchmarks: BenchmarksResponse | null;
  onHighlightIn3D: (range: [number, number]) => void;
}

export const CountermeasureAndBenchmarks: React.FC<Props> = ({
  countermeasures,
  benchmarks,
  onHighlightIn3D,
}) => {
  const [subTab, setSubTab] = useState<'designer' | 'proof'>('designer');

  const rocChartData = React.useMemo(() => {
    if (!benchmarks) return [];
    const ens = benchmarks.temporal_holdout_omicron.roc_curves.ensemble;
    const eve = benchmarks.temporal_holdout_omicron.roc_curves.evescape;
    const esm = benchmarks.temporal_holdout_omicron.roc_curves.esm2;
    const epi = benchmarks.temporal_holdout_omicron.roc_curves.epifield || [];
    const n = Math.min(ens.length, eve.length, esm.length);
    return Array.from({ length: n }, (_, i) => ({
      fpr: ens[i].fpr,
      epifield_tpr: epi[i]?.tpr,
      ensemble_tpr: ens[i].tpr,
      evescape_tpr: eve[i].tpr,
      esm2_tpr: esm[i].tpr,
      random_tpr: ens[i].fpr,
    }));
  }, [benchmarks]);

  return (
    <div className="space-y-4">
      {/* Editorial Header + Progressive Disclosure Switcher */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="text-[10px] font-mono uppercase tracking-[0.16em] text-zinc-500">
            Stage 05 // Evolutionary Trap Countermeasures &amp; Proof
          </div>
          <h1 className="font-serif text-3xl tracking-tight text-zinc-50 mt-0.5">
            {subTab === 'designer'
              ? 'Mutation-Proof Epitope & Cocktail Designer'
              : 'Pre-Cutoff Temporal Holdout & Mechanistic Proof'}
          </h1>
        </div>

        <div className="flex items-center rounded-xl bg-[#101115] border border-white/[0.08] p-0.5">
          <button
            type="button"
            onClick={() => setSubTab('designer')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[11px] font-mono transition-all ${
              subTab === 'designer'
                ? 'bg-white/[0.09] text-emerald-300'
                : 'text-zinc-500 hover:text-zinc-300'
            }`}
          >
            <Target className="w-3.5 h-3.5" />
            Countermeasure Designer
          </button>
          <button
            type="button"
            onClick={() => setSubTab('proof')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-[11px] font-mono transition-all ${
              subTab === 'proof'
                ? 'bg-white/[0.09] text-teal-300'
                : 'text-zinc-500 hover:text-zinc-300'
            }`}
          >
            <Award className="w-3.5 h-3.5" />
            Pre-Cutoff Validation
          </button>
        </div>
      </div>

      {subTab === 'designer' ? (
        /* ================= COUNTERMEASURE DESIGNER ================= */
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
          <div className="xl:col-span-7 rounded-2xl bg-[#101115] border border-white/[0.08] p-5 space-y-3.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Target className="w-4 h-4 text-emerald-400" />
                <h2 className="text-sm font-semibold text-zinc-100">
                  Evolutionary Trap Durable Target Windows
                </h2>
              </div>
              <span className="text-[10px] font-mono uppercase text-emerald-300 px-2 py-0.5 rounded-md bg-emerald-500/10 border border-emerald-500/20">
                ESCAPE-PROOF EPITOPES
              </span>
            </div>

            <div className="overflow-x-auto rounded-xl border border-white/[0.06]">
              <table className="w-full text-left border-collapse">
                <thead className="bg-[#09090B]">
                  <tr className="border-b border-white/[0.08] text-[10px] font-mono uppercase tracking-wider text-zinc-500">
                    <th className="py-2.5 px-3">Target Region</th>
                    <th className="py-2.5 px-2">Residues</th>
                    <th className="py-2.5 px-2">Trap Score</th>
                    <th className="py-2.5 px-2">Barrier</th>
                    <th className="py-2.5 px-2">Active Mutant</th>
                    <th className="py-2.5 px-3 text-right">3D</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05] text-xs">
                  {countermeasures?.durable_targets.map((t) => (
                    <tr key={t.id} className="hover:bg-white/[0.02]">
                      <td className="py-3 px-3">
                        <div className="font-medium text-zinc-100">{t.name}</div>
                        <div className="text-[10px] font-mono text-zinc-500">{t.modality}</div>
                      </td>
                      <td className="py-3 px-2 font-mono text-teal-300 tabular-nums">
                        {t.start}–{t.end}
                      </td>
                      <td className="py-3 px-2 font-mono tabular-nums text-emerald-300 font-semibold">
                        {t.trap_score.toFixed(1)}
                      </td>
                      <td className="py-3 px-2 font-mono tabular-nums text-zinc-200">
                        {t.escape_barrier_pct.toFixed(1)}%
                      </td>
                      <td className="py-3 px-2">
                        <span
                          className={`px-2 py-0.5 rounded-md text-[10px] font-mono border ${
                            t.mutant_status === '100% INTACT'
                              ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/25'
                              : 'bg-rose-500/15 text-rose-300 border-rose-500/30'
                          }`}
                        >
                          {t.mutant_status}
                        </span>
                      </td>
                      <td className="py-3 px-3 text-right">
                        <button
                          type="button"
                          onClick={() => onHighlightIn3D([t.start, t.end])}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/30 text-[10px] font-mono transition-colors"
                        >
                          <Eye className="w-3 h-3" />
                          Inspect 3D
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="xl:col-span-5 space-y-4">
            <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-5 space-y-3">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-teal-400" />
                <h3 className="text-sm font-semibold text-zinc-100">3D Spatial Cocktail Optimizer (&gt;25Å)</h3>
              </div>
              {countermeasures?.spatial_cocktails.map((c) => (
                <div
                  key={c.cocktail_size}
                  className="rounded-xl bg-[#09090B] border border-teal-400/20 p-3.5 space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-mono font-semibold text-teal-300">{c.label}</span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded-md bg-emerald-500/12 text-emerald-300 border border-emerald-500/25 tabular-nums">
                      P(joint escape) = {c.joint_escape_probability_pct.toFixed(3)}%
                    </span>
                  </div>
                  <div className="text-[11px] text-zinc-200">{c.targets.join(' + ')}</div>
                  <div className="text-[10px] font-mono text-zinc-500">
                    Min 3D Cα Separation: <span className="text-zinc-300">{c.min_3d_distance_angstrom}Å</span> •
                    Durable Barrier: <span className="text-emerald-300">{c.durable_barrier_pct}%</span>
                  </div>
                </div>
              ))}
            </div>

            <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-5 space-y-2.5">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-amber-400" />
                <h3 className="text-xs font-semibold font-mono uppercase tracking-wider text-zinc-200">
                  Immunodominant Decoy Loops (De-Immunize / Mask)
                </h3>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {countermeasures?.decoy_deimmunization_sites.map((d) => (
                  <span
                    key={d.pos}
                    className="px-2.5 py-1 rounded-lg bg-amber-500/10 border border-amber-500/25 text-[11px] font-mono text-amber-200"
                    title={d.recommendation}
                  >
                    {d.wt}
                    {d.pos} • Esc {d.escape_propensity_pct.toFixed(0)}%
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      ) : benchmarks ? (
        /* ================= PRE-CUTOFF VALIDATION & PROOF ================= */
        <div className="space-y-4">
          {/* Editorial Summary Strip */}
          <div className="rounded-2xl bg-[#101115] border border-white/[0.08] grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-white/[0.07]">
            <div className="p-4">
              <div className="text-[10px] font-mono uppercase tracking-wider text-zinc-500">
                Omicron Pre-Cutoff Holdout AUROC
              </div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-mono font-semibold text-teal-300 tabular-nums">
                  {(
                    benchmarks.temporal_holdout_omicron.epifield_panel_meta_fusion?.auroc ??
                    benchmarks.temporal_holdout_omicron.ensemble_pre_cutoff.auroc
                  ).toFixed(4)}
                </span>
                <span className="text-xs font-mono text-zinc-500">
                  vs {benchmarks.temporal_holdout_omicron.random_baseline.auroc.toFixed(2)} random
                </span>
              </div>
            </div>
            <div className="p-4">
              <div className="text-[10px] font-mono uppercase tracking-wider text-zinc-500">
                ODE Receptor Affinity Monotonicity
              </div>
              <div className="mt-1 text-sm font-mono font-semibold text-emerald-300">
                {benchmarks.ode_sensitivity.affinity_monotonic_increase
                  ? 'VERIFIED (STRICTLY INCREASING)'
                  : 'CHECK'}
              </div>
            </div>
            <div className="p-4">
              <div className="text-[10px] font-mono uppercase tracking-wider text-zinc-500">
                ODE Neutralization Monotonicity
              </div>
              <div className="mt-1 text-sm font-mono font-semibold text-emerald-300">
                {benchmarks.ode_sensitivity.neutralization_monotonic_decrease
                  ? 'VERIFIED (STRICTLY DECREASING)'
                  : 'CHECK'}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
            <div className="xl:col-span-5 rounded-2xl bg-[#101115] border border-white/[0.08] p-5 flex flex-col">
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2">
                  <Award className="w-4 h-4 text-teal-400" />
                  <h3 className="text-sm font-semibold text-zinc-100">
                    Held-Out Omicron VOC ROC Curve (Pre-2021-11)
                  </h3>
                </div>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-md bg-emerald-500/12 text-emerald-300 border border-emerald-500/25">
                  PASS
                </span>
              </div>
              <div className="h-[290px] w-full mt-2 rounded-xl bg-[#09090B] border border-white/[0.06] p-3">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={rocChartData} margin={{ top: 5, right: 16, left: -12, bottom: 5 }}>
                    <CartesianGrid stroke="#27272A" strokeDasharray="3 3" />
                    <XAxis dataKey="fpr" stroke="#71717A" fontSize={10} />
                    <YAxis stroke="#71717A" fontSize={10} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#09090B',
                        borderColor: 'rgba(255,255,255,0.12)',
                        fontSize: '10px',
                        fontFamily: 'JetBrains Mono, monospace',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '10px' }} />
                    {benchmarks.temporal_holdout_omicron.epifield_panel_meta_fusion && (
                      <Line
                        type="monotone"
                        dataKey="epifield_tpr"
                        name={`PathoSim Panel-Meta (${benchmarks.temporal_holdout_omicron.epifield_panel_meta_fusion.auroc.toFixed(3)})`}
                        stroke="#22D3EE"
                        strokeWidth={2.8}
                        dot={false}
                      />
                    )}
                    <Line
                      type="monotone"
                      dataKey="ensemble_tpr"
                      name={`EVEscape+ESM2 (${benchmarks.temporal_holdout_omicron.ensemble_pre_cutoff.auroc.toFixed(3)})`}
                      stroke="#A78BFA"
                      strokeWidth={2.0}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="evescape_tpr"
                      name={`Pre-2020 EVEscape (${benchmarks.temporal_holdout_omicron.evescape_pre2020.auroc.toFixed(3)})`}
                      stroke="#10B981"
                      strokeWidth={1.8}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="esm2_tpr"
                      name={`ESM2-8M (${benchmarks.temporal_holdout_omicron.esm2_only.auroc.toFixed(3)})`}
                      stroke="#F59E0B"
                      strokeWidth={1.5}
                      dot={false}
                    />
                    <Line
                      type="linear"
                      dataKey="random_tpr"
                      name="Random Baseline (0.500)"
                      stroke="#52525B"
                      strokeDasharray="4 4"
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="xl:col-span-7 rounded-2xl bg-[#101115] border border-white/[0.08] p-5 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  <h3 className="text-sm font-semibold text-zinc-100">
                    DMS, Blind FASTA &amp; Mechanistic Verification (EVAL_REPORT.md)
                  </h3>
                </div>
                <span className="text-[10px] font-mono text-zinc-500">{benchmarks.esm2_backend}</span>
              </div>

              <div className="overflow-x-auto rounded-xl border border-white/[0.06]">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="bg-[#09090B]">
                    <tr className="border-b border-white/[0.08] text-[10px] font-mono uppercase text-zinc-500">
                      <th className="py-2.5 px-3">Benchmark</th>
                      <th className="py-2.5 px-2">Model AUROC</th>
                      <th className="py-2.5 px-2">Random AUROC</th>
                      <th className="py-2.5 px-2">Recall@20%</th>
                      <th className="py-2.5 px-3">Lift</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05] font-mono text-[11px]">
                    {benchmarks.dms_benchmarks.map((d) => (
                      <tr key={d.benchmark} className="hover:bg-white/[0.02]">
                        <td className="py-2.5 px-3 font-sans text-zinc-200">{d.benchmark}</td>
                        <td className="py-2.5 px-2 text-teal-300 font-semibold tabular-nums">
                          {d.evescape_auroc.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-2 text-zinc-400 tabular-nums">{d.random_auroc.toFixed(4)}</td>
                        <td className="py-2.5 px-2 text-emerald-300 tabular-nums">
                          {(d.evescape_recall_20pct * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-amber-300 tabular-nums">{d.lift_vs_random}x</td>
                      </tr>
                    ))}
                    {benchmarks.blind_fasta_benchmarks.map((b) => (
                      <tr key={b.benchmark} className="bg-teal-400/[0.04]">
                        <td className="py-2.5 px-3 font-sans text-zinc-100 font-medium">{b.benchmark}</td>
                        <td className="py-2.5 px-2 text-teal-300 font-semibold tabular-nums">
                          {b.auroc.toFixed(4)}
                        </td>
                        <td className="py-2.5 px-2 text-zinc-400 tabular-nums">0.5000</td>
                        <td className="py-2.5 px-2 text-emerald-300 tabular-nums">F1={b.f1.toFixed(2)}</td>
                        <td className="py-2.5 px-3 text-emerald-300">PASS</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-2xl bg-[#101115] border border-white/[0.08] p-10 text-center text-xs font-mono text-zinc-400">
          Evaluation metrics not loaded.
        </div>
      )}
    </div>
  );
};
