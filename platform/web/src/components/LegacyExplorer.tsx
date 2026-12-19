'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Box,
  Dna,
  Play,
  RotateCcw,
  Shield,
  ShieldAlert,
  Sliders,
  Upload,
} from 'lucide-react';
import { api } from '@/lib/api';
import type {
  LegacyBenchmarksResponse,
  LegacyCountermeasureResponse,
  LegacyFastaAnalyzeResponse,
  LegacyOdeResponse,
  LegacyPathogenMeta,
  PathogenId,
  PlotlyFigure,
} from '@/lib/types';
import { EpistemicBadge, ProvenanceBadge } from './EpistemicBadge';
import { PlotlyChart } from './PlotlyChart';

type LegacySubTab = 'benchmarks' | 'screening' | 'ode' | 'structure3d' | 'countermeasures';

const ORGAN_HEX: Record<string, string> = {
  nasal: '#22d3ee',
  lung: '#fb7185',
  gut: '#f59e0b',
  cns: '#a78bfa',
  liver: '#34d399',
};

function ensure3DmolLoaded(): Promise<any> {
  if (typeof window === 'undefined') return Promise.reject(new Error('Client-only viewer'));
  if ((window as any).$3Dmol) return Promise.resolve((window as any).$3Dmol);
  return new Promise((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>('script[src="/3Dmol-min.js"]');
    const deadline = Date.now() + 12000;
    const poll = () => {
      if ((window as any).$3Dmol) {
        resolve((window as any).$3Dmol);
        return;
      }
      if (Date.now() > deadline) {
        reject(new Error('3Dmol.js failed to load from /3Dmol-min.js'));
        return;
      }
      setTimeout(poll, 120);
    };
    if (!existing) {
      const s = document.createElement('script');
      s.src = '/3Dmol-min.js';
      s.async = true;
      s.onload = () => poll();
      s.onerror = () => reject(new Error('Failed to load /3Dmol-min.js'));
      document.body.appendChild(s);
    } else {
      poll();
    }
  });
}

export const LegacyExplorer: React.FC = () => {
  const [subTab, setSubTab] = useState<LegacySubTab>('benchmarks');
  const [pathogens, setPathogens] = useState<LegacyPathogenMeta[]>([]);
  const [selectedPathogen, setSelectedPathogen] = useState<PathogenId>('sars2_spike');

  // Benchmarks
  const [benchmarks, setBenchmarks] = useState<LegacyBenchmarksResponse | null>(null);
  const [loadingBench, setLoadingBench] = useState(true);
  const [benchError, setBenchError] = useState<string | null>(null);

  // FASTA Screening
  const [fastaText, setFastaText] = useState('');
  const [analysis, setAnalysis] = useState<LegacyFastaAnalyzeResponse | null>(null);
  const [selectedStrainIdx, setSelectedStrainIdx] = useState(0);
  const [analyzing, setAnalyzing] = useState(false);
  const [screenError, setScreenError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Live Coupled 5-Organ ODE State
  const [odeParams, setOdeParams] = useState({
    receptor_affinity: 1.25,
    antibody_neutralization: 0.65,
    escape_fraction: 0.6,
    viability_factor: 1.0,
    antibiotic_dose: 0.0,
    fold_mic: 1.0,
    duration_days: 21,
  });
  const [organTropismMults, setOrganTropismMults] = useState<Record<string, number>>({
    nasal: 1.0,
    lung: 1.0,
    gut: 1.0,
    cns: 1.0,
    liver: 1.0,
  });
  const [odeResult, setOdeResult] = useState<LegacyOdeResponse | null>(null);
  const [odeLoading, setOdeLoading] = useState(false);
  const [odeViewMode, setOdeViewMode] = useState<'curves' | 'msw'>('curves');

  // 3Dmol Structure Escape/Trap State
  const molContainerRef = useRef<HTMLDivElement | null>(null);
  const [pdbMode, setPdbMode] = useState<'escape' | 'trap'>('escape');
  const [pdbLoading, setPdbLoading] = useState(false);
  const [pdbError, setPdbError] = useState<string | null>(null);

  // Countermeasures
  const [countermeasures, setCountermeasures] = useState<LegacyCountermeasureResponse | null>(null);
  const [loadingCm, setLoadingCm] = useState(false);

  const selectedStrain = analysis?.strains?.[selectedStrainIdx] || null;

  useEffect(() => {
    let cancelled = false;
    api
      .legacyGetPathogens()
      .then((res) => {
        if (!cancelled) setPathogens(res);
      })
      .catch(() => {});

    setLoadingBench(true);
    api
      .legacyGetBenchmarks()
      .then((res) => {
        if (!cancelled) setBenchmarks(res);
      })
      .catch((err) => {
        if (!cancelled) setBenchError(err?.message || 'Unable to load legacy benchmarks');
      })
      .finally(() => {
        if (!cancelled) setLoadingBench(false);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  // Sync strain preset to ODE & selectedPathogen whenever selectedStrain changes
  useEffect(() => {
    if (!selectedStrain) return;
    setSelectedPathogen(selectedStrain.pathogen);
    if (selectedStrain.ode_preset) {
      setOdeParams((prev) => ({
        ...prev,
        receptor_affinity: selectedStrain.ode_preset!.receptor_affinity,
        antibody_neutralization: selectedStrain.ode_preset!.antibody_neutralization,
        escape_fraction: selectedStrain.ode_preset!.escape_fraction,
        viability_factor: selectedStrain.ode_preset!.viability_factor,
        antibiotic_dose: selectedStrain.ode_preset!.antibiotic_dose,
        fold_mic: selectedStrain.ode_preset!.fold_mic,
      }));
      setOrganTropismMults(selectedStrain.ode_preset.organ_tropism);
    }
  }, [selectedStrain]);

  // Debounced Live Coupled ODE execution
  useEffect(() => {
    if (subTab !== 'ode') return;
    const timer = window.setTimeout(() => {
      setOdeLoading(true);
      api
        .legacySimulateOde({
          ...odeParams,
          organ_tropism: organTropismMults,
          include_msw: true,
        })
        .then(setOdeResult)
        .catch(() => {})
        .finally(() => setOdeLoading(false));
    }, 100);
    return () => window.clearTimeout(timer);
  }, [subTab, odeParams, organTropismMults]);

  // 3Dmol Escape / Trap PDB renderer
  useEffect(() => {
    if (subTab !== 'structure3d') return;
    let cancelled = false;
    (async () => {
      setPdbLoading(true);
      setPdbError(null);
      try {
        const $3Dmol = await ensure3DmolLoaded();
        const pdbText = await api.legacyGetStructurePdb(selectedPathogen, pdbMode);
        if (cancelled || !molContainerRef.current) return;
        molContainerRef.current.innerHTML = '';
        const viewer = $3Dmol.createViewer(molContainerRef.current, {
          backgroundColor: '#060913',
          antialias: true,
        });
        viewer.addModel(pdbText, 'pdb');
        const colorSpec =
          pdbMode === 'escape'
            ? { prop: 'b', gradient: 'rwb', min: 10, max: 90 }
            : { prop: 'b', gradient: 'roygb', min: 10, max: 85 };
        viewer.setStyle({}, { cartoon: { colorscheme: colorSpec } });
        const muts = selectedStrain?.pathogen === selectedPathogen ? selectedStrain.mutations : [];
        const threatPos = muts.filter((m) => m.is_threat).map((m) => m.pos);
        const decoyPos = muts.filter((m) => !m.is_threat).map((m) => m.pos);
        if (threatPos.length > 0) {
          viewer.addStyle({ resi: threatPos }, { sphere: { color: '#f43f5e', radius: 1.8 } });
          muts
            .filter((m) => m.is_threat)
            .slice(0, 8)
            .forEach((m) => {
              viewer.addLabel(m.mutation, {
                position: { resi: m.pos, chain: 'A' },
                backgroundColor: 'rgba(225, 29, 72, 0.88)',
                fontColor: '#ffffff',
                fontSize: 11,
              });
            });
        }
        if (decoyPos.length > 0) {
          viewer.addStyle({ resi: decoyPos }, { sphere: { color: '#10b981', radius: 1.4 } });
        }
        viewer.zoomTo();
        viewer.render();
      } catch (err: any) {
        if (!cancelled) setPdbError(err?.message || '3Dmol viewer error');
      } finally {
        if (!cancelled) setPdbLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [subTab, selectedPathogen, pdbMode, selectedStrain]);

  useEffect(() => {
    if (subTab !== 'countermeasures') return;
    let cancelled = false;
    setLoadingCm(true);
    const mutCodes = selectedStrain?.pathogen === selectedPathogen ? selectedStrain.mutation_codes : [];
    api
      .legacyGetCountermeasures(selectedPathogen, mutCodes)
      .then((res) => {
        if (!cancelled) setCountermeasures(res);
      })
      .catch(() => {
        if (!cancelled) setCountermeasures(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingCm(false);
      });
    return () => {
      cancelled = true;
    };
  }, [subTab, selectedPathogen, selectedStrain]);

  const handleLoadSampleAndRun = async (kind: 'sars2' | 'mtb_amr' | 'flu_h1' | 'hiv_env') => {
    setAnalyzing(true);
    setScreenError(null);
    try {
      const sample = await api.legacyGetSampleFasta(kind);
      setFastaText(sample.fasta_text);
      const res = await api.legacyAnalyzeFasta(sample.fasta_text, 'auto');
      setAnalysis(res);
      setSelectedStrainIdx(0);
    } catch (err: any) {
      setScreenError(err?.message || 'FASTA screening failed');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleRunCustomFasta = async () => {
    if (!fastaText.trim()) return;
    setAnalyzing(true);
    setScreenError(null);
    try {
      const res = await api.legacyAnalyzeFasta(fastaText, 'auto');
      setAnalysis(res);
      setSelectedStrainIdx(0);
    } catch (err: any) {
      setScreenError(err?.message || 'FASTA screening failed');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setAnalyzing(true);
    setScreenError(null);
    try {
      const txt = await file.text();
      setFastaText(txt);
      const res = await api.legacyAnalyzeFastaFile(file, 'auto');
      setAnalysis(res);
      setSelectedStrainIdx(0);
    } catch (err: any) {
      setScreenError(err?.message || 'File upload failed');
    } finally {
      setAnalyzing(false);
      e.target.value = '';
    }
  };

  const rocFigure = useMemo<PlotlyFigure | null>(() => {
    const curves = benchmarks?.temporal_holdout_omicron?.roc_curves;
    if (!curves) return null;
    const traces: Array<Record<string, unknown>> = [];
    if (curves.epifield?.length && benchmarks.temporal_holdout_omicron.epifield_panel_meta_fusion) {
      traces.push({
        type: 'scatter',
        mode: 'lines',
        name: `PathoSim Panel-Meta (AUROC ${benchmarks.temporal_holdout_omicron.epifield_panel_meta_fusion.auroc.toFixed(4)})`,
        x: curves.epifield.map((p) => p.fpr),
        y: curves.epifield.map((p) => p.tpr),
        line: { color: '#22d3ee', width: 2.8 },
      });
    }
    traces.push(
      {
        type: 'scatter',
        mode: 'lines',
        name: `EVEscape+ESM2 Pre-Cutoff (${benchmarks.temporal_holdout_omicron.ensemble_pre_cutoff.auroc.toFixed(4)})`,
        x: curves.ensemble.map((p) => p.fpr),
        y: curves.ensemble.map((p) => p.tpr),
        line: { color: '#a78bfa', width: 2.1 },
      },
      {
        type: 'scatter',
        mode: 'lines',
        name: `EVEscape Pre-2020 (${benchmarks.temporal_holdout_omicron.evescape_pre2020.auroc.toFixed(4)})`,
        x: curves.evescape.map((p) => p.fpr),
        y: curves.evescape.map((p) => p.tpr),
        line: { color: '#34d399', width: 1.9 },
      },
      {
        type: 'scatter',
        mode: 'lines',
        name: `ESM-2 Only (${benchmarks.temporal_holdout_omicron.esm2_only.auroc.toFixed(4)})`,
        x: curves.esm2.map((p) => p.fpr),
        y: curves.esm2.map((p) => p.tpr),
        line: { color: '#f59e0b', width: 1.6, dash: 'dash' },
      },
      {
        type: 'scatter',
        mode: 'lines',
        name: 'Random (0.500)',
        x: [0, 1],
        y: [0, 1],
        line: { color: '#475569', width: 1.2, dash: 'dot' },
      }
    );
    return {
      data: traces,
      layout: {
        title: {
          text: 'Temporal Holdout ROC — Pre-Cutoff Omicron Escape Prediction',
          font: { size: 12, color: '#e2e8f0' },
        },
        xaxis: { title: 'False Positive Rate', range: [0, 1] },
        yaxis: { title: 'True Positive Rate', range: [0, 1.02] },
      },
    };
  }, [benchmarks]);

  const dmsFigure = useMemo<PlotlyFigure | null>(() => {
    const dms = benchmarks?.dms_benchmarks;
    if (!dms?.length) return null;
    return {
      data: [
        {
          type: 'bar',
          name: 'Model AUROC',
          x: dms.map((d) => d.benchmark),
          y: dms.map((d) => d.evescape_auroc),
          marker: { color: '#10b981' },
        },
        {
          type: 'bar',
          name: 'Random Baseline',
          x: dms.map((d) => d.benchmark),
          y: dms.map((d) => d.random_auroc),
          marker: { color: '#475569' },
        },
      ],
      layout: {
        title: {
          text: 'Published Deep Mutational Scanning (DMS) Escape AUROC',
          font: { size: 12, color: '#e2e8f0' },
        },
        barmode: 'group',
        yaxis: { title: 'AUROC', range: [0, 1.05] },
      },
    };
  }, [benchmarks]);

  const odeFigure = useMemo<PlotlyFigure | null>(() => {
    if (!odeResult) return null;
    if (odeViewMode === 'msw' && odeResult.msw?.msw_sweep?.length) {
      const sw = odeResult.msw.msw_sweep;
      return {
        data: [
          {
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Mutant R_eff',
            x: sw.map((r) => r.pressure),
            y: sw.map((r) => r.mutant_reff),
            line: { color: '#fb7185', width: 2.5 },
          },
          {
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Wild-Type R_eff',
            x: sw.map((r) => r.pressure),
            y: sw.map((r) => r.wt_reff),
            line: { color: '#22d3ee', width: 2.2, dash: 'dash' },
          },
          {
            type: 'scatter',
            mode: 'lines',
            name: 'Selective Advantage (Mut - WT)',
            x: sw.map((r) => r.pressure),
            y: sw.map((r) => r.selective_advantage),
            line: { color: '#f59e0b', width: 2.0 },
          },
        ],
        layout: {
          title: {
            text: `Mutant Selection Window (${odeResult.msw.sweep_parameter})`,
            font: { size: 12, color: '#e2e8f0' },
          },
          xaxis: { title: odeResult.msw.sweep_parameter },
          yaxis: { title: 'Effective Reproduction / Advantage' },
        },
      };
    }

    const traces: Array<Record<string, unknown>> = [];
    for (const org of ['nasal', 'lung', 'gut', 'cns', 'liver']) {
      traces.push({
        type: 'scatter',
        mode: 'lines',
        name: `${org.toUpperCase()} Mutant`,
        x: odeResult.t_days,
        y: odeResult.mutant_curves[org] || [],
        line: { color: ORGAN_HEX[org], width: 2.4 },
      });
      traces.push({
        type: 'scatter',
        mode: 'lines',
        name: `${org.toUpperCase()} WT`,
        x: odeResult.t_days,
        y: odeResult.wt_curves[org] || [],
        line: { color: ORGAN_HEX[org], width: 1.3, dash: 'dot' },
      });
    }
    return {
      data: traces,
      layout: {
        title: {
          text: 'Within-Host 5-Organ Coupled ODE Pathogen Load (log10 copies/mL)',
          font: { size: 12, color: '#e2e8f0' },
        },
        xaxis: { title: 'Days Post-Inoculation' },
        yaxis: { title: 'Viral / Bacterial Load (log10)', range: [0, 8.5] },
      },
    };
  }, [odeResult, odeViewMode]);

  return (
    <div className="space-y-4 workspace-enter">
      {/* Header Row */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-amber-400">
              MED-02 Predictive Pathogen Escape, Tropism &amp; ODE Simulator
            </span>
            <EpistemicBadge status="EXPERIMENTAL_VALIDATED" compact />
            <EpistemicBadge status="ILLUSTRATIVE_DEMO" compact />
            <ProvenanceBadge
              source="EVEscape (Thadani et al., Nature 2023)"
              license="MIT"
              url="https://github.com/OATML-Markslab/EVEscape"
            />
          </div>
          <h1 className="font-serif text-3xl text-slate-50 tracking-tight mt-1">
            PathoSim / EVEscape MED-02 Simulator
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 rounded-xl bg-[#0c101b] border border-white/[0.08]">
          {(
            [
              { id: 'benchmarks', label: 'Temporal & DMS Proof', icon: BarChart3 },
              { id: 'screening', label: 'Blind FASTA & Tropism', icon: Dna },
              { id: 'ode', label: 'Live 5-Organ ODE', icon: Sliders },
              { id: 'structure3d', label: '3Dmol Escape Map', icon: Box },
              { id: 'countermeasures', label: 'Evolutionary Traps', icon: Shield },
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
                    ? 'bg-amber-500/18 text-amber-200 border border-amber-400/35'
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

      {/* Explicit Epistemic Boundary Banner */}
      <div className="p-3.5 rounded-2xl bg-amber-500/8 border border-amber-500/25 flex items-start gap-3 text-xs text-amber-100/90">
        <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
        <div className="space-y-1 leading-relaxed">
          <div className="font-semibold text-amber-200">
            Zero-Leakage Retrospective Validation + Mechanistic Simulation
          </div>
          <p className="text-[11px] text-amber-200/80">
            PathoSim Panel-Meta &amp; EVEscape temporal holdout / DMS benchmarks reflect peer-reviewed datasets with zero GISAID leakage (<strong>EXPERIMENTAL_VALIDATED</strong>). Downstream organ-tropism multipliers and within-host ODE kinetics are mechanistic computational models (<strong>ILLUSTRATIVE_DEMO / REQUIRES_VALIDATION</strong>).
          </p>
        </div>
      </div>

      {/* SUB-TAB 1: PUBLISHED BENCHMARKS */}
      {subTab === 'benchmarks' && (
        <div className="space-y-4">
          {loadingBench ? (
            <div className="surface-panel rounded-2xl p-12 text-center text-xs font-mono text-cyan-400 animate-pulse">
              LOADING /API/BENCHMARKS RETROSPECTIVE METRICS...
            </div>
          ) : benchError ? (
            <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
              {benchError}
            </div>
          ) : benchmarks ? (
            <>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="surface-panel rounded-2xl p-4 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-mono text-slate-300">
                      Temporal Holdout (Pre-Omicron Cutoff)
                    </span>
                    <EpistemicBadge status="EXPERIMENTAL_VALIDATED" compact />
                  </div>
                  {rocFigure && <PlotlyChart figure={rocFigure} height={330} />}
                </div>
                <div className="surface-panel rounded-2xl p-4 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-mono text-slate-300">
                      Experimental DMS Escape Benchmarks
                    </span>
                    <EpistemicBadge status="EXPERIMENTAL_VALIDATED" compact />
                  </div>
                  {dmsFigure && <PlotlyChart figure={dmsFigure} height={330} />}
                </div>
              </div>

              {benchmarks.cross_assay_dms_transfer && benchmarks.cross_assay_dms_transfer.length > 0 && (
                <div className="surface-panel rounded-2xl p-4 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-semibold text-slate-100">
                      PathoSim Panel-Meta Cross-Assay DMS Transfer (Zero Target-Panel Leakage)
                    </h2>
                    <EpistemicBadge status="EXPERIMENTAL_VALIDATED" compact />
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono tabular-nums">
                      <thead className="text-[10px] uppercase text-slate-400 border-b border-white/[0.08]">
                        <tr>
                          <th className="py-2 pr-3">Direction</th>
                          <th className="py-2 pr-3">Positives</th>
                          <th className="py-2 pr-3">PathoSim AUROC</th>
                          <th className="py-2 pr-3">PathoSim AUPRC</th>
                          <th className="py-2 pr-3">EVEscape AUROC</th>
                          <th className="py-2">EVEscape AUPRC</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.05] text-slate-200">
                        {benchmarks.cross_assay_dms_transfer.map((ca) => (
                          <tr key={ca.direction}>
                            <td className="py-2 pr-3 text-cyan-300">{ca.direction}</td>
                            <td className="py-2 pr-3">{ca.n_pos} / {ca.n_total}</td>
                            <td className="py-2 pr-3 text-emerald-300 font-semibold">{ca.epifield_auroc.toFixed(4)}</td>
                            <td className="py-2 pr-3 text-emerald-300">{ca.epifield_auprc.toFixed(4)}</td>
                            <td className="py-2 pr-3">{ca.evescape_auroc.toFixed(4)}</td>
                            <td className="py-2">{ca.evescape_auprc.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {benchmarks.blind_fasta_benchmarks?.length > 0 && (
                <div className="surface-panel rounded-2xl p-4 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-semibold text-slate-100">
                      Multi-Pathogen Blind FASTA Threat vs. Decoy Screening Benchmarks
                    </h2>
                    <EpistemicBadge status="COMPUTATIONAL_VERIFIED" compact />
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono tabular-nums">
                      <thead className="text-[10px] uppercase text-slate-400 border-b border-white/[0.08]">
                        <tr>
                          <th className="py-2 pr-3">Benchmark Suite</th>
                          <th className="py-2 pr-3">Threats / Decoys</th>
                          <th className="py-2 pr-3">AUROC</th>
                          <th className="py-2 pr-3">Precision</th>
                          <th className="py-2 pr-3">Recall</th>
                          <th className="py-2">F1 Score</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.05] text-slate-200">
                        {benchmarks.blind_fasta_benchmarks.map((b) => (
                          <tr key={b.benchmark}>
                            <td className="py-2 pr-3 text-cyan-300">{b.benchmark}</td>
                            <td className="py-2 pr-3">
                              {b.n_threats} / {b.n_decoys}
                            </td>
                            <td className="py-2 pr-3 text-emerald-300">{b.auroc.toFixed(3)}</td>
                            <td className="py-2 pr-3">{b.precision.toFixed(3)}</td>
                            <td className="py-2 pr-3">{b.recall.toFixed(3)}</td>
                            <td className="py-2 font-semibold">{b.f1.toFixed(3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </>
          ) : null}
        </div>
      )}

      {/* SUB-TAB 2: BLIND FASTA SCREENING & TROPISM */}
      {subTab === 'screening' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <div className="xl:col-span-5 surface-panel rounded-2xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-100">
                Blind FASTA Screening (AA &amp; DNA/RNA)
              </h2>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.12] text-[10px] font-mono text-slate-200"
              >
                <Upload className="w-3 h-3" />
                Upload .FASTA
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".fasta,.fa,.fna,.faa,.txt"
                onChange={handleUploadFile}
                className="hidden"
              />
            </div>

            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  { id: 'sars2', label: 'SARS-CoV-2', cls: 'bg-cyan-500/15 border-cyan-400/35 text-cyan-200' },
                  { id: 'mtb_amr', label: 'Mtb AMR', cls: 'bg-emerald-500/15 border-emerald-400/35 text-emerald-200' },
                  { id: 'flu_h1', label: 'Flu H1 HA', cls: 'bg-amber-500/15 border-amber-400/35 text-amber-200' },
                  { id: 'hiv_env', label: 'HIV-1 Env', cls: 'bg-violet-500/15 border-violet-400/35 text-violet-200' },
                ] as const
              ).map((s) => (
                <button
                  key={s.id}
                  type="button"
                  disabled={analyzing}
                  onClick={() => void handleLoadSampleAndRun(s.id)}
                  className={`px-2.5 py-1 rounded-lg border text-[10px] font-mono ${s.cls}`}
                >
                  {s.label}
                </button>
              ))}
            </div>

            <textarea
              rows={9}
              value={fastaText}
              onChange={(e) => setFastaText(e.target.value)}
              placeholder="Paste protein or nucleotide FASTA records (multi-strain supported) or click a cohort above..."
              className="w-full p-3 rounded-xl bg-[#070b15] border border-white/[0.08] text-[11px] font-mono text-slate-200 outline-none focus:border-cyan-400/45"
            />

            <button
              type="button"
              disabled={analyzing || !fastaText.trim()}
              onClick={() => void handleRunCustomFasta()}
              className="w-full inline-flex items-center justify-center gap-1.5 py-2 rounded-xl bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-400/45 text-xs font-mono font-semibold text-cyan-100 disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" />
              {analyzing ? 'SCORING VARIANTS & ALIGNING...' : 'Run Multi-Pathogen Screening'}
            </button>

            {screenError && (
              <div className="p-2.5 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
                {screenError}
              </div>
            )}
          </div>

          <div className="xl:col-span-7 space-y-3">
            {analysis ? (
              <>
                <div className="surface-panel rounded-2xl p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="text-xs font-mono text-slate-300">
                      Detected:{' '}
                      <strong className="text-cyan-300 uppercase">{analysis.detected_pathogen}</strong> •{' '}
                      <span className="text-rose-300">{analysis.threats_flagged} threats</span> /{' '}
                      <span className="text-emerald-300">{analysis.decoys_filtered} decoys</span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => setSubTab('ode')}
                        className="px-2 py-1 rounded-lg bg-teal-500/15 border border-teal-400/35 text-[10px] font-mono text-teal-200"
                      >
                        Simulate ODE →
                      </button>
                      <button
                        type="button"
                        onClick={() => setSubTab('structure3d')}
                        className="px-2 py-1 rounded-lg bg-sky-500/15 border border-sky-400/35 text-[10px] font-mono text-sky-200"
                      >
                        3D Protein →
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-h-52 overflow-y-auto">
                    {analysis.strains.map((st, idx) => (
                      <button
                        key={st.strain_id}
                        type="button"
                        onClick={() => setSelectedStrainIdx(idx)}
                        className={`p-2.5 rounded-xl border text-left transition-all ${
                          idx === selectedStrainIdx
                            ? 'bg-cyan-500/12 border-cyan-400/45'
                            : 'bg-[#070b15] border-white/[0.06] hover:border-white/[0.15]'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-mono font-semibold text-slate-100 truncate">
                            {st.strain_id}
                          </span>
                          <span
                            className={`text-[10px] font-mono px-1.5 py-0.5 rounded ${
                              st.is_threat
                                ? 'bg-rose-500/15 text-rose-300'
                                : 'bg-emerald-500/15 text-emerald-300'
                            }`}
                          >
                            {st.strain_verdict}
                          </span>
                        </div>
                        <div className="text-[10px] font-mono text-slate-400 tabular-nums mt-1">
                          Threat: {st.strain_threat_score.toFixed(1)} • Viability:{' '}
                          {st.strain_viability_score.toFixed(1)} • {st.mutation_count} muts
                        </div>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Ranked Mutations Table */}
                {selectedStrain && selectedStrain.mutations.length > 0 && (
                  <div className="surface-panel rounded-2xl p-4 space-y-2">
                    <h3 className="text-xs font-mono uppercase text-slate-400">
                      Ranked Mutations — {selectedStrain.strain_id}
                    </h3>
                    <div className="overflow-x-auto max-h-44 overflow-y-auto">
                      <table className="w-full text-left text-[11px] font-mono tabular-nums">
                        <thead className="text-[10px] uppercase text-slate-400 border-b border-white/[0.08]">
                          <tr>
                            <th className="py-1.5 pr-2">Mutation</th>
                            <th className="py-1.5 pr-2">Class</th>
                            <th className="py-1.5 pr-2">Escape/AMR</th>
                            <th className="py-1.5 pr-2">Viability</th>
                            <th className="py-1.5">Evidence</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-white/[0.05]">
                          {selectedStrain.mutations.map((m) => (
                            <tr key={m.mutation}>
                              <td className="py-1.5 pr-2 text-slate-100 font-semibold">{m.mutation}</td>
                              <td className="py-1.5 pr-2">
                                <span
                                  className={
                                    m.is_threat ? 'text-rose-300' : 'text-emerald-300'
                                  }
                                >
                                  {m.classification}
                                </span>
                              </td>
                              <td className="py-1.5 pr-2 text-amber-300">{m.escape_risk.toFixed(1)}%</td>
                              <td className="py-1.5 pr-2 text-cyan-300">{m.viability_score.toFixed(1)}%</td>
                              <td className="py-1.5 text-slate-400 text-[10px]">
                                {m.evidence_tags.join(' • ') || 'Baseline'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                {/* 5-Organ Tropism Projection */}
                {selectedStrain?.tropism && (
                  <div className="surface-panel rounded-2xl p-4 space-y-3 border-rose-500/25">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <ShieldAlert className="w-4 h-4 text-rose-400" />
                        <h3 className="text-sm font-semibold text-slate-100">
                          5-Organ Receptor Tropism Map ({selectedStrain.strain_id})
                        </h3>
                      </div>
                      <EpistemicBadge status="ILLUSTRATIVE_DEMO" />
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 font-mono tabular-nums">
                      {selectedStrain.tropism.organs.map((o) => (
                        <div
                          key={o.organ}
                          className="p-2.5 rounded-xl bg-[#070b15] border border-white/[0.06]"
                        >
                          <div className="text-[10px] uppercase text-slate-400">{o.organ}</div>
                          <div className="text-base font-semibold text-slate-100 mt-0.5">
                            {o.mutant_score.toFixed(1)}
                          </div>
                          <div
                            className={`text-[10px] ${
                              o.delta_pct > 0
                                ? 'text-rose-300'
                                : o.delta_pct < 0
                                  ? 'text-emerald-300'
                                  : 'text-slate-400'
                            }`}
                          >
                            {o.delta_pct >= 0 ? '+' : ''}
                            {o.delta_pct.toFixed(1)}% vs WT
                          </div>
                        </div>
                      ))}
                    </div>
                    {selectedStrain.tropism.tropism_alerts.length > 0 && (
                      <div className="space-y-1">
                        {selectedStrain.tropism.tropism_alerts.map((al, i) => (
                          <div
                            key={i}
                            className="p-2 rounded-lg bg-rose-500/10 border border-rose-500/20 text-[11px] text-rose-200"
                          >
                            <strong>{al.title}:</strong> {al.detail}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </>
            ) : (
              <div className="surface-panel rounded-2xl p-12 text-center text-xs font-mono text-slate-500">
                Click any pathogen cohort or upload a FASTA file to rank mutations, filter decoys, and project 5-organ tropism.
              </div>
            )}
          </div>
        </div>
      )}

      {/* SUB-TAB 3: LIVE 5-ORGAN COUPLED ODE & MSW */}
      {subTab === 'ode' && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <div className="xl:col-span-4 surface-panel rounded-2xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Activity className="w-4 h-4 text-teal-400" />
                <h2 className="text-sm font-semibold text-slate-100">
                  Live ODE Parameters {odeLoading ? '(Solving...)' : ''}
                </h2>
              </div>
              {selectedStrain?.ode_preset && (
                <button
                  type="button"
                  onClick={() =>
                    setOdeParams((prev) => ({
                      ...prev,
                      receptor_affinity: selectedStrain.ode_preset!.receptor_affinity,
                      antibody_neutralization: selectedStrain.ode_preset!.antibody_neutralization,
                      escape_fraction: selectedStrain.ode_preset!.escape_fraction,
                      viability_factor: selectedStrain.ode_preset!.viability_factor,
                      antibiotic_dose: selectedStrain.ode_preset!.antibiotic_dose,
                      fold_mic: selectedStrain.ode_preset!.fold_mic,
                    }))
                  }
                  className="inline-flex items-center gap-1 text-[10px] font-mono text-cyan-300 hover:text-cyan-200"
                >
                  <RotateCcw className="w-3 h-3" />
                  Reset to Strain
                </button>
              )}
            </div>

            {(
              [
                { key: 'receptor_affinity', label: 'Receptor Affinity (α)', min: 0.3, max: 2.8, step: 0.05 },
                { key: 'antibody_neutralization', label: 'Antibody Neutralization (η)', min: 0.0, max: 2.5, step: 0.05 },
                { key: 'escape_fraction', label: 'Mutant Immune Escape (ε)', min: 0.0, max: 0.98, step: 0.02 },
                { key: 'viability_factor', label: 'Replication Viability (β)', min: 0.25, max: 1.35, step: 0.05 },
                { key: 'antibiotic_dose', label: 'Antibiotic Dose (C/MIC)', min: 0.0, max: 5.0, step: 0.1 },
                { key: 'fold_mic', label: 'Mutant Fold-MIC', min: 1.0, max: 64.0, step: 1.0 },
              ] as const
            ).map((sl) => (
              <div key={sl.key} className="space-y-1">
                <div className="flex justify-between text-[11px] font-mono">
                  <span className="text-slate-300">{sl.label}</span>
                  <span className="text-cyan-300 tabular-nums">{odeParams[sl.key].toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={sl.min}
                  max={sl.max}
                  step={sl.step}
                  value={odeParams[sl.key]}
                  onChange={(e) =>
                    setOdeParams((prev) => ({ ...prev, [sl.key]: parseFloat(e.target.value) }))
                  }
                  className="w-full accent-cyan-400"
                />
              </div>
            ))}

            {odeResult?.msw && (
              <div className="p-3 rounded-xl bg-[#070b15] border border-white/[0.08] space-y-1 text-[11px] font-mono">
                <div className="text-slate-400">
                  MSW Status:{' '}
                  <span className="text-amber-300 font-semibold">{odeResult.msw.msw_status}</span>
                </div>
                {odeResult.msw.source_sink_alert && (
                  <div className="text-rose-300 text-[10px] leading-relaxed">
                    {odeResult.msw.source_sink_alert}
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="xl:col-span-8 surface-panel rounded-2xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setOdeViewMode('curves')}
                  className={`px-2.5 py-1 rounded-lg text-xs font-mono border ${
                    odeViewMode === 'curves'
                      ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/40'
                      : 'text-slate-400 border-white/[0.06]'
                  }`}
                >
                  5-Organ Viral/Bacterial Curves
                </button>
                <button
                  type="button"
                  onClick={() => setOdeViewMode('msw')}
                  className={`px-2.5 py-1 rounded-lg text-xs font-mono border ${
                    odeViewMode === 'msw'
                      ? 'bg-amber-500/20 text-amber-200 border-amber-400/40'
                      : 'text-slate-400 border-white/[0.06]'
                  }`}
                >
                  Mutant Selection Window (MSW)
                </button>
              </div>
              <EpistemicBadge status="COMPUTATIONAL_VERIFIED" compact />
            </div>

            {odeFigure ? (
              <PlotlyChart figure={odeFigure} height={380} />
            ) : (
              <div className="py-20 text-center text-xs font-mono text-cyan-400 animate-pulse">
                SOLVING 26-EQUATION COUPLED ODE SYSTEM...
              </div>
            )}

            {odeResult && (
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-[11px] font-mono tabular-nums">
                {(['nasal', 'lung', 'gut', 'cns', 'liver'] as const).map((org) => (
                  <div key={org} className="p-2.5 rounded-xl bg-[#070b15] border border-white/[0.06]">
                    <div className="uppercase text-slate-400 text-[10px]">{org} Peak</div>
                    <div className="text-slate-100 font-semibold">
                      {odeResult.mutant_metrics[org]?.peak_log10.toFixed(2)} log₁₀
                    </div>
                    <div
                      className={
                        (odeResult.organ_peak_deltas[org] || 0) >= 0
                          ? 'text-rose-300 text-[10px]'
                          : 'text-emerald-300 text-[10px]'
                      }
                    >
                      {(odeResult.organ_peak_deltas[org] || 0) >= 0 ? '+' : ''}
                      {(odeResult.organ_peak_deltas[org] || 0).toFixed(2)} vs WT
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* SUB-TAB 4: 3DMOL ESCAPE & TRAP HEATMAP */}
      {subTab === 'structure3d' && (
        <div className="surface-panel rounded-2xl p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 flex-wrap">
              <select
                value={selectedPathogen}
                onChange={(e) => setSelectedPathogen(e.target.value as PathogenId)}
                className="px-3 py-1.5 rounded-xl bg-[#070b15] border border-white/[0.1] text-xs font-mono text-cyan-200 outline-none"
              >
                {pathogens.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.short_name}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => setPdbMode('escape')}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono border ${
                  pdbMode === 'escape'
                    ? 'bg-rose-500/20 text-rose-200 border-rose-400/40'
                    : 'text-slate-400 border-white/[0.08]'
                }`}
              >
                Escape Risk Heatmap
              </button>
              <button
                type="button"
                onClick={() => setPdbMode('trap')}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono border ${
                  pdbMode === 'trap'
                    ? 'bg-emerald-500/20 text-emerald-200 border-emerald-400/40'
                    : 'text-slate-400 border-white/[0.08]'
                }`}
              >
                Evolutionary Trap Heatmap
              </button>
            </div>
            <div className="text-[11px] font-mono text-slate-400">
              {selectedStrain ? `Overlay: ${selectedStrain.strain_id} (${selectedStrain.mutation_count} muts)` : 'Reference PDB'}
            </div>
          </div>

          {pdbError ? (
            <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
              {pdbError}
            </div>
          ) : (
            <div className="relative rounded-2xl overflow-hidden border border-white/[0.08] bg-[#060913]">
              {pdbLoading && (
                <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#060913]/80 text-xs font-mono text-cyan-300">
                  RENDERING 3DMOL ESCAPE STRUCTURE...
                </div>
              )}
              <div ref={molContainerRef} className="w-full h-[460px]" />
            </div>
          )}
        </div>
      )}

      {/* SUB-TAB 5: EVOLUTIONARY TRAP COUNTERMEASURES */}
      {subTab === 'countermeasures' && (
        <div className="surface-panel rounded-2xl p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-xs font-mono uppercase text-slate-400">Pathogen Target:</span>
              <select
                value={selectedPathogen}
                onChange={(e) => setSelectedPathogen(e.target.value as PathogenId)}
                className="px-3 py-1.5 rounded-xl bg-[#070b15] border border-white/[0.1] text-xs font-mono text-cyan-200 outline-none"
              >
                {pathogens.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.short_name} ({p.organism})
                  </option>
                ))}
              </select>
            </div>
            <EpistemicBadge status="REQUIRES_VALIDATION" />
          </div>

          {loadingCm ? (
            <div className="py-10 text-center text-xs font-mono text-cyan-400 animate-pulse">
              COMPUTING CONSERVED EVOLUTIONARY TRAP CANDIDATES...
            </div>
          ) : countermeasures ? (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="space-y-2">
                <h3 className="text-xs font-mono uppercase text-slate-400">
                  Conserved Durable Epitope Candidates
                </h3>
                {countermeasures.durable_targets.slice(0, 6).map((t) => (
                  <div
                    key={t.id}
                    className="p-3 rounded-xl bg-[#070b15] border border-white/[0.06] space-y-1"
                  >
                    <div className="flex items-center justify-between text-xs font-mono">
                      <span className="text-emerald-300 font-semibold">
                        {t.name} ({t.start}–{t.end})
                      </span>
                      <span className="text-cyan-300 tabular-nums">
                        Trap: {t.trap_score.toFixed(1)}
                      </span>
                    </div>
                    <div className="text-[10px] font-mono text-slate-400 tabular-nums">
                      Modality: {t.modality} • Escape Barrier: {t.escape_barrier_pct.toFixed(1)}% •
                      Fitness Constraint: {t.fitness_constraint_pct.toFixed(1)}% • {t.mutant_status}
                    </div>
                  </div>
                ))}
              </div>

              <div className="space-y-2">
                <h3 className="text-xs font-mono uppercase text-slate-400">
                  Spatially Separated Cocktail Combinations
                </h3>
                {countermeasures.spatial_cocktails.map((c, idx) => (
                  <div
                    key={idx}
                    className="p-3 rounded-xl bg-[#070b15] border border-white/[0.06] space-y-1"
                  >
                    <div className="flex items-center justify-between text-xs font-mono">
                      <span className="text-slate-100 font-semibold">{c.label}</span>
                      <span className="text-amber-300 tabular-nums">
                        Min 3D Dist: {c.min_3d_distance_angstrom.toFixed(1)} Å
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-400">{c.targets.join(' + ')}</div>
                    <div className="text-[10px] font-mono text-emerald-300 tabular-nums">
                      Joint Escape Prob: {c.joint_escape_probability_pct.toFixed(3)}% • Barrier:{' '}
                      {c.durable_barrier_pct.toFixed(2)}%
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="py-10 text-center text-xs font-mono text-slate-500">
              Unable to load countermeasure advisor candidates.
            </div>
          )}
        </div>
      )}
    </div>
  );
};
