import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  Award,
  Box,
  ChevronDown,
  Command,
  Dna,
  FilePlus2,
  ShieldAlert,
  Sliders,
} from 'lucide-react';
import { api } from './api';
import { CommandPalette, type StageId } from './components/CommandPalette';
import { CountermeasureAndBenchmarks } from './components/CountermeasureAndBenchmarks';
import { ForecasterPanel } from './components/ForecasterPanel';
import { IntakeStudio } from './components/IntakeStudio';
import { OdeKineticsPanel, type OdeSliderState } from './components/OdeKineticsPanel';
import { Structure3DViewer } from './components/Structure3DViewer';
import { TropismBodyMap } from './components/TropismBodyMap';
import type {
  AnalyzedStrain,
  BenchmarksResponse,
  CountermeasureResponse,
  FastaAnalyzeResponse,
  OdeSimulationResponse,
  PathogenId,
  PathogenMeta,
  TropismResult,
} from './types';

const DEFAULT_ODE: OdeSliderState = {
  receptor_affinity: 1.25,
  antibody_neutralization: 0.65,
  escape_fraction: 0.65,
  viability_factor: 1.0,
  preexisting_immunity: 0.25,
  inoculum_log10: 3.5,
  antibiotic_dose: 0.0,
  fold_mic: 1.0,
  duration_days: 21,
};

interface PipelineStageDef {
  id: Exclude<StageId, 'intake'>;
  step: number;
  shortTitle: string;
  nextCta: string;
  icon: React.ReactNode;
}

const PIPELINE_STAGES: PipelineStageDef[] = [
  {
    id: 'triage',
    step: 1,
    shortTitle: 'Triage',
    nextCta: 'Inspect 3D Escape Structure',
    icon: <ShieldAlert className="w-3.5 h-3.5" />,
  },
  {
    id: 'structure',
    step: 2,
    shortTitle: '3D Structure',
    nextCta: 'Explore 3D Human Organ Tropism',
    icon: <Box className="w-3.5 h-3.5" />,
  },
  {
    id: 'tropism',
    step: 3,
    shortTitle: 'Body Twin',
    nextCta: 'Simulate Within-Host ODE Kinetics',
    icon: <Activity className="w-3.5 h-3.5" />,
  },
  {
    id: 'ode',
    step: 4,
    shortTitle: 'ODE Kinetics',
    nextCta: 'Design Durable Countermeasures',
    icon: <Sliders className="w-3.5 h-3.5" />,
  },
  {
    id: 'defense',
    step: 5,
    shortTitle: 'Defense & Proof',
    nextCta: 'Return to Specimen Intake',
    icon: <Award className="w-3.5 h-3.5" />,
  },
];

export default function App() {
  const [activeStage, setActiveStage] = useState<StageId>('intake');
  const [paletteOpen, setPaletteOpen] = useState<boolean>(false);
  const [strainMenuOpen, setStrainMenuOpen] = useState<boolean>(false);

  const [health, setHealth] = useState<{ esm2_mode: string; device: string; pathogens_loaded: number } | null>(null);
  const [pathogens, setPathogens] = useState<PathogenMeta[]>([]);
  const [selectedPathogen, setSelectedPathogen] = useState<PathogenId>('sars2_spike');

  const [fastaText, setFastaText] = useState<string>('');
  const [analysisResult, setAnalysisResult] = useState<FastaAnalyzeResponse | null>(null);
  const [selectedStrain, setSelectedStrain] = useState<AnalyzedStrain | null>(null);
  const [analyzing, setAnalyzing] = useState<boolean>(false);

  const [tropismResult, setTropismResult] = useState<TropismResult | null>(null);
  const [odeParams, setOdeParams] = useState<OdeSliderState>(DEFAULT_ODE);
  const [organTropismMults, setOrganTropismMults] = useState<Record<string, number>>({
    nasal: 1.0,
    lung: 1.0,
    gut: 1.0,
    cns: 1.0,
    liver: 1.0,
  });
  const [odeResult, setOdeResult] = useState<OdeSimulationResponse | null>(null);
  const [odeLoading, setOdeLoading] = useState<boolean>(false);

  const [countermeasures, setCountermeasures] = useState<CountermeasureResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [highlight3DRange, setHighlight3DRange] = useState<[number, number] | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const odeTimerRef = useRef<number | null>(null);

  // Global Cmd+K / Ctrl+K shortcut for Command Palette
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Silent background bootstrap so Intake Studio feels crisp and all stages are pre-armed
  useEffect(() => {
    (async () => {
      try {
        const [h, pList, b] = await Promise.all([
          api.health(),
          api.getPathogens(),
          api.getBenchmarks().catch(() => null),
        ]);
        setHealth(h);
        setPathogens(pList);
        if (b) setBenchmarks(b);

        const sample = await api.getSampleFasta('sars2');
        setFastaText(sample.fasta_text);
        const res = await api.analyzeFasta(sample.fasta_text, 'auto');
        setAnalysisResult(res);
        setSelectedPathogen(res.detected_pathogen);
        if (res.strains.length > 0) {
          applyStrainToTwin(res.strains[0]);
        }
      } catch (err: any) {
        setErrorMsg(err?.message || 'Backend API unavailable on port 8000');
      }
    })();
  }, []);

  // Fetch countermeasures whenever selectedPathogen or selectedStrain changes
  useEffect(() => {
    const mutCodes = selectedStrain?.pathogen === selectedPathogen ? selectedStrain.mutation_codes : [];
    api
      .getCountermeasures(selectedPathogen, mutCodes)
      .then(setCountermeasures)
      .catch(() => { });

    if (!selectedStrain || selectedStrain.pathogen !== selectedPathogen) {
      api
        .computeTropism(selectedPathogen, [], 1.0)
        .then((tr) => {
          setTropismResult(tr);
          const mults: Record<string, number> = {};
          tr.organs.forEach((o) => {
            mults[o.organ] = Number((o.mutant_score / Math.max(o.wt_score, 1)).toFixed(3));
          });
          setOrganTropismMults(mults);
        })
        .catch(() => { });
    }
  }, [selectedPathogen, selectedStrain]);

  // Debounced live ODE solver
  useEffect(() => {
    if (odeTimerRef.current) window.clearTimeout(odeTimerRef.current);
    odeTimerRef.current = window.setTimeout(() => {
      setOdeLoading(true);
      api
        .simulateOde({
          ...odeParams,
          organ_tropism: organTropismMults,
          include_msw: true,
        })
        .then(setOdeResult)
        .catch(() => { })
        .finally(() => setOdeLoading(false));
    }, 120);
    return () => {
      if (odeTimerRef.current) window.clearTimeout(odeTimerRef.current);
    };
  }, [odeParams, organTropismMults]);

  const applyStrainToTwin = (strain: AnalyzedStrain) => {
    setSelectedStrain(strain);
    setSelectedPathogen(strain.pathogen);
    setTropismResult(strain.tropism);
    setOrganTropismMults(strain.ode_preset.organ_tropism);
    setHighlight3DRange(null);
    setOdeParams((prev) => ({
      ...prev,
      receptor_affinity: strain.ode_preset.receptor_affinity,
      antibody_neutralization: strain.ode_preset.antibody_neutralization,
      escape_fraction: strain.ode_preset.escape_fraction,
      viability_factor: strain.ode_preset.viability_factor,
      antibiotic_dose: strain.ode_preset.antibiotic_dose,
      fold_mic: strain.ode_preset.fold_mic,
    }));
  };

  const handleLoadSample = async (kind: 'sars2' | 'mtb_amr') => {
    setErrorMsg(null);
    setAnalyzing(true);
    try {
      const sample = await api.getSampleFasta(kind);
      setFastaText(sample.fasta_text);
      const res = await api.analyzeFasta(sample.fasta_text, sample.pathogen);
      setAnalysisResult(res);
      setSelectedPathogen(res.detected_pathogen);
      if (res.strains.length > 0) applyStrainToTwin(res.strains[0]);
      setActiveStage('triage');
    } catch (err: any) {
      setErrorMsg(err?.message || 'Sample analysis failed');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleRunAnalysis = async (overrideText?: string) => {
    const txt = overrideText ?? fastaText;
    if (!txt.trim()) return;
    setErrorMsg(null);
    setAnalyzing(true);
    try {
      const res = await api.analyzeFasta(txt, 'auto');
      setAnalysisResult(res);
      setSelectedPathogen(res.detected_pathogen);
      if (res.strains.length > 0) applyStrainToTwin(res.strains[0]);
      setActiveStage('triage');
    } catch (err: any) {
      setErrorMsg(err?.message || 'FASTA analysis failed');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleUploadFile = async (file: File) => {
    setErrorMsg(null);
    setAnalyzing(true);
    try {
      const txt = await file.text();
      setFastaText(txt);
      const res = await api.analyzeFastaFile(file, 'auto');
      setAnalysisResult(res);
      setSelectedPathogen(res.detected_pathogen);
      if (res.strains.length > 0) applyStrainToTwin(res.strains[0]);
      setActiveStage('triage');
    } catch (err: any) {
      setErrorMsg(err?.message || 'File upload failed');
    } finally {
      setAnalyzing(false);
    }
  };

  const activeMeta = pathogens.find((p) => p.id === selectedPathogen);
  const currentPipelineIdx = PIPELINE_STAGES.findIndex((s) => s.id === activeStage);
  const prevStage =
    currentPipelineIdx > 0
      ? PIPELINE_STAGES[currentPipelineIdx - 1].id
      : currentPipelineIdx === 0
        ? 'intake'
        : null;
  const nextStageDef =
    currentPipelineIdx >= 0 && currentPipelineIdx < PIPELINE_STAGES.length - 1
      ? PIPELINE_STAGES[currentPipelineIdx + 1]
      : null;
  const currentStageDef = currentPipelineIdx >= 0 ? PIPELINE_STAGES[currentPipelineIdx] : null;

  return (
    <div className="min-h-screen bg-[#09090B] text-zinc-100 flex flex-col">
      {/* Minimal 52px Top Command Bar */}
      <header className="sticky top-0 z-30 h-14 border-b border-white/[0.07] bg-[#09090B]/85 backdrop-blur-xl px-4 lg:px-6">
        <div className="max-w-[1520px] h-full mx-auto flex items-center justify-between gap-4">
          {/* Left: Editorial Wordmark + Active Specimen Breadcrumb */}
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setActiveStage('intake')}
              className="flex items-center gap-2 group shrink-0"
              title="Specimen Intake Studio"
            >
              <div className="w-7 h-7 rounded-lg bg-teal-400/10 border border-teal-400/30 flex items-center justify-center group-hover:border-teal-400/60 transition-colors">
                <Dna className="w-3.5 h-3.5 text-teal-300" />
              </div>
              <span className="font-serif text-xl tracking-tight text-zinc-50">PathoSim</span>
            </button>

            <span className="text-zinc-700 hidden sm:inline">/</span>

            {/* Active Specimen Dropdown Pill */}
            <div className="relative hidden sm:block">
              <button
                type="button"
                onClick={() => setStrainMenuOpen((o) => !o)}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white/[0.03] hover:bg-white/[0.06] border border-white/[0.07] text-[11px] font-mono text-zinc-200 transition-colors max-w-[230px]"
              >
                <span className="w-1.5 h-1.5 rounded-full bg-teal-400 shrink-0" />
                <span className="truncate">
                  {selectedStrain ? selectedStrain.strain_id : activeMeta?.short_name || selectedPathogen}
                </span>
                <ChevronDown className="w-3 h-3 text-zinc-500 shrink-0" />
              </button>

              {strainMenuOpen && (
                <>
                  <div className="fixed inset-0 z-30" onClick={() => setStrainMenuOpen(false)} />
                  <div className="absolute left-0 mt-1.5 w-72 rounded-xl bg-[#101115] border border-white/[0.1] shadow-2xl p-1.5 z-40">
                    <button
                      type="button"
                      onClick={() => {
                        setStrainMenuOpen(false);
                        setActiveStage('intake');
                      }}
                      className="w-full flex items-center gap-2 px-2.5 py-2 rounded-lg text-left text-xs font-mono text-teal-300 hover:bg-white/[0.05]"
                    >
                      <FilePlus2 className="w-3.5 h-3.5" />+ New Specimen / FASTA Cohort
                    </button>
                    {analysisResult && analysisResult.strains.length > 0 && (
                      <div className="mt-1 pt-1 border-t border-white/[0.07] max-h-60 overflow-y-auto">
                        <div className="px-2.5 py-1 text-[9px] font-mono uppercase tracking-wider text-zinc-500">
                          Active Cohort Strains
                        </div>
                        {analysisResult.strains.map((s) => (
                          <button
                            key={s.strain_id}
                            type="button"
                            onClick={() => {
                              applyStrainToTwin(s);
                              setStrainMenuOpen(false);
                            }}
                            className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg text-left text-[11px] font-mono transition-colors ${selectedStrain?.strain_id === s.strain_id
                                ? 'bg-teal-400/15 text-teal-200'
                                : 'text-zinc-300 hover:bg-white/[0.04]'
                              }`}
                          >
                            <span className="truncate">{s.strain_id}</span>
                            <span
                              className={`text-[10px] tabular-nums ${s.is_threat ? 'text-rose-400' : 'text-emerald-400'
                                }`}
                            >
                              {s.strain_threat_score.toFixed(0)}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>
          </div>

          {/* Center: Interactive 5-Stage Guided Pipeline Stepper */}
          <nav className="hidden lg:flex items-center gap-1" aria-label="Analysis Pipeline">
            {PIPELINE_STAGES.map((stage, i) => {
              const isActive = activeStage === stage.id;
              const isPassed = currentPipelineIdx > i;
              return (
                <React.Fragment key={stage.id}>
                  {i > 0 && <div className="w-3 h-px bg-white/[0.08]" />}
                  <button
                    type="button"
                    onClick={() => setActiveStage(stage.id)}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[11px] font-mono transition-all ${isActive
                        ? 'bg-white/[0.08] text-zinc-50 border border-white/[0.12] shadow-[inset_0_1px_0_0_rgba(255,255,255,0.08)]'
                        : isPassed
                          ? 'text-teal-300/90 hover:text-teal-200 hover:bg-white/[0.04] border border-transparent'
                          : 'text-zinc-400 hover:text-zinc-200 hover:bg-white/[0.04] border border-transparent'
                      }`}
                  >
                    <span
                      className={`text-[10px] tabular-nums ${isActive ? 'text-teal-300' : isPassed ? 'text-teal-400' : 'text-zinc-600'
                        }`}
                    >
                      0{stage.step}
                    </span>
                    <span>{stage.shortTitle}</span>
                  </button>
                </React.Fragment>
              );
            })}
          </nav>

          {/* Right: Pathogen Reference + Cmd+K Trigger + Minimal Status Dot */}
          <div className="flex items-center gap-2 shrink-0">
            <select
              value={selectedPathogen}
              onChange={(e) => {
                const pid = e.target.value as PathogenId;
                setSelectedPathogen(pid);
                setHighlight3DRange(null);
              }}
              aria-label="Reference Pathogen"
              className="rounded-lg bg-[#101115] border border-white/[0.09] px-2.5 py-1 text-[11px] font-mono text-zinc-200 focus:outline-none focus:border-teal-400/50"
            >
              {pathogens.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.short_name} ({p.kind === 'bacterial_amr' ? 'AMR' : 'Viral'})
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#101115] hover:bg-[#16181F] border border-white/[0.09] text-[11px] font-mono text-zinc-400 hover:text-zinc-200 transition-colors"
              title="Open Command Palette (Ctrl+K / Cmd+K)"
            >
              <Command className="w-3 h-3" />
              <span className="hidden md:inline">K</span>
            </button>

            <div
              className="flex items-center gap-1.5 px-2 py-1 rounded-lg bg-[#101115] border border-white/[0.07]"
              title={health ? `${health.esm2_mode.toUpperCase()} • ${health.device} • Online` : 'Connecting to backend'}
            >
              <span
                className={`w-2 h-2 rounded-full ${health ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                  }`}
              />
              <span className="text-[10px] font-mono text-zinc-400 hidden xl:inline">
                {health ? health.esm2_mode.toUpperCase() : 'SYNC'}
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Mobile Compact Pipeline Strip */}
      <div className="lg:hidden border-b border-white/[0.06] bg-[#0B0C10] px-3 py-1.5 flex items-center gap-1 overflow-x-auto">
        <button
          type="button"
          onClick={() => setActiveStage('intake')}
          className={`px-2.5 py-1 rounded-md text-[10px] font-mono shrink-0 ${activeStage === 'intake' ? 'bg-white/[0.1] text-zinc-100' : 'text-zinc-500'
            }`}
        >
          00 Intake
        </button>
        {PIPELINE_STAGES.map((stage) => (
          <button
            key={stage.id}
            type="button"
            onClick={() => setActiveStage(stage.id)}
            className={`px-2.5 py-1 rounded-md text-[10px] font-mono shrink-0 ${activeStage === stage.id ? 'bg-white/[0.1] text-teal-300' : 'text-zinc-500'
              }`}
          >
            0{stage.step} {stage.shortTitle}
          </button>
        ))}
      </div>

      {errorMsg && (
        <div className="max-w-[1520px] w-full mx-auto px-4 lg:px-6 pt-3">
          <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 px-3.5 py-2.5 text-xs font-mono text-rose-200">
            {errorMsg}
          </div>
        </div>
      )}

      {/* Main Stage Workspace */}
      <main className="flex-1 max-w-[1520px] w-full mx-auto px-4 lg:px-6 py-5 flex flex-col gap-5">
        {activeStage === 'intake' && (
          <IntakeStudio
            fastaText={fastaText}
            setFastaText={setFastaText}
            loading={analyzing}
            hasActiveCohort={Boolean(analysisResult && analysisResult.strains.length > 0)}
            activeCohortSummary={
              analysisResult
                ? {
                  pathogen: analysisResult.detected_pathogen,
                  totalStrains: analysisResult.total_strains,
                  threats: analysisResult.threats_flagged,
                  topStrain: selectedStrain?.strain_id || analysisResult.strains[0]?.strain_id,
                }
                : undefined
            }
            onLoadSample={handleLoadSample}
            onRunAnalysis={handleRunAnalysis}
            onUploadFile={handleUploadFile}
            onResumeCohort={() => setActiveStage('triage')}
          />
        )}

        {activeStage === 'triage' && (
          <div className="stage-enter">
            <ForecasterPanel
              pathogen={selectedPathogen}
              pathogens={pathogens}
              fastaText={fastaText}
              setFastaText={setFastaText}
              analysisResult={analysisResult}
              selectedStrain={selectedStrain}
              loading={analyzing}
              onLoadSample={(kind) => void handleLoadSample(kind)}
              onRunAnalysis={(override) => void handleRunAnalysis(override)}
              onUploadFile={(f) => void handleUploadFile(f)}
              onSelectStrain={(strain, goToStage) => {
                applyStrainToTwin(strain);
                if (goToStage) setActiveStage(goToStage as StageId);
              }}
            />
          </div>
        )}

        {activeStage === 'structure' && (
          <div className="stage-enter">
            <Structure3DViewer
              pathogen={selectedPathogen}
              pathogenMeta={activeMeta}
              selectedStrain={selectedStrain}
              countermeasures={countermeasures}
              highlightRange={highlight3DRange}
            />
          </div>
        )}

        {activeStage === 'tropism' && (
          <div className="stage-enter">
            <TropismBodyMap tropism={tropismResult} selectedStrain={selectedStrain} odeResult={odeResult} />
          </div>
        )}

        {activeStage === 'ode' && (
          <div className="stage-enter">
            <OdeKineticsPanel
              pathogen={selectedPathogen}
              params={odeParams}
              setParams={setOdeParams}
              odeResult={odeResult}
              loading={odeLoading}
              onResetToStrainPreset={() => {
                if (selectedStrain) applyStrainToTwin(selectedStrain);
              }}
            />
          </div>
        )}

        {activeStage === 'defense' && (
          <div className="stage-enter">
            <CountermeasureAndBenchmarks
              countermeasures={countermeasures}
              benchmarks={benchmarks}
              onHighlightIn3D={(range) => {
                setHighlight3DRange(range);
                setActiveStage('structure');
              }}
            />
          </div>
        )}

        {/* Contextual Bottom Stage-Progression Bar (Stages 1..5) */}
        {activeStage !== 'intake' && currentStageDef && (
          <footer className="mt-auto pt-2">
            <div className="rounded-xl bg-[#101115]/90 border border-white/[0.07] px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => prevStage && setActiveStage(prevStage)}
                className="inline-flex items-center gap-1.5 text-xs font-mono text-zinc-400 hover:text-zinc-100 transition-colors"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                <span>{prevStage === 'intake' ? 'Back to Specimen Intake' : 'Previous Stage'}</span>
              </button>

              <div className="text-[11px] font-mono text-zinc-500 hidden md:flex items-center gap-2">
                <span>Stage 0{currentStageDef.step} / 05</span>
                {selectedStrain && (
                  <>
                    <span>•</span>
                    <span className="text-zinc-300">{selectedStrain.strain_id}</span>
                  </>
                )}
              </div>

              {nextStageDef ? (
                <button
                  type="button"
                  onClick={() => setActiveStage(nextStageDef.id)}
                  className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 text-xs font-semibold tracking-tight transition-all active:scale-[0.98]"
                >
                  <span>
                    0{nextStageDef.step} • {nextStageDef.nextCta}
                  </span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => setActiveStage('intake')}
                  className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg bg-teal-400/15 hover:bg-teal-400/25 text-teal-200 border border-teal-400/30 text-xs font-mono transition-all"
                >
                  <FilePlus2 className="w-3.5 h-3.5" />
                  <span>Analyze New Specimen</span>
                </button>
              )}
            </div>
          </footer>
        )}
      </main>

      {/* Global Cmd+K Command Palette */}
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onNavigateStage={(st) => setActiveStage(st)}
        strains={analysisResult?.strains || []}
        selectedStrainId={selectedStrain?.strain_id}
        onSelectStrain={(s) => applyStrainToTwin(s)}
        pathogens={pathogens}
        selectedPathogen={selectedPathogen}
        onSelectPathogen={(pid) => {
          setSelectedPathogen(pid);
          setHighlight3DRange(null);
        }}
        onLoadSample={(kind) => void handleLoadSample(kind)}
      />
    </div>
  );
}
