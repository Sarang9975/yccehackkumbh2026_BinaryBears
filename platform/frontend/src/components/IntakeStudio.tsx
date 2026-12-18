import React, { useState } from 'react';
import {
  Activity,
  ArrowRight,
  Check,
  FileCode2,
  FlaskConical,
  Loader2,
  Sparkles,
  Upload,
} from 'lucide-react';

interface Props {
  fastaText: string;
  setFastaText: (v: string) => void;
  loading: boolean;
  hasActiveCohort: boolean;
  activeCohortSummary?: {
    pathogen: string;
    totalStrains: number;
    threats: number;
    topStrain?: string;
  };
  onLoadSample: (kind: 'sars2' | 'mtb_amr') => Promise<void>;
  onRunAnalysis: (overrideText?: string) => Promise<void>;
  onUploadFile: (file: File) => Promise<void>;
  onResumeCohort: () => void;
}

const PIPELINE_STEPS = [
  { id: 1, title: 'Aligning FASTA Sequences', sub: 'Needleman–Wunsch & header substitution parsing' },
  { id: 2, title: 'ESM-2 & EVEscape Scoring', sub: 'Grammaticality, semantic shift & epistatic synergy' },
  { id: 3, title: 'HPA / GTEx Organ Tropism', sub: '5-compartment receptor & protease entry profiling' },
  { id: 4, title: '5-Organ Coupled ODE', sub: 'Solving within-host kinetics & selection window' },
];

export const IntakeStudio: React.FC<Props> = ({
  fastaText,
  setFastaText,
  loading,
  hasActiveCohort,
  activeCohortSummary,
  onLoadSample,
  onRunAnalysis,
  onUploadFile,
  onResumeCohort,
}) => {
  const [dragOver, setDragOver] = useState(false);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void onUploadFile(file);
    }
  };

  return (
    <div className="relative architectural-grid rounded-3xl border border-white/[0.06] overflow-hidden stage-enter">
      {/* Subtle ambient radial glow */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-40 left-1/4 w-[620px] h-[420px] rounded-full bg-teal-500/[0.07] blur-[120px]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -bottom-32 right-1/5 w-[480px] h-[360px] rounded-full bg-indigo-500/[0.06] blur-[120px]"
      />

      <div className="relative max-w-[1380px] mx-auto px-6 py-8 lg:px-10 lg:py-12 grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12 items-start">
        {/* Left: Editorial Narrative & Clinical Case Studies (5 cols) */}
        <div className="lg:col-span-5 flex flex-col justify-between space-y-7">
          <div className="space-y-4">
            <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded-full bg-white/[0.04] border border-white/[0.08] text-[10px] font-mono uppercase tracking-[0.16em] text-zinc-400">
              <span className="w-1.5 h-1.5 rounded-full bg-teal-400" />
              Computational Pathogen Intelligence • MED-02
            </div>

            <h1 className="font-serif text-4xl sm:text-5xl tracking-[-0.02em] leading-[1.04] text-zinc-50">
              Forecast immune escape <span className="italic text-teal-300">&amp;</span> host organ tropism before emergence.
            </h1>

            <p className="text-sm text-zinc-400 leading-relaxed max-w-md">
              Ingest blind pathogen sequences or substitution lists. PathoSim separates viable evolutionary threats from lethal decoys, maps 3D structural escape, and simulates 5-organ infection kinetics.
            </p>

            {/* Understated proof specs */}
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-1 text-[11px] font-mono text-zinc-400">
              <span className="flex items-center gap-1.5">
                <span className="w-1 h-1 rounded-full bg-teal-400" />
                Pre-Cutoff EVEscape + ESM-2
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-1 h-1 rounded-full bg-teal-400" />
                NIH HRA 3D Body Twin
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-1 h-1 rounded-full bg-teal-400" />
                5-Organ Coupled ODE
              </span>
            </div>
          </div>

          {/* Clinical Case Study Cards */}
          <div className="space-y-2.5">
            <div className="text-[10px] font-mono uppercase tracking-[0.14em] text-zinc-500">
              Curated Clinical Case Studies
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-2.5">
              <button
                type="button"
                onClick={() => void onLoadSample('sars2')}
                disabled={loading}
                className="group text-left rounded-2xl bg-[#101115]/90 hover:bg-[#16181F] border border-white/[0.08] hover:border-teal-400/40 p-4 transition-all active:scale-[0.99] disabled:opacity-50"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <div className="w-8 h-8 rounded-xl bg-teal-400/10 border border-teal-400/25 flex items-center justify-center shrink-0">
                      <Sparkles className="w-4 h-4 text-teal-300" />
                    </div>
                    <div>
                      <div className="text-xs font-semibold text-zinc-100 group-hover:text-teal-200 transition-colors">
                        SARS-CoV-2 Spike Blind Cohort
                      </div>
                      <div className="text-[11px] text-zinc-400 mt-0.5">
                        Pre-Omicron RBD &amp; Furin cleavage variants mixed with lethal decoys
                      </div>
                    </div>
                  </div>
                  <ArrowRight className="w-4 h-4 text-zinc-500 group-hover:text-teal-300 group-hover:translate-x-0.5 transition-all shrink-0 mt-1" />
                </div>
              </button>

              <button
                type="button"
                onClick={() => void onLoadSample('mtb_amr')}
                disabled={loading}
                className="group text-left rounded-2xl bg-[#101115]/90 hover:bg-[#16181F] border border-white/[0.08] hover:border-amber-400/40 p-4 transition-all active:scale-[0.99] disabled:opacity-50"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <div className="w-8 h-8 rounded-xl bg-amber-400/10 border border-amber-400/25 flex items-center justify-center shrink-0">
                      <FlaskConical className="w-4 h-4 text-amber-300" />
                    </div>
                    <div>
                      <div className="text-xs font-semibold text-zinc-100 group-hover:text-amber-200 transition-colors">
                        M. tuberculosis RpoB AMR Cohort
                      </div>
                      <div className="text-[11px] text-zinc-400 mt-0.5">
                        RRDR Rifampicin resistance profiling &amp; Mutant Selection Window sweep
                      </div>
                    </div>
                  </div>
                  <ArrowRight className="w-4 h-4 text-zinc-500 group-hover:text-amber-300 group-hover:translate-x-0.5 transition-all shrink-0 mt-1" />
                </div>
              </button>
            </div>
          </div>

          {/* Resume Preloaded/Active Cohort Pill */}
          {hasActiveCohort && activeCohortSummary && (
            <button
              type="button"
              onClick={onResumeCohort}
              className="group w-full rounded-xl bg-white/[0.03] hover:bg-white/[0.06] border border-white/[0.08] hover:border-teal-400/35 px-4 py-3 flex items-center justify-between gap-3 transition-all"
            >
              <div className="flex items-center gap-2.5 min-w-0">
                <Activity className="w-4 h-4 text-teal-400 shrink-0" />
                <div className="text-left min-w-0">
                  <div className="text-[11px] font-mono text-zinc-300 truncate">
                    Resume Active Cohort:{' '}
                    <span className="text-teal-300 font-semibold">
                      {activeCohortSummary.topStrain || activeCohortSummary.pathogen}
                    </span>
                  </div>
                  <div className="text-[10px] font-mono text-zinc-500">
                    {activeCohortSummary.totalStrains} strains • {activeCohortSummary.threats} threats flagged
                  </div>
                </div>
              </div>
              <span className="inline-flex items-center gap-1 text-[11px] font-mono text-teal-300 shrink-0">
                Open Triage
                <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-0.5 transition-transform" />
              </span>
            </button>
          )}
        </div>

        {/* Right: Elevated Obsidian Specimen Composer (7 cols) */}
        <div className="lg:col-span-7">
          <div className="rounded-2xl bg-[#101115] border border-white/[0.08] shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)] p-5 sm:p-6 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <FileCode2 className="w-4 h-4 text-teal-400" />
                <div>
                  <h2 className="text-sm font-semibold text-zinc-100">Specimen Sequence Composer</h2>
                  <p className="text-[11px] text-zinc-500">
                    Supports multi-FASTA cohorts, partial fragments, or comma-separated substitutions
                  </p>
                </div>
              </div>
              <span className="text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded bg-white/[0.04] text-zinc-400 border border-white/[0.08]">
                Auto-Detect Pathogen
              </span>
            </div>

            {loading ? (
              <div className="rounded-xl bg-[#09090B] border border-white/[0.07] p-6 space-y-4 min-h-[340px] flex flex-col justify-center">
                <div className="flex items-center gap-2.5 text-xs font-mono text-teal-300">
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>EXECUTING PREDICTIVE ESCAPE &amp; TROPISM PIPELINE...</span>
                </div>
                <div className="space-y-3 pt-2">
                  {PIPELINE_STEPS.map((step, i) => (
                    <div
                      key={step.id}
                      className="flex items-start gap-3 rounded-lg bg-[#101115] border border-white/[0.06] px-3.5 py-2.5"
                    >
                      <div className="w-5 h-5 rounded-full bg-teal-400/15 border border-teal-400/35 flex items-center justify-center shrink-0 mt-0.5">
                        {i === 0 ? (
                          <Check className="w-3 h-3 text-teal-300" />
                        ) : (
                          <span className="w-1.5 h-1.5 rounded-full bg-teal-300 animate-pulse" />
                        )}
                      </div>
                      <div>
                        <div className="text-xs font-medium text-zinc-200">{step.title}</div>
                        <div className="text-[11px] font-mono text-zinc-500">{step.sub}</div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <>
                {/* Drag-and-drop FASTA Dropzone */}
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={handleDrop}
                  className={`rounded-xl border border-dashed px-4 py-4 text-center transition-all ${
                    dragOver
                      ? 'border-teal-400 bg-teal-400/10'
                      : 'border-white/[0.12] bg-[#09090B]/70 hover:border-teal-400/40'
                  }`}
                >
                  <label className="cursor-pointer flex flex-col sm:flex-row items-center justify-center gap-2.5">
                    <Upload className="w-4 h-4 text-teal-400" />
                    <span className="text-xs text-zinc-200 font-medium">
                      Drop <span className="font-mono text-teal-300">.fasta / .fa</span> file here, or click to browse
                    </span>
                    <input
                      type="file"
                      accept=".fasta,.fa,.txt"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) void onUploadFile(f);
                      }}
                    />
                  </label>
                </div>

                {/* Sequence / Mutation Editor */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-zinc-500">
                    <span>Raw FASTA or Amino Acid Substitutions</span>
                    <button
                      type="button"
                      onClick={() => setFastaText('')}
                      className="hover:text-zinc-300 transition-colors"
                    >
                      Clear buffer
                    </button>
                  </div>
                  <textarea
                    value={fastaText}
                    onChange={(e) => setFastaText(e.target.value)}
                    rows={11}
                    spellCheck={false}
                    placeholder={
                      '>CANDIDATE_STRAIN_01\nMFVFLVLLPLVSSQCVNLTTRTQLPPAYTNSFTRGVYYPDKVFRSSVLHSTQDLFLPFFS...\n\nOr enter quick substitutions: K417N, E484K, N501Y, P681H'
                    }
                    className="w-full rounded-xl bg-[#09090B] border border-white/[0.08] focus:border-teal-400/50 focus:outline-none p-3.5 text-[11px] font-mono text-zinc-300 leading-relaxed resize-none"
                  />
                </div>

                {/* Primary CTA */}
                <div className="flex flex-col sm:flex-row items-center justify-between gap-3 pt-1">
                  <div className="text-[11px] font-mono text-zinc-500">
                    Runs GPU/CPU ESM-2 + Pre-Cutoff EVEscape + 3D Structural Projection
                  </div>
                  <button
                    type="button"
                    onClick={() => void onRunAnalysis()}
                    disabled={loading || !fastaText.trim()}
                    className="w-full sm:w-auto px-5 py-2.5 rounded-xl bg-zinc-100 hover:bg-white disabled:opacity-40 text-zinc-950 font-semibold text-xs tracking-tight transition-all active:scale-[0.98] flex items-center justify-center gap-2 shadow-lg shadow-white/[0.06]"
                  >
                    <span>Run Predictive Pipeline</span>
                    <ArrowRight className="w-4 h-4" />
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
