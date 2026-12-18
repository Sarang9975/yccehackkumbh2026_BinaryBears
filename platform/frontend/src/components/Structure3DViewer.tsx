import React, { useEffect, useRef, useState } from 'react';
import { Box, Crosshair, RotateCcw, Sparkles } from 'lucide-react';
import { api } from '../api';
import type { AnalyzedStrain, CountermeasureResponse, PathogenId, PathogenMeta } from '../types';

declare global {
  interface Window {
    $3Dmol: any;
  }
}

interface Props {
  pathogen: PathogenId;
  pathogenMeta?: PathogenMeta;
  selectedStrain: AnalyzedStrain | null;
  countermeasures: CountermeasureResponse | null;
  highlightRange?: [number, number] | null;
}

export const Structure3DViewer: React.FC<Props> = ({
  pathogen,
  pathogenMeta,
  selectedStrain,
  countermeasures,
  highlightRange,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<any>(null);

  const [mode, setMode] = useState<'escape' | 'trap'>('escape');
  const [conformation, setConformation] = useState<string>(pathogenMeta?.default_conformation || 'open');
  const [styleType, setStyleType] = useState<'cartoon' | 'surface' | 'both'>('cartoon');
  const [spinning, setSpinning] = useState<boolean>(false);
  const [loadingPdb, setLoadingPdb] = useState<boolean>(false);
  const [pdbError, setPdbError] = useState<string | null>(null);
  const [pickedResidue, setPickedResidue] = useState<{ resi: number; resn: string; chain: string; b: number } | null>(
    null
  );

  useEffect(() => {
    if (pathogenMeta) {
      setConformation(pathogenMeta.default_conformation || pathogenMeta.conformations[0] || 'closed');
    }
  }, [pathogen, pathogenMeta]);

  useEffect(() => {
    let cancelled = false;
    const renderStructure = async () => {
      if (!containerRef.current || !window.$3Dmol) {
        setPdbError('3Dmol WebGL library not loaded');
        return;
      }
      setLoadingPdb(true);
      setPdbError(null);
      try {
        const pdbText = await api.getStructurePdb(pathogen, mode, conformation);
        if (cancelled || !containerRef.current) return;

        containerRef.current.innerHTML = '';
        const viewer = window.$3Dmol.createViewer(containerRef.current, {
          backgroundColor: '#06070A',
          antialias: true,
        });
        viewerRef.current = viewer;

        viewer.addModel(pdbText, 'pdb');

        const colorSpec =
          mode === 'escape'
            ? { prop: 'b', gradient: 'rwb', min: 10, max: 90 }
            : { prop: 'b', gradient: 'roygb', min: 10, max: 85 };

        if (styleType === 'cartoon' || styleType === 'both') {
          viewer.setStyle(
            {},
            {
              cartoon: {
                colorscheme: colorSpec,
                opacity: styleType === 'both' ? 0.9 : 1.0,
              },
            }
          );
        }
        if (styleType === 'surface') {
          viewer.setStyle({}, { cartoon: { color: '#27272A', opacity: 0.25 } });
          viewer.addSurface(window.$3Dmol.SurfaceType.VDW, {
            opacity: 0.85,
            colorscheme: colorSpec,
          });
        } else if (styleType === 'both') {
          viewer.addSurface(window.$3Dmol.SurfaceType.VDW, {
            opacity: 0.28,
            colorscheme: colorSpec,
          });
        }

        const muts = selectedStrain?.mutations || [];
        const threatResis = muts.filter((m) => m.is_threat).map((m) => m.pos);
        const decoyResis = muts.filter((m) => !m.is_threat).map((m) => m.pos);

        if (threatResis.length > 0) {
          viewer.addStyle({ resi: threatResis }, { sphere: { color: '#F43F5E', radius: 1.85 } });
          muts
            .filter((m) => m.is_threat)
            .slice(0, 8)
            .forEach((m) => {
              viewer.addLabel(m.mutation, {
                position: { resi: m.pos, chain: 'A' },
                backgroundColor: 'rgba(225, 29, 72, 0.88)',
                fontColor: '#ffffff',
                fontSize: 11,
                borderThickness: 1,
                borderColor: '#fda4af',
              });
            });
        }

        if (decoyResis.length > 0) {
          viewer.addStyle({ resi: decoyResis }, { sphere: { color: '#10B981', radius: 1.45 } });
        }

        if (highlightRange) {
          const rangeResis = [];
          for (let r = highlightRange[0]; r <= highlightRange[1]; r++) rangeResis.push(r);
          viewer.addStyle(
            { resi: rangeResis },
            { stick: { color: '#10B981', radius: 0.45 }, sphere: { color: '#10B981', radius: 1.1 } }
          );
        } else if (mode === 'trap' && countermeasures?.top_trap_residues?.length) {
          const trapResis = countermeasures.top_trap_residues.slice(0, 10).map((t) => t.pos);
          viewer.addStyle({ resi: trapResis }, { sphere: { color: '#10B981', radius: 1.5 } });
        }

        viewer.setClickable({}, true, (atom: any) => {
          if (atom) {
            setPickedResidue({
              resi: atom.resi,
              resn: atom.resn,
              chain: atom.chain,
              b: typeof atom.b === 'number' ? atom.b : 0,
            });
          }
        });

        viewer.zoomTo();
        viewer.render();
        if (spinning) viewer.spin(true);
      } catch (err: any) {
        if (!cancelled) setPdbError(err?.message || 'Failed to load PDB structure');
      } finally {
        if (!cancelled) setLoadingPdb(false);
      }
    };
    void renderStructure();
    return () => {
      cancelled = true;
    };
  }, [pathogen, mode, conformation, styleType, selectedStrain, highlightRange, countermeasures]);

  useEffect(() => {
    if (viewerRef.current) {
      viewerRef.current.spin(spinning);
    }
  }, [spinning]);

  const mutations = selectedStrain?.mutations || [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="text-[10px] font-mono uppercase tracking-[0.16em] text-zinc-500">
            Stage 02 // Conformational Structure Studio
          </div>
          <h1 className="font-serif text-3xl tracking-tight text-zinc-50 mt-0.5">
            {pathogenMeta?.short_name || pathogen} 3D Escape Topology
          </h1>
        </div>
        {selectedStrain && (
          <div className="text-[11px] font-mono text-zinc-400">
            Mapped Strain: <span className="text-teal-300 font-semibold">{selectedStrain.strain_id}</span>
          </div>
        )}
      </div>

      {/* Full-Bleed 3Dmol Cinema Frame */}
      <div className="relative rounded-2xl bg-[#06070A] border border-white/[0.08] overflow-hidden shadow-2xl">
        {/* Top Floating Frosted Control HUD */}
        <div className="absolute top-3.5 left-3.5 right-3.5 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
          <div className="pointer-events-auto flex flex-wrap items-center gap-1.5 px-2.5 py-1.5 rounded-xl backdrop-blur-xl bg-[#0B0C10]/85 border border-white/[0.08]">
            <Box className="w-3.5 h-3.5 text-teal-400 ml-1" />
            <div className="h-3.5 w-px bg-white/10 mx-1" />
            <button
              type="button"
              onClick={() => setMode('escape')}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-mono transition-all ${
                mode === 'escape'
                  ? 'bg-rose-500/15 text-rose-300 border border-rose-500/35'
                  : 'text-zinc-400 hover:text-zinc-200 border border-transparent'
              }`}
            >
              Escape Heatmap
            </button>
            <button
              type="button"
              onClick={() => setMode('trap')}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-mono transition-all ${
                mode === 'trap'
                  ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/35'
                  : 'text-zinc-400 hover:text-zinc-200 border border-transparent'
              }`}
            >
              Evolutionary Traps
            </button>
          </div>

          <div className="pointer-events-auto flex flex-wrap items-center gap-1.5 px-2.5 py-1.5 rounded-xl backdrop-blur-xl bg-[#0B0C10]/85 border border-white/[0.08]">
            {pathogenMeta && pathogenMeta.conformations.length > 1 && (
              <div className="flex items-center gap-1 mr-1.5 pr-1.5 border-r border-white/[0.08]">
                {pathogenMeta.conformations.map((c) => (
                  <button
                    key={c}
                    type="button"
                    onClick={() => setConformation(c)}
                    className={`px-2 py-1 rounded-md text-[10px] font-mono uppercase transition-colors ${
                      conformation === c
                        ? 'bg-teal-400/15 text-teal-300 border border-teal-400/35'
                        : 'text-zinc-400 hover:text-zinc-100'
                    }`}
                  >
                    {c}
                  </button>
                ))}
              </div>
            )}

            {(['cartoon', 'surface', 'both'] as const).map((st) => (
              <button
                key={st}
                type="button"
                onClick={() => setStyleType(st)}
                className={`px-2 py-1 rounded-md text-[10px] font-mono uppercase transition-colors ${
                  styleType === st
                    ? 'bg-white/[0.1] text-zinc-100 border border-white/[0.12]'
                    : 'text-zinc-400 hover:text-zinc-100'
                }`}
              >
                {st === 'both' ? 'hybrid' : st}
              </button>
            ))}

            <button
              type="button"
              onClick={() => setSpinning((v) => !v)}
              className={`px-2 py-1 rounded-md text-[10px] font-mono uppercase transition-colors ${
                spinning
                  ? 'bg-teal-400/15 text-teal-300 border border-teal-400/35'
                  : 'text-zinc-400 hover:text-zinc-100'
              }`}
            >
              {spinning ? 'Spin On' : 'Spin'}
            </button>

            <button
              type="button"
              onClick={() => {
                viewerRef.current?.zoomTo();
                viewerRef.current?.render();
              }}
              title="Reset Camera"
              className="p-1.5 rounded-md bg-white/[0.04] hover:bg-white/[0.1] text-zinc-300 border border-white/[0.08]"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Floating Side Mutation Zoom Rail (when mutations are active) */}
        {mutations.length > 0 && (
          <div className="hidden md:flex flex-col gap-1.5 absolute top-20 right-3.5 z-10 w-44 max-h-[420px] overflow-y-auto p-2.5 rounded-xl backdrop-blur-xl bg-[#0B0C10]/85 border border-white/[0.08]">
            <div className="flex items-center gap-1.5 text-[10px] font-mono uppercase tracking-wider text-zinc-400 px-1 pb-1 border-b border-white/[0.06]">
              <Crosshair className="w-3 h-3 text-teal-400" />
              <span>Zoom to Residue</span>
            </div>
            {mutations.map((m) => (
              <button
                key={m.mutation}
                type="button"
                onClick={() => {
                  if (viewerRef.current) {
                    viewerRef.current.zoomTo({ resi: m.pos });
                    viewerRef.current.render();
                  }
                }}
                className="flex items-center justify-between gap-2 px-2 py-1.5 rounded-lg bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.05] text-[11px] font-mono transition-colors text-left"
              >
                <span className="flex items-center gap-1.5 text-zinc-100 font-semibold">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      m.is_threat ? 'bg-rose-500' : 'bg-emerald-500'
                    }`}
                  />
                  {m.mutation}
                </span>
                <span className="text-[10px] text-zinc-400 tabular-nums">{m.escape_risk.toFixed(0)}</span>
              </button>
            ))}
          </div>
        )}

        {/* 3Dmol Canvas */}
        <div ref={containerRef} className="w-full h-[600px] relative" />

        {loadingPdb && (
          <div className="absolute inset-0 bg-[#06070A]/80 backdrop-blur-sm flex items-center justify-center z-20">
            <div className="px-4 py-2 rounded-xl bg-[#101115] border border-teal-400/30 text-xs font-mono text-teal-300 animate-pulse">
              STREAMING ANNOTATED PDB STRUCTURE...
            </div>
          </div>
        )}

        {pdbError && (
          <div className="absolute inset-0 flex items-center justify-center text-rose-400 font-mono text-xs z-20">
            {pdbError}
          </div>
        )}

        {/* Bottom Legend & Picked Residue Telemetry */}
        <div className="absolute bottom-3.5 left-3.5 right-3.5 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
          <div className="pointer-events-auto flex flex-wrap items-center gap-3 px-3 py-2 rounded-xl backdrop-blur-xl bg-[#0B0C10]/85 border border-white/[0.08] text-[11px] font-mono">
            <span className="flex items-center gap-1.5 text-rose-300">
              <span className="w-2 h-2 rounded-full bg-rose-500" />
              Threat Mutants ({mutations.filter((m) => m.is_threat).length})
            </span>
            <span className="flex items-center gap-1.5 text-emerald-300">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              Decoys / Conserved Traps
            </span>
            <span className="text-zinc-400 hidden sm:inline">
              {mode === 'escape' ? 'Backbone: Blue → Red (Escape)' : 'Backbone: Trap B-Factor'}
            </span>
          </div>

          {pickedResidue && (
            <div className="pointer-events-auto px-3 py-2 rounded-xl backdrop-blur-xl bg-[#0B0C10]/90 border border-teal-400/30 text-[11px] font-mono text-zinc-200">
              Picked:{' '}
              <span className="text-teal-300 font-semibold">
                {pickedResidue.resn}
                {pickedResidue.resi}
              </span>{' '}
              (Chain {pickedResidue.chain}) • Score:{' '}
              <span className="text-amber-300 tabular-nums">{pickedResidue.b.toFixed(1)}/100</span>
            </div>
          )}
        </div>
      </div>

      {/* Compact Mobile Fallback Chip Strip */}
      {mutations.length > 0 && (
        <div className="md:hidden rounded-xl bg-[#101115] border border-white/[0.08] p-3">
          <div className="flex items-center gap-2 mb-2 text-[10px] font-mono uppercase tracking-wider text-zinc-400">
            <Sparkles className="w-3.5 h-3.5 text-teal-400" />
            <span>Tap Residue to Zoom</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {mutations.map((m) => (
              <button
                key={m.mutation}
                type="button"
                onClick={() => {
                  if (viewerRef.current) {
                    viewerRef.current.zoomTo({ resi: m.pos });
                    viewerRef.current.render();
                  }
                }}
                className={`px-2 py-1 rounded-lg text-[11px] font-mono border ${
                  m.is_threat
                    ? 'bg-rose-500/15 text-rose-300 border-rose-500/30'
                    : 'bg-emerald-500/10 text-emerald-300 border-emerald-500/25'
                }`}
              >
                {m.mutation}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
