'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Box,
  Camera,
  Crosshair,
  ExternalLink,
  Layers,
  RotateCcw,
  Ruler,
  Search,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { api } from '@/lib/api';
import type {
  StructureAnalysis,
  StructureCatalogItem,
  StructureDistanceResponse,
} from '@/lib/types';
import { EpistemicBadge, ProvenanceBadge } from './EpistemicBadge';

declare global {
  interface Window {
    $3Dmol?: any;
  }
}

type RepresentationMode = 'cartoon' | 'surface' | 'stick' | 'hybrid';
type ColorMode = 'bfactor' | 'hydropathy' | 'chain' | 'evescape' | 'trap';

interface PickedAtom {
  resi: number;
  resn: string;
  chain: string;
  atom: string;
  b: number;
}

interface StructureStudioProps {
  initialStructureId?: string | null;
}

function ensure3DmolLoaded(): Promise<any> {
  if (typeof window === 'undefined') return Promise.reject(new Error('Client-only viewer'));
  if (window.$3Dmol) return Promise.resolve(window.$3Dmol);

  return new Promise((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>('script[src="/3Dmol-min.js"]');
    const deadline = Date.now() + 12000;

    const poll = () => {
      if (window.$3Dmol) {
        resolve(window.$3Dmol);
        return;
      }
      if (Date.now() > deadline) {
        reject(new Error('3Dmol.js WebGL library failed to load from /3Dmol-min.js'));
        return;
      }
      setTimeout(poll, 120);
    };

    if (!existing) {
      const script = document.createElement('script');
      script.src = '/3Dmol-min.js';
      script.async = true;
      script.onload = () => poll();
      script.onerror = () => reject(new Error('Failed to fetch /3Dmol-min.js'));
      document.body.appendChild(script);
    } else {
      poll();
    }
  });
}

const CHAIN_PALETTE = [
  '#22d3ee',
  '#34d399',
  '#f59e0b',
  '#a78bfa',
  '#fb7185',
  '#38bdf8',
  '#facc15',
  '#2dd4bf',
  '#f472b6',
  '#60a5fa',
];

export const StructureStudio: React.FC<StructureStudioProps> = ({ initialStructureId }) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<any>(null);
  const pdbCacheRef = useRef<Map<string, string>>(new Map());

  const [catalog, setCatalog] = useState<StructureCatalogItem[]>([]);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState('');

  const [selectedId, setSelectedId] = useState<string>('6vyb');
  const [analysis, setAnalysis] = useState<StructureAnalysis | null>(null);

  const [repMode, setRepMode] = useState<RepresentationMode>('cartoon');
  const [colorMode, setColorMode] = useState<ColorMode>('bfactor');
  const [visibleChains, setVisibleChains] = useState<string[]>([]);
  const [activeDomain, setActiveDomain] = useState<{ name: string; start: number; end: number } | null>(null);
  const [spinning, setSpinning] = useState(false);

  const [pdbLoading, setPdbLoading] = useState(false);
  const [pdbError, setPdbError] = useState<string | null>(null);
  const [pickedAtom, setPickedAtom] = useState<PickedAtom | null>(null);

  // Pairwise C-alpha distance state
  const [measureClickMode, setMeasureClickMode] = useState(false);
  const measureClickModeRef = useRef(false);
  measureClickModeRef.current = measureClickMode;
  const nextClickSlotRef = useRef<'A' | 'B'>('A');

  const [chainA, setChainA] = useState('A');
  const [resiA, setResiA] = useState<string>('417');
  const [chainB, setChainB] = useState('A');
  const [resiB, setResiB] = useState<string>('501');
  const [distanceResult, setDistanceResult] = useState<StructureDistanceResponse | null>(null);
  const [distanceLoading, setDistanceLoading] = useState(false);
  const [distanceError, setDistanceError] = useState<string | null>(null);

  // Load full 10-structure RCSB PDB catalog
  useEffect(() => {
    let cancelled = false;
    setCatalogLoading(true);
    api
      .getStructures()
      .then((res) => {
        if (cancelled) return;
        setCatalog(res.structures || []);
        if (initialStructureId) {
          setSelectedId(initialStructureId);
        } else if (res.structures?.length) {
          const has6vyb = res.structures.find((s) => s.structure_id === '6vyb');
          setSelectedId(has6vyb ? '6vyb' : res.structures[0].structure_id);
        }
      })
      .catch((err) => {
        if (!cancelled) setCatalogError(err?.message || 'Failed to load RCSB PDB structure catalog');
      })
      .finally(() => {
        if (!cancelled) setCatalogLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [initialStructureId]);

  // Load structural analysis whenever selected structure changes
  useEffect(() => {
    if (!selectedId) return;
    let cancelled = false;
    setActiveDomain(null);
    setPickedAtom(null);
    setDistanceResult(null);
    setDistanceError(null);
    nextClickSlotRef.current = 'A';

    api
      .getStructureAnalysis(selectedId)
      .then((res) => {
        if (cancelled) return;
        setAnalysis(res);
        setVisibleChains(res.chains || []);

        // Reset evescape/trap coloring if structure has no linked pathogen dataset
        if (!res.linked_pathogen_id) {
          setColorMode((prev) => (prev === 'evescape' || prev === 'trap' ? 'bfactor' : prev));
        }

        // Pre-populate sensible default C-alpha residues for distance tool
        const firstChain = res.chain_details?.[0];
        if (firstChain) {
          setChainA(firstChain.chain);
          setChainB(firstChain.chain);
          if (res.pdb_id === '6VYB' || res.pdb_id === '6VXX' || res.pdb_id === '7BNN') {
            setResiA('417');
            setResiB('501');
          } else {
            const span = Math.max(firstChain.max_resi - firstChain.min_resi, 20);
            setResiA(String(firstChain.min_resi + Math.floor(span * 0.3)));
            setResiB(String(firstChain.min_resi + Math.floor(span * 0.6)));
          }
        }
      })
      .catch(() => {
        if (!cancelled) setAnalysis(null);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  const executeDistanceQuery = useCallback(
    async (cA: string, rA: number, cB: string, rB: number) => {
      if (!selectedId || Number.isNaN(rA) || Number.isNaN(rB)) return;
      setDistanceLoading(true);
      setDistanceError(null);
      try {
        const res = await api.measureStructureDistance(selectedId, {
          chain_a: cA.trim() || 'A',
          resi_a: rA,
          chain_b: cB.trim() || 'A',
          resi_b: rB,
        });
        setDistanceResult(res);
      } catch (err: any) {
        setDistanceResult(null);
        setDistanceError(err?.message || 'Unable to compute C-alpha distance');
      } finally {
        setDistanceLoading(false);
      }
    },
    [selectedId]
  );

  const selectedSummary = useMemo(
    () => analysis || catalog.find((s) => s.structure_id === selectedId) || null,
    [analysis, catalog, selectedId]
  );

  // Render 3Dmol WebGL scene cleanly whenever PDB or visual parameters change
  useEffect(() => {
    if (!selectedId || !containerRef.current) return;
    let cancelled = false;

    const buildScene = async () => {
      setPdbLoading(true);
      setPdbError(null);
      try {
        const $3Dmol = await ensure3DmolLoaded();
        if (cancelled || !containerRef.current) return;

        const cacheKey = `${selectedId}::${colorMode}`;
        let pdbText = pdbCacheRef.current.get(cacheKey);
        if (!pdbText) {
          pdbText = await api.getStructurePdb(selectedId, colorMode);
          pdbCacheRef.current.set(cacheKey, pdbText);
        }
        if (cancelled || !containerRef.current) return;

        containerRef.current.innerHTML = '';
        const viewer = $3Dmol.createViewer(containerRef.current, {
          backgroundColor: '#050811',
          antialias: true,
        });
        viewerRef.current = viewer;

        viewer.addModel(pdbText, 'pdb');

        const activeChains =
          visibleChains.length > 0 ? visibleChains : selectedSummary?.chains || [];
        const baseSel = activeChains.length > 0 ? { chain: activeChains } : {};

        // Hide unselected chains cleanly
        viewer.setStyle({}, {});

        // Determine color scheme
        const bMin = selectedSummary?.bfactor_stats?.min ?? 10;
        const bMax = Math.max(selectedSummary?.bfactor_stats?.max ?? 90, bMin + 1);

        const buildColorSpec = () => {
          if (colorMode === 'bfactor') {
            return { prop: 'b', gradient: 'roygb', min: bMin, max: bMax };
          }
          if (colorMode === 'hydropathy') {
            return { prop: 'b', gradient: 'bwr', min: 5, max: 95 };
          }
          if (colorMode === 'evescape') {
            return { prop: 'b', gradient: 'rwb', min: 10, max: 90 };
          }
          if (colorMode === 'trap') {
            return { prop: 'b', gradient: 'roygb', min: 10, max: 85 };
          }
          return null;
        };

        const colorSpec = buildColorSpec();

        const applyChainOrPropStyle = (styleBuilder: (colorOpts: Record<string, unknown>) => Record<string, unknown>) => {
          if (colorMode === 'chain' && activeChains.length > 0) {
            activeChains.forEach((ch, idx) => {
              const col = CHAIN_PALETTE[idx % CHAIN_PALETTE.length];
              viewer.setStyle({ chain: ch }, styleBuilder({ color: col }));
            });
          } else if (colorSpec) {
            viewer.setStyle(baseSel, styleBuilder({ colorscheme: colorSpec }));
          } else {
            viewer.setStyle(baseSel, styleBuilder({ colorscheme: 'chain' }));
          }
        };

        if (repMode === 'cartoon') {
          applyChainOrPropStyle((c) => ({ cartoon: { ...c, opacity: 1.0 } }));
        } else if (repMode === 'stick') {
          applyChainOrPropStyle((c) => ({
            stick: { ...c, radius: 0.22 },
            cartoon: { ...c, opacity: 0.28 },
          }));
        } else if (repMode === 'surface') {
          applyChainOrPropStyle((c) => ({ cartoon: { ...c, opacity: 0.22 } }));
          if (colorMode === 'chain' && activeChains.length > 0) {
            activeChains.forEach((ch, idx) => {
              viewer.addSurface(
                $3Dmol.SurfaceType.VDW,
                { opacity: 0.84, color: CHAIN_PALETTE[idx % CHAIN_PALETTE.length] },
                { chain: ch }
              );
            });
          } else {
            viewer.addSurface(
              $3Dmol.SurfaceType.VDW,
              { opacity: 0.84, ...(colorSpec ? { colorscheme: colorSpec } : { colorscheme: 'chain' }) },
              baseSel
            );
          }
        } else if (repMode === 'hybrid') {
          applyChainOrPropStyle((c) => ({ cartoon: { ...c, opacity: 0.94 } }));
          viewer.addSurface(
            $3Dmol.SurfaceType.VDW,
            { opacity: 0.24, ...(colorSpec ? { colorscheme: colorSpec } : { color: '#38bdf8' }) },
            baseSel
          );
        }

        // Highlight active domain if selected
        if (activeDomain) {
          const domainResis: number[] = [];
          for (let r = activeDomain.start; r <= activeDomain.end; r += 1) {
            domainResis.push(r);
          }
          viewer.addStyle(
            { ...baseSel, resi: domainResis },
            {
              cartoon: { color: '#22d3ee', opacity: 1.0 },
              stick: { color: '#22d3ee', radius: 0.25 },
            }
          );
        }

        // Draw 3D C-alpha distance measurement cylinder + endpoint spheres + midpoint label
        if (distanceResult) {
          const [ax, ay, az] = distanceResult.coords_a;
          const [bx, by, bz] = distanceResult.coords_b;

          viewer.addSphere({
            center: { x: ax, y: ay, z: az },
            radius: 1.45,
            color: '#22d3ee',
          });
          viewer.addSphere({
            center: { x: bx, y: by, z: bz },
            radius: 1.45,
            color: '#f59e0b',
          });
          viewer.addCylinder({
            start: { x: ax, y: ay, z: az },
            end: { x: bx, y: by, z: bz },
            radius: 0.24,
            dashed: true,
            dashLength: 0.65,
            gapLength: 0.45,
            color: '#22d3ee',
            fromCap: 1,
            toCap: 1,
          });
          viewer.addLabel(`${distanceResult.distance_angstrom.toFixed(2)} Å`, {
            position: { x: (ax + bx) / 2, y: (ay + by) / 2, z: (az + bz) / 2 },
            backgroundColor: 'rgba(6, 182, 212, 0.92)',
            fontColor: '#050811',
            fontSize: 12,
            borderThickness: 1,
            borderColor: '#a5f3fc',
          });
          viewer.addLabel(distanceResult.residue_a, {
            position: { x: ax, y: ay + 1.8, z: az },
            backgroundColor: 'rgba(12, 16, 27, 0.9)',
            fontColor: '#67e8f9',
            fontSize: 10,
            borderThickness: 1,
            borderColor: '#22d3ee',
          });
          viewer.addLabel(distanceResult.residue_b, {
            position: { x: bx, y: by + 1.8, z: bz },
            backgroundColor: 'rgba(12, 16, 27, 0.9)',
            fontColor: '#fcd34d',
            fontSize: 10,
            borderThickness: 1,
            borderColor: '#f59e0b',
          });
        }

        // Interactive residue picker (also feeds 2-click distance measurement when enabled)
        viewer.setClickable({}, true, (atom: any) => {
          if (!atom) return;
          const picked: PickedAtom = {
            resi: atom.resi,
            resn: atom.resn || 'UNK',
            chain: atom.chain || 'A',
            atom: atom.atom || 'CA',
            b: typeof atom.b === 'number' ? atom.b : 0,
          };
          setPickedAtom(picked);

          if (measureClickModeRef.current) {
            if (nextClickSlotRef.current === 'A') {
              setChainA(picked.chain);
              setResiA(String(picked.resi));
              nextClickSlotRef.current = 'B';
            } else {
              setChainB(picked.chain);
              setResiB(String(picked.resi));
              nextClickSlotRef.current = 'A';
              // Trigger immediate server-verified C-alpha distance calculation
              setChainA((currChainA) => {
                setResiA((currResiA) => {
                  void executeDistanceQuery(currChainA, Number(currResiA), picked.chain, picked.resi);
                  return currResiA;
                });
                return currChainA;
              });
            }
          }
        });

        if (activeDomain) {
          viewer.zoomTo({ ...baseSel, resi: [activeDomain.start, activeDomain.end] }, 450);
        } else {
          viewer.zoomTo(baseSel);
        }
        viewer.render();
        if (spinning) viewer.spin(true);
      } catch (err: any) {
        if (!cancelled) {
          setPdbError(err?.message || 'Failed to render 3Dmol WebGL structure');
        }
      } finally {
        if (!cancelled) setPdbLoading(false);
      }
    };

    void buildScene();
    return () => {
      cancelled = true;
    };
  }, [
    selectedId,
    repMode,
    colorMode,
    visibleChains,
    activeDomain,
    distanceResult,
    selectedSummary,
    spinning,
    executeDistanceQuery,
  ]);

  useEffect(() => {
    if (viewerRef.current) {
      viewerRef.current.spin(spinning);
    }
  }, [spinning]);

  const handleExportPng = () => {
    if (!viewerRef.current || typeof viewerRef.current.pngURI !== 'function') return;
    const uri = viewerRef.current.pngURI();
    const a = document.createElement('a');
    a.href = uri;
    a.download = `${selectedSummary?.pdb_id || selectedId}_${colorMode}_${repMode}.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const toggleChain = (chain: string) => {
    setVisibleChains((prev) => {
      if (prev.includes(chain)) {
        return prev.length > 1 ? prev.filter((c) => c !== chain) : prev;
      }
      return [...prev, chain];
    });
  };

  const filteredCatalog = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    if (!q) return catalog;
    return catalog.filter(
      (item) =>
        item.pdb_id.toLowerCase().includes(q) ||
        item.title.toLowerCase().includes(q) ||
        item.conformation_note.toLowerCase().includes(q) ||
        item.structure_id.toLowerCase().includes(q)
    );
  }, [catalog, searchTerm]);

  const hasLinkedPathogen = Boolean(selectedSummary?.linked_pathogen_id);

  return (
    <div className="space-y-4 workspace-enter">
      {/* Header Row */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-cyan-400">
              3Dmol.js WebGL Structural Instrumentation
            </span>
            <EpistemicBadge status={selectedSummary?.epistemic_status || 'EXPERIMENTAL_VALIDATED'} />
            <ProvenanceBadge
              source={`RCSB PDB ${selectedSummary?.pdb_id || ''}`}
              license="CC0 1.0 Public Domain"
              url={selectedSummary?.source_url}
            />
          </div>
          <h1 className="font-serif text-3xl text-slate-50 tracking-tight mt-1">
            3D Molecular Structure Studio
          </h1>
        </div>

        <div className="flex items-center gap-2 text-[11px] font-mono text-slate-400">
          <span className="px-2.5 py-1 rounded-lg bg-[#0c101b] border border-white/[0.08] tabular-nums">
            CATALOG: <strong className="text-emerald-300">{catalog.length}</strong> PUBLIC PDB ASSEMBLIES
          </span>
        </div>
      </div>

      {/* Main Layout: Structure Catalog Rail + Full-Bleed WebGL Viewport */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Left Rail: Searchable 10-PDB Catalog */}
        <div className="xl:col-span-3 surface-panel rounded-2xl p-3 flex flex-col max-h-[700px]">
          <div className="flex items-center gap-2 px-2.5 py-2 rounded-xl bg-[#070b15] border border-white/[0.08] mb-2.5">
            <Search className="w-3.5 h-3.5 text-slate-400 shrink-0" />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Filter 10 RCSB PDB structures..."
              className="w-full bg-transparent text-xs font-mono text-slate-200 placeholder-slate-500 outline-none"
            />
          </div>

          <div className="flex-1 overflow-y-auto space-y-1.5 pr-0.5">
            {catalogLoading && (
              <div className="py-10 text-center text-xs font-mono text-cyan-400 animate-pulse">
                INDEXING DATA/STRUCTURES/*.PDB...
              </div>
            )}
            {catalogError && (
              <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
                {catalogError}
              </div>
            )}
            {filteredCatalog.map((item) => {
              const active = item.structure_id === selectedId;
              return (
                <button
                  key={item.structure_id}
                  type="button"
                  onClick={() => setSelectedId(item.structure_id)}
                  className={`w-full text-left p-2.5 rounded-xl border transition-all active:scale-[0.99] ${
                    active
                      ? 'bg-cyan-500/10 border-cyan-400/40 shadow-[inset_0_1px_0_0_rgba(34,211,238,0.18)]'
                      : 'bg-[#111726]/55 border-white/[0.06] hover:border-white/[0.14] hover:bg-[#141c2f]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-cyan-300 tracking-wider">
                      PDB {item.pdb_id}
                    </span>
                    <span className="font-mono text-[10px] text-slate-400 tabular-nums">
                      {item.chains.length}ch • {item.residue_count.toLocaleString()} aa
                    </span>
                  </div>
                  <div className="text-xs font-medium text-slate-100 mt-1 line-clamp-1">
                    {item.conformation_note}
                  </div>
                  <div className="text-[10px] text-slate-400 mt-0.5 line-clamp-1">{item.title}</div>
                  <div className="flex items-center justify-between mt-1.5 text-[10px] font-mono text-slate-500 tabular-nums">
                    <span>{item.atom_count.toLocaleString()} atoms</span>
                    <span>{item.file_size_kb} KB</span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Center/Right: Full-Bleed 3Dmol Viewport + C-alpha Distance Tool & Provenance */}
        <div className="xl:col-span-9 space-y-4">
          {/* WebGL Cinema Frame */}
          <div className="relative rounded-2xl bg-[#050811] border border-white/[0.08] overflow-hidden shadow-2xl">
            {/* Top Floating Frosted HUD */}
            <div className="absolute top-3 left-3 right-3 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
              {/* Property Coloring Controls */}
              <div className="pointer-events-auto hud-glass rounded-xl px-2 py-1.5 flex flex-wrap items-center gap-1">
                <Box className="w-3.5 h-3.5 text-cyan-400 ml-1 mr-0.5" />
                {(
                  [
                    { id: 'bfactor', label: 'B-Factor' },
                    { id: 'hydropathy', label: 'Hydropathy' },
                    { id: 'chain', label: 'Chains' },
                    { id: 'evescape', label: 'EVEscape', needsPathogen: true },
                    { id: 'trap', label: 'Trap Score', needsPathogen: true },
                  ] as const
                ).map((m) => {
                  const disabled = 'needsPathogen' in m && m.needsPathogen && !hasLinkedPathogen;
                  const isActive = colorMode === m.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      disabled={disabled}
                      title={
                        disabled
                          ? 'Requires linked EVEscape dataset (select 6VYB, 6VXX, 7BNN, 7CAB, 1RVX, 5FYL, 7TFO, 7PUY, or 7TYO)'
                          : `Color structure by ${m.label}`
                      }
                      onClick={() => setColorMode(m.id)}
                      className={`px-2 py-1 rounded-lg text-[10px] font-mono uppercase tracking-wide transition-all ${
                        isActive
                          ? 'bg-cyan-500/18 text-cyan-200 border border-cyan-400/40'
                          : disabled
                          ? 'text-slate-600 cursor-not-allowed border border-transparent'
                          : 'text-slate-400 hover:text-slate-100 hover:bg-white/[0.05] border border-transparent'
                      }`}
                    >
                      {m.label}
                    </button>
                  );
                })}
              </div>

              {/* Representation & Camera Controls */}
              <div className="pointer-events-auto hud-glass rounded-xl px-2 py-1.5 flex flex-wrap items-center gap-1">
                {(['cartoon', 'surface', 'stick', 'hybrid'] as RepresentationMode[]).map((st) => (
                  <button
                    key={st}
                    type="button"
                    onClick={() => setRepMode(st)}
                    className={`px-2 py-1 rounded-lg text-[10px] font-mono uppercase transition-colors ${
                      repMode === st
                        ? 'bg-white/[0.12] text-slate-50 border border-white/[0.16]'
                        : 'text-slate-400 hover:text-slate-100 border border-transparent'
                    }`}
                  >
                    {st}
                  </button>
                ))}

                <div className="h-3.5 w-px bg-white/10 mx-1" />

                <button
                  type="button"
                  onClick={() => setSpinning((s) => !s)}
                  className={`px-2 py-1 rounded-lg text-[10px] font-mono uppercase transition-colors ${
                    spinning
                      ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-400/35'
                      : 'text-slate-400 hover:text-slate-100 border border-transparent'
                  }`}
                >
                  {spinning ? 'Spin On' : 'Spin'}
                </button>

                <button
                  type="button"
                  onClick={() => {
                    setActiveDomain(null);
                    viewerRef.current?.zoomTo();
                    viewerRef.current?.render();
                  }}
                  title="Reset Camera"
                  className="p-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.1] text-slate-300 border border-white/[0.08] active:scale-95 transition-all"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                </button>

                <button
                  type="button"
                  onClick={handleExportPng}
                  title="Export High-Res PNG Screenshot"
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-white/[0.04] hover:bg-cyan-500/15 hover:text-cyan-200 hover:border-cyan-400/30 text-slate-300 border border-white/[0.08] text-[10px] font-mono active:scale-95 transition-all"
                >
                  <Camera className="w-3.5 h-3.5" />
                  <span>PNG</span>
                </button>
              </div>
            </div>

            {/* Chain Filter & Domain Quick-Zoom Floating Left Rail */}
            <div className="hidden md:flex flex-col gap-2 absolute top-16 left-3 z-10 w-48 pointer-events-none">
              {/* Chains */}
              {selectedSummary && selectedSummary.chains.length > 0 && (
                <div className="pointer-events-auto hud-glass rounded-xl p-2.5 space-y-1.5">
                  <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-slate-400">
                    <span className="flex items-center gap-1">
                      <Layers className="w-3 h-3 text-cyan-400" /> Chains
                    </span>
                    <button
                      type="button"
                      onClick={() => setVisibleChains(selectedSummary.chains)}
                      className="text-cyan-400 hover:underline"
                    >
                      All
                    </button>
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {selectedSummary.chains.map((ch, idx) => {
                      const on = visibleChains.includes(ch);
                      return (
                        <button
                          key={ch}
                          type="button"
                          onClick={() => toggleChain(ch)}
                          className={`px-2 py-0.5 rounded-md text-[10px] font-mono border transition-all ${
                            on
                              ? 'bg-white/[0.1] text-slate-100 border-white/[0.18]'
                              : 'bg-transparent text-slate-600 border-white/[0.05]'
                          }`}
                        >
                          <span
                            className="inline-block w-1.5 h-1.5 rounded-full mr-1"
                            style={{ backgroundColor: CHAIN_PALETTE[idx % CHAIN_PALETTE.length] }}
                          />
                          {ch}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Functional Domains Quick-Zoom */}
              {analysis?.domains && analysis.domains.length > 0 && (
                <div className="pointer-events-auto hud-glass rounded-xl p-2.5 space-y-1.5 max-h-[250px] overflow-y-auto">
                  <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-slate-400">
                    <span className="flex items-center gap-1">
                      <Crosshair className="w-3 h-3 text-emerald-400" /> Domains
                    </span>
                    {activeDomain && (
                      <button
                        type="button"
                        onClick={() => setActiveDomain(null)}
                        className="text-rose-300 hover:underline"
                      >
                        Clear
                      </button>
                    )}
                  </div>
                  <div className="space-y-1">
                    {analysis.domains.map((dom) => {
                      const isSel = activeDomain?.name === dom.name;
                      return (
                        <button
                          key={dom.name}
                          type="button"
                          onClick={() => setActiveDomain(isSel ? null : dom)}
                          className={`w-full flex items-center justify-between px-2 py-1 rounded-lg text-[10px] font-mono border transition-colors ${
                            isSel
                              ? 'bg-cyan-500/18 text-cyan-200 border-cyan-400/40'
                              : 'bg-white/[0.03] text-slate-300 border-white/[0.06] hover:bg-white/[0.07]'
                          }`}
                        >
                          <span className="truncate">{dom.name}</span>
                          <span className="text-slate-400 tabular-nums shrink-0 ml-1">
                            {dom.start}–{dom.end}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>

            {/* 3Dmol WebGL Canvas */}
            <div ref={containerRef} className="w-full h-[540px] relative" />

            {pdbLoading && (
              <div className="absolute inset-0 bg-[#050811]/75 backdrop-blur-sm flex items-center justify-center z-20">
                <div className="px-4 py-2 rounded-xl bg-[#0c101b] border border-cyan-400/35 text-xs font-mono text-cyan-300 animate-pulse">
                  STREAMING RCSB PDB {selectedSummary?.pdb_id || selectedId.toUpperCase()} ({colorMode.toUpperCase()})...
                </div>
              </div>
            )}

            {pdbError && (
              <div className="absolute inset-0 flex items-center justify-center p-6 z-20">
                <div className="max-w-md p-4 rounded-xl bg-rose-950/80 border border-rose-500/35 text-xs font-mono text-rose-200 text-center">
                  {pdbError}
                </div>
              </div>
            )}

            {/* Bottom Floating Legend & Picked Residue HUD */}
            <div className="absolute bottom-3 left-3 right-3 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
              <div className="pointer-events-auto hud-glass rounded-xl px-3 py-1.5 flex items-center gap-3 text-[10px] font-mono text-slate-300">
                <span className="text-cyan-300 font-semibold">
                  {colorMode === 'bfactor' && 'B-Factor: Low (Blue) → High Flexibility (Red)'}
                  {colorMode === 'hydropathy' && 'Kyte-Doolittle: Hydrophilic (-4.5 Blue) → Hydrophobic (+4.5 Red)'}
                  {colorMode === 'chain' && 'Assembly Colored by Polypeptide Chain'}
                  {colorMode === 'evescape' && 'EVEscape Propensity: Conserved (Blue) → High Escape (Red)'}
                  {colorMode === 'trap' && 'Evolutionary Trap Score: Low → Durable Target (High)'}
                </span>
                {measureClickMode && (
                  <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-400/35 animate-pulse">
                    2-CLICK MEASURE ACTIVE (SELECT ENDPOINT {nextClickSlotRef.current})
                  </span>
                )}
              </div>

              {pickedAtom && (
                <div className="pointer-events-auto hud-glass rounded-xl px-3 py-1.5 text-[11px] font-mono text-slate-200 tabular-nums border-cyan-500/30">
                  Picked:{' '}
                  <span className="text-cyan-300 font-semibold">
                    {pickedAtom.resn}
                    {pickedAtom.resi}
                  </span>{' '}
                  • Chain <span className="text-emerald-300">{pickedAtom.chain}</span> • Atom{' '}
                  {pickedAtom.atom} • B={pickedAtom.b.toFixed(2)}
                </div>
              )}
            </div>
          </div>

          {/* Bottom Split: Pairwise C-alpha Distance Tool + RCSB Provenance & Structural Stats */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* Pairwise C-alpha Distance Measurement Workbench */}
            <div className="lg:col-span-6 surface-panel rounded-2xl p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Ruler className="w-4 h-4 text-cyan-400" />
                  <h2 className="text-sm font-semibold text-slate-100">
                    3D Cα–Cα Euclidean Distance Measurement
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setMeasureClickMode((v) => !v);
                    nextClickSlotRef.current = 'A';
                  }}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[10px] font-mono uppercase border transition-all ${
                    measureClickMode
                      ? 'bg-amber-500/18 text-amber-200 border-amber-400/40'
                      : 'bg-white/[0.04] text-slate-300 border-white/[0.08] hover:border-cyan-400/35'
                  }`}
                >
                  <Sparkles className="w-3 h-3" />
                  {measureClickMode ? 'Click 2 Atoms ON' : '2-Click Pick Mode'}
                </button>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                <div>
                  <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                    Chain A
                  </label>
                  <input
                    type="text"
                    value={chainA}
                    onChange={(e) => setChainA(e.target.value.toUpperCase())}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-cyan-200 focus:border-cyan-400/45 outline-none"
                  />
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                    Residue A
                  </label>
                  <input
                    type="number"
                    value={resiA}
                    onChange={(e) => setResiA(e.target.value)}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-cyan-200 tabular-nums focus:border-cyan-400/45 outline-none"
                  />
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                    Chain B
                  </label>
                  <input
                    type="text"
                    value={chainB}
                    onChange={(e) => setChainB(e.target.value.toUpperCase())}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-amber-200 focus:border-amber-400/45 outline-none"
                  />
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                    Residue B
                  </label>
                  <input
                    type="number"
                    value={resiB}
                    onChange={(e) => setResiB(e.target.value)}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-amber-200 tabular-nums focus:border-amber-400/45 outline-none"
                  />
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={distanceLoading}
                  onClick={() => executeDistanceQuery(chainA, Number(resiA), chainB, Number(resiB))}
                  className="flex-1 py-2 px-3 rounded-xl bg-cyan-500/18 hover:bg-cyan-500/25 border border-cyan-400/40 text-xs font-mono font-medium text-cyan-100 active:scale-[0.99] transition-all disabled:opacity-50"
                >
                  {distanceLoading ? 'COMPUTING Cα VECTOR...' : 'Measure & Draw 3D Vector'}
                </button>
                {distanceResult && (
                  <button
                    type="button"
                    onClick={() => setDistanceResult(null)}
                    title="Clear 3D measurement"
                    className="p-2 rounded-xl bg-white/[0.04] hover:bg-rose-500/15 hover:text-rose-300 border border-white/[0.08] text-slate-400"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                )}
              </div>

              {distanceError && (
                <div className="p-2.5 rounded-xl bg-rose-500/10 border border-rose-500/25 text-[11px] font-mono text-rose-300">
                  {distanceError}
                </div>
              )}

              {distanceResult && (
                <div className="p-3 rounded-xl bg-[#070b15] border border-cyan-500/25 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-mono text-slate-400">
                      {distanceResult.residue_a} ↔ {distanceResult.residue_b}
                    </span>
                    <EpistemicBadge status={distanceResult.epistemic_status} compact />
                  </div>
                  <div className="flex items-baseline gap-2">
                    <span className="text-2xl font-mono font-semibold text-cyan-300 tabular-nums">
                      {distanceResult.distance_angstrom.toFixed(3)} Å
                    </span>
                    <span className="text-[10px] font-mono text-slate-500">
                      Direct PDB Cα Euclidean norm
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[10px] font-mono text-slate-400 tabular-nums">
                    <div>A: [{distanceResult.coords_a.join(', ')}]</div>
                    <div>B: [{distanceResult.coords_b.join(', ')}]</div>
                  </div>
                </div>
              )}
            </div>

            {/* RCSB PDB Provenance & Descriptive Structural Metrics */}
            <div className="lg:col-span-6 surface-panel rounded-2xl p-4 space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                    Experimental Crystal / Cryo-EM Provenance
                  </div>
                  <h2 className="text-sm font-semibold text-slate-100 mt-0.5">
                    {selectedSummary?.pdb_id} — {selectedSummary?.conformation_note}
                  </h2>
                </div>
                {selectedSummary?.source_url && (
                  <a
                    href={selectedSummary.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-emerald-500/12 text-emerald-300 border border-emerald-500/30 text-[10px] font-mono hover:bg-emerald-500/20 shrink-0"
                  >
                    RCSB PDB <ExternalLink className="w-3 h-3" />
                  </a>
                )}
              </div>

              {selectedSummary && (
                <>
                  <p className="text-[11px] text-slate-400 leading-relaxed">{selectedSummary.title}</p>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                    <div className="p-2 rounded-xl bg-[#070b15] border border-white/[0.06]">
                      <div className="text-[9px] font-mono uppercase text-slate-500">Deposition</div>
                      <div className="text-xs font-mono text-slate-100 tabular-nums mt-0.5">
                        {selectedSummary.deposition_date}
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-[#070b15] border border-white/[0.06]">
                      <div className="text-[9px] font-mono uppercase text-slate-500">B-Factor Med</div>
                      <div className="text-xs font-mono text-cyan-300 tabular-nums mt-0.5">
                        {selectedSummary.bfactor_stats.median.toFixed(1)} Å²
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-[#070b15] border border-white/[0.06]">
                      <div className="text-[9px] font-mono uppercase text-slate-500">Mean KD Hydro</div>
                      <div className="text-xs font-mono text-amber-300 tabular-nums mt-0.5">
                        {selectedSummary.hydropathy_mean_kd.toFixed(3)}
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-[#070b15] border border-white/[0.06]">
                      <div className="text-[9px] font-mono uppercase text-slate-500">BBox (Å)</div>
                      <div className="text-[11px] font-mono text-emerald-300 tabular-nums mt-0.5">
                        {selectedSummary.bounding_box
                          ? `${selectedSummary.bounding_box.x_span_angstrom.toFixed(0)}×${selectedSummary.bounding_box.y_span_angstrom.toFixed(0)}×${selectedSummary.bounding_box.z_span_angstrom.toFixed(0)}`
                          : 'N/A'}
                      </div>
                    </div>
                  </div>

                  {/* Chain Spans Table */}
                  <div className="max-h-28 overflow-y-auto rounded-xl border border-white/[0.06] bg-[#070b15]">
                    <table className="w-full text-left text-[11px] font-mono">
                      <thead className="sticky top-0 bg-[#0c101b] text-[10px] uppercase text-slate-500 border-b border-white/[0.06]">
                        <tr>
                          <th className="px-2.5 py-1.5">Chain</th>
                          <th className="px-2.5 py-1.5">Residues</th>
                          <th className="px-2.5 py-1.5">Span</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.04] tabular-nums text-slate-300">
                        {selectedSummary.chain_details.map((cd) => (
                          <tr key={cd.chain}>
                            <td className="px-2.5 py-1 text-cyan-300 font-semibold">{cd.chain}</td>
                            <td className="px-2.5 py-1">{cd.residue_count}</td>
                            <td className="px-2.5 py-1 text-slate-400">
                              {cd.min_resi} → {cd.max_resi}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
