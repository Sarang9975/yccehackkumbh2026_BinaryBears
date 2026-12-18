'use client';

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Box,
  Command,
  Cpu,
  Database,
  History,
  Menu,
  Network,
  Scale,
  Server,
  ShieldCheck,
  X,
} from 'lucide-react';
import { api } from '@/lib/api';
import type { StructureCatalogItem, SystemHealth } from '@/lib/types';
import { AnatomyExplorer } from '@/components/AnatomyExplorer';
import {
  CommandPalette,
  type CommandItem,
  type WorkspaceTab,
} from '@/components/CommandPalette';
import { DatasetsWorkspace } from '@/components/DatasetsWorkspace';
import { ElsigWorkspace } from '@/components/ElsigWorkspace';
import { LegacyExplorer } from '@/components/LegacyExplorer';
import { LicenseAuditDrawer } from '@/components/LicenseAuditDrawer';
import { MathWorkbench } from '@/components/MathWorkbench';
import { StructureStudio } from '@/components/StructureStudio';

interface NavEntry {
  id: WorkspaceTab;
  label: string;
  shortLabel: string;
  subtitle: string;
  icon: React.ComponentType<{ className?: string }>;
  accent: string;
}

const NAV_ITEMS: NavEntry[] = [
  {
    id: 'elsig',
    label: 'Overview & ELSIG',
    shortLabel: 'ELSIG Graph',
    subtitle: 'PROV-O Knowledge & Retrieval',
    icon: Network,
    accent: 'text-cyan-400',
  },
  {
    id: 'datasets',
    label: 'Sequence Data Studio',
    shortLabel: 'Datasets',
    subtitle: 'Biopython • SHA-256 • RO-Crate',
    icon: Database,
    accent: 'text-sky-400',
  },
  {
    id: 'structures',
    label: '3D Structure Studio',
    shortLabel: '3Dmol PDB',
    subtitle: '10 RCSB PDB Assemblies',
    icon: Box,
    accent: 'text-emerald-400',
  },
  {
    id: 'anatomy',
    label: '3D Anatomy & Atlas',
    shortLabel: 'Anatomy 3D',
    subtitle: 'NIH HRA • HPA v23 / GTEx v8',
    icon: Activity,
    accent: 'text-teal-400',
  },
  {
    id: 'math',
    label: 'Math Computing',
    shortLabel: 'SciPy ODE',
    subtitle: 'ODEs • Sobol • Convergence',
    icon: Cpu,
    accent: 'text-violet-400',
  },
  {
    id: 'legacy',
    label: 'Legacy EVEscape',
    shortLabel: 'Legacy /api',
    subtitle: 'Preserved PathoSim Suite',
    icon: History,
    accent: 'text-amber-400',
  },
];

export default function PathoSimPlatformPage() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('elsig');
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [structures, setStructures] = useState<StructureCatalogItem[]>([]);

  const [paletteOpen, setPaletteOpen] = useState(false);
  const [licenseOpen, setLicenseOpen] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  // Cross-workspace deep link targets
  const [focusedElsigNodeId, setFocusedElsigNodeId] = useState<string | null>(null);
  const [targetStructureId, setTargetStructureId] = useState<string | null>(null);

  const fetchHealth = useCallback(async () => {
    try {
      const data = await api.getSystemHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err: any) {
      setHealthError(err?.message || 'Backend unreachable');
    }
  }, []);

  useEffect(() => {
    void fetchHealth();
    api
      .getStructures()
      .then((res) => setStructures(res.structures || []))
      .catch(() => {});
  }, [fetchHealth]);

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

  const handleInspectElsigNode = useCallback((nodeId: string) => {
    setFocusedElsigNodeId(nodeId);
    setActiveTab('elsig');
  }, []);

  const extraCommandItems: CommandItem[] = useMemo(
    () =>
      structures.map((s) => ({
        id: `struct-${s.structure_id}`,
        label: `Inspect PDB ${s.pdb_id} — ${s.conformation_note}`,
        subtitle: `${s.chains.length} chains • ${s.residue_count} residues • ${s.classification}`,
        category: '3D Structure',
        action: () => {
          setTargetStructureId(s.structure_id);
          setActiveTab('structures');
        },
      })),
    [structures]
  );

  const badgeForNav = (id: WorkspaceTab): string | null => {
    if (id === 'elsig') return health ? String(health.counts.evidence_nodes) : null;
    if (id === 'datasets') return health ? `${health.counts.dataset_versions}v` : null;
    if (id === 'structures') return structures.length ? `${structures.length} PDB` : '10 PDB';
    if (id === 'anatomy') return '7 GLB';
    if (id === 'math') return health ? `${health.counts.simulation_runs} runs` : '3 ODE';
    if (id === 'legacy') return '/api/*';
    return null;
  };

  const isPgLive = Boolean(health?.is_postgresql_live);
  const dialectLabel = health
    ? isPgLive
      ? 'POSTGRESQL LIVE'
      : String(health.database_dialect || 'SQLITE_FALLBACK').toUpperCase()
    : 'CONNECTING...';

  return (
    <div className="min-h-screen flex bg-[#050811] text-slate-200">
      {/* Desktop Left Tactical Sidebar */}
      <aside className="hidden lg:flex lg:flex-col w-64 shrink-0 bg-[#080c17] border-r border-white/[0.08] sticky top-0 h-screen">
        {/* Brand Header */}
        <div className="px-4 py-4 border-b border-white/[0.08]">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-cyan-500/30 to-teal-500/10 border border-cyan-400/40 flex items-center justify-center shadow-[inset_0_1px_0_0_rgba(255,255,255,0.18)]">
              <ShieldCheck className="w-4 h-4 text-cyan-300" />
            </div>
            <div>
              <div className="font-serif text-xl leading-none text-slate-50 tracking-tight">
                PathoSim
              </div>
              <div className="text-[9px] font-mono uppercase tracking-[0.16em] text-cyan-400/90 mt-0.5">
                Research Intelligence v2.0
              </div>
            </div>
          </div>
        </div>

        {/* Navigation Links */}
        <nav className="flex-1 overflow-y-auto p-3 space-y-1">
          <div className="px-2 pb-1 text-[9px] font-mono uppercase tracking-[0.16em] text-slate-500">
            Scientific Workspaces
          </div>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            const badge = badgeForNav(item.id);
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center justify-between gap-2 px-3 py-2.5 rounded-xl border text-left transition-all active:scale-[0.99] ${
                  active
                    ? 'bg-cyan-500/12 border-cyan-400/35 shadow-[inset_0_1px_0_0_rgba(34,211,238,0.16)]'
                    : 'bg-transparent border-transparent hover:bg-white/[0.04] hover:border-white/[0.06]'
                }`}
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  <Icon className={`w-4 h-4 shrink-0 ${active ? item.accent : 'text-slate-400'}`} />
                  <div className="min-w-0">
                    <div
                      className={`text-xs font-medium truncate ${
                        active ? 'text-slate-50' : 'text-slate-300'
                      }`}
                    >
                      {item.label}
                    </div>
                    <div className="text-[10px] text-slate-500 truncate">{item.subtitle}</div>
                  </div>
                </div>
                {badge && (
                  <span className="px-1.5 py-0.5 rounded bg-white/[0.05] text-[9px] font-mono text-slate-400 tabular-nums shrink-0">
                    {badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Bottom Governance & Persistence Status */}
        <div className="p-3 border-t border-white/[0.08] space-y-2 bg-[#060912]">
          <div
            className={`px-2.5 py-2 rounded-xl border font-mono text-[10px] flex items-center justify-between gap-2 ${
              !health
                ? 'bg-slate-900/80 border-white/[0.08] text-slate-400'
                : isPgLive
                ? 'bg-emerald-500/10 border-emerald-500/25 text-emerald-300'
                : 'bg-amber-500/10 border-amber-500/25 text-amber-300'
            }`}
            title={
              isPgLive
                ? 'Connected to live PostgreSQL database'
                : 'Running on explicit local SQLite fallback (PostgreSQL DDL ready via DATABASE_URL)'
            }
          >
            <span className="inline-flex items-center gap-1.5 truncate">
              <Server className="w-3 h-3 shrink-0" />
              <span className="truncate">{dialectLabel}</span>
            </span>
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                !health ? 'bg-slate-500' : isPgLive ? 'bg-emerald-400' : 'bg-amber-400'
              }`}
            />
          </div>

          <button
            type="button"
            onClick={() => setLicenseOpen(true)}
            className="w-full flex items-center justify-between px-3 py-2 rounded-xl bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-[11px] font-mono text-slate-300 hover:text-cyan-200 transition-colors"
          >
            <span className="inline-flex items-center gap-1.5">
              <Scale className="w-3.5 h-3.5 text-cyan-400" />
              License Audit
            </span>
            <span className="text-[10px] text-slate-500">SPDX →</span>
          </button>
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-50 lg:hidden bg-[#03050a]/80 backdrop-blur-sm flex"
          onClick={() => setMobileMenuOpen(false)}
        >
          <div
            className="w-72 bg-[#080c17] border-r border-white/[0.1] p-4 flex flex-col space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between pb-3 border-b border-white/[0.08]">
              <span className="font-serif text-xl text-slate-50">PathoSim v2.0</span>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                className="p-1.5 rounded-lg bg-white/[0.05] text-slate-300"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-1 flex-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-xl border text-left ${
                      active
                        ? 'bg-cyan-500/12 border-cyan-400/35 text-slate-50'
                        : 'border-transparent text-slate-300 hover:bg-white/[0.04]'
                    }`}
                  >
                    <Icon className={`w-4 h-4 ${item.accent}`} />
                    <span className="text-xs font-medium">{item.label}</span>
                  </button>
                );
              })}
            </div>
            <button
              type="button"
              onClick={() => {
                setMobileMenuOpen(false);
                setLicenseOpen(true);
              }}
              className="w-full py-2 px-3 rounded-xl bg-white/[0.05] border border-white/[0.08] text-xs font-mono text-cyan-300"
            >
              Open License Audit
            </button>
          </div>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Telemetry Command Bar */}
        <header className="sticky top-0 z-30 h-14 px-4 lg:px-6 bg-[#070b15]/88 backdrop-blur-xl border-b border-white/[0.08] flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 rounded-lg bg-white/[0.05] border border-white/[0.08] text-slate-300"
              aria-label="Open menu"
            >
              <Menu className="w-4 h-4" />
            </button>

            {/* Live Health Pill */}
            {health && !healthError ? (
              <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[10px] font-mono font-medium bg-emerald-500/10 text-emerald-300 border border-emerald-500/25 shrink-0">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                LIVE • API v{health.version}
              </span>
            ) : (
              <button
                type="button"
                onClick={() => void fetchHealth()}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[10px] font-mono font-medium bg-rose-500/12 text-rose-300 border border-rose-500/30 shrink-0"
              >
                <span className="w-1.5 h-1.5 rounded-full bg-rose-400" />
                {healthError ? 'API OFFLINE • RETRY' : 'SYNCING...'}
              </button>
            )}

            {/* Compact Live Artifact Telemetry */}
            {health && (
              <div className="hidden xl:flex items-center gap-3 text-[10px] font-mono text-slate-400 tabular-nums">
                <span>
                  NODES <strong className="text-slate-200">{health.counts.evidence_nodes}</strong>
                </span>
                <span className="text-slate-700">/</span>
                <span>
                  EDGES <strong className="text-slate-200">{health.counts.evidence_edges}</strong>
                </span>
                <span className="text-slate-700">/</span>
                <span>
                  DATASETS <strong className="text-slate-200">{health.counts.datasets}</strong>
                </span>
                <span className="text-slate-700">/</span>
                <span>
                  SIMS <strong className="text-slate-200">{health.counts.simulation_runs}</strong>
                </span>
                <span className="text-slate-700">/</span>
                <span className={isPgLive ? 'text-emerald-300' : 'text-amber-300'}>
                  DB: {health.database_dialect}
                </span>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            {/* Cmd+K Quick Jump Trigger */}
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#0c101b] hover:bg-[#111726] border border-white/[0.1] text-xs text-slate-400 hover:text-slate-100 transition-colors"
            >
              <Command className="w-3.5 h-3.5 text-cyan-400" />
              <span className="hidden sm:inline text-[11px] font-mono">Quick Jump...</span>
              <kbd className="px-1.5 py-0.5 rounded bg-white/[0.06] text-[10px] font-mono text-slate-300">
                ⌘K
              </kbd>
            </button>

            <button
              type="button"
              onClick={() => setLicenseOpen(true)}
              className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-[11px] font-mono text-slate-300"
            >
              <Scale className="w-3.5 h-3.5 text-cyan-400" />
              <span>Audit</span>
            </button>
          </div>
        </header>

        {/* Active Workspace Viewport */}
        <main className="flex-1 p-4 lg:p-6 max-w-[1680px] w-full mx-auto">
          {activeTab === 'elsig' && (
            <ElsigWorkspace
              systemHealth={health}
              focusedNodeId={focusedElsigNodeId}
              onClearFocusedNode={() => setFocusedElsigNodeId(null)}
            />
          )}
          {activeTab === 'datasets' && (
            <DatasetsWorkspace onInspectElsigNode={handleInspectElsigNode} />
          )}
          {activeTab === 'structures' && (
            <StructureStudio initialStructureId={targetStructureId} />
          )}
          {activeTab === 'anatomy' && <AnatomyExplorer />}
          {activeTab === 'math' && (
            <MathWorkbench onInspectElsigNode={handleInspectElsigNode} />
          )}
          {activeTab === 'legacy' && <LegacyExplorer />}
        </main>
      </div>

      {/* Global Overlays */}
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onNavigate={(tab) => setActiveTab(tab)}
        onOpenLicenseAudit={() => setLicenseOpen(true)}
        extraItems={extraCommandItems}
      />

      <LicenseAuditDrawer open={licenseOpen} onClose={() => setLicenseOpen(false)} />
    </div>
  );
}
