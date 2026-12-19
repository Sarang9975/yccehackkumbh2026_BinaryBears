'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Box,
  Cpu,
  Database,
  History,
  Network,
  Scale,
  Search,
  X,
} from 'lucide-react';

export type WorkspaceTab = 'elsig' | 'datasets' | 'structures' | 'anatomy' | 'math' | 'legacy';

export interface CommandItem {
  id: string;
  label: string;
  subtitle: string;
  category: string;
  action: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  onNavigate: (tab: WorkspaceTab) => void;
  onOpenLicenseAudit: () => void;
  extraItems?: CommandItem[];
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  onClose,
  onNavigate,
  onOpenLicenseAudit,
  extraItems = [],
}) => {
  const [query, setQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const baseItems: CommandItem[] = useMemo(
    () => [
      {
        id: 'nav-elsig',
        label: 'Overview & Evidence-Linked Graph (ELSIG)',
        subtitle: 'W3C PROV-O provenance graph, hybrid retrieval, experiments & references',
        category: 'Workspace',
        action: () => onNavigate('elsig'),
      },
      {
        id: 'nav-datasets',
        label: 'Sequence Data Infrastructure & Versioning Studio',
        subtitle: 'Biopython FASTA validation, SHA-256 versioning, diff & RO-Crate 1.1',
        category: 'Workspace',
        action: () => onNavigate('datasets'),
      },
      {
        id: 'nav-structures',
        label: '3D Molecular Structure Studio (3Dmol.js)',
        subtitle: 'All 10 RCSB PDB structures, hydropathy/B-factor/EVEscape & C-alpha distance',
        category: 'Workspace',
        action: () => onNavigate('structures'),
      },
      {
        id: 'nav-anatomy',
        label: '3D Human Anatomy & Reference Tissue Atlas (Three.js)',
        subtitle: 'NIH HuBMAP HRA .glb organs + 13-gene HPA v23 / GTEx v8 nTPM heatmap',
        category: 'Workspace',
        action: () => onNavigate('anatomy'),
      },
      {
        id: 'nav-math',
        label: 'Mathematical Computing Workbench (SciPy + Plotly)',
        subtitle: 'Non-biological ODE systems, analytical validation, Sobol sensitivity & convergence',
        category: 'Workspace',
        action: () => onNavigate('math'),
      },
      {
        id: 'nav-legacy',
        label: 'Preserved Legacy EVEscape / PathoSim Explorer',
        subtitle: 'Original /api/* endpoints with explicit epistemic separation badges',
        category: 'Workspace',
        action: () => onNavigate('legacy'),
      },
      {
        id: 'action-license',
        label: 'Open License & Asset Compliance Audit',
        subtitle: 'Inspect commercial-use status & attribution across packages, PDB, HPA & HRA models',
        category: 'Governance',
        action: () => onOpenLicenseAudit(),
      },
    ],
    [onNavigate, onOpenLicenseAudit]
  );

  const allItems = useMemo(() => [...baseItems, ...extraItems], [baseItems, extraItems]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return allItems;
    return allItems.filter(
      (item) =>
        item.label.toLowerCase().includes(q) ||
        item.subtitle.toLowerCase().includes(q) ||
        item.category.toLowerCase().includes(q)
    );
  }, [allItems, query]);

  useEffect(() => {
    if (open) {
      setQuery('');
      setSelectedIndex(0);
      setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        setSelectedIndex((idx) => (filtered.length > 0 ? (idx + 1) % filtered.length : 0));
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setSelectedIndex((idx) =>
          filtered.length > 0 ? (idx - 1 + filtered.length) % filtered.length : 0
        );
      } else if (e.key === 'Enter' && filtered[selectedIndex]) {
        e.preventDefault();
        filtered[selectedIndex].action();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, filtered, selectedIndex, onClose]);

  if (!open) return null;

  const iconForId = (id: string) => {
    if (id.includes('elsig')) return <Network className="w-4 h-4 text-cyan-400" />;
    if (id.includes('datasets')) return <Database className="w-4 h-4 text-sky-400" />;
    if (id.includes('structures')) return <Box className="w-4 h-4 text-emerald-400" />;
    if (id.includes('anatomy')) return <Activity className="w-4 h-4 text-teal-400" />;
    if (id.includes('math')) return <Cpu className="w-4 h-4 text-violet-400" />;
    if (id.includes('legacy')) return <History className="w-4 h-4 text-amber-400" />;
    return <Scale className="w-4 h-4 text-slate-400" />;
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[12vh] px-4 bg-[#03050a]/75 backdrop-blur-md"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl rounded-2xl bg-[#0c101b] border border-white/[0.12] shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-3 px-4 py-3.5 border-b border-white/[0.08]">
          <Search className="w-4 h-4 text-cyan-400 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedIndex(0);
            }}
            placeholder="Jump to workspace, RCSB PDB structure, simulation, or audit..."
            className="flex-1 bg-transparent text-sm text-slate-100 placeholder-slate-500 outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded-md text-slate-400 hover:text-slate-100 hover:bg-white/[0.06]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="max-h-[420px] overflow-y-auto p-2 space-y-1">
          {filtered.length === 0 ? (
            <div className="py-10 text-center text-xs font-mono text-slate-500">
              No matching commands for &ldquo;{query}&rdquo;
            </div>
          ) : (
            filtered.map((item, idx) => (
              <button
                key={item.id}
                type="button"
                onMouseEnter={() => setSelectedIndex(idx)}
                onClick={() => {
                  item.action();
                  onClose();
                }}
                className={`w-full flex items-center justify-between gap-3 px-3 py-2.5 rounded-xl text-left transition-colors ${
                  idx === selectedIndex
                    ? 'bg-cyan-500/12 border border-cyan-500/30'
                    : 'border border-transparent hover:bg-white/[0.04]'
                }`}
              >
                <div className="flex items-center gap-3 min-w-0">
                  <div className="p-1.5 rounded-lg bg-white/[0.04] border border-white/[0.06] shrink-0">
                    {iconForId(item.id)}
                  </div>
                  <div className="min-w-0">
                    <div className="text-sm font-medium text-slate-100 truncate">{item.label}</div>
                    <div className="text-[11px] text-slate-400 truncate">{item.subtitle}</div>
                  </div>
                </div>
                <span className="text-[10px] font-mono uppercase tracking-wider px-2 py-0.5 rounded bg-white/[0.05] text-slate-400 shrink-0">
                  {item.category}
                </span>
              </button>
            ))
          )}
        </div>

        <div className="flex items-center justify-between px-4 py-2 border-t border-white/[0.06] bg-[#080c16] text-[10px] font-mono text-slate-500">
          <span>↑↓ Navigate • ↵ Execute • ESC Close</span>
          <span>PATHOSIM COMMAND PALETTE</span>
        </div>
      </div>
    </div>
  );
};
