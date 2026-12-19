import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Award,
  Box,
  CornerDownLeft,
  Dna,
  FilePlus2,
  FlaskConical,
  Search,
  ShieldAlert,
  Sliders,
  Sparkles,
} from 'lucide-react';
import type { AnalyzedStrain, PathogenId, PathogenMeta } from '../types';

export type StageId = 'intake' | 'triage' | 'structure' | 'tropism' | 'ode' | 'defense';

interface CommandItem {
  id: string;
  section: string;
  label: string;
  hint?: string;
  icon: React.ReactNode;
  action: () => void;
}

interface Props {
  open: boolean;
  onClose: () => void;
  onNavigateStage: (stage: StageId) => void;
  strains: AnalyzedStrain[];
  selectedStrainId?: string;
  onSelectStrain: (strain: AnalyzedStrain) => void;
  pathogens: PathogenMeta[];
  selectedPathogen: PathogenId;
  onSelectPathogen: (pid: PathogenId) => void;
  onLoadSample: (kind: 'sars2' | 'mtb_amr') => void;
}

export const CommandPalette: React.FC<Props> = ({
  open,
  onClose,
  onNavigateStage,
  strains,
  selectedStrainId,
  onSelectStrain,
  pathogens,
  selectedPathogen,
  onSelectPathogen,
  onLoadSample,
}) => {
  const [query, setQuery] = useState('');
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setActiveIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  const items = useMemo<CommandItem[]>(() => {
    const list: CommandItem[] = [
      {
        id: 'nav-intake',
        section: 'Pipeline Stages',
        label: '00 // Specimen Intake Studio',
        hint: 'Upload FASTA or load clinical case study',
        icon: <FilePlus2 className="w-4 h-4 text-teal-400" />,
        action: () => onNavigateStage('intake'),
      },
      {
        id: 'nav-triage',
        section: 'Pipeline Stages',
        label: '01 // Cohort Triage & Mutation Dissection',
        hint: 'Threat vs decoy ranking & ESM-2 landscape',
        icon: <ShieldAlert className="w-4 h-4 text-rose-400" />,
        action: () => onNavigateStage('triage'),
      },
      {
        id: 'nav-structure',
        section: 'Pipeline Stages',
        label: '02 // 3D Escape Structure Studio',
        hint: 'Interactive 3Dmol protein conformational twin',
        icon: <Box className="w-4 h-4 text-teal-400" />,
        action: () => onNavigateStage('structure'),
      },
      {
        id: 'nav-tropism',
        section: 'Pipeline Stages',
        label: '03 // 3D Human Body & Organ Pathology Twin',
        hint: 'NIH HRA 3D organs & HPA/GTEx micro-environment',
        icon: <Activity className="w-4 h-4 text-amber-400" />,
        action: () => onNavigateStage('tropism'),
      },
      {
        id: 'nav-ode',
        section: 'Pipeline Stages',
        label: '04 // Within-Host ODE Kinetics & MSW',
        hint: '5-organ coupled differential equation simulator',
        icon: <Sliders className="w-4 h-4 text-teal-400" />,
        action: () => onNavigateStage('ode'),
      },
      {
        id: 'nav-defense',
        section: 'Pipeline Stages',
        label: '05 // Countermeasure Design & Validation',
        hint: 'Evolutionary trap cocktails & pre-cutoff AUROC',
        icon: <Award className="w-4 h-4 text-emerald-400" />,
        action: () => onNavigateStage('defense'),
      },
      {
        id: 'sample-sars2',
        section: 'Clinical Case Studies',
        label: 'Load SARS-CoV-2 Spike Blind Cohort',
        hint: 'Pre-Omicron escape vs decoy cohort',
        icon: <Sparkles className="w-4 h-4 text-teal-300" />,
        action: () => onLoadSample('sars2'),
      },
      {
        id: 'sample-mtb',
        section: 'Clinical Case Studies',
        label: 'Load M. tuberculosis RpoB AMR Cohort',
        hint: 'Rifampicin resistance & MSW cohort',
        icon: <FlaskConical className="w-4 h-4 text-amber-300" />,
        action: () => onLoadSample('mtb_amr'),
      },
    ];

    strains.forEach((s) => {
      list.push({
        id: `strain-${s.strain_id}`,
        section: 'Active Cohort Strains',
        label: `Activate Strain: ${s.strain_id}`,
        hint: `${s.strain_verdict} • Threat ${s.strain_threat_score.toFixed(1)}${
          s.strain_id === selectedStrainId ? ' • ACTIVE' : ''
        }`,
        icon: <Dna className="w-4 h-4 text-zinc-400" />,
        action: () => onSelectStrain(s),
      });
    });

    pathogens.forEach((p) => {
      list.push({
        id: `pathogen-${p.id}`,
        section: 'Switch Pathogen Reference',
        label: p.short_name,
        hint: `${p.organism}${p.id === selectedPathogen ? ' • SELECTED' : ''}`,
        icon: <Dna className="w-4 h-4 text-teal-400" />,
        action: () => onSelectPathogen(p.id),
      });
    });

    return list;
  }, [strains, selectedStrainId, pathogens, selectedPathogen, onNavigateStage, onSelectStrain, onSelectPathogen, onLoadSample]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (it) =>
        it.label.toLowerCase().includes(q) ||
        (it.hint && it.hint.toLowerCase().includes(q)) ||
        it.section.toLowerCase().includes(q)
    );
  }, [items, query]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query]);

  if (!open) return null;

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActiveIdx((i) => (filtered.length > 0 ? (i + 1) % filtered.length : 0));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActiveIdx((i) => (filtered.length > 0 ? (i - 1 + filtered.length) % filtered.length : 0));
    } else if (e.key === 'Enter' && filtered[activeIdx]) {
      e.preventDefault();
      filtered[activeIdx].action();
      onClose();
    }
  };

  // Group filtered items by section while preserving flattened index for keyboard navigation
  const sections: { name: string; entries: { item: CommandItem; flatIndex: number }[] }[] = [];
  filtered.forEach((item, flatIndex) => {
    let sec = sections.find((s) => s.name === item.section);
    if (!sec) {
      sec = { name: item.section, entries: [] };
      sections.push(sec);
    }
    sec.entries.push({ item, flatIndex });
  });

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[12vh] px-4 bg-black/70 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl rounded-2xl bg-[#101115] border border-white/[0.12] shadow-2xl overflow-hidden stage-enter"
        onClick={(e) => e.stopPropagation()}
        onKeyDown={handleKeyDown}
      >
        {/* Search Input */}
        <div className="flex items-center gap-3 px-4 py-3.5 border-b border-white/[0.08]">
          <Search className="w-4 h-4 text-zinc-400 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to stage, switch strain, change pathogen, or load cohort..."
            className="w-full bg-transparent text-sm text-zinc-100 placeholder:text-zinc-500 focus:outline-none"
          />
          <kbd className="px-1.5 py-0.5 rounded bg-white/[0.06] border border-white/[0.08] text-[10px] font-mono text-zinc-400">
            ESC
          </kbd>
        </div>

        {/* Results */}
        <div className="max-h-[380px] overflow-y-auto p-2 space-y-3">
          {sections.length === 0 ? (
            <div className="py-10 text-center text-xs font-mono text-zinc-500">
              No matching stages, strains, or commands.
            </div>
          ) : (
            sections.map((sec) => (
              <div key={sec.name} className="space-y-1">
                <div className="px-2.5 py-1 text-[10px] font-mono uppercase tracking-[0.14em] text-zinc-500">
                  {sec.name}
                </div>
                {sec.entries.map(({ item, flatIndex }) => {
                  const isActive = flatIndex === activeIdx;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onMouseEnter={() => setActiveIdx(flatIndex)}
                      onClick={() => {
                        item.action();
                        onClose();
                      }}
                      className={`w-full flex items-center justify-between gap-3 px-3 py-2 rounded-xl text-left transition-colors ${
                        isActive ? 'bg-white/[0.08] text-zinc-100' : 'text-zinc-300 hover:bg-white/[0.04]'
                      }`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span className="shrink-0">{item.icon}</span>
                        <div className="min-w-0">
                          <div className="text-xs font-medium truncate">{item.label}</div>
                          {item.hint && (
                            <div className="text-[10px] font-mono text-zinc-500 truncate">{item.hint}</div>
                          )}
                        </div>
                      </div>
                      {isActive && <CornerDownLeft className="w-3.5 h-3.5 text-teal-300 shrink-0" />}
                    </button>
                  );
                })}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
};
