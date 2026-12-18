'use client';

import React from 'react';
import { ExternalLink, Scale, ShieldAlert, ShieldCheck, BookOpen, Cpu, FlaskConical } from 'lucide-react';
import { EPISTEMIC_META, normalizeEpistemicStatus, type EpistemicStatus } from '@/lib/epistemic';

interface EpistemicBadgeProps {
  status?: string | null;
  compact?: boolean;
  className?: string;
}

function StatusIcon({ status }: { status: EpistemicStatus }) {
  switch (status) {
    case 'EXPERIMENTAL_VALIDATED':
      return <ShieldCheck className="w-3 h-3 shrink-0" />;
    case 'COMPUTATIONAL_VERIFIED':
      return <Cpu className="w-3 h-3 shrink-0" />;
    case 'LITERATURE_REPORTED':
      return <BookOpen className="w-3 h-3 shrink-0" />;
    case 'ILLUSTRATIVE_DEMO':
      return <ShieldAlert className="w-3 h-3 shrink-0" />;
    default:
      return <FlaskConical className="w-3 h-3 shrink-0" />;
  }
}

export const EpistemicBadge: React.FC<EpistemicBadgeProps> = ({
  status,
  compact = false,
  className = '',
}) => {
  const normalized = normalizeEpistemicStatus(status);
  const meta = EPISTEMIC_META[normalized];

  return (
    <span
      title={`${meta.label}: ${meta.description}`}
      className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md border font-mono text-[10px] font-medium uppercase tracking-wider whitespace-nowrap ${meta.badgeClass} ${className}`}
    >
      <StatusIcon status={normalized} />
      <span>{compact ? meta.shortLabel : meta.label}</span>
    </span>
  );
};

interface ProvenanceBadgeProps {
  source: string;
  license?: string;
  url?: string;
  className?: string;
}

export const ProvenanceBadge: React.FC<ProvenanceBadgeProps> = ({
  source,
  license,
  url,
  className = '',
}) => {
  const inner = (
    <span
      className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md border border-white/[0.08] bg-slate-900/80 text-slate-300 font-mono text-[10px] tracking-wide hover:border-cyan-500/35 hover:text-cyan-200 transition-colors ${className}`}
    >
      <Scale className="w-3 h-3 text-slate-400 shrink-0" />
      <span className="truncate max-w-[200px]">{source}</span>
      {license && (
        <>
          <span className="text-slate-600">•</span>
          <span className="text-cyan-300/90">{license}</span>
        </>
      )}
      {url && <ExternalLink className="w-2.5 h-2.5 text-slate-400 shrink-0" />}
    </span>
  );

  if (url) {
    return (
      <a href={url} target="_blank" rel="noopener noreferrer" className="inline-flex">
        {inner}
      </a>
    );
  }

  return inner;
};
