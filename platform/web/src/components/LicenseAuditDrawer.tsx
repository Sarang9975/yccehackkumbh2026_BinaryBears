'use client';

import React, { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, ExternalLink, Scale, X } from 'lucide-react';
import { api } from '@/lib/api';
import type { LicenseAuditItem } from '@/lib/types';

interface LicenseAuditDrawerProps {
  open: boolean;
  onClose: () => void;
}

export const LicenseAuditDrawer: React.FC<LicenseAuditDrawerProps> = ({ open, onClose }) => {
  const [items, setItems] = useState<LicenseAuditItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState('');

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getLicenseAudit()
      .then((res) => {
        if (!cancelled) setItems(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err?.message || 'Failed to load license audit');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open]);

  if (!open) return null;

  const filtered = items.filter((item) => {
    const q = filter.trim().toLowerCase();
    if (!q) return true;
    return (
      item.name.toLowerCase().includes(q) ||
      item.category.toLowerCase().includes(q) ||
      item.license.toLowerCase().includes(q)
    );
  });

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-[#03050a]/75 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl h-full bg-[#0c101b] border-l border-white/[0.1] flex flex-col shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-5 py-4 border-b border-white/[0.08]">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-lg bg-cyan-500/10 border border-cyan-500/25">
              <Scale className="w-4 h-4 text-cyan-400" />
            </div>
            <div>
              <h2 className="font-serif text-xl text-slate-100 leading-tight">
                Asset Provenance &amp; Commercial License Audit
              </h2>
              <p className="text-[11px] font-mono text-slate-400">
                Live compliance ledger from /api/v1/system/license-audit
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.1] text-slate-300 border border-white/[0.08]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 border-b border-white/[0.06]">
          <input
            type="text"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter by package, dataset, 3D asset, or SPDX license..."
            className="w-full px-3 py-2 rounded-lg bg-[#070b15] border border-white/[0.08] text-xs font-mono text-slate-200 placeholder-slate-500 focus:outline-none focus:border-cyan-500/40"
          />
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-2.5">
          {loading && (
            <div className="py-12 text-center text-xs font-mono text-cyan-400 animate-pulse">
              AUDITING THIRD-PARTY ASSETS &amp; LICENSES...
            </div>
          )}
          {error && (
            <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
              {error}
            </div>
          )}
          {!loading && !error && filtered.length === 0 && (
            <div className="py-12 text-center text-xs font-mono text-slate-500">
              No matching license records found.
            </div>
          )}
          {filtered.map((item, idx) => {
            const commercialOk =
              item.commercial_use_allowed === true ||
              String(item.commercial_use_allowed).toLowerCase().includes('yes') ||
              String(item.commercial_use_allowed).toLowerCase().includes('allowed');
            const highRisk =
              String(item.copyleft_risk).toLowerCase().includes('share-alike') ||
              String(item.copyleft_risk).toLowerCase().includes('copyleft') ||
              String(item.copyleft_risk).toLowerCase().includes('high');

            return (
              <div
                key={`${item.name}-${idx}`}
                className="p-3.5 rounded-xl bg-[#111726]/80 border border-white/[0.08] space-y-2"
              >
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="text-sm font-semibold text-slate-100">{item.name}</span>
                      <span className="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded bg-white/[0.05] text-slate-400">
                        {item.category}
                      </span>
                    </div>
                    <div className="text-[11px] font-mono text-cyan-300 mt-0.5">{item.license}</div>
                  </div>
                  {item.source_url && (
                    <a
                      href={item.source_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 text-[10px] font-mono text-slate-400 hover:text-cyan-300 shrink-0"
                    >
                      Source <ExternalLink className="w-3 h-3" />
                    </a>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono">
                  <span
                    className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border ${
                      commercialOk
                        ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/25'
                        : 'bg-amber-500/10 text-amber-300 border-amber-500/25'
                    }`}
                  >
                    {commercialOk ? (
                      <CheckCircle2 className="w-3 h-3" />
                    ) : (
                      <AlertTriangle className="w-3 h-3" />
                    )}
                    Commercial: {String(item.commercial_use_allowed)}
                  </span>

                  <span
                    className={`px-2 py-0.5 rounded border ${
                      highRisk
                        ? 'bg-amber-500/10 text-amber-300 border-amber-500/25'
                        : 'bg-slate-800/80 text-slate-300 border-white/[0.08]'
                    }`}
                  >
                    Copyleft Risk: {item.copyleft_risk}
                  </span>

                  <span className="px-2 py-0.5 rounded border border-white/[0.08] bg-slate-800/60 text-slate-400">
                    Attribution: {item.attribution_required ? 'Required' : 'Optional'}
                  </span>
                </div>

                {item.notes && <p className="text-[11px] text-slate-400 leading-relaxed">{item.notes}</p>}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
