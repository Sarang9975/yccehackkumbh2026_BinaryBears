'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { PlotlyFigure } from '@/lib/types';

interface PlotlyChartProps {
  figure?: PlotlyFigure | null;
  data?: Array<Record<string, unknown>>;
  layout?: Record<string, unknown>;
  height?: number;
  className?: string;
  onPointClick?: (event: {
    x?: unknown;
    y?: unknown;
    z?: unknown;
    pointIndex?: number;
    curveNumber?: number;
    customdata?: unknown;
  }) => void;
}

function mergeAxisDefaults(axis: unknown): Record<string, unknown> {
  const obj = (axis && typeof axis === 'object' ? axis : {}) as Record<string, unknown>;
  return {
    gridcolor: 'rgba(255, 255, 255, 0.06)',
    zerolinecolor: 'rgba(148, 163, 184, 0.2)',
    linecolor: 'rgba(255, 255, 255, 0.1)',
    tickfont: { color: '#94a3b8', size: 10, family: 'JetBrains Mono, ui-monospace, monospace' },
    titlefont: { color: '#cbd5e1', size: 11, family: 'JetBrains Mono, ui-monospace, monospace' },
    ...obj,
  };
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  figure,
  data,
  layout,
  height = 340,
  className = '',
  onPointClick,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const clickCallbackRef = useRef(onPointClick);
  clickCallbackRef.current = onPointClick;
  const [renderError, setRenderError] = useState<string | null>(null);
  const [ready, setReady] = useState<boolean>(false);

  const traceData = useMemo(() => figure?.data ?? data ?? [], [figure?.data, data]);
  const rawLayout = useMemo(() => figure?.layout ?? layout ?? {}, [figure?.layout, layout]);

  useEffect(() => {
    let active = true;
    let resizeObserver: ResizeObserver | null = null;
    let plotlyInstance: any = null;
    const el = containerRef.current;
    if (!el) return;

    const renderPlot = async () => {
      try {
        const mod: any = await import('plotly.js-dist-min');
        plotlyInstance = mod.default || mod;
        if (!active || !el) return;

        const baseLayout: Record<string, unknown> = {
          paper_bgcolor: 'rgba(0,0,0,0)',
          plot_bgcolor: 'rgba(8, 12, 24, 0.65)',
          font: {
            family: 'JetBrains Mono, ui-monospace, monospace',
            color: '#cbd5e1',
            size: 11,
          },
          autosize: true,
          margin: { l: 54, r: 22, t: 38, b: 46 },
          hoverlabel: {
            bgcolor: '#0c101b',
            bordercolor: '#22d3ee',
            font: { color: '#f1f5f9', family: 'JetBrains Mono, monospace', size: 11 },
          },
          legend: {
            bgcolor: 'rgba(12, 16, 27, 0.7)',
            bordercolor: 'rgba(255, 255, 255, 0.08)',
            borderwidth: 1,
            font: { size: 10, color: '#cbd5e1' },
          },
          ...rawLayout,
        };

        // Preserve 3D scene if present, otherwise style 2D axes cleanly
        if (rawLayout.scene && typeof rawLayout.scene === 'object') {
          const sceneObj = rawLayout.scene as Record<string, unknown>;
          baseLayout.scene = {
            bgcolor: 'rgba(8, 12, 24, 0.72)',
            xaxis: mergeAxisDefaults(sceneObj.xaxis),
            yaxis: mergeAxisDefaults(sceneObj.yaxis),
            zaxis: mergeAxisDefaults(sceneObj.zaxis),
            ...sceneObj,
          };
        } else {
          baseLayout.xaxis = mergeAxisDefaults(rawLayout.xaxis);
          baseLayout.yaxis = mergeAxisDefaults(rawLayout.yaxis);
        }

        const config = {
          responsive: true,
          displaylogo: false,
          modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
          toImageButtonOptions: {
            format: 'png',
            filename: 'pathosim_plot',
            scale: 2,
          },
        };

        await plotlyInstance.react(el, traceData, baseLayout, config);
        if (!active) return;

        setRenderError(null);
        setReady(true);

        const plotEl = el as HTMLDivElement & {
          on?: (eventName: string, handler: (ev: any) => void) => void;
          removeAllListeners?: (eventName: string) => void;
        };
        if (typeof plotEl.removeAllListeners === 'function') {
          plotEl.removeAllListeners('plotly_click');
        }
        if (typeof plotEl.on === 'function') {
          plotEl.on('plotly_click', (ev: any) => {
            const pt = ev?.points?.[0];
            if (pt && clickCallbackRef.current) {
              clickCallbackRef.current({
                x: pt.x,
                y: pt.y,
                z: pt.z,
                pointIndex: pt.pointIndex,
                curveNumber: pt.curveNumber,
                customdata: pt.customdata,
              });
            }
          });
        }

        resizeObserver = new ResizeObserver(() => {
          if (active && el && plotlyInstance?.Plots?.resize) {
            try {
              plotlyInstance.Plots.resize(el);
            } catch {
              // ignore transient zero-width layout states
            }
          }
        });
        resizeObserver.observe(el);
      } catch (err: any) {
        if (active) {
          setRenderError(err?.message || 'Unable to render interactive Plotly figure');
        }
      }
    };

    void renderPlot();

    return () => {
      active = false;
      if (resizeObserver) resizeObserver.disconnect();
      if (el && plotlyInstance?.purge) {
        try {
          plotlyInstance.purge(el);
        } catch {
          // ignore cleanup error
        }
      }
    };
  }, [traceData, rawLayout]);

  return (
    <div
      className={`relative w-full rounded-xl overflow-hidden bg-[#070b15]/80 border border-white/[0.06] ${className}`}
      style={{ minHeight: height }}
    >
      {!ready && !renderError && (
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
          <span className="text-[11px] font-mono uppercase tracking-wider text-slate-500 animate-pulse">
            Initializing Interactive Plot...
          </span>
        </div>
      )}
      {renderError && (
        <div className="absolute inset-0 flex items-center justify-center p-4 text-xs font-mono text-rose-400">
          {renderError}
        </div>
      )}
      <div ref={containerRef} className="w-full" style={{ height }} />
    </div>
  );
};
