import React, { useState } from 'react';
import { Activity, ChevronDown, ChevronRight, Layers, Shield } from 'lucide-react';
import type { ContextTelemetry } from './types';

interface ContextMeterProps {
  telemetry: ContextTelemetry;
  defaultExpanded?: boolean;
}

function formatNumber(n: number): string {
  return Math.round(n).toLocaleString();
}

function capitalize(str: string): string {
  if (!str) return '';
  return str.charAt(0).toUpperCase() + str.slice(1).toLowerCase();
}

export const ContextMeter: React.FC<ContextMeterProps> = ({
  telemetry,
  defaultExpanded = false,
}) => {
  const [expanded, setExpanded] = useState(defaultExpanded);

  const maxTokens = Math.max(1, telemetry.max_tokens);
  const pct = Math.min(100, Math.max(0, Math.round(telemetry.utilization_pct)));

  const segments = [
    {
      key: 'system',
      label: 'System',
      tokens: telemetry.system_tokens,
      barClass: 'bg-zinc-400 dark:bg-zinc-500',
      dotClass: 'bg-zinc-400 dark:bg-zinc-500',
    },
    {
      key: 'evidence',
      label: 'Evidence',
      tokens: telemetry.evidence_tokens,
      barClass: 'bg-amber-500',
      dotClass: 'bg-amber-500',
    },
    {
      key: 'history',
      label: 'History',
      tokens: telemetry.history_tokens,
      barClass: 'bg-sky-500',
      dotClass: 'bg-sky-500',
    },
    {
      key: 'query',
      label: 'Query',
      tokens: telemetry.query_tokens,
      barClass: 'bg-emerald-500',
      dotClass: 'bg-emerald-500',
    },
  ];

  const rotLevel = telemetry.context_rot_risk.toLowerCase();
  const rotBadgeClass =
    rotLevel === 'high'
      ? 'border-rose-500/35 bg-rose-500/10 text-rose-700 dark:text-rose-300'
      : rotLevel === 'medium'
        ? 'border-amber-500/35 bg-amber-500/10 text-amber-700 dark:text-amber-300'
        : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300';

  const prefixLevel = telemetry.prefix_cache_status.toLowerCase();
  const prefixDotClass =
    prefixLevel === 'volatile' || prefixLevel === 'cold' || prefixLevel === 'miss'
      ? 'bg-amber-500'
      : 'bg-sky-500';

  return (
    <div className="mt-2 overflow-hidden rounded-lg border border-stone-200/90 bg-stone-50/75 dark:border-zinc-800/90 dark:bg-zinc-950/65">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="w-full px-2.5 py-2 text-left transition hover:bg-stone-100/70 dark:hover:bg-zinc-900/60"
      >
        {/* Top Row: Token Budget & Compact Status Pills (fits 1 line in 380px right pane) */}
        <div className="flex items-center justify-between gap-1.5 whitespace-nowrap">
          <div className="flex min-w-0 items-center gap-1">
            <Activity className="h-3 w-3 shrink-0 text-stone-400 dark:text-zinc-500" />
            <span className="truncate font-mono text-[10px] font-medium text-stone-700 dark:text-zinc-300">
              {formatNumber(telemetry.total_tokens)}/{formatNumber(maxTokens)}
            </span>
            <span className="font-mono text-[9.5px] text-stone-400 dark:text-zinc-500">
              · {pct}%
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            <span className="inline-flex items-center gap-1 rounded-full border border-stone-200/90 bg-white/80 px-1.5 py-0.5 text-[9.5px] font-medium text-stone-600 dark:border-zinc-800 dark:bg-zinc-900/80 dark:text-zinc-400">
              <span className={`h-1.5 w-1.5 rounded-full ${prefixDotClass}`} />
              Cache: {capitalize(telemetry.prefix_cache_status)}
            </span>

            <span
              className={`inline-flex items-center gap-1 rounded-full border px-1.5 py-0.5 text-[9.5px] font-medium ${rotBadgeClass}`}
            >
              Rot: {capitalize(telemetry.context_rot_risk)}
            </span>

            {expanded ? (
              <ChevronDown className="h-3 w-3 text-stone-400 dark:text-zinc-500" />
            ) : (
              <ChevronRight className="h-3 w-3 text-stone-400 dark:text-zinc-500" />
            )}
          </div>
        </div>

        {/* Stacked Proportional Progress Bar */}
        <div className="mt-1.5 flex h-1.5 w-full overflow-hidden rounded-full bg-stone-200/85 dark:bg-zinc-800/90">
          {segments.map((seg) => {
            if (seg.tokens <= 0) return null;
            const rawWidth = (seg.tokens / maxTokens) * 100;
            const widthPct = Math.max(0.8, Math.min(100, rawWidth));
            return (
              <div
                key={seg.key}
                className={`h-full transition-all duration-300 ${seg.barClass}`}
                style={{ width: `${widthPct}%` }}
                title={`${seg.label}: ${formatNumber(seg.tokens)} tokens`}
              />
            );
          })}
        </div>
      </button>

      {/* Expandable Breakdown Details */}
      {expanded && (
        <div className="border-t border-stone-200/80 px-2.5 py-2 dark:border-zinc-800/80">
          <div className="grid grid-cols-2 gap-1.5">
            {segments.map((seg) => (
              <div
                key={seg.key}
                className="flex items-center justify-between rounded-md border border-stone-200/70 bg-white/80 px-2 py-1 dark:border-zinc-800/80 dark:bg-zinc-900/65"
              >
                <span className="flex items-center gap-1.5 text-[10px] text-stone-600 dark:text-zinc-400">
                  <span className={`h-1.5 w-1.5 rounded-full ${seg.dotClass}`} />
                  {seg.label}
                </span>
                <span className="font-mono text-[10px] font-semibold text-stone-800 dark:text-zinc-200">
                  {formatNumber(seg.tokens)}
                </span>
              </div>
            ))}
          </div>

          {(telemetry.retained_chunks !== undefined ||
            telemetry.evicted_chunks !== undefined ||
            telemetry.notes) && (
            <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[10px] text-stone-500 dark:text-zinc-500">
              <div className="flex items-center gap-2.5">
                {telemetry.retained_chunks !== undefined && (
                  <span className="inline-flex items-center gap-1 font-mono">
                    <Layers className="h-2.5 w-2.5 text-amber-500" />
                    {telemetry.retained_chunks} chunks packed
                  </span>
                )}
                {telemetry.evicted_chunks !== undefined && telemetry.evicted_chunks > 0 && (
                  <span className="inline-flex items-center gap-1 font-mono text-amber-600 dark:text-amber-400">
                    <Shield className="h-2.5 w-2.5" />
                    {telemetry.evicted_chunks} evicted for budget
                  </span>
                )}
              </div>
              {telemetry.notes && <span className="truncate">{telemetry.notes}</span>}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
