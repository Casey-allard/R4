import React from 'react';
import { Minimize2 } from 'lucide-react';

interface ComposerContextMeterProps {
  readonly estimatedTokens: number;
  readonly maxContextTokens: number;
  readonly cachedKvTokens?: number;
  readonly messageCount: number;
  readonly isGenerating: boolean;
  readonly onCompact: () => void;
}

/**
 * Compact Antigravity-style context window & KV-cache usage indicator inside the composer footer.
 * Surfaces one-click history compaction once a conversation grows past a few turns.
 */
export function ComposerContextMeter({
  estimatedTokens,
  maxContextTokens,
  cachedKvTokens = 0,
  messageCount,
  isGenerating,
  onCompact,
}: ComposerContextMeterProps) {
  if (messageCount === 0 && cachedKvTokens === 0) return null;

  const safeMax = Math.max(1024, maxContextTokens);
  const ratio = Math.min(1, estimatedTokens / safeMax);
  const pct = Math.round(ratio * 100);
  const isWarm = ratio >= 0.72;
  const isHigh = ratio >= 0.88;
  const showCompact = !isGenerating && (messageCount >= 4 || ratio >= 0.55);

  const fmtTok = (n: number): string => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`);

  return (
    <div
      data-testid="composer-context-meter"
      className="hidden shrink-0 items-center gap-1.5 sm:flex"
      title={`Estimated context: ~${estimatedTokens.toLocaleString()} / ${safeMax.toLocaleString()} tokens${
        cachedKvTokens > 0 ? ` · ${cachedKvTokens.toLocaleString()} KV tokens cached` : ''
      }`}
    >
      <div className="flex items-center gap-1.5 rounded border border-[#1E2432] bg-[#0D1018] px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-[#838D9F]">
        <span className="relative h-1.5 w-8 overflow-hidden rounded-full bg-[#1C2230]">
          <span
            className={`block h-full transition-all ${
              isHigh ? 'bg-rose-400' : isWarm ? 'bg-amber-400' : 'bg-[#4F8BFF]'
            }`}
            style={{ width: `${Math.max(4, pct)}%` }}
          />
        </span>
        <span className={isHigh ? 'text-rose-300' : isWarm ? 'text-amber-300' : ''}>
          {fmtTok(estimatedTokens)}/{fmtTok(safeMax)}
        </span>
        {cachedKvTokens > 0 && (
          <span className="text-[#4ADE80]">· {fmtTok(cachedKvTokens)} KV</span>
        )}
      </div>

      {showCompact && (
        <button
          type="button"
          data-testid="composer-compact-btn"
          onClick={onCompact}
          title="Compact older conversation turns into a crisp summary (/compact)"
          className="flex items-center gap-1 rounded border border-[#232A3A] bg-[#131722] px-1.5 py-0.5 text-[10px] font-medium text-[#93B8FF] transition-colors hover:border-[#4F8BFF] hover:text-white"
        >
          <Minimize2 className="h-2.5 w-2.5" />
          <span>Compact</span>
        </button>
      )}
    </div>
  );
}
