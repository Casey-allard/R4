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
 * Whisper-quiet context usage indicator inside the composer footer.
 * Shows full token & KV-cache details on hover, keeping the bar uncluttered.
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
  const pct = Math.max(1, Math.round(ratio * 100));
  const isWarm = ratio >= 0.72;
  const isHigh = ratio >= 0.88;
  const showCompact = !isGenerating && ratio >= 0.6;

  const tooltip = `Context window: ${pct}% used (~${estimatedTokens.toLocaleString()} / ${safeMax.toLocaleString()} tokens)${
    cachedKvTokens > 0 ? ` · ${cachedKvTokens.toLocaleString()} KV cached` : ''
  }`;

  return (
    <div
      data-testid="composer-context-meter"
      className="hidden shrink-0 items-center gap-1 sm:flex"
      title={tooltip}
      aria-label={tooltip}
    >
      <span
        className={`cursor-default px-1 font-mono text-[10px] tabular-nums ${
          isHigh
            ? 'text-[var(--studio-danger)]'
            : isWarm
              ? 'text-[var(--studio-warning)]'
              : 'text-[var(--studio-text-muted)]'
        }`}
      >
        {pct}%
      </span>

      {showCompact && (
        <button
          type="button"
          data-testid="composer-compact-btn"
          onClick={onCompact}
          aria-label="Compact conversation history"
          title="Compact older turns (/compact)"
          className="flex h-5 w-5 items-center justify-center rounded-md text-[var(--studio-accent-text)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
        >
          <Minimize2 className="h-3 w-3" />
        </button>
      )}
    </div>
  );
}
