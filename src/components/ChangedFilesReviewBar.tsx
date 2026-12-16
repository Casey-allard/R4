import React, { useState } from 'react';
import { CheckCheck, ChevronDown, ChevronUp, FileDiff, RotateCcw } from 'lucide-react';

interface ChangedFilesReviewBarProps {
  readonly modifiedPaths: readonly string[];
  readonly onReviewFile: (path: string) => void;
  readonly onAcceptFile?: (path: string) => void;
  readonly onRevertFile?: (path: string) => void;
  readonly onAcceptAll: () => void;
  readonly onRevertAll: () => void;
}

/**
 * Antigravity-style sticky multi-file review bar shown right above the Agent composer
 * whenever workspace files have pending unaccepted modifications.
 */
export function ChangedFilesReviewBar({
  modifiedPaths,
  onReviewFile,
  onAcceptFile,
  onRevertFile,
  onAcceptAll,
  onRevertAll,
}: ChangedFilesReviewBarProps) {
  const [expanded, setExpanded] = useState(false);

  if (modifiedPaths.length === 0) return null;

  return (
    <div
      data-testid="changed-files-review-bar"
      className="mb-2 overflow-hidden rounded-2xl border border-white/[0.09] bg-[#101521]/92 text-xs shadow-[inset_0_1px_0_rgba(255,255,255,0.06),0_12px_32px_rgba(0,0,0,0.45)] backdrop-blur-2xl"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex min-w-0 items-center gap-2 text-left text-[#DCE4F5] hover:text-white"
        >
          <FileDiff className="h-3.5 w-3.5 shrink-0 text-[#FBBF24]" />
          <span className="font-medium">
            {modifiedPaths.length}{' '}
            {modifiedPaths.length === 1 ? 'file changed' : 'files changed'}
          </span>
          <span className="hidden truncate font-mono text-[10.5px] text-[#7F8A9E] sm:inline">
            {modifiedPaths[0]}
            {modifiedPaths.length > 1 ? ` +${modifiedPaths.length - 1}` : ''}
          </span>
          {expanded ? (
            <ChevronDown className="h-3 w-3 shrink-0 text-[#7A8499]" />
          ) : (
            <ChevronUp className="h-3 w-3 shrink-0 text-[#7A8499]" />
          )}
        </button>

        <div className="flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            onClick={() => onReviewFile(modifiedPaths[0])}
            className="rounded-lg border border-[#38BDF8]/30 bg-[#38BDF8]/12 px-2 py-0.5 text-[11px] font-medium text-[#7DD3FC] transition-colors hover:border-[#38BDF8]/60 hover:text-white cursor-pointer"
          >
            Review Diff
          </button>
          <button
            type="button"
            onClick={onRevertAll}
            title="Revert all modified files to their pre-edit snapshots"
            className="flex items-center gap-1 rounded-lg border border-rose-500/25 bg-rose-500/10 px-2 py-0.5 text-[11px] font-medium text-[#FCA5A5] transition-colors hover:border-rose-400/50 hover:text-white cursor-pointer"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Revert All</span>
          </button>
          <button
            type="button"
            onClick={onAcceptAll}
            title="Accept all pending file changes as the new clean baseline"
            className="flex items-center gap-1 rounded-lg border border-emerald-500/25 bg-emerald-500/12 px-2 py-0.5 text-[11px] font-medium text-[#6EE7B7] transition-colors hover:border-emerald-400/60 hover:text-white cursor-pointer"
          >
            <CheckCheck className="h-3 w-3" />
            <span>Accept All</span>
          </button>
        </div>
      </div>

      {expanded && (
        <div className="max-h-36 divide-y divide-white/[0.05] overflow-y-auto border-t border-white/[0.06] bg-[#0B0E16]/90">
          {modifiedPaths.map((p) => (
            <div
              key={p}
              className="flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left font-mono text-[11px] text-[#C8D0E0] transition-colors hover:bg-white/[0.04]"
            >
              <button
                type="button"
                onClick={() => onReviewFile(p)}
                className="min-w-0 flex-1 truncate text-left hover:text-white cursor-pointer"
              >
                {p}
              </button>
              <div className="flex shrink-0 items-center gap-1 font-sans">
                <button
                  type="button"
                  onClick={() => onReviewFile(p)}
                  className="rounded border border-white/[0.08] bg-white/[0.04] px-1.5 py-0.5 text-[10px] text-[#93C5FD] hover:text-white cursor-pointer"
                >
                  Diff
                </button>
                {onRevertFile && (
                  <button
                    type="button"
                    data-testid={`review-bar-undo-${p}`}
                    onClick={() => onRevertFile(p)}
                    className="rounded border border-rose-500/25 bg-rose-500/10 px-1.5 py-0.5 text-[10px] text-[#FCA5A5] hover:text-white cursor-pointer"
                  >
                    Undo
                  </button>
                )}
                {onAcceptFile && (
                  <button
                    type="button"
                    data-testid={`review-bar-keep-${p}`}
                    onClick={() => onAcceptFile(p)}
                    className="rounded border border-emerald-500/25 bg-emerald-500/12 px-1.5 py-0.5 text-[10px] text-[#6EE7B7] hover:text-white cursor-pointer"
                  >
                    Keep
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
