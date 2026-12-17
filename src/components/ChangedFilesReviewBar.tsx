import React, { useState } from 'react';
import {
  CheckCheck,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  FileDiff,
  GitPullRequest,
  RotateCcw,
} from 'lucide-react';

interface ChangedFilesReviewBarProps {
  readonly modifiedPaths: readonly string[];
  readonly onReviewFile: (path: string) => void;
  readonly onAcceptFile?: (path: string) => void;
  readonly onRevertFile?: (path: string) => void;
  readonly onAcceptAll: () => void;
  readonly onRevertAll: () => void;
  readonly onOpenPrDrawer?: () => void;
}

/**
 * Slim multi-file review strip shown right above the Agent composer
 * whenever workspace files have pending unaccepted modifications.
 */
export function ChangedFilesReviewBar({
  modifiedPaths,
  onReviewFile,
  onAcceptFile,
  onRevertFile,
  onAcceptAll,
  onRevertAll,
  onOpenPrDrawer,
}: ChangedFilesReviewBarProps) {
  const [expanded, setExpanded] = useState(false);
  const [cursorIdx, setCursorIdx] = useState(0);

  if (modifiedPaths.length === 0) return null;
  const safeIdx = Math.min(cursorIdx, modifiedPaths.length - 1);
  const stepReview = (delta: number) => {
    const nextIdx = (safeIdx + delta + modifiedPaths.length) % modifiedPaths.length;
    setCursorIdx(nextIdx);
    onReviewFile(modifiedPaths[nextIdx]);
  };

  return (
    <div
      data-testid="changed-files-review-bar"
      className="studio-glass-card mb-2 overflow-hidden rounded-xl border border-white/[0.12] text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex min-w-0 items-center gap-2 text-left text-[#E4E4E7] hover:text-white cursor-pointer"
        >
          <FileDiff strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[#F59E0B]" />
          <span className="font-medium">
            {modifiedPaths.length}{' '}
            {modifiedPaths.length === 1 ? 'file changed' : 'files changed'}
          </span>
          <span className="hidden truncate font-mono text-[11px] text-[#71717A] sm:inline">
            {modifiedPaths[0]}
            {modifiedPaths.length > 1 ? ` +${modifiedPaths.length - 1}` : ''}
          </span>
          {expanded ? (
            <ChevronDown className="h-3 w-3 shrink-0 text-[#71717A]" />
          ) : (
            <ChevronUp className="h-3 w-3 shrink-0 text-[#71717A]" />
          )}
        </button>

        <div className="flex shrink-0 items-center gap-1.5">
          {modifiedPaths.length > 1 && (
            <div className="inline-flex items-center rounded-md border border-white/[0.08] bg-white/[0.03]">
              <button
                type="button"
                onClick={() => stepReview(-1)}
                title="Previous modified file (Alt+[)"
                aria-label="Previous changed file"
                className="p-0.5 text-[#A9B8D6] hover:text-white cursor-pointer"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => stepReview(1)}
                title="Next modified file (Alt+])"
                aria-label="Next changed file"
                className="p-0.5 text-[#A9B8D6] hover:text-white cursor-pointer"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
          <button
            type="button"
            onClick={() => onReviewFile(modifiedPaths[safeIdx])}
            className="rounded-md px-2 py-0.5 text-[11px] font-medium text-[#A9B8D6] transition-colors hover:bg-white/[0.07] hover:text-white cursor-pointer"
          >
            Review Diff
          </button>
          <button
            type="button"
            onClick={onRevertAll}
            title="Revert all modified files to their pre-edit snapshots"
            className="flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium text-[#A9B8D6] transition-colors hover:bg-white/[0.07] hover:text-[#F87171] cursor-pointer"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Revert All</span>
          </button>
          <button
            type="button"
            onClick={onAcceptAll}
            title="Accept all pending file changes as the new clean baseline"
            className="flex items-center gap-1 rounded-lg border border-[#34D399]/35 bg-[#34D399]/20 px-2.5 py-0.5 text-[11px] font-medium text-[#ECFDF5] transition-colors hover:bg-[#34D399]/30 cursor-pointer"
          >
            <CheckCheck className="h-3 w-3" />
            <span>Accept All</span>
          </button>
          {onOpenPrDrawer && (
            <button
              type="button"
              data-testid="review-bar-open-pr-btn"
              onClick={onOpenPrDrawer}
              title="Push branch and open Pull Request on GitHub (/pr)"
              className="studio-pr-open flex items-center gap-1 rounded-lg border px-2 py-0.5 text-[11px] font-medium transition-all hover:brightness-110 cursor-pointer"
            >
              <GitPullRequest className="h-3 w-3" />
              <span className="hidden sm:inline">Open PR</span>
            </button>
          )}
        </div>
      </div>

      {expanded && (
        <div className="max-h-36 divide-y divide-white/[0.06] overflow-y-auto border-t border-white/[0.08] bg-[#050A18]/75">
          {modifiedPaths.map((p) => (
            <div
              key={p}
              className="flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left font-mono text-[11px] text-[#D4D4D8] transition-colors hover:bg-white/[0.04]"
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
                  className="rounded px-1.5 py-0.5 text-[11px] text-[#A1A1AA] hover:bg-white/[0.07] hover:text-white cursor-pointer"
                >
                  Diff
                </button>
                {onRevertFile && (
                  <button
                    type="button"
                    data-testid={`review-bar-undo-${p}`}
                    onClick={() => onRevertFile(p)}
                    className="rounded px-1.5 py-0.5 text-[11px] text-[#A1A1AA] hover:bg-white/[0.07] hover:text-[#F87171] cursor-pointer"
                  >
                    Undo
                  </button>
                )}
                {onAcceptFile && (
                  <button
                    type="button"
                    data-testid={`review-bar-keep-${p}`}
                    onClick={() => onAcceptFile(p)}
                    className="rounded px-1.5 py-0.5 text-[11px] font-medium text-[#E4E4E7] hover:bg-white/[0.07] hover:text-[#34D399] cursor-pointer"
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
