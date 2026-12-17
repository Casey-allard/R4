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
}: ChangedFilesReviewBarProps) {
  const [expanded, setExpanded] = useState(false);

  if (modifiedPaths.length === 0) return null;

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
          <button
            type="button"
            onClick={() => onReviewFile(modifiedPaths[0])}
            className="rounded-md px-2 py-0.5 text-[11px] font-medium text-[#A1A1AA] transition-colors hover:bg-white/[0.07] hover:text-white cursor-pointer"
          >
            Review Diff
          </button>
          <button
            type="button"
            onClick={onRevertAll}
            title="Revert all modified files to their pre-edit snapshots"
            className="flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium text-[#A1A1AA] transition-colors hover:bg-white/[0.07] hover:text-[#F87171] cursor-pointer"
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
