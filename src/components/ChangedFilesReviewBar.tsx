import React, { useState } from 'react';
import { CheckCheck, ChevronDown, ChevronUp, FileDiff, RotateCcw } from 'lucide-react';

interface ChangedFilesReviewBarProps {
  readonly modifiedPaths: readonly string[];
  readonly onReviewFile: (path: string) => void;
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
  onAcceptAll,
  onRevertAll,
}: ChangedFilesReviewBarProps) {
  const [expanded, setExpanded] = useState(false);

  if (modifiedPaths.length === 0) return null;

  return (
    <div
      data-testid="changed-files-review-bar"
      className="mb-2 overflow-hidden rounded-xl border border-[#2A3347] bg-[#10141F]/95 text-xs shadow-lg backdrop-blur-md"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex min-w-0 items-center gap-2 text-left text-[#DCE4F5] hover:text-white"
        >
          <FileDiff className="h-3.5 w-3.5 shrink-0 text-[#F59E0B]" />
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
            className="rounded border border-[#2C374F] bg-[#151D2E] px-2 py-0.5 text-[11px] font-medium text-[#93B8FF] transition-colors hover:border-[#4F8BFF] hover:text-white"
          >
            Review Diff
          </button>
          <button
            type="button"
            onClick={onRevertAll}
            title="Revert all modified files to their pre-edit snapshots"
            className="flex items-center gap-1 rounded border border-[#3B262B] bg-[#1E1417] px-2 py-0.5 text-[11px] font-medium text-[#FCA5A5] transition-colors hover:border-[#7F3640] hover:text-white"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Revert All</span>
          </button>
          <button
            type="button"
            onClick={onAcceptAll}
            title="Accept all pending file changes as the new clean baseline"
            className="flex items-center gap-1 rounded border border-[#224A37] bg-[#11261D] px-2 py-0.5 text-[11px] font-medium text-[#6EE7B7] transition-colors hover:border-[#34D399] hover:text-white"
          >
            <CheckCheck className="h-3 w-3" />
            <span>Accept All</span>
          </button>
        </div>
      </div>

      {expanded && (
        <div className="max-h-36 divide-y divide-[#1A2030] overflow-y-auto border-t border-[#1D2333] bg-[#0B0E16]">
          {modifiedPaths.map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => onReviewFile(p)}
              className="flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left font-mono text-[11px] text-[#C8D0E0] transition-colors hover:bg-[#141A29] hover:text-white"
            >
              <span className="truncate">{p}</span>
              <span className="shrink-0 text-[10px] text-[#F59E0B]">Diff</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
