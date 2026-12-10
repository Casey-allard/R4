import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  CheckCheck,
  Columns2,
  Copy,
  FileCode2,
  ListChecks,
  RotateCcw,
  Search,
  Terminal,
  X,
} from 'lucide-react';
import { WorkspaceFile } from '../engine/d11Runtime';
import { computeSideBySideDiff } from '../engine/chatRuntimeLogic';
import { computeDiffHunks } from '../engine/diffAndCheckpoints';

interface CursorEditorProps {
  openFiles: readonly WorkspaceFile[];
  activeFile: WorkspaceFile | null;
  previousContent?: string;
  onSelectTab: (path: string) => void;
  onCloseTab: (path: string) => void;
  onChangeContent: (path: string, newContent: string) => void;
  onUndoFileEdit?: (path: string) => void;
  onAcceptHunk?: (path: string, hunkId: string) => void;
  onRejectHunk?: (path: string, hunkId: string) => void;
  onAcceptAllDiff?: (path: string) => void;
  jumpToLine?: { path: string; line: number; nonce: number } | null;
  openDiffSignal?: { path: string; nonce: number } | null;
  onOpenQuickFile?: () => void;
  showTerminal: boolean;
  onToggleTerminal: () => void;
}

export function CursorEditor({
  openFiles,
  activeFile,
  previousContent,
  onSelectTab,
  onCloseTab,
  onChangeContent,
  onUndoFileEdit,
  onAcceptHunk,
  onRejectHunk,
  onAcceptAllDiff,
  jumpToLine,
  openDiffSignal,
  onOpenQuickFile,
  showTerminal,
  onToggleTerminal,
}: CursorEditorProps) {
  const [copied, setCopied] = useState(false);
  const [viewMode, setViewMode] = useState<'code' | 'hunks' | 'split'>('code');
  const [highlightedLine, setHighlightedLine] = useState<number | null>(null);
  const gutterRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const hasDiff = Boolean(
    activeFile && previousContent !== undefined && previousContent !== activeFile.content
  );

  // Honor external request to open Diff mode (e.g. from Explorer Changes tab or Chat "Diff" link)
  useEffect(() => {
    if (openDiffSignal && activeFile && openDiffSignal.path === activeFile.path && hasDiff) {
      setViewMode('hunks');
    }
  }, [openDiffSignal, activeFile, hasDiff]);

  // Return cleanly to code mode whenever active file has no pending diff
  useEffect(() => {
    if (!hasDiff && viewMode !== 'code') {
      setViewMode('code');
    }
  }, [hasDiff, viewMode, activeFile?.path]);

  // Jump & scroll editor to a specific line number (used by Workspace Search & Trace-to-Code jump)
  useEffect(() => {
    if (!jumpToLine || !activeFile || jumpToLine.path !== activeFile.path) return;
    setViewMode('code');
    const targetLine = Math.max(1, jumpToLine.line);
    setHighlightedLine(targetLine);
    requestAnimationFrame(() => {
      const ta = textareaRef.current;
      if (!ta) return;
      const lines = activeFile.content.split('\n');
      let charOffset = 0;
      for (let i = 0; i < Math.min(targetLine - 1, lines.length); i++) {
        charOffset += lines[i].length + 1;
      }
      ta.focus();
      ta.setSelectionRange(charOffset, charOffset + (lines[targetLine - 1]?.length ?? 0));
      const approxScrollTop = Math.max(0, (targetLine - 5) * 24);
      ta.scrollTop = approxScrollTop;
      if (gutterRef.current) gutterRef.current.scrollTop = approxScrollTop;
    });
    const timer = window.setTimeout(() => setHighlightedLine(null), 3500);
    return () => window.clearTimeout(timer);
  }, [jumpToLine, activeFile]);

  const diffResult = useMemo(() => {
    if (!activeFile || !hasDiff || previousContent === undefined) return null;
    return computeSideBySideDiff(previousContent, activeFile.content);
  }, [activeFile, hasDiff, previousContent]);

  const hunkDiff = useMemo(() => {
    if (!activeFile || !hasDiff || previousContent === undefined) return null;
    return computeDiffHunks(previousContent, activeFile.content, 2);
  }, [activeFile, hasDiff, previousContent]);

  const lineCount = useMemo(() => {
    if (!activeFile) return 0;
    return activeFile.content.split('\n').length;
  }, [activeFile]);

  const handleCopyFile = () => {
    if (!activeFile) return;
    navigator.clipboard?.writeText(activeFile.content).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-[#0B0C10]">
      {/* Multi-File Open Tab Strip + Review Controls */}
      <div className="flex h-10 shrink-0 items-center justify-between border-b border-[#1C1F28] bg-[#0F1117]">
        <div
          className="flex h-full min-w-0 items-center overflow-x-auto"
          role="tablist"
          aria-label="Open files"
        >
          {openFiles.map((file) => {
            const name = file.path.split('/').pop() ?? file.path;
            const isActive = activeFile?.path === file.path;
            return (
              <div
                key={file.path}
                className={`group flex h-full shrink-0 items-center border-r border-[#1C1F28] transition-colors ${
                  isActive
                    ? 'bg-[#0B0C10] text-white'
                    : 'bg-[#0F1117] text-[#848B9B] hover:bg-[#141720] hover:text-[#D2D7E0]'
                }`}
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  onClick={() => onSelectTab(file.path)}
                  className="flex h-full items-center gap-2 px-3.5 font-mono text-xs whitespace-nowrap focus-visible:outline-2 focus-visible:outline-[#4F8BFF]"
                >
                  <FileCode2
                    className={`h-3.5 w-3.5 ${
                      file.language === 'rust' ? 'text-[#D9824B]' : 'text-[#6FA3FF]'
                    }`}
                  />
                  <span>{name}</span>
                  {file.modified && (
                    <span className="font-mono text-[10px] text-[#E5A93B]" title="Modified">
                      M
                    </span>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => onCloseTab(file.path)}
                  aria-label={`Close ${name}`}
                  className="mr-1.5 flex h-5 w-5 items-center justify-center rounded text-[#626978] opacity-0 transition-opacity hover:bg-[#1E222E] hover:text-white group-hover:opacity-100 focus-visible:opacity-100"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            );
          })}
        </div>

        <div className="flex shrink-0 items-center gap-1.5 px-3">
          {onOpenQuickFile && (
            <button
              type="button"
              onClick={onOpenQuickFile}
              title="Quick Open File (⌘P)"
              aria-label="Quick open file"
              className="hidden items-center gap-1 rounded px-2 py-1 font-mono text-[11px] text-[#8B92A0] transition-colors hover:bg-[#1B1F2B] hover:text-white md:flex"
            >
              <Search className="h-3 w-3" />
              <span>⌘P</span>
            </button>
          )}

          {activeFile && hasDiff && diffResult && (
            <>
              <button
                type="button"
                data-testid="toggle-diff-view"
                onClick={() =>
                  setViewMode((m) => (m === 'code' ? 'hunks' : m === 'hunks' ? 'split' : 'code'))
                }
                className={`flex items-center gap-1.5 rounded px-2 py-1 text-xs whitespace-nowrap transition-colors cursor-pointer ${
                  viewMode !== 'code'
                    ? 'bg-[#18243A] text-[#93B8FF]'
                    : 'text-[#9BA5B8] hover:bg-[#1B1F2B] hover:text-white'
                }`}
              >
                {viewMode === 'split' ? (
                  <Columns2 className="h-3.5 w-3.5" />
                ) : (
                  <ListChecks className="h-3.5 w-3.5" />
                )}
                <span>
                  {viewMode === 'code'
                    ? `Review Diff (${hunkDiff?.hunks.length ?? 1})`
                    : viewMode === 'hunks'
                      ? 'Split View'
                      : 'Code'}
                </span>
                <span className="font-mono text-[10.5px] tabular-nums text-[#4ADE80]">
                  +{diffResult.addedCount}
                </span>
                <span className="font-mono text-[10.5px] tabular-nums text-[#FCA5A5]">
                  -{diffResult.removedCount}
                </span>
              </button>

              {onAcceptAllDiff && (
                <button
                  type="button"
                  data-testid="accept-all-diff-btn"
                  onClick={() => {
                    onAcceptAllDiff(activeFile.path);
                    setViewMode('code');
                  }}
                  title="Accept all changes as new clean baseline"
                  className="flex items-center gap-1 rounded px-2 py-1 text-xs text-[#4ADE80] whitespace-nowrap transition-colors hover:bg-[#13261C] hover:text-[#86EFAC] cursor-pointer"
                >
                  <CheckCheck className="h-3.5 w-3.5" />
                  <span className="hidden xl:inline">Accept All</span>
                </button>
              )}

              {onUndoFileEdit && (
                <button
                  type="button"
                  data-testid="undo-file-edit"
                  onClick={() => {
                    onUndoFileEdit(activeFile.path);
                    setViewMode('code');
                  }}
                  title="Revert this file to its previous baseline"
                  className="flex items-center gap-1 rounded px-2 py-1 text-xs text-[#F59E0B] whitespace-nowrap transition-colors hover:bg-[#231D12] hover:text-[#FCD34D] cursor-pointer"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>Revert</span>
                </button>
              )}
            </>
          )}

          {activeFile && (
            <>
              <span className="hidden font-mono text-[11px] tabular-nums text-[#6B7282] xl:inline">
                {highlightedLine ? `Ln ${highlightedLine} · ` : ''}
                {lineCount}L
              </span>
              <button
                type="button"
                onClick={handleCopyFile}
                aria-label="Copy active file contents"
                className="flex items-center gap-1.5 rounded px-2 py-1 text-xs text-[#8B92A0] transition-colors hover:bg-[#1B1F2B] hover:text-white whitespace-nowrap"
              >
                {copied ? (
                  <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
            </>
          )}

          <button
            type="button"
            data-testid="toggle-terminal-drawer"
            onClick={onToggleTerminal}
            aria-pressed={showTerminal}
            title="Toggle integrated Linux terminal"
            className={`flex items-center gap-1.5 rounded px-2 py-1 text-xs whitespace-nowrap transition-colors cursor-pointer ${
              showTerminal
                ? 'bg-[#18243A] text-[#93B8FF]'
                : 'text-[#8B92A0] hover:bg-[#1B1F2B] hover:text-white'
            }`}
          >
            <Terminal className="h-3.5 w-3.5" />
            <span>Terminal</span>
          </button>
        </div>
      </div>

      {/* Main Code, Per-Hunk Review, or Side-by-Side Diff Surface */}
      {!activeFile ? (
        <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
          <p className="text-sm font-medium text-[#C5CBD6]">No file selected</p>
          <p className="mt-1 text-xs text-[#7A8499]">
            Select any workspace file on the left, press ⌘P to quick open, or ask the Agent to edit code.
          </p>
        </div>
      ) : viewMode === 'hunks' && hunkDiff && !hunkDiff.identical ? (
        <div
          data-testid="hunk-diff-review-view"
          className="flex min-h-0 flex-1 flex-col overflow-hidden bg-[#0B0C10]"
        >
          <div className="flex shrink-0 items-center justify-between border-b border-[#1A1E29] bg-[#0E1118] px-4 py-2 text-xs">
            <div className="flex items-center gap-2 font-mono text-[11px] text-[#9BA5B8]">
              <span className="font-semibold text-white">{activeFile.path}</span>
              <span>·</span>
              <span>
                {hunkDiff.hunks.length} {hunkDiff.hunks.length === 1 ? 'hunk' : 'hunks'}
              </span>
              <span className="text-[#4ADE80]">+{hunkDiff.totalAdded}</span>
              <span className="text-[#FCA5A5]">-{hunkDiff.totalRemoved}</span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setViewMode('split')}
                className="rounded border border-[#242B3A] bg-[#141822] px-2 py-1 text-[11px] text-[#C5CBD8] hover:border-[#3A4766] hover:text-white"
              >
                Side-by-Side
              </button>
              <button
                type="button"
                onClick={() => setViewMode('code')}
                className="rounded border border-[#242B3A] bg-[#141822] px-2 py-1 text-[11px] text-[#C5CBD8] hover:border-[#3A4766] hover:text-white"
              >
                Edit Code
              </button>
            </div>
          </div>

          <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
            {hunkDiff.hunks.map((hunk) => (
              <div
                key={hunk.id}
                data-testid={`diff-hunk-${hunk.index}`}
                className="overflow-hidden rounded-lg border border-[#222836] bg-[#0D1017]"
              >
                <div className="flex items-center justify-between gap-2 border-b border-[#1C212E] bg-[#121621] px-3 py-1.5 font-mono text-[11px]">
                  <span className="text-[#8E98AC]">
                    @@ -{hunk.oldStart},{hunk.oldCount} +{hunk.newStart},{hunk.newCount} @@ · Hunk #
                    {hunk.index + 1}
                  </span>
                  <div className="flex items-center gap-1.5">
                    {onRejectHunk && (
                      <button
                        type="button"
                        data-testid={`reject-hunk-btn-${hunk.index}`}
                        onClick={() => onRejectHunk(activeFile.path, hunk.id)}
                        className="rounded border border-[#4D2429] bg-[#241316] px-2 py-0.5 text-[11px] font-medium text-[#FCA5A5] transition-colors hover:border-[#F87171] hover:text-white cursor-pointer"
                      >
                        Reject Hunk
                      </button>
                    )}
                    {onAcceptHunk && (
                      <button
                        type="button"
                        data-testid={`accept-hunk-btn-${hunk.index}`}
                        onClick={() => onAcceptHunk(activeFile.path, hunk.id)}
                        className="rounded border border-[#1E4733] bg-[#10291D] px-2 py-0.5 text-[11px] font-medium text-[#4ADE80] transition-colors hover:border-[#4ADE80] hover:text-white cursor-pointer"
                      >
                        Accept Hunk
                      </button>
                    )}
                  </div>
                </div>

                <div className="overflow-x-auto font-mono text-[12px] leading-6">
                  {hunk.lines.map((ln, lIdx) => (
                    <div
                      key={lIdx}
                      className={`flex min-w-0 ${
                        ln.kind === 'added'
                          ? 'bg-[#11261B]/80 text-[#BBF7D0]'
                          : ln.kind === 'removed'
                            ? 'bg-[#2A1418]/80 text-[#FECACA]'
                            : 'text-[#A9B2C3]'
                      }`}
                    >
                      <span className="w-10 shrink-0 select-none pr-2 text-right text-[10.5px] tabular-nums text-[#596173]">
                        {ln.oldLineNum ?? ''}
                      </span>
                      <span className="w-10 shrink-0 select-none border-r border-[#1B202C] pr-2 text-right text-[10.5px] tabular-nums text-[#596173]">
                        {ln.newLineNum ?? ''}
                      </span>
                      <span
                        className={`w-5 shrink-0 select-none text-center ${
                          ln.kind === 'added'
                            ? 'text-[#4ADE80]'
                            : ln.kind === 'removed'
                              ? 'text-[#FCA5A5]'
                              : 'text-[#4B5365]'
                        }`}
                      >
                        {ln.kind === 'added' ? '+' : ln.kind === 'removed' ? '-' : ' '}
                      </span>
                      <pre className="min-w-0 flex-1 whitespace-pre-wrap break-all pr-3">
                        {ln.text}
                      </pre>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : viewMode === 'split' && diffResult ? (
        <div
          data-testid="side-by-side-diff-view"
          className="flex min-h-0 flex-1 flex-col overflow-hidden bg-[#0B0C10]"
        >
          <div className="grid shrink-0 grid-cols-2 border-b border-[#1A1E29] bg-[#0E1118] text-[11px] font-medium text-[#8B92A0]">
            <div className="flex items-center justify-between border-r border-[#1A1E29] px-4 py-1.5">
              <span>Before</span>
              <span className="font-mono text-[#FCA5A5] tabular-nums">
                -{diffResult.removedCount} lines
              </span>
            </div>
            <div className="flex items-center justify-between px-4 py-1.5">
              <span>Current ({activeFile.path})</span>
              <span className="font-mono text-[#4ADE80] tabular-nums">
                +{diffResult.addedCount} lines
              </span>
            </div>
          </div>

          <div className="min-h-0 flex-1 overflow-auto font-mono text-[12.5px] leading-6">
            {diffResult.rows.map((row, idx) => {
              const leftBg =
                row.type === 'removed' || row.type === 'modified'
                  ? 'bg-[#2A1418]/75 text-[#FECACA]'
                  : 'text-[#B5BDCB]';
              const rightBg =
                row.type === 'added' || row.type === 'modified'
                  ? 'bg-[#12261C]/75 text-[#BBF7D0]'
                  : 'text-[#E2E6EE]';
              return (
                <div key={idx} className="grid grid-cols-2 border-b border-[#13161E]/60">
                  <div className={`flex min-w-0 border-r border-[#1A1E29] ${leftBg}`}>
                    <span className="w-10 shrink-0 select-none pr-2.5 text-right text-[11px] tabular-nums text-[#596173]">
                      {row.oldLineNum ?? ''}
                    </span>
                    <span className="w-4 shrink-0 select-none text-center text-[11px] text-[#FCA5A5]">
                      {row.type === 'removed' || row.type === 'modified' ? '-' : ''}
                    </span>
                    <pre className="min-w-0 flex-1 whitespace-pre-wrap break-all pr-3">
                      {row.oldText}
                    </pre>
                  </div>
                  <div className={`flex min-w-0 ${rightBg}`}>
                    <span className="w-10 shrink-0 select-none pr-2.5 text-right text-[11px] tabular-nums text-[#596173]">
                      {row.newLineNum ?? ''}
                    </span>
                    <span className="w-4 shrink-0 select-none text-center text-[11px] text-[#4ADE80]">
                      {row.type === 'added' || row.type === 'modified' ? '+' : ''}
                    </span>
                    <pre className="min-w-0 flex-1 whitespace-pre-wrap break-all pr-3">
                      {row.newText}
                    </pre>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="relative flex min-h-0 flex-1 overflow-hidden">
          <div
            ref={gutterRef}
            aria-hidden="true"
            className="w-12 shrink-0 select-none overflow-hidden border-r border-[#171A22] bg-[#0B0C10] py-4 pr-3 text-right font-mono text-[12px] leading-6 tabular-nums text-[#4E5566]"
          >
            {Array.from({ length: Math.max(1, lineCount) }, (_, i) => {
              const ln = i + 1;
              const isJump = highlightedLine === ln;
              return (
                <div
                  key={i}
                  className={isJump ? 'rounded bg-[#4F8BFF]/25 font-semibold text-[#93B8FF]' : ''}
                >
                  {ln}
                </div>
              );
            })}
          </div>

          <textarea
            ref={textareaRef}
            value={activeFile.content}
            onChange={(e) => onChangeContent(activeFile.path, e.target.value)}
            onScroll={(e) => {
              if (gutterRef.current) {
                gutterRef.current.scrollTop = e.currentTarget.scrollTop;
              }
            }}
            spellCheck={false}
            wrap="off"
            aria-label={`Code editor for ${activeFile.path}`}
            className="h-full w-full flex-1 resize-none overflow-auto whitespace-pre bg-[#0B0C10] px-5 py-4 font-mono text-[13px] leading-6 text-[#E2E6EE] focus:outline-none"
          />
        </div>
      )}
    </div>
  );
}

