import { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Columns2, Copy, FileCode2, RotateCcw, Terminal, X } from 'lucide-react';
import { WorkspaceFile } from '../engine/d11Runtime';
import { computeSideBySideDiff } from '../engine/chatRuntimeLogic';

interface CursorEditorProps {
  openFiles: readonly WorkspaceFile[];
  activeFile: WorkspaceFile | null;
  previousContent?: string;
  onSelectTab: (path: string) => void;
  onCloseTab: (path: string) => void;
  onChangeContent: (path: string, newContent: string) => void;
  onUndoFileEdit?: (path: string) => void;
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
  showTerminal,
  onToggleTerminal,
}: CursorEditorProps) {
  const [copied, setCopied] = useState(false);
  const [viewMode, setViewMode] = useState<'code' | 'diff'>('code');
  const gutterRef = useRef<HTMLDivElement | null>(null);

  const hasDiff = Boolean(
    activeFile && previousContent !== undefined && previousContent !== activeFile.content
  );

  // Return cleanly to code mode whenever active file has no pending diff
  useEffect(() => {
    if (!hasDiff && viewMode === 'diff') {
      setViewMode('code');
    }
  }, [hasDiff, viewMode, activeFile?.path]);

  const diffResult = useMemo(() => {
    if (!activeFile || !hasDiff || previousContent === undefined) return null;
    return computeSideBySideDiff(previousContent, activeFile.content);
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
      {/* Minimalist Antigravity Open-File Tab Strip */}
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

        <div className="flex shrink-0 items-center gap-2 px-3">
          {activeFile && hasDiff && diffResult && (
            <>
              <button
                type="button"
                data-testid="toggle-diff-view"
                onClick={() => setViewMode((m) => (m === 'diff' ? 'code' : 'diff'))}
                className={`flex items-center gap-1.5 rounded px-2 py-1 text-xs whitespace-nowrap transition-colors ${
                  viewMode === 'diff'
                    ? 'bg-[#18243A] text-[#93B8FF]'
                    : 'text-[#9BA5B8] hover:bg-[#1B1F2B] hover:text-white'
                }`}
              >
                <Columns2 className="h-3.5 w-3.5" />
                <span>{viewMode === 'diff' ? 'Code' : 'Diff'}</span>
                <span className="font-mono text-[10.5px] tabular-nums text-[#4ADE80]">
                  +{diffResult.addedCount}
                </span>
                <span className="font-mono text-[10.5px] tabular-nums text-[#FCA5A5]">
                  -{diffResult.removedCount}
                </span>
              </button>

              {onUndoFileEdit && (
                <button
                  type="button"
                  data-testid="undo-file-edit"
                  onClick={() => {
                    onUndoFileEdit(activeFile.path);
                    setViewMode('code');
                  }}
                  title="Revert this file to its previous snapshot"
                  className="flex items-center gap-1 rounded px-2 py-1 text-xs text-[#F59E0B] whitespace-nowrap transition-colors hover:bg-[#231D12] hover:text-[#FCD34D]"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>Undo</span>
                </button>
              )}
            </>
          )}

          {activeFile && (
            <>
              <span className="hidden font-mono text-[11px] tabular-nums text-[#6B7282] xl:inline">
                {lineCount} lines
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
            className={`flex items-center gap-1.5 rounded px-2 py-1 text-xs whitespace-nowrap transition-colors ${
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

      {/* Main Code or Side-by-Side Diff Surface */}
      {!activeFile ? (
        <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
          <p className="text-sm font-medium text-[#C5CBD6]">No file selected</p>
          <p className="mt-1 text-xs text-[#7A8499]">
            Select any workspace file on the left, or ask the Agent to create or update code.
          </p>
        </div>
      ) : viewMode === 'diff' && diffResult ? (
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
            {Array.from({ length: Math.max(1, lineCount) }, (_, i) => (
              <div key={i}>{i + 1}</div>
            ))}
          </div>

          <textarea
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
