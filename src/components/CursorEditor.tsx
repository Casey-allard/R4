import { useEffect, useMemo, useState } from 'react';
import { Check, Command, FileCode2, GitCompare, X } from 'lucide-react';
import { ProposedCodeEdit, WorkspaceFile } from '../engine/d11Runtime';

interface CursorEditorProps {
  openFiles: readonly WorkspaceFile[];
  activeFile: WorkspaceFile | null;
  pendingEdit: ProposedCodeEdit | null;
  onSelectTab: (path: string) => void;
  onCloseTab: (path: string) => void;
  onChangeContent: (path: string, newContent: string) => void;
  onAcceptEdit: () => void;
  onRejectEdit: () => void;
  onSubmitInlineEdit: (instruction: string) => void;
}

interface DiffLine {
  type: 'context' | 'added' | 'removed';
  oldLine: number | null;
  newLine: number | null;
  text: string;
}

function computeSimpleDiff(original: string, proposed: string): DiffLine[] {
  const a = original.split('\n');
  const b = proposed.split('\n');
  const out: DiffLine[] = [];

  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      out.push({ type: 'context', oldLine: i + 1, newLine: j + 1, text: a[i] });
      i++;
      j++;
    } else if (j < b.length && (i >= a.length || a[i] !== b[j])) {
      // Check if line a[i] appears shortly ahead in b
      const lookAhead = i < a.length ? b.indexOf(a[i], j) : -1;
      if (lookAhead !== -1 && lookAhead - j <= 10) {
        while (j < lookAhead) {
          out.push({ type: 'added', oldLine: null, newLine: j + 1, text: b[j] });
          j++;
        }
      } else {
        if (i < a.length) {
          out.push({ type: 'removed', oldLine: i + 1, newLine: null, text: a[i] });
          i++;
        }
        if (j < b.length) {
          out.push({ type: 'added', oldLine: null, newLine: j + 1, text: b[j] });
          j++;
        }
      }
    }
  }
  return out;
}

export function CursorEditor({
  openFiles,
  activeFile,
  pendingEdit,
  onSelectTab,
  onCloseTab,
  onChangeContent,
  onAcceptEdit,
  onRejectEdit,
  onSubmitInlineEdit,
}: CursorEditorProps) {
  const [showInlineCmdK, setShowInlineCmdK] = useState(false);
  const [cmdKPrompt, setCmdKPrompt] = useState('');

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setShowInlineCmdK((v) => !v);
      } else if (e.key === 'Escape' && showInlineCmdK) {
        setShowInlineCmdK(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showInlineCmdK]);

  const isDiffActive =
    pendingEdit !== null && activeFile !== null && pendingEdit.filePath === activeFile.path;

  const diffLines = useMemo(() => {
    if (!isDiffActive || !pendingEdit) return [];
    return computeSimpleDiff(pendingEdit.originalContent, pendingEdit.proposedContent);
  }, [isDiffActive, pendingEdit]);

  const lineCount = useMemo(() => {
    if (!activeFile) return 0;
    return activeFile.content.split('\n').length;
  }, [activeFile]);

  const handleCmdKSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = cmdKPrompt.trim();
    if (!trimmed) return;
    onSubmitInlineEdit(trimmed);
    setCmdKPrompt('');
    setShowInlineCmdK(false);
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-[#0F1116]/76">
      {/* Open Tabs Bar */}
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-[#262932] bg-[#14161C]/92">
        <div className="flex h-full min-w-0 items-center overflow-x-auto" role="tablist" aria-label="Open files">
          {openFiles.map((file) => {
            const name = file.path.split('/').pop() ?? file.path;
            const isActive = activeFile?.path === file.path;
            return (
              <div
                key={file.path}
                className={`group flex h-full shrink-0 items-center border-r border-[#262932] ${
                  isActive
                    ? 'bg-[#101218]/95 text-white'
                    : 'bg-[#15171C]/90 text-[#8B92A0] hover:bg-[#191C23] hover:text-[#D2D7E0]'
                }`}
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  onClick={() => onSelectTab(file.path)}
                  className="flex h-full items-center gap-1.5 px-3 font-mono text-xs whitespace-nowrap focus-visible:outline-2 focus-visible:outline-[#4F8BFF]"
                >
                  <FileCode2 className="h-3.5 w-3.5 text-[#5C9CE6]" />
                  <span>{name}</span>
                  {file.modified && <span className="text-[10px] text-[#E5A93B]">M</span>}
                </button>
                <button
                  type="button"
                  onClick={() => onCloseTab(file.path)}
                  aria-label={`Close ${name}`}
                  className="mr-1.5 flex h-5 w-5 items-center justify-center rounded text-[#6D7483] opacity-70 hover:bg-[#262932] hover:text-white group-hover:opacity-100"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            );
          })}
        </div>

        {/* Inline Edit (Cmd+K) Trigger */}
        <div className="flex shrink-0 items-center gap-2 px-2.5">
          <button
            type="button"
            onClick={() => setShowInlineCmdK((v) => !v)}
            className="flex items-center gap-1.5 rounded border border-[#2C313E] bg-[#1A1D25] px-2.5 py-1 text-xs font-medium whitespace-nowrap text-[#C5CBD6] transition-colors hover:border-[#4F8BFF]/60 hover:text-white"
          >
            <Command className="h-3 w-3 text-[#7AA8FF]" />
            <span>Inline Edit</span>
            <span className="font-mono text-[10px] text-[#7A8499]">Ctrl+K</span>
          </button>
        </div>
      </div>

      {/* Inline Cmd+K Prompt Bar (Cursor Style) */}
      {showInlineCmdK && activeFile && (
        <form
          onSubmit={handleCmdKSubmit}
          className="flex items-center gap-2 border-b border-[#34425E] bg-[#161B26]/95 px-4 py-2.5"
        >
          <span className="shrink-0 font-mono text-xs font-medium text-[#7AA8FF]">
            Edit {activeFile.path.split('/').pop()}
          </span>
          <input
            type="text"
            value={cmdKPrompt}
            onChange={(e) => setCmdKPrompt(e.target.value)}
            placeholder="Describe an integer-safe edit (e.g., Add radial winding separation guard)..."
            aria-label="Inline code edit instruction"
            autoFocus
            className="min-w-0 flex-1 rounded border border-[#2D3548] bg-[#111319] px-3 py-1.5 text-xs text-white placeholder-[#7A8499] focus:border-[#4F8BFF] focus:outline-none"
          />
          <button
            type="submit"
            className="shrink-0 rounded bg-[#4F8BFF] px-3 py-1.5 text-xs font-medium whitespace-nowrap text-white hover:bg-[#3B7AF5]"
          >
            Generate Diff
          </button>
          <button
            type="button"
            onClick={() => setShowInlineCmdK(false)}
            aria-label="Close inline edit bar"
            className="flex h-7 w-7 items-center justify-center rounded text-[#8B92A0] hover:bg-[#242A38] hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </form>
      )}

      {/* Diff Review Banner */}
      {isDiffActive && pendingEdit && (
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#2A3A2E] bg-[#131F18]/95 px-4 py-2">
          <div className="flex min-w-0 items-center gap-2 text-xs">
            <GitCompare className="h-4 w-4 shrink-0 text-[#4ADE80]" />
            <span className="font-medium text-[#E6E8EC]">Review Proposed Edit</span>
            <span className="text-[#6D7483]">·</span>
            <span className="font-mono text-[#4ADE80] tabular-nums">+{pendingEdit.addedLines}</span>
            <span className="font-mono text-[#F87171] tabular-nums">-{pendingEdit.removedLines}</span>
            <span className="hidden truncate font-mono text-[11px] text-[#8B92A0] xl:inline">
              {pendingEdit.uorAddress}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={onRejectEdit}
              className="flex items-center gap-1 rounded border border-[#3B2629] bg-[#241619] px-2.5 py-1 text-xs font-medium whitespace-nowrap text-[#FCA5A5] transition-colors hover:bg-[#331D22]"
            >
              <X className="h-3.5 w-3.5" />
              <span>Reject</span>
            </button>
            <button
              type="button"
              onClick={onAcceptEdit}
              className="flex items-center gap-1 rounded bg-[#16A34A] px-3 py-1 text-xs font-medium whitespace-nowrap text-white transition-colors hover:bg-[#15803D]"
            >
              <Check className="h-3.5 w-3.5" />
              <span>Accept Changes</span>
            </button>
          </div>
        </div>
      )}

      {/* Main Editor or Inline Diff Surface */}
      {!activeFile ? (
        <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
          <p className="text-sm font-medium text-[#C5CBD6]">No file selected</p>
          <p className="mt-1 text-xs text-[#7A8499]">
            Choose a file from the Explorer on the left to inspect or edit UOR-R4 mechanisms.
          </p>
        </div>
      ) : isDiffActive ? (
        <div
          data-testid="cursor-diff-view"
          className="flex-1 overflow-auto font-mono text-[13px] leading-6"
        >
          {diffLines.map((line, idx) => (
            <div
              key={idx}
              className={`flex px-3 ${
                line.type === 'added'
                  ? 'bg-[#16A34A]/22 text-[#DCFCE7]'
                  : line.type === 'removed'
                    ? 'bg-[#DC2626]/22 text-[#FECACA]'
                    : 'text-[#C5CBD6]'
              }`}
            >
              <span className="w-10 shrink-0 select-none pr-2 text-right text-[11px] tabular-nums text-[#636B7A]">
                {line.oldLine ?? ''}
              </span>
              <span className="w-10 shrink-0 select-none pr-2 text-right text-[11px] tabular-nums text-[#636B7A]">
                {line.newLine ?? ''}
              </span>
              <span className="w-4 shrink-0 select-none font-semibold">
                {line.type === 'added' ? '+' : line.type === 'removed' ? '-' : ' '}
              </span>
              <pre className="whitespace-pre">{line.text}</pre>
            </div>
          ))}
        </div>
      ) : (
        <div className="relative flex min-h-0 flex-1 overflow-auto">
          {/* Line Numbers Gutter */}
          <div
            aria-hidden="true"
            className="select-none border-r border-[#1F222A] bg-[#111319]/80 px-3 py-3 text-right font-mono text-[12px] leading-6 tabular-nums text-[#5A6272]"
          >
            {Array.from({ length: Math.max(1, lineCount) }, (_, i) => (
              <div key={i}>{i + 1}</div>
            ))}
          </div>

          {/* Code Textarea */}
          <textarea
            value={activeFile.content}
            onChange={(e) => onChangeContent(activeFile.path, e.target.value)}
            spellCheck={false}
            wrap="off"
            aria-label={`Code editor for ${activeFile.path}`}
            className="min-h-full w-full flex-1 resize-none overflow-x-auto whitespace-pre bg-transparent px-4 py-3 font-mono text-[13px] leading-6 text-[#E2E6EE] focus:outline-none"
          />
        </div>
      )}
    </div>
  );
}
