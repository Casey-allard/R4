import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  CheckCheck,
  ChevronDown,
  ChevronUp,
  Columns2,
  Copy,
  FileCode2,
  ListChecks,
  Play,
  RotateCcw,
  Search,
  Sparkles,
  WrapText,
  X,
} from 'lucide-react';
import { WorkspaceFile } from '../engine/d11Runtime';
import { computeSideBySideDiff } from '../engine/chatRuntimeLogic';
import { computeDiffHunks } from '../engine/diffAndCheckpoints';
import {
  resolveSyntaxLanguage,
  SYNTAX_TOKEN_CLASS,
  tokenizeCodeLine,
} from '../engine/syntaxHighlight';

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
  onRunActiveFile?: (path: string) => void;
  onNotifySave?: (path: string) => void;
  onAskAboutSelection?: (payload: {
    path: string;
    startLine: number;
    endLine: number;
    selectedText: string;
    instruction: string;
    mode: 'agent' | 'plan' | 'ask';
  }) => void;
  showTerminal?: boolean;
  onToggleTerminal?: () => void;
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
  onRunActiveFile,
  onNotifySave,
  onAskAboutSelection,
}: CursorEditorProps) {
  const [copied, setCopied] = useState(false);
  const [viewMode, setViewMode] = useState<'code' | 'hunks' | 'split'>('code');
  const [highlightedLine, setHighlightedLine] = useState<number | null>(null);
  const [cursorPos, setCursorPos] = useState<{ line: number; col: number }>({ line: 1, col: 1 });
  const [wrapLines, setWrapLines] = useState(false);
  const [findOpen, setFindOpen] = useState(false);
  const [findQuery, setFindQuery] = useState('');
  const [findMatchIdx, setFindMatchIdx] = useState(0);
  const findInputRef = useRef<HTMLInputElement | null>(null);
  const [selectionRange, setSelectionRange] = useState<{
    startLine: number;
    endLine: number;
    selectedText: string;
  } | null>(null);
  const [inlineAskOpen, setInlineAskOpen] = useState(false);
  const [inlineAskDraft, setInlineAskDraft] = useState('');
  const inlineAskInputRef = useRef<HTMLInputElement | null>(null);
  const gutterRef = useRef<HTMLDivElement | null>(null);
  const highlightRef = useRef<HTMLPreElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const captureTextareaSelection = (ta?: HTMLTextAreaElement | null) => {
    const el = ta ?? textareaRef.current;
    if (!el || !activeFile) {
      setSelectionRange(null);
      return;
    }
    const content = activeFile.content;
    const s = Math.max(0, Math.min(el.selectionStart ?? 0, content.length));
    const e = Math.max(s, Math.min(el.selectionEnd ?? s, content.length));
    const before = content.slice(0, s);
    const startLine = before.split('\n').length;
    const lastNl = before.lastIndexOf('\n');
    const col = s - lastNl;
    setCursorPos({ line: startLine, col });
    const endLine = Math.max(startLine, content.slice(0, e).split('\n').length);
    let selectedText = '';
    if (e > s) {
      selectedText = content.slice(s, e);
    } else {
      const allLines = content.split('\n');
      selectedText = allLines[startLine - 1] ?? '';
    }
    setSelectionRange({ startLine, endLine, selectedText });
  };

  const openInlineAsk = () => {
    if (!activeFile || !onAskAboutSelection) return;
    captureTextareaSelection();
    setInlineAskOpen(true);
    window.requestAnimationFrame(() => inlineAskInputRef.current?.focus());
  };

  const submitInlineAsk = (mode: 'agent' | 'plan' | 'ask') => {
    if (!activeFile || !onAskAboutSelection) return;
    const instruction = inlineAskDraft.trim();
    if (!instruction) return;
    const range = selectionRange ?? {
      startLine: 1,
      endLine: Math.min(20, lineCount || 1),
      selectedText: activeFile.content.split('\n').slice(0, 20).join('\n'),
    };
    onAskAboutSelection({
      path: activeFile.path,
      startLine: range.startLine,
      endLine: range.endLine,
      selectedText: range.selectedText,
      instruction,
      mode,
    });
    setInlineAskDraft('');
    setInlineAskOpen(false);
  };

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
      if (highlightRef.current) {
        highlightRef.current.scrollTop = approxScrollTop;
        highlightRef.current.scrollLeft = ta.scrollLeft;
      }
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

  const codeLines = useMemo(() => {
    if (!activeFile) return [] as string[];
    return activeFile.content.split('\n');
  }, [activeFile]);

  const lineCount = codeLines.length;

  const isRunnableFile = Boolean(
    activeFile && /\.(py|js|mjs|sh|c)$/i.test(activeFile.path) && onRunActiveFile
  );

  const findMatches = useMemo(() => {
    if (!activeFile || !findOpen || !findQuery) return [] as Array<{ index: number; line: number }>;
    const hay = activeFile.content.toLowerCase();
    const needle = findQuery.toLowerCase();
    const hits: Array<{ index: number; line: number }> = [];
    let pos = 0;
    while (hits.length < 500) {
      const found = hay.indexOf(needle, pos);
      if (found === -1) break;
      const line = activeFile.content.slice(0, found).split('\n').length;
      hits.push({ index: found, line });
      pos = found + Math.max(1, needle.length);
    }
    return hits;
  }, [activeFile, findOpen, findQuery]);

  const jumpToFindMatch = (idx: number) => {
    if (!activeFile || findMatches.length === 0) return;
    const wrapped = ((idx % findMatches.length) + findMatches.length) % findMatches.length;
    setFindMatchIdx(wrapped);
    const hit = findMatches[wrapped];
    setHighlightedLine(hit.line);
    const ta = textareaRef.current;
    if (ta) {
      ta.focus();
      ta.setSelectionRange(hit.index, hit.index + findQuery.length);
      const approxScrollTop = Math.max(0, (hit.line - 5) * 24);
      ta.scrollTop = approxScrollTop;
      if (gutterRef.current) gutterRef.current.scrollTop = approxScrollTop;
      if (highlightRef.current) {
        highlightRef.current.scrollTop = approxScrollTop;
        highlightRef.current.scrollLeft = ta.scrollLeft;
      }
    }
  };

  const openFindBar = () => {
    setFindOpen(true);
    window.requestAnimationFrame(() => {
      findInputRef.current?.focus();
      findInputRef.current?.select();
    });
  };

  const highlightedTokenLines = useMemo(() => {
    if (!activeFile) return [];
    const lang = resolveSyntaxLanguage(activeFile.path, activeFile.language);
    return codeLines.map((line) => tokenizeCodeLine(line, lang));
  }, [activeFile, codeLines]);

  const handleCopyFile = () => {
    if (!activeFile) return;
    navigator.clipboard?.writeText(activeFile.content).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  const handleEditorKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (!activeFile) return;
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
      e.preventDefault();
      onNotifySave?.(activeFile.path);
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'i' && onAskAboutSelection) {
      e.preventDefault();
      openInlineAsk();
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'f') {
      e.preventDefault();
      setViewMode('code');
      openFindBar();
      return;
    }

    if (e.key === 'Tab') {
      e.preventDefault();
      const ta = e.currentTarget;
      const value = activeFile.content;
      const start = ta.selectionStart;
      const end = ta.selectionEnd;

      if (!e.shiftKey && start === end) {
        const next = `${value.slice(0, start)}  ${value.slice(end)}`;
        onChangeContent(activeFile.path, next);
        requestAnimationFrame(() => {
          ta.setSelectionRange(start + 2, start + 2);
        });
        return;
      }

      const lineStart = value.lastIndexOf('\n', start - 1) + 1;
      const block = value.slice(lineStart, end);
      const lines = block.split('\n');

      if (e.shiftKey) {
        let removedFirst = 0;
        let removedTotal = 0;
        const outdented = lines.map((ln, idx) => {
          if (ln.startsWith('  ')) {
            if (idx === 0) removedFirst = 2;
            removedTotal += 2;
            return ln.slice(2);
          }
          if (ln.startsWith('\t') || ln.startsWith(' ')) {
            if (idx === 0) removedFirst = 1;
            removedTotal += 1;
            return ln.slice(1);
          }
          return ln;
        });
        const next = `${value.slice(0, lineStart)}${outdented.join('\n')}${value.slice(end)}`;
        onChangeContent(activeFile.path, next);
        requestAnimationFrame(() => {
          ta.setSelectionRange(Math.max(lineStart, start - removedFirst), Math.max(lineStart, end - removedTotal));
        });
      } else {
        const indented = lines.map((ln) => `  ${ln}`);
        const next = `${value.slice(0, lineStart)}${indented.join('\n')}${value.slice(end)}`;
        onChangeContent(activeFile.path, next);
        requestAnimationFrame(() => {
          ta.setSelectionRange(start + 2, end + lines.length * 2);
        });
      }
    }
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-[#090B0F]">
      {/* Multi-File Open Tab Strip + Review Controls */}
      <div className="flex h-10 shrink-0 items-center justify-between border-b border-white/[0.06] bg-[#0B0E15]/85 backdrop-blur-xl">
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
                className={`group relative flex h-full shrink-0 items-center border-r border-white/[0.05] transition-colors ${
                  isActive
                    ? 'bg-[#090B0F] text-white'
                    : 'bg-transparent text-[#808A9E] hover:bg-white/[0.04] hover:text-[#DCE3F2]'
                }`}
              >
                {isActive && (
                  <span className="pointer-events-none absolute inset-x-0 top-0 h-[1.5px] bg-[#38BDF8]/80" />
                )}
                <button
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  onClick={() => onSelectTab(file.path)}
                  className="flex h-full items-center gap-2 px-3.5 font-mono text-xs whitespace-nowrap"
                >
                  <FileCode2
                    className={`h-3.5 w-3.5 ${
                      file.language === 'rust' ? 'text-[#F59E0B]' : 'text-[#38BDF8]'
                    }`}
                  />
                  <span>{name}</span>
                  {file.modified && (
                    <span className="font-mono text-[10px] text-[#FBBF24]" title="Modified">
                      M
                    </span>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => onCloseTab(file.path)}
                  aria-label={`Close ${name}`}
                  className="mr-1.5 flex h-5 w-5 items-center justify-center rounded-md text-[#626978] opacity-0 transition-all hover:bg-white/[0.08] hover:text-white group-hover:opacity-100 focus-visible:opacity-100"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            );
          })}
        </div>

        <div className="flex shrink-0 items-center gap-1.5 px-3">
          {isRunnableFile && activeFile && (
            <button
              type="button"
              data-testid="editor-run-file-btn"
              onClick={() => onRunActiveFile?.(activeFile.path)}
              title={`Run ${activeFile.path.split('/').pop()} in Linux Terminal`}
              className="flex items-center gap-1 rounded-lg border border-[#34D399]/30 bg-[#34D399]/12 px-2 py-1 text-[11px] font-medium text-[#6EE7B7] whitespace-nowrap transition-colors hover:bg-[#34D399]/22 hover:text-white cursor-pointer"
            >
              <Play className="h-3 w-3" />
              <span>Run</span>
            </button>
          )}
          {activeFile && onAskAboutSelection && (
            <button
              type="button"
              data-testid="editor-cmd-i-btn"
              onClick={openInlineAsk}
              title="Inline Edit / Ask on Selection (⌘I)"
              className={`flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium whitespace-nowrap transition-colors ${
                inlineAskOpen
                  ? 'border-[#38BDF8]/40 bg-[#38BDF8]/15 text-[#7DD3FC]'
                  : 'border-white/[0.08] bg-white/[0.04] text-[#C8D1E3] hover:border-[#38BDF8]/40 hover:text-white'
              }`}
            >
              <Sparkles className="h-3 w-3 text-[#38BDF8]" />
              <span>
                ⌘I{selectionRange && selectionRange.endLine > selectionRange.startLine
                  ? ` L${selectionRange.startLine}-${selectionRange.endLine}`
                  : ''}
              </span>
            </button>
          )}
          {activeFile && (
            <button
              type="button"
              data-testid="editor-find-btn"
              onClick={() => (findOpen ? setFindOpen(false) : openFindBar())}
              title="Find in file (⌘F)"
              aria-label="Find in file"
              className={`flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] whitespace-nowrap transition-colors ${
                findOpen
                  ? 'bg-[#38BDF8]/15 text-[#7DD3FC]'
                  : 'text-[#8B92A0] hover:bg-white/[0.07] hover:text-white'
              }`}
            >
              <Search className="h-3 w-3" />
              <span className="hidden xl:inline">Find</span>
            </button>
          )}
          {onOpenQuickFile && (
            <button
              type="button"
              onClick={onOpenQuickFile}
              title="Quick Open File (⌘P)"
              aria-label="Quick open file"
              className="hidden items-center gap-1 rounded-lg px-2 py-1 font-mono text-[11px] text-[#8B92A0] transition-colors hover:bg-white/[0.07] hover:text-white md:flex"
            >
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
                className={`flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs whitespace-nowrap transition-colors cursor-pointer ${
                  viewMode !== 'code'
                    ? 'bg-[#38BDF8]/15 text-[#93C5FD]'
                    : 'text-[#9BA5B8] hover:bg-white/[0.07] hover:text-white'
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
                <span className="font-mono text-[10.5px] tabular-nums text-[#34D399]">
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
                  className="flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-[#34D399] whitespace-nowrap transition-colors hover:bg-[#34D399]/15 hover:text-[#A7F3D0] cursor-pointer"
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
                  className="flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-[#FBBF24] whitespace-nowrap transition-colors hover:bg-[#FBBF24]/15 hover:text-[#FDE68A] cursor-pointer"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>Revert</span>
                </button>
              )}
            </>
          )}

          {activeFile && (
            <button
              type="button"
              onClick={handleCopyFile}
              aria-label="Copy active file contents"
              className="flex items-center gap-1.5 rounded-lg px-2 py-1 text-xs text-[#8B92A0] transition-colors hover:bg-white/[0.07] hover:text-white whitespace-nowrap"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-[#34D399]" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
          )}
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
          className="flex min-h-0 flex-1 flex-col overflow-hidden bg-[#090B0F]"
        >
          <div className="flex shrink-0 items-center justify-between border-b border-white/[0.06] bg-[#0B0E15]/85 px-4 py-2 text-xs backdrop-blur-xl">
            <div className="flex items-center gap-2 font-mono text-[11px] text-[#9BA5B8]">
              <span className="font-semibold text-white">{activeFile.path}</span>
              <span>·</span>
              <span>
                {hunkDiff.hunks.length} {hunkDiff.hunks.length === 1 ? 'hunk' : 'hunks'}
              </span>
              <span className="text-[#34D399]">+{hunkDiff.totalAdded}</span>
              <span className="text-[#FCA5A5]">-{hunkDiff.totalRemoved}</span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setViewMode('split')}
                className="rounded-lg border border-white/[0.08] bg-white/[0.04] px-2.5 py-1 text-[11px] text-[#C5CBD8] transition-colors hover:border-white/[0.16] hover:bg-white/[0.08] hover:text-white"
              >
                Side-by-Side
              </button>
              <button
                type="button"
                onClick={() => setViewMode('code')}
                className="rounded-lg border border-white/[0.08] bg-white/[0.04] px-2.5 py-1 text-[11px] text-[#C5CBD8] transition-colors hover:border-white/[0.16] hover:bg-white/[0.08] hover:text-white"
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
                className="overflow-hidden rounded-2xl border border-white/[0.07] bg-white/[0.02]"
              >
                <div className="flex items-center justify-between gap-2 border-b border-white/[0.06] bg-white/[0.03] px-3.5 py-2 font-mono text-[11px]">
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
                        className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-0.5 text-[11px] font-medium text-[#FCA5A5] transition-colors hover:border-rose-400/60 hover:bg-rose-500/20 hover:text-white cursor-pointer"
                      >
                        Reject Hunk
                      </button>
                    )}
                    {onAcceptHunk && (
                      <button
                        type="button"
                        data-testid={`accept-hunk-btn-${hunk.index}`}
                        onClick={() => onAcceptHunk(activeFile.path, hunk.id)}
                        className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-[#34D399] transition-colors hover:border-emerald-400/60 hover:bg-emerald-500/20 hover:text-white cursor-pointer"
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
                          ? 'bg-emerald-500/[0.09] text-[#BBF7D0]'
                          : ln.kind === 'removed'
                            ? 'bg-rose-500/[0.11] text-[#FECACA]'
                            : 'text-[#A9B2C3]'
                      }`}
                    >
                      <span className="w-10 shrink-0 select-none pr-2 text-right text-[10.5px] tabular-nums text-[#596173]">
                        {ln.oldLineNum ?? ''}
                      </span>
                      <span className="w-10 shrink-0 select-none border-r border-white/[0.05] pr-2 text-right text-[10.5px] tabular-nums text-[#596173]">
                        {ln.newLineNum ?? ''}
                      </span>
                      <span
                        className={`w-5 shrink-0 select-none text-center ${
                          ln.kind === 'added'
                            ? 'text-[#34D399]'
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
          className="flex min-h-0 flex-1 flex-col overflow-hidden bg-[#090B0F]"
        >
          <div className="grid shrink-0 grid-cols-2 border-b border-white/[0.06] bg-[#0B0E15]/85 text-[11px] font-medium text-[#8B92A0]">
            <div className="flex items-center justify-between border-r border-white/[0.06] px-4 py-1.5">
              <span>Before</span>
              <span className="font-mono text-[#FCA5A5] tabular-nums">
                -{diffResult.removedCount} lines
              </span>
            </div>
            <div className="flex items-center justify-between px-4 py-1.5">
              <span>Current ({activeFile.path})</span>
              <span className="font-mono text-[#34D399] tabular-nums">
                +{diffResult.addedCount} lines
              </span>
            </div>
          </div>

          <div className="min-h-0 flex-1 overflow-auto font-mono text-[12.5px] leading-6">
            {diffResult.rows.map((row, idx) => {
              const leftBg =
                row.type === 'removed' || row.type === 'modified'
                  ? 'bg-rose-500/[0.11] text-[#FECACA]'
                  : 'text-[#B5BDCB]';
              const rightBg =
                row.type === 'added' || row.type === 'modified'
                  ? 'bg-emerald-500/[0.09] text-[#BBF7D0]'
                  : 'text-[#E2E6EE]';
              return (
                <div key={idx} className="grid grid-cols-2 border-b border-white/[0.03]">
                  <div className={`flex min-w-0 border-r border-white/[0.06] ${leftBg}`}>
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
                    <span className="w-4 shrink-0 select-none text-center text-[11px] text-[#34D399]">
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
        <div className="relative flex min-h-0 flex-1 overflow-hidden bg-[#090B0F]">
          {findOpen && activeFile && (
            <div
              data-testid="editor-find-bar"
              className="absolute top-2.5 right-4 z-30 flex items-center gap-1.5 rounded-xl border border-white/[0.12] bg-[#0B0F1A]/95 px-2.5 py-1.5 shadow-[0_14px_40px_rgba(0,0,0,0.65)] backdrop-blur-2xl"
            >
              <Search className="h-3.5 w-3.5 shrink-0 text-[#7A8499]" />
              <input
                ref={findInputRef}
                type="text"
                value={findQuery}
                onChange={(e) => {
                  setFindQuery(e.target.value);
                  setFindMatchIdx(0);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') {
                    e.preventDefault();
                    setFindOpen(false);
                    setHighlightedLine(null);
                  } else if (e.key === 'Enter') {
                    e.preventDefault();
                    jumpToFindMatch(findMatchIdx + (e.shiftKey ? -1 : 1));
                  }
                }}
                placeholder="Find in file…"
                aria-label="Find in file"
                className="w-40 bg-transparent text-xs text-white placeholder-[#5C667A] focus:outline-none sm:w-48"
              />
              <span className="font-mono text-[10.5px] tabular-nums text-[#7A8499]">
                {findQuery
                  ? findMatches.length > 0
                    ? `${(findMatchIdx % findMatches.length) + 1}/${findMatches.length}`
                    : '0/0'
                  : '—'}
              </span>
              <button
                type="button"
                disabled={findMatches.length === 0}
                onClick={() => jumpToFindMatch(findMatchIdx - 1)}
                aria-label="Previous match"
                className="rounded p-1 text-[#8D96AA] hover:bg-white/[0.08] hover:text-white disabled:opacity-35"
              >
                <ChevronUp className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                disabled={findMatches.length === 0}
                onClick={() => jumpToFindMatch(findMatchIdx + 1)}
                aria-label="Next match"
                className="rounded p-1 text-[#8D96AA] hover:bg-white/[0.08] hover:text-white disabled:opacity-35"
              >
                <ChevronDown className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => {
                  setFindOpen(false);
                  setHighlightedLine(null);
                }}
                aria-label="Close find"
                className="rounded p-1 text-[#8D96AA] hover:bg-white/[0.08] hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
          {inlineAskOpen && activeFile && onAskAboutSelection && (
            <div
              data-testid="editor-inline-ask-bar"
              className="absolute top-3 left-1/2 z-30 w-[min(560px,92%)] -translate-x-1/2 rounded-2xl border border-[#38BDF8]/30 bg-[#0B0F1A]/95 p-2.5 shadow-[0_18px_50px_rgba(0,0,0,0.68)] backdrop-blur-2xl"
            >
              <div className="mb-1.5 flex items-center justify-between gap-2 px-1 text-[11px]">
                <span className="flex items-center gap-1.5 font-mono text-[#7DD3FC]">
                  <Sparkles className="h-3 w-3" />
                  <span>
                    {activeFile.path.split('/').pop()}:L{selectionRange?.startLine ?? 1}
                    {selectionRange && selectionRange.endLine > selectionRange.startLine
                      ? `-L${selectionRange.endLine}`
                      : ''}
                  </span>
                </span>
                <button
                  type="button"
                  onClick={() => setInlineAskOpen(false)}
                  aria-label="Dismiss inline prompt"
                  className="rounded p-0.5 text-[#7C869B] hover:bg-white/[0.08] hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  submitInlineAsk('agent');
                }}
                className="flex flex-wrap items-center gap-1.5"
              >
                <input
                  ref={inlineAskInputRef}
                  type="text"
                  value={inlineAskDraft}
                  onChange={(e) => setInlineAskDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Escape') {
                      e.preventDefault();
                      setInlineAskOpen(false);
                    }
                  }}
                  placeholder="Describe an edit, refactor, or question for this selection…"
                  className="min-w-[200px] flex-1 rounded-xl border border-white/[0.1] bg-[#07090F] px-3 py-1.5 text-xs text-white placeholder-[#6D778B] focus:border-[#38BDF8]/60 focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={!inlineAskDraft.trim()}
                  className="rounded-lg bg-[#4F8BFF] px-2.5 py-1.5 text-[11px] font-medium text-white hover:bg-[#3B7AF5] disabled:opacity-40"
                >
                  Edit
                </button>
                <button
                  type="button"
                  disabled={!inlineAskDraft.trim()}
                  onClick={() => submitInlineAsk('plan')}
                  className="rounded-lg border border-[#34D399]/30 bg-[#34D399]/12 px-2.5 py-1.5 text-[11px] font-medium text-[#6EE7B7] hover:bg-[#34D399]/22 disabled:opacity-40"
                >
                  Plan
                </button>
                <button
                  type="button"
                  disabled={!inlineAskDraft.trim()}
                  onClick={() => submitInlineAsk('ask')}
                  className="rounded-lg border border-white/[0.1] bg-white/[0.05] px-2.5 py-1.5 text-[11px] font-medium text-[#D6DCE9] hover:bg-white/[0.1] disabled:opacity-40"
                >
                  Ask
                </button>
              </form>
            </div>
          )}
          <div
            ref={gutterRef}
            aria-hidden="true"
            className="w-12 shrink-0 select-none overflow-hidden border-r border-white/[0.06] bg-[#090B0F] py-4 pr-3 text-right font-mono text-[12px] leading-6 tabular-nums text-[#4E586C]"
          >
            {Array.from({ length: Math.max(1, lineCount) }, (_, i) => {
              const ln = i + 1;
              const isJump = highlightedLine === ln;
              return (
                <div
                  key={i}
                  className={isJump ? 'rounded bg-[#38BDF8]/25 font-semibold text-[#93C5FD]' : ''}
                >
                  {ln}
                </div>
              );
            })}
          </div>

          <div className="relative min-h-0 flex-1 overflow-hidden">
            {/* Synchronized Pure-React Syntax Highlight Backdrop */}
            <pre
              ref={highlightRef}
              aria-hidden="true"
              className={`pointer-events-none absolute inset-0 m-0 overflow-hidden px-5 py-4 font-mono text-[13px] leading-6 ${
                wrapLines ? 'whitespace-pre-wrap break-words' : 'whitespace-pre'
              }`}
            >
              {highlightedTokenLines.map((tokens, lineIdx) => {
                const ln = lineIdx + 1;
                const isJump = highlightedLine === ln;
                const isCursorLine = cursorPos.line === ln;
                return (
                  <div
                    key={lineIdx}
                    className={
                      isJump
                        ? '-mx-5 bg-[#38BDF8]/[0.12] px-5'
                        : isCursorLine
                          ? '-mx-5 bg-white/[0.025] px-5'
                          : undefined
                    }
                  >
                    {tokens.length === 1 && tokens[0].text === '' ? (
                      ' '
                    ) : (
                      tokens.map((tok, tokIdx) => (
                        <span key={tokIdx} className={SYNTAX_TOKEN_CLASS[tok.kind]}>
                          {tok.text}
                        </span>
                      ))
                    )}
                  </div>
                );
              })}
            </pre>

            {/* Transparent Interactive Editor Layer (preserving native selection & caret) */}
            <textarea
              ref={textareaRef}
              value={activeFile.content}
              onChange={(e) => onChangeContent(activeFile.path, e.target.value)}
              onKeyDown={handleEditorKeyDown}
              onSelect={(e) => captureTextareaSelection(e.currentTarget)}
              onMouseUp={(e) => captureTextareaSelection(e.currentTarget)}
              onKeyUp={(e) => captureTextareaSelection(e.currentTarget)}
              onScroll={(e) => {
                const top = e.currentTarget.scrollTop;
                const left = e.currentTarget.scrollLeft;
                if (gutterRef.current) gutterRef.current.scrollTop = top;
                if (highlightRef.current) {
                  highlightRef.current.scrollTop = top;
                  highlightRef.current.scrollLeft = left;
                }
              }}
              spellCheck={false}
              wrap={wrapLines ? 'soft' : 'off'}
              aria-label={`Code editor for ${activeFile.path}`}
              className={`relative z-10 h-full w-full resize-none overflow-auto bg-transparent px-5 py-4 font-mono text-[13px] leading-6 text-transparent caret-[#38BDF8] selection:bg-[#38BDF8]/25 focus:outline-none ${
                wrapLines ? 'whitespace-pre-wrap break-words' : 'whitespace-pre'
              }`}
            />
          </div>
        </div>
      )}

      {/* Sleek IDE Bottom Status Bar */}
      {activeFile && (
        <div
          data-testid="editor-status-bar"
          className="flex h-7 shrink-0 items-center justify-between gap-3 border-t border-white/[0.06] bg-[#0B0E15]/88 px-3 font-mono text-[10.5px] text-[#7D879B] backdrop-blur-xl"
        >
          <div className="flex min-w-0 items-center gap-1.5 truncate">
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                activeFile.modified ? 'bg-[#FBBF24]' : 'bg-[#34D399]/75'
              }`}
            />
            <span className="truncate text-[#A5B0C4]">
              {activeFile.path.split('/').join(' › ')}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-3 tabular-nums">
            <span>
              Ln {cursorPos.line}, Col {cursorPos.col}
            </span>
            <span className="hidden sm:inline">{lineCount} lines</span>
            <span className="hidden md:inline">Spaces: 2</span>
            <span className="hidden md:inline">UTF-8</span>
            <span className="uppercase text-[#94A0B8]">
              {activeFile.path.split('.').pop() || activeFile.language}
            </span>
            <button
              type="button"
              onClick={() => setWrapLines((w) => !w)}
              aria-pressed={wrapLines}
              title="Toggle word wrap"
              className={`flex items-center gap-1 rounded px-1.5 py-0.5 transition-colors ${
                wrapLines
                  ? 'bg-[#38BDF8]/15 text-[#7DD3FC]'
                  : 'text-[#7D879B] hover:bg-white/[0.07] hover:text-white'
              }`}
            >
              <WrapText className="h-3 w-3" />
              <span className="hidden sm:inline">{wrapLines ? 'Wrap' : 'NoWrap'}</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

