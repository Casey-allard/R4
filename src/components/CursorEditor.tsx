import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CaseSensitive,
  Check,
  CheckCheck,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Code2,
  Columns2,
  Copy,
  Eye,
  FileCode2,
  ListChecks,
  MessageSquarePlus,
  Play,
  Regex,
  Replace,
  RotateCcw,
  Search,
  SendHorizontal,
  Sparkles,
  Trash2,
  WrapText,
  X,
} from 'lucide-react';
import { WorkspaceFile } from '../engine/d11Runtime';
import { computeSideBySideDiff } from '../engine/chatRuntimeLogic';
import { computeDiffHunks } from '../engine/diffAndCheckpoints';
import {
  analyzeCodeDiagnostics,
  applyAutoClosePair,
  applyEnterAutoIndent,
  applyPairBackspace,
  CodeDiagnostic,
  duplicateSelectedLines,
  extractFileSymbols,
  findAndReplaceInText,
  InlineReviewComment,
  moveSelectedLines,
  toggleLineComment,
} from '../engine/editorIdeHelpers';
import { parseMarkdownBlocks } from '../engine/markdownBlocks';
import { MinimalEmptyGlyph } from './StudioGraphics';
import {
  resolveSyntaxLanguage,
  SYNTAX_TOKEN_CLASS,
  tokenizeCodeLine,
} from '../engine/syntaxHighlight';
import { HtmlSandboxPreviewCard, MermaidDiagramCard } from './ArtifactVisualRenderer';
import { DisplayMathBlock, InlineMarkdownWithMath } from './MathMarkdown';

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
  jumpToLine?: { path: string; line: number; endLine?: number; nonce: number } | null;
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
    autoSend?: boolean;
  }) => void;
  reviewComments?: readonly InlineReviewComment[];
  onAddReviewComment?: (comment: Omit<InlineReviewComment, 'id' | 'createdAt'>) => void;
  onRemoveReviewComment?: (id: string) => void;
  onSubmitReviewComments?: () => void;
  onClearReviewComments?: () => void;
  showTerminal?: boolean;
  onToggleTerminal?: () => void;
  onCloseSplit?: () => void;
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
  reviewComments = [],
  onAddReviewComment,
  onRemoveReviewComment,
  onSubmitReviewComments,
  onClearReviewComments,
  onCloseSplit,
}: CursorEditorProps) {
  const [copied, setCopied] = useState(false);
  const [viewMode, setViewMode] = useState<'code' | 'hunks' | 'split' | 'preview'>('code');
  const [highlightedLine, setHighlightedLine] = useState<number | null>(null);
  const [highlightedEndLine, setHighlightedEndLine] = useState<number | null>(null);
  const [activeHunkIdx, setActiveHunkIdx] = useState<number>(0);
  const [cursorPos, setCursorPos] = useState<{ line: number; col: number }>({ line: 1, col: 1 });
  const [wrapLines, setWrapLines] = useState(false);
  const [findOpen, setFindOpen] = useState(false);
  const [findReplaceOpen, setFindReplaceOpen] = useState(false);
  const [findQuery, setFindQuery] = useState('');
  const [replaceQuery, setReplaceQuery] = useState('');
  const [findMatchCase, setFindMatchCase] = useState(false);
  const [findRegex, setFindRegex] = useState(false);
  const [findMatchIdx, setFindMatchIdx] = useState(0);
  const findInputRef = useRef<HTMLInputElement | null>(null);
  const [goToLineOpen, setGoToLineOpen] = useState(false);
  const [goToLineDraft, setGoToLineDraft] = useState('');
  const goToLineInputRef = useRef<HTMLInputElement | null>(null);
  const [symbolMenuOpen, setSymbolMenuOpen] = useState(false);
  const [symbolFilter, setSymbolFilter] = useState('');
  const symbolFilterRef = useRef<HTMLInputElement | null>(null);
  const [tabOverflowOpen, setTabOverflowOpen] = useState(false);
  const [diagnostics, setDiagnostics] = useState<readonly CodeDiagnostic[]>([]);
  const [problemsOpen, setProblemsOpen] = useState(false);
  const [commentPopover, setCommentPopover] = useState<{
    line: number;
    endLine?: number;
    excerpt?: string;
  } | null>(null);
  const [commentDraft, setCommentDraft] = useState('');
  const [reviewPillOpen, setReviewPillOpen] = useState(false);
  const [selectionRange, setSelectionRange] = useState<{
    startLine: number;
    endLine: number;
    selectedText: string;
    hasSelection: boolean;
  } | null>(null);
  const [inlineAskOpen, setInlineAskOpen] = useState(false);
  const [inlineAskDraft, setInlineAskDraft] = useState('');
  const inlineAskInputRef = useRef<HTMLInputElement | null>(null);
  const findHasJumpedRef = useRef(false);
  const pendingCrossFileJumpRef = useRef<{ path: string; line: number } | null>(null);
  const tabOverflowRef = useRef<HTMLDivElement | null>(null);
  const symbolMenuRef = useRef<HTMLDivElement | null>(null);
  const commentPopoverRef = useRef<HTMLFormElement | null>(null);
  const reviewPillRef = useRef<HTMLDivElement | null>(null);
  const goToLineRef = useRef<HTMLFormElement | null>(null);
  const inlineAskRef = useRef<HTMLDivElement | null>(null);
  const gutterRef = useRef<HTMLDivElement | null>(null);
  const highlightRef = useRef<HTMLPreElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const captureTextareaSelection = (ta?: HTMLTextAreaElement | null) => {
    const el = ta ?? textareaRef.current;
    if (!activeFile) {
      setSelectionRange(null);
      return;
    }
    const content = activeFile.content;
    if (!el) {
      const allLines = content.split('\n');
      const fallbackLine = Math.max(1, Math.min(cursorPos.line, allLines.length || 1));
      setSelectionRange({
        startLine: fallbackLine,
        endLine: fallbackLine,
        selectedText: allLines[fallbackLine - 1] ?? '',
        hasSelection: false,
      });
      return;
    }
    const s = Math.max(0, Math.min(el.selectionStart ?? 0, content.length));
    const e = Math.max(s, Math.min(el.selectionEnd ?? s, content.length));
    const before = content.slice(0, s);
    const startLine = before.split('\n').length;
    const lastNl = before.lastIndexOf('\n');
    const col = s - lastNl;
    setCursorPos({ line: startLine, col });
    const endLine = Math.max(startLine, content.slice(0, e).split('\n').length);
    const hasSelection = e > s;
    let selectedText = '';
    if (hasSelection) {
      selectedText = content.slice(s, e);
    } else {
      const allLines = content.split('\n');
      selectedText = allLines[startLine - 1] ?? '';
    }
    setSelectionRange({ startLine, endLine, selectedText, hasSelection });
  };

  const openInlineAsk = () => {
    if (!activeFile || !onAskAboutSelection) return;
    setViewMode('code');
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

  const isPreviewableFile = Boolean(
    activeFile && /\.(md|markdown|svg|html|htm)$/i.test(activeFile.path)
  );
  const isMarkdownFile = Boolean(
    activeFile && (/\.(md|markdown)$/i.test(activeFile.path) || activeFile.language === 'markdown')
  );
  const isSvgFile = Boolean(activeFile && /\.svg$/i.test(activeFile.path));

  // Return cleanly to code mode when active file has no pending diff or cannot be previewed
  useEffect(() => {
    if ((viewMode === 'hunks' || viewMode === 'split') && !hasDiff) {
      setViewMode('code');
    } else if (viewMode === 'preview' && !isPreviewableFile) {
      setViewMode('code');
    }
  }, [hasDiff, isPreviewableFile, viewMode, activeFile?.path]);

  // Debounced live syntax & delimiter diagnostics for the active file
  useEffect(() => {
    if (!activeFile) {
      setDiagnostics([]);
      return;
    }
    const timer = window.setTimeout(() => {
      setDiagnostics(analyzeCodeDiagnostics(activeFile.content, activeFile.path, activeFile.language));
    }, 220);
    return () => window.clearTimeout(timer);
  }, [activeFile]);

  // Reset transient editor UI state on file switch and execute any queued cross-file jump
  useEffect(() => {
    setSymbolMenuOpen(false);
    setSymbolFilter('');
    setTabOverflowOpen(false);
    setCommentPopover(null);
    setReviewPillOpen(false);
    setSelectionRange(null);
    setGoToLineOpen(false);
    setInlineAskOpen(false);
    setHighlightedLine(null);
    setHighlightedEndLine(null);
    setActiveHunkIdx(0);
    setCursorPos({ line: 1, col: 1 });
    findHasJumpedRef.current = false;
    const pendingJump = pendingCrossFileJumpRef.current;
    if (pendingJump && activeFile && pendingJump.path === activeFile.path) {
      pendingCrossFileJumpRef.current = null;
      window.requestAnimationFrame(() => jumpToLineNumber(pendingJump.line));
    } else if (!jumpToLine || jumpToLine.path !== activeFile?.path) {
      window.requestAnimationFrame(() => {
        if (textareaRef.current) {
          textareaRef.current.scrollTop = 0;
          textareaRef.current.scrollLeft = 0;
        }
        if (gutterRef.current) gutterRef.current.scrollTop = 0;
        if (highlightRef.current) {
          highlightRef.current.scrollTop = 0;
          highlightRef.current.scrollLeft = 0;
        }
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeFile?.path]);

  // Keep syntax highlight backdrop and line gutter aligned on mount, view-mode switch, or wrap toggle
  useEffect(() => {
    if (viewMode !== 'code' || !activeFile) return;
    const id = window.requestAnimationFrame(() => {
      const ta = textareaRef.current;
      if (!ta) return;
      if (gutterRef.current) gutterRef.current.scrollTop = ta.scrollTop;
      if (highlightRef.current) {
        highlightRef.current.scrollTop = ta.scrollTop;
        highlightRef.current.scrollLeft = ta.scrollLeft;
      }
    });
    return () => window.cancelAnimationFrame(id);
  }, [activeFile, viewMode, wrapLines]);

  // Global Cmd/Ctrl+F opens Find bar when editor has an active file; Escape closes open editor popovers
  useEffect(() => {
    const onWinKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === 'f') {
        if (!activeFile) return;
        const target = e.target as HTMLElement | null;
        // Let modal dialogs / inputs keep native search unless focus is inside editor or non-input canvas
        if (target?.closest('[role="dialog"]')) return;
        e.preventDefault();
        openFindBar(false);
        return;
      }
      if (e.key === 'Escape') {
        if (findOpen) {
          e.preventDefault();
          setFindOpen(false);
          setHighlightedLine(null);
    setHighlightedEndLine(null);
    setActiveHunkIdx(0);
          window.requestAnimationFrame(() => textareaRef.current?.focus());
        }
        if (tabOverflowOpen) setTabOverflowOpen(false);
        if (symbolMenuOpen) setSymbolMenuOpen(false);
        if (commentPopover) setCommentPopover(null);
        if (reviewPillOpen) setReviewPillOpen(false);
        if (goToLineOpen) setGoToLineOpen(false);
        if (inlineAskOpen) setInlineAskOpen(false);
      }
    };
    window.addEventListener('keydown', onWinKeyDown);
    return () => window.removeEventListener('keydown', onWinKeyDown);
  }, [
    activeFile,
    commentPopover,
    findOpen,
    goToLineOpen,
    inlineAskOpen,
    reviewPillOpen,
    symbolMenuOpen,
    tabOverflowOpen,
  ]);

  // Dismiss open floating popovers when clicking outside
  useEffect(() => {
    if (
      !tabOverflowOpen &&
      !symbolMenuOpen &&
      !commentPopover &&
      !reviewPillOpen &&
      !goToLineOpen &&
      !inlineAskOpen
    ) {
      return;
    }
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (tabOverflowOpen && tabOverflowRef.current && !tabOverflowRef.current.contains(target)) {
        setTabOverflowOpen(false);
      }
      if (symbolMenuOpen && symbolMenuRef.current && !symbolMenuRef.current.contains(target)) {
        setSymbolMenuOpen(false);
      }
      if (commentPopover && commentPopoverRef.current && !commentPopoverRef.current.contains(target)) {
        setCommentPopover(null);
      }
      if (reviewPillOpen && reviewPillRef.current && !reviewPillRef.current.contains(target)) {
        setReviewPillOpen(false);
      }
      if (goToLineOpen && goToLineRef.current && !goToLineRef.current.contains(target)) {
        setGoToLineOpen(false);
      }
      if (inlineAskOpen && inlineAskRef.current && !inlineAskRef.current.contains(target)) {
        setInlineAskOpen(false);
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [
    commentPopover,
    goToLineOpen,
    inlineAskOpen,
    reviewPillOpen,
    symbolMenuOpen,
    tabOverflowOpen,
  ]);

  // Auto-scroll active editor tab into view when 3+ tabs are open
  const activeTabRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    activeTabRef.current?.scrollIntoView({ inline: 'nearest', block: 'nearest' });
  }, [activeFile?.path, openFiles.length]);

  // Jump & scroll editor to a specific line or line range (used by Workspace Search & citation pills)
  useEffect(() => {
    if (!jumpToLine || !activeFile || jumpToLine.path !== activeFile.path) return;
    setViewMode('code');
    const targetLine = Math.max(1, jumpToLine.line);
    const targetEnd = Math.max(targetLine, jumpToLine.endLine ?? targetLine);
    setHighlightedLine(targetLine);
    setHighlightedEndLine(targetEnd);
    requestAnimationFrame(() => {
      const ta = textareaRef.current;
      if (!ta) return;
      const lines = activeFile.content.split('\n');
      let charStart = 0;
      for (let i = 0; i < Math.min(targetLine - 1, lines.length); i++) {
        charStart += lines[i].length + 1;
      }
      let charEnd = charStart;
      for (let i = Math.max(0, targetLine - 1); i < Math.min(targetEnd, lines.length); i++) {
        charEnd += lines[i].length + (i < Math.min(targetEnd, lines.length) - 1 ? 1 : 0);
      }
      ta.focus();
      ta.setSelectionRange(charStart, charEnd);
      const approxScrollTop = Math.max(0, (targetLine - 5) * 24);
      ta.scrollTop = approxScrollTop;
      if (gutterRef.current) gutterRef.current.scrollTop = approxScrollTop;
      if (highlightRef.current) {
        highlightRef.current.scrollTop = approxScrollTop;
        highlightRef.current.scrollLeft = ta.scrollLeft;
      }
    });
    const timer = window.setTimeout(() => {
      setHighlightedLine(null);
      setHighlightedEndLine(null);
    }, 3500);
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

  const findSearchResult = useMemo(() => {
    if (!activeFile || !findOpen || !findQuery) {
      return { matches: [] as Array<{ index: number; length: number; line: number }>, error: undefined as string | undefined };
    }
    const res = findAndReplaceInText(activeFile.content, findQuery, '', {
      matchCase: findMatchCase,
      useRegex: findRegex,
    });
    return { matches: res.matches, error: res.error };
  }, [activeFile, findMatchCase, findOpen, findQuery, findRegex]);

  const findMatches = findSearchResult.matches;

  const jumpToLineNumber = (targetLineNum: number) => {
    if (!activeFile) return;
    setViewMode('code');
    const clamped = Math.max(1, Math.min(targetLineNum, Math.max(1, lineCount)));
    setHighlightedLine(clamped);
    const lines = activeFile.content.split('\n');
    let offset = 0;
    for (let i = 0; i < Math.min(clamped - 1, lines.length); i++) {
      offset += lines[i].length + 1;
    }
    setCursorPos({ line: clamped, col: 1 });
    window.requestAnimationFrame(() => {
      const ta = textareaRef.current;
      if (!ta) return;
      ta.focus();
      ta.setSelectionRange(offset, offset + (lines[clamped - 1]?.length ?? 0));
      const approxScrollTop = Math.max(0, (clamped - 5) * 24);
      ta.scrollTop = approxScrollTop;
      if (gutterRef.current) gutterRef.current.scrollTop = approxScrollTop;
      if (highlightRef.current) {
        highlightRef.current.scrollTop = approxScrollTop;
        highlightRef.current.scrollLeft = ta.scrollLeft;
      }
    });
  };

  const jumpToFindMatch = (idx: number, options?: { focusEditor?: boolean }) => {
    if (!activeFile || findMatches.length === 0) return;
    const wrapped = ((idx % findMatches.length) + findMatches.length) % findMatches.length;
    findHasJumpedRef.current = true;
    setFindMatchIdx(wrapped);
    const hit = findMatches[wrapped];
    setHighlightedLine(hit.line);
    const ta = textareaRef.current;
    if (ta) {
      if (options?.focusEditor) ta.focus();
      ta.setSelectionRange(hit.index, hit.index + hit.length);
      const approxScrollTop = Math.max(0, (hit.line - 5) * 24);
      ta.scrollTop = approxScrollTop;
      if (gutterRef.current) gutterRef.current.scrollTop = approxScrollTop;
      if (highlightRef.current) {
        highlightRef.current.scrollTop = approxScrollTop;
        highlightRef.current.scrollLeft = ta.scrollLeft;
      }
    }
  };

  const handleReplaceSingle = () => {
    if (!activeFile || findMatches.length === 0 || findSearchResult.error) return;
    const res = findAndReplaceInText(activeFile.content, findQuery, replaceQuery, {
      matchCase: findMatchCase,
      useRegex: findRegex,
      matchIndex: findMatchIdx,
    });
    if (res.replacedCount > 0) {
      onChangeContent(activeFile.path, res.nextContent);
      if (res.nextSelection) {
        const sel = res.nextSelection;
        window.requestAnimationFrame(() => {
          textareaRef.current?.focus();
          textareaRef.current?.setSelectionRange(sel.start, sel.end);
        });
      }
    }
  };

  const handleReplaceAllInFile = () => {
    if (!activeFile || findMatches.length === 0 || findSearchResult.error) return;
    const res = findAndReplaceInText(activeFile.content, findQuery, replaceQuery, {
      matchCase: findMatchCase,
      useRegex: findRegex,
      replaceAll: true,
    });
    if (res.replacedCount > 0) {
      onChangeContent(activeFile.path, res.nextContent);
      setFindMatchIdx(0);
    }
  };

  const openFindBar = (withReplace = false) => {
    setViewMode('code');
    setFindOpen(true);
    findHasJumpedRef.current = false;
    if (withReplace) setFindReplaceOpen(true);
    window.requestAnimationFrame(() => {
      findInputRef.current?.focus();
      findInputRef.current?.select();
    });
  };

  const openGoToLine = () => {
    setViewMode('code');
    setGoToLineDraft(String(cursorPos.line));
    setGoToLineOpen(true);
    window.requestAnimationFrame(() => {
      goToLineInputRef.current?.focus();
      goToLineInputRef.current?.select();
    });
  };

  const openSymbolPicker = () => {
    setSymbolMenuOpen(true);
    window.requestAnimationFrame(() => symbolFilterRef.current?.focus());
  };

  const fileSymbols = useMemo(() => {
    if (!activeFile) return [];
    return extractFileSymbols(activeFile.content, activeFile.path, activeFile.language);
  }, [activeFile]);

  const filteredSymbols = useMemo(() => {
    const q = symbolFilter.trim().toLowerCase();
    if (!q) return fileSymbols;
    return fileSymbols.filter(
      (s) => s.name.toLowerCase().includes(q) || s.kind.toLowerCase().includes(q)
    );
  }, [fileSymbols, symbolFilter]);

  const currentEnclosingSymbol = useMemo(() => {
    let current = fileSymbols[0] ?? null;
    for (const sym of fileSymbols) {
      if (sym.line <= cursorPos.line) current = sym;
      else break;
    }
    return current;
  }, [cursorPos.line, fileSymbols]);

  const diagnosticsByLine = useMemo(() => {
    const map = new Map<number, CodeDiagnostic[]>();
    for (const diag of diagnostics) {
      const list = map.get(diag.line) ?? [];
      list.push(diag);
      map.set(diag.line, list);
    }
    return map;
  }, [diagnostics]);

  const safeSvgDataUrl = useMemo(() => {
    if (!activeFile || !isSvgFile) return null;
    const sanitized = activeFile.content
      .replace(/<script\b[\s\S]*?<\/script>/gi, '')
      .replace(/\son[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '');
    return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(sanitized)}`;
  }, [activeFile, isSvgFile]);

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

  const applyTextTransform = (
    ta: HTMLTextAreaElement,
    res: { value: string; selectionStart: number; selectionEnd: number } | null
  ): boolean => {
    if (!res || !activeFile) return false;
    onChangeContent(activeFile.path, res.value);
    requestAnimationFrame(() => {
      ta.setSelectionRange(res.selectionStart, res.selectionEnd);
      captureTextareaSelection(ta);
    });
    return true;
  };

  const handleEditorKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (!activeFile) return;
    const mod = e.metaKey || e.ctrlKey;
    const key = e.key.toLowerCase();

    if (mod && key === 's') {
      e.preventDefault();
      onNotifySave?.(activeFile.path);
      return;
    }
    if (mod && !e.shiftKey && !e.altKey && key === 'l' && onAskAboutSelection) {
      e.preventDefault();
      captureTextareaSelection(e.currentTarget);
      const ta = e.currentTarget;
      const before = activeFile.content.slice(0, ta.selectionStart);
      const startLine = before.split('\n').length;
      const selText = activeFile.content.slice(ta.selectionStart, ta.selectionEnd);
      const endLine = selText ? startLine + selText.split('\n').length - 1 : startLine;
      onAskAboutSelection({
        path: activeFile.path,
        startLine,
        endLine,
        selectedText: selText || (activeFile.content.split('\n')[startLine - 1] ?? ''),
        instruction: '',
        mode: 'agent',
        autoSend: false,
      });
      return;
    }
    if (mod && key === 'i' && onAskAboutSelection) {
      e.preventDefault();
      openInlineAsk();
      return;
    }
    if (mod && key === 'f' && !e.shiftKey) {
      e.preventDefault();
      setViewMode('code');
      openFindBar(false);
      return;
    }
    if (mod && key === 'h') {
      e.preventDefault();
      setViewMode('code');
      openFindBar(true);
      return;
    }
    if (e.ctrlKey && !e.metaKey && !e.altKey && key === 'g') {
      e.preventDefault();
      openGoToLine();
      return;
    }
    if (mod && e.shiftKey && key === 'o') {
      e.preventDefault();
      openSymbolPicker();
      return;
    }
    if (mod && !e.shiftKey && !e.altKey && e.key === '/') {
      e.preventDefault();
      e.stopPropagation();
      const ta = e.currentTarget;
      const res = toggleLineComment(
        activeFile.content,
        ta.selectionStart,
        ta.selectionEnd,
        activeFile.path,
        activeFile.language
      );
      applyTextTransform(ta, res);
      return;
    }
    if (e.altKey && !mod && e.key === 'ArrowUp' && !e.shiftKey) {
      e.preventDefault();
      const ta = e.currentTarget;
      applyTextTransform(ta, moveSelectedLines(activeFile.content, ta.selectionStart, ta.selectionEnd, 'up'));
      return;
    }
    if (e.altKey && !mod && e.key === 'ArrowDown' && !e.shiftKey) {
      e.preventDefault();
      const ta = e.currentTarget;
      applyTextTransform(ta, moveSelectedLines(activeFile.content, ta.selectionStart, ta.selectionEnd, 'down'));
      return;
    }
    if (e.altKey && e.shiftKey && !mod && e.key === 'ArrowDown') {
      e.preventDefault();
      const ta = e.currentTarget;
      applyTextTransform(ta, duplicateSelectedLines(activeFile.content, ta.selectionStart, ta.selectionEnd));
      return;
    }
    if (e.key === 'Enter' && !mod && !e.altKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      const ta = e.currentTarget;
      const res = applyEnterAutoIndent(
        activeFile.content,
        ta.selectionStart,
        ta.selectionEnd,
        activeFile.path,
        activeFile.language
      );
      applyTextTransform(ta, res);
      return;
    }
    if (e.key === 'Backspace' && !mod && !e.altKey) {
      const ta = e.currentTarget;
      const res = applyPairBackspace(activeFile.content, ta.selectionStart, ta.selectionEnd);
      if (res) {
        e.preventDefault();
        applyTextTransform(ta, res);
        return;
      }
    }
    if (!mod && !e.altKey && e.key.length === 1) {
      const ta = e.currentTarget;
      const res = applyAutoClosePair(activeFile.content, ta.selectionStart, ta.selectionEnd, e.key);
      if (res) {
        e.preventDefault();
        applyTextTransform(ta, res);
        return;
      }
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
    <div className="relative flex min-h-0 flex-1 flex-col bg-[var(--studio-bg-stage)] backdrop-blur-xl">
      {/* Multi-File Open Tab Strip + Review Controls */}
      <div className="@container studio-glass-bar flex h-10 shrink-0 items-center justify-between gap-1.5 border-b border-[var(--studio-border-hairline)]">
        <div
          className="flex h-full min-w-0 flex-1 items-center overflow-x-auto studio-scrollbar-none"
          role="tablist"
          aria-label="Open files"
        >
          {openFiles.map((file) => {
            const name = file.path.split('/').pop() ?? file.path;
            const isActive = activeFile?.path === file.path;
            const compactTabs = openFiles.length >= 3;
            return (
              <div
                key={file.path}
                ref={isActive ? activeTabRef : undefined}
                className={`group relative flex h-full shrink-0 items-center border-r border-[var(--studio-border-hairline)] transition-colors ${
                  isActive
                    ? 'bg-[var(--studio-bg-surface)] text-[var(--studio-text-primary)]'
                    : 'bg-transparent text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                {isActive && (
                  <span className="pointer-events-none absolute inset-x-0 top-0 h-[1.5px] bg-[var(--studio-accent)]" />
                )}
                <button
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  onClick={() => onSelectTab(file.path)}
                  className={`flex h-full items-center gap-1.5 font-mono text-xs whitespace-nowrap ${
                    compactTabs ? 'px-2.5' : 'px-3.5'
                  }`}
                >
                  <FileCode2
                    className={`h-3.5 w-3.5 shrink-0 ${
                      file.language === 'rust'
                        ? 'text-[var(--studio-warning-text)]'
                        : 'text-[var(--studio-accent-ink)]'
                    }`}
                  />
                  <span
                    className={
                      compactTabs
                        ? 'max-w-[104px] sm:max-w-[120px] truncate'
                        : 'max-w-[128px] sm:max-w-[156px] truncate @[680px]:max-w-none'
                    }
                  >
                    {name}
                  </span>
                  {file.modified && (
                    <span className="font-mono text-[10px] text-[var(--studio-warning-text)]" title="Modified">
                      M
                    </span>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => onCloseTab(file.path)}
                  aria-label={`Close ${name}`}
                  className="mr-1 flex h-5 w-5 shrink-0 items-center justify-center rounded-md text-[var(--studio-text-subtle)] opacity-0 transition-all hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] group-hover:opacity-100 focus-visible:opacity-100"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            );
          })}
        </div>

        {openFiles.length > 2 && (
          <div ref={tabOverflowRef} className="relative shrink-0 px-1">
            <button
              type="button"
              data-testid="editor-tabs-overflow-btn"
              onClick={() => setTabOverflowOpen((v) => !v)}
              aria-expanded={tabOverflowOpen}
              aria-label={`All ${openFiles.length} open tabs`}
              title={`Open tabs (${openFiles.length})`}
              className={`flex h-6 items-center gap-0.5 rounded-md px-1.5 font-mono text-[10.5px] transition-colors cursor-pointer ${
                tabOverflowOpen
                  ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                  : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              <span>{openFiles.length}</span>
              <ChevronDown className="h-3 w-3" />
            </button>

            {tabOverflowOpen && (
              <div
                data-testid="editor-tabs-overflow-menu"
                className="studio-popover-in studio-glass-modal absolute top-full right-0 z-50 mt-1 w-64 overflow-hidden rounded-xl p-1"
              >
                <div className="max-h-64 space-y-0.5 overflow-y-auto">
                  {openFiles.map((file) => {
                    const name = file.path.split('/').pop() ?? file.path;
                    const isActive = activeFile?.path === file.path;
                    return (
                      <div
                        key={`overflow-${file.path}`}
                        className={`flex items-center justify-between gap-1 rounded-lg px-2 py-1 text-xs ${
                          isActive
                            ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                            : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => {
                            onSelectTab(file.path);
                            setTabOverflowOpen(false);
                          }}
                          className="min-w-0 flex-1 text-left cursor-pointer"
                        >
                          <div className="truncate font-mono text-[11.5px] font-medium">{name}</div>
                          <div className="truncate font-mono text-[10px] text-[var(--studio-text-subtle)]">
                            {file.path}
                          </div>
                        </button>
                        <button
                          type="button"
                          onClick={() => onCloseTab(file.path)}
                          aria-label={`Close ${name}`}
                          className="rounded p-0.5 text-[var(--studio-text-subtle)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                        >
                          <X className="h-3 w-3" />
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        <div className="flex shrink-0 items-center gap-1 pr-2">
          {isRunnableFile && activeFile && (
            <button
              type="button"
              data-testid="editor-run-file-btn"
              onClick={() => onRunActiveFile?.(activeFile.path)}
              title={`Run ${activeFile.path.split('/').pop()} in Linux Terminal`}
              className="flex items-center gap-1 rounded-lg border border-emerald-500/30 bg-[var(--studio-success-soft)] px-1.5 py-1 text-[11px] font-medium text-[var(--studio-success-text)] whitespace-nowrap transition-colors hover:brightness-110 cursor-pointer"
            >
              <Play className="h-3 w-3" />
              <span className={hasDiff ? 'hidden @[680px]:inline' : ''}>Run</span>
            </button>
          )}
          {activeFile && onAskAboutSelection && (
            <button
              type="button"
              data-testid="editor-cmd-i-btn"
              onClick={openInlineAsk}
              title="Inline Edit / Ask on Selection (⌘I)"
              className={`flex items-center gap-1 rounded-lg px-1.5 py-1 text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                inlineAskOpen
                  ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-ink)]'
                  : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              <Sparkles className="h-3 w-3 text-[var(--studio-accent-ink)]" />
              <span>
                ⌘I{selectionRange?.hasSelection
                  ? ` L${selectionRange.startLine}${selectionRange.endLine > selectionRange.startLine ? `-${selectionRange.endLine}` : ''}`
                  : ''}
              </span>
            </button>
          )}
          {activeFile && isPreviewableFile && (
            <button
              type="button"
              data-testid="editor-preview-btn"
              onClick={() => setViewMode((m) => (m === 'preview' ? 'code' : 'preview'))}
              title={viewMode === 'preview' ? 'Switch back to Code Editor' : 'Live Rendered Preview'}
              className={`flex items-center gap-1 rounded-lg px-1.5 py-1 text-[11px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                viewMode === 'preview'
                  ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-ink)]'
                  : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              {viewMode === 'preview' ? (
                <>
                  <Code2 className="h-3 w-3" />
                  <span className="hidden @[680px]:inline">Code</span>
                </>
              ) : (
                <>
                  <Eye className="h-3 w-3" />
                  <span className="hidden @[680px]:inline">Preview</span>
                </>
              )}
            </button>
          )}
          {activeFile && (
            <button
              type="button"
              data-testid="editor-find-btn"
              onClick={() => (findOpen ? setFindOpen(false) : openFindBar(false))}
              title="Find & Replace in file (⌘F / ⌘H)"
              aria-label="Find in file"
              className={`flex items-center gap-1 rounded-lg px-1.5 py-1 text-[11px] whitespace-nowrap transition-colors cursor-pointer ${
                findOpen
                  ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-ink)]'
                  : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              <Search className="h-3 w-3" />
              <span className="hidden @[680px]:inline">Find</span>
            </button>
          )}
          {onOpenQuickFile && (
            <button
              type="button"
              onClick={onOpenQuickFile}
              title="Quick Open File (⌘P)"
              aria-label="Quick open file"
              className="hidden @[680px]:flex items-center gap-1 rounded-lg px-1.5 py-1 font-mono text-[11px] text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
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
                  setViewMode((m) =>
                    m === 'code' || m === 'preview' ? 'hunks' : m === 'hunks' ? 'split' : 'code'
                  )
                }
                className={`flex items-center gap-1 rounded-lg px-1.5 py-1 text-[11px] whitespace-nowrap transition-colors cursor-pointer ${
                  viewMode === 'hunks' || viewMode === 'split'
                    ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-ink)]'
                    : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                {viewMode === 'split' ? (
                  <Columns2 className="h-3.5 w-3.5" />
                ) : (
                  <ListChecks className="h-3.5 w-3.5" />
                )}
                <span>
                  {viewMode === 'code' || viewMode === 'preview'
                    ? `Diff (${hunkDiff?.hunks.length ?? 1})`
                    : viewMode === 'hunks'
                      ? 'Split'
                      : 'Code'}
                </span>
                <span className="font-mono text-[10px] tabular-nums text-[var(--studio-success-text)]">
                  +{diffResult.addedCount}
                </span>
                <span className="font-mono text-[10px] tabular-nums text-[var(--studio-danger-text)]">
                  -{diffResult.removedCount}
                </span>
              </button>

              {onAcceptAllDiff && (
                <button
                  type="button"
                  data-testid="accept-all-diff-btn"
                  aria-label="Accept all changes"
                  onClick={() => {
                    onAcceptAllDiff(activeFile.path);
                    setViewMode('code');
                  }}
                  title="Accept all changes as new clean baseline"
                  className="flex items-center gap-1 rounded-lg px-1.5 py-1 text-[11px] text-[var(--studio-success-text)] whitespace-nowrap transition-colors hover:bg-[var(--studio-success-soft)] cursor-pointer"
                >
                  <CheckCheck className="h-3.5 w-3.5" />
                  <span className="hidden @[720px]:inline">Accept All</span>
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
                  className="flex items-center gap-1 rounded-lg px-1.5 py-1 text-[11px] text-[var(--studio-warning-text)] whitespace-nowrap transition-colors hover:bg-[var(--studio-warning-soft)] cursor-pointer"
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
              className="flex items-center gap-1 rounded-lg px-1.5 py-1 text-[11px] text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] whitespace-nowrap cursor-pointer"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-[var(--studio-success-text)]" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              <span className="hidden @[680px]:inline">{copied ? 'Copied' : 'Copy'}</span>
            </button>
          )}

          {onCloseSplit && (
            <button
              type="button"
              data-testid="editor-close-split-btn"
              onClick={onCloseSplit}
              title="Close Split View"
              className="flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] whitespace-nowrap cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
              <span className="hidden @[520px]:inline">Close Split</span>
            </button>
          )}
        </div>
      </div>

      {/* Breadcrumb + Interactive Symbol Outline Bar */}
      {activeFile && (viewMode === 'code' || viewMode === 'preview') && (
        <div className="relative flex h-7 shrink-0 items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-bar)] px-3.5 text-[11px] text-[var(--studio-text-muted)]">
          <div className="flex min-w-0 max-w-full flex-1 items-center gap-1 overflow-hidden font-mono">
            {activeFile.path.includes('/') ? (
              activeFile.path.split('/').map((seg, idx, arr) => {
                const isLast = idx === arr.length - 1;
                return (
                  <span
                    key={`${seg}-${idx}`}
                    className={`flex items-center gap-1 ${isLast ? 'min-w-0 shrink-0 max-w-[160px] sm:max-w-none' : 'min-w-0 shrink'}`}
                  >
                    {idx > 0 && <ChevronRight className="h-3 w-3 shrink-0 text-[var(--studio-text-subtle)]" />}
                    <span
                      className={`truncate ${
                        isLast ? 'font-medium text-[var(--studio-text-primary)]' : 'text-[var(--studio-text-muted)]'
                      }`}
                    >
                      {seg}
                    </span>
                  </span>
                );
              })
            ) : (
              <span className="flex min-w-0 items-center gap-1 text-[var(--studio-text-muted)]">
                <span className="shrink-0">workspace</span>
                <ChevronRight className="h-3 w-3 shrink-0 text-[var(--studio-text-subtle)]" />
                <span className="truncate font-medium text-[var(--studio-text-primary)]">{activeFile.path}</span>
              </span>
            )}
          </div>
          {fileSymbols.length > 0 ? (
            <div ref={symbolMenuRef} className="relative shrink-0">
              <button
                type="button"
                data-testid="editor-symbol-btn"
                onClick={() => (symbolMenuOpen ? setSymbolMenuOpen(false) : openSymbolPicker())}
                aria-expanded={symbolMenuOpen}
                title="Jump to Symbol (⌘⇧O)"
                className="flex max-w-[150px] sm:max-w-[240px] items-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2 py-0.5 font-mono text-[10.5px] text-[var(--studio-accent-ink)] transition-colors hover:border-[var(--studio-accent)]/40 hover:text-[var(--studio-text-primary)] cursor-pointer"
              >
                <span className="truncate">
                  {currentEnclosingSymbol ? `${currentEnclosingSymbol.kind} ${currentEnclosingSymbol.name}` : `Symbols (${fileSymbols.length})`}
                </span>
                <ChevronDown className="h-3 w-3 shrink-0 text-[var(--studio-text-subtle)]" />
              </button>

              {symbolMenuOpen && (
                <div
                  data-testid="editor-symbol-dropdown"
                  className="studio-popover-in studio-glass-modal absolute top-full right-0 z-40 mt-1 w-72 max-w-[calc(100vw-2rem)] overflow-hidden rounded-xl"
                >
                  <div className="border-b border-[var(--studio-border-hairline)] p-2">
                    <input
                      ref={symbolFilterRef}
                      type="text"
                      value={symbolFilter}
                      onChange={(e) => setSymbolFilter(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Escape') {
                          e.preventDefault();
                          setSymbolMenuOpen(false);
                        } else if (e.key === 'Enter' && filteredSymbols[0]) {
                          e.preventDefault();
                          jumpToLineNumber(filteredSymbols[0].line);
                          setSymbolMenuOpen(false);
                        }
                      }}
                      placeholder="Filter symbols…"
                      aria-label="Filter symbols in active file"
                      className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1 text-xs text-[var(--studio-text-primary)] placeholder-[var(--studio-text-subtle)] focus:border-[var(--studio-accent)] focus:outline-none"
                    />
                  </div>
                  <div className="max-h-60 overflow-y-auto p-1">
                    {filteredSymbols.length === 0 ? (
                      <div className="px-3 py-2 text-[11px] text-[var(--studio-text-muted)]">No matching symbols</div>
                    ) : (
                      filteredSymbols.map((sym, idx) => (
                        <button
                          key={`${sym.kind}-${sym.name}-${sym.line}-${idx}`}
                          type="button"
                          onClick={() => {
                            jumpToLineNumber(sym.line);
                            setSymbolMenuOpen(false);
                          }}
                          className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left font-mono text-[11px] text-[var(--studio-text-primary)] transition-colors hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                        >
                          <span className="flex min-w-0 items-center gap-1.5 truncate">
                            <span className="shrink-0 rounded bg-[var(--studio-accent-soft)] px-1 py-0.5 text-[9.5px] uppercase text-[var(--studio-accent-ink)]">
                              {sym.detail || sym.kind.slice(0, 3)}
                            </span>
                            <span className="truncate">{sym.name}</span>
                          </span>
                          <span className="shrink-0 tabular-nums text-[10px] text-[var(--studio-text-subtle)]">
                            L{sym.line}
                          </span>
                        </button>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <span className="shrink-0 font-mono text-[10px] text-[var(--studio-text-subtle)]">0 symbols</span>
          )}
        </div>
      )}

      {/* Main Code, Per-Hunk Review, or Side-by-Side Diff Surface */}
      {!activeFile ? (
        <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
          <div className="max-w-xs space-y-2.5">
            <MinimalEmptyGlyph kind="editor" className="mx-auto" />
            <p className="text-[13px] font-medium text-[var(--studio-text-primary)]">No file selected</p>
            <p className="text-xs leading-relaxed text-[var(--studio-text-muted)]">
              Pick a file from the explorer or press ⌘P to quick-open code.
            </p>
            {onOpenQuickFile && (
              <button
                type="button"
                onClick={onOpenQuickFile}
                className="mt-1 inline-flex items-center gap-2 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:bg-[var(--studio-bg-active)] cursor-pointer"
              >
                <span>Quick Open File</span>
                <kbd className="rounded bg-[var(--studio-bg-active)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--studio-text-muted)]">
                  ⌘P
                </kbd>
              </button>
            )}
          </div>
        </div>
      ) : viewMode === 'hunks' && hunkDiff && !hunkDiff.identical ? (
        <div
          data-testid="hunk-diff-review-view"
          className="studio-code-well flex min-h-0 flex-1 flex-col overflow-hidden"
        >
          <div className="flex shrink-0 items-center justify-between border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-bar)] px-4 py-2 text-xs backdrop-blur-xl">
            <div className="flex min-w-0 items-center gap-2 font-mono text-[11px] text-[var(--studio-text-muted)]">
              <span className="truncate font-semibold text-[var(--studio-text-primary)]">{activeFile.path}</span>
              <span>·</span>
              <span className="shrink-0">
                {hunkDiff.hunks.length} {hunkDiff.hunks.length === 1 ? 'hunk' : 'hunks'}
              </span>
              <span className="shrink-0 text-[var(--studio-success-text)]">+{hunkDiff.totalAdded}</span>
              <span className="shrink-0 text-[var(--studio-danger-text)]">-{hunkDiff.totalRemoved}</span>
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              {hunkDiff.hunks.length > 1 && (
                <div className="flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-1 py-0.5 text-[10.5px]">
                  <button
                    type="button"
                    data-testid="prev-hunk-btn"
                    onClick={() => {
                      const prev = Math.max(0, activeHunkIdx - 1);
                      setActiveHunkIdx(prev);
                      document.getElementById(`diff-hunk-card-${prev}`)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                    }}
                    disabled={activeHunkIdx <= 0}
                    className="rounded px-1.5 py-0.5 text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)] disabled:opacity-35 cursor-pointer"
                  >
                    Prev Hunk
                  </button>
                  <span className="font-mono text-[10px] text-[var(--studio-text-muted)]">
                    {Math.min(activeHunkIdx + 1, hunkDiff.hunks.length)}/{hunkDiff.hunks.length}
                  </span>
                  <button
                    type="button"
                    data-testid="next-hunk-btn"
                    onClick={() => {
                      const next = Math.min(hunkDiff.hunks.length - 1, activeHunkIdx + 1);
                      setActiveHunkIdx(next);
                      document.getElementById(`diff-hunk-card-${next}`)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                    }}
                    disabled={activeHunkIdx >= hunkDiff.hunks.length - 1}
                    className="rounded px-1.5 py-0.5 text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)] disabled:opacity-35 cursor-pointer"
                  >
                    Next Hunk
                  </button>
                </div>
              )}
              {onAcceptAllDiff && (
                <button
                  type="button"
                  data-testid="hunks-accept-all-btn"
                  onClick={() => onAcceptAllDiff(activeFile.path)}
                  className="rounded-lg border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-[#34D399] transition-colors hover:bg-emerald-500/25 cursor-pointer"
                >
                  Accept All
                </button>
              )}
              <button
                type="button"
                onClick={() => setViewMode('split')}
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2.5 py-1 text-[11px] text-[var(--studio-text-primary)] transition-colors hover:bg-[var(--studio-bg-active)] cursor-pointer"
              >
                Side-by-Side
              </button>
              <button
                type="button"
                onClick={() => setViewMode('code')}
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2.5 py-1 text-[11px] text-[var(--studio-text-primary)] transition-colors hover:bg-[var(--studio-bg-active)] cursor-pointer"
              >
                Edit Code
              </button>
            </div>
          </div>

          <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4 pb-8">
            {hunkDiff.hunks.map((hunk) => (
              <div
                key={hunk.id}
                id={`diff-hunk-card-${hunk.index}`}
                data-testid={`diff-hunk-${hunk.index}`}
                className={`overflow-hidden rounded-2xl border bg-white/[0.02] transition-colors ${
                  activeHunkIdx === hunk.index ? 'border-[var(--studio-accent-border)]' : 'border-white/[0.09]'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] bg-white/[0.03] px-3.5 py-2 font-mono text-[11px]">
                  <span className="text-[#94A3B8]">
                    @@ -{hunk.oldStart},{hunk.oldCount} +{hunk.newStart},{hunk.newCount} @@ · Hunk #
                    {hunk.index + 1}
                  </span>
                  <div className="flex items-center gap-1.5">
                    {onAddReviewComment && (
                      <button
                        type="button"
                        data-testid={`comment-hunk-btn-${hunk.index}`}
                        onClick={() => {
                          setCommentPopover({
                            line: hunk.newStart,
                            endLine: hunk.newStart + Math.max(0, hunk.newCount - 1),
                            excerpt: `Hunk #${hunk.index + 1}`,
                          });
                          setCommentDraft('');
                        }}
                        title="Add inline review comment on this hunk"
                        className="flex items-center gap-1 rounded-lg border border-white/[0.12] bg-white/[0.05] px-2 py-0.5 text-[11px] text-[#93C5FD] transition-colors hover:border-[#38BDF8]/40 hover:bg-[#38BDF8]/15 hover:text-white cursor-pointer"
                      >
                        <MessageSquarePlus className="h-3 w-3" />
                        <span>Comment</span>
                      </button>
                    )}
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
          className="studio-code-well flex min-h-0 flex-1 flex-col overflow-hidden"
        >
          <div className="grid shrink-0 grid-cols-2 border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-bar)] text-[11px] font-medium text-[var(--studio-text-muted)]">
            <div className="flex items-center justify-between border-r border-[var(--studio-border-hairline)] px-4 py-1.5">
              <span>Before</span>
              <span className="font-mono text-[var(--studio-danger-text)] tabular-nums">
                -{diffResult.removedCount} lines
              </span>
            </div>
            <div className="flex items-center justify-between gap-2 px-4 py-1.5">
              <span className="truncate">Current ({activeFile.path})</span>
              <span className="shrink-0 font-mono text-[var(--studio-success-text)] tabular-nums">
                +{diffResult.addedCount} lines
              </span>
            </div>
          </div>

          <div className="min-h-0 flex-1 overflow-auto pb-8 font-mono text-[12.5px] leading-6">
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
      ) : viewMode === 'preview' && isPreviewableFile ? (
        <div
          data-testid="editor-live-preview"
          className="min-h-0 flex-1 overflow-y-auto bg-[var(--studio-bg-stage)] p-5 pb-10"
        >
          {isSvgFile && safeSvgDataUrl ? (
            <div className="studio-glass-card mx-auto max-w-4xl overflow-hidden rounded-2xl p-5">
              <div className="mb-3 flex items-center justify-between text-xs text-[var(--studio-text-muted)]">
                <span className="truncate font-mono">{activeFile.path}</span>
                <span className="shrink-0 rounded bg-[var(--studio-success-soft)] px-2 py-0.5 font-mono text-[10.5px] text-[var(--studio-success-text)]">
                  SVG Live Preview
                </span>
              </div>
              <div className="studio-code-well flex min-h-[280px] items-center justify-center rounded-xl p-4">
                <img
                  src={safeSvgDataUrl}
                  alt={activeFile.path}
                  className="max-h-[480px] max-w-full object-contain"
                />
              </div>
            </div>
          ) : isMarkdownFile ? (
            <div className="studio-glass-card mx-auto max-w-4xl space-y-3 rounded-2xl p-6 text-sm leading-relaxed text-[var(--studio-text-primary)]">
              {parseMarkdownBlocks(activeFile.content).map((block, bIdx) => {
                if (block.kind === 'math') {
                  return <DisplayMathBlock key={`pm-${bIdx}`} tex={block.tex} />;
                }
                if (block.kind === 'code') {
                  const lang = block.lang.trim().toLowerCase();
                  if (lang === 'mermaid') {
                    return <MermaidDiagramCard key={`pc-${bIdx}`} code={block.code} />;
                  }
                  if (lang === 'html' || lang === 'svg') {
                    return (
                      <HtmlSandboxPreviewCard
                        key={`pc-${bIdx}`}
                        code={block.code}
                        title={lang.toUpperCase()}
                      />
                    );
                  }
                  return (
                    <pre
                      key={`pc-${bIdx}`}
                      className="studio-code-well overflow-x-auto rounded-lg px-3.5 py-2.5 font-mono text-[12px] text-[#E2E8F4]"
                    >
                      <code>{block.code}</code>
                    </pre>
                  );
                }
                return (
                  <div key={`pt-${bIdx}`} className="space-y-2">
                    {block.text.split('\n').map((line, lIdx) => {
                      const trimmed = line.trim();
                      if (!trimmed) return <div key={lIdx} className="h-1" />;
                      if (trimmed.startsWith('# ')) {
                        return (
                          <h1 key={lIdx} className="text-xl font-semibold tracking-tight text-[var(--studio-text-primary)]">
                            <InlineMarkdownWithMath text={trimmed.slice(2)} />
                          </h1>
                        );
                      }
                      if (trimmed.startsWith('## ')) {
                        return (
                          <h2 key={lIdx} className="pt-2 text-base font-semibold text-[var(--studio-text-primary)]">
                            <InlineMarkdownWithMath text={trimmed.slice(3)} />
                          </h2>
                        );
                      }
                      if (trimmed.startsWith('### ')) {
                        return (
                          <h3 key={lIdx} className="pt-1 text-sm font-semibold text-[var(--studio-accent-ink)]">
                            <InlineMarkdownWithMath text={trimmed.slice(4)} />
                          </h3>
                        );
                      }
                      if (/^[-*]\s+/.test(trimmed)) {
                        return (
                          <div key={lIdx} className="flex items-start gap-2 pl-2 text-[13.5px]">
                            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--studio-accent)]" />
                            <span>
                              <InlineMarkdownWithMath text={trimmed.replace(/^[-*]\s+/, '')} />
                            </span>
                          </div>
                        );
                      }
                      return (
                        <p key={lIdx} className="text-[13.5px] text-[var(--studio-text-secondary)]">
                          <InlineMarkdownWithMath text={line} />
                        </p>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          ) : (
            <HtmlSandboxPreviewCard
              code={activeFile.content}
              title={activeFile.path}
              heightClass="h-[520px]"
              onFixPreviewError={
                onAskAboutSelection
                  ? ({ title, errors }) =>
                      onAskAboutSelection({
                        path: activeFile.path,
                        startLine: 1,
                        endLine: Math.min(20, lineCount),
                        selectedText: activeFile.content.slice(0, 1800),
                        instruction: `Fix runtime preview error(s) in ${title}:\n${errors.map((e) => `- ${e}`).join('\n')}`,
                        mode: 'agent',
                      })
                  : undefined
              }
            />
          )}
        </div>
      ) : (
        <div className="studio-code-well relative flex min-h-0 flex-1 overflow-hidden">
          {findOpen && activeFile && (
            <div
              data-testid="editor-find-bar"
              className="studio-glass-modal absolute top-2.5 right-4 z-30 flex max-w-[calc(100%-2rem)] flex-col gap-1.5 rounded-xl px-2.5 py-2"
            >
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setFindReplaceOpen((v) => !v)}
                  title="Toggle Replace (⌘H)"
                  aria-label="Toggle replace row"
                  className="rounded p-1 text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                >
                  {findReplaceOpen ? (
                    <ChevronDown className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5" />
                  )}
                </button>
                <Search className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-subtle)]" />
                <input
                  ref={findInputRef}
                  type="text"
                  value={findQuery}
                  onChange={(e) => {
                    findHasJumpedRef.current = false;
                    setFindQuery(e.target.value);
                    setFindMatchIdx(0);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Escape') {
                      e.preventDefault();
                      setFindOpen(false);
                      setHighlightedLine(null);
    setHighlightedEndLine(null);
    setActiveHunkIdx(0);
                      window.requestAnimationFrame(() => textareaRef.current?.focus());
                    } else if (e.key === 'Enter') {
                      e.preventDefault();
                      if (findMatches.length === 0) return;
                      if (!findHasJumpedRef.current) {
                        jumpToFindMatch(0);
                      } else {
                        jumpToFindMatch(findMatchIdx + (e.shiftKey ? -1 : 1));
                      }
                    }
                  }}
                  placeholder="Find in file…"
                  aria-label="Find in file"
                  className="w-36 rounded-md bg-[var(--studio-bg-input)] px-2 py-0.5 text-xs text-[var(--studio-text-primary)] placeholder-[var(--studio-text-subtle)] focus:outline-none sm:w-44"
                />
                <button
                  type="button"
                  onClick={() => {
                    findHasJumpedRef.current = false;
                    setFindMatchCase((v) => !v);
                  }}
                  aria-pressed={findMatchCase}
                  title="Match Case"
                  className={`rounded p-1 transition-colors cursor-pointer ${
                    findMatchCase
                      ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-ink)]'
                      : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  <CaseSensitive className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    findHasJumpedRef.current = false;
                    setFindRegex((v) => !v);
                  }}
                  aria-pressed={findRegex}
                  title="Use Regular Expression"
                  className={`rounded p-1 transition-colors cursor-pointer ${
                    findRegex
                      ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-ink)]'
                      : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  <Regex className="h-3.5 w-3.5" />
                </button>
                <span className="min-w-[34px] text-center font-mono text-[10.5px] tabular-nums text-[var(--studio-text-muted)]">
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
                  className="rounded p-1 text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] disabled:opacity-35 cursor-pointer"
                >
                  <ChevronUp className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  disabled={findMatches.length === 0}
                  onClick={() => jumpToFindMatch(findMatchIdx + 1)}
                  aria-label="Next match"
                  className="rounded p-1 text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] disabled:opacity-35 cursor-pointer"
                >
                  <ChevronDown className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setFindOpen(false);
                    setHighlightedLine(null);
    setHighlightedEndLine(null);
    setActiveHunkIdx(0);
                    window.requestAnimationFrame(() => textareaRef.current?.focus());
                  }}
                  aria-label="Close find"
                  className="rounded p-1 text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              {findSearchResult.error && (
                <div className="px-1 font-mono text-[10px] text-[var(--studio-danger-text)]">
                  Regex error: {findSearchResult.error}
                </div>
              )}
              {findReplaceOpen && (
                <div className="flex items-center gap-1 border-t border-[var(--studio-border-hairline)] pt-1.5">
                  <Replace className="ml-1 h-3.5 w-3.5 shrink-0 text-[var(--studio-text-subtle)]" />
                  <input
                    type="text"
                    data-testid="editor-replace-input"
                    value={replaceQuery}
                    onChange={(e) => setReplaceQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Escape') {
                        e.preventDefault();
                        setFindOpen(false);
                        window.requestAnimationFrame(() => textareaRef.current?.focus());
                      } else if (e.key === 'Enter') {
                        e.preventDefault();
                        handleReplaceSingle();
                      }
                    }}
                    placeholder="Replace with…"
                    aria-label="Replace in file"
                    className="min-w-0 flex-1 rounded border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2 py-0.5 text-xs text-[var(--studio-text-primary)] placeholder-[var(--studio-text-subtle)] focus:border-[var(--studio-accent)] focus:outline-none"
                  />
                  <button
                    type="button"
                    data-testid="editor-replace-one-btn"
                    disabled={findMatches.length === 0 || Boolean(findSearchResult.error)}
                    onClick={handleReplaceSingle}
                    className="rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2 py-0.5 text-[10.5px] text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-active)] disabled:opacity-35 cursor-pointer"
                  >
                    Replace
                  </button>
                  <button
                    type="button"
                    data-testid="editor-replace-all-btn"
                    disabled={findMatches.length === 0 || Boolean(findSearchResult.error)}
                    onClick={handleReplaceAllInFile}
                    className="rounded-md bg-[var(--studio-accent-soft)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--studio-accent-ink)] hover:brightness-110 disabled:opacity-35 cursor-pointer"
                  >
                    All
                  </button>
                </div>
              )}
            </div>
          )}
          {goToLineOpen && activeFile && (
            <form
              ref={goToLineRef}
              data-testid="editor-goto-line-bar"
              onSubmit={(e) => {
                e.preventDefault();
                const parsed = Number(goToLineDraft.trim());
                if (Number.isFinite(parsed) && parsed >= 1) {
                  jumpToLineNumber(Math.floor(parsed));
                }
                setGoToLineOpen(false);
              }}
              className="studio-glass-modal absolute top-3 left-1/2 z-30 flex -translate-x-1/2 items-center gap-2 rounded-xl px-3 py-1.5"
            >
              <span className="font-mono text-[11px] text-[var(--studio-accent-ink)]">Go to Line:</span>
              <input
                ref={goToLineInputRef}
                type="number"
                min={1}
                max={Math.max(1, lineCount)}
                value={goToLineDraft}
                onChange={(e) => setGoToLineDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') {
                    e.preventDefault();
                    setGoToLineOpen(false);
                  }
                }}
                aria-label="Go to line number"
                className="w-20 rounded border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2 py-0.5 font-mono text-xs text-[var(--studio-text-primary)] focus:border-[var(--studio-accent)] focus:outline-none"
              />
              <span className="font-mono text-[10.5px] text-[var(--studio-text-subtle)]">/ {lineCount}</span>
              <button
                type="submit"
                className="rounded-md bg-[var(--studio-accent)] px-2 py-0.5 text-[11px] font-medium text-white hover:brightness-110 cursor-pointer"
              >
                Jump
              </button>
              <button
                type="button"
                onClick={() => setGoToLineOpen(false)}
                aria-label="Close go to line"
                className="rounded p-0.5 text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </form>
          )}
          {inlineAskOpen && activeFile && onAskAboutSelection && (
            <div
              ref={inlineAskRef}
              data-testid="editor-inline-ask-bar"
              className="studio-glass-modal absolute top-3 left-1/2 z-30 w-[min(560px,92%)] -translate-x-1/2 rounded-2xl border border-[var(--studio-accent)]/30 p-2.5"
            >
              <div className="mb-1.5 flex items-center justify-between gap-2 px-1 text-[11px]">
                <span className="flex items-center gap-1.5 font-mono text-[var(--studio-accent-ink)]">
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
                  className="rounded p-0.5 text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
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
                  className="min-w-[200px] flex-1 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] placeholder-[var(--studio-text-subtle)] focus:border-[var(--studio-accent)] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={!inlineAskDraft.trim()}
                  className="rounded-lg bg-[var(--studio-accent)] px-2.5 py-1.5 text-[11px] font-medium text-white hover:brightness-110 disabled:opacity-40 cursor-pointer"
                >
                  Edit
                </button>
                <button
                  type="button"
                  disabled={!inlineAskDraft.trim()}
                  onClick={() => submitInlineAsk('plan')}
                  className="rounded-lg border border-emerald-500/30 bg-[var(--studio-success-soft)] px-2.5 py-1.5 text-[11px] font-medium text-[var(--studio-success-text)] hover:brightness-110 disabled:opacity-40 cursor-pointer"
                >
                  Plan
                </button>
                <button
                  type="button"
                  disabled={!inlineAskDraft.trim()}
                  onClick={() => submitInlineAsk('ask')}
                  className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2.5 py-1.5 text-[11px] font-medium text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-active)] disabled:opacity-40 cursor-pointer"
                >
                  Ask
                </button>
              </form>
            </div>
          )}
          {!inlineAskOpen &&
            !findOpen &&
            !goToLineOpen &&
            !commentPopover &&
            activeFile &&
            onAskAboutSelection &&
            selectionRange?.hasSelection && (
              <div
                data-testid="editor-selection-pill"
                className="studio-popover-in studio-glass-modal absolute top-2.5 right-4 z-20 flex items-center gap-1 rounded-xl border border-[var(--studio-accent)]/35 px-2 py-1 text-[11px]"
              >
                <span className="px-1 font-mono text-[10px] text-[var(--studio-accent-ink)]">
                  L{selectionRange.startLine}
                  {selectionRange.endLine > selectionRange.startLine ? `–${selectionRange.endLine}` : ''}
                </span>
                <button
                  type="button"
                  onClick={() =>
                    onAskAboutSelection({
                      path: activeFile.path,
                      startLine: selectionRange.startLine,
                      endLine: selectionRange.endLine,
                      selectedText: selectionRange.selectedText,
                      instruction: '',
                      mode: 'agent',
                      autoSend: false,
                    })
                  }
                  className="rounded-lg bg-[var(--studio-accent)] px-2 py-0.5 font-medium text-white hover:brightness-110 cursor-pointer"
                >
                  Ask Agent (⌘L)
                </button>
                <button
                  type="button"
                  onClick={openInlineAsk}
                  className="rounded-lg px-2 py-0.5 text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                >
                  Edit (⌘I)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    onAskAboutSelection({
                      path: activeFile.path,
                      startLine: selectionRange.startLine,
                      endLine: selectionRange.endLine,
                      selectedText: selectionRange.selectedText,
                      instruction: `Explain concisely how lines ${selectionRange.startLine}-${selectionRange.endLine} of ${activeFile.path} work.`,
                      mode: 'ask',
                    })
                  }
                  className="rounded-lg px-2 py-0.5 text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                >
                  Explain
                </button>
              </div>
            )}
          <div
            ref={gutterRef}
            className="w-14 shrink-0 select-none overflow-hidden border-r border-white/[0.06] bg-[var(--studio-code-bg)] pt-4 pb-8 pr-2 pl-1 text-right font-mono text-[12px] leading-6 tabular-nums text-[#59647A]"
          >
            {Array.from({ length: Math.max(1, lineCount) }, (_, i) => {
              const ln = i + 1;
              const isJump =
                highlightedLine !== null &&
                ln >= highlightedLine &&
                ln <= (highlightedEndLine ?? highlightedLine);
              const lineDiags = diagnosticsByLine.get(ln);
              const hasComment = reviewComments.some(
                (c) =>
                  c.path === activeFile?.path &&
                  ln >= c.line &&
                  ln <= (c.endLine ?? c.line)
              );
              return (
                <button
                  key={i}
                  type="button"
                  data-testid={`editor-gutter-line-${ln}`}
                  onClick={() => {
                    if (!activeFile || !onAddReviewComment) return;
                    const lines = activeFile.content.split('\n');
                    setCommentPopover({
                      line: ln,
                      excerpt: lines[ln - 1]?.trim().slice(0, 80) || '',
                    });
                    setCommentDraft('');
                  }}
                  title={
                    lineDiags
                      ? lineDiags.map((d) => d.message).join(' | ')
                      : onAddReviewComment
                        ? `Click line ${ln} to add inline review comment`
                        : undefined
                  }
                  className={`group/ln flex w-full items-center justify-end gap-1 rounded px-0.5 transition-colors hover:bg-white/[0.06] hover:text-[#93C5FD] ${
                    isJump ? 'bg-[#38BDF8]/25 font-semibold text-[#93C5FD]' : ''
                  } ${onAddReviewComment ? 'cursor-pointer' : ''}`}
                >
                  {lineDiags && (
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                        lineDiags.some((d) => d.severity === 'error') ? 'bg-rose-400' : 'bg-amber-400'
                      }`}
                    />
                  )}
                  {hasComment && (
                    <span
                      title="Has review comment"
                      className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#38BDF8]"
                    />
                  )}
                  <span>{ln}</span>
                </button>
              );
            })}
          </div>

          <div className="relative min-h-0 flex-1 overflow-hidden">
            {/* Synchronized Pure-React Syntax Highlight Backdrop */}
            <pre
              ref={highlightRef}
              aria-hidden="true"
              className={`pointer-events-none select-none absolute inset-0 m-0 overflow-hidden px-5 pt-4 pb-8 font-mono text-[13px] leading-6 ${
                wrapLines ? 'whitespace-pre-wrap break-words' : 'whitespace-pre'
              }`}
            >
              {highlightedTokenLines.map((tokens, lineIdx) => {
                const ln = lineIdx + 1;
                const isJump =
                  highlightedLine !== null &&
                  ln >= highlightedLine &&
                  ln <= (highlightedEndLine ?? highlightedLine);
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
              className={`relative z-10 h-full w-full resize-none overflow-auto bg-transparent px-5 pt-4 pb-8 font-mono text-[13px] leading-6 text-transparent caret-[#38BDF8] selection:bg-[#38BDF8]/25 focus:outline-none ${
                wrapLines ? 'whitespace-pre-wrap break-words' : 'whitespace-pre'
              }`}
            />
          </div>
        </div>
      )}

      {/* Inline Review Comment Popover */}
      {activeFile && commentPopover && onAddReviewComment && (
        <form
          ref={commentPopoverRef}
          data-testid="editor-line-comment-popover"
          onSubmit={(e) => {
            e.preventDefault();
            const trimmed = commentDraft.trim();
            if (!trimmed) return;
            onAddReviewComment({
              path: activeFile.path,
              line: commentPopover.line,
              endLine: commentPopover.endLine,
              excerpt: commentPopover.excerpt,
              text: trimmed,
            });
            setCommentDraft('');
            setCommentPopover(null);
          }}
          className="studio-glass-modal absolute top-14 right-4 z-40 w-[min(380px,calc(100%-2rem))] rounded-2xl border border-[var(--studio-accent)]/35 p-3"
        >
          <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px]">
            <span className="flex items-center gap-1.5 font-mono text-[var(--studio-accent-ink)]">
              <MessageSquarePlus className="h-3.5 w-3.5" />
              <span>
                {activeFile.path.split('/').pop()}:L{commentPopover.line}
                {commentPopover.endLine && commentPopover.endLine > commentPopover.line
                  ? `-L${commentPopover.endLine}`
                  : ''}
              </span>
            </span>
            <button
              type="button"
              onClick={() => setCommentPopover(null)}
              aria-label="Cancel inline review comment"
              className="rounded p-0.5 text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          {commentPopover.excerpt && (
            <div className="mb-2 truncate rounded-lg border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] px-2 py-1 font-mono text-[10.5px] text-[var(--studio-text-muted)]">
              {commentPopover.excerpt}
            </div>
          )}
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              value={commentDraft}
              onChange={(e) => setCommentDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Escape') {
                  e.preventDefault();
                  setCommentPopover(null);
                }
              }}
              placeholder="Leave a review note for the Agent…"
              aria-label="Inline review comment text"
              autoFocus
              className="min-w-0 flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 text-xs text-[var(--studio-text-primary)] placeholder-[var(--studio-text-subtle)] focus:border-[var(--studio-accent)] focus:outline-none"
            />
            <button
              type="submit"
              disabled={!commentDraft.trim()}
              data-testid="editor-add-comment-submit"
              className="rounded-lg bg-[var(--studio-accent)] px-2.5 py-1.5 text-xs font-semibold text-white hover:brightness-110 disabled:opacity-40 cursor-pointer"
            >
              Add
            </button>
          </div>
        </form>
      )}

      {/* Floating Queued Review Comments Pill */}
      {reviewComments.length > 0 && (
        <div
          ref={reviewPillRef}
          data-testid="review-comments-pill"
          className="absolute right-4 bottom-10 z-30 flex flex-col items-end gap-2"
        >
          {reviewPillOpen && (
            <div className="studio-glass-modal w-[min(360px,calc(100vw-3rem))] overflow-hidden rounded-2xl">
              <div className="flex items-center justify-between border-b border-[var(--studio-border-hairline)] px-3 py-2 text-[11px]">
                <span className="font-medium text-[var(--studio-text-primary)]">
                  Queued Review Comments ({reviewComments.length})
                </span>
                {onClearReviewComments && (
                  <button
                    type="button"
                    onClick={() => {
                      onClearReviewComments();
                      setReviewPillOpen(false);
                    }}
                    className="text-[10.5px] text-[var(--studio-text-muted)] hover:text-[var(--studio-danger-text)] cursor-pointer"
                  >
                    Clear all
                  </button>
                )}
              </div>
              <div className="max-h-48 space-y-1.5 overflow-y-auto p-2.5">
                {reviewComments.map((c) => (
                  <div
                    key={c.id}
                    className="flex items-start justify-between gap-2 rounded-xl border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] px-2.5 py-1.5 text-[11px]"
                  >
                    <button
                      type="button"
                      onClick={() => {
                        if (activeFile?.path === c.path) {
                          jumpToLineNumber(c.line);
                        } else {
                          pendingCrossFileJumpRef.current = { path: c.path, line: c.line };
                          onSelectTab(c.path);
                        }
                        setReviewPillOpen(false);
                      }}
                      className="min-w-0 flex-1 text-left cursor-pointer"
                    >
                      <div className="font-mono text-[10px] text-[var(--studio-accent-ink)]">
                        {c.path.split('/').pop()}:L{c.line}
                        {c.endLine && c.endLine > c.line ? `-L${c.endLine}` : ''}
                      </div>
                      <div className="mt-0.5 break-words text-[var(--studio-text-primary)]">{c.text}</div>
                    </button>
                    {onRemoveReviewComment && (
                      <button
                        type="button"
                        onClick={() => onRemoveReviewComment(c.id)}
                        aria-label="Delete review comment"
                        className="shrink-0 rounded p-0.5 text-[var(--studio-text-subtle)] hover:text-[var(--studio-danger-text)] cursor-pointer"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="studio-glass-modal flex items-center gap-1 rounded-full border border-[var(--studio-accent)]/35 p-1">
            <button
              type="button"
              onClick={() => setReviewPillOpen((v) => !v)}
              className="flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
            >
              <MessageSquarePlus className="h-3.5 w-3.5 text-[var(--studio-accent-ink)]" />
              <span>
                {reviewComments.length} comment{reviewComments.length === 1 ? '' : 's'}
              </span>
            </button>
            {onSubmitReviewComments && (
              <button
                type="button"
                data-testid="submit-review-comments-btn"
                onClick={() => {
                  setReviewPillOpen(false);
                  onSubmitReviewComments();
                }}
                className="flex items-center gap-1 rounded-full bg-[var(--studio-accent)] px-3 py-1 text-[11px] font-semibold text-white hover:brightness-110 cursor-pointer"
              >
                <SendHorizontal className="h-3 w-3" />
                <span>Submit to Agent</span>
              </button>
            )}
          </div>
        </div>
      )}

      {/* Collapsible Live Problems Strip */}
      {activeFile && problemsOpen && (
        <div
          data-testid="editor-problems-panel"
          className="studio-glass-bar flex max-h-36 shrink-0 flex-col border-t border-[var(--studio-border-hairline)]"
        >
          <div className="flex items-center justify-between border-b border-[var(--studio-border-hairline)] px-3 py-1.5 text-[11px]">
            <span className="flex min-w-0 items-center gap-1.5 font-medium text-[var(--studio-text-primary)]">
              {diagnostics.length > 0 ? (
                <AlertCircle className="h-3.5 w-3.5 shrink-0 text-[var(--studio-danger-text)]" />
              ) : (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
              )}
              <span className="truncate">
                Problems ({diagnostics.length}) — {activeFile.path}
              </span>
            </span>
            <div className="flex shrink-0 items-center gap-2">
              {diagnostics.length > 0 && onAskAboutSelection && (
                <button
                  type="button"
                  data-testid="editor-fix-problems-btn"
                  onClick={() => {
                    const first = diagnostics[0];
                    const diagLines = diagnostics
                      .slice(0, 6)
                      .map((d) => `- L${d.line}:C${d.col} [${d.source}] ${d.message}`)
                      .join('\n');
                    onAskAboutSelection({
                      path: activeFile.path,
                      startLine: first.line,
                      endLine: diagnostics[diagnostics.length - 1]?.line ?? first.line,
                      selectedText: activeFile.content.slice(0, 1800),
                      instruction: `Fix these ${diagnostics.length} diagnostic issue(s) in ${activeFile.path}:\n${diagLines}`,
                      mode: 'agent',
                    });
                  }}
                  className="flex items-center gap-1 rounded-md border border-[var(--studio-accent)]/35 bg-[var(--studio-accent-soft)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--studio-accent-ink)] hover:brightness-110 cursor-pointer"
                >
                  <Sparkles className="h-3 w-3" />
                  <span>Fix with Agent</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => setProblemsOpen(false)}
                aria-label="Close problems panel"
                className="rounded p-0.5 text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto px-2 py-1">
            {diagnostics.length === 0 ? (
              <div className="flex items-center gap-1.5 px-2 py-1 text-[11px] text-[var(--studio-text-muted)]">
                <CheckCircle2 className="h-3.5 w-3.5 text-[var(--studio-success-text)]" />
                <span>No syntax or delimiter issues detected in {activeFile.path}.</span>
              </div>
            ) : (
              diagnostics.map((d, idx) => (
                <button
                  key={`${d.line}-${d.col}-${idx}`}
                  type="button"
                  onClick={() => jumpToLineNumber(d.line)}
                  className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1 text-left font-mono text-[11px] text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                >
                  <span className="flex min-w-0 items-center gap-1.5 truncate">
                    {d.severity === 'error' ? (
                      <AlertCircle className="h-3.5 w-3.5 shrink-0 text-[var(--studio-danger-text)]" />
                    ) : (
                      <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-[var(--studio-warning-text)]" />
                    )}
                    <span className="truncate">{d.message}</span>
                  </span>
                  <span className="shrink-0 tabular-nums text-[10.5px] text-[var(--studio-text-muted)]">
                    Ln {d.line}, Col {d.col}
                  </span>
                </button>
              ))
            )}
          </div>
        </div>
      )}

      {/* Sleek IDE Bottom Status Bar */}
      {activeFile && (
        <div
          data-testid="editor-status-bar"
          className="studio-glass-bar flex h-7 shrink-0 items-center justify-between gap-3 border-t border-[var(--studio-border-hairline)] px-3 font-mono text-[11px] text-[var(--studio-text-muted)]"
        >
          <div className="flex min-w-0 items-center gap-2 truncate">
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                activeFile.modified ? 'bg-amber-400' : 'bg-emerald-400/75'
              }`}
            />
            <button
              type="button"
              data-testid="editor-problems-btn"
              onClick={() => setProblemsOpen((v) => !v)}
              title="Toggle Problems Panel"
              className={`flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 transition-colors cursor-pointer ${
                diagnostics.length > 0
                  ? 'bg-[var(--studio-danger-soft)] text-[var(--studio-danger-text)] hover:brightness-110'
                  : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              {diagnostics.length > 0 ? (
                <AlertCircle className="h-3 w-3" />
              ) : (
                <CheckCircle2 className="h-3 w-3 text-[var(--studio-text-subtle)]" />
              )}
              <span>
                {diagnostics.length === 0
                  ? '0'
                  : `${diagnostics.length} ${diagnostics.length === 1 ? 'problem' : 'problems'}`}
              </span>
            </button>
          </div>
          <div className="flex shrink-0 items-center gap-3 tabular-nums">
            <button
              type="button"
              data-testid="editor-goto-line-btn"
              onClick={openGoToLine}
              title="Go to Line (⌃G)"
              className="rounded px-1 py-0.5 transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
            >
              Ln {cursorPos.line}, Col {cursorPos.col}
            </button>
            <span className="hidden sm:inline">{lineCount} lines</span>
            <span className="hidden md:inline">Spaces: 2</span>
            <span className="hidden md:inline">UTF-8</span>
            <span className="uppercase text-[var(--studio-text-secondary)]">
              {activeFile.path.split('.').pop() || activeFile.language}
            </span>
            <button
              type="button"
              onClick={() => setWrapLines((w) => !w)}
              aria-pressed={wrapLines}
              title="Toggle word wrap"
              className={`flex items-center gap-1 rounded px-1.5 py-0.5 transition-colors cursor-pointer ${
                wrapLines
                  ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-ink)]'
                  : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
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

