import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AtSign,
  CaseSensitive,
  ChevronDown,
  ChevronRight,
  Database,
  Download,
  FileCode2,
  FileDiff,
  FileText,
  Folder,
  FolderInput,
  FolderOpen,
  GitBranch,
  Github,
  Pencil,
  Plus,
  RefreshCw,
  Replace,
  RotateCcw,
  Search,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { WorkspaceFile } from '../engine/d11Runtime';
import {
  buildFileTree,
  computeWorkspaceReplacements,
  FileTreeNode,
} from '../engine/editorIdeHelpers';
import { CliffordFactEntry } from '../engine/reads';
import { LocalFolderSyncMode } from '../engine/localFolderBridge';
import { searchWorkspaceContent } from '../engine/projectRulesAndWorkflows';

export type ExplorerTab = 'files' | 'search' | 'changes';

interface CursorExplorerProps {
  files: readonly WorkspaceFile[];
  activeFilePath: string;
  attachedPaths: readonly string[];
  cliffordFacts: readonly CliffordFactEntry[];
  onSelectFile: (path: string) => void;
  onSelectFileAtLine?: (path: string, line?: number, openDiff?: boolean) => void;
  onToggleAttachFile: (path: string) => void;
  onCreateFile: (path: string) => void;
  onDeleteFile?: (path: string) => void;
  onRenameFile?: (oldPath: string, newPath: string) => void;
  explorerTab?: ExplorerTab;
  onChangeExplorerTab?: (tab: ExplorerTab) => void;
  searchFocusNonce?: number;
  modifiedPaths?: readonly string[];
  onRevertFile?: (path: string) => void;
  localFolderName?: string | null;
  localFolderMode?: LocalFolderSyncMode | null;
  localImportNotice?: string | null;
  onClearLocalImportNotice?: () => void;
  onOpenLocalFolder?: () => void;
  onUploadLocalFiles?: () => void;
  onDownloadActiveFile?: () => void;
  onRefreshLocalFolder?: () => void;
  onDetachLocalFolder?: () => void;
  githubRepoLabel?: string | null;
  githubBranch?: string | null;
  githubConnected?: boolean;
  onOpenGitHubSettings?: () => void;
  onCreateGitHubBranch?: (
    branch: string,
    fromBranch?: string
  ) => Promise<{ ok: boolean; message: string; branch?: string }>;
  onPushGitHubRepo?: (
    message: string,
    branch?: string
  ) => Promise<{ ok: boolean; message: string; commitUrl?: string; branch?: string }>;
  onReplaceAcrossFiles?: (
    updates: ReadonlyArray<{ path: string; nextContent: string }>,
    summary: string
  ) => void;
  widthPx?: number;
  embedded?: boolean;
}

export function CursorExplorer({
  files,
  activeFilePath,
  attachedPaths,
  cliffordFacts,
  onSelectFile,
  onSelectFileAtLine,
  onToggleAttachFile,
  onCreateFile,
  onDeleteFile,
  onRenameFile,
  explorerTab,
  onChangeExplorerTab,
  searchFocusNonce = 0,
  modifiedPaths = [],
  onRevertFile,
  localFolderName,
  localFolderMode,
  localImportNotice,
  onClearLocalImportNotice,
  onOpenLocalFolder,
  onUploadLocalFiles,
  onDownloadActiveFile,
  onRefreshLocalFolder,
  onDetachLocalFolder,
  githubRepoLabel,
  githubBranch,
  githubConnected,
  onOpenGitHubSettings,
  onCreateGitHubBranch,
  onPushGitHubRepo,
  onReplaceAcrossFiles,
  widthPx,
  embedded = false,
}: CursorExplorerProps) {
  const [internalTab, setInternalTab] = useState<ExplorerTab>('files');
  const activeTab = explorerTab ?? internalTab;
  const setTab = (next: ExplorerTab) => {
    setInternalTab(next);
    onChangeExplorerTab?.(next);
  };

  const [search, setSearch] = useState('');
  const [contentQuery, setContentQuery] = useState('');
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (searchFocusNonce <= 0 || activeTab !== 'search') return;
    const id = window.requestAnimationFrame(() => {
      searchInputRef.current?.focus();
      searchInputRef.current?.select();
    });
    return () => window.cancelAnimationFrame(id);
  }, [activeTab, searchFocusNonce]);
  const [workspaceReplaceOpen, setWorkspaceReplaceOpen] = useState(false);
  const [workspaceReplaceQuery, setWorkspaceReplaceQuery] = useState('');
  const [searchMatchCase, setSearchMatchCase] = useState(false);
  const [searchRegex, setSearchRegex] = useState(false);
  const [creating, setCreating] = useState(false);
  const [newPath, setNewPath] = useState('src/engine/custom_kernel.ts');
  const [renamingPath, setRenamingPath] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const [showClifford, setShowClifford] = useState(false);
  const [gitCommitMsg, setGitCommitMsg] = useState('');
  const [gitNewBranch, setGitNewBranch] = useState('');
  const [isCreatingBranch, setIsCreatingBranch] = useState(false);
  const [isPushingGit, setIsPushingGit] = useState(false);
  const [gitFeedback, setGitFeedback] = useState<{ ok: boolean; text: string } | null>(null);
  const [openFolders, setOpenFolders] = useState<Record<string, boolean>>({
    src: true,
    'src/engine': true,
    crates: true,
    'crates/uor-r4-core': true,
    'crates/uor-r4-core/src': true,
    '.agent': true,
    '.agent/rules': true,
    '.agent/workflows': true,
  });

  const filteredFiles = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return files;
    return files.filter((f) => f.path.toLowerCase().includes(q));
  }, [files, search]);

  const fileTree = useMemo(() => buildFileTree(filteredFiles), [filteredFiles]);

  const regexError = useMemo(() => {
    if (activeTab !== 'search' || !searchRegex || !contentQuery.trim()) return undefined;
    try {
      new RegExp(contentQuery, searchMatchCase ? 'g' : 'gi');
      return undefined;
    } catch (err) {
      return err instanceof Error ? err.message : 'Invalid regular expression';
    }
  }, [activeTab, searchRegex, contentQuery, searchMatchCase]);

  const contentMatches = useMemo(() => {
    if (activeTab !== 'search' || !contentQuery.trim() || regexError) return [];
    return searchWorkspaceContent(files, contentQuery, {
      caseSensitive: searchMatchCase,
      useRegex: searchRegex,
      maxMatches: 80,
    });
  }, [activeTab, contentQuery, files, searchMatchCase, searchRegex, regexError]);

  const replacePreview = useMemo(() => {
    if (activeTab !== 'search' || !workspaceReplaceOpen || !contentQuery.trim()) {
      return { totalMatches: 0, affectedFiles: [], error: undefined as string | undefined };
    }
    return computeWorkspaceReplacements(files, contentQuery, workspaceReplaceQuery, {
      matchCase: searchMatchCase,
      useRegex: searchRegex,
    });
  }, [activeTab, contentQuery, files, searchMatchCase, searchRegex, workspaceReplaceOpen, workspaceReplaceQuery]);

  const changedFiles = useMemo(() => {
    const set = new Set(modifiedPaths);
    return files.filter((f) => f.modified || set.has(f.path));
  }, [files, modifiedPaths]);

  const toggleFolder = (dir: string) => {
    setOpenFolders((prev) => ({ ...prev, [dir]: !(prev[dir] ?? true) }));
  };

  const handleCreateSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = newPath.trim().replace(/^\/+/, '');
    if (!cleaned) return;
    onCreateFile(cleaned);
    setCreating(false);
    setNewPath('src/engine/new_mechanism.ts');
  };

  const handleRenameSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!renamingPath || !onRenameFile) {
      setRenamingPath(null);
      return;
    }
    const cleaned = renameDraft.trim().replace(/^\/+/, '');
    if (cleaned && cleaned !== renamingPath) {
      onRenameFile(renamingPath, cleaned);
    }
    setRenamingPath(null);
  };

  const fileIconColor = (path: string, language: WorkspaceFile['language']) => {
    const lower = path.toLowerCase();
    if (lower.endsWith('.py')) return 'text-[var(--studio-warning)]';
    if (lower.endsWith('.rs') || language === 'rust') return 'text-[var(--studio-danger)]';
    if (lower.endsWith('.json') || language === 'json') return 'text-[var(--studio-success)]';
    if (lower.endsWith('.sh')) return 'text-[var(--studio-success)]';
    if (lower.endsWith('.js') || lower.endsWith('.mjs')) return 'text-[var(--studio-warning)]';
    if (lower.endsWith('.md') || language === 'markdown') return 'text-[var(--studio-text-muted)]';
    return 'text-[var(--studio-accent)]';
  };

  const renderTreeNodes = (nodes: readonly FileTreeNode<WorkspaceFile>[], depth = 0) =>
    nodes.map((node) => {
      if (node.kind === 'folder') {
        const isOpen = search.trim() ? true : (openFolders[node.fullPath] ?? true);
        return (
          <div key={node.id} className="mb-0.5">
            <div
              style={{ paddingLeft: `${depth * 9 + 4}px` }}
              className="group/folder flex items-center justify-between rounded-md pr-1 transition-colors hover:bg-[var(--studio-bg-hover)]"
            >
              <button
                type="button"
                onClick={() => toggleFolder(node.fullPath)}
                aria-expanded={isOpen}
                className="flex min-w-0 flex-1 cursor-pointer items-center gap-1.5 py-1 text-left text-[12px] font-medium text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]"
              >
                {isOpen ? (
                  <ChevronDown strokeWidth={1.65} className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
                ) : (
                  <ChevronRight strokeWidth={1.65} className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
                )}
                {isOpen ? (
                  <FolderOpen strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                ) : (
                  <Folder strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                )}
                <span className="truncate">{node.name}</span>
                {!isOpen && node.hasModifiedDescendant && (
                  <span
                    className="ml-1 h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--studio-warning)]"
                    title="Contains modified files"
                  />
                )}
              </button>
              <button
                type="button"
                onClick={() => {
                  setOpenFolders((prev) => ({ ...prev, [node.fullPath]: true }));
                  setNewPath(`${node.fullPath}/new_file.ts`);
                  setCreating(true);
                }}
                title={`New file in ${node.fullPath}/`}
                aria-label={`New file in ${node.name}`}
                className="flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded text-[var(--studio-text-muted)] opacity-0 transition-opacity group-hover/folder:opacity-100 focus-visible:opacity-100 hover:bg-[var(--studio-bg-active)] hover:text-[var(--studio-text-primary)]"
              >
                <Plus className="h-3 w-3" />
              </button>
            </div>
            {isOpen && node.children.length > 0 && (
              <div className="mt-0.5 space-y-0.5">{renderTreeNodes(node.children, depth + 1)}</div>
            )}
          </div>
        );
      }

      const file = node.file!;
      const name = node.name;
      const isActive = file.path === activeFilePath;
      const isAttached = attachedPaths.includes(file.path);
      const isRenaming = renamingPath === file.path;
      return (
        <div
          key={node.id}
          style={{ paddingLeft: `${depth * 9 + 6}px` }}
          className={`group relative flex items-center justify-between rounded-md pr-1 transition-colors ${
            isActive
              ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
              : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
          }`}
        >
          {isActive && (
            <span className="pointer-events-none absolute top-1 bottom-1 left-0 w-[2px] rounded-full bg-[var(--studio-accent)]" />
          )}
          {isRenaming ? (
            <form onSubmit={handleRenameSubmit} className="flex flex-1 items-center gap-1 px-1.5 py-0.5">
              <input
                type="text"
                value={renameDraft}
                onChange={(e) => setRenameDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') {
                    e.preventDefault();
                    setRenamingPath(null);
                  }
                }}
                onBlur={() => setRenamingPath(null)}
                autoFocus
                aria-label={`Rename ${file.path}`}
                className="min-w-0 flex-1 rounded border border-[var(--studio-accent-border)] bg-[var(--studio-bg-input)] px-1.5 py-0.5 font-mono text-[11.5px] text-[var(--studio-text-primary)] focus:outline-none"
              />
            </form>
          ) : (
            <>
              <button
                type="button"
                onClick={() => onSelectFile(file.path)}
                className="flex min-w-0 flex-1 cursor-pointer items-center gap-1.5 px-1.5 py-1 text-left text-xs focus-visible:outline-2 focus-visible:outline-[var(--studio-accent)]"
              >
                {file.language === 'markdown' ? (
                  <FileText className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                ) : (
                  <FileCode2
                    className={`h-3.5 w-3.5 shrink-0 ${fileIconColor(file.path, file.language)}`}
                  />
                )}
                <span className="truncate font-mono text-[12px]">{name}</span>
                {file.modified && (
                  <span
                    title="Modified"
                    className="ml-auto shrink-0 font-mono text-[10px] text-[var(--studio-warning-text)]"
                  >
                    M
                  </span>
                )}
              </button>
              <div className="flex shrink-0 items-center gap-0.5">
                <button
                  type="button"
                  onClick={() => onToggleAttachFile(file.path)}
                  title={
                    isAttached
                      ? `Remove @${name} from chat context`
                      : `Add @${name} to chat context`
                  }
                  aria-label={isAttached ? `Detach ${name} from chat` : `Attach ${name} to chat`}
                  className={`flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded transition-colors ${
                    isAttached
                      ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                      : 'text-[var(--studio-text-muted)] opacity-0 group-hover:opacity-100 focus-visible:opacity-100 hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  <AtSign className="h-3 w-3" />
                </button>
                {onRenameFile && (
                  <button
                    type="button"
                    onClick={() => {
                      setRenamingPath(file.path);
                      setRenameDraft(file.path);
                    }}
                    title={`Rename ${name}`}
                    aria-label={`Rename ${name}`}
                    className="flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded text-[var(--studio-text-muted)] opacity-0 transition-colors group-hover:opacity-100 focus-visible:opacity-100 hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                  >
                    <Pencil className="h-2.5 w-2.5" />
                  </button>
                )}
                {onDeleteFile && files.length > 1 && (
                  <button
                    type="button"
                    onClick={() => onDeleteFile(file.path)}
                    title={`Delete ${name}`}
                    aria-label={`Delete ${name}`}
                    className="flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded text-[var(--studio-text-muted)] opacity-0 transition-colors group-hover:opacity-100 focus-visible:opacity-100 hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger-text)]"
                  >
                    <Trash2 className="h-2.5 w-2.5" />
                  </button>
                )}
              </div>
            </>
          )}
        </div>
      );
    });

  return (
    <aside
      aria-label="Workspace Explorer"
      style={!embedded && widthPx ? { width: `${widthPx}px` } : undefined}
      className={
        embedded
          ? 'flex min-h-0 flex-1 flex-col bg-transparent'
          : `studio-glass-pane flex h-full shrink-0 flex-col border-r border-[var(--studio-border)] ${
              widthPx ? '' : 'w-[248px]'
            }`
      }
    >
      {/* Unified Explorer Tab Switcher + Quick Actions */}
      <div className="flex items-center justify-between gap-1.5 border-b border-[var(--studio-border-hairline)] px-2 py-1.5">
        <div
          role="tablist"
          aria-label="Explorer sections"
          className="grid min-w-0 flex-1 grid-cols-3 rounded-lg bg-[var(--studio-bg-recessed)] p-0.5 text-[11px]"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'files'}
            data-testid="explorer-tab-files"
            onClick={() => setTab('files')}
            className={`cursor-pointer rounded-md py-1 font-medium transition-colors ${
              activeTab === 'files'
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            Tree
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'search'}
            data-testid="explorer-tab-search"
            onClick={() => setTab('search')}
            className={`cursor-pointer rounded-md py-1 font-medium transition-colors ${
              activeTab === 'search'
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            Search
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'changes'}
            data-testid="explorer-tab-changes"
            onClick={() => setTab('changes')}
            className={`flex cursor-pointer items-center justify-center gap-1 rounded-md py-1 font-medium transition-colors ${
              activeTab === 'changes'
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            <span>Git</span>
            {changedFiles.length > 0 && (
              <span className="tabular-nums text-[10px] text-[var(--studio-warning-text)]">
                {changedFiles.length}
              </span>
            )}
          </button>
        </div>

        <div className="flex shrink-0 items-center gap-0.5">
          {onOpenLocalFolder && (
            <button
              type="button"
              onClick={onOpenLocalFolder}
              data-testid="open-local-folder-btn"
              title="Open local PC folder"
              aria-label="Open local PC folder"
              className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
            >
              <FolderInput strokeWidth={1.65} className="h-3.5 w-3.5" />
            </button>
          )}
          {onUploadLocalFiles && (
            <button
              type="button"
              onClick={onUploadLocalFiles}
              data-testid="explorer-upload-files-btn"
              title="Upload files from PC"
              aria-label="Upload files from PC"
              className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
            >
              <Upload strokeWidth={1.65} className="h-3.5 w-3.5" />
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              setTab('files');
              setCreating((v) => !v);
            }}
            title="New file"
            aria-label="Create new workspace file"
            className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
          >
            <Plus strokeWidth={1.65} className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Mounted Local PC Folder / Import Status Bar (only shown when mounted) */}
      {(localFolderName || localImportNotice) && (
        <div className="space-y-1 border-b border-[var(--studio-border-hairline)] px-2 py-1.5 text-[11px]">
          {localFolderName && (
            <div
              data-testid="mounted-local-folder-bar"
              className="flex items-center justify-between gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-1 text-[var(--studio-text-primary)]"
            >
              <span className="flex min-w-0 items-center gap-1.5 truncate text-[11px]">
                <FolderOpen className="h-3 w-3 shrink-0 text-[var(--studio-accent-text)]" />
                <span
                  className="truncate"
                  title={
                    localFolderMode === 'direct-disk'
                      ? `Live disk sync: ${localFolderName}`
                      : `Imported PC folder: ${localFolderName}`
                  }
                >
                  {localFolderName}
                </span>
              </span>
              <div className="flex shrink-0 items-center gap-0.5">
                {localFolderMode === 'direct-disk' && onRefreshLocalFolder && (
                  <button
                    type="button"
                    onClick={onRefreshLocalFolder}
                    title="Re-read files from PC folder"
                    className="cursor-pointer rounded p-0.5 text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                  >
                    <RefreshCw className="h-3 w-3" />
                  </button>
                )}
                {localFolderMode !== 'direct-disk' && onDownloadActiveFile && (
                  <button
                    type="button"
                    onClick={onDownloadActiveFile}
                    title="Download active file back to your PC"
                    aria-label="Download active file to PC"
                    className="cursor-pointer rounded p-0.5 text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                  >
                    <Download className="h-3 w-3" />
                  </button>
                )}
                {onDetachLocalFolder && (
                  <button
                    type="button"
                    onClick={onDetachLocalFolder}
                    title="Disconnect local PC folder"
                    aria-label="Disconnect local PC folder"
                    className="cursor-pointer rounded p-0.5 text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                  >
                    <X className="h-3 w-3" />
                  </button>
                )}
              </div>
            </div>
          )}

          {localImportNotice && (
            <div
              data-testid="local-import-notice"
              className="flex items-start justify-between gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-1 text-[11px] leading-snug text-[var(--studio-text-secondary)]"
            >
              <span className="min-w-0 flex-1">{localImportNotice}</span>
              {onClearLocalImportNotice && (
                <button
                  type="button"
                  onClick={onClearLocalImportNotice}
                  aria-label="Dismiss notice"
                  className="shrink-0 cursor-pointer text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {/* TAB 1: FILE TREE */}
      {activeTab === 'files' && (
        <>
          <div className="px-2 pt-2 pb-1">
            <div className="relative flex items-center">
              <Search className="pointer-events-none absolute left-2 h-3 w-3 text-[var(--studio-text-muted)]" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                data-testid="explorer-filter-input"
                placeholder="Filter files…"
                aria-label="Filter workspace files"
                className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] py-1 pr-7 pl-6.5 text-[11.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
              {search && (
                <button
                  type="button"
                  onClick={() => setSearch('')}
                  aria-label="Clear file filter"
                  className="absolute right-1.5 flex h-4 w-4 cursor-pointer items-center justify-center rounded text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          </div>

          {creating && (
            <form
              onSubmit={handleCreateSubmit}
              className="border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] p-2.5"
            >
              <label
                htmlFor="new-file-input"
                className="mb-1 block text-[11px] font-medium text-[var(--studio-text-secondary)]"
              >
                New file path
              </label>
              <input
                id="new-file-input"
                type="text"
                value={newPath}
                onChange={(e) => setNewPath(e.target.value)}
                autoFocus
                className="mb-2 w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2 py-1 font-mono text-xs text-[var(--studio-text-primary)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
              <div className="flex items-center justify-end gap-1.5">
                <button
                  type="button"
                  onClick={() => setCreating(false)}
                  className="cursor-pointer rounded-md px-2 py-1 text-xs text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="cursor-pointer rounded-md bg-[var(--studio-accent)] px-2.5 py-1 text-xs font-medium text-[var(--studio-text-on-accent)] hover:brightness-110"
                >
                  Create
                </button>
              </div>
            </form>
          )}

          <div
            data-testid="explorer-file-tree"
            className="min-h-0 flex-1 overflow-y-auto px-1.5 py-2 pb-6"
          >
            {renderTreeNodes(fileTree)}
          </div>
        </>
      )}

      {/* TAB 2: WORKSPACE-WIDE CONTENT SEARCH & REPLACE (⌘⇧F) */}
      {activeTab === 'search' && (
        <div className="flex min-h-0 flex-1 flex-col">
          <div className="space-y-1.5 border-b border-[var(--studio-border-hairline)] px-2.5 py-2">
            <div className="relative flex items-center gap-1">
              {onReplaceAcrossFiles && (
                <button
                  type="button"
                  data-testid="workspace-replace-toggle"
                  onClick={() => setWorkspaceReplaceOpen((v) => !v)}
                  title="Toggle Replace Across Files"
                  aria-label="Toggle workspace replace"
                  className={`cursor-pointer rounded-md p-1 transition-colors ${
                    workspaceReplaceOpen
                      ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                      : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  <Replace className="h-3.5 w-3.5" />
                </button>
              )}
              <div className="relative flex min-w-0 flex-1 items-center">
                <Search className="pointer-events-none absolute left-2 h-3.5 w-3.5 text-[var(--studio-text-muted)]" />
                <input
                  ref={searchInputRef}
                  type="text"
                  value={contentQuery}
                  onChange={(e) => setContentQuery(e.target.value)}
                  autoFocus
                  data-testid="workspace-search-input"
                  placeholder="Search across all files (⌘⇧F)…"
                  aria-label="Search workspace code contents"
                  className="min-w-0 flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] py-1 pr-14 pl-7 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                />
                {contentQuery && (
                  <button
                    type="button"
                    onClick={() => setContentQuery('')}
                    aria-label="Clear workspace search"
                    className="absolute right-1.5 flex h-4 w-4 cursor-pointer items-center justify-center rounded text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]"
                  >
                    <X className="h-3 w-3" />
                  </button>
                )}
              </div>
              <button
                type="button"
                onClick={() => setSearchMatchCase((v) => !v)}
                aria-pressed={searchMatchCase}
                title="Match Case"
                className={`cursor-pointer rounded-lg border px-1.5 py-1 transition-colors ${
                  searchMatchCase
                    ? 'border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                    : 'border-[var(--studio-border)] bg-[var(--studio-bg-card)] text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                <CaseSensitive className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setSearchRegex((v) => !v)}
                aria-pressed={searchRegex}
                title="Toggle regular expression search"
                className={`cursor-pointer rounded-lg border px-1.5 py-1 font-mono text-[10.5px] transition-colors ${
                  searchRegex
                    ? 'border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                    : 'border-[var(--studio-border)] bg-[var(--studio-bg-card)] text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                .*
              </button>
            </div>
            {workspaceReplaceOpen && onReplaceAcrossFiles && (
              <div className="flex items-center gap-1 pt-0.5">
                <input
                  type="text"
                  data-testid="workspace-replace-input"
                  value={workspaceReplaceQuery}
                  onChange={(e) => setWorkspaceReplaceQuery(e.target.value)}
                  placeholder="Replace across files…"
                  aria-label="Replace across workspace files"
                  className="min-w-0 flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2 py-1 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                />
                <button
                  type="button"
                  data-testid="workspace-replace-all-btn"
                  disabled={
                    replacePreview.affectedFiles.length === 0 ||
                    Boolean(regexError || replacePreview.error)
                  }
                  onClick={() => {
                    if (replacePreview.affectedFiles.length === 0) return;
                    const summary = `Replaced ${replacePreview.totalMatches} match${replacePreview.totalMatches === 1 ? '' : 'es'} across ${replacePreview.affectedFiles.length} file${replacePreview.affectedFiles.length === 1 ? '' : 's'}`;
                    onReplaceAcrossFiles(
                      replacePreview.affectedFiles.map((f) => ({ path: f.path, nextContent: f.nextContent })),
                      summary
                    );
                  }}
                  className="shrink-0 cursor-pointer rounded-lg bg-[var(--studio-accent-soft)] px-2 py-1 text-[10.5px] font-medium text-[var(--studio-accent-text)] transition-colors hover:brightness-110 disabled:opacity-35"
                >
                  Replace All
                </button>
              </div>
            )}
            <div className="font-mono text-[10px] text-[var(--studio-text-muted)]">
              {regexError || replacePreview.error ? (
                <span className="text-[var(--studio-danger-text)]">
                  Regex error: {regexError || replacePreview.error}
                </span>
              ) : workspaceReplaceOpen && contentQuery.trim() ? (
                `${replacePreview.totalMatches} replacement${replacePreview.totalMatches === 1 ? '' : 's'} in ${replacePreview.affectedFiles.length} file${replacePreview.affectedFiles.length === 1 ? '' : 's'}`
              ) : contentQuery.trim() ? (
                `${contentMatches.length} ${contentMatches.length === 1 ? 'match' : 'matches'} across ${files.length} files`
              ) : (
                'Type any symbol, function, or text to jump directly to its line'
              )}
            </div>
          </div>

          <div
            data-testid="workspace-search-results"
            className="min-h-0 flex-1 space-y-1 overflow-y-auto p-2 pb-6"
          >
            {contentMatches.map((m, idx) => (
              <button
                key={`${m.path}-${m.line}-${idx}`}
                type="button"
                onClick={() =>
                  onSelectFileAtLine ? onSelectFileAtLine(m.path, m.line, false) : onSelectFile(m.path)
                }
                className="block w-full cursor-pointer rounded-lg border border-transparent px-2 py-1.5 text-left transition-colors hover:border-[var(--studio-border)] hover:bg-[var(--studio-bg-hover)]"
              >
                <div className="flex items-center justify-between gap-2 font-mono text-[10.5px]">
                  <span className="truncate font-medium text-[var(--studio-accent-text)]">
                    {m.path.split('/').pop()}
                  </span>
                  <span className="shrink-0 tabular-nums text-[var(--studio-text-muted)]">
                    :{m.line}
                  </span>
                </div>
                <div className="mt-0.5 truncate font-mono text-[11px] text-[var(--studio-text-secondary)]">
                  {m.preview}
                </div>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* TAB 3: SOURCE CONTROL (GIT & LOCAL SYNC) */}
      {activeTab === 'changes' && (
        <div
          data-testid="explorer-changes-list"
          className="flex min-h-0 flex-1 flex-col space-y-3 overflow-y-auto p-2.5 pb-6"
        >
          {/* Compact Workspace Source Summary */}
          <div className="rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-2.5 text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <span className="flex min-w-0 items-center gap-1.5 font-mono text-[var(--studio-text-primary)]">
                {githubRepoLabel ? (
                  <>
                    <Github className="h-3.5 w-3.5 shrink-0 text-[var(--studio-success)]" />
                    <span className="truncate">{githubRepoLabel}</span>
                    {githubBranch && (
                      <span className="shrink-0 rounded bg-[var(--studio-bg-recessed)] px-1 py-0.5 text-[9.5px] text-[var(--studio-accent-text)]">
                        {githubBranch}
                      </span>
                    )}
                  </>
                ) : localFolderName ? (
                  <>
                    <FolderOpen className="h-3.5 w-3.5 shrink-0 text-[var(--studio-accent-text)]" />
                    <span className="truncate">{localFolderName}</span>
                  </>
                ) : (
                  <>
                    <GitBranch className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                    <span className="text-[var(--studio-text-secondary)]">Demo Sandbox</span>
                  </>
                )}
              </span>
              {onOpenGitHubSettings && (
                <button
                  type="button"
                  onClick={onOpenGitHubSettings}
                  className="shrink-0 cursor-pointer text-[10.5px] text-[var(--studio-accent-text)] hover:underline"
                >
                  {githubRepoLabel ? 'Branches / PR' : 'Connect'}
                </button>
              )}
            </div>

            {localFolderName && (
              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                {localFolderMode === 'direct-disk' && onRefreshLocalFolder && (
                  <button
                    type="button"
                    onClick={onRefreshLocalFolder}
                    className="flex cursor-pointer items-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2 py-0.5 text-[10.5px] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]"
                  >
                    <RefreshCw className="h-3 w-3" />
                    <span>Sync Disk</span>
                  </button>
                )}
                {localFolderMode !== 'direct-disk' && onDownloadActiveFile && (
                  <button
                    type="button"
                    onClick={onDownloadActiveFile}
                    className="flex cursor-pointer items-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2 py-0.5 text-[10.5px] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]"
                  >
                    <Download className="h-3 w-3" />
                    <span>Download File</span>
                  </button>
                )}
              </div>
            )}

            {githubConnected && githubRepoLabel && onCreateGitHubBranch && (
              <div className="mt-2 flex items-center gap-1 border-t border-[var(--studio-border-hairline)] pt-2">
                <input
                  type="text"
                  value={gitNewBranch}
                  onChange={(e) => setGitNewBranch(e.target.value)}
                  placeholder="New branch…"
                  aria-label="New GitHub branch name"
                  className="min-w-0 flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2 py-1 font-mono text-[10.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                />
                <button
                  type="button"
                  disabled={isCreatingBranch || !gitNewBranch.trim()}
                  onClick={async () => {
                    const clean = gitNewBranch.trim();
                    if (!clean) return;
                    setIsCreatingBranch(true);
                    setGitFeedback(null);
                    try {
                      const res = await onCreateGitHubBranch(clean, githubBranch || undefined);
                      setGitFeedback({ ok: res.ok, text: res.message });
                      if (res.ok) setGitNewBranch('');
                    } finally {
                      setIsCreatingBranch(false);
                    }
                  }}
                  className="shrink-0 cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2 py-1 text-[10.5px] font-medium text-[var(--studio-accent-text)] hover:text-[var(--studio-text-primary)] disabled:opacity-40"
                >
                  {isCreatingBranch ? '…' : '+ Branch'}
                </button>
              </div>
            )}

            {githubConnected && githubRepoLabel && onPushGitHubRepo && (
              <form
                onSubmit={async (e) => {
                  e.preventDefault();
                  const msg =
                    gitCommitMsg.trim() ||
                    `Update ${changedFiles.length || 1} file${changedFiles.length === 1 ? '' : 's'} from Studio`;
                  setIsPushingGit(true);
                  setGitFeedback(null);
                  try {
                    const res = await onPushGitHubRepo(msg, githubBranch || undefined);
                    setGitFeedback({ ok: res.ok, text: res.message });
                    if (res.ok) setGitCommitMsg('');
                  } finally {
                    setIsPushingGit(false);
                  }
                }}
                className="mt-2.5 space-y-1.5 border-t border-[var(--studio-border-hairline)] pt-2"
              >
                <input
                  type="text"
                  value={gitCommitMsg}
                  onChange={(e) => setGitCommitMsg(e.target.value)}
                  placeholder="Commit message…"
                  aria-label="Git commit message"
                  className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2 py-1 text-[11px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                />
                <div className="flex items-center gap-1.5">
                  <button
                    type="submit"
                    disabled={isPushingGit || changedFiles.length === 0}
                    data-testid="explorer-git-push-btn"
                    className="flex-1 cursor-pointer rounded-lg bg-[var(--studio-accent)] px-2 py-1 text-[11px] font-semibold text-[var(--studio-text-on-accent)] hover:brightness-110 disabled:opacity-40"
                  >
                    {isPushingGit ? 'Pushing…' : 'Commit & Push'}
                  </button>
                  {onOpenGitHubSettings && (
                    <button
                      type="button"
                      onClick={onOpenGitHubSettings}
                      className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2 py-1 text-[11px] text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)]"
                    >
                      PR
                    </button>
                  )}
                </div>
                {gitFeedback && (
                  <div
                    className={`truncate font-mono text-[10px] ${
                      gitFeedback.ok
                        ? 'text-[var(--studio-success-text)]'
                        : 'text-[var(--studio-danger-text)]'
                    }`}
                    title={gitFeedback.text}
                  >
                    {gitFeedback.text}
                  </div>
                )}
              </form>
            )}
          </div>

          {changedFiles.length === 0 ? (
            <div className="rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4 text-center">
              <FileDiff className="mx-auto h-5 w-5 text-[var(--studio-text-muted)]" />
              <p className="mt-2 text-xs font-medium text-[var(--studio-text-primary)]">
                Working tree clean
              </p>
              <p className="mt-1 text-[11px] text-[var(--studio-text-muted)]">
                Edited files appear here for diff review, revert, or push.
              </p>
            </div>
          ) : (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between px-1 text-[11px] text-[var(--studio-text-muted)]">
                <span>Modified Files ({changedFiles.length})</span>
              </div>
              {changedFiles.map((file) => {
                const name = file.path.split('/').pop() ?? file.path;
                return (
                  <div
                    key={file.path}
                    className="flex items-center justify-between gap-1.5 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1.5"
                  >
                    <button
                      type="button"
                      onClick={() =>
                        onSelectFileAtLine
                          ? onSelectFileAtLine(file.path, undefined, true)
                          : onSelectFile(file.path)
                      }
                      className="min-w-0 flex-1 cursor-pointer text-left"
                    >
                      <div className="truncate font-mono text-[11.5px] font-medium text-[var(--studio-text-primary)]">
                        {name}
                      </div>
                      <div className="truncate font-mono text-[10px] text-[var(--studio-text-muted)]">
                        {file.path}
                      </div>
                    </button>
                    <div className="flex shrink-0 items-center gap-1">
                      <button
                        type="button"
                        onClick={() =>
                          onSelectFileAtLine
                            ? onSelectFileAtLine(file.path, undefined, true)
                            : onSelectFile(file.path)
                        }
                        title="Open Diff Review"
                        className="cursor-pointer rounded-md border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--studio-accent-text)] hover:brightness-110"
                      >
                        Diff
                      </button>
                      {onRevertFile && (
                        <button
                          type="button"
                          onClick={() => onRevertFile(file.path)}
                          title={`Revert ${name}`}
                          aria-label={`Revert ${name}`}
                          className="cursor-pointer rounded-md p-1 text-[var(--studio-warning-text)] hover:bg-[var(--studio-warning-soft)]"
                        >
                          <RotateCcw className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Exact Clifford Object Store Outline */}
      <div className="border-t border-[var(--studio-border-hairline)]">
        <button
          type="button"
          onClick={() => setShowClifford((v) => !v)}
          aria-expanded={showClifford}
          className="flex w-full cursor-pointer items-center justify-between px-3 py-2 text-left text-[11px] font-medium text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
        >
          <span className="flex items-center gap-1.5">
            <Database className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
            <span>Clifford Store</span>
          </span>
          <span className="font-mono text-[10.5px] tabular-nums text-[var(--studio-text-muted)]">
            {cliffordFacts.length}
          </span>
        </button>

        {showClifford && (
          <div className="max-h-40 overflow-y-auto border-t border-[var(--studio-border-hairline)] px-2.5 py-2 pb-4">
            <div className="space-y-1.5">
              {cliffordFacts.slice(0, 14).map((fact) => (
                <button
                  key={fact.id}
                  type="button"
                  onClick={() => {
                    if (files.some((f) => f.path === fact.source)) {
                      onSelectFile(fact.source);
                    }
                  }}
                  className="block w-full cursor-pointer rounded-lg px-2 py-1 text-left transition-colors hover:bg-[var(--studio-bg-hover)]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-[11px] font-medium text-[var(--studio-text-primary)]">
                      {fact.entity}
                    </span>
                    <span className="shrink-0 font-mono text-[10px] tabular-nums text-[var(--studio-text-muted)]">
                      f{fact.cl06Frame}·0x{fact.cell.toString(16).padStart(2, '0')}
                    </span>
                  </div>
                  <div className="truncate font-mono text-[10px] text-[var(--studio-text-muted)]">
                    {fact.uorAddress}
                  </div>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}

