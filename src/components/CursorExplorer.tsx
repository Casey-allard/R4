import { useMemo, useState } from 'react';
import {
  AtSign,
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
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Upload,
  X,
} from 'lucide-react';
import { WorkspaceFile } from '../engine/d11Runtime';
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
  explorerTab?: ExplorerTab;
  onChangeExplorerTab?: (tab: ExplorerTab) => void;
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
  widthPx?: number;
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
  explorerTab,
  onChangeExplorerTab,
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
  widthPx,
}: CursorExplorerProps) {
  const [internalTab, setInternalTab] = useState<ExplorerTab>('files');
  const activeTab = explorerTab ?? internalTab;
  const setTab = (next: ExplorerTab) => {
    setInternalTab(next);
    onChangeExplorerTab?.(next);
  };

  const [search, setSearch] = useState('');
  const [contentQuery, setContentQuery] = useState('');
  const [searchRegex, setSearchRegex] = useState(false);
  const [creating, setCreating] = useState(false);
  const [newPath, setNewPath] = useState('src/engine/custom_kernel.ts');
  const [showClifford, setShowClifford] = useState(false);
  const [openFolders, setOpenFolders] = useState<Record<string, boolean>>({
    'src/engine': true,
    'crates/uor-r4-core/src': true,
    '.agent/rules': true,
    '.agent/workflows': true,
    root: true,
  });

  const filteredFiles = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return files;
    return files.filter((f) => f.path.toLowerCase().includes(q));
  }, [files, search]);

  const grouped = useMemo(() => {
    const map = new Map<string, WorkspaceFile[]>();
    for (const f of filteredFiles) {
      const idx = f.path.lastIndexOf('/');
      const dir = idx === -1 ? 'root' : f.path.slice(0, idx);
      const list = map.get(dir) ?? [];
      list.push(f);
      map.set(dir, list);
    }
    return Array.from(map.entries());
  }, [filteredFiles]);

  const contentMatches = useMemo(() => {
    if (activeTab !== 'search' || !contentQuery.trim()) return [];
    return searchWorkspaceContent(files, contentQuery, {
      useRegex: searchRegex,
      maxMatches: 80,
    });
  }, [activeTab, contentQuery, files, searchRegex]);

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

  return (
    <aside
      aria-label="Workspace Explorer"
      style={widthPx ? { width: `${widthPx}px` } : undefined}
      className={`flex h-full shrink-0 flex-col border-r border-white/[0.06] bg-[#090B0F]/82 backdrop-blur-2xl ${
        widthPx ? '' : 'w-[256px]'
      }`}
    >
      {/* Explorer Header */}
      <div className="flex h-10 items-center justify-between border-b border-white/[0.06] px-3">
        <span className="text-[11px] font-medium tracking-wide text-[#758096]">
          Workspace
        </span>
        <div className="flex items-center gap-0.5">
          {onOpenLocalFolder && (
            <button
              type="button"
              onClick={onOpenLocalFolder}
              data-testid="open-local-folder-btn"
              title="Open local PC folder"
              aria-label="Open local PC folder"
              className="flex h-6 w-6 items-center justify-center rounded-md text-[#7C869A] transition-colors hover:bg-white/[0.07] hover:text-white cursor-pointer"
            >
              <FolderInput className="h-3.5 w-3.5" />
            </button>
          )}
          {onUploadLocalFiles && (
            <button
              type="button"
              onClick={onUploadLocalFiles}
              data-testid="explorer-upload-files-btn"
              title="Upload files from PC"
              aria-label="Upload files from PC"
              className="flex h-6 w-6 items-center justify-center rounded-md text-[#7C869A] transition-colors hover:bg-white/[0.07] hover:text-white cursor-pointer"
            >
              <Upload className="h-3.5 w-3.5" />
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
            className="flex h-6 w-6 items-center justify-center rounded-md text-[#7C869A] transition-colors hover:bg-white/[0.07] hover:text-white"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* 3-Tab IDE Switcher: Files | Search | Changes */}
      <div className="border-b border-white/[0.06] p-1.5">
        <div
          role="tablist"
          aria-label="Explorer sections"
          className="grid grid-cols-3 rounded-lg bg-white/[0.03] p-0.5 text-[11px] ring-1 ring-inset ring-white/[0.05]"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'files'}
            data-testid="explorer-tab-files"
            onClick={() => setTab('files')}
            className={`rounded-md py-1 font-medium transition-all cursor-pointer ${
              activeTab === 'files'
                ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                : 'text-[#808A9E] hover:text-[#D2D7E0]'
            }`}
          >
            Files
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'search'}
            data-testid="explorer-tab-search"
            onClick={() => setTab('search')}
            className={`rounded-md py-1 font-medium transition-all cursor-pointer ${
              activeTab === 'search'
                ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                : 'text-[#808A9E] hover:text-[#D2D7E0]'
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
            className={`flex items-center justify-center gap-1 rounded-md py-1 font-medium transition-all cursor-pointer ${
              activeTab === 'changes'
                ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                : 'text-[#808A9E] hover:text-[#D2D7E0]'
            }`}
          >
            <span>Changes</span>
            {changedFiles.length > 0 && (
              <span className="font-mono text-[10px] tabular-nums text-[#FBBF24]">
                {changedFiles.length}
              </span>
            )}
          </button>
        </div>
      </div>

      {/* Mounted Local PC Folder / Linked GitHub Status Bar */}
      {(localFolderName || localImportNotice || githubRepoLabel || onOpenGitHubSettings) && (
        <div className="space-y-1 border-b border-[#151923] px-2 py-1.5 text-[11px]">
          {localFolderName && (
            <div
              data-testid="mounted-local-folder-bar"
              className="flex items-center justify-between gap-1.5 rounded-md bg-[#121726] px-2 py-1 text-[#B7CAFA]"
            >
              <span className="flex min-w-0 items-center gap-1.5 truncate font-mono text-[10.5px]">
                <FolderOpen className="h-3 w-3 shrink-0 text-indigo-400" />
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
                    className="rounded p-0.5 text-indigo-300 hover:bg-indigo-500/20 hover:text-white cursor-pointer"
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
                    className="rounded p-0.5 text-indigo-300 hover:bg-indigo-500/20 hover:text-white cursor-pointer"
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
                    className="rounded p-0.5 text-indigo-300 hover:bg-indigo-500/20 hover:text-white cursor-pointer"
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
              className="flex items-start justify-between gap-1.5 rounded border border-[#283247] bg-[#151A26] px-2 py-1 text-[10.5px] leading-snug text-[#B8C4DA]"
            >
              <span className="min-w-0 flex-1">{localImportNotice}</span>
              {onClearLocalImportNotice && (
                <button
                  type="button"
                  onClick={onClearLocalImportNotice}
                  aria-label="Dismiss notice"
                  className="shrink-0 text-[#7A8499] hover:text-white cursor-pointer"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          )}

          {onOpenGitHubSettings && (
            <button
              type="button"
              onClick={onOpenGitHubSettings}
              data-testid="explorer-github-btn"
              className="flex w-full items-center justify-between gap-1.5 rounded-md px-2 py-1 text-left text-[11px] text-[#8E98AC] transition-colors hover:bg-[#141925] hover:text-white cursor-pointer"
            >
              <span className="flex min-w-0 items-center gap-1.5 truncate">
                {githubRepoLabel ? (
                  <GitBranch className="h-3 w-3 shrink-0 text-emerald-400" />
                ) : (
                  <Github className="h-3 w-3 shrink-0 text-[#6F788C]" />
                )}
                <span className="truncate font-mono">
                  {githubRepoLabel
                    ? `${githubRepoLabel.split('/').pop()} · ${githubBranch || 'main'}`
                    : githubConnected
                      ? 'GitHub · Pull repo'
                      : 'Connect GitHub'}
                </span>
              </span>
              <span
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                  githubConnected ? 'bg-emerald-400' : 'bg-[#363E50]'
                }`}
              />
            </button>
          )}
        </div>
      )}

      {/* TAB 1: FILE TREE */}
      {activeTab === 'files' && (
        <>
          <div className="border-b border-[#151923] px-2.5 py-2">
            <div className="relative flex items-center">
              <Search className="pointer-events-none absolute left-2 h-3.5 w-3.5 text-[#5D6679]" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter files…"
                aria-label="Filter workspace files"
                className="w-full rounded-md border border-[#191E2A] bg-[#0D1017] py-1 pr-2 pl-7 text-xs text-[#E6E8EC] placeholder-[#586174] focus:border-[#344363] focus:outline-none"
              />
            </div>
          </div>

          {creating && (
            <form onSubmit={handleCreateSubmit} className="border-b border-[#262932] bg-[#1A1D24] p-2.5">
              <label htmlFor="new-file-input" className="mb-1 block text-[11px] font-medium text-[#9BA2B0]">
                New file path
              </label>
              <input
                id="new-file-input"
                type="text"
                value={newPath}
                onChange={(e) => setNewPath(e.target.value)}
                autoFocus
                className="mb-2 w-full rounded border border-[#343946] bg-[#111215] px-2 py-1 font-mono text-xs text-white focus:border-[#4F8BFF] focus:outline-none"
              />
              <div className="flex items-center justify-end gap-1.5">
                <button
                  type="button"
                  onClick={() => setCreating(false)}
                  className="rounded px-2 py-1 text-xs text-[#8B92A0] hover:bg-[#262932] hover:text-white"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="rounded bg-[#4F8BFF] px-2.5 py-1 text-xs font-medium text-white hover:bg-[#3B7AF5]"
                >
                  Create
                </button>
              </div>
            </form>
          )}

          <div className="flex-1 overflow-y-auto px-1.5 py-2">
            {grouped.map(([dir, dirFiles]) => {
              const isOpen = openFolders[dir] ?? true;
              return (
                <div key={dir} className="mb-1">
                  <button
                    type="button"
                    onClick={() => toggleFolder(dir)}
                    aria-expanded={isOpen}
                    className="flex w-full items-center gap-1.5 rounded px-2 py-1 text-left text-xs font-medium text-[#9BA2B0] transition-colors hover:bg-[#1E212B] hover:text-[#E6E8EC]"
                  >
                    {isOpen ? (
                      <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[#6D7483]" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#6D7483]" />
                    )}
                    {isOpen ? (
                      <FolderOpen className="h-3.5 w-3.5 shrink-0 text-[#6B8FD4]" />
                    ) : (
                      <Folder className="h-3.5 w-3.5 shrink-0 text-[#6B8FD4]" />
                    )}
                    <span className="truncate font-mono text-[11px]">{dir}</span>
                  </button>

                  {isOpen && (
                    <div className="mt-0.5 space-y-0.5 pl-3">
                      {dirFiles.map((file) => {
                        const name = file.path.split('/').pop() ?? file.path;
                        const isActive = file.path === activeFilePath;
                        const isAttached = attachedPaths.includes(file.path);
                        return (
                          <div
                            key={file.path}
                            className={`group flex items-center justify-between rounded pr-1 transition-colors ${
                              isActive
                                ? 'bg-[#222836] text-white'
                                : 'text-[#B4BAC6] hover:bg-[#1C1F27] hover:text-white'
                            }`}
                          >
                            <button
                              type="button"
                              onClick={() => onSelectFile(file.path)}
                              className="flex min-w-0 flex-1 items-center gap-1.5 px-2 py-1 text-left text-xs focus-visible:outline-2 focus-visible:outline-[#4F8BFF]"
                            >
                              {file.language === 'markdown' ? (
                                <FileText className="h-3.5 w-3.5 shrink-0 text-[#9BA2B0]" />
                              ) : (
                                <FileCode2
                                  className={`h-3.5 w-3.5 shrink-0 ${
                                    file.language === 'rust' ? 'text-[#D9824B]' : 'text-[#5C9CE6]'
                                  }`}
                                />
                              )}
                              <span className="truncate font-mono text-[12px]">{name}</span>
                              {file.modified && (
                                <span
                                  title="Modified"
                                  className="ml-auto shrink-0 font-mono text-[10px] text-[#E5A93B]"
                                >
                                  M
                                </span>
                              )}
                            </button>
                            <button
                              type="button"
                              onClick={() => onToggleAttachFile(file.path)}
                              title={
                                isAttached
                                  ? `Remove @${name} from chat context`
                                  : `Add @${name} to chat context`
                              }
                              aria-label={isAttached ? `Detach ${name} from chat` : `Attach ${name} to chat`}
                              className={`flex h-5 w-5 shrink-0 items-center justify-center rounded transition-colors ${
                                isAttached
                                  ? 'bg-[#4F8BFF]/20 text-[#7AA8FF]'
                                  : 'text-[#6D7483] opacity-0 group-hover:opacity-100 hover:bg-[#2A2F3D] hover:text-white'
                              }`}
                            >
                              <AtSign className="h-3 w-3" />
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </>
      )}

      {/* TAB 2: WORKSPACE-WIDE CONTENT SEARCH (⌘⇧F) */}
      {activeTab === 'search' && (
        <div className="flex min-h-0 flex-1 flex-col">
          <div className="space-y-1.5 border-b border-[#262932] px-2.5 py-2">
            <div className="relative flex items-center gap-1">
              <Search className="pointer-events-none absolute left-2 h-3.5 w-3.5 text-[#6D7483]" />
              <input
                type="text"
                value={contentQuery}
                onChange={(e) => setContentQuery(e.target.value)}
                autoFocus
                data-testid="workspace-search-input"
                placeholder="Search across all files (⌘⇧F)…"
                aria-label="Search workspace code contents"
                className="min-w-0 flex-1 rounded border border-[#262932] bg-[#111215]/90 py-1 pr-2 pl-7 text-xs text-[#E6E8EC] placeholder-[#6D7483] focus:border-[#4F8BFF] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setSearchRegex((v) => !v)}
                aria-pressed={searchRegex}
                title="Toggle regular expression search"
                className={`rounded border px-1.5 py-1 font-mono text-[10.5px] transition-colors cursor-pointer ${
                  searchRegex
                    ? 'border-[#4F8BFF] bg-[#18243A] text-[#93B8FF]'
                    : 'border-[#262932] bg-[#111215] text-[#7D8596] hover:text-white'
                }`}
              >
                .*
              </button>
            </div>
            <div className="font-mono text-[10px] text-[#7A8499]">
              {contentQuery.trim()
                ? `${contentMatches.length} ${contentMatches.length === 1 ? 'match' : 'matches'} across ${files.length} files`
                : 'Type any symbol, function, or text to jump directly to its line'}
            </div>
          </div>

          <div
            data-testid="workspace-search-results"
            className="min-h-0 flex-1 space-y-1 overflow-y-auto p-2"
          >
            {contentMatches.map((m, idx) => (
              <button
                key={`${m.path}-${m.line}-${idx}`}
                type="button"
                onClick={() =>
                  onSelectFileAtLine ? onSelectFileAtLine(m.path, m.line, false) : onSelectFile(m.path)
                }
                className="block w-full rounded border border-transparent px-2 py-1.5 text-left transition-colors hover:border-[#2A3347] hover:bg-[#1B202C] cursor-pointer"
              >
                <div className="flex items-center justify-between gap-2 font-mono text-[10.5px]">
                  <span className="truncate font-medium text-[#93B8FF]">
                    {m.path.split('/').pop()}
                  </span>
                  <span className="shrink-0 tabular-nums text-[#7A8499]">:{m.line}</span>
                </div>
                <div className="mt-0.5 truncate font-mono text-[11px] text-[#CFD5E2]">
                  {m.preview}
                </div>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* TAB 3: GIT CHANGES & MODIFIED FILES */}
      {activeTab === 'changes' && (
        <div
          data-testid="explorer-changes-list"
          className="flex min-h-0 flex-1 flex-col overflow-y-auto p-2.5"
        >
          {changedFiles.length === 0 ? (
            <div className="rounded-lg border border-[#222633] bg-[#10131A] p-4 text-center">
              <FileDiff className="mx-auto h-5 w-5 text-[#5D6679]" />
              <p className="mt-2 text-xs font-medium text-[#C5CBD6]">Working tree clean</p>
              <p className="mt-1 text-[11px] text-[#7A8499]">
                Edited files will appear here for one-click hunk diff review or revert.
              </p>
            </div>
          ) : (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between px-1 text-[11px] text-[#8B92A0]">
                <span>Modified Files ({changedFiles.length})</span>
                {onOpenGitHubSettings && (
                  <button
                    type="button"
                    onClick={onOpenGitHubSettings}
                    className="text-[#7AA8FF] hover:underline"
                  >
                    Push…
                  </button>
                )}
              </div>
              {changedFiles.map((file) => {
                const name = file.path.split('/').pop() ?? file.path;
                return (
                  <div
                    key={file.path}
                    className="flex items-center justify-between gap-1.5 rounded border border-[#232938] bg-[#121620] px-2 py-1.5"
                  >
                    <button
                      type="button"
                      onClick={() =>
                        onSelectFileAtLine
                          ? onSelectFileAtLine(file.path, undefined, true)
                          : onSelectFile(file.path)
                      }
                      className="min-w-0 flex-1 text-left cursor-pointer"
                    >
                      <div className="truncate font-mono text-[11.5px] font-medium text-white">
                        {name}
                      </div>
                      <div className="truncate font-mono text-[10px] text-[#7A8499]">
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
                        className="rounded border border-[#2A354C] bg-[#172133] px-1.5 py-0.5 font-mono text-[10px] text-[#93B8FF] hover:border-[#4F8BFF] hover:text-white cursor-pointer"
                      >
                        Diff
                      </button>
                      {onRevertFile && (
                        <button
                          type="button"
                          onClick={() => onRevertFile(file.path)}
                          title={`Revert ${name}`}
                          aria-label={`Revert ${name}`}
                          className="rounded p-1 text-[#F59E0B] hover:bg-[#231D12] hover:text-[#FCD34D] cursor-pointer"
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
      <div className="border-t border-[#151923]">
        <button
          type="button"
          onClick={() => setShowClifford((v) => !v)}
          aria-expanded={showClifford}
          className="flex w-full items-center justify-between px-3 py-2 text-left text-[11px] font-medium text-[#8C96AA] hover:bg-[#121620] hover:text-white"
        >
          <span className="flex items-center gap-1.5">
            <Database className="h-3.5 w-3.5 text-[#5C9CE6]" />
            <span>Clifford Store</span>
          </span>
          <span className="font-mono text-[10.5px] tabular-nums text-[#677084]">
            {cliffordFacts.length}
          </span>
        </button>

        {showClifford && (
          <div className="max-h-40 overflow-y-auto border-t border-[#20232C] px-2.5 py-2">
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
                  className="block w-full rounded px-2 py-1 text-left transition-colors hover:bg-[#1E222C]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-[11px] font-medium text-[#D2D7E0]">
                      {fact.entity}
                    </span>
                    <span className="shrink-0 font-mono text-[10px] tabular-nums text-[#6D7483]">
                      f{fact.cl06Frame}·0x{fact.cell.toString(16).padStart(2, '0')}
                    </span>
                  </div>
                  <div className="truncate font-mono text-[10px] text-[#7A8499]">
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

