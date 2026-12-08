import { useMemo, useState } from 'react';
import {
  AtSign,
  ChevronDown,
  ChevronRight,
  Database,
  FileCode2,
  FileText,
  Folder,
  FolderOpen,
  Plus,
  Search,
} from 'lucide-react';
import { WorkspaceFile } from '../engine/d11Runtime';
import { CliffordFactEntry } from '../engine/reads';

interface CursorExplorerProps {
  files: readonly WorkspaceFile[];
  activeFilePath: string;
  attachedPaths: readonly string[];
  cliffordFacts: readonly CliffordFactEntry[];
  onSelectFile: (path: string) => void;
  onToggleAttachFile: (path: string) => void;
  onCreateFile: (path: string) => void;
}

export function CursorExplorer({
  files,
  activeFilePath,
  attachedPaths,
  cliffordFacts,
  onSelectFile,
  onToggleAttachFile,
  onCreateFile,
}: CursorExplorerProps) {
  const [search, setSearch] = useState('');
  const [creating, setCreating] = useState(false);
  const [newPath, setNewPath] = useState('src/engine/custom_kernel.ts');
  const [showClifford, setShowClifford] = useState(true);
  const [openFolders, setOpenFolders] = useState<Record<string, boolean>>({
    'src/engine': true,
    'crates/uor-r4-core/src': true,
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
      className="flex h-full w-[248px] shrink-0 flex-col border-r border-[#262932] bg-[#14161C]/86"
    >
      {/* Explorer Header */}
      <div className="flex items-center justify-between border-b border-[#262932] px-3 py-2.5">
        <span className="text-xs font-semibold tracking-wide text-[#B4BAC6]">Explorer</span>
        <button
          type="button"
          onClick={() => setCreating((v) => !v)}
          aria-label="Create new workspace file"
          className="flex h-6 w-6 items-center justify-center rounded text-[#8B92A0] transition-colors hover:bg-[#222631] hover:text-white focus-visible:outline-2 focus-visible:outline-[#4F8BFF]"
        >
          <Plus className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Search Input */}
      <div className="border-b border-[#262932] px-2.5 py-2">
        <div className="relative flex items-center">
          <Search className="pointer-events-none absolute left-2 h-3.5 w-3.5 text-[#6D7483]" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter files..."
            aria-label="Filter workspace files"
            className="w-full rounded border border-[#262932] bg-[#111215]/90 py-1 pr-2 pl-7 text-xs text-[#E6E8EC] placeholder-[#6D7483] focus:border-[#4F8BFF] focus:outline-none"
          />
        </div>
      </div>

      {/* New File Inline Form */}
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

      {/* File Tree */}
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
                          title={isAttached ? `Remove @${name} from chat context` : `Add @${name} to chat context`}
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

      {/* Exact Clifford Object Store Outline */}
      <div className="border-t border-[#262932]">
        <button
          type="button"
          onClick={() => setShowClifford((v) => !v)}
          aria-expanded={showClifford}
          className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-semibold text-[#B4BAC6] hover:bg-[#1C1F27]"
        >
          <span className="flex items-center gap-1.5">
            <Database className="h-3.5 w-3.5 text-[#5C9CE6]" />
            <span>Clifford Store</span>
          </span>
          <span className="font-mono text-[11px] tabular-nums text-[#7C8496]">
            {cliffordFacts.length}
          </span>
        </button>

        {showClifford && (
          <div className="max-h-44 overflow-y-auto border-t border-[#20232C] px-2.5 py-2">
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
