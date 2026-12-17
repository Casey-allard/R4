import { useRef, useState } from 'react';
import {
  Blocks,
  Check,
  Download,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Search,
  Server,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  MARKETPLACE_CATALOG,
  MarketplaceCatalogItem,
  McpServerConfig,
  PluginCategory,
  SkillAddon,
  exportPluginBundleJson,
  invokeMcpTool,
  parsePluginBundleJson,
} from '../engine/pluginMarketplace';
import { isBuiltinBrowserMcpUrl } from '../engine/builtinBrowserMcp';

type PluginsSubTab = 'marketplace' | 'mcp' | 'skills';

interface PluginsMarketplacePanelProps {
  skills: readonly SkillAddon[];
  mcpServers: readonly McpServerConfig[];
  syncingServerId: string | null;
  onInstallCatalogItem: (item: MarketplaceCatalogItem) => void;
  onToggleSkill: (id: string) => void;
  onRemoveSkill: (id: string) => void;
  onCreateCustomSkill: (params: {
    name: string;
    description: string;
    instructions: string;
    category: PluginCategory;
  }) => void;
  onAddMcpServer: (params: {
    name: string;
    endpointUrl: string;
    description: string;
    authHeader?: string;
  }) => Promise<void>;
  onToggleMcpServer: (id: string) => void;
  onRemoveMcpServer: (id: string) => void;
  onSyncMcpServer: (id: string) => Promise<void>;
  onImportBundle: (skills: SkillAddon[], servers: McpServerConfig[]) => void;
}

const CATEGORIES: ReadonlyArray<{ id: 'all' | PluginCategory; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'coding', label: 'Coding' },
  { id: 'devops', label: 'DevOps' },
  { id: 'data', label: 'Data' },
  { id: 'research', label: 'Research' },
  { id: 'security', label: 'Security' },
];

export function PluginsMarketplacePanel({
  skills,
  mcpServers,
  syncingServerId,
  onInstallCatalogItem,
  onToggleSkill,
  onRemoveSkill,
  onCreateCustomSkill,
  onAddMcpServer,
  onToggleMcpServer,
  onRemoveMcpServer,
  onSyncMcpServer,
  onImportBundle,
}: PluginsMarketplacePanelProps) {
  const [subTab, setSubTab] = useState<PluginsSubTab>('marketplace');
  const [searchQuery, setSearchQuery] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<'all' | PluginCategory>('all');
  const [kindFilter, setKindFilter] = useState<'all' | 'skill' | 'mcp'>('all');

  // Add MCP server form
  const [mcpName, setMcpName] = useState('');
  const [mcpUrl, setMcpUrl] = useState('http://127.0.0.1:8787/mcp');
  const [mcpDesc, setMcpDesc] = useState('');
  const [mcpAuth, setMcpAuth] = useState('');
  const [mcpFormError, setMcpFormError] = useState<string | null>(null);

  // Create custom skill form
  const [skillName, setSkillName] = useState('');
  const [skillDesc, setSkillDesc] = useState('');
  const [skillInstructions, setSkillInstructions] = useState('');
  const [skillCategory, setSkillCategory] = useState<PluginCategory>('coding');
  const [importNotice, setImportNotice] = useState<string | null>(null);
  const [testingServerId, setTestingServerId] = useState<string | null>(null);
  const [testResults, setTestResults] = useState<
    Record<string, { ok: boolean; tool: string; output: string }>
  >({});
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const installedSkillCatalogIds = new Set(skills.map((s) => s.builtInCatalogId ?? s.id));
  const installedMcpUrls = new Set(mcpServers.map((s) => s.endpointUrl));

  const filteredCatalog = MARKETPLACE_CATALOG.filter((item) => {
    if (kindFilter !== 'all' && item.kind !== kindFilter) return false;
    if (categoryFilter !== 'all' && item.category !== categoryFilter) return false;
    if (searchQuery.trim()) {
      const q = searchQuery.trim().toLowerCase();
      return (
        item.name.toLowerCase().includes(q) ||
        item.description.toLowerCase().includes(q) ||
        item.tags.some((t) => t.toLowerCase().includes(q))
      );
    }
    return true;
  });

  const enabledSkillsCount = skills.filter((s) => s.enabled).length;
  const activeMcpToolCount = mcpServers
    .filter((s) => s.enabled)
    .reduce((acc, s) => acc + s.tools.length, 0);

  const handleExportBundle = () => {
    const json = exportPluginBundleJson(skills, mcpServers);
    const blob = new Blob([json], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'uor-r4-plugins-bundle.json';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = parsePluginBundleJson(text);
      onImportBundle(parsed.skills, parsed.mcpServers);
      setImportNotice(
        `Imported ${parsed.skills.length} skill(s) and ${parsed.mcpServers.length} MCP server(s).`
      );
    } catch (err) {
      setImportNotice(
        `Import failed: ${err instanceof Error ? err.message : 'Invalid JSON bundle'}`
      );
    }
  };

  const handleSubmitMcp = async (e: React.FormEvent) => {
    e.preventDefault();
    setMcpFormError(null);
    const url = mcpUrl.trim();
    if (!/^(https?:\/\/|browser:\/\/mcp\/)/i.test(url)) {
      setMcpFormError('Endpoint URL must start with http://, https://, or browser://mcp/');
      return;
    }
    await onAddMcpServer({
      name: mcpName.trim() || 'Local MCP Server',
      endpointUrl: url,
      description: mcpDesc.trim() || 'Streamable-HTTP JSON-RPC 2.0 MCP server',
      authHeader: mcpAuth.trim() || undefined,
    });
    setMcpName('');
    setMcpDesc('');
    setMcpAuth('');
  };

  const handleTestServer = async (srv: McpServerConfig) => {
    setTestingServerId(srv.id);
    try {
      let toolName = srv.tools[0]?.name || '';
      let args: Record<string, unknown> = {};
      if (srv.endpointUrl === 'browser://mcp/memory') {
        toolName = 'memory_read_graph';
      } else if (srv.endpointUrl === 'browser://mcp/sequential-thinking') {
        toolName = 'sequentialthinking';
        args = {
          thought: 'Verify sequential thinking MCP step',
          thoughtNumber: 1,
          totalThoughts: 1,
          nextThoughtNeeded: false,
        };
      } else if (srv.endpointUrl === 'browser://mcp/open-research') {
        toolName = 'web_search';
        args = { query: 'Hopf fibration', limitPerSource: 2 };
      } else if (srv.endpointUrl === 'browser://mcp/github') {
        toolName = 'github_list_issues';
        args = { repo: 'Casey-allard/R4', perPage: 3 };
      }
      if (!toolName) {
        setTestResults((prev) => ({
          ...prev,
          [srv.id]: { ok: false, tool: '(none)', output: 'No tools discovered yet. Click Sync first.' },
        }));
        return;
      }
      const res = await invokeMcpTool(srv, toolName, args);
      setTestResults((prev) => ({
        ...prev,
        [srv.id]: { ok: res.ok, tool: toolName, output: res.output },
      }));
    } finally {
      setTestingServerId(null);
    }
  };

  const handleSubmitSkill = (e: React.FormEvent) => {
    e.preventDefault();
    if (!skillName.trim() || !skillInstructions.trim()) return;
    onCreateCustomSkill({
      name: skillName.trim(),
      description: skillDesc.trim() || 'Custom workspace skill',
      instructions: skillInstructions.trim(),
      category: skillCategory,
    });
    setSkillName('');
    setSkillDesc('');
    setSkillInstructions('');
  };

  return (
    <div className="mx-auto max-w-3xl space-y-5 p-6">
      <input
        ref={fileInputRef}
        type="file"
        accept=".json"
        className="hidden"
        onChange={handleImportFile}
      />

      {/* Header + Bundle Actions */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-[var(--studio-text-primary)]">
            Plugins, Skills &amp; MCP
          </h3>
          <p className="mt-0.5 text-xs text-[var(--studio-text-muted)]">
            Install reusable agent skills or connect live Model Context Protocol (MCP) HTTP servers directly to the tool harness.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1.5 text-xs text-[var(--studio-text-secondary)] transition-colors hover:border-[var(--studio-accent-border)] hover:text-[var(--studio-text-primary)] cursor-pointer"
          >
            <Upload className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
            <span>Import</span>
          </button>
          <button
            type="button"
            onClick={handleExportBundle}
            className="flex items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1.5 text-xs text-[var(--studio-text-secondary)] transition-colors hover:border-[var(--studio-accent-border)] hover:text-[var(--studio-text-primary)] cursor-pointer"
          >
            <Download className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
            <span>Export</span>
          </button>
        </div>
      </div>

      {importNotice && (
        <div className="rounded-lg border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-3 py-2 text-xs text-[var(--studio-accent-text)]">
          {importNotice}
        </div>
      )}

      {/* Sub-tabs: Marketplace | MCP Servers | Skills */}
      <div className="flex flex-wrap items-center gap-1.5 border-b border-[var(--studio-border-hairline)] pb-3">
        <button
          type="button"
          data-testid="plugins-subtab-marketplace"
          onClick={() => setSubTab('marketplace')}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
            subTab === 'marketplace'
              ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
              : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
          }`}
        >
          <Blocks className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
          <span>Marketplace</span>
        </button>
        <button
          type="button"
          data-testid="plugins-subtab-mcp"
          onClick={() => setSubTab('mcp')}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
            subTab === 'mcp'
              ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
              : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
          }`}
        >
          <Server className="h-3.5 w-3.5 text-[var(--studio-success)]" />
          <span>MCP Servers</span>
          <span
            data-testid="mcp-servers-count"
            className="font-mono text-[10.5px] tabular-nums text-[var(--studio-text-muted)]"
          >
            ({mcpServers.length} · {activeMcpToolCount} tools)
          </span>
        </button>
        <button
          type="button"
          data-testid="plugins-subtab-skills"
          onClick={() => setSubTab('skills')}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
            subTab === 'skills'
              ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
              : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
          }`}
        >
          <Sparkles className="h-3.5 w-3.5 text-[var(--studio-warning-text)]" />
          <span>Installed Skills</span>
          <span
            data-testid="installed-skills-count"
            className="font-mono text-[10.5px] tabular-nums text-[var(--studio-text-muted)]"
          >
            ({enabledSkillsCount}/{skills.length})
          </span>
        </button>
      </div>

      {/* MARKETPLACE SUB-TAB */}
      {subTab === 'marketplace' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-[200px] flex-1">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--studio-text-muted)]" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search skills and MCP templates…"
                aria-label="Search marketplace"
                className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] py-1.5 pl-8 pr-3 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
            </div>

            <div className="flex items-center rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-0.5 text-[11px]">
              {(['all', 'skill', 'mcp'] as const).map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setKindFilter(k)}
                  className={`rounded px-2.5 py-1 font-medium capitalize transition-colors cursor-pointer ${
                    kindFilter === k
                      ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                      : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  {k === 'mcp' ? 'MCP' : k === 'skill' ? 'Skills' : 'All'}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {CATEGORIES.map((cat) => (
              <button
                key={cat.id}
                type="button"
                onClick={() => setCategoryFilter(cat.id)}
                className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                  categoryFilter === cat.id
                    ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                    : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                {cat.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {filteredCatalog.map((item) => {
              const isInstalled =
                item.kind === 'skill'
                  ? installedSkillCatalogIds.has(item.id)
                  : Boolean(item.defaultEndpointUrl && installedMcpUrls.has(item.defaultEndpointUrl));
              return (
                <div
                  key={item.id}
                  data-testid={`marketplace-item-${item.id}`}
                  className="flex flex-col justify-between gap-3 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-3.5"
                >
                  <div className="space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-[var(--studio-text-primary)]">
                        {item.name}
                      </span>
                      <span className="font-mono text-[10px] uppercase text-[var(--studio-text-muted)]">
                        {item.kind === 'mcp' ? 'MCP' : 'Skill'} · v{item.version}
                      </span>
                    </div>
                    <p className="text-[11.5px] leading-relaxed text-[var(--studio-text-secondary)]">
                      {item.description}
                    </p>
                  </div>

                  <div className="flex items-center justify-between gap-2 border-t border-[var(--studio-border-hairline)] pt-2.5">
                    <span className="font-mono text-[10.5px] text-[var(--studio-text-muted)]">
                      {item.author} · {item.category}
                    </span>
                    {isInstalled ? (
                      <span className="flex items-center gap-1 font-mono text-[11px] text-[var(--studio-success-text)]">
                        <Check className="h-3.5 w-3.5" />
                        <span>Installed</span>
                      </span>
                    ) : (
                      <button
                        type="button"
                        data-testid={`install-${item.id}`}
                        onClick={() => onInstallCatalogItem(item)}
                        className="flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] hover:bg-[var(--studio-accent-soft)] cursor-pointer"
                      >
                        <Plus className="h-3 w-3 text-[var(--studio-accent-text)]" />
                        <span>{item.kind === 'mcp' ? 'Add Server' : 'Install'}</span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* MCP SERVERS SUB-TAB */}
      {subTab === 'mcp' && (
        <div className="space-y-5">
          <form
            onSubmit={handleSubmitMcp}
            className="space-y-3 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4"
          >
            <div className="text-xs font-semibold text-[var(--studio-text-primary)]">
              Connect MCP Server (Built-in Browser or HTTP / Streamable-HTTP)
            </div>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <input
                type="text"
                value={mcpName}
                onChange={(e) => setMcpName(e.target.value)}
                placeholder="Server name (e.g. Local Filesystem)"
                aria-label="MCP server name"
                data-testid="mcp-name-input"
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
              <input
                type="text"
                value={mcpUrl}
                onChange={(e) => setMcpUrl(e.target.value)}
                placeholder="browser://mcp/memory or http://127.0.0.1:8787/mcp"
                aria-label="MCP endpoint URL"
                data-testid="mcp-url-input"
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 font-mono text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
            </div>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <input
                type="text"
                value={mcpDesc}
                onChange={(e) => setMcpDesc(e.target.value)}
                placeholder="Short description (optional)"
                aria-label="MCP description"
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
              <input
                type="password"
                value={mcpAuth}
                onChange={(e) => setMcpAuth(e.target.value)}
                placeholder="Optional Bearer token header"
                aria-label="MCP optional bearer token"
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 font-mono text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
            </div>
            {mcpFormError && (
              <div className="text-xs text-[var(--studio-danger-text)]">{mcpFormError}</div>
            )}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] text-[var(--studio-text-muted)]">
                Runs JSON-RPC 2.0 <span className="font-mono">initialize</span> &amp;{' '}
                <span className="font-mono">tools/list</span> directly from your browser.
              </span>
              <button
                type="submit"
                data-testid="add-mcp-server-btn"
                className="flex items-center gap-1.5 rounded-lg bg-[var(--studio-accent)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-on-accent)] transition-all hover:brightness-110 cursor-pointer"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>Add &amp; Sync</span>
              </button>
            </div>
          </form>

          {mcpServers.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-4 py-6 text-center text-xs text-[var(--studio-text-muted)]">
              No MCP servers configured yet. Add one above or pick a template from the Marketplace tab.
            </div>
          ) : (
            <div className="space-y-2.5">
              {mcpServers.map((srv) => {
                const isSyncing = syncingServerId === srv.id;
                const isTesting = testingServerId === srv.id;
                const builtin = isBuiltinBrowserMcpUrl(srv.endpointUrl);
                const testResult = testResults[srv.id];
                return (
                  <div
                    key={srv.id}
                    data-testid={`mcp-server-card-${srv.id}`}
                    className="space-y-2.5 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-3.5"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-xs font-semibold text-[var(--studio-text-primary)]">
                            {srv.name}
                          </span>
                          {builtin && (
                            <span className="rounded border border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] px-1.5 py-0.5 font-mono text-[9.5px] uppercase text-[var(--studio-success-text)]">
                              Built-in
                            </span>
                          )}
                          <span
                            className={`font-mono text-[10.5px] ${
                              srv.status === 'connected'
                                ? 'text-[var(--studio-success-text)]'
                                : srv.status === 'error'
                                  ? 'text-[var(--studio-danger-text)]'
                                  : 'text-[var(--studio-text-muted)]'
                            }`}
                          >
                            {srv.status === 'connected'
                              ? `connected · ${srv.tools.length} tool${srv.tools.length === 1 ? '' : 's'}`
                              : srv.status === 'error'
                                ? 'unreachable'
                                : 'not synced'}
                          </span>
                        </div>
                        <div className="mt-0.5 truncate font-mono text-[11px] text-[var(--studio-text-muted)]">
                          {srv.endpointUrl}
                        </div>
                        {srv.lastError && (
                          <div className="mt-1 text-[11px] text-[var(--studio-danger-text)]">
                            {srv.lastError}
                          </div>
                        )}
                      </div>

                      <div className="flex shrink-0 items-center gap-2">
                        {srv.status === 'connected' && srv.tools.length > 0 && (
                          <button
                            type="button"
                            disabled={isTesting}
                            data-testid={`mcp-test-${srv.id}`}
                            onClick={() => void handleTestServer(srv)}
                            className="flex items-center gap-1 rounded-lg border border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] px-2.5 py-1 text-xs text-[var(--studio-success-text)] transition-colors hover:brightness-110 disabled:opacity-50 cursor-pointer"
                          >
                            {isTesting ? (
                              <Loader2 className="h-3 w-3 animate-spin" />
                            ) : (
                              <Play className="h-3 w-3" />
                            )}
                            <span>{isTesting ? 'Testing…' : 'Test'}</span>
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={isSyncing}
                          onClick={() => onSyncMcpServer(srv.id)}
                          className="flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1 text-xs text-[var(--studio-text-secondary)] transition-colors hover:border-[var(--studio-accent-border)] hover:text-[var(--studio-text-primary)] disabled:opacity-50 cursor-pointer"
                        >
                          {isSyncing ? (
                            <Loader2 className="h-3 w-3 animate-spin text-[var(--studio-accent-text)]" />
                          ) : (
                            <RefreshCw className="h-3 w-3 text-[var(--studio-accent-text)]" />
                          )}
                          <span>Sync</span>
                        </button>
                        <button
                          type="button"
                          role="switch"
                          aria-checked={srv.enabled}
                          aria-label={`Toggle ${srv.name}`}
                          onClick={() => onToggleMcpServer(srv.id)}
                          className={`relative h-5 w-9 shrink-0 rounded-full transition-colors cursor-pointer ${
                            srv.enabled
                              ? 'bg-[var(--studio-accent)]'
                              : 'bg-[var(--studio-bg-active)]'
                          }`}
                        >
                          <span
                            className={`block h-3.5 w-3.5 rounded-full bg-white shadow-xs transition-transform ${
                              srv.enabled ? 'translate-x-[18px]' : 'translate-x-1'
                            }`}
                          />
                        </button>
                        <button
                          type="button"
                          onClick={() => onRemoveMcpServer(srv.id)}
                          aria-label={`Remove ${srv.name}`}
                          className="rounded p-1 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger-text)] cursor-pointer"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>

                    {srv.tools.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 border-t border-[var(--studio-border-hairline)] pt-2">
                        {srv.tools.map((t) => (
                          <span
                            key={t.qualifiedName}
                            title={t.description}
                            className="rounded border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2 py-0.5 font-mono text-[10.5px] text-[var(--studio-accent-text)]"
                          >
                            {t.name}
                          </span>
                        ))}
                      </div>
                    )}

                    {testResult && (
                      <div
                        data-testid={`mcp-test-output-${srv.id}`}
                        className={`rounded-lg border p-2.5 font-mono text-[11px] ${
                          testResult.ok
                            ? 'border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] text-[var(--studio-success-text)]'
                            : 'border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] text-[var(--studio-danger-text)]'
                        }`}
                      >
                        <div className="mb-1 text-[10px] uppercase tracking-wider text-[var(--studio-text-muted)]">
                          Test {testResult.tool} → {testResult.ok ? 'OK' : 'ERROR'}
                        </div>
                        <pre className="max-h-32 overflow-auto whitespace-pre-wrap break-words text-[10.5px] text-[var(--studio-text-primary)]">
                          {testResult.output}
                        </pre>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* SKILLS SUB-TAB */}
      {subTab === 'skills' && (
        <div className="space-y-5">
          <form
            onSubmit={handleSubmitSkill}
            className="space-y-3 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4"
          >
            <div className="text-xs font-semibold text-[var(--studio-text-primary)]">
              Create Custom Skill
            </div>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
              <input
                type="text"
                value={skillName}
                onChange={(e) => setSkillName(e.target.value)}
                placeholder="Skill name"
                aria-label="Custom skill name"
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
              <input
                type="text"
                value={skillDesc}
                onChange={(e) => setSkillDesc(e.target.value)}
                placeholder="Short summary"
                aria-label="Custom skill summary"
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
              <select
                value={skillCategory}
                onChange={(e) => setSkillCategory(e.target.value as PluginCategory)}
                aria-label="Custom skill category"
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              >
                <option value="coding">Coding</option>
                <option value="devops">DevOps</option>
                <option value="data">Data</option>
                <option value="research">Research</option>
                <option value="security">Security</option>
                <option value="custom">Custom</option>
              </select>
            </div>
            <textarea
              rows={2}
              value={skillInstructions}
              onChange={(e) => setSkillInstructions(e.target.value)}
              placeholder="Compact agent instructions applied whenever this skill is enabled…"
              aria-label="Custom skill instructions"
              className="w-full resize-y rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-2 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] text-[var(--studio-text-muted)]">
                Injected in dynamic turn context so static system-prompt KV snapshots stay 100% warm.
              </span>
              <button
                type="submit"
                disabled={!skillName.trim() || !skillInstructions.trim()}
                className="flex items-center gap-1.5 rounded-lg bg-[var(--studio-accent)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-on-accent)] transition-all hover:brightness-110 disabled:opacity-40 cursor-pointer"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>Add Skill</span>
              </button>
            </div>
          </form>

          {skills.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-4 py-6 text-center text-xs text-[var(--studio-text-muted)]">
              No skills installed yet. Install curated skills from the Marketplace tab or create one above.
            </div>
          ) : (
            <div className="space-y-2">
              {skills.map((skill) => (
                <div
                  key={skill.id}
                  className="flex items-start justify-between gap-4 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-4 py-3"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-[var(--studio-text-primary)]">
                        {skill.name}
                      </span>
                      <span className="font-mono text-[10.5px] text-[var(--studio-text-muted)]">
                        {skill.category} · v{skill.version}
                      </span>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-[var(--studio-text-secondary)]">
                      {skill.instructions}
                    </p>
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    <button
                      type="button"
                      role="switch"
                      aria-checked={skill.enabled}
                      aria-label={`Toggle ${skill.name}`}
                      onClick={() => onToggleSkill(skill.id)}
                      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors cursor-pointer ${
                        skill.enabled
                          ? 'bg-[var(--studio-accent)]'
                          : 'bg-[var(--studio-bg-active)]'
                      }`}
                    >
                      <span
                        className={`block h-3.5 w-3.5 rounded-full bg-white shadow-xs transition-transform ${
                          skill.enabled ? 'translate-x-[18px]' : 'translate-x-1'
                        }`}
                      />
                    </button>
                    <button
                      type="button"
                      onClick={() => onRemoveSkill(skill.id)}
                      aria-label={`Uninstall ${skill.name}`}
                      className="rounded p-1 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger-text)] cursor-pointer"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
