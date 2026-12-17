import { useEffect, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  FileCode2,
  Github,
  Globe,
  Pencil,
  Play,
  Plus,
  Settings,
  SlidersHorizontal,
  Trash2,
  Workflow,
  Wrench,
  X,
} from 'lucide-react';
import {
  AGENT_TOOL_REGISTRY,
  AgentToolCategory,
  AgentToolName,
} from '../engine/agentToolHarness';
import { ConvertedModelStatus } from '../engine/convertedModelClient';
import { ConversionProgressEvent } from '../engine/safetensorsConverter';
import { TernaryPlaneMode } from '../engine/ternaryBitPlaneKernel';
import { D11BenchmarkResult, StudioToolCallLog } from '../engine/d11Runtime';
import { RadialComparisonReport } from '../engine/hopf';
import { HarnessTarget } from './CursorChatPanel';
import {
  EndpointProfile,
  GenerationSettings,
  MaxOutputTokensSetting,
  SYSTEM_INSTRUCTION_PRESETS,
  ThinkingBudgetSetting,
} from '../engine/chatRuntimeLogic';
import {
  MarketplaceCatalogItem,
  McpServerConfig,
  PluginCategory,
  SkillAddon,
} from '../engine/pluginMarketplace';
import { ModelsView } from './ModelsView';
import { NativeUorlLoadedSession } from '../engine/nativeUorlChat';
import { ApiHarnessView } from './ApiHarnessView';
import {
  GitHubConnectionState,
  GitHubSettingsPanel,
} from './GitHubSettingsPanel';
import {
  type BrowserGatewayRequest,
  type BrowserGatewayResult,
  type BrowserLoopbackBridgeState,
} from '../engine/browserOpenAiGateway';
import { PluginsMarketplacePanel } from './PluginsMarketplacePanel';
import { StudioMemoryItem, StudioMemoryKind } from '../engine/studioMemories';
import {
  DiscoveredProjectRule,
  DiscoveredSlashWorkflow,
} from '../engine/projectRulesAndWorkflows';

export type SettingsTab = 'general' | 'models' | 'tools' | 'github';
export type StudioThemeId = 'obsidian' | 'midnight' | 'daylight';

const CAPABILITY_GROUPS: ReadonlyArray<{
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly tools: readonly AgentToolName[];
}> = [
  {
    id: 'workspace',
    label: 'Workspace Files',
    description: 'Read, search, edit, create, and delete workspace files.',
    tools: [
      'workspace_list',
      'workspace_read',
      'workspace_grep',
      'workspace_write',
      'workspace_replace',
      'workspace_delete',
    ],
  },
  {
    id: 'runtime',
    label: 'Shell & Python Sandbox',
    description: 'Run commands in the virtual Linux container and execute Python 3.12 + Matplotlib.',
    tools: ['linux_exec', 'python_exec'],
  },
  {
    id: 'planning',
    label: 'Planning, Subagents & Artifacts',
    description: 'Track structured checklists, delegate parallel subagents, publish artifacts, and switch views.',
    tools: ['task_plan', 'spawn_subagent', 'artifact_write', 'studio_view'],
  },
  {
    id: 'web-github',
    label: 'Web & GitHub Integration',
    description: 'Search public docs/Wikipedia and inspect, branch, push, or merge GitHub repositories.',
    tools: [
      'web_search',
      'github_fetch',
      'github_clone',
      'github_pull',
      'github_status',
      'github_push',
      'github_create_branch',
      'github_list_prs',
      'github_create_pr',
      'github_merge_pr',
    ],
  },
];

interface SettingsModalProps {
  open: boolean;
  activeTab: SettingsTab;
  onChangeTab: (tab: SettingsTab) => void;
  onClose: () => void;
  // Appearance & Quick Actions
  studioTheme?: StudioThemeId;
  onChangeStudioTheme?: (theme: StudioThemeId) => void;
  onToggleFocusMode?: () => void;
  onOpenShortcuts?: () => void;
  // General preferences
  toolPolicy: 'auto' | 'review';
  onChangeToolPolicy: (policy: 'auto' | 'review') => void;
  allowOnlineTools: boolean;
  onToggleOnlineTools: () => void;
  preserve4DFiber: boolean;
  onToggle4DFiber: () => void;
  gpuInferencePriority: boolean;
  onToggleGpuInferencePriority: () => void;
  showAgentRail?: boolean;
  onToggleAgentRail?: () => void;
  showRightPanel?: boolean;
  onToggleRightPanel?: () => void;
  onResetWorkspace?: () => void;
  sessionCount: number;
  artifactCount: number;
  onClearSessions: () => void;
  onClearArtifacts: () => void;
  onExportConversation: () => void;
  // Tools tab
  enabledTools: Readonly<Record<AgentToolName, boolean>>;
  onToggleTool: (name: AgentToolName) => void;
  onRunToolSample?: (name: AgentToolName) => void;
  recentToolCalls: readonly StudioToolCallLog[];
  // Models tab
  convertedStatus: ConvertedModelStatus;
  convertProgress: ConversionProgressEvent | null;
  isConvertingModel: boolean;
  convertError: string | null;
  useSparsemax: boolean;
  onToggleSparsemax: () => void;
  useSpeculativeD11: boolean;
  onToggleSpeculativeD11: () => void;
  maxOutputTokens: MaxOutputTokensSetting;
  onChangeMaxOutputTokens: (val: MaxOutputTokensSetting) => void;
  thinkingBudget: ThinkingBudgetSetting;
  onChangeThinkingBudget: (val: ThinkingBudgetSetting) => void;
  generationSettings: GenerationSettings;
  onChangeGenerationSettings: (next: GenerationSettings) => void;
  onConvertPreset: (repoId: string, numPlanes: TernaryPlaneMode) => void;
  onAbortConvert: () => void;
  onExportBinary: () => void;
  onImportBinaryFile: (file: File) => void;
  onImportBinaryUrl: (url: string) => void;
  onImportD11DraftFile: (file: File) => void;
  onClearD11Draft: () => void;
  onClearCache: () => void;
  benchmarkResult: D11BenchmarkResult | null;
  radialReport: RadialComparisonReport;
  onRunBenchmark: (tokenCount: number) => void;
  activeNativeUorl?: NativeUorlLoadedSession | null;
  onNativeUorlLoaded?: (session: NativeUorlLoadedSession, openInChat?: boolean) => void;
  // API Harness tab
  endpointProfiles: readonly EndpointProfile[];
  onAddEndpointProfile: (name: string, baseUrl: string, apiKey?: string) => Promise<void>;
  onRemoveEndpointProfile: (id: string) => void;
  onDiscoverEndpointProfile: (id: string) => Promise<void>;
  onDiscoverAllEndpoints: () => Promise<void>;
  discoveringEndpointId: string | null;
  harnessTarget: HarnessTarget;
  onSelectEndpointModel: (target: HarnessTarget) => void;
  onExecuteBrowserApiRequest?: (
    req: BrowserGatewayRequest,
    opts?: { onSseChunk?: (chunk: string) => void },
  ) => Promise<BrowserGatewayResult>;
  recordedTraceCount?: number;
  localLoadedModelCount?: number;
  bridgeState?: BrowserLoopbackBridgeState;
  onConnectBridge?: () => void;
  onDisconnectBridge?: () => void;
  // GitHub OAuth & Repo Sync tab
  githubConnection: GitHubConnectionState;
  onRefreshGitHubStatus: () => Promise<void>;
  onPullGitHubRepo: (repo: string, branch?: string) => Promise<{ ok: boolean; message: string }>;
  onPushGitHubRepo: (
    message: string,
    branch?: string,
  ) => Promise<{ ok: boolean; message: string; commitUrl?: string; branch?: string }>;
  onTokenConnect?: (token: string, remember: boolean) => Promise<{ ok: boolean; message: string }>;
  onTokenDisconnect?: () => Promise<void>;
  onGetGitStatus?: () => Promise<Array<{ status: string; path: string }>>;
  onCreatePullRequest?: (opts: {
    title: string;
    body: string;
    head: string;
    base?: string;
    draft?: boolean;
  }) => Promise<{ ok: boolean; message: string; htmlUrl?: string }>;
  onCreateGitHubBranch?: (
    branch: string,
    fromBranch?: string,
  ) => Promise<{ ok: boolean; message: string; branch?: string }>;
  onMergeGitHubPr?: (opts: {
    pullNumber: number;
    mergeMethod?: 'squash' | 'merge' | 'rebase';
    commitTitle?: string;
  }) => Promise<{ ok: boolean; message: string; sha?: string }>;
  // Plugins, Skills & MCP tab
  installedSkills: readonly SkillAddon[];
  mcpServers: readonly McpServerConfig[];
  syncingMcpServerId: string | null;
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
  onImportPluginBundle: (skills: SkillAddon[], servers: McpServerConfig[]) => void;
  // Rules & Persistent Memory tab
  studioMemories?: readonly StudioMemoryItem[];
  onAddStudioMemory?: (input: { kind: StudioMemoryKind; title: string; content: string }) => void;
  onToggleStudioMemory?: (id: string) => void;
  onUpdateStudioMemory?: (id: string, title: string, content: string) => void;
  onDeleteStudioMemory?: (id: string) => void;
  projectRules?: readonly DiscoveredProjectRule[];
  projectRulesEnabled?: boolean;
  onToggleProjectRules?: () => void;
  projectWorkflows?: readonly DiscoveredSlashWorkflow[];
  onOpenFile?: (path: string) => void;
  onRunWorkflow?: (workflow: DiscoveredSlashWorkflow) => void;
}

const TOOL_CATEGORIES: ReadonlyArray<{ id: 'all' | AgentToolCategory; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'workspace', label: 'Workspace' },
  { id: 'shell', label: 'Shell' },
  { id: 'planning', label: 'Planning' },
  { id: 'open-web', label: 'GitHub & Web' },
  { id: 'studio', label: 'Studio' },
];

export function SettingsModal({
  open,
  activeTab,
  onChangeTab,
  onClose,
  studioTheme = 'obsidian',
  onChangeStudioTheme,
  onToggleFocusMode,
  onOpenShortcuts,
  toolPolicy,
  onChangeToolPolicy,
  allowOnlineTools,
  onToggleOnlineTools,
  preserve4DFiber,
  onToggle4DFiber,
  gpuInferencePriority,
  onToggleGpuInferencePriority,
  onResetWorkspace,
  sessionCount,
  artifactCount,
  onClearSessions,
  onClearArtifacts,
  onExportConversation,
  enabledTools,
  onToggleTool,
  recentToolCalls,
  convertedStatus,
  convertProgress,
  isConvertingModel,
  convertError,
  useSparsemax,
  onToggleSparsemax,
  useSpeculativeD11,
  onToggleSpeculativeD11,
  maxOutputTokens,
  onChangeMaxOutputTokens,
  thinkingBudget,
  onChangeThinkingBudget,
  generationSettings,
  onChangeGenerationSettings,
  onConvertPreset,
  onAbortConvert,
  onExportBinary,
  onImportBinaryFile,
  onImportBinaryUrl,
  onImportD11DraftFile,
  onClearD11Draft,
  onClearCache,
  benchmarkResult,
  radialReport,
  onRunBenchmark,
  activeNativeUorl,
  onNativeUorlLoaded,
  endpointProfiles,
  onAddEndpointProfile,
  onRemoveEndpointProfile,
  onDiscoverEndpointProfile,
  onDiscoverAllEndpoints,
  discoveringEndpointId,
  harnessTarget,
  onSelectEndpointModel,
  onExecuteBrowserApiRequest,
  recordedTraceCount,
  localLoadedModelCount,
  bridgeState,
  onConnectBridge,
  onDisconnectBridge,
  githubConnection,
  onRefreshGitHubStatus,
  onPullGitHubRepo,
  onPushGitHubRepo,
  onTokenConnect,
  onTokenDisconnect,
  onGetGitStatus,
  onCreatePullRequest,
  onCreateGitHubBranch,
  onMergeGitHubPr,
  installedSkills,
  mcpServers,
  syncingMcpServerId,
  onInstallCatalogItem,
  onToggleSkill,
  onRemoveSkill,
  onCreateCustomSkill,
  onAddMcpServer,
  onToggleMcpServer,
  onRemoveMcpServer,
  onSyncMcpServer,
  onImportPluginBundle,
  studioMemories = [],
  onAddStudioMemory,
  onToggleStudioMemory,
  onUpdateStudioMemory,
  onDeleteStudioMemory,
  projectRules = [],
  projectRulesEnabled = true,
  onToggleProjectRules,
  projectWorkflows = [],
  onOpenFile,
  onRunWorkflow,
}: SettingsModalProps) {
  const [toolCategory, setToolCategory] = useState<'all' | AgentToolCategory>('all');
  const [showIndividualTools, setShowIndividualTools] = useState(false);
  const [toolsSubTab, setToolsSubTab] = useState<'tools' | 'rules' | 'plugins'>('tools');
  const [modelsSubTab, setModelsSubTab] = useState<'local' | 'providers'>('local');
  const [memKindDraft, setMemKindDraft] = useState<StudioMemoryKind>('rule');
  const [memTitleDraft, setMemTitleDraft] = useState('');
  const [memContentDraft, setMemContentDraft] = useState('');
  const [editingMemId, setEditingMemId] = useState<string | null>(null);
  const [editingMemTitle, setEditingMemTitle] = useState('');
  const [editingMemContent, setEditingMemContent] = useState('');

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const navItems: ReadonlyArray<{ id: SettingsTab; label: string; icon: typeof SlidersHorizontal }> = [
    { id: 'general', label: 'General', icon: SlidersHorizontal },
    { id: 'models', label: 'Models & Providers', icon: Cpu },
    { id: 'tools', label: 'Tools & Rules', icon: Wrench },
    { id: 'github', label: 'GitHub', icon: Github },
  ];

  const activeRulesAndMemoriesCount =
    studioMemories.filter((m) => m.enabled).length +
    (projectRulesEnabled ? projectRules.length : 0);

  const activePluginsCount =
    installedSkills.filter((s) => s.enabled).length +
    mcpServers.filter((s) => s.enabled).length;

  const enabledCount = Object.values(enabledTools).filter(Boolean).length;
  const visibleTools =
    toolCategory === 'all'
      ? AGENT_TOOL_REGISTRY
      : AGENT_TOOL_REGISTRY.filter((t) => t.category === toolCategory);

  const toggleCapabilityGroup = (tools: readonly AgentToolName[]) => {
    const anyEnabled = tools.some((t) => Boolean(enabledTools[t]));
    for (const toolName of tools) {
      if (Boolean(enabledTools[toolName]) === anyEnabled) {
        onToggleTool(toolName);
      }
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="UOR-R4 Studio Settings"
      className="studio-fade-in fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-2 backdrop-blur-md sm:p-4"
      onClick={onClose}
    >
      <div
        className="studio-modal-in studio-glass-modal flex h-[88vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-white/[0.12] sm:h-[84vh] md:flex-row"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Settings Navigation (horizontal strip on mobile, left sidebar on md+) */}
        <aside className="flex w-full shrink-0 flex-col border-b border-white/[0.06] bg-white/[0.015] p-2 md:w-[206px] md:border-r md:border-b-0 md:p-3">
          <div className="hidden items-center gap-2 px-2 pb-3 pt-1 md:flex">
            <Settings className="h-3.5 w-3.5 text-[#A1A1AA]" />
            <span className="text-xs font-semibold tracking-tight text-white">Settings</span>
          </div>

          <nav
            aria-label="Settings sections"
            className="flex flex-wrap gap-1 md:min-h-0 md:flex-1 md:flex-col md:flex-nowrap md:gap-0 md:space-y-0.5 md:overflow-y-auto"
          >
            {navItems.map((item) => {
              const Icon = item.icon;
              const selected = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  data-testid={`settings-tab-${item.id}`}
                  onClick={() => onChangeTab(item.id)}
                  className={`flex shrink-0 items-center justify-between gap-1.5 rounded-lg px-2 py-1 text-left text-[11px] font-medium whitespace-nowrap transition-all sm:px-2.5 sm:py-1.5 sm:text-xs md:w-full md:py-2 ${
                    selected
                      ? 'bg-white/[0.085] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
                      : 'text-[#848E9F] hover:bg-white/[0.04] hover:text-[#E2E6F0]'
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    <Icon
                      className={`h-3.5 w-3.5 ${selected ? 'text-white' : 'text-[#626B7E]'}`}
                    />
                    <span>{item.label}</span>
                  </span>
                  {item.id === 'tools' && (
                    <span className="font-mono text-[10px] tabular-nums text-[#7E8799]">
                      {enabledCount}
                      {activeRulesAndMemoriesCount + activePluginsCount > 0
                        ? `·${activeRulesAndMemoriesCount + activePluginsCount}`
                        : ''}
                    </span>
                  )}
                  {item.id === 'models' && endpointProfiles.length > 0 && (
                    <span className="font-mono text-[10px] tabular-nums text-[#7E8799]">
                      {endpointProfiles.length}
                    </span>
                  )}
                  {item.id === 'github' && githubConnection.connected && (
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" title="Connected" />
                  )}
                </button>
              );
            })}
          </nav>

          <div className="hidden border-t border-white/[0.05] px-2 pt-3 font-mono text-[10px] text-[#5B6478] md:block">
            <div>UOR-R4 Studio</div>
          </div>
        </aside>

        {/* Settings Main Content Area */}
        <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden bg-transparent">
          {/* Modal Top Bar */}
          <div className="flex h-11 shrink-0 items-center justify-between border-b border-white/[0.06] px-6">
            <h2 className="text-xs font-semibold text-white">
              {navItems.find((n) => n.id === activeTab)?.label ?? 'Settings'}
            </h2>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close settings"
              className="rounded-lg p-1.5 text-[#7E8799] transition-colors hover:bg-white/[0.07] hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {/* Scrollable Tab Pane */}
          <div data-testid="settings-scroll-pane" className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
            {activeTab === 'general' && (
              <div className="mx-auto max-w-2xl space-y-6 p-6">
                {onChangeStudioTheme && (
                  <div className="space-y-2.5">
                    <h3 className="text-xs font-medium text-[#98A3B8]">Appearance Theme</h3>
                    <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                      {(
                        [
                          {
                            id: 'obsidian',
                            label: 'Hopf Liquid Glass',
                            desc: 'Sapphire frost & 4D Hopf prism',
                            swatch: 'bg-[#040814] border-sky-400/35',
                            chip: 'bg-[#38bdf8]',
                          },
                          {
                            id: 'midnight',
                            label: 'Midnight Slate',
                            desc: 'Cool slate-blue contrast',
                            swatch: 'bg-[#0f1726] border-sky-400/25',
                            chip: 'bg-[#60a5fa]',
                          },
                          {
                            id: 'daylight',
                            label: 'Daylight Glass',
                            desc: 'Clean frosted light mode',
                            swatch: 'bg-[#eef2f7] border-slate-300',
                            chip: 'bg-[#0284c7]',
                          },
                        ] as const
                      ).map((opt) => {
                        const selected = studioTheme === opt.id;
                        return (
                          <button
                            key={opt.id}
                            type="button"
                            data-testid={`settings-theme-${opt.id}`}
                            onClick={() => onChangeStudioTheme(opt.id)}
                            className={`flex flex-col gap-1.5 rounded-2xl border p-3 text-left transition-all cursor-pointer ${
                              selected
                                ? 'border-[#38BDF8]/65 bg-[#38BDF8]/12 ring-1 ring-[#38BDF8]/35'
                                : 'border-white/[0.07] bg-white/[0.025] hover:border-white/[0.15] hover:bg-white/[0.05]'
                            }`}
                          >
                            <div className="flex items-center justify-between">
                              <span
                                className={`flex h-5 w-8 items-center justify-end rounded-md border px-1 ${opt.swatch}`}
                              >
                                <span className={`h-2 w-2 rounded-full ${opt.chip}`} />
                              </span>
                              {selected && (
                                <span className="font-mono text-[10px] font-medium text-[#7DD3FC]">
                                  Active
                                </span>
                              )}
                            </div>
                            <div className="text-xs font-medium text-white">{opt.label}</div>
                            <div className="text-[10.5px] text-[#788296]">{opt.desc}</div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {(onToggleFocusMode || onOpenShortcuts) && (
                  <div className="flex flex-wrap items-center gap-2">
                    {onToggleFocusMode && (
                      <button
                        type="button"
                        onClick={() => {
                          onClose();
                          onToggleFocusMode();
                        }}
                        className="rounded-xl border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-xs font-medium text-[#D6DCE9] transition-colors hover:border-white/[0.16] hover:bg-white/[0.07] hover:text-white cursor-pointer"
                      >
                        Toggle Zen Focus Mode (⌘⇧Z)
                      </button>
                    )}
                    {onOpenShortcuts && (
                      <button
                        type="button"
                        onClick={() => {
                          onClose();
                          onOpenShortcuts();
                        }}
                        className="rounded-xl border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-xs font-medium text-[#D6DCE9] transition-colors hover:border-white/[0.16] hover:bg-white/[0.07] hover:text-white cursor-pointer"
                      >
                        Keyboard Shortcuts (⌘⇧/)
                      </button>
                    )}
                  </div>
                )}

                <div>
                  <h3 className="text-xs font-medium text-[#98A3B8]">Agent &amp; Workspace</h3>
                </div>

                <div className="divide-y divide-white/[0.055] rounded-2xl border border-white/[0.065] bg-white/[0.025] shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]">
                  {/* Execution Policy */}
                  <div className="flex items-center justify-between gap-4 px-4 py-3.5">
                    <div>
                      <div className="text-xs font-medium text-white">Tool Execution Policy</div>
                      <div className="mt-0.5 text-[11px] text-[#788296]">
                        Auto runs tools seamlessly; Review asks before edits or commands.
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center rounded-lg border border-white/[0.07] bg-white/[0.03] p-0.5 text-xs">
                      <button
                        type="button"
                        onClick={() => onChangeToolPolicy('auto')}
                        className={`rounded-md px-2.5 py-1 font-medium transition-all ${
                          toolPolicy === 'auto'
                            ? 'bg-white/[0.11] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                            : 'text-[#7E889C] hover:text-white'
                        }`}
                      >
                        Auto
                      </button>
                      <button
                        type="button"
                        onClick={() => onChangeToolPolicy('review')}
                        className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                          toolPolicy === 'review'
                            ? 'bg-[#192030] text-white'
                            : 'text-[#7E889C] hover:text-white'
                        }`}
                      >
                        Review
                      </button>
                    </div>
                  </div>

                  {/* Open-Web Access */}
                  <div className="flex items-center justify-between gap-4 px-4 py-3.5">
                    <div>
                      <div className="flex items-center gap-1.5 text-xs font-medium text-white">
                        <Globe className="h-3.5 w-3.5 text-[#4ADE80]" />
                        <span>Open-Web &amp; GitHub Tools</span>
                      </div>
                      <div className="mt-0.5 text-[11px] text-[#788296]">
                        Public Wikipedia search and GitHub repository inspection.
                      </div>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={allowOnlineTools}
                      aria-label="Toggle Open-Web tools"
                      onClick={onToggleOnlineTools}
                      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                        allowOnlineTools ? 'bg-[#4F8BFF]' : 'bg-[#212735]'
                      }`}
                    >
                      <span
                        className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                          allowOnlineTools ? 'translate-x-[18px]' : 'translate-x-1'
                        }`}
                      />
                    </button>
                  </div>

                  {/* 4D Hopf Geometry */}
                  <div className="flex items-center justify-between gap-4 px-4 py-3.5">
                    <div>
                      <div className="text-xs font-medium text-white">4D Hopf Radial Fiber</div>
                      <div className="mt-0.5 text-[11px] text-[#788296]">
                        Preserve the U(1) radial phase fiber on S³ → S² × S¹ (off = 2D Ablated).
                      </div>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={preserve4DFiber}
                      aria-label="Toggle 4D Kept-Fibre"
                      onClick={onToggle4DFiber}
                      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                        preserve4DFiber ? 'bg-[#38BDF8]' : 'bg-[#212735]'
                      }`}
                    >
                      <span
                        className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                          preserve4DFiber ? 'translate-x-[18px]' : 'translate-x-1'
                        }`}
                      />
                    </button>
                  </div>

                  {/* GPU Inference Priority */}
                  <div className="flex items-center justify-between gap-4 px-4 py-3.5">
                    <div>
                      <div className="text-xs font-medium text-white">GPU Inference Priority</div>
                      <div className="mt-0.5 text-[11px] text-[#788296]">
                        Pause background 4D Hopf animation during generation to save GPU headroom.
                      </div>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      data-testid="gpu-priority-toggle"
                      aria-checked={gpuInferencePriority}
                      aria-label="Toggle GPU Inference Priority"
                      onClick={onToggleGpuInferencePriority}
                      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                        gpuInferencePriority ? 'bg-[#38BDF8]' : 'bg-[#212735]'
                      }`}
                    >
                      <span
                        className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                          gpuInferencePriority ? 'translate-x-[18px]' : 'translate-x-1'
                        }`}
                      />
                    </button>
                  </div>
                </div>

                {/* Local Browser Data */}
                <div className="space-y-2.5">
                  <h3 className="text-xs font-medium text-[#98A3B8]">Local Browser Storage</h3>
                  <div className="divide-y divide-white/[0.05] rounded-2xl border border-white/[0.055] bg-white/[0.02]">
                    <div className="flex items-center justify-between gap-4 px-4 py-3">
                      <div>
                        <div className="text-xs font-medium text-white">Conversations</div>
                        <div className="font-mono text-[11px] tabular-nums text-[#747E93]">
                          {sessionCount} saved thread{sessionCount === 1 ? '' : 's'}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={onExportConversation}
                          className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[#A8B4CA] transition-colors hover:bg-white/[0.07] hover:text-white"
                        >
                          <Download className="h-3.5 w-3.5 text-[#7AA8FF]" />
                          <span>Export .md</span>
                        </button>
                        <button
                          type="button"
                          onClick={onClearSessions}
                          className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[#8E98AC] transition-colors hover:bg-rose-500/15 hover:text-[#FCA5A5]"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          <span>Reset</span>
                        </button>
                      </div>
                    </div>
                    <div className="flex items-center justify-between gap-4 px-4 py-3">
                      <div>
                        <div className="text-xs font-medium text-white">Published Artifacts</div>
                        <div className="font-mono text-[11px] tabular-nums text-[#747E93]">
                          {artifactCount} Markdown artifact{artifactCount === 1 ? '' : 's'}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={onClearArtifacts}
                        disabled={artifactCount === 0}
                        className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[#8E98AC] transition-colors hover:bg-rose-500/15 hover:text-[#FCA5A5] disabled:opacity-40"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        <span>Clear</span>
                      </button>
                    </div>
                    {onResetWorkspace && (
                      <div className="flex items-center justify-between gap-4 px-4 py-3">
                        <div>
                          <div className="text-xs font-medium text-white">Demo Workspace Files</div>
                          <div className="mt-0.5 text-[11px] text-[#747E93]">
                            Restore clean built-in files and clear dirty browser edits.
                          </div>
                        </div>
                        <button
                          type="button"
                          data-testid="reset-workspace-btn"
                          onClick={onResetWorkspace}
                          className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[#8E98AC] transition-colors hover:bg-rose-500/15 hover:text-[#FCA5A5] cursor-pointer"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          <span>Reset Sandbox</span>
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {activeTab === 'tools' && (
              <div className="mx-auto max-w-3xl space-y-6 p-6">
                <div
                  data-testid="settings-tools-subtabs"
                  role="tablist"
                  aria-label="Tools and Rules sections"
                  className="inline-flex flex-wrap items-center gap-1 rounded-xl border border-white/[0.09] bg-white/[0.03] p-1 text-xs font-medium"
                >
                  {(
                    [
                      { id: 'tools', label: `Capabilities & Tools (${enabledCount})` },
                      {
                        id: 'rules',
                        label: `Rules & Memory${activeRulesAndMemoriesCount > 0 ? ` (${activeRulesAndMemoriesCount})` : ''}`,
                      },
                      {
                        id: 'plugins',
                        label: `Skills & MCP${activePluginsCount > 0 ? ` (${activePluginsCount})` : ''}`,
                      },
                    ] as const
                  ).map((st) => (
                    <button
                      key={st.id}
                      type="button"
                      role="tab"
                      aria-selected={toolsSubTab === st.id}
                      onClick={() => setToolsSubTab(st.id)}
                      className={`rounded-lg px-3 py-1.5 transition-colors cursor-pointer ${
                        toolsSubTab === st.id
                          ? 'bg-white/[0.12] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.12)]'
                          : 'text-[#8FA3C8] hover:text-white'
                      }`}
                    >
                      {st.label}
                    </button>
                  ))}
                </div>

                {/* Capabilities & Individual Tools */}
                {toolsSubTab === 'tools' && (
                <section className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h3 className="text-sm font-semibold text-white">Capabilities &amp; Tools</h3>
                      <p className="mt-0.5 text-xs text-[#7D879B]">
                        Shared across the 4D Hopf Agent, local checkpoints, and saved endpoints.
                      </p>
                    </div>
                    <span className="font-mono text-xs tabular-nums text-[#8F99AD]">
                      {enabledCount}/{AGENT_TOOL_REGISTRY.length} enabled
                    </span>
                  </div>

                  {/* 4 Capability Group Switches */}
                  <div className="divide-y divide-white/[0.06] rounded-2xl border border-white/[0.07] bg-white/[0.02]">
                    {CAPABILITY_GROUPS.map((group) => {
                      const activeInGroup = group.tools.filter((t) => Boolean(enabledTools[t])).length;
                      const groupOn = activeInGroup > 0;
                      return (
                        <div
                          key={group.id}
                          className="flex items-center justify-between gap-4 px-4 py-3"
                        >
                          <div className="min-w-0">
                            <div className="flex items-center gap-2">
                              <span className="text-xs font-medium text-white">{group.label}</span>
                              <span className="font-mono text-[10px] tabular-nums text-[#717B8E]">
                                {activeInGroup}/{group.tools.length}
                              </span>
                            </div>
                            <div className="mt-0.5 text-[11px] text-[#7C869A]">{group.description}</div>
                          </div>
                          <button
                            type="button"
                            role="switch"
                            aria-checked={groupOn}
                            aria-label={`Toggle ${group.label}`}
                            onClick={() => toggleCapabilityGroup(group.tools)}
                            className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                              groupOn ? 'bg-[#38BDF8]' : 'bg-[#23232B]'
                            }`}
                          >
                            <span
                              className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                                groupOn ? 'translate-x-[18px]' : 'translate-x-1'
                              }`}
                            />
                          </button>
                        </div>
                      );
                    })}
                  </div>

                  {/* Collapsible Individual Tools Accordion */}
                  <div className="rounded-2xl border border-white/[0.06] bg-white/[0.015]">
                    <button
                      type="button"
                      onClick={() => setShowIndividualTools((v) => !v)}
                      className="flex w-full items-center justify-between px-4 py-2.5 text-left text-xs font-medium text-[#B8C2D6] transition-colors hover:text-white"
                    >
                      <span className="flex items-center gap-2">
                        {showIndividualTools ? (
                          <ChevronDown className="h-3.5 w-3.5 text-[#7E8799]" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5 text-[#7E8799]" />
                        )}
                        <span>Advanced: Individual Tools ({enabledCount}/{AGENT_TOOL_REGISTRY.length})</span>
                      </span>
                      <span className="font-mono text-[10px] text-[#717B8E]">
                        {showIndividualTools ? 'Hide' : 'Configure'}
                      </span>
                    </button>

                    {showIndividualTools && (
                      <div className="border-t border-white/[0.06] p-4 space-y-3">
                        <div className="flex flex-wrap items-center gap-1 border-b border-white/[0.055] pb-3">
                          {TOOL_CATEGORIES.map((cat) => (
                            <button
                              key={cat.id}
                              type="button"
                              onClick={() => setToolCategory(cat.id)}
                              className={`rounded-lg px-2.5 py-1 text-xs font-medium transition-colors ${
                                toolCategory === cat.id
                                  ? 'bg-white/[0.09] text-white'
                                  : 'text-[#7D879B] hover:bg-white/[0.04] hover:text-white'
                              }`}
                            >
                              {cat.label}
                            </button>
                          ))}
                        </div>

                        <div className="divide-y divide-white/[0.05] rounded-xl border border-white/[0.055] bg-white/[0.015]">
                          {visibleTools.map((tool) => {
                            const isOn = Boolean(enabledTools[tool.name]);
                            return (
                              <div
                                key={tool.name}
                                className="flex items-center justify-between gap-4 px-3.5 py-2.5"
                              >
                                <div className="min-w-0">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span className="text-xs font-medium text-white">
                                      {tool.label}
                                    </span>
                                    <span className="rounded bg-white/[0.05] px-1.5 py-0.5 font-mono text-[10.5px] text-[#A1A1AA]">
                                      {tool.name}
                                    </span>
                                    {tool.requiresReviewInSafeMode && (
                                      <span className="font-mono text-[10px] text-[#7D88A0]">
                                        · reviewable
                                      </span>
                                    )}
                                  </div>
                                  <div className="mt-0.5 text-[11px] text-[#7C869A]">{tool.description}</div>
                                </div>

                                <button
                                  type="button"
                                  role="switch"
                                  aria-checked={isOn}
                                  aria-label={`Toggle ${tool.name}`}
                                  onClick={() => onToggleTool(tool.name)}
                                  className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                                    isOn ? 'bg-[#38BDF8]' : 'bg-[#23232B]'
                                  }`}
                                >
                                  <span
                                    className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                                      isOn ? 'translate-x-[18px]' : 'translate-x-1'
                                    }`}
                                  />
                                </button>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>

                  {recentToolCalls.length > 0 && (
                    <div className="space-y-2 border-t border-white/[0.055] pt-4">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-medium text-[#98A3B8]">Recent Tool Runs</span>
                        <span className="font-mono text-[11px] tabular-nums text-[#6E778B]">
                          {recentToolCalls.length}
                        </span>
                      </div>
                      <div className="space-y-1.5">
                        {recentToolCalls.slice(0, 6).map((tc, i) => (
                          <div
                            key={`${tc.name}-${i}`}
                            className="rounded-xl border border-white/[0.05] bg-white/[0.02] px-3 py-2 font-mono text-[11px]"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-medium text-[#DCE1EC]">{tc.name}</span>
                              <span className={tc.ok ? 'text-[#4ADE80]' : 'text-[#FCA5A5]'}>
                                {tc.ok ? `${tc.durationMs}ms` : 'ERR'}
                              </span>
                            </div>
                            <div className="mt-1 truncate text-[#7A8499]">{tc.output}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </section>
                )}

                {/* Rules & Persistent Memory */}
                {toolsSubTab === 'rules' && (
                <div
                  data-testid="settings-rules-panel"
                  className="space-y-6"
                >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-sm font-semibold text-white">Rules &amp; Persistent Memory</h3>
                    <p className="mt-0.5 text-xs text-[#7D879B]">
                      Enabled rules, memories, and workspace instructions (e.g.{' '}
                      <code className="font-mono text-[#93C5FD]">AGENTS.md</code>) ground every new turn.
                      Use <code className="font-mono text-[#6EE7B7]">/learn &lt;rule&gt;</code> in chat anytime.
                    </p>
                  </div>
                </div>

                {onAddStudioMemory && (
                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      const clean = memContentDraft.trim();
                      if (!clean) return;
                      onAddStudioMemory({
                        kind: memKindDraft,
                        title: memTitleDraft.trim(),
                        content: clean,
                      });
                      setMemTitleDraft('');
                      setMemContentDraft('');
                    }}
                    className="space-y-2.5 rounded-2xl border border-white/[0.08] bg-white/[0.025] p-4"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-medium text-[#DCE4F4]">Add Rule or Memory</span>
                      <div className="inline-flex items-center rounded-lg bg-white/[0.04] p-0.5 text-[11px] ring-1 ring-inset ring-white/[0.06]">
                        <button
                          type="button"
                          onClick={() => setMemKindDraft('rule')}
                          className={`rounded-md px-2.5 py-0.5 font-medium transition-colors ${
                            memKindDraft === 'rule'
                              ? 'bg-[#38BDF8]/20 text-[#7DD3FC]'
                              : 'text-[#848E9F] hover:text-white'
                          }`}
                        >
                          Rule
                        </button>
                        <button
                          type="button"
                          onClick={() => setMemKindDraft('memory')}
                          className={`rounded-md px-2.5 py-0.5 font-medium transition-colors ${
                            memKindDraft === 'memory'
                              ? 'bg-[#34D399]/20 text-[#6EE7B7]'
                              : 'text-[#848E9F] hover:text-white'
                          }`}
                        >
                          Memory
                        </button>
                      </div>
                    </div>
                    <input
                      type="text"
                      value={memTitleDraft}
                      onChange={(e) => setMemTitleDraft(e.target.value)}
                      placeholder="Short title (optional, e.g. Build Checks)"
                      aria-label="Rule or memory title"
                      className="w-full rounded-lg border border-white/[0.08] bg-[#070A10] px-3 py-1.5 text-xs text-white placeholder-[#5C667A] focus:border-[#38BDF8]/50 focus:outline-none"
                    />
                    <textarea
                      rows={2}
                      value={memContentDraft}
                      onChange={(e) => setMemContentDraft(e.target.value)}
                      placeholder="Instruction or durable project fact (e.g. 'Always run npm run lint after TypeScript edits')"
                      aria-label="Rule or memory content"
                      data-testid="studio-memory-content-input"
                      className="w-full resize-none rounded-lg border border-white/[0.08] bg-[#070A10] px-3 py-2 text-xs text-white placeholder-[#5C667A] focus:border-[#38BDF8]/50 focus:outline-none"
                    />
                    <div className="flex justify-end">
                      <button
                        type="submit"
                        disabled={!memContentDraft.trim()}
                        data-testid="add-studio-memory-btn"
                        className="inline-flex items-center gap-1.5 rounded-lg bg-[#38BDF8] px-3 py-1.5 text-xs font-semibold text-[#090B0F] hover:bg-[#7DD3FC] disabled:opacity-40 cursor-pointer"
                      >
                        <Plus className="h-3.5 w-3.5" />
                        <span>Save {memKindDraft === 'memory' ? 'Memory' : 'Rule'}</span>
                      </button>
                    </div>
                  </form>
                )}

                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <h4 className="text-xs font-medium text-[#98A3B8]">
                      Saved Studio Rules &amp; Memories ({studioMemories.length})
                    </h4>
                  </div>
                  {studioMemories.length === 0 ? (
                    <div className="rounded-2xl border border-white/[0.06] bg-white/[0.015] px-4 py-4 text-xs text-[#7D879B]">
                      No saved Studio rules yet. Add one above or type{' '}
                      <code className="font-mono text-[#7DD3FC]">/learn Keep diffs concise</code> in chat.
                    </div>
                  ) : (
                    <div className="divide-y divide-white/[0.05] rounded-2xl border border-white/[0.06] bg-white/[0.02]">
                      {studioMemories.map((item) => {
                        const isEditing = editingMemId === item.id;
                        return (
                          <div key={item.id} className="space-y-2 px-4 py-3">
                            {isEditing ? (
                              <div className="space-y-2">
                                <input
                                  type="text"
                                  value={editingMemTitle}
                                  onChange={(e) => setEditingMemTitle(e.target.value)}
                                  className="w-full rounded-lg border border-white/[0.1] bg-[#070A10] px-2.5 py-1 text-xs text-white focus:border-[#38BDF8]/50 focus:outline-none"
                                />
                                <textarea
                                  rows={2}
                                  value={editingMemContent}
                                  onChange={(e) => setEditingMemContent(e.target.value)}
                                  className="w-full resize-none rounded-lg border border-white/[0.1] bg-[#070A10] px-2.5 py-1.5 text-xs text-white focus:border-[#38BDF8]/50 focus:outline-none"
                                />
                                <div className="flex justify-end gap-1.5">
                                  <button
                                    type="button"
                                    onClick={() => setEditingMemId(null)}
                                    className="rounded-md border border-white/[0.1] px-2.5 py-1 text-[11px] text-[#9BA5B8] hover:text-white"
                                  >
                                    Cancel
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => {
                                      if (onUpdateStudioMemory && editingMemContent.trim()) {
                                        onUpdateStudioMemory(
                                          item.id,
                                          editingMemTitle.trim() || item.title,
                                          editingMemContent.trim()
                                        );
                                      }
                                      setEditingMemId(null);
                                    }}
                                    className="inline-flex items-center gap-1 rounded-md bg-[#34D399] px-2.5 py-1 text-[11px] font-semibold text-[#06130C] hover:bg-[#6EE7B7]"
                                  >
                                    <Check className="h-3 w-3" />
                                    <span>Save</span>
                                  </button>
                                </div>
                              </div>
                            ) : (
                              <div className="flex items-start justify-between gap-3">
                                <div className="min-w-0 flex-1">
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span
                                      className={`rounded-full px-1.5 py-0.5 font-mono text-[9.5px] uppercase ${
                                        item.kind === 'memory'
                                          ? 'bg-[#34D399]/15 text-[#6EE7B7]'
                                          : 'bg-[#38BDF8]/15 text-[#7DD3FC]'
                                      }`}
                                    >
                                      {item.kind}
                                    </span>
                                    <span className="truncate text-xs font-medium text-white">
                                      {item.title}
                                    </span>
                                  </div>
                                  <p className="mt-1 break-words text-[11.5px] leading-relaxed text-[#9AA4B8]">
                                    {item.content}
                                  </p>
                                </div>
                                <div className="flex shrink-0 items-center gap-1.5">
                                  {onToggleStudioMemory && (
                                    <button
                                      type="button"
                                      role="switch"
                                      aria-checked={item.enabled}
                                      aria-label={`Toggle ${item.title}`}
                                      onClick={() => onToggleStudioMemory(item.id)}
                                      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                                        item.enabled ? 'bg-[#34D399]' : 'bg-[#212735]'
                                      }`}
                                    >
                                      <span
                                        className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                                          item.enabled ? 'translate-x-[18px]' : 'translate-x-1'
                                        }`}
                                      />
                                    </button>
                                  )}
                                  {onUpdateStudioMemory && (
                                    <button
                                      type="button"
                                      onClick={() => {
                                        setEditingMemId(item.id);
                                        setEditingMemTitle(item.title);
                                        setEditingMemContent(item.content);
                                      }}
                                      aria-label={`Edit ${item.title}`}
                                      className="rounded p-1 text-[#7E8799] hover:bg-white/[0.08] hover:text-white"
                                    >
                                      <Pencil className="h-3.5 w-3.5" />
                                    </button>
                                  )}
                                  {onDeleteStudioMemory && (
                                    <button
                                      type="button"
                                      onClick={() => onDeleteStudioMemory(item.id)}
                                      aria-label={`Delete ${item.title}`}
                                      className="rounded p-1 text-[#7E8799] hover:bg-rose-500/15 hover:text-rose-300"
                                    >
                                      <Trash2 className="h-3.5 w-3.5" />
                                    </button>
                                  )}
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Discovered Workspace Rules */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <h4 className="text-xs font-medium text-[#98A3B8]">
                      Workspace Rule Files ({projectRules.length})
                    </h4>
                    {onToggleProjectRules && (
                      <button
                        type="button"
                        onClick={onToggleProjectRules}
                        className={`rounded-lg border px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                          projectRulesEnabled
                            ? 'border-emerald-500/35 bg-emerald-500/12 text-[#6EE7B7]'
                            : 'border-white/[0.1] bg-white/[0.04] text-[#8E98AC]'
                        }`}
                      >
                        {projectRulesEnabled ? 'Workspace Rules Active' : 'Workspace Rules Paused'}
                      </button>
                    )}
                  </div>
                  {projectRules.length === 0 ? (
                    <div className="rounded-2xl border border-white/[0.06] bg-white/[0.015] px-4 py-3 text-xs text-[#7D879B]">
                      No <code className="font-mono">AGENTS.md</code> or{' '}
                      <code className="font-mono">.antigravity/rules/*</code> files discovered in the active workspace.
                    </div>
                  ) : (
                    <div className="divide-y divide-white/[0.05] rounded-2xl border border-white/[0.06] bg-white/[0.02]">
                      {projectRules.map((rule) => (
                        <div key={rule.id} className="flex items-center justify-between gap-3 px-4 py-3">
                          <div className="min-w-0">
                            <div className="flex items-center gap-2 font-mono text-xs text-white">
                              <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[#7DD3FC]" />
                              <span className="truncate">{rule.path}</span>
                            </div>
                            <div className="mt-0.5 truncate text-[11px] text-[#848E9F]">
                              {rule.title}
                            </div>
                          </div>
                          {onOpenFile && (
                            <button
                              type="button"
                              onClick={() => {
                                onClose();
                                onOpenFile(rule.path);
                              }}
                              className="shrink-0 rounded-lg border border-white/[0.1] bg-white/[0.04] px-2.5 py-1 text-[11px] text-[#CFD8EA] hover:border-white/[0.2] hover:text-white cursor-pointer"
                            >
                              Open
                            </button>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Discovered Slash Workflows */}
                {projectWorkflows.length > 0 && (
                  <div className="space-y-2">
                    <h4 className="text-xs font-medium text-[#98A3B8]">
                      Workspace Slash Workflows ({projectWorkflows.length})
                    </h4>
                    <div className="divide-y divide-white/[0.05] rounded-2xl border border-white/[0.06] bg-white/[0.02]">
                      {projectWorkflows.map((wf) => (
                        <div key={wf.id} className="flex items-center justify-between gap-3 px-4 py-3">
                          <div className="min-w-0">
                            <div className="flex items-center gap-2 font-mono text-xs text-[#6EE7B7]">
                              <Workflow className="h-3.5 w-3.5 shrink-0" />
                              <span>{wf.command}</span>
                              <span className="font-sans font-medium text-white">· {wf.title}</span>
                            </div>
                            <div className="mt-0.5 truncate text-[11px] text-[#848E9F]">
                              {wf.description} ({wf.sourcePath})
                            </div>
                          </div>
                          <div className="flex shrink-0 items-center gap-1.5">
                            {onOpenFile && (
                              <button
                                type="button"
                                onClick={() => {
                                  onClose();
                                  onOpenFile(wf.sourcePath);
                                }}
                                className="rounded-lg border border-white/[0.1] bg-white/[0.04] px-2 py-1 text-[11px] text-[#CFD8EA] hover:text-white cursor-pointer"
                              >
                                Edit
                              </button>
                            )}
                            {onRunWorkflow && (
                              <button
                                type="button"
                                onClick={() => {
                                  onClose();
                                  onRunWorkflow(wf);
                                }}
                                className="inline-flex items-center gap-1 rounded-lg bg-[#34D399]/18 px-2.5 py-1 text-[11px] font-medium text-[#6EE7B7] hover:bg-[#34D399]/30 hover:text-white cursor-pointer"
                              >
                                <Play className="h-3 w-3" />
                                <span>Run</span>
                              </button>
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                {/* Consolidated Custom System Instructions */}
                <div data-testid="custom-instructions-section" className="space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <h4 className="text-xs font-medium text-[#98A3B8]">Custom System Instructions</h4>
                    {generationSettings.customInstructions.trim() && (
                      <button
                        type="button"
                        onClick={() =>
                          onChangeGenerationSettings({
                            ...generationSettings,
                            customInstructions: '',
                          })
                        }
                        className="font-mono text-[11px] text-[#7E889C] hover:text-white"
                      >
                        Clear
                      </button>
                    )}
                  </div>

                  <div className="space-y-2.5 rounded-2xl border border-white/[0.055] bg-white/[0.02] p-3.5">
                    <textarea
                      data-testid="custom-instructions-input"
                      rows={3}
                      value={generationSettings.customInstructions}
                      onChange={(e) =>
                        onChangeGenerationSettings({
                          ...generationSettings,
                          customInstructions: e.target.value,
                        })
                      }
                      placeholder="Always reply concisely, explain trade-offs before editing files…"
                      aria-label="Custom system instructions"
                      className="w-full resize-y rounded-xl border border-white/[0.06] bg-white/[0.025] px-3 py-2 text-xs leading-relaxed text-white placeholder-[#535C6E] focus:border-white/[0.18] focus:outline-none"
                    />
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="mr-1 text-[11px] text-[#6B7487]">Presets:</span>
                      {SYSTEM_INSTRUCTION_PRESETS.map((preset) => (
                        <button
                          key={preset.id}
                          type="button"
                          onClick={() =>
                            onChangeGenerationSettings({
                              ...generationSettings,
                              customInstructions: preset.text,
                            })
                          }
                          className="rounded-lg border border-white/[0.05] bg-white/[0.03] px-2.5 py-1 text-[11px] text-[#B8C2D6] transition-colors hover:border-white/[0.12] hover:bg-white/[0.07] hover:text-white"
                        >
                          {preset.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
                </div>
                )}

                {/* Plugins & MCP Servers */}
                {toolsSubTab === 'plugins' && (
                <div>
                  <PluginsMarketplacePanel
                    skills={installedSkills}
                    mcpServers={mcpServers}
                    syncingServerId={syncingMcpServerId}
                    onInstallCatalogItem={onInstallCatalogItem}
                    onToggleSkill={onToggleSkill}
                    onRemoveSkill={onRemoveSkill}
                    onCreateCustomSkill={onCreateCustomSkill}
                    onAddMcpServer={onAddMcpServer}
                    onToggleMcpServer={onToggleMcpServer}
                    onRemoveMcpServer={onRemoveMcpServer}
                    onSyncMcpServer={onSyncMcpServer}
                    onImportBundle={onImportPluginBundle}
                  />
                </div>
                )}
              </div>
            )}

            {activeTab === 'models' && (
              <div>
                <div className="border-b border-white/[0.07] px-6 py-3">
                  <div
                    data-testid="settings-models-subtabs"
                    role="tablist"
                    aria-label="Model and provider sections"
                    className="inline-flex flex-wrap items-center gap-1 rounded-xl border border-white/[0.09] bg-white/[0.03] p-1 text-xs font-medium"
                  >
                    <button
                      type="button"
                      role="tab"
                      aria-selected={modelsSubTab === 'local'}
                      onClick={() => setModelsSubTab('local')}
                      className={`rounded-lg px-3 py-1.5 transition-colors cursor-pointer ${
                        modelsSubTab === 'local'
                          ? 'bg-white/[0.12] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.12)]'
                          : 'text-[#8FA3C8] hover:text-white'
                      }`}
                    >
                      Local &amp; Native Models
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={modelsSubTab === 'providers'}
                      onClick={() => setModelsSubTab('providers')}
                      className={`rounded-lg px-3 py-1.5 transition-colors cursor-pointer ${
                        modelsSubTab === 'providers'
                          ? 'bg-white/[0.12] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.12)]'
                          : 'text-[#8FA3C8] hover:text-white'
                      }`}
                    >
                      Providers &amp; API Gateway
                      {endpointProfiles.length > 0 ? ` (${endpointProfiles.length})` : ''}
                    </button>
                  </div>
                </div>
                {modelsSubTab === 'local' ? (
                <ModelsView
                  status={convertedStatus}
                  progress={convertProgress}
                  isConverting={isConvertingModel}
                  error={convertError}
                  useSparsemax={useSparsemax}
                  onToggleSparsemax={onToggleSparsemax}
                  useSpeculativeD11={useSpeculativeD11}
                  onToggleSpeculativeD11={onToggleSpeculativeD11}
                  maxOutputTokens={maxOutputTokens}
                  onChangeMaxOutputTokens={onChangeMaxOutputTokens}
                  thinkingBudget={thinkingBudget}
                  onChangeThinkingBudget={onChangeThinkingBudget}
                  generationSettings={generationSettings}
                  onChangeGenerationSettings={onChangeGenerationSettings}
                  onConvertPreset={onConvertPreset}
                  onAbortConvert={onAbortConvert}
                  onExportBinary={onExportBinary}
                  onImportBinaryFile={onImportBinaryFile}
                  onImportBinaryUrl={onImportBinaryUrl}
                  onImportD11DraftFile={onImportD11DraftFile}
                  onClearD11Draft={onClearD11Draft}
                  onClearCache={onClearCache}
                  benchmarkResult={benchmarkResult}
                  radialReport={radialReport}
                  onRunBenchmark={onRunBenchmark}
                  activeNativeUorl={activeNativeUorl}
                  onNativeUorlLoaded={onNativeUorlLoaded}
                />
                ) : (
                  <ApiHarnessView
                    loadedModelId={
                      convertedStatus.loaded && convertedStatus.config
                        ? convertedStatus.config.modelId
                        : activeNativeUorl
                          ? `uorl-v${activeNativeUorl.version}`
                          : 'uor-r4-d11'
                    }
                    endpointProfiles={endpointProfiles}
                    onAddEndpointProfile={onAddEndpointProfile}
                    onRemoveEndpointProfile={onRemoveEndpointProfile}
                    onDiscoverEndpointProfile={onDiscoverEndpointProfile}
                    onDiscoverAllEndpoints={onDiscoverAllEndpoints}
                    discoveringEndpointId={discoveringEndpointId}
                    harnessTarget={harnessTarget}
                    onSelectEndpointModel={(target) => {
                      onSelectEndpointModel(target);
                      onClose();
                    }}
                    onExecuteBrowserApiRequest={onExecuteBrowserApiRequest}
                    recordedTraceCount={recordedTraceCount}
                    localLoadedModelCount={localLoadedModelCount}
                    bridgeState={bridgeState}
                    onConnectBridge={onConnectBridge}
                    onDisconnectBridge={onDisconnectBridge}
                  />
                )}
              </div>
            )}

            {activeTab === 'github' && (
              <GitHubSettingsPanel
                connection={githubConnection}
                onRefreshStatus={onRefreshGitHubStatus}
                onPullRepo={onPullGitHubRepo}
                onPushRepo={onPushGitHubRepo}
                onTokenConnect={onTokenConnect}
                onTokenDisconnect={onTokenDisconnect}
                onGetGitStatus={onGetGitStatus}
                onCreatePullRequest={onCreatePullRequest}
                onCreateBranch={onCreateGitHubBranch}
                onMergePullRequest={onMergeGitHubPr}
              />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
