import { useEffect, useState } from 'react';
import {
  Blocks,
  Cpu,
  Download,
  Github,
  Globe,
  Play,
  Plug,
  Settings,
  SlidersHorizontal,
  Trash2,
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
import { PluginsMarketplacePanel } from './PluginsMarketplacePanel';

export type SettingsTab = 'general' | 'tools' | 'plugins' | 'models' | 'github' | 'api';

interface SettingsModalProps {
  open: boolean;
  activeTab: SettingsTab;
  onChangeTab: (tab: SettingsTab) => void;
  onClose: () => void;
  // General preferences
  toolPolicy: 'auto' | 'review';
  onChangeToolPolicy: (policy: 'auto' | 'review') => void;
  allowOnlineTools: boolean;
  onToggleOnlineTools: () => void;
  preserve4DFiber: boolean;
  onToggle4DFiber: () => void;
  gpuInferencePriority: boolean;
  onToggleGpuInferencePriority: () => void;
  showAgentRail: boolean;
  onToggleAgentRail: () => void;
  showRightPanel: boolean;
  onToggleRightPanel: () => void;
  sessionCount: number;
  artifactCount: number;
  onClearSessions: () => void;
  onClearArtifacts: () => void;
  onExportConversation: () => void;
  // Tools tab
  enabledTools: Readonly<Record<AgentToolName, boolean>>;
  onToggleTool: (name: AgentToolName) => void;
  onRunToolSample: (name: AgentToolName) => void;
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
  onAddEndpointProfile: (name: string, baseUrl: string) => Promise<void>;
  onRemoveEndpointProfile: (id: string) => void;
  onDiscoverEndpointProfile: (id: string) => Promise<void>;
  onDiscoverAllEndpoints: () => Promise<void>;
  discoveringEndpointId: string | null;
  harnessTarget: HarnessTarget;
  onSelectEndpointModel: (target: HarnessTarget) => void;
  // GitHub OAuth & Repo Sync tab
  githubConnection: GitHubConnectionState;
  onRefreshGitHubStatus: () => Promise<void>;
  onPullGitHubRepo: (repo: string, branch?: string) => Promise<{ ok: boolean; message: string }>;
  onPushGitHubRepo: (message: string, branch?: string) => Promise<{ ok: boolean; message: string }>;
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
  toolPolicy,
  onChangeToolPolicy,
  allowOnlineTools,
  onToggleOnlineTools,
  preserve4DFiber,
  onToggle4DFiber,
  gpuInferencePriority,
  onToggleGpuInferencePriority,
  showAgentRail,
  onToggleAgentRail,
  showRightPanel,
  onToggleRightPanel,
  sessionCount,
  artifactCount,
  onClearSessions,
  onClearArtifacts,
  onExportConversation,
  enabledTools,
  onToggleTool,
  onRunToolSample,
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
  githubConnection,
  onRefreshGitHubStatus,
  onPullGitHubRepo,
  onPushGitHubRepo,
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
}: SettingsModalProps) {
  const [toolCategory, setToolCategory] = useState<'all' | AgentToolCategory>('all');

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
    { id: 'tools', label: 'Tools', icon: Wrench },
    { id: 'plugins', label: 'Plugins & MCP', icon: Blocks },
    { id: 'models', label: 'Models', icon: Cpu },
    { id: 'github', label: 'GitHub', icon: Github },
    { id: 'api', label: 'API Harness', icon: Plug },
  ];

  const activePluginsCount =
    installedSkills.filter((s) => s.enabled).length +
    mcpServers.filter((s) => s.enabled).length;

  const enabledCount = Object.values(enabledTools).filter(Boolean).length;
  const visibleTools =
    toolCategory === 'all'
      ? AGENT_TOOL_REGISTRY
      : AGENT_TOOL_REGISTRY.filter((t) => t.category === toolCategory);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Antigravity Workspace Settings"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="flex h-[84vh] w-full max-w-5xl overflow-hidden rounded-xl border border-[#232836] bg-[#0B0D12] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Antigravity Settings Left Sidebar */}
        <aside className="flex w-[204px] shrink-0 flex-col border-r border-[#1B1F2A] bg-[#0D1017] p-3">
          <div className="flex items-center gap-2 px-2 pb-3 pt-1">
            <Settings className="h-4 w-4 text-[#7AA8FF]" />
            <span className="text-sm font-semibold tracking-tight text-white">Settings</span>
          </div>

          <nav aria-label="Settings sections" className="flex-1 space-y-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const selected = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  data-testid={`settings-tab-${item.id}`}
                  onClick={() => onChangeTab(item.id)}
                  className={`flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-2 text-left text-xs font-medium transition-colors ${
                    selected
                      ? 'bg-[#171E2E] text-white'
                      : 'text-[#8E96A8] hover:bg-[#131722] hover:text-[#E2E6F0]'
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    <Icon
                      className={`h-3.5 w-3.5 ${selected ? 'text-[#7AA8FF]' : 'text-[#6C7587]'}`}
                    />
                    <span>{item.label}</span>
                  </span>
                  {item.id === 'tools' && (
                    <span className="font-mono text-[10px] tabular-nums text-[#6E778A]">
                      {enabledCount}/{AGENT_TOOL_REGISTRY.length}
                    </span>
                  )}
                  {item.id === 'plugins' && activePluginsCount > 0 && (
                    <span className="font-mono text-[10px] tabular-nums text-[#7AA8FF]">
                      {activePluginsCount}
                    </span>
                  )}
                  {item.id === 'github' && githubConnection.connected && (
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" title="Connected" />
                  )}
                </button>
              );
            })}
          </nav>

          <div className="border-t border-[#1A1E28] px-2 pt-3 font-mono text-[10.5px] text-[#687182]">
            <div>UOR-R4 Studio</div>
            <div className="mt-0.5 text-[#535B6B]">Local browser storage</div>
          </div>
        </aside>

        {/* Settings Main Content Area */}
        <div className="flex min-w-0 flex-1 flex-col bg-[#0B0C10]">
          {/* Modal Top Bar */}
          <div className="flex h-12 shrink-0 items-center justify-between border-b border-[#1B1F2A] px-6">
            <h2 className="text-sm font-semibold text-white">
              {navItems.find((n) => n.id === activeTab)?.label ?? 'Settings'}
            </h2>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close settings"
              className="rounded-md p-1.5 text-[#848B9B] transition-colors hover:bg-[#171C28] hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {/* Scrollable Tab Pane */}
          <div className="min-h-0 flex-1 overflow-y-auto">
            {activeTab === 'general' && (
              <div className="mx-auto max-w-2xl space-y-6 p-6">
                <div>
                  <h3 className="text-sm font-semibold text-white">Agent Autonomy &amp; Sandbox</h3>
                  <p className="mt-0.5 text-xs text-[#848B9B]">
                    Control how the Agent executes shell commands, edits workspace files, and accesses open-web references.
                  </p>
                </div>

                <div className="divide-y divide-[#1A1E29] rounded-lg border border-[#1E2330] bg-[#0F1219]">
                  {/* Execution Policy */}
                  <div className="flex items-center justify-between gap-4 px-4 py-3.5">
                    <div>
                      <div className="text-xs font-medium text-white">Tool Execution Policy</div>
                      <div className="mt-0.5 text-[11.5px] text-[#7F889B]">
                        Auto runs tools seamlessly; Review asks before shell commands or file edits.
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center rounded-md border border-[#242A38] bg-[#0B0D13] p-0.5 text-xs">
                      <button
                        type="button"
                        onClick={() => onChangeToolPolicy('auto')}
                        className={`rounded px-2.5 py-1 font-medium transition-colors ${
                          toolPolicy === 'auto'
                            ? 'bg-[#1D2434] text-white'
                            : 'text-[#848B9B] hover:text-white'
                        }`}
                      >
                        Auto
                      </button>
                      <button
                        type="button"
                        onClick={() => onChangeToolPolicy('review')}
                        className={`rounded px-2.5 py-1 font-medium transition-colors ${
                          toolPolicy === 'review'
                            ? 'bg-[#1D2434] text-white'
                            : 'text-[#848B9B] hover:text-white'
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
                      <div className="mt-0.5 text-[11.5px] text-[#7F889B]">
                        Allow public Wikipedia search and GitHub repository inspection (zero Google APIs).
                      </div>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={allowOnlineTools}
                      aria-label="Toggle Open-Web tools"
                      onClick={onToggleOnlineTools}
                      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                        allowOnlineTools ? 'bg-[#4F8BFF]' : 'bg-[#232836]'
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
                      <div className="mt-0.5 text-[11.5px] text-[#7F889B]">
                        Preserve the U(1) radial phase fiber on S³ → S² × S¹ (disable for 2D Ablated control).
                      </div>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={preserve4DFiber}
                      aria-label="Toggle 4D Kept-Fibre"
                      onClick={onToggle4DFiber}
                      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                        preserve4DFiber ? 'bg-[#38BDF8]' : 'bg-[#232836]'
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
                      <div className="mt-0.5 text-[11.5px] text-[#7F889B]">
                        Pause background 4D Hopf animation during generation and modals to reserve compute for inference.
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
                        gpuInferencePriority ? 'bg-[#38BDF8]' : 'bg-[#232836]'
                      }`}
                    >
                      <span
                        className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                          gpuInferencePriority ? 'translate-x-[18px]' : 'translate-x-1'
                        }`}
                      />
                    </button>
                  </div>

                  {/* Conversations Rail */}
                  <div className="flex items-center justify-between gap-4 px-4 py-3.5">
                    <div>
                      <div className="text-xs font-medium text-white">Left Workspace Rail</div>
                      <div className="mt-0.5 text-[11.5px] text-[#7F889B]">
                        Show Conversations and Artifacts rail on wide viewports.
                      </div>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={showAgentRail}
                      aria-label="Toggle left workspace rail"
                      onClick={onToggleAgentRail}
                      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                        showAgentRail ? 'bg-[#4F8BFF]' : 'bg-[#232836]'
                      }`}
                    >
                      <span
                        className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                          showAgentRail ? 'translate-x-[18px]' : 'translate-x-1'
                        }`}
                      />
                    </button>
                  </div>

                  {/* Right 4D Hopf Panel */}
                  <div className="flex items-center justify-between gap-4 px-4 py-3.5">
                    <div>
                      <div className="text-xs font-medium text-white">Right 4D Hopf &amp; CSR Panel</div>
                      <div className="mt-0.5 text-[11.5px] text-[#7F889B]">
                        Show the live 4D Hopf fibration and 256-cell CSR admittance grid panel.
                      </div>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={showRightPanel}
                      aria-label="Toggle right 4D Hopf panel"
                      onClick={onToggleRightPanel}
                      className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                        showRightPanel ? 'bg-[#4F8BFF]' : 'bg-[#232836]'
                      }`}
                    >
                      <span
                        className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                          showRightPanel ? 'translate-x-[18px]' : 'translate-x-1'
                        }`}
                      />
                    </button>
                  </div>
                </div>

                {/* Custom System Instructions */}
                <div data-testid="custom-instructions-section" className="space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-white">Custom System Instructions</h3>
                      <p className="mt-0.5 text-xs text-[#848B9B]">
                        Appended to the system prompt for local models and saved endpoints. Saved in your browser.
                      </p>
                    </div>
                    {generationSettings.customInstructions.trim() && (
                      <button
                        type="button"
                        onClick={() =>
                          onChangeGenerationSettings({
                            ...generationSettings,
                            customInstructions: '',
                          })
                        }
                        className="font-mono text-[11px] text-[#8B92A0] transition-colors hover:text-white"
                      >
                        Clear
                      </button>
                    )}
                  </div>

                  <div className="space-y-2.5 rounded-lg border border-[#1E2330] bg-[#0F1219] p-3.5">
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
                      placeholder="e.g. Always reply concisely, explain trade-offs before editing files, and prefer TypeScript strict types…"
                      aria-label="Custom system instructions"
                      className="w-full resize-y rounded-md border border-[#232938] bg-[#0B0D12] px-3 py-2 text-xs leading-relaxed text-white placeholder-[#5C6475] focus:border-[#4F8BFF] focus:outline-none"
                    />
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="mr-1 text-[11px] text-[#7A8499]">Presets:</span>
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
                          className="rounded border border-[#242B3A] bg-[#141824] px-2 py-1 text-[11px] text-[#C5CBD6] transition-colors hover:border-[#4F8BFF]/60 hover:text-white"
                        >
                          {preset.label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Local Browser Data */}
                <div className="space-y-2.5">
                  <h3 className="text-sm font-semibold text-white">Local Browser Storage</h3>
                  <div className="divide-y divide-[#1A1E29] rounded-lg border border-[#1E2330] bg-[#0F1219]">
                    <div className="flex items-center justify-between gap-4 px-4 py-3">
                      <div>
                        <div className="text-xs font-medium text-white">Conversations</div>
                        <div className="font-mono text-[11px] tabular-nums text-[#7F889B]">
                          {sessionCount} saved thread{sessionCount === 1 ? '' : 's'} in localStorage
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={onExportConversation}
                          className="flex items-center gap-1.5 rounded-md border border-[#2A2F3D] bg-[#141822] px-3 py-1.5 text-xs text-[#CFD5E2] transition-colors hover:border-[#4F8BFF]/60 hover:text-white"
                        >
                          <Download className="h-3.5 w-3.5 text-[#7AA8FF]" />
                          <span>Export .md</span>
                        </button>
                        <button
                          type="button"
                          onClick={onClearSessions}
                          className="flex items-center gap-1.5 rounded-md border border-[#2A2F3D] bg-[#141822] px-3 py-1.5 text-xs text-[#CFD5E2] transition-colors hover:border-[#FCA5A5]/50 hover:text-[#FCA5A5]"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          <span>Reset Threads</span>
                        </button>
                      </div>
                    </div>
                    <div className="flex items-center justify-between gap-4 px-4 py-3">
                      <div>
                        <div className="text-xs font-medium text-white">Published Artifacts</div>
                        <div className="font-mono text-[11px] tabular-nums text-[#7F889B]">
                          {artifactCount} Markdown artifact{artifactCount === 1 ? '' : 's'} stored locally
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={onClearArtifacts}
                        disabled={artifactCount === 0}
                        className="flex items-center gap-1.5 rounded-md border border-[#2A2F3D] bg-[#141822] px-3 py-1.5 text-xs text-[#CFD5E2] transition-colors hover:border-[#FCA5A5]/50 hover:text-[#FCA5A5] disabled:opacity-40"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        <span>Clear Artifacts</span>
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {activeTab === 'tools' && (
              <div className="mx-auto max-w-3xl space-y-5 p-6">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="text-sm font-semibold text-white">Non-Google Tool Harness</h3>
                    <p className="mt-0.5 text-xs text-[#848B9B]">
                      Shared across the 4D Hopf Agent, local .uor-r4 weights, and browser-local OpenAI-compatible endpoints.
                    </p>
                  </div>
                  <span className="font-mono text-xs tabular-nums text-[#7AA8FF]">
                    {enabledCount}/{AGENT_TOOL_REGISTRY.length} enabled
                  </span>
                </div>

                {/* Category Filter Tabs */}
                <div className="flex flex-wrap items-center gap-1.5 border-b border-[#1A1E29] pb-3">
                  {TOOL_CATEGORIES.map((cat) => (
                    <button
                      key={cat.id}
                      type="button"
                      onClick={() => setToolCategory(cat.id)}
                      className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                        toolCategory === cat.id
                          ? 'bg-[#192133] text-white'
                          : 'text-[#848B9B] hover:bg-[#131722] hover:text-white'
                      }`}
                    >
                      {cat.label}
                    </button>
                  ))}
                </div>

                {/* Tool List */}
                <div className="space-y-2">
                  {visibleTools.map((tool) => {
                    const isOn = Boolean(enabledTools[tool.name]);
                    const blockedOffline = Boolean(tool.requiresOnline && !allowOnlineTools);
                    return (
                      <div
                        key={tool.name}
                        className="flex items-center justify-between gap-4 rounded-lg border border-[#1E2330] bg-[#0F1219] px-4 py-3"
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-xs font-semibold text-white">
                              {tool.name}
                            </span>
                            <span className="font-mono text-[10.5px] text-[#6E7789]">
                              {tool.category}
                            </span>
                            {tool.requiresReviewInSafeMode && (
                              <span className="font-mono text-[10px] text-[#9AA5BC]">
                                · reviewable
                              </span>
                            )}
                          </div>
                          <div className="mt-1 text-xs leading-relaxed text-[#848D9F]">
                            {tool.description}
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-2.5">
                          <button
                            type="button"
                            onClick={() => onRunToolSample(tool.name)}
                            disabled={!isOn || blockedOffline}
                            aria-label={`Run ${tool.name}`}
                            className="flex h-7 items-center gap-1.5 rounded-md border border-[#262E3F] bg-[#151A26] px-2.5 text-xs font-medium text-[#CFD5E2] transition-colors hover:border-[#4F8BFF]/60 hover:text-white disabled:opacity-40"
                          >
                            <Play className="h-3 w-3 text-[#4ADE80]" />
                            <span>Run</span>
                          </button>
                          <button
                            type="button"
                            role="switch"
                            aria-checked={isOn}
                            aria-label={`Toggle ${tool.name}`}
                            onClick={() => onToggleTool(tool.name)}
                            className={`relative h-5 w-9 shrink-0 rounded-full transition-colors ${
                              isOn ? 'bg-[#4F8BFF]' : 'bg-[#232836]'
                            }`}
                          >
                            <span
                              className={`block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                                isOn ? 'translate-x-[18px]' : 'translate-x-1'
                              }`}
                            />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Recent Tool Output */}
                {recentToolCalls.length > 0 && (
                  <div className="space-y-2 border-t border-[#1A1E29] pt-4">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-white">Recent Tool Runs</span>
                      <span className="font-mono text-[11px] tabular-nums text-[#7A8499]">
                        {recentToolCalls.length}
                      </span>
                    </div>
                    <div className="space-y-1.5">
                      {recentToolCalls.slice(0, 6).map((tc, i) => (
                        <div
                          key={`${tc.name}-${i}`}
                          className="rounded-md border border-[#1C212E] bg-[#0D1017] px-3 py-2 font-mono text-[11px]"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-medium text-[#DCE1EC]">{tc.name}</span>
                            <span className={tc.ok ? 'text-[#4ADE80]' : 'text-[#FCA5A5]'}>
                              {tc.ok ? `${tc.durationMs}ms` : 'ERR'}
                            </span>
                          </div>
                          <div className="mt-1 truncate text-[#818A9D]">{tc.output}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {activeTab === 'plugins' && (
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
            )}

            {activeTab === 'models' && (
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
            )}

            {activeTab === 'github' && (
              <GitHubSettingsPanel
                connection={githubConnection}
                onRefreshStatus={onRefreshGitHubStatus}
                onPullRepo={onPullGitHubRepo}
                onPushRepo={onPushGitHubRepo}
              />
            )}

            {activeTab === 'api' && (
              <ApiHarnessView
                loadedModelId={
                  convertedStatus.loaded && convertedStatus.config
                    ? convertedStatus.config.modelId
                    : null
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
              />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
