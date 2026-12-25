/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  ChevronDown,
  Columns2,
  Compass,
  FolderOpen,
  GitBranch,
  Github,
  GitMerge,
  GitPullRequest,
  Keyboard,
  Maximize2,
  Minimize2,
  PanelLeft,
  PanelRight,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Settings,
  Terminal,
  X,
} from 'lucide-react';
import { INITIAL_WORKSPACE_FILES } from './data/workspaceSeed';
import {
  ChatMode,
  D11BenchmarkResult,
  GLOBAL_UOR_RUNTIME,
  LiveManifoldSnapshot,
  LiveTokenEvent,
  ProposedCodeEdit,
  StudioToolCallLog,
  WorkspaceFile,
} from './engine/d11Runtime';
import {
  RadialComparisonReport,
  run4DKeptVs2DAblatedComparison,
} from './engine/hopf';
import {
  buildFullTurnOtelTrace,
  createBootstrapDemoTurnTrace,
  FullTurnTokenInput,
  OtelUorTrace,
  TokenAuditRecord,
  tokenizeTextForAudit,
} from './engine/telemetry';
import { SovereignUorR4Engine } from './engine/sovereignModel';
import { GLOBAL_BROWSER_FS, WORKSPACE_MOUNT } from './engine/browserIndexedDbFs';
import {
  fetchPublicGitHubRepoFiles,
  fetchPublicGitHubRepoSummary,
  inferWorkspaceLanguage,
  isStaticDeployment,
  probeResponseLooksStatic,
} from './engine/runtimeEnv';
import {
  clearStoredGitHubToken,
  commitAndPushToGitHub,
  computeGitWorkspaceStatus,
  createGitHubBranch,
  createGitHubPullRequest,
  exchangeGitHubOAuthCode,
  fetchGitHubUser,
  GITHUB_OAUTH_PKCE_STATE_KEY,
  listGitHubPullRequestsDetailed,
  loadStoredGitHubToken,
  mergeGitHubPullRequest,
  pullGitHubRepoTree,
  saveStoredGitHubToken,
  type GitHubRepoSnapshot,
} from './engine/githubBrowserClient';
import { searchOpenWeb } from './engine/browserWebSearch';
import {
  executeBrowserOpenAiRequest,
  GLOBAL_LOOPBACK_BRIDGE,
  type BrowserGatewayRequest,
  type BrowserGatewayResult,
  type BrowserLoopbackBridgeState,
} from './engine/browserOpenAiGateway';
import {
  GLOBAL_VM_ROUTER,
  type BrowserVmEngineId,
  type BrowserVmExecTarget,
} from './engine/browserVmRouter';
import { parsePythonCommand } from './engine/unifiedShellRouting';
import { PREBUILT_UOR_R4_MODELS, validateUor4HeaderBytes } from './engine/uorBinaryExport';
import {
  PREBUILT_UORQ40_MODELS,
  UorQ40WorkerClient,
  type Qwen4ChatMessage,
  type UorQ40CacheInfo,
  type UorQ40DownloadProgress,
  type UorQ40LoadedInfo,
} from './engine/uorQ40Client';
import { GitHubPrDrawer, type ActiveGitHubPrState } from './components/GitHubPrDrawer';
import {
  ConvertedModelStatus,
  GLOBAL_CONVERTED_MODEL_CLIENT,
} from './engine/convertedModelClient';
import {
  generateNativeUorlReply,
  NativeUorlLoadedSession,
} from './engine/nativeUorlChat';
import { ConversionProgressEvent } from './engine/safetensorsConverter';
import { TernaryPlaneMode } from './engine/ternaryBitPlaneKernel';
import { ChatTurnMessage } from './engine/bpeTokenizer';
import {
  AgentArtifact,
  AgentTaskStep,
  AgentToolCall,
  AgentToolName,
  StudioSubagentRecord,
  TOOL_BY_NAME,
  applyWorkspaceReplace,
  buildConvertedAgentSystemPrompt,
  buildConvertedCasualSystemPrompt,
  buildLocalDynamicContextLines,
  buildOpenAiToolSchemas,
  detectUnsupportedSandboxBinary,
  extractImplicitShellToolCalls,
  getDefaultEnabledTools,
  grepWorkspaceFiles,
  areTaskStepsPlaceholders,
  isPlaceholderTaskStepTitle,
  isWorkspaceTypecheckCommand,
  normalizeAgentToolCall,
  normalizeTaskSteps,
  parseAgentToolCalls,
  parseOpenAiToolCalls,
  sanitizeAssistantToolStream,
  shouldInjectWorkspaceContext,
  shouldUseLightCasualPrompt,
} from './engine/agentToolHarness';
import {
  EndpointProfile,
  GenerationSettings,
  MaxOutputTokensSetting,
  SlashCommandName,
  ThinkingBudgetSetting,
  advanceTaskStepsForTool,
  applyOpenAiSseLine,
  buildDeterministicToolFallbackSummary,
  buildPostToolFollowupPrompt,
  createEndpointProfile,
  createOpenAiSseAccumulator,
  detectUnfinishedMultiStepReply,
  extractLastAssistantPythonCode,
  finalizeTurnTaskSteps,
  formatConversationAsMarkdown,
  getAccumulatedOpenAiToolCalls,
  isFollowupRunPriorCodeRequest,
  isPrematureAckOnly,
  isTruncatedLoopFragment,
  loadEndpointProfiles,
  loadGenerationSettings,
  loadMaxOutputTokensSetting,
  loadThinkingBudgetSetting,
  resolveAdaptiveThinkingBudget,
  resolveEndpointMaxTokens,
  resolveLocalKvCacheWindow,
  resolveLocalMaxNewTokens,
  resolveMandatoryToolPrefix,
  resolveRoundAllowedToolNames,
  resolveWorkspaceFilePath,
  resolveWorkspaceReadRedirect,
  saveEndpointProfiles,
  saveGenerationSettings,
  saveMaxOutputTokensSetting,
  saveThinkingBudgetSetting,
  shouldReplaceLoopedReplyWithToolSummary,
  splitModelThinkingOutput,
  stripHallucinatedPlotImageLinks,
} from './engine/chatRuntimeLogic';
import {
  formatRetrievedChunksForPrompt,
  retrieveRelevantFileChunks,
} from './engine/localRagRetriever';
import { extractMermaidCodeFromMarkdown } from './engine/markdownBlocks';
import {
  buildStructuredCompactSummary,
  loadPlannerExecutorPairing,
  loadScheduledTasks,
  normalizeAskQuestionToolArgs,
  parseScheduleCommandArgs,
  PlannerExecutorPairing,
  savePlannerExecutorPairing,
  saveScheduledTasks,
  serializeAskQuestionFence,
  StudioScheduledTask,
} from './engine/antigravityStudioUpgrades';
import {
  PinnedConversationMemory,
  buildPrefixStableMessages,
  summarizeTurnToolsForMemory,
} from './engine/conversationMemory';
import {
  MarketplaceCatalogItem,
  McpServerConfig,
  PluginCategory,
  SkillAddon,
  connectAndListMcpTools,
  createCustomSkill,
  createMcpServerConfig,
  createSkillFromCatalog,
  formatActiveSkillsForContext,
  getActiveMcpTools,
  invokeMcpTool,
  loadInstalledSkills,
  loadMcpServers,
  saveInstalledSkills,
  saveMcpServers,
} from './engine/pluginMarketplace';
import {
  canUseDirectDiskPicker,
  clearRememberedFolderHandle,
  deleteLocalPcFile,
  downloadWorkspaceFileToPc,
  formatAttachedFilesForPrompt,
  ingestFolderFileList,
  ingestUploadedFiles,
  loadRememberedFolderHandle,
  LocalFolderSession,
  LocalFolderSyncMode,
  pickLocalPcFolderDirect,
  readLocalPcFolderFiles,
  reconnectRememberedFolderHandle,
  saveRememberedFolderHandle,
  writeLocalPcFile,
} from './engine/localFolderBridge';
import {
  acceptSingleHunkIntoBaseline,
  computeDiffHunks,
  createTurnCheckpoint,
  rejectSingleHunk,
  TurnCheckpoint,
} from './engine/diffAndCheckpoints';
import {
  discoverProjectRules,
  discoverProjectWorkflows,
  DiscoveredSlashWorkflow,
  expandWorkflowPrompt,
  formatProjectRulesForContext,
} from './engine/projectRulesAndWorkflows';
import { Living4DManifoldBackdrop } from './components/Living4DManifoldBackdrop';
import type { ExplorerTab } from './components/CursorExplorer';
import type {
  AgentTerminalMirrorEvent,
  QueuedTerminalCommand,
} from './components/WorkspaceTerminalDrawer';
import {
  ChatImageAttachment,
  ChatInlineVisual,
  ChatMessage,
  CursorChatPanel,
  ExtraContextKind,
  HarnessTarget,
  PendingToolApproval,
  ToolApprovalDecision,
} from './components/CursorChatPanel';
import {
  analyzeCodeDiagnostics,
  formatReviewCommentsPrompt,
  InlineReviewComment,
} from './engine/editorIdeHelpers';
import {
  createStudioMemory,
  formatUserMemoriesForContext,
  loadStudioMemories,
  saveStudioMemories,
  StudioMemoryItem,
  StudioMemoryKind,
} from './engine/studioMemories';
import { HopfSidePanel } from './components/HopfSidePanel';
import { RightInspectorTab, UnifiedRightInspector } from './components/UnifiedRightInspector';
import {
  createPromptSnippet,
  loadPromptSnippets,
  PromptSnippet,
  savePromptSnippets,
} from './engine/promptSnippets';
import { mergeUniqueTraces } from './engine/traceMerging';
import { AgentSessionSummary, AntigravityRail } from './components/AntigravityRail';
import { ArtifactDrawer } from './components/ArtifactDrawer';
import { KeyboardShortcutsModal } from './components/KeyboardShortcutsModal';
import { CommandPalette, CommandPaletteQuickAction } from './components/CommandPalette';
import type { SettingsTab, StudioThemeId } from './components/SettingsModal';
import type { GitHubConnectionState } from './components/GitHubSettingsPanel';
import { StudioErrorBoundary } from './components/StudioErrorBoundary';
import { HopfBrandMark } from './components/StudioGraphics';
import { StudioToastItem, StudioToastStack, StudioToastTone } from './components/StudioToastStack';
import {
  buildCheckpointRecord,
  loadNativeUorlBytesWithWorker,
  LoadedCheckpointRecord,
} from './engine/loadNativeUorlFile';

const CursorExplorer = lazy(() =>
  import('./components/CursorExplorer').then((m) => ({ default: m.CursorExplorer }))
);
const CursorEditor = lazy(() =>
  import('./components/CursorEditor').then((m) => ({ default: m.CursorEditor }))
);
const WorkspaceTerminalDrawer = lazy(() =>
  import('./components/WorkspaceTerminalDrawer').then((m) => ({
    default: m.WorkspaceTerminalDrawer,
  }))
);
const TracesView = lazy(() =>
  import('./components/TracesView').then((m) => ({ default: m.TracesView }))
);
const OtelObservabilityView = lazy(() =>
  import('./components/OtelObservabilityView').then((m) => ({
    default: m.OtelObservabilityView,
  }))
);
const ScoreboardView = lazy(() =>
  import('./components/ScoreboardView').then((m) => ({ default: m.ScoreboardView }))
);
const SettingsModal = lazy(() =>
  import('./components/SettingsModal').then((m) => ({ default: m.SettingsModal }))
);

function GlassPaneLoader({ label = 'Loading view…' }: { label?: string }) {
  return (
    <div className="flex h-full min-h-[160px] w-full items-center justify-center bg-[var(--studio-bg-stage)]">
      <div className="studio-glass-card flex items-center gap-2.5 rounded-xl border border-[var(--studio-border)] px-3.5 py-2 text-xs text-[var(--studio-text-secondary)]">
        <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--studio-accent)]" />
        <span>{label}</span>
      </div>
    </div>
  );
}

function PaneResizeHandle({
  ariaLabel,
  onMouseDown,
  onDoubleClick,
  className = '',
}: {
  ariaLabel: string;
  onMouseDown: (e: React.MouseEvent<HTMLDivElement>) => void;
  onDoubleClick: () => void;
  className?: string;
}) {
  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label={ariaLabel}
      title="Drag to resize · Double-click to reset"
      onMouseDown={onMouseDown}
      onDoubleClick={onDoubleClick}
      className={`group relative z-20 w-0 shrink-0 cursor-col-resize select-none ${className}`}
    >
      <div className="absolute inset-y-0 -inset-x-1.5" />
      <div className="pointer-events-none absolute inset-y-0 left-0 w-px bg-transparent transition-colors group-hover:bg-white/30 group-active:bg-white/45" />
    </div>
  );
}

type CenterView = 'agent' | 'files' | 'traces' | 'telemetry' | 'scoreboard';
type MobilePane = 'main' | 'telemetry';

interface StudioPaneWidths {
  leftRail: number;
  explorer: number;
  rightPanel: number;
  splitChat: number;
}

const DEFAULT_PANE_WIDTHS: StudioPaneWidths = {
  leftRail: 224,
  explorer: 256,
  rightPanel: 344,
  splitChat: 460,
};

const STORAGE_PANE_WIDTHS_KEY = 'uor_r4_studio_pane_widths_v1';
const STORAGE_SPLIT_WORKSPACE_KEY = 'uor_r4_studio_split_workspace_v1';

function loadStudioPaneWidths(): StudioPaneWidths {
  try {
    const raw = window.localStorage.getItem(STORAGE_PANE_WIDTHS_KEY);
    if (!raw) return DEFAULT_PANE_WIDTHS;
    const parsed = JSON.parse(raw) as Partial<StudioPaneWidths>;
    const clamp = (val: unknown, fallback: number, min: number, max: number) =>
      typeof val === 'number' && Number.isFinite(val) ? Math.min(max, Math.max(min, Math.round(val))) : fallback;
    return {
      leftRail: clamp(parsed.leftRail, DEFAULT_PANE_WIDTHS.leftRail, 180, 340),
      explorer: clamp(parsed.explorer, DEFAULT_PANE_WIDTHS.explorer, 190, 400),
      rightPanel: clamp(parsed.rightPanel, DEFAULT_PANE_WIDTHS.rightPanel, 280, 520),
      splitChat: clamp(parsed.splitChat, DEFAULT_PANE_WIDTHS.splitChat, 340, 720),
    };
  } catch {
    return DEFAULT_PANE_WIDTHS;
  }
}

interface StoredAgentSession {
  readonly id: string;
  readonly title: string;
  readonly updatedAt: string;
  readonly messages: ChatMessage[];
}

const STORAGE_MESSAGES_KEY = 'uor_r4_antigravity_messages_v5';
const STORAGE_SESSIONS_KEY = 'uor_r4_antigravity_sessions_v1';
const STORAGE_ARTIFACTS_KEY = 'uor_r4_antigravity_artifacts_v1';
const LEGACY_PROVIDER_URLS_KEY = 'uor_r4_provider_base_urls_v1';
const STORAGE_BROWSER_ENDPOINT_KEY = 'uor_r4_browser_endpoint_v2';
const STORAGE_GPU_PRIORITY_KEY = 'uor_r4_gpu_inference_priority_v1';
const STORAGE_THEME_KEY = 'uor_r4_studio_theme_v1';
const STORAGE_PINNED_SESSIONS_KEY = 'uor_r4_studio_pinned_sessions_v1';
const GLOBAL_SOVEREIGN_ENGINE = new SovereignUorR4Engine(GLOBAL_UOR_RUNTIME);

function normalizeBrowserEndpointUrl(rawBase: string, suffix: '/models' | '/chat/completions'): string {
  const cleaned = rawBase.trim().replace(/\/+$/, '');
  const parsed = new URL(cleaned);
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('Endpoint URL must start with http:// or https://.');
  }
  const cleanPath = parsed.pathname.replace(/\/+$/, '');
  const fullPath = cleanPath === '' ? `/v1${suffix}` : `${cleanPath}${suffix}`;
  return `${parsed.origin}${fullPath}`;
}

function extractEndpointModelIds(payload: unknown): string[] {
  const rawList = Array.isArray(payload)
    ? payload
    : payload && typeof payload === 'object' && Array.isArray((payload as { data?: unknown }).data)
      ? (payload as { data: unknown[] }).data
      : payload && typeof payload === 'object' && Array.isArray((payload as { models?: unknown }).models)
        ? (payload as { models: unknown[] }).models
        : [];

  const seen = new Set<string>();
  const ids: string[] = [];
  for (const entry of rawList) {
    const id =
      typeof entry === 'string'
        ? entry.trim()
        : entry && typeof entry === 'object' && typeof (entry as { id?: unknown }).id === 'string'
          ? (entry as { id: string }).id.trim()
          : '';
    if (id && !seen.has(id)) {
      seen.add(id);
      ids.push(id);
    }
  }
  return ids.slice(0, 48);
}

function loadInitialEndpointProfiles(): EndpointProfile[] {
  const existing = loadEndpointProfiles();
  if (existing.length > 0) return existing;
  try {
    window.localStorage.removeItem(LEGACY_PROVIDER_URLS_KEY);
    const raw = window.localStorage.getItem(STORAGE_BROWSER_ENDPOINT_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as {
        baseUrl?: string;
        models?: unknown[];
        discovered?: boolean;
      };
      if (typeof parsed.baseUrl === 'string' && parsed.baseUrl.trim()) {
        const models = Array.isArray(parsed.models)
          ? parsed.models.filter((m): m is string => typeof m === 'string')
          : [];
        const migrated = createEndpointProfile('', parsed.baseUrl);
        const profile: EndpointProfile = {
          ...migrated,
          models,
          discovered: Boolean(parsed.discovered && models.length > 0),
        };
        saveEndpointProfiles([profile]);
        window.localStorage.removeItem(STORAGE_BROWSER_ENDPOINT_KEY);
        return [profile];
      }
    }
  } catch {
    // Ignore storage error
  }
  return [];
}

function nowTimeLabel(): string {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function createEmptySession(title = 'New Conversation'): StoredAgentSession {
  return {
    id: `sess-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    title,
    updatedAt: nowTimeLabel(),
    messages: [],
  };
}

function loadSavedSessions(): StoredAgentSession[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_SESSIONS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed as StoredAgentSession[];
      }
    }
    const legacy = window.localStorage.getItem(STORAGE_MESSAGES_KEY);
    if (legacy) {
      const msgs = JSON.parse(legacy);
      if (Array.isArray(msgs) && msgs.length > 0) {
        const firstUser = (msgs as ChatMessage[]).find((m) => m.role === 'user');
        return [
          {
            id: 'sess-initial',
            title: firstUser ? firstUser.content.slice(0, 34) : 'Workspace Session',
            updatedAt: nowTimeLabel(),
            messages: msgs as ChatMessage[],
          },
        ];
      }
    }
  } catch {
    // Ignore storage error
  }
  return [createEmptySession()];
}

function loadSavedArtifacts(): AgentArtifact[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_ARTIFACTS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as AgentArtifact[]) : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [files, setFiles] = useState<WorkspaceFile[]>(() =>
    INITIAL_WORKSPACE_FILES.map((f) => ({ ...f }))
  );
  const filesRef = useRef<WorkspaceFile[]>(files);
  filesRef.current = files;
  const [openPaths, setOpenPaths] = useState<string[]>([
    'src/engine/hopf_s3_q30.ts',
    'src/engine/d11_integer_serve.ts',
  ]);
  const [activeFilePath, setActiveFilePath] = useState<string>('src/engine/hopf_s3_q30.ts');
  const [attachedPaths, setAttachedPaths] = useState<string[]>([]);

  const [centerView, setCenterView] = useState<CenterView>('agent');
  const [mobilePane, setMobilePane] = useState<MobilePane>('main');
  const [showExplorer, setShowExplorer] = useState(true);
  const [showAgentRail, setShowAgentRail] = useState(true);
  const [showMobileRail, setShowMobileRail] = useState(false);
  const [showRightPanel, setShowRightPanel] = useState(false);
  const splitPrevRightPanelRef = useRef<boolean | null>(null);
  const [extraContextChips, setExtraContextChips] = useState<ExtraContextKind[]>([]);
  const centerViewRef = useRef<CenterView>(centerView);
  centerViewRef.current = centerView;
  const [showCommandPalette, setShowCommandPalette] = useState(false);
  const [paletteMode, setPaletteMode] = useState<'all' | 'files'>('all');
  const [explorerTab, setExplorerTab] = useState<ExplorerTab>('files');
  const [explorerSearchFocusNonce, setExplorerSearchFocusNonce] = useState(0);
  const [leftSidebarTab, setLeftSidebarTab] = useState<'chats' | 'files'>('chats');
  const [studioTheme, setStudioTheme] = useState<StudioThemeId>(() => {
    try {
      const saved = window.localStorage.getItem(STORAGE_THEME_KEY);
      if (saved === 'obsidian' || saved === 'midnight' || saved === 'daylight') return saved;
    } catch {
      // ignore
    }
    return 'obsidian';
  });
  const [pinnedSessionIds, setPinnedSessionIds] = useState<string[]>(() => {
    try {
      const raw = window.localStorage.getItem(STORAGE_PINNED_SESSIONS_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
    } catch {
      return [];
    }
  });
  const [jumpToLine, setJumpToLine] = useState<{
    path: string;
    line: number;
    endLine?: number;
    nonce: number;
  } | null>(null);
  const [openDiffSignal, setOpenDiffSignal] = useState<{ path: string; nonce: number } | null>(
    null
  );
  const [gpuInferencePriority, setGpuInferencePriority] = useState<boolean>(() => {
    try {
      const saved = window.localStorage.getItem(STORAGE_GPU_PRIORITY_KEY);
      return saved === null ? true : saved === 'true';
    } catch {
      return true;
    }
  });
  const [checkpointsByMessageId, setCheckpointsByMessageId] = useState<
    Record<string, TurnCheckpoint>
  >({});
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<SettingsTab>('general');
  const [settingsSubTab, setSettingsSubTab] = useState<
    'tools' | 'rules' | 'plugins' | 'local' | 'providers' | undefined
  >(undefined);
  const [showPrDrawer, setShowPrDrawer] = useState(false);
  const [prDrawerMode, setPrDrawerMode] = useState<'create' | 'review'>('create');
  const [activeGitHubPr, setActiveGitHubPr] = useState<ActiveGitHubPrState | null>(null);

  const toggleGpuInferencePriority = useCallback(() => {
    setGpuInferencePriority((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(STORAGE_GPU_PRIORITY_KEY, String(next));
      } catch {
        // Ignore storage error
      }
      return next;
    });
  }, []);

  const openSettings = useCallback(
    (
      tab: SettingsTab | 'rules' | 'plugins' | 'api' = 'general',
      subTab?: 'tools' | 'rules' | 'plugins' | 'local' | 'providers'
    ) => {
      const normalized: SettingsTab =
        tab === 'rules' || tab === 'plugins'
          ? 'tools'
          : tab === 'api'
            ? 'models'
            : tab;
      const resolvedSubTab =
        subTab ??
        (tab === 'rules'
          ? 'rules'
          : tab === 'plugins'
            ? 'plugins'
            : tab === 'api'
              ? 'providers'
              : undefined);
      setShowCommandPalette(false);
      setShowPrDrawer(false);
      setShowShortcutsModal(false);
      setSettingsTab(normalized);
      setSettingsSubTab(resolvedSubTab);
      setSettingsOpen(true);
    },
    []
  );

  useEffect(() => {
    document.documentElement.dataset.studioTheme = studioTheme;
    document.documentElement.classList.toggle('dark', studioTheme !== 'daylight');
    try {
      window.localStorage.setItem(STORAGE_THEME_KEY, studioTheme);
    } catch {
      // ignore
    }
  }, [studioTheme]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_PINNED_SESSIONS_KEY, JSON.stringify(pinnedSessionIds));
    } catch {
      // ignore
    }
  }, [pinnedSessionIds]);

  const [chatMode, setChatMode] = useState<ChatMode>('agent');
  const chatModeRef = useRef<ChatMode>(chatMode);
  chatModeRef.current = chatMode;
  const [allowOnlineTools, setAllowOnlineTools] = useState<boolean>(true);
  const [toolPolicy, setToolPolicy] = useState<'auto' | 'review'>('auto');
  const [enabledTools, setEnabledTools] = useState<Record<AgentToolName, boolean>>(() =>
    getDefaultEnabledTools()
  );
  const [pendingApproval, setPendingApproval] = useState<PendingToolApproval | null>(null);
  const approvalResolverRef = useRef<((decision: ToolApprovalDecision) => void) | null>(null);
  const sessionApprovedToolsRef = useRef<Set<string>>(new Set());
  const [rememberedFolder, setRememberedFolder] = useState<{
    name: string;
    handle: FileSystemDirectoryHandle;
  } | null>(null);
  const [checkpointDragOver, setCheckpointDragOver] = useState(false);

  const [harnessTarget, setHarnessTarget] = useState<HarnessTarget>({ kind: 'hopf-local' });
  const [uorlh2Stage3AFast, setUorlh2Stage3AFast] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem('uor_r4_uorlh2_stage3a_fast') !== 'false';
    } catch {
      return true;
    }
  });
  const handleToggleUorlh2Stage3AFast = useCallback(() => {
    setUorlh2Stage3AFast((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem('uor_r4_uorlh2_stage3a_fast', String(next));
      } catch {
        // Ignore storage errors
      }
      return next;
    });
  }, []);
  const [endpointProfiles, setEndpointProfiles] = useState<EndpointProfile[]>(() =>
    loadInitialEndpointProfiles()
  );
  const endpointProfilesRef = useRef<EndpointProfile[]>(endpointProfiles);
  endpointProfilesRef.current = endpointProfiles;
  const [discoveringEndpointId, setDiscoveringEndpointId] = useState<string | null>(null);
  const [fileSnapshots, setFileSnapshots] = useState<Record<string, string[]>>({});
  const [showTerminal, setShowTerminal] = useState<boolean>(false);
  const [terminalMounted, setTerminalMounted] = useState<boolean>(false);
  const [agentExecMirror, setAgentExecMirror] = useState<AgentTerminalMirrorEvent | null>(null);
  const [showShortcutsModal, setShowShortcutsModal] = useState<boolean>(false);
  const [toasts, setToasts] = useState<StudioToastItem[]>([]);
  const [paneWidths, setPaneWidths] = useState<StudioPaneWidths>(() => loadStudioPaneWidths());
  const [splitWorkspace, setSplitWorkspace] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(STORAGE_SPLIT_WORKSPACE_KEY) === '1';
    } catch {
      return false;
    }
  });
  const [loadedCheckpoints, setLoadedCheckpoints] = useState<LoadedCheckpointRecord[]>([]);
  const [queuedMessages, setQueuedMessages] = useState<string[]>([]);
  const queuedImagesRef = useRef<Array<readonly ChatImageAttachment[] | undefined>>([]);
  const [snippets, setSnippets] = useState<PromptSnippet[]>(() => loadPromptSnippets());
  const [openSnippetsNonce, setOpenSnippetsNonce] = useState(0);
  const [pendingComposerInsert, setPendingComposerInsert] = useState<{
    readonly text: string;
    readonly nonce: number;
  } | null>(null);
  const [isRestoringOfflineModel, setIsRestoringOfflineModel] = useState(true);
  const [rightInspectorTab, setRightInspectorTab] = useState<RightInspectorTab>('tasks');
  const [manualPlanSteps, setManualPlanSteps] = useState<AgentTaskStep[]>([]);
  const activePlanInfoRef = useRef<{
    messageId: string | null;
    steps: readonly AgentTaskStep[];
    targetFilePath: string | null;
  }>({ messageId: null, steps: [], targetFilePath: null });
  const [subagents, setSubagents] = useState<StudioSubagentRecord[]>([]);
  const subagentAbortsRef = useRef<Map<string, AbortController>>(new Map());
  const launchSubagentRef = useRef<((role: string, prompt: string) => StudioSubagentRecord) | null>(null);
  const [subagentAutoHandback, setSubagentAutoHandback] = useState(false);
  const subagentAutoHandbackRef = useRef(false);
  subagentAutoHandbackRef.current = subagentAutoHandback;
  const [scheduledTasks, setScheduledTasks] = useState<StudioScheduledTask[]>(() => loadScheduledTasks());
  const createScheduledTaskRef = useRef<((spec: string) => { ok: boolean; message: string }) | null>(null);
  const [plannerExecutorPairing, setPlannerExecutorPairing] = useState<PlannerExecutorPairing>(() =>
    loadPlannerExecutorPairing()
  );
  const plannerExecutorPairingRef = useRef(plannerExecutorPairing);
  plannerExecutorPairingRef.current = plannerExecutorPairing;
  const sendMessageRef = useRef<((text: string, modeOverride?: ChatMode) => Promise<void> | void) | null>(null);
  const applyPairingTargetRef = useRef<((targetKey: string) => void) | null>(null);
  const [lastLabView, setLastLabView] = useState<'traces' | 'telemetry' | 'scoreboard'>('traces');
  const [updateAvailable, setUpdateAvailable] = useState(false);
  const [updateDismissed, setUpdateDismissed] = useState(false);

  // Restore remembered local PC folder handle from IndexedDB so users can reconnect in one click.
  useEffect(() => {
    let active = true;
    void loadRememberedFolderHandle()
      .then((entry) => {
        if (active && entry) {
          setRememberedFolder(entry);
        }
      })
      .catch(() => {
        // IndexedDB handle store is optional in private/sandboxed contexts.
      });
    return () => {
      active = false;
    };
  }, []);

  // Detect fresh production GitHub Pages deploys when the tab regains focus so open tabs never stay stale.
  useEffect(() => {
    if (typeof window === 'undefined' || typeof document === 'undefined') return;
    const entryScript = document
      .querySelector('script[type="module"][src]')
      ?.getAttribute('src');
    if (!entryScript || !entryScript.includes('/assets/')) return;
    const initialAsset = entryScript.split('?')[0];
    let lastCheckedAt = 0;

    const checkForUpdate = async () => {
      if (document.visibilityState !== 'visible' || !navigator.onLine) return;
      const now = Date.now();
      if (now - lastCheckedAt < 60_000) return;
      lastCheckedAt = now;
      try {
        const res = await fetch('./index.html', { cache: 'no-cache' });
        if (!res.ok) return;
        const html = await res.text();
        const match = /<script\s+type="module"[^>]+src="([^"]+)"/i.exec(html);
        const liveAsset = match?.[1]?.split('?')[0];
        if (liveAsset && liveAsset.includes('/assets/') && liveAsset !== initialAsset) {
          setUpdateAvailable(true);
        }
      } catch {
        // Offline or transient network error — keep silent
      }
    };

    const onVisibility = () => void checkForUpdate();
    window.addEventListener('focus', onVisibility);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      window.removeEventListener('focus', onVisibility);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, []);
  const [focusMode, setFocusMode] = useState(false);
  const focusModeRef = useRef(false);
  focusModeRef.current = focusMode;
  const focusSnapshotRef = useRef<{
    showAgentRail: boolean;
    showRightPanel: boolean;
    showTerminal: boolean;
    showExplorer: boolean;
  } | null>(null);
  const panesVisibilityRef = useRef({
    showAgentRail,
    showRightPanel,
    showTerminal,
    showExplorer,
  });
  panesVisibilityRef.current = {
    showAgentRail,
    showRightPanel,
    showTerminal,
    showExplorer,
  };

  useEffect(() => {
    if (centerView === 'traces' || centerView === 'telemetry' || centerView === 'scoreboard') {
      setLastLabView(centerView);
    }
  }, [centerView]);

  const toggleSplitWorkspace = useCallback((next?: boolean) => {
    setSplitWorkspace((prev) => {
      const resolved = typeof next === 'boolean' ? next : !prev;
      try {
        window.localStorage.setItem(STORAGE_SPLIT_WORKSPACE_KEY, resolved ? '1' : '0');
      } catch {
        // Ignore storage error
      }
      if (resolved && !prev && typeof window !== 'undefined' && window.innerWidth < 1600) {
        splitPrevRightPanelRef.current = panesVisibilityRef.current.showRightPanel;
        setShowRightPanel(false);
      } else if (!resolved && prev && splitPrevRightPanelRef.current !== null) {
        setShowRightPanel(splitPrevRightPanelRef.current);
        splitPrevRightPanelRef.current = null;
      }
      return resolved;
    });
  }, []);

  const pushToast = useCallback(
    (message: string, tone: StudioToastTone = 'info', detail?: string) => {
      const id = `toast-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev.slice(-3), { id, message, tone, detail }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((item) => item.id !== id));
      }, 3800);
    },
    []
  );

  const toggleFocusMode = useCallback(
    (next?: boolean) => {
      const target = typeof next === 'boolean' ? next : !focusModeRef.current;
      if (target === focusModeRef.current) return;
      if (target) {
        focusSnapshotRef.current = { ...panesVisibilityRef.current };
        setShowAgentRail(false);
        setShowRightPanel(false);
        setShowTerminal(false);
        setShowExplorer(false);
        setFocusMode(true);
        pushToast('Zen Focus Mode active', 'info', 'Press ⌘⇧Z or click Focus to restore panes');
      } else {
        const snap = focusSnapshotRef.current;
        if (snap) {
          setShowAgentRail(snap.showAgentRail);
          setShowRightPanel(snap.showRightPanel);
          setShowTerminal(snap.showTerminal);
          setShowExplorer(snap.showExplorer);
        } else {
          setShowAgentRail(true);
          setShowRightPanel(true);
          setShowExplorer(true);
        }
        focusSnapshotRef.current = null;
        setFocusMode(false);
        pushToast('Restored workspace panes', 'info');
      }
    },
    [pushToast]
  );

  const openArtifactInInspector = useCallback((id: string) => {
    setActiveArtifactId(id);
    setRightInspectorTab('artifact');
    setShowRightPanel(true);
    setShowMobileRail(false);
    if (typeof window !== 'undefined' && window.innerWidth < 1024) {
      setMobilePane('telemetry');
    }
  }, []);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const persistPaneWidths = useCallback((next: StudioPaneWidths) => {
    try {
      window.localStorage.setItem(STORAGE_PANE_WIDTHS_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage error
    }
  }, []);

  const startPaneResize = useCallback(
    (
      pane: keyof StudioPaneWidths,
      direction: 1 | -1,
      minWidth: number,
      maxWidth: number
    ) =>
      (e: React.MouseEvent<HTMLDivElement>) => {
        e.preventDefault();
        const startX = e.clientX;
        const initialWidth = paneWidths[pane];
        const prevUserSelect = document.body.style.userSelect;
        const prevCursor = document.body.style.cursor;
        document.body.style.userSelect = 'none';
        document.body.style.cursor = 'col-resize';

        let latestWidth = initialWidth;
        const onMove = (moveEvent: MouseEvent) => {
          const delta = (moveEvent.clientX - startX) * direction;
          latestWidth = Math.min(maxWidth, Math.max(minWidth, Math.round(initialWidth + delta)));
          setPaneWidths((prev) => ({ ...prev, [pane]: latestWidth }));
        };
        const onUp = () => {
          document.body.style.userSelect = prevUserSelect;
          document.body.style.cursor = prevCursor;
          window.removeEventListener('mousemove', onMove);
          window.removeEventListener('mouseup', onUp);
          setPaneWidths((prev) => {
            const next = { ...prev, [pane]: latestWidth };
            persistPaneWidths(next);
            return next;
          });
        };

        window.addEventListener('mousemove', onMove);
        window.addEventListener('mouseup', onUp);
      },
    [paneWidths, persistPaneWidths]
  );

  const resetPaneWidth = useCallback(
    (pane: keyof StudioPaneWidths) => {
      setPaneWidths((prev) => {
        const next = { ...prev, [pane]: DEFAULT_PANE_WIDTHS[pane] };
        persistPaneWidths(next);
        return next;
      });
    },
    [persistPaneWidths]
  );

  useEffect(() => {
    if (showTerminal && !terminalMounted) {
      setTerminalMounted(true);
    }
  }, [showTerminal, terminalMounted]);

  // Local PC Folder (File System Access API + iframe-safe webkitdirectory fallback) & GitHub OAuth state
  const localFolderHandleRef = useRef<FileSystemDirectoryHandle | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const fileUploadInputRef = useRef<HTMLInputElement | null>(null);
  const checkpointInputRef = useRef<HTMLInputElement | null>(null);
  const uploadAutoAttachRef = useRef<boolean>(true);
  const [localFolderName, setLocalFolderName] = useState<string | null>(null);
  const [localFolderMode, setLocalFolderMode] = useState<LocalFolderSyncMode | null>(null);
  const [localImportNotice, setLocalImportNotice] = useState<string | null>(null);
  const [githubConnection, setGithubConnection] = useState<GitHubConnectionState>({
    configured: false,
    connected: false,
    user: null,
    activeRepo: null,
    callbackUrl: '',
  });
  const githubSnapshotRef = useRef<GitHubRepoSnapshot | null>(null);
  const [bridgeState, setBridgeState] = useState<BrowserLoopbackBridgeState>(() =>
    GLOBAL_LOOPBACK_BRIDGE.getState(),
  );

  useEffect(() => {
    return GLOBAL_LOOPBACK_BRIDGE.subscribe(setBridgeState);
  }, []);

  const [convertedStatus, setConvertedStatus] = useState<ConvertedModelStatus>(() =>
    GLOBAL_CONVERTED_MODEL_CLIENT.getStatus()
  );
  const [activeNativeUorl, setActiveNativeUorl] = useState<NativeUorlLoadedSession | null>(null);
  const [nativeHeadTelemetry, setNativeHeadTelemetry] = useState<{
    readonly headBetaQ8: readonly number[];
    readonly headMemRms: readonly number[];
  } | null>(null);
  const nativeUorlAbortRef = useRef<AbortController | null>(null);
  const endpointAbortRef = useRef<AbortController | null>(null);
  const uorQ40ClientRef = useRef<UorQ40WorkerClient | null>(null);
  const [uorq40Loaded, setUorq40Loaded] = useState<UorQ40LoadedInfo | null>(null);
  const [uorq40Cache, setUorq40Cache] = useState<UorQ40CacheInfo | null>(null);
  const [uorq40Progress, setUorq40Progress] = useState<UorQ40DownloadProgress | null>(null);
  const [uorq40Loading, setUorq40Loading] = useState<boolean>(false);
  const [uorq40Error, setUorq40Error] = useState<string | null>(null);

  useEffect(() => {
    const preset = PREBUILT_UORQ40_MODELS[0];
    if (!preset) return;
    let cancelled = false;
    const client = new UorQ40WorkerClient();
    uorQ40ClientRef.current = client;
    void client
      .checkCached(preset.manifestUrl)
      .then((info) => {
        if (!cancelled) setUorq40Cache(info);
      })
      .catch(() => {
        // non-fatal when offline or OPFS unavailable
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleDownloadLoadUorQ40 = useCallback(async (manifestUrl: string) => {
    setUorq40Loading(true);
    setUorq40Error(null);
    setUorq40Progress(null);
    try {
      if (!uorQ40ClientRef.current) {
        uorQ40ClientRef.current = new UorQ40WorkerClient();
      }
      const info = await uorQ40ClientRef.current.downloadAndLoad(manifestUrl, (p) => {
        setUorq40Progress(p);
      });
      setUorq40Loaded(info);
      setUorq40Cache({
        modelId: info.modelId,
        supported: true,
        cachedFiles: 44,
        totalFiles: 44,
        cachedBytes: info.totalBytes,
        totalBytes: info.totalBytes,
        complete: true,
      });
      setHarnessTarget({ kind: 'uorq40-local', modelId: info.modelId, label: info.name });
      setSettingsOpen(false);
      setCenterView('agent');
      setMobilePane('main');
    } catch (err) {
      setUorq40Error(err instanceof Error ? err.message : 'Failed loading UORQ40 model.');
    } finally {
      setUorq40Loading(false);
    }
  }, []);

  const handleAbortUorQ40 = useCallback(() => {
    uorQ40ClientRef.current?.abort();
  }, []);

  const handleUnloadUorQ40 = useCallback(async () => {
    await uorQ40ClientRef.current?.unload();
    setUorq40Loaded(null);
    setHarnessTarget((prev) => (prev.kind === 'uorq40-local' ? { kind: 'hopf-local' } : prev));
  }, []);

  const handleClearUorQ40Cache = useCallback(async (modelId: string) => {
    if (!uorQ40ClientRef.current) {
      uorQ40ClientRef.current = new UorQ40WorkerClient();
    }
    await uorQ40ClientRef.current.clearCache(modelId);
    setUorq40Loaded((prev) => (prev?.modelId === modelId ? null : prev));
    setUorq40Cache((prev) =>
      prev && prev.modelId === modelId
        ? { ...prev, cachedFiles: 0, cachedBytes: 0, complete: false }
        : prev
    );
    setHarnessTarget((prev) => (prev.kind === 'uorq40-local' ? { kind: 'hopf-local' } : prev));
  }, []);
  const [storageQuotaWarning, setStorageQuotaWarning] = useState<string | null>(null);
  const [convertProgress, setConvertProgress] = useState<ConversionProgressEvent | null>(null);
  const [isConvertingModel, setIsConvertingModel] = useState<boolean>(false);
  const [convertError, setConvertError] = useState<string | null>(null);
  const [useSparsemax, setUseSparsemax] = useState<boolean>(true);
  const [useSpeculativeD11, setUseSpeculativeD11] = useState<boolean>(true);
  const [maxOutputTokens, setMaxOutputTokens] = useState<MaxOutputTokensSetting>(() =>
    loadMaxOutputTokensSetting()
  );
  const [thinkingBudget, setThinkingBudget] = useState<ThinkingBudgetSetting>(() =>
    loadThinkingBudgetSetting()
  );
  const [generationSettings, setGenerationSettings] = useState<GenerationSettings>(() =>
    loadGenerationSettings()
  );
  const [installedSkills, setInstalledSkills] = useState<SkillAddon[]>(() =>
    loadInstalledSkills()
  );
  const [mcpServers, setMcpServers] = useState<McpServerConfig[]>(() =>
    loadMcpServers()
  );
  const [syncingMcpServerId, setSyncingMcpServerId] = useState<string | null>(null);

  const activeMcpTools = useMemo(() => getActiveMcpTools(mcpServers), [mcpServers]);
  const activeSkillsContext = useMemo(
    () => formatActiveSkillsForContext(installedSkills, 480),
    [installedSkills]
  );
  const [projectRulesEnabled, setProjectRulesEnabled] = useState<boolean>(true);
  const [studioMemories, setStudioMemories] = useState<StudioMemoryItem[]>(() =>
    loadStudioMemories()
  );
  useEffect(() => {
    saveStudioMemories(studioMemories);
  }, [studioMemories]);

  const [reviewComments, setReviewComments] = useState<InlineReviewComment[]>([]);

  const handleAddStudioMemory = useCallback(
    (input: { kind?: StudioMemoryKind; title?: string; content: string }) => {
      const created = createStudioMemory(input);
      setStudioMemories((prev) => [created, ...prev]);
      return created;
    },
    []
  );

  const handleToggleStudioMemory = useCallback((id: string) => {
    setStudioMemories((prev) =>
      prev.map((m) => (m.id === id ? { ...m, enabled: !m.enabled } : m))
    );
  }, []);

  const handleUpdateStudioMemory = useCallback((id: string, title: string, content: string) => {
    setStudioMemories((prev) =>
      prev.map((m) => (m.id === id ? { ...m, title, content } : m))
    );
  }, []);

  const handleDeleteStudioMemory = useCallback((id: string) => {
    setStudioMemories((prev) => prev.filter((m) => m.id !== id));
  }, []);

  const handleAddReviewComment = useCallback(
    (comment: Omit<InlineReviewComment, 'id' | 'createdAt'>) => {
      const next: InlineReviewComment = {
        ...comment,
        id: `rev-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        createdAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
      setReviewComments((prev) => [...prev, next]);
    },
    []
  );

  const handleRemoveReviewComment = useCallback((id: string) => {
    setReviewComments((prev) => prev.filter((c) => c.id !== id));
  }, []);

  const handleClearReviewComments = useCallback(() => {
    setReviewComments([]);
  }, []);

  const projectRules = useMemo(() => discoverProjectRules(files), [files]);
  const projectWorkflows = useMemo(() => discoverProjectWorkflows(files), [files]);
  const projectRulesContext = useMemo(() => {
    const fileRulesText = projectRulesEnabled ? formatProjectRulesForContext(projectRules, 720) : '';
    const memoryRulesText = formatUserMemoriesForContext(studioMemories, 600);
    return [fileRulesText, memoryRulesText].filter(Boolean).join('\n\n');
  }, [projectRules, projectRulesEnabled, studioMemories]);
  const modifiedPaths = useMemo(() => {
    const set = new Set<string>();
    for (const p of Object.keys(fileSnapshots)) {
      if ((fileSnapshots[p]?.length ?? 0) > 0) set.add(p);
    }
    for (const f of files) {
      if (f.modified) set.add(f.path);
    }
    return Array.from(set);
  }, [fileSnapshots, files]);

  const handleChangeMaxOutputTokens = useCallback((next: MaxOutputTokensSetting) => {
    setMaxOutputTokens(next);
    saveMaxOutputTokensSetting(next);
  }, []);

  const handleChangeThinkingBudget = useCallback((next: ThinkingBudgetSetting) => {
    setThinkingBudget(next);
    saveThinkingBudgetSetting(next);
  }, []);

  const handleChangeGenerationSettings = useCallback((next: GenerationSettings) => {
    setGenerationSettings(next);
    saveGenerationSettings(next);
  }, []);

  const updateSkills = useCallback((updater: (prev: SkillAddon[]) => SkillAddon[]) => {
    setInstalledSkills((prev) => {
      const next = updater(prev);
      saveInstalledSkills(next);
      return next;
    });
  }, []);

  const updateMcpServers = useCallback(
    (updater: (prev: McpServerConfig[]) => McpServerConfig[]) => {
      setMcpServers((prev) => {
        const next = updater(prev);
        saveMcpServers(next);
        return next;
      });
    },
    []
  );

  const handleSyncMcpServer = useCallback(
    async (id: string, explicitServer?: McpServerConfig) => {
      const target = explicitServer ?? mcpServers.find((s) => s.id === id);
      if (!target) return;
      setSyncingMcpServerId(id);
      try {
        const tools = await connectAndListMcpTools(target);
        updateMcpServers((prev) =>
          prev.map((s) =>
            s.id === id
              ? {
                  ...s,
                  tools,
                  status: 'connected',
                  lastSyncedAt: new Date().toISOString(),
                  lastError: undefined,
                }
              : s
          )
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Failed to connect to MCP server';
        updateMcpServers((prev) =>
          prev.map((s) =>
            s.id === id
              ? {
                  ...s,
                  status: 'error',
                  lastError: msg,
                }
              : s
          )
        );
      } finally {
        setSyncingMcpServerId((cur) => (cur === id ? null : cur));
      }
    },
    [mcpServers, updateMcpServers]
  );

  const handleAddMcpServer = useCallback(
    async (params: {
      name: string;
      endpointUrl: string;
      description: string;
      authHeader?: string;
    }) => {
      const headers = params.authHeader
        ? {
            Authorization: params.authHeader.startsWith('Bearer ')
              ? params.authHeader
              : `Bearer ${params.authHeader}`,
          }
        : undefined;
      const srv = createMcpServerConfig({
        name: params.name,
        endpointUrl: params.endpointUrl,
        description: params.description,
        headers,
      });
      updateMcpServers((prev) => [srv, ...prev]);
      await handleSyncMcpServer(srv.id, srv);
    },
    [handleSyncMcpServer, updateMcpServers]
  );

  const handleInstallCatalogItem = useCallback(
    (item: MarketplaceCatalogItem) => {
      if (item.kind === 'skill') {
        updateSkills((prev) => {
          if (prev.some((s) => (s.builtInCatalogId ?? s.id) === item.id)) return prev;
          return [createSkillFromCatalog(item), ...prev];
        });
      } else if (item.defaultEndpointUrl) {
        const srv = createMcpServerConfig({
          name: item.name,
          endpointUrl: item.defaultEndpointUrl,
          description: item.description,
          category: item.category,
        });
        updateMcpServers((prev) => {
          if (prev.some((s) => s.endpointUrl === srv.endpointUrl)) return prev;
          return [srv, ...prev];
        });
        void handleSyncMcpServer(srv.id, srv);
      }
    },
    [handleSyncMcpServer, updateMcpServers, updateSkills]
  );

  const handleToggleSkill = useCallback(
    (id: string) => {
      updateSkills((prev) => prev.map((s) => (s.id === id ? { ...s, enabled: !s.enabled } : s)));
    },
    [updateSkills]
  );

  const handleRemoveSkill = useCallback(
    (id: string) => {
      updateSkills((prev) => prev.filter((s) => s.id !== id));
    },
    [updateSkills]
  );

  const handleCreateCustomSkill = useCallback(
    (params: {
      name: string;
      description: string;
      instructions: string;
      category: PluginCategory;
    }) => {
      const skill = createCustomSkill(params);
      updateSkills((prev) => [skill, ...prev]);
    },
    [updateSkills]
  );

  const handleToggleMcpServer = useCallback(
    (id: string) => {
      updateMcpServers((prev) =>
        prev.map((s) => (s.id === id ? { ...s, enabled: !s.enabled } : s))
      );
    },
    [updateMcpServers]
  );

  const handleRemoveMcpServer = useCallback(
    (id: string) => {
      updateMcpServers((prev) => prev.filter((s) => s.id !== id));
    },
    [updateMcpServers]
  );

  const handleImportPluginBundle = useCallback(
    (newSkills: SkillAddon[], newServers: McpServerConfig[]) => {
      if (newSkills.length > 0) {
        updateSkills((prev) => {
          const existingIds = new Set(prev.map((s) => s.id));
          return [...newSkills.filter((s) => !existingIds.has(s.id)), ...prev];
        });
      }
      if (newServers.length > 0) {
        updateMcpServers((prev) => {
          const existingUrls = new Set(prev.map((s) => s.endpointUrl));
          return [...newServers.filter((s) => !existingUrls.has(s.endpointUrl)), ...prev];
        });
      }
    },
    [updateMcpServers, updateSkills]
  );

  const initialSessionsRef = useRef<StoredAgentSession[] | null>(null);
  if (!initialSessionsRef.current) {
    initialSessionsRef.current = loadSavedSessions();
  }
  const [sessions, setSessions] = useState<StoredAgentSession[]>(() => initialSessionsRef.current!);
  const [activeSessionId, setActiveSessionId] = useState<string>(
    () => initialSessionsRef.current![0]?.id ?? 'sess-initial'
  );
  const [messages, setMessages] = useState<ChatMessage[]>(
    () => initialSessionsRef.current![0]?.messages ?? []
  );
  const [artifacts, setArtifacts] = useState<AgentArtifact[]>(() => loadSavedArtifacts());
  const [activeArtifactId, setActiveArtifactId] = useState<string | null>(null);

  const [isGenerating, setIsGenerating] = useState(false);
  const [recentToolCalls, setRecentToolCalls] = useState<StudioToolCallLog[]>([]);

  const [preserve4DFiber, setPreserve4DFiber] = useState<boolean>(true);
  const [manifold, setManifold] = useState<LiveManifoldSnapshot>(() =>
    GLOBAL_UOR_RUNTIME.getLatestManifold()
  );
  const studioFullTracesRef = useRef<OtelUorTrace[]>([createBootstrapDemoTurnTrace()]);
  const [traces, setTraces] = useState<readonly OtelUorTrace[]>(() =>
    mergeUniqueTraces(studioFullTracesRef.current, GLOBAL_UOR_RUNTIME.getTraces())
  );
  const [focusedTraceId, setFocusedTraceId] = useState<string | null>(
    () => studioFullTracesRef.current[0]?.traceId ?? null
  );
  const [focusedTraceNonce, setFocusedTraceNonce] = useState(0);
  const [focusedTokenIndex, setFocusedTokenIndex] = useState<number | null>(null);
  const [pulseCounter, setPulseCounter] = useState(0);

  const syncMergedTraces = useCallback(() => {
    setTraces(mergeUniqueTraces(studioFullTracesRef.current, GLOBAL_UOR_RUNTIME.getTraces()));
  }, []);

  const recordFullTurnTrace = useCallback(
    (trace: OtelUorTrace) => {
      studioFullTracesRef.current = [trace, ...studioFullTracesRef.current].slice(0, 24);
      setFocusedTraceId(trace.traceId);
      setFocusedTokenIndex(null);
      syncMergedTraces();
    },
    [syncMergedTraces]
  );

  const [benchmarkResult, setBenchmarkResult] = useState<D11BenchmarkResult | null>(null);
  const [radialReport] = useState<RadialComparisonReport>(() =>
    run4DKeptVs2DAblatedComparison(Array.from({ length: 32 }, (_, i) => 260 + i * 7))
  );
  const [cliffordVersion, setCliffordVersion] = useState(0);
  const [liveBackdropTokens, setLiveBackdropTokens] = useState<readonly LiveTokenEvent[]>([]);
  const [activeStreamPhase, setActiveStreamPhase] = useState<
    'thinking' | 'tool' | 'streaming' | 'done'
  >('done');

  const recordTraceToServer = useCallback((trace: OtelUorTrace | undefined) => {
    if (!trace || isStaticDeployment()) return;
    const redactedTrace: OtelUorTrace = {
      ...trace,
      promptSummary: '[redacted]',
      provenance: trace.provenance
        ? { ...trace.provenance, promptText: '[redacted]' }
        : undefined,
    };
    fetch('/api/v1/traces', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Requested-With': 'uor-r4-studio',
      },
      body: JSON.stringify({ trace: redactedTrace }),
    }).catch(() => {});
  }, []);

  const discoverEndpointProfileById = useCallback(
    async (id: string, snapshotOverride?: readonly EndpointProfile[]) => {
      const sourceList = snapshotOverride ?? endpointProfilesRef.current;
      const target = sourceList.find((p) => p.id === id);
      if (!target || !target.baseUrl.trim()) return;
      setDiscoveringEndpointId(id);
      try {
        const modelsUrl = normalizeBrowserEndpointUrl(target.baseUrl, '/models');
        const headers: Record<string, string> = {};
        if (target.apiKey?.trim()) {
          headers.Authorization = `Bearer ${target.apiKey.trim()}`;
        }
        const res = await fetch(modelsUrl, {
          method: 'GET',
          headers,
          signal: AbortSignal.timeout(10000),
        });
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} from ${modelsUrl}`);
        }
        const payload = (await res.json()) as unknown;
        const models = extractEndpointModelIds(payload);
        if (models.length === 0) {
          throw new Error(`No models returned from ${modelsUrl}`);
        }
        setEndpointProfiles((prev) => {
          const next = prev.map((p) =>
            p.id === id
              ? {
                  ...p,
                  models,
                  discovered: true,
                  lastError: undefined,
                  lastCheckedAt: nowTimeLabel(),
                }
              : p
          );
          saveEndpointProfiles(next);
          return next;
        });
      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : 'Could not reach endpoint directly from browser (check URL and CORS).';
        setEndpointProfiles((prev) => {
          const next = prev.map((p) =>
            p.id === id
              ? {
                  ...p,
                  discovered: false,
                  lastError: message,
                  lastCheckedAt: nowTimeLabel(),
                }
              : p
          );
          saveEndpointProfiles(next);
          return next;
        });
      } finally {
        setDiscoveringEndpointId((curr) => (curr === id ? null : curr));
      }
    },
    []
  );

  const handleAddEndpointProfile = useCallback(
    async (name: string, baseUrl: string, apiKey?: string) => {
      const created = createEndpointProfile(name, baseUrl, apiKey);
      if (!created.baseUrl) return;
      const existing = endpointProfilesRef.current.find((p) => p.baseUrl === created.baseUrl);
      const targetId = existing ? existing.id : created.id;
      const nextList = existing
        ? endpointProfilesRef.current.map((p) =>
            p.id === existing.id
              ? {
                  ...p,
                  name: created.name || p.name,
                  ...(created.apiKey ? { apiKey: created.apiKey } : {}),
                  lastError: undefined,
                }
              : p
          )
        : [created, ...endpointProfilesRef.current];
      endpointProfilesRef.current = nextList;
      setEndpointProfiles(nextList);
      saveEndpointProfiles(nextList);
      await discoverEndpointProfileById(targetId, nextList);
    },
    [discoverEndpointProfileById]
  );

  const handleRemoveEndpointProfile = useCallback(
    (id: string) => {
      const removed = endpointProfilesRef.current.find((p) => p.id === id);
      const nextList = endpointProfilesRef.current.filter((p) => p.id !== id);
      endpointProfilesRef.current = nextList;
      setEndpointProfiles(nextList);
      saveEndpointProfiles(nextList);
      if (removed) {
        setHarnessTarget((prev) =>
          prev.kind === 'browser-endpoint' &&
          (prev.endpointId === id || prev.baseUrl === removed.baseUrl)
            ? { kind: convertedStatus.loaded ? 'converted-local' : 'hopf-local' }
            : prev
        );
      }
    },
    [convertedStatus.loaded]
  );

  const handleDiscoverAllEndpoints = useCallback(async () => {
    const list = [...endpointProfilesRef.current];
    if (list.length === 0) return;
    setDiscoveringEndpointId('all');
    try {
      for (const profile of list) {
        await discoverEndpointProfileById(profile.id, endpointProfilesRef.current);
      }
    } finally {
      setDiscoveringEndpointId(null);
    }
  }, [discoverEndpointProfileById]);

  // Bootstrap workspace files from browser IndexedDB VFS and initial 4D Hopf state
  useEffect(() => {
    let active = true;
    const bootstrap = async () => {
      let loadedFiles: WorkspaceFile[] = INITIAL_WORKSPACE_FILES.map((f) => ({ ...f }));
      try {
        await GLOBAL_BROWSER_FS.hydrateFromIndexedDb();
        const vfsFiles = GLOBAL_BROWSER_FS.listWorkspaceFiles();
        if (vfsFiles.length > 0) {
          loadedFiles = vfsFiles;
          if (active) {
            setFiles(loadedFiles);
            filesRef.current = loadedFiles;
          }
        }
      } catch {
        // In-memory seed fallback
      }
      if (!active) return;

      GLOBAL_UOR_RUNTIME.indexWorkspace(loadedFiles);
      const bootReport = GLOBAL_UOR_RUNTIME.runD11ForwardPass(
        'Initialize UOR-R4 4D Hopf manifold and client-side WebAssembly workspace'
      );
      const initialBench = GLOBAL_UOR_RUNTIME.runThroughputBenchmark(10000);
      setManifold(bootReport.manifold);
      syncMergedTraces();
      setBenchmarkResult(initialBench);
      setCliffordVersion((v) => v + 1);
      setPulseCounter((c) => c + 1);
    };
    bootstrap();
    return () => {
      active = false;
    };
  }, []);

  // Subscribe to Converted UOR-R4 Web Worker & auto-restore cached checkpoint
  useEffect(() => {
    const unsubStatus = GLOBAL_CONVERTED_MODEL_CLIENT.onStatus((st) => {
      setConvertedStatus(st);
      setHarnessTarget((prev) => {
        if (st.loaded && prev.kind === 'hopf-local') {
          return { kind: 'converted-local' };
        }
        if (!st.loaded && prev.kind === 'converted-local') {
          return { kind: 'hopf-local' };
        }
        return prev;
      });
    });
    const unsubProg = GLOBAL_CONVERTED_MODEL_CLIENT.onProgress((ev) => {
      setConvertProgress(ev);
    });
    GLOBAL_CONVERTED_MODEL_CLIENT.restoreOfflineModel()
      .catch(() => {})
      .finally(() => setIsRestoringOfflineModel(false));
    return () => {
      unsubStatus();
      unsubProg();
    };
  }, []);

  // Server-side API bridge (/api/v1/bridge/*) removed: browser-loaded .uor-r4 models run strictly locally inside the browser Web Worker.

  const isGeneratingRef = useRef(isGenerating);
  isGeneratingRef.current = isGenerating;
  const lastPrewarmKeyRef = useRef('');
  const pinnedMemoryBySessionRef = useRef<Record<string, PinnedConversationMemory | null>>({});

  // Quietly pre-warm the local .uor-r4 model's KV cache ONLY when the model loads or system prompt/kernel config changes
  // (never after each finished turn, so multi-turn conversation KV caches stay intact!)
  useEffect(() => {
    if (!convertedStatus.loaded || !convertedStatus.config) {
      lastPrewarmKeyRef.current = '';
      return;
    }
    const cfg = convertedStatus.config;
    const backendId = convertedStatus.backend ?? 'wasm-popcnt-4x';
    const customBlock = generationSettings.customInstructions.trim()
      ? `\n\nCustom user instructions:\n${generationSettings.customInstructions.trim()}`
      : '';
    const staticSystemPrompt =
      buildConvertedAgentSystemPrompt({
        modelId: cfg.modelId,
        backend: backendId,
        mode: chatMode === 'plan' ? 'agent' : chatMode,
        allowOnlineTools,
        enabledTools,
        mcpTools: activeMcpTools,
        activeFile: null,
        filePaths: undefined,
        activeGithubRepo: githubConnection.activeRepo?.repo ?? null,
        localFolderName,
      }) + customBlock;

    const prewarmKey = `${cfg.modelId}|${backendId}|${useSparsemax ? 1 : 0}|${preserve4DFiber ? 1 : 0}|${staticSystemPrompt}`;
    if (lastPrewarmKeyRef.current === prewarmKey) return;

    const timer = window.setTimeout(() => {
      if (isGeneratingRef.current) return;
      lastPrewarmKeyRef.current = prewarmKey;
      GLOBAL_CONVERTED_MODEL_CLIENT.prewarmSystemPrompt(staticSystemPrompt, {
        useEpanechnikovSparsemax: useSparsemax,
        preserve4DHopfFiber: preserve4DFiber,
      }).catch(() => {});
    }, 900);

    return () => window.clearTimeout(timer);
  }, [
    activeMcpTools,
    allowOnlineTools,
    chatMode,
    convertedStatus.backend,
    convertedStatus.config,
    convertedStatus.loaded,
    enabledTools,
    generationSettings.customInstructions,
    githubConnection.activeRepo?.repo,
    localFolderName,
    preserve4DFiber,
    useSparsemax,
  ]);

  // Warm-seed the D11 speculative draft suffix trie with active workspace/attached-file text
  useEffect(() => {
    if (!convertedStatus.loaded || isGenerating) return;
    const chunks: string[] = [];
    for (const p of attachedPaths.slice(0, 4)) {
      const f = files.find((item) => item.path === p);
      if (f) chunks.push(`// ${f.path}\n${f.content.slice(0, 2500)}`);
    }
    const currentActiveFile = files.find((item) => item.path === activeFilePath) ?? null;
    if (currentActiveFile && !attachedPaths.includes(currentActiveFile.path)) {
      chunks.push(`// ${currentActiveFile.path}\n${currentActiveFile.content.slice(0, 2500)}`);
    }
    if (files.length > 0) {
      chunks.push(files.slice(0, 30).map((f) => f.path).join('\n'));
    }
    const seedText = chunks.join('\n\n').slice(0, 10000);
    if (!seedText) return;
    const timer = window.setTimeout(() => {
      GLOBAL_CONVERTED_MODEL_CLIENT.warmDraftContext(seedText).catch(() => {});
    }, 600);
    return () => window.clearTimeout(timer);
  }, [activeFilePath, attachedPaths, convertedStatus.loaded, files, isGenerating]);

  // Global Cmd+K (Command Palette), Cmd+P (Quick File Open), Cmd+Shift+F (Workspace Search), Cmd+, (Settings), Cmd+/ (Shortcuts), Ctrl+` (Mini-Linux Terminal)
  const handleSelectFileAtLineRef = useRef<
    ((path: string, line?: number, openDiff?: boolean, preserveSplit?: boolean) => void) | null
  >(null);

  useEffect(() => {
    const isInputTarget = (target: EventTarget | null) => {
      const el = (document.activeElement ?? target) as HTMLElement | null;
      return Boolean(
        el &&
          (el.tagName === 'INPUT' ||
            el.tagName === 'TEXTAREA' ||
            el.tagName === 'SELECT' ||
            el.isContentEditable)
      );
    };
    const closeOtherModals = (keep?: 'palette' | 'settings' | 'pr' | 'shortcuts') => {
      if (keep !== 'palette') setShowCommandPalette(false);
      if (keep !== 'settings') setSettingsOpen(false);
      if (keep !== 'pr') setShowPrDrawer(false);
      if (keep !== 'shortcuts') setShowShortcutsModal(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && !e.metaKey && !e.altKey && (e.key === '`' || e.code === 'Backquote')) {
        e.preventDefault();
        const inLab =
          centerViewRef.current === 'traces' ||
          centerViewRef.current === 'telemetry' ||
          centerViewRef.current === 'scoreboard';
        if (inLab) {
          setCenterView('agent');
          setMobilePane('main');
          setShowTerminal(true);
        } else {
          setMobilePane('main');
          setShowTerminal((v) => !v);
        }
        return;
      }
      const mod = e.metaKey || e.ctrlKey;
      if (e.altKey && !mod && !e.shiftKey && (e.key === ']' || e.key === '[')) {
        if (isInputTarget(e.target)) return;
        if (modifiedPaths.length > 0) {
          e.preventDefault();
          const curIdx = modifiedPaths.indexOf(activeFilePath);
          const delta = e.key === ']' ? 1 : -1;
          const nextIdx =
            curIdx === -1
              ? 0
              : (curIdx + delta + modifiedPaths.length) % modifiedPaths.length;
          const nextPath = modifiedPaths[nextIdx];
          if (centerViewRef.current === 'agent' && !splitWorkspace) {
            toggleSplitWorkspace(true);
          } else if (centerViewRef.current !== 'agent' && centerViewRef.current !== 'files') {
            setCenterView('files');
          }
          handleSelectFileAtLineRef.current?.(
            nextPath,
            undefined,
            true,
            centerViewRef.current === 'agent'
          );
          setMobilePane('main');
        }
        return;
      }
      if (!mod) {
        if (e.key === '?' && !e.altKey) {
          if (!isInputTarget(e.target)) {
            e.preventDefault();
            closeOtherModals('shortcuts');
            setShowShortcutsModal((v) => !v);
          }
        }
        return;
      }
      const key = e.key.toLowerCase();
      if (key === 'k') {
        e.preventDefault();
        closeOtherModals('palette');
        setPaletteMode('all');
        setShowCommandPalette((v) => !v);
      } else if (key === 'p' && !e.shiftKey) {
        e.preventDefault();
        closeOtherModals('palette');
        setPaletteMode('files');
        setShowCommandPalette(true);
      } else if (key === 'f' && e.shiftKey) {
        e.preventDefault();
        if (
          centerViewRef.current === 'traces' ||
          centerViewRef.current === 'telemetry' ||
          centerViewRef.current === 'scoreboard'
        ) {
          setCenterView('files');
        }
        setShowAgentRail(true);
        setLeftSidebarTab('files');
        setExplorerTab('search');
        setExplorerSearchFocusNonce((n) => n + 1);
        setMobilePane('main');
        if (typeof window !== 'undefined' && window.innerWidth < 768) {
          setShowMobileRail(true);
        }
      } else if (e.key === '\\') {
        e.preventDefault();
        setCenterView((prev) => (prev === 'agent' || prev === 'files' ? prev : 'agent'));
        setMobilePane('main');
        toggleSplitWorkspace();
      } else if (key === 'g' && e.shiftKey) {
        e.preventDefault();
        closeOtherModals('pr');
        setPrDrawerMode(activeGitHubPr ? 'review' : 'create');
        setShowPrDrawer((v) => !v);
      } else if ((key === '1' || key === '2' || key === '3') && !e.shiftKey && !e.altKey) {
        if (isInputTarget(e.target)) return;
        e.preventDefault();
        if (key === '1') setCenterView('agent');
        else if (key === '2') setCenterView('files');
        else setCenterView(lastLabView);
        setMobilePane('main');
      } else if (
        (e.key === '.' || e.key === '>' || e.code === 'Period') &&
        e.shiftKey &&
        !e.altKey
      ) {
        if (isInputTarget(e.target)) return;
        e.preventDefault();
        toggleFocusMode();
      } else if (e.key === ',') {
        e.preventDefault();
        closeOtherModals('settings');
        setSettingsOpen((v) => !v);
      } else if (e.key === '?' || (e.shiftKey && e.key === '/')) {
        if (isInputTarget(e.target) && e.key !== '?') {
          return;
        }
        e.preventDefault();
        closeOtherModals('shortcuts');
        setShowShortcutsModal((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    activeFilePath,
    activeGitHubPr,
    lastLabView,
    modifiedPaths,
    splitWorkspace,
    toggleFocusMode,
    toggleSplitWorkspace,
  ]);

  // Persist active conversation into multi-session inbox
  useEffect(() => {
    const compact = messages.slice(-24).map((m) => ({
      id: m.id,
      role: m.role,
      content: m.content,
      mode: m.mode,
      engineLabel: m.engineLabel,
      attachedPaths: m.attachedPaths,
      toolCalls: m.toolCalls,
      taskSteps: m.taskSteps,
      artifactNames: m.artifactNames,
      timestamp: m.timestamp,
    }));
    setSessions((prev) => {
      const firstUser = compact.find((m) => m.role === 'user');
      const nextTitle = firstUser ? firstUser.content.trim().slice(0, 36) : 'New Conversation';
      const exists = prev.some((s) => s.id === activeSessionId);
      const compactSerialized = JSON.stringify(compact);
      const updated = exists
        ? prev.map((s) => {
            if (s.id !== activeSessionId) return s;
            const unchanged = JSON.stringify(s.messages) === compactSerialized;
            return unchanged && s.title === nextTitle
              ? s
              : {
                  ...s,
                  title: nextTitle,
                  updatedAt: unchanged ? s.updatedAt : nowTimeLabel(),
                  messages: compact,
                };
          })
        : [{ id: activeSessionId, title: nextTitle, updatedAt: nowTimeLabel(), messages: compact }, ...prev];
      try {
        window.localStorage.setItem(STORAGE_SESSIONS_KEY, JSON.stringify(updated.slice(0, 16)));
        window.localStorage.setItem(STORAGE_MESSAGES_KEY, JSON.stringify(compact));
      } catch (err) {
        const msg =
          err instanceof Error && err.name === 'QuotaExceededError'
            ? 'Browser localStorage quota reached — older conversation history could not be saved locally. Export or delete old sessions to free space.'
            : 'Unable to persist conversation history to localStorage in this browser context.';
        setStorageQuotaWarning(msg);
      }
      return updated.slice(0, 16);
    });
  }, [messages, activeSessionId]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_ARTIFACTS_KEY, JSON.stringify(artifacts.slice(0, 20)));
    } catch (err) {
      if (err instanceof Error && err.name === 'QuotaExceededError') {
        setStorageQuotaWarning(
          'Browser localStorage quota reached — recent artifacts could not be saved locally. Clear old artifacts to free space.'
        );
      }
    }
  }, [artifacts]);

  const sessionSummaries = useMemo<AgentSessionSummary[]>(
    () =>
      sessions.map((s) => {
        const editedSet = new Set<string>();
        const artifactSet = new Set<string>();
        let lastPreview = '';
        for (const m of s.messages) {
          if (m.content?.trim()) {
            lastPreview = m.content.trim().slice(0, 72);
          }
          if (m.toolCalls) {
            for (const tc of m.toolCalls) {
              if (
                (tc.name === 'workspace_write' || tc.name === 'workspace_replace') &&
                typeof tc.args.path === 'string'
              ) {
                editedSet.add(tc.args.path);
              }
            }
          }
          if (m.artifactNames) {
            for (const a of m.artifactNames) artifactSet.add(a);
          }
        }
        const isActiveRunning = s.id === activeSessionId && isGenerating;
        return {
          id: s.id,
          title: s.title,
          updatedAt: s.updatedAt,
          messageCount: s.messages.length,
          status: isActiveRunning ? 'running' : 'idle',
          editedFilesCount: editedSet.size,
          artifactCount: artifactSet.size,
          preview: lastPreview,
          pinned: pinnedSessionIds.includes(s.id),
        };
      }),
    [sessions, activeSessionId, isGenerating, pinnedSessionIds]
  );

  const activeArtifact = useMemo(
    () => artifacts.find((a) => a.id === activeArtifactId) ?? null,
    [artifacts, activeArtifactId]
  );

  const openFiles = useMemo(
    () =>
      openPaths
        .map((p) => files.find((f) => f.path === p))
        .filter((f): f is WorkspaceFile => f !== undefined),
    [openPaths, files]
  );

  const activeFile = useMemo(
    () => files.find((f) => f.path === activeFilePath) ?? null,
    [files, activeFilePath]
  );

  const cliffordFacts = useMemo(() => {
    void cliffordVersion;
    return GLOBAL_UOR_RUNTIME.cliffordStore.listAll();
  }, [cliffordVersion]);

  const activeModelLabel = useMemo(() => {
    if (harnessTarget.kind === 'browser-endpoint') return harnessTarget.model;
    if (harnessTarget.kind === 'uorq40-local') return uorq40Loaded?.name ?? harnessTarget.label;
    if (harnessTarget.kind === 'native-uorl') {
      return activeNativeUorl?.filename ?? harnessTarget.modelName;
    }
    if (harnessTarget.kind === 'converted-local' && convertedStatus.loaded && convertedStatus.config) {
      return convertedStatus.config.modelId.split('/').pop() ?? convertedStatus.config.modelId;
    }
    return '4D Hopf Local';
  }, [harnessTarget, convertedStatus, activeNativeUorl, uorq40Loaded]);

  const handleNativeUorlLoaded = useCallback(
    (session: NativeUorlLoadedSession, openInChat?: boolean) => {
      setActiveNativeUorl((prev) => {
        if (prev?.workerClient && prev.workerClient !== session.workerClient) {
          prev.workerClient.dispose();
        }
        return session;
      });
      setHarnessTarget({
        kind: 'native-uorl',
        modelName: session.filename,
        version: session.version,
      });
      const record = buildCheckpointRecord(session);
      setLoadedCheckpoints((prev) => {
        const filtered = prev.filter(
          (item) =>
            !(
              item.filename === record.filename &&
              item.fileBytes === record.fileBytes &&
              item.version === record.version
            )
        );
        return [record, ...filtered].slice(0, 12);
      });
      pushToast(`Loaded ${session.filename}`, 'success', session.archSummary);
      if (openInChat) {
        setSettingsOpen(false);
        setCenterView('agent');
        setMobilePane('main');
      }
    },
    [pushToast]
  );

  const handleLoadCheckpointFile = useCallback(
    async (file: File, openInChat = true) => {
      try {
        const buf = await file.arrayBuffer();
        const { session } = await loadNativeUorlBytesWithWorker(buf, file.name, {
          preferWorker: true,
        });
        handleNativeUorlLoaded(session, openInChat);
      } catch (err) {
        pushToast(
          `Failed to load ${file.name}`,
          'error',
          err instanceof Error ? err.message : 'Invalid .uor-lut checkpoint binary.'
        );
      }
    },
    [handleNativeUorlLoaded, pushToast]
  );

  const handleTriggerLoadCheckpoint = useCallback(() => {
    const input = checkpointInputRef.current;
    if (input) {
      input.value = '';
      input.click();
    }
  }, []);

  const syncFileToLinuxWorkspace = useCallback((path: string, content: string) => {
    try {
      GLOBAL_BROWSER_FS.writeTextFile(path, content, WORKSPACE_MOUNT);
    } catch {
      // Ignore invalid path
    }
    if (localFolderHandleRef.current) {
      writeLocalPcFile(localFolderHandleRef.current, path, content).catch(() => {});
    }
  }, []);

  const collectWorkspaceFileMap = useCallback((): Record<string, string> => {
    const list = GLOBAL_BROWSER_FS.listWorkspaceFiles();
    const source = list.length > 0 ? list : filesRef.current;
    const out: Record<string, string> = {};
    for (const f of source) {
      out[f.path] = f.content;
    }
    return out;
  }, []);

  const refreshGitHubStatus = useCallback(async () => {
    const token = loadStoredGitHubToken();
    if (token) {
      try {
        const user = await fetchGitHubUser(token);
        const snap = githubSnapshotRef.current;
        setGithubConnection((prev) => ({
          configured: true,
          connected: true,
          user,
          authMode: 'pat',
          activeRepo: snap
            ? {
                repo: snap.repo,
                branch: snap.branch,
                dir: '/workspace',
                lastSyncedAt: snap.pulledAt,
              }
            : prev.activeRepo,
          callbackUrl:
            prev.callbackUrl ||
            (typeof window !== 'undefined' ? `${window.location.origin}/auth/callback` : '/auth/callback'),
        }));
        return;
      } catch {
        clearStoredGitHubToken();
      }
    }

    if (isStaticDeployment()) {
      setGithubConnection((prev) => ({
        ...prev,
        configured: false,
        connected: false,
        user: null,
        authMode: prev.activeRepo ? 'public' : undefined,
      }));
      return;
    }

    try {
      const resp = await fetch('/api/auth/github/status', { credentials: 'include' });
      if (probeResponseLooksStatic(resp) || !resp.ok) return;
      const data = (await resp.json()) as GitHubConnectionState;
      setGithubConnection({
        configured: Boolean(data.configured),
        connected: Boolean(data.connected),
        user: data.user ?? null,
        activeRepo: data.activeRepo ?? null,
        authMode: data.connected ? 'oauth' : undefined,
        callbackUrl: data.callbackUrl || `${window.location.origin}/auth/callback`,
      });
    } catch {
      // Offline / dev restart
    }
  }, []);

  useEffect(() => {
    void refreshGitHubStatus();
  }, [refreshGitHubStatus]);

  const handleGitHubTokenConnect = useCallback(
    async (token: string, remember: boolean): Promise<{ ok: boolean; message: string }> => {
      try {
        const clean = token.trim();
        const user = await fetchGitHubUser(clean);
        saveStoredGitHubToken(clean, remember);
        const snap = githubSnapshotRef.current;
        setGithubConnection((prev) => ({
          configured: true,
          connected: true,
          user,
          authMode: 'pat',
          activeRepo: snap
            ? {
                repo: snap.repo,
                branch: snap.branch,
                dir: '/workspace',
                lastSyncedAt: snap.pulledAt,
              }
            : prev.activeRepo,
          callbackUrl:
            prev.callbackUrl ||
            (typeof window !== 'undefined' ? `${window.location.origin}/auth/callback` : '/auth/callback'),
        }));
        return {
          ok: true,
          message: `Connected as @${user.login} via direct browser GitHub HTTPS API.`,
        };
      } catch (err) {
        return {
          ok: false,
          message: err instanceof Error ? err.message : 'GitHub token validation failed.',
        };
      }
    },
    [],
  );

  const handleGitHubTokenDisconnect = useCallback(async () => {
    clearStoredGitHubToken();
    setGithubConnection((prev) => ({
      ...prev,
      connected: false,
      user: null,
      authMode: prev.activeRepo ? 'public' : undefined,
    }));
    if (!isStaticDeployment()) {
      await fetch('/api/auth/github/logout', {
        method: 'POST',
        credentials: 'include',
      }).catch(() => {});
    }
  }, []);

  const handlePullGitHubRepo = useCallback(
    async (repo: string, branch?: string): Promise<{ ok: boolean; message: string }> => {
      try {
        const token = loadStoredGitHubToken();
        const pulled = await pullGitHubRepoTree({
          repo,
          branch,
          token,
          maxFiles: 220,
        });
        const entries = Object.entries(pulled.files);
        for (const [path, content] of entries) {
          GLOBAL_BROWSER_FS.writeTextFile(path, content, WORKSPACE_MOUNT, true);
        }
        const merged = GLOBAL_BROWSER_FS.listWorkspaceFiles();
        setFiles(merged);
        filesRef.current = merged;
        GLOBAL_UOR_RUNTIME.indexWorkspace(merged);
        setCliffordVersion((v) => v + 1);

        const pulledAt = new Date().toISOString();
        const nextSnap: GitHubRepoSnapshot = {
          repo: pulled.repo,
          branch: pulled.branch,
          baseCommitSha: pulled.baseCommitSha,
          baseTreeSha: pulled.baseTreeSha,
          files: { ...pulled.files },
          pulledAt,
        };
        githubSnapshotRef.current = nextSnap;

        setGithubConnection((prev) => ({
          ...prev,
          activeRepo: {
            repo: pulled.repo,
            branch: pulled.branch,
            dir: '/workspace',
            lastSyncedAt: pulledAt,
          },
        }));

        const skipNote =
          pulled.skipped.length > 0 ? ` (${pulled.skipped.length} binary/large skipped)` : '';
        return {
          ok: true,
          message: `Pulled ${entries.length} files from ${pulled.repo}@${pulled.branch}${skipNote} into IndexedDB workspace.`,
        };
      } catch (err) {
        return {
          ok: false,
          message: err instanceof Error ? err.message : 'GitHub import request failed.',
        };
      }
    },
    [],
  );

  const handleGetGitStatus = useCallback(async (): Promise<
    Array<{ status: string; path: string }>
  > => {
    const snap = githubSnapshotRef.current;
    if (!snap) return [];
    const currentMap = collectWorkspaceFileMap();
    return computeGitWorkspaceStatus(snap.files, currentMap);
  }, [collectWorkspaceFileMap]);

  const handlePushGitHubRepo = useCallback(
    async (
      message: string,
      branch?: string,
      selectedPaths?: readonly string[],
    ): Promise<{ ok: boolean; message: string; commitUrl?: string; branch?: string }> => {
      const token = loadStoredGitHubToken();
      if (!token) {
        return {
          ok: false,
          message:
            'Connect a GitHub Personal Access Token (Settings -> GitHub) before committing & pushing.',
        };
      }
      const snap = githubSnapshotRef.current;
      const targetRepo = snap?.repo || githubConnection.activeRepo?.repo;
      if (!targetRepo || !snap) {
        return {
          ok: false,
          message: 'Pull a repository into your workspace before committing & pushing.',
        };
      }
      const targetBranch = (branch || snap.branch || githubConnection.activeRepo?.branch || 'main').trim();
      const currentMap = collectWorkspaceFileMap();
      const selectedSet =
        selectedPaths && selectedPaths.length > 0 ? new Set(selectedPaths) : null;
      const filesToCommit: Record<string, string> = {};
      if (selectedSet) {
        const allPaths = new Set([
          ...Object.keys(snap.files),
          ...Object.keys(currentMap),
        ]);
        for (const p of allPaths) {
          if (selectedSet.has(p)) {
            if (p in currentMap) filesToCommit[p] = currentMap[p];
          } else if (p in snap.files) {
            filesToCommit[p] = snap.files[p];
          }
        }
      } else {
        Object.assign(filesToCommit, currentMap);
      }

      try {
        const res = await commitAndPushToGitHub({
          repo: targetRepo,
          branch: targetBranch,
          baseBranch: snap.branch,
          baseCommitSha: snap.baseCommitSha,
          baseFiles: snap.files,
          currentFiles: filesToCommit,
          message,
          token,
        });

        const nextBaseFiles: Record<string, string> = {};
        for (const [k, v] of Object.entries(filesToCommit)) {
          if (!k.startsWith('.scratch/') && k !== '.scratch') {
            nextBaseFiles[k] = v;
          }
        }
        githubSnapshotRef.current = {
          repo: res.repo,
          branch: res.branch,
          baseCommitSha: res.commitSha,
          baseTreeSha: snap.baseTreeSha,
          files: nextBaseFiles,
          pulledAt: new Date().toISOString(),
        };
        if (selectedSet) {
          setFileSnapshots((prev) => {
            const next = { ...prev };
            for (const p of selectedSet) delete next[p];
            return next;
          });
          setFiles((prev) =>
            prev.map((f) => (selectedSet.has(f.path) && f.modified ? { ...f, modified: false } : f))
          );
        }
        setGithubConnection((prev) => ({
          ...prev,
          activeRepo: {
            repo: res.repo,
            branch: res.branch,
            dir: '/workspace',
            lastSyncedAt: new Date().toISOString(),
          },
        }));

        return {
          ok: true,
          message: `${res.createdBranch ? 'Created branch & pushed' : 'Pushed'} commit ${res.commitSha.slice(0, 7)} to ${res.repo}@${res.branch} (${res.changedCount} change${res.changedCount === 1 ? '' : 's'}).`,
          commitUrl: res.commitUrl,
          branch: res.branch,
        };
      } catch (err) {
        return {
          ok: false,
          message: err instanceof Error ? err.message : 'GitHub commit/push failed.',
        };
      }
    },
    [collectWorkspaceFileMap, githubConnection.activeRepo?.branch, githubConnection.activeRepo?.repo],
  );

  const handleCreateGitHubPr = useCallback(
    async (opts: {
      title: string;
      body: string;
      head: string;
      base?: string;
      draft?: boolean;
      repo?: string;
    }): Promise<{
      ok: boolean;
      message: string;
      htmlUrl?: string;
      prNumber?: number;
      title?: string;
      head?: string;
      base?: string;
    }> => {
      const token = loadStoredGitHubToken();
      if (!token) {
        return {
          ok: false,
          message: 'Connect a GitHub Personal Access Token (Settings -> GitHub) to open a Pull Request.',
        };
      }
      const repo = (opts.repo || githubSnapshotRef.current?.repo || githubConnection.activeRepo?.repo || '').trim();
      if (!repo) {
        return { ok: false, message: 'No active GitHub repository selected.' };
      }
      try {
        const pr = await createGitHubPullRequest({
          repo,
          title: opts.title,
          body: opts.body,
          head: opts.head,
          base: opts.base,
          draft: opts.draft,
          token,
        });
        setActiveGitHubPr({
          number: pr.number,
          title: pr.title,
          state: pr.draft ? 'draft' : 'open',
          htmlUrl: pr.htmlUrl,
          head: pr.head,
          base: pr.base,
        });
        return {
          ok: true,
          message: `Opened PR #${pr.number} (${pr.head} -> ${pr.base}): ${pr.title}`,
          htmlUrl: pr.htmlUrl,
          prNumber: pr.number,
          title: pr.title,
          head: pr.head,
          base: pr.base,
        };
      } catch (err) {
        return {
          ok: false,
          message: err instanceof Error ? err.message : 'Failed to create Pull Request.',
        };
      }
    },
    [githubConnection.activeRepo?.repo],
  );

  const handleCreateGitHubBranch = useCallback(
    async (
      branch: string,
      fromBranch?: string,
      repoArg?: string
    ): Promise<{ ok: boolean; message: string; branch?: string }> => {
      const token = loadStoredGitHubToken();
      if (!token) {
        return {
          ok: false,
          message: 'Connect a GitHub token (Settings -> GitHub) before creating a branch.',
        };
      }
      const repo = (repoArg || githubSnapshotRef.current?.repo || githubConnection.activeRepo?.repo || '').trim();
      if (!repo) {
        return { ok: false, message: 'No active GitHub repository selected.' };
      }
      try {
        const res = await createGitHubBranch({
          repo,
          branch,
          fromBranch: fromBranch || githubConnection.activeRepo?.branch,
          token,
        });
        setGithubConnection((prev) =>
          prev.activeRepo
            ? { ...prev, activeRepo: { ...prev.activeRepo, branch: res.branch } }
            : prev
        );
        if (githubSnapshotRef.current) {
          githubSnapshotRef.current = { ...githubSnapshotRef.current, branch: res.branch };
        }
        return {
          ok: true,
          message: `Created & switched to branch ${res.branch} (${res.commitSha.slice(0, 7)}).`,
          branch: res.branch,
        };
      } catch (err) {
        return {
          ok: false,
          message: err instanceof Error ? err.message : 'Failed to create branch.',
        };
      }
    },
    [githubConnection.activeRepo?.branch, githubConnection.activeRepo?.repo]
  );

  const handleMergeGitHubPr = useCallback(
    async (opts: {
      pullNumber: number;
      mergeMethod?: 'squash' | 'merge' | 'rebase';
      commitTitle?: string;
      repo?: string;
    }): Promise<{ ok: boolean; message: string; sha?: string }> => {
      const token = loadStoredGitHubToken();
      if (!token) {
        return {
          ok: false,
          message: 'Connect a GitHub token (Settings -> GitHub) before merging a Pull Request.',
        };
      }
      const repo = (opts.repo || githubSnapshotRef.current?.repo || githubConnection.activeRepo?.repo || '').trim();
      if (!repo) {
        return { ok: false, message: 'No active GitHub repository selected.' };
      }
      try {
        const res = await mergeGitHubPullRequest({
          repo,
          pullNumber: opts.pullNumber,
          mergeMethod: opts.mergeMethod ?? 'squash',
          commitTitle: opts.commitTitle,
          token,
        });
        if (res.merged) {
          setActiveGitHubPr((prev) =>
            prev && prev.number === opts.pullNumber
              ? { ...prev, state: 'merged', sha: res.sha }
              : {
                  number: opts.pullNumber,
                  title: opts.commitTitle || `PR #${opts.pullNumber}`,
                  state: 'merged',
                  head: githubConnection.activeRepo?.branch || 'head',
                  base: 'main',
                  sha: res.sha,
                }
          );
        }
        return {
          ok: res.merged,
          message: res.merged
            ? `Merged PR #${opts.pullNumber} (${opts.mergeMethod ?? 'squash'}) · ${res.sha.slice(0, 7)}`
            : res.message,
          sha: res.sha,
        };
      } catch (err) {
        return {
          ok: false,
          message: err instanceof Error ? err.message : `Failed to merge PR #${opts.pullNumber}.`,
        };
      }
    },
    [githubConnection.activeRepo?.repo]
  );

  const applyLocalFolderSession = useCallback((session: LocalFolderSession) => {
    localFolderHandleRef.current = session.rootHandle;
    if (session.mode === 'direct-disk' && session.rootHandle) {
      setRememberedFolder({ name: session.name, handle: session.rootHandle });
      void saveRememberedFolderHandle(session.rootHandle);
    }
    setLocalFolderName(session.name);
    setLocalFolderMode(session.mode);
    if (session.files.length === 0) {
      setLocalImportNotice(
        `No readable text/code/PDF files found in "${session.name}" (${session.skippedCount} skipped).`
      );
      return;
    }
    const wsFiles: WorkspaceFile[] = session.files.map((f) => ({
      path: f.path,
      language: f.language,
      content: f.content,
      modified: false,
    }));
    setFiles(wsFiles);
    filesRef.current = wsFiles;
    setActiveFilePath(wsFiles[0].path);
    setOpenPaths(wsFiles.slice(0, 3).map((f) => f.path));
    GLOBAL_UOR_RUNTIME.indexWorkspace(wsFiles);
    setCliffordVersion((v) => v + 1);
    setLocalImportNotice(
      `Mounted "${session.name}" (${wsFiles.length} ${wsFiles.length === 1 ? 'file' : 'files'} synced to workspace & Linux${
        session.mode === 'direct-disk' ? ' · live PC disk sync' : ''
      }).`
    );
    // Mirror readable files into the client-side IndexedDB VFS so Wasm shell & AI tools see them immediately
    GLOBAL_BROWSER_FS.replaceWorkspaceFiles(wsFiles);
  }, []);

  const handleOpenLocalFolder = useCallback(() => {
    // Inside cross-origin iframes (like AI Studio preview) or Firefox/Safari, `showDirectoryPicker`
    // throws SecurityError; trigger the native `<input webkitdirectory>` synchronously to preserve user activation.
    if (!canUseDirectDiskPicker()) {
      const input = folderInputRef.current;
      if (input) {
        input.value = '';
        input.click();
      }
      return;
    }
    void pickLocalPcFolderDirect()
      .then((session) => applyLocalFolderSession(session))
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        const input = folderInputRef.current;
        if (input) {
          input.value = '';
          input.click();
        } else {
          setLocalImportNotice(
            err instanceof Error ? err.message : 'Could not open local folder picker.'
          );
        }
      });
  }, [applyLocalFolderSession]);

  const handleLocalFolderInputChange = useCallback(
    async (e: React.ChangeEvent<HTMLInputElement>) => {
      const list = e.target.files;
      if (!list || list.length === 0) return;
      try {
        const session = await ingestFolderFileList(list);
        applyLocalFolderSession(session);
      } catch (err) {
        setLocalImportNotice(
          err instanceof Error ? err.message : 'Failed to import local folder.'
        );
      } finally {
        e.target.value = '';
      }
    },
    [applyLocalFolderSession]
  );

  const handleIngestUploadedFiles = useCallback(
    async (fileList: FileList | readonly File[], autoAttachToChat: boolean) => {
      try {
        const allFiles = Array.from(fileList);
        const checkpointFiles: File[] = [];
        const workspaceFiles: File[] = [];
        for (const f of allFiles) {
          const lower = f.name.toLowerCase();
          if (lower.endsWith('.uor-lut') || lower.endsWith('.uor-r4')) {
            checkpointFiles.push(f);
          } else {
            workspaceFiles.push(f);
          }
        }
        for (const ckpt of checkpointFiles) {
          await handleLoadCheckpointFile(ckpt, autoAttachToChat);
        }
        if (workspaceFiles.length === 0) return;

        const existingPaths = filesRef.current.map((f) => f.path);
        const result = await ingestUploadedFiles(workspaceFiles, existingPaths);
        if (result.files.length > 0) {
          const added: WorkspaceFile[] = result.files.map((f) => ({
            path: f.path,
            language: f.language,
            content: f.content,
            modified: false,
          }));
          const merged = [...filesRef.current, ...added];
          setFiles(merged);
          filesRef.current = merged;
          setActiveFilePath(added[0].path);
          setOpenPaths((prev) => {
            const next = [...prev];
            for (const f of added.slice(0, 3)) {
              if (!next.includes(f.path)) next.push(f.path);
            }
            return next;
          });
          GLOBAL_UOR_RUNTIME.indexWorkspace(merged);
          setCliffordVersion((v) => v + 1);

          if (autoAttachToChat) {
            setAttachedPaths((prev) => {
              const next = [...prev];
              for (const f of added) {
                if (!next.includes(f.path)) next.push(f.path);
              }
              return next;
            });
          }

          for (const f of added) {
            GLOBAL_BROWSER_FS.writeTextFile(f.path, f.content, WORKSPACE_MOUNT);
          }

          const warnSuffix =
            result.warnings.length > 0 ? ` (${result.warnings[0]})` : '';
          const msg = `Ingested ${added.length} ${added.length === 1 ? 'file' : 'files'}${
            autoAttachToChat ? ' and attached to chat' : ' into workspace'
          }${warnSuffix}`;
          setLocalImportNotice(msg);
          pushToast(msg, 'success');
        } else if (result.warnings.length > 0) {
          setLocalImportNotice(result.warnings[0]);
          pushToast(result.warnings[0], 'warning');
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Failed to ingest uploaded files.';
        setLocalImportNotice(msg);
        pushToast(msg, 'error');
      }
    },
    [handleLoadCheckpointFile, pushToast]
  );

  const handleTriggerUploadFiles = useCallback((autoAttachToChat: boolean) => {
    uploadAutoAttachRef.current = autoAttachToChat;
    const input = fileUploadInputRef.current;
    if (input) {
      input.value = '';
      input.click();
    }
  }, []);

  const handleDownloadActiveFile = useCallback(() => {
    const active = filesRef.current.find((f) => f.path === activeFilePath) ?? filesRef.current[0];
    if (!active) return;
    downloadWorkspaceFileToPc(active.path, active.content);
  }, [activeFilePath]);

  const handleRefreshLocalFolder = useCallback(async () => {
    const handle = localFolderHandleRef.current;
    if (!handle) return;
    try {
      const next = await readLocalPcFolderFiles(handle);
      const wsFiles: WorkspaceFile[] = next.map((f) => ({
        path: f.path,
        language: f.language,
        content: f.content,
        modified: false,
      }));
      if (wsFiles.length > 0) {
        setFiles(wsFiles);
        filesRef.current = wsFiles;
        GLOBAL_UOR_RUNTIME.indexWorkspace(wsFiles);
        setCliffordVersion((v) => v + 1);
      }
    } catch {
      // Ignore refresh error
    }
  }, []);

  const handleDetachLocalFolder = useCallback(() => {
    localFolderHandleRef.current = null;
    setLocalFolderName(null);
    setLocalFolderMode(null);
    setLocalImportNotice(null);
    setRememberedFolder(null);
    void clearRememberedFolderHandle();
  }, []);

  const handleReconnectRememberedFolder = useCallback(async () => {
    if (!rememberedFolder) return;
    try {
      const session = await reconnectRememberedFolderHandle(rememberedFolder.handle);
      applyLocalFolderSession(session);
      pushToast(`Reconnected ${session.name}`, 'success', `${session.files.length} files synced`);
    } catch (err) {
      pushToast(
        'Could not reconnect folder',
        'error',
        err instanceof Error ? err.message : 'Folder permission declined.'
      );
    }
  }, [rememberedFolder, applyLocalFolderSession, pushToast]);

  const handleSelectFile = useCallback(
    (path: string, preserveSplit = false) => {
      setActiveFilePath(path);
      setOpenPaths((prev) => (prev.includes(path) ? prev : [...prev, path]));
      if (!preserveSplit && (!splitWorkspace || (centerView !== 'agent' && centerView !== 'files'))) {
        setCenterView('files');
      }
      setMobilePane('main');
    },
    [splitWorkspace, centerView]
  );

  const handleSelectFileAtLine = useCallback(
    (
      path: string,
      line?: number,
      openDiff?: boolean,
      preserveSplit = false,
      endLine?: number
    ) => {
      handleSelectFile(path, preserveSplit);
      if (line && line > 0) {
        setJumpToLine({
          path,
          line,
          endLine: endLine && endLine >= line ? endLine : undefined,
          nonce: Date.now() + Math.random(),
        });
      }
      if (openDiff) {
        setOpenDiffSignal({ path, nonce: Date.now() + Math.random() });
      }
    },
    [handleSelectFile]
  );
  handleSelectFileAtLineRef.current = handleSelectFileAtLine;

  const handleCloseTab = useCallback(
    (path: string) => {
      setOpenPaths((prev) => {
        const next = prev.filter((p) => p !== path);
        if (activeFilePath === path) {
          setActiveFilePath(next[next.length - 1] ?? '');
        }
        return next;
      });
    },
    [activeFilePath]
  );

  const handleCreateFile = useCallback(
    (path: string) => {
      if (files.some((f) => f.path === path)) {
        handleSelectFile(path);
        return;
      }
      const language: WorkspaceFile['language'] = path.endsWith('.rs')
        ? 'rust'
        : path.endsWith('.md')
          ? 'markdown'
          : path.endsWith('.json')
            ? 'json'
            : 'typescript';
      const content = path.endsWith('.py')
        ? `# Created in UOR-R4 (${manifold.uorAddress})\n\nprint("Hello from Python 3.12")\n`
        : path.endsWith('.md')
          ? `# ${path.split('/').pop()}\n\nCreated in UOR-R4 Studio.\n`
          : `/**\n * Created in UOR-R4 (${manifold.uorAddress})\n */\n\nexport function step(input: Int32Array): Int32Array {\n  return input;\n}\n`;
      const created: WorkspaceFile = { path, language, modified: true, content };
      const updated = [...files, created];
      setFiles(updated);
      syncFileToLinuxWorkspace(path, content);
      GLOBAL_UOR_RUNTIME.indexWorkspace(updated);
      setCliffordVersion((v) => v + 1);
      handleSelectFile(path);
    },
    [files, handleSelectFile, manifold.uorAddress, syncFileToLinuxWorkspace]
  );

  const handleDeleteWorkspaceFile = useCallback(
    (path: string) => {
      if (filesRef.current.length <= 1) return;
      const updated = filesRef.current.filter((f) => f.path !== path);
      setFiles(updated);
      filesRef.current = updated;
      setOpenPaths((prev) => {
        const next = prev.filter((p) => p !== path);
        return next.length > 0 ? next : updated.slice(0, 1).map((f) => f.path);
      });
      setAttachedPaths((prev) => prev.filter((p) => p !== path));
      setFileSnapshots((prev) => {
        if (!(path in prev)) return prev;
        const next = { ...prev };
        delete next[path];
        return next;
      });
      if (activeFilePath === path) {
        setActiveFilePath(updated[0]?.path ?? '');
      }
      GLOBAL_BROWSER_FS.remove(path, { force: true, cwd: WORKSPACE_MOUNT });
      if (localFolderHandleRef.current) {
        deleteLocalPcFile(localFolderHandleRef.current, path).catch(() => {});
      }
      GLOBAL_UOR_RUNTIME.indexWorkspace(updated);
      setCliffordVersion((v) => v + 1);
      pushToast(`Deleted ${path}`, 'info');
    },
    [activeFilePath, pushToast]
  );

  const handleRenameWorkspaceFile = useCallback(
    (oldPath: string, newPath: string) => {
      const cleanNew = newPath.trim().replace(/^\/+/, '');
      if (!cleanNew || cleanNew === oldPath) return;
      if (filesRef.current.some((f) => f.path === cleanNew)) {
        pushToast(`Cannot rename: ${cleanNew} already exists`, 'warning');
        return;
      }
      const existing = filesRef.current.find((f) => f.path === oldPath);
      if (!existing) return;
      const language: WorkspaceFile['language'] = cleanNew.endsWith('.rs')
        ? 'rust'
        : cleanNew.endsWith('.md')
          ? 'markdown'
          : cleanNew.endsWith('.json')
            ? 'json'
            : 'typescript';
      const updated = filesRef.current.map((f) =>
        f.path === oldPath ? { ...f, path: cleanNew, language, modified: true } : f
      );
      setFiles(updated);
      filesRef.current = updated;
      setOpenPaths((prev) => prev.map((p) => (p === oldPath ? cleanNew : p)));
      setAttachedPaths((prev) => prev.map((p) => (p === oldPath ? cleanNew : p)));
      setFileSnapshots((prev) => {
        if (!(oldPath in prev)) return prev;
        const next = { ...prev };
        next[cleanNew] = prev[oldPath];
        delete next[oldPath];
        return next;
      });
      if (activeFilePath === oldPath) setActiveFilePath(cleanNew);
      GLOBAL_BROWSER_FS.writeTextFile(cleanNew, existing.content, WORKSPACE_MOUNT, true);
      GLOBAL_BROWSER_FS.remove(oldPath, { force: true, cwd: WORKSPACE_MOUNT });
      if (localFolderHandleRef.current) {
        writeLocalPcFile(localFolderHandleRef.current, cleanNew, existing.content).catch(() => {});
        deleteLocalPcFile(localFolderHandleRef.current, oldPath).catch(() => {});
      }
      GLOBAL_UOR_RUNTIME.indexWorkspace(updated);
      setCliffordVersion((v) => v + 1);
      pushToast(`Renamed ${oldPath} → ${cleanNew}`, 'success');
    },
    [activeFilePath, pushToast]
  );

  const refreshWorkspaceFiles = useCallback(async (): Promise<WorkspaceFile[] | null> => {
    if (localFolderHandleRef.current) return null;
    try {
      await GLOBAL_BROWSER_FS.hydrateFromIndexedDb();
      const vfsFiles = GLOBAL_BROWSER_FS.listWorkspaceFiles();
      if (vfsFiles.length > 0) {
        setFiles(vfsFiles);
        filesRef.current = vfsFiles;
        GLOBAL_UOR_RUNTIME.indexWorkspace(vfsFiles);
        setCliffordVersion((v) => v + 1);
        return vfsFiles;
      }
    } catch {
      // Ignore VFS error
    }
    return null;
  }, []);

  const handleChangeFileContent = useCallback(
    (
      path: string,
      newContent: string,
      opts?: { forceSnapshot?: boolean; skipSnapshot?: boolean }
    ) => {
      const currentExisting = filesRef.current.find((f) => f.path === path);
      if (currentExisting && currentExisting.content !== newContent && !opts?.skipSnapshot) {
        const priorContent = currentExisting.content;
        setFileSnapshots((snaps) => {
          const stack = snaps[path] ?? [];
          if (!opts?.forceSnapshot && stack.length > 0) {
            return snaps;
          }
          if (stack[stack.length - 1] === priorContent) {
            return snaps;
          }
          return {
            ...snaps,
            [path]: [...stack.slice(-11), priorContent],
          };
        });
      }
      setFiles((prev) => {
        const existing = prev.find((f) => f.path === path);
        const next = existing
          ? prev.map((f) => (f.path === path ? { ...f, content: newContent, modified: true } : f))
          : [
              ...prev,
              {
                path,
                language: inferWorkspaceLanguage(path),
                content: newContent,
                modified: true,
              } as WorkspaceFile,
            ];
        filesRef.current = next;
        GLOBAL_UOR_RUNTIME.indexWorkspace(next);
        return next;
      });
      syncFileToLinuxWorkspace(path, newContent);
      setCliffordVersion((v) => v + 1);
    },
    [syncFileToLinuxWorkspace]
  );

  const handleUndoFileEdit = useCallback(
    (path: string) => {
      const stack = fileSnapshots[path];
      if (!stack || stack.length === 0) return;
      const restored = stack[stack.length - 1];
      const remainingCount = stack.length - 1;
      setFileSnapshots((prev) => {
        const current = prev[path] ?? [];
        const remaining = current.slice(0, -1);
        if (remaining.length === 0) {
          const next = { ...prev };
          delete next[path];
          return next;
        }
        return { ...prev, [path]: remaining };
      });
      setFiles((prev) => {
        const next = prev.map((f) =>
          f.path === path ? { ...f, content: restored, modified: remainingCount > 0 } : f
        );
        filesRef.current = next;
        GLOBAL_UOR_RUNTIME.indexWorkspace(next);
        return next;
      });
      syncFileToLinuxWorkspace(path, restored);
      setCliffordVersion((v) => v + 1);
    },
    [fileSnapshots, syncFileToLinuxWorkspace]
  );

  const handleAcceptAllModifiedFiles = useCallback(() => {
    setFileSnapshots({});
    setFiles((prev) => prev.map((f) => (f.modified ? { ...f, modified: false } : f)));
  }, []);

  const handleRevertAllModifiedFiles = useCallback(() => {
    const snaps = fileSnapshots;
    const restoredMap = new Map<string, string>();
    for (const [p, stack] of Object.entries(snaps)) {
      if (stack && stack.length > 0) {
        restoredMap.set(p, stack[0]);
      }
    }
    setFileSnapshots({});
    setFiles((prev) => {
      const next = prev.map((f) => {
        const orig = restoredMap.get(f.path);
        return orig !== undefined
          ? { ...f, content: orig, modified: false }
          : f.modified
            ? { ...f, modified: false }
            : f;
      });
      GLOBAL_UOR_RUNTIME.indexWorkspace(next);
      return next;
    });
    for (const [p, content] of restoredMap.entries()) {
      syncFileToLinuxWorkspace(p, content);
    }
    setCliffordVersion((v) => v + 1);
  }, [fileSnapshots, syncFileToLinuxWorkspace]);

  const handleAcceptHunk = useCallback((path: string, hunkId: string) => {
    const file = filesRef.current.find((f) => f.path === path);
    const baseline = fileSnapshots[path]?.at(-1);
    if (!file || baseline === undefined) return;
    const nextBaseline = acceptSingleHunkIntoBaseline(baseline, file.content, hunkId);
    if (nextBaseline === file.content) {
      setFileSnapshots((prev) => {
        const next = { ...prev };
        delete next[path];
        return next;
      });
      setFiles((prev) => prev.map((f) => (f.path === path ? { ...f, modified: false } : f)));
    } else {
      setFileSnapshots((prev) => {
        const stack = prev[path] ?? [];
        if (stack.length === 0) return prev;
        return { ...prev, [path]: [...stack.slice(0, -1), nextBaseline] };
      });
    }
  }, [fileSnapshots]);

  const handleRejectHunk = useCallback(
    (path: string, hunkId: string) => {
      const file = filesRef.current.find((f) => f.path === path);
      const baseline = fileSnapshots[path]?.at(-1);
      if (!file || baseline === undefined) return;
      const nextContent = rejectSingleHunk(baseline, file.content, hunkId);
      handleChangeFileContent(path, nextContent, { skipSnapshot: true });
      if (nextContent === baseline) {
        setFileSnapshots((prev) => {
          const next = { ...prev };
          delete next[path];
          return next;
        });
        setFiles((prev) => prev.map((f) => (f.path === path ? { ...f, modified: false } : f)));
      }
    },
    [fileSnapshots, handleChangeFileContent]
  );

  const handleAcceptAllDiff = useCallback((path: string) => {
    setFileSnapshots((prev) => {
      const next = { ...prev };
      delete next[path];
      return next;
    });
    setFiles((prev) => prev.map((f) => (f.path === path ? { ...f, modified: false } : f)));
  }, []);

  const handleRewindToCheckpoint = useCallback(
    (checkpoint: TurnCheckpoint) => {
      if (isGenerating) return;
      const restoredFiles = checkpoint.filesSnapshot.map((f) => ({ ...f, modified: false }));
      const restoredPaths = new Set(restoredFiles.map((f) => f.path));
      const currentByPath = new Map(filesRef.current.map((f) => [f.path, f.content]));
      let changedCount = 0;
      setFiles(restoredFiles);
      filesRef.current = restoredFiles;
      GLOBAL_UOR_RUNTIME.indexWorkspace(restoredFiles);
      for (const rf of restoredFiles) {
        if (currentByPath.get(rf.path) !== rf.content) {
          syncFileToLinuxWorkspace(rf.path, rf.content);
          changedCount++;
        }
      }
      for (const [curPath] of currentByPath) {
        if (!restoredPaths.has(curPath)) {
          GLOBAL_BROWSER_FS.remove(curPath, {
            recursive: false,
            force: true,
            cwd: WORKSPACE_MOUNT,
          });
          changedCount++;
        }
      }
      setFileSnapshots({});
      setMessages((prev) => {
        const kept = prev.slice(0, checkpoint.messageCountBefore);
        const keptIds = new Set(kept.map((m) => m.id));
        setCheckpointsByMessageId((cur) => {
          const next: Record<string, TurnCheckpoint> = {};
          for (const [k, v] of Object.entries(cur)) {
            if (keptIds.has(k)) next[k] = v;
          }
          return next;
        });
        return kept;
      });
      setCliffordVersion((v) => v + 1);
      setPulseCounter((c) => c + 1);
      GLOBAL_CONVERTED_MODEL_CLIENT.resetConversation().catch(() => {});
      pushToast(
        'Rewound workspace & thread',
        'info',
        `Restored ${restoredFiles.length} workspace files (${changedCount} change${changedCount === 1 ? '' : 's'} reverted) to before "${checkpoint.promptPreview.slice(0, 42)}"`
      );
    },
    [isGenerating, pushToast, syncFileToLinuxWorkspace]
  );

  const handleToggleAttachFile = useCallback((path: string) => {
    setAttachedPaths((prev) =>
      prev.includes(path) ? prev.filter((p) => p !== path) : [...prev, path]
    );
  }, []);

  const handleToggle4DFiber = useCallback(
    (nextVal?: boolean) => {
      const resolved =
        typeof nextVal === 'boolean' ? nextVal : !GLOBAL_UOR_RUNTIME.preserve4DRadialFiber;
      GLOBAL_UOR_RUNTIME.preserve4DRadialFiber = resolved;
      setPreserve4DFiber(resolved);
      const step = GLOBAL_UOR_RUNTIME.runD11ForwardPass(
        resolved ? 'Enable 4D Kept-Fibre Hopf stacking' : 'Enable 2D Ablated control'
      );
      setManifold(step.manifold);
      syncMergedTraces();
      setPulseCounter((c) => c + 1);
    },
    [syncMergedTraces]
  );

  const handleResetManifold = useCallback(() => {
    GLOBAL_UOR_RUNTIME.hopfStack.reset();
    GLOBAL_UOR_RUNTIME.holonomy.reset();
    const report = GLOBAL_UOR_RUNTIME.runD11ForwardPass('Reset 4D Hopf trail');
    setManifold(report.manifold);
    setNativeHeadTelemetry(null);
    setFocusedTokenIndex(null);
    syncMergedTraces();
    setPulseCounter((c) => c + 1);
  }, [syncMergedTraces]);

  const handleRunBenchmark = useCallback((tokenCount: number) => {
    const bench = GLOBAL_UOR_RUNTIME.runThroughputBenchmark(tokenCount);
    setBenchmarkResult(bench);
    setManifold({ ...GLOBAL_UOR_RUNTIME.getLatestManifold(), tokensPerSec: bench.tokensPerSec });
    setPulseCounter((c) => c + 1);
  }, []);

  // Model conversion / upload / cache handlers
  const handleConvertPreset = useCallback(async (repoId: string, numPlanes: TernaryPlaneMode) => {
    setConvertError(null);
    setIsConvertingModel(true);
    setConvertProgress({
      phase: 'downloading',
      message: `Starting conversion of ${repoId.split('/').pop()}…`,
      percent: 2,
    });
    try {
      await GLOBAL_CONVERTED_MODEL_CLIENT.convertAndLoadHfModel(repoId, numPlanes);
      setHarnessTarget({ kind: 'converted-local' });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (!msg.toLowerCase().includes('abort')) {
        setConvertError(msg);
      }
    } finally {
      setIsConvertingModel(false);
    }
  }, []);

  const handleAbortConvert = useCallback(() => {
    GLOBAL_CONVERTED_MODEL_CLIENT.abort();
    setIsConvertingModel(false);
    setConvertProgress(null);
  }, []);

  const handleExportConvertedBinary = useCallback(async () => {
    setConvertError(null);
    try {
      const { filename, blob } = await GLOBAL_CONVERTED_MODEL_CLIENT.exportBinary();
      // Defense-in-depth header verification on the main thread before saving to disk
      const headerSlice = new Uint8Array(await blob.slice(0, 16).arrayBuffer());
      validateUor4HeaderBytes(headerSlice);

      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      a.style.display = 'none';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      // Defer revoking the object URL so the browser download manager can stream 1–3 GB files safely
      window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
    } catch (err) {
      setConvertError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleImportConvertedBinary = useCallback(async (file: File) => {
    setConvertError(null);
    setIsConvertingModel(true);
    setConvertProgress({
      phase: 'caching',
      message: `Opening ${file.name} (${(file.size / 1048576).toFixed(0)} MB) with streaming File.slice()…`,
      percent: 1,
    });
    try {
      await GLOBAL_CONVERTED_MODEL_CLIENT.importLocalFile(file);
      setHarnessTarget({ kind: 'converted-local' });
    } catch (err) {
      setConvertError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsConvertingModel(false);
    }
  }, []);

  const handleImportConvertedUrl = useCallback(
    async (url: string, options?: { draftUrl?: string; draftFilename?: string }) => {
      setConvertError(null);
      setIsConvertingModel(true);
      setConvertProgress({
        phase: 'downloading',
        message: 'Connecting to Hugging Face CDN for pre-converted .uor-r4.bin…',
        percent: 1,
      });
      try {
        await GLOBAL_CONVERTED_MODEL_CLIENT.importFromUrl(url);
        if (options?.draftUrl) {
          setConvertProgress({
            phase: 'caching',
            message: `Loading companion D11 speculative draft (${options.draftFilename ?? 'd11-draft.json'})…`,
            percent: 96,
          });
          try {
            await GLOBAL_CONVERTED_MODEL_CLIENT.loadDistilledDraftFromUrl(
              options.draftUrl,
              options.draftFilename
            );
          } catch {
            // Non-fatal: model is loaded and fully functional even without the optional D11 draft table
          }
        }
        setHarnessTarget({ kind: 'converted-local' });
        pushToast('Model ready in browser', 'success', 'Loaded into WebGPU/WASM runtime');
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (!/abort/i.test(msg)) {
          setConvertError(msg);
        }
      } finally {
        setIsConvertingModel(false);
      }
    },
    []
  );

  // Handle GitHub OAuth / OIDC PKCE redirect callback (?code=...&state=...).
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const url = new URL(window.location.href);
    const code = url.searchParams.get('code');
    const state = url.searchParams.get('state');
    if (!code || !state) return;

    let rawPending: string | null = null;
    try {
      rawPending = window.sessionStorage.getItem(GITHUB_OAUTH_PKCE_STATE_KEY);
    } catch {
      rawPending = null;
    }
    if (!rawPending) return;

    let pending: {
      state?: string;
      codeVerifier?: string;
      clientId?: string;
      exchangeUrl?: string;
      redirectUri?: string;
    } | null = null;
    try {
      pending = JSON.parse(rawPending) as {
        state?: string;
        codeVerifier?: string;
        clientId?: string;
        exchangeUrl?: string;
        redirectUri?: string;
      };
    } catch {
      pending = null;
    }
    if (
      !pending ||
      pending.state !== state ||
      !pending.codeVerifier ||
      !pending.clientId ||
      !pending.exchangeUrl ||
      !pending.redirectUri
    ) {
      return;
    }

    try {
      window.sessionStorage.removeItem(GITHUB_OAUTH_PKCE_STATE_KEY);
    } catch {
      // ignore storage errors
    }

    const cleanSearchParams = new URLSearchParams(url.search);
    cleanSearchParams.delete('code');
    cleanSearchParams.delete('state');
    const nextSearch = cleanSearchParams.toString();
    const cleanUrl = `${url.pathname}${nextSearch ? `?${nextSearch}` : ''}${url.hash}`;
    window.history.replaceState({}, '', cleanUrl);

    void exchangeGitHubOAuthCode({
      exchangeUrl: pending.exchangeUrl,
      code,
      codeVerifier: pending.codeVerifier,
      clientId: pending.clientId,
      redirectUri: pending.redirectUri,
    })
      .then(async (exchanged) => {
        const res = await handleGitHubTokenConnect(exchanged.accessToken, true);
        if (res.ok) {
          pushToast('Signed in with GitHub', 'success', res.message);
        } else {
          pushToast('GitHub sign-in failed', 'error', res.message);
        }
      })
      .catch((err) => {
        pushToast(
          'GitHub OAuth exchange failed',
          'error',
          err instanceof Error ? err.message : String(err)
        );
      });
  }, [handleGitHubTokenConnect, pushToast]);

  // Global drag-and-drop overlay for .uor-lut / .uor-r4 / .bin model checkpoints anywhere in Studio.
  useEffect(() => {
    if (typeof window === 'undefined') return;
    let dragDepth = 0;

    const isFileDrag = (e: DragEvent): boolean =>
      Boolean(e.dataTransfer?.types && Array.from(e.dataTransfer.types).includes('Files'));

    const hasSupportedCheckpointFile = (files: FileList | null | undefined): File | null => {
      if (!files || files.length === 0) return null;
      for (const file of Array.from(files)) {
        const lower = file.name.toLowerCase();
        if (lower.endsWith('.uor-lut') || lower.endsWith('.uor-r4') || lower.endsWith('.bin')) {
          return file;
        }
      }
      return null;
    };

    const onDragEnter = (e: DragEvent) => {
      if (!isFileDrag(e)) return;
      dragDepth += 1;
      setCheckpointDragOver(true);
    };

    const onDragOver = (e: DragEvent) => {
      if (!isFileDrag(e)) return;
      e.preventDefault();
      if (e.dataTransfer) {
        e.dataTransfer.dropEffect = 'copy';
      }
    };

    const onDragLeave = (e: DragEvent) => {
      if (!isFileDrag(e) && dragDepth === 0) return;
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) {
        setCheckpointDragOver(false);
      }
    };

    const onDragEndOrReset = () => {
      dragDepth = 0;
      setCheckpointDragOver(false);
    };

    const onDrop = (e: DragEvent) => {
      dragDepth = 0;
      setCheckpointDragOver(false);
      if (!isFileDrag(e)) return;
      const checkpointFile = hasSupportedCheckpointFile(e.dataTransfer?.files);
      if (!checkpointFile) return;
      e.preventDefault();
      e.stopPropagation();
      const lower = checkpointFile.name.toLowerCase();
      if (lower.endsWith('.uor-lut')) {
        void handleLoadCheckpointFile(checkpointFile, true);
      } else {
        void handleImportConvertedBinary(checkpointFile);
      }
    };

    window.addEventListener('dragenter', onDragEnter);
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('dragend', onDragEndOrReset);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragenter', onDragEnter);
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('dragend', onDragEndOrReset);
      window.removeEventListener('drop', onDrop);
    };
  }, [handleImportConvertedBinary, handleLoadCheckpointFile]);

  const handleImportDistilledDraftFile = useCallback(async (file: File) => {
    setConvertError(null);
    try {
      await GLOBAL_CONVERTED_MODEL_CLIENT.loadDistilledDraftFile(file);
    } catch (err) {
      setConvertError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleClearDistilledDraft = useCallback(async () => {
    setConvertError(null);
    try {
      await GLOBAL_CONVERTED_MODEL_CLIENT.clearDistilledDraft();
    } catch (err) {
      setConvertError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleClearConvertedCache = useCallback(async () => {
    await GLOBAL_CONVERTED_MODEL_CLIENT.clearOfflineCache();
    setHarnessTarget((prev) => (prev.kind === 'converted-local' ? { kind: 'hopf-local' } : prev));
    setConvertProgress(null);
  }, []);

  const handleResolveApproval = useCallback((decision: ToolApprovalDecision) => {
    const resolver = approvalResolverRef.current;
    approvalResolverRef.current = null;
    setPendingApproval(null);
    if (resolver) resolver(decision);
  }, []);

  const requestToolApprovalIfNeeded = useCallback(
    async (call: AgentToolCall, skipApproval = false): Promise<boolean> => {
      if (skipApproval || toolPolicy !== 'review') return true;
      if (sessionApprovedToolsRef.current.has(call.name)) return true;
      const isMcp = call.name.startsWith('mcp__');
      const def = isMcp ? undefined : TOOL_BY_NAME[call.name as AgentToolName];
      if (!isMcp && !def?.requiresReviewInSafeMode) return true;
      const summary =
        isMcp
          ? `Run MCP tool ${call.name}`
          : call.name === 'linux_exec'
          ? String(call.arguments.command ?? '')
          : call.name === 'workspace_delete'
            ? `Delete ${String(call.arguments.path ?? '')}`
            : call.name === 'workspace_replace'
              ? `Edit ${String(call.arguments.path ?? '')}`
              : call.name === 'workspace_write'
                ? `Write ${String(call.arguments.path ?? '')}`
                : call.name === 'github_clone'
                  ? `Clone ${String(call.arguments.repo ?? '')}`
                  : call.name === 'github_push'
                    ? `Commit & push "${String(call.arguments.message ?? '').slice(0, 60)}"`
                    : call.name === 'github_merge_pr'
                      ? `Merge PR #${String(call.arguments.pull_number ?? '')} (${String(call.arguments.merge_method ?? 'squash')})`
                      : def?.label ?? call.name;
      const argsPreview = (() => {
        if (call.name === 'workspace_replace') {
          const oldT = String(call.arguments.target ?? call.arguments.old_text ?? '');
          const newT = String(call.arguments.replacement ?? call.arguments.new_text ?? '');
          return `--- target\n${oldT.slice(0, 360)}\n+++ replacement\n${newT.slice(0, 360)}`;
        }
        if (call.name === 'workspace_write') {
          return String(call.arguments.content ?? '').slice(0, 600);
        }
        try {
          return JSON.stringify(call.arguments, null, 2).slice(0, 600);
        } catch {
          return '';
        }
      })();
      const decision = await new Promise<ToolApprovalDecision>((resolve) => {
        approvalResolverRef.current = resolve;
        setPendingApproval({
          id: `appr-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          name: call.name,
          summary: summary || def?.label || call.name,
          args: call.arguments,
          argsPreview: argsPreview || undefined,
        });
      });
      if (decision === 'allow-session') {
        sessionApprovedToolsRef.current.add(call.name);
        return true;
      }
      return decision === 'allow';
    },
    [toolPolicy]
  );

  const upsertArtifact = useCallback(
    (name: string, title: string, content: string): AgentArtifact => {
      const cleanName = name.trim().replace(/^\/+/, '') || 'artifact.md';
      const now = nowTimeLabel();
      let createdOrUpdated: AgentArtifact = {
        id: `art-${cleanName.toLowerCase().replace(/[^a-z0-9._-]+/g, '-')}`,
        name: cleanName,
        title: title.trim() || cleanName,
        content,
        updatedAt: now,
      };
      setArtifacts((prev) => {
        const existing = prev.find((a) => a.name.toLowerCase() === cleanName.toLowerCase());
        if (existing) {
          createdOrUpdated = {
            ...existing,
            title: title.trim() || existing.title,
            content,
            updatedAt: now,
          };
          return [createdOrUpdated, ...prev.filter((a) => a.id !== existing.id)];
        }
        return [createdOrUpdated, ...prev].slice(0, 20);
      });
      return createdOrUpdated;
    },
    []
  );

  const handleOpenArtifactByName = useCallback(
    (name: string) => {
      const target = artifacts.find((a) => a.name.toLowerCase() === name.trim().toLowerCase());
      if (target) {
        openArtifactInInspector(target.id);
      }
    },
    [artifacts, openArtifactInInspector]
  );

  const handleUpdateArtifact = useCallback((id: string, nextContent: string) => {
    const now = nowTimeLabel();
    setArtifacts((prev) =>
      prev.map((a) => (a.id === id ? { ...a, content: nextContent, updatedAt: now } : a))
    );
  }, []);

  const handleSaveArtifactToWorkspace = useCallback(
    (art: AgentArtifact) => {
      const wsPath = art.name.includes('/') ? art.name : `artifacts/${art.name}`;
      handleChangeFileContent(wsPath, art.content);
      setActiveArtifactId(null);
      handleSelectFile(wsPath);
    },
    [handleChangeFileContent, handleSelectFile]
  );

  const handleAddSnippet = useCallback(
    (title: string, prompt: string) => {
      const nextItem = createPromptSnippet(title, prompt);
      setSnippets((prev) => {
        const updated = [nextItem, ...prev].slice(0, 32);
        savePromptSnippets(updated);
        return updated;
      });
      pushToast(`Saved snippet "${nextItem.title}"`, 'success');
    },
    [pushToast]
  );

  const handleDeleteSnippet = useCallback((id: string) => {
    setSnippets((prev) => {
      const updated = prev.filter((item) => item.id !== id);
      savePromptSnippets(updated);
      return updated;
    });
  }, []);

  const handleStopGenerating = useCallback(() => {
    GLOBAL_CONVERTED_MODEL_CLIENT.abort();
    uorQ40ClientRef.current?.abort();
    if (nativeUorlAbortRef.current) {
      nativeUorlAbortRef.current.abort();
      nativeUorlAbortRef.current = null;
    }
    if (endpointAbortRef.current) {
      endpointAbortRef.current.abort();
      endpointAbortRef.current = null;
    }
    if (approvalResolverRef.current) {
      const resolve = approvalResolverRef.current;
      approvalResolverRef.current = null;
      setPendingApproval(null);
      resolve('reject');
    }
    setIsGenerating(false);
    setActiveStreamPhase('done');
  }, []);

  const handleQueueMessage = useCallback(
    (text: string, images?: readonly ChatImageAttachment[]) => {
      const cleaned = text.trim();
      if (!cleaned) return;
      queuedImagesRef.current = [...queuedImagesRef.current, images && images.length > 0 ? images : undefined];
      setQueuedMessages((prev) => [...prev, cleaned]);
      pushToast('Queued follow-up message', 'info', 'Will send automatically when turn completes');
    },
    [pushToast]
  );

  const handleRemoveQueuedMessage = useCallback((index: number) => {
    queuedImagesRef.current = queuedImagesRef.current.filter((_, i) => i !== index);
    setQueuedMessages((prev) => prev.filter((_, i) => i !== index));
  }, []);

  const handleForkFromMessage = useCallback(
    (messageId: string) => {
      const idx = messages.findIndex((m) => m.id === messageId);
      if (idx === -1) return;
      if (isGenerating) {
        handleStopGenerating();
      }
      const forkedSlice = messages.slice(0, idx + 1).map((m) => ({ ...m, isStreaming: false }));
      const sourceTitle =
        sessions.find((s) => s.id === activeSessionId)?.title ?? 'Chat';
      const baseTitle = sourceTitle.replace(/^Fork ·\s*/i, '').slice(0, 34);
      const forkedSession: StoredAgentSession = {
        id: `session-${Date.now()}-fork`,
        title: `Fork · ${baseTitle}`,
        updatedAt: nowTimeLabel(),
        messages: forkedSlice,
      };
      setSessions((prev) => [forkedSession, ...prev].slice(0, 16));
      setActiveSessionId(forkedSession.id);
      setMessages(forkedSlice);
      queuedImagesRef.current = [];
      setQueuedMessages([]);
      setManualPlanSteps([]);
      setCheckpointsByMessageId({});
      setRecentToolCalls([]);
      setLiveBackdropTokens([]);
      GLOBAL_CONVERTED_MODEL_CLIENT.resetConversation().catch(() => {});
      setCenterView('agent');
      setMobilePane('main');
      pushToast(`Forked thread (${forkedSlice.length} turns)`, 'success', forkedSession.title);
    },
    [activeSessionId, handleStopGenerating, isGenerating, messages, pushToast, sessions]
  );

  const handleApplyCodeBlock = useCallback(
    (code: string, _lang: string) => {
      const targetPath = activeFilePath || files[0]?.path || 'src/scratch.ts';
      const existingFile = files.find((f) => f.path === targetPath);
      const existingLines = existingFile ? existingFile.content.split('\n').length : 0;
      const incomingLines = code.split('\n').length;
      const isPartialSnippet =
        Boolean(existingFile) && existingLines > 20 && incomingLines < existingLines * 0.4;
      const langNorm = _lang.trim().toLowerCase();
      const extMap: Record<string, string> = {
        python: 'py',
        py: 'py',
        typescript: 'ts',
        ts: 'ts',
        tsx: 'tsx',
        javascript: 'js',
        js: 'js',
        jsx: 'jsx',
        json: 'json',
        css: 'css',
        html: 'html',
        markdown: 'md',
        md: 'md',
        rust: 'rs',
        rs: 'rs',
        sh: 'sh',
        bash: 'sh',
      };
      const resolvedPath = isPartialSnippet
        ? `src/applied_snippet.${extMap[langNorm] ?? 'txt'}`
        : targetPath;
      handleChangeFileContent(resolvedPath, code, { forceSnapshot: true });
      setRightInspectorTab('tasks');
      setShowRightPanel(true);
      pushToast(
        isPartialSnippet ? `Saved snippet to ${resolvedPath}` : `Applied code to ${resolvedPath}`,
        'success',
        'Inspect or revert in Tasks → Pending Changes'
      );
    },
    [activeFilePath, files, handleChangeFileContent, pushToast]
  );

  const handleNewSession = useCallback(() => {
    if (isGenerating) {
      handleStopGenerating();
    }
    sessionApprovedToolsRef.current.clear();
    const fresh = createEmptySession();
    setSessions((prev) => [fresh, ...prev].slice(0, 16));
    setActiveSessionId(fresh.id);
    setMessages([]);
    queuedImagesRef.current = [];
    setQueuedMessages([]);
    setManualPlanSteps([]);
    setCheckpointsByMessageId({});
    setRecentToolCalls([]);
    setLiveBackdropTokens([]);
    GLOBAL_CONVERTED_MODEL_CLIENT.resetConversation().catch(() => {});
    setCenterView('agent');
    setMobilePane('main');
    setShowMobileRail(false);
  }, [handleStopGenerating, isGenerating]);

  const handleSelectSession = useCallback(
    (sessionId: string) => {
      const found = sessions.find((s) => s.id === sessionId);
      if (!found) return;
      if (isGenerating) {
        handleStopGenerating();
      }
      sessionApprovedToolsRef.current.clear();
      setManualPlanSteps([]);
      queuedImagesRef.current = [];
      setQueuedMessages([]);
      setCheckpointsByMessageId({});
      setRecentToolCalls([]);
      void GLOBAL_CONVERTED_MODEL_CLIENT.resetConversation().catch(() => {});
      setActiveSessionId(found.id);
      setMessages(found.messages.map((m) => (m.isStreaming ? { ...m, isStreaming: false } : m)));
      setLiveBackdropTokens([]);
      setCenterView('agent');
      setMobilePane('main');
      setShowMobileRail(false);
    },
    [handleStopGenerating, isGenerating, sessions]
  );

  const handleRenameSession = useCallback((sessionId: string, nextTitle: string) => {
    const clean = nextTitle.trim();
    if (!clean) return;
    setSessions((prev) => prev.map((s) => (s.id === sessionId ? { ...s, title: clean } : s)));
  }, []);

  const handleTogglePinSession = useCallback((sessionId: string) => {
    setPinnedSessionIds((prev) =>
      prev.includes(sessionId) ? prev.filter((id) => id !== sessionId) : [sessionId, ...prev]
    );
  }, []);

  const handleDeleteSession = useCallback(
    (sessionId: string) => {
      const remaining = sessions.filter((s) => s.id !== sessionId);
      if (sessionId === activeSessionId || remaining.length === 0) {
        if (isGenerating) {
          handleStopGenerating();
        }
        sessionApprovedToolsRef.current.clear();
        queuedImagesRef.current = [];
        setQueuedMessages([]);
        setManualPlanSteps([]);
        setCheckpointsByMessageId({});
        setRecentToolCalls([]);
        setLiveBackdropTokens([]);
        void GLOBAL_CONVERTED_MODEL_CLIENT.resetConversation().catch(() => {});
      }
      if (remaining.length === 0) {
        const fresh = createEmptySession();
        setSessions([fresh]);
        setActiveSessionId(fresh.id);
        setMessages([]);
        return;
      }
      setSessions(remaining);
      if (sessionId === activeSessionId) {
        setActiveSessionId(remaining[0].id);
        setMessages(remaining[0].messages.map((m) => (m.isStreaming ? { ...m, isStreaming: false } : m)));
      }
    },
    [activeSessionId, handleStopGenerating, isGenerating, sessions]
  );

  const handleToggleTool = useCallback((name: AgentToolName) => {
    setEnabledTools((prev) => ({ ...prev, [name]: !prev[name] }));
  }, []);

const HOPF_FIBRATION_PLOT_PY = `import math
import numpy as np
import matplotlib.pyplot as plt

fig = plt.figure(figsize=(6.4, 5.4), facecolor='#090B10')
ax = fig.add_subplot(111, projection='3d', facecolor='#090B10')

thetas = [math.pi / 4, math.pi / 2, 3 * math.pi / 4]
colors = ['#38BDF8', '#34D399', '#A78BFA']
phi = np.linspace(0.0, 2.0 * math.pi, 96)
fiber_count = 0

for lat_idx, (theta, col) in enumerate(zip(thetas, colors)):
    alpha = theta / 2.0
    for k in range(6):
        beta = 2.0 * math.pi * k / 6.0
        c_alpha, s_alpha = math.cos(alpha), math.sin(alpha)
        x0 = c_alpha * np.cos(phi + beta)
        x1 = c_alpha * np.sin(phi + beta)
        x2 = s_alpha * np.cos(phi - beta)
        x3 = s_alpha * np.sin(phi - beta)
        denom = np.maximum(0.18, 1.0 - x3)
        ax.plot(x0 / denom, x1 / denom, x2 / denom, color=col, linewidth=1.35, alpha=0.88)
        fiber_count += 1

ax.set_title('4D Hopf Fibration S^3 -> S^2 x S^1 (Stereographic R^3)', color='#E6ECF8', fontsize=11, pad=10)
ax.set_xlim(-2.6, 2.6)
ax.set_ylim(-2.6, 2.6)
ax.set_zlim(-2.2, 2.2)
ax.tick_params(colors='#7F899E', labelsize=7)
for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
    pane.fill = False
    pane.set_edgecolor('#1E2638')
ax.grid(color='#1B2232', linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.show()

print(f"Rendered {fiber_count} linked S^1 Hopf fibers across {len(thetas)} S^2 latitudes.")
print("Gauss linking number per pair: Lk = +1 | U(1) holonomy per full loop: dphi = 2*pi rad.")
`;

  const executeAgentTool = useCallback(
    async (
      rawCall: AgentToolCall,
      opts?: { currentFiles?: WorkspaceFile[]; skipApproval?: boolean; readOnlyPlanMode?: boolean }
    ): Promise<{
      log: StudioToolCallLog;
      nextFiles?: WorkspaceFile[];
      taskSteps?: AgentTaskStep[];
      focusLabel?: string;
      askQuestionFence?: string;
      artifact?: AgentArtifact;
      visuals?: ChatInlineVisual[];
      edit?: ProposedCodeEdit;
    }> => {
      const workingFiles = opts?.currentFiles ?? filesRef.current;
      const getLiveWorkingFiles = async () =>
        opts?.currentFiles ? workingFiles : (await refreshWorkspaceFiles()) ?? filesRef.current;
      const call = rawCall.name.startsWith('mcp__')
        ? rawCall
        : normalizeAgentToolCall(rawCall.name, rawCall.arguments ?? {});
      const argsObj: Record<string, unknown> = call.arguments ?? {};
      const isReadOnlyPlan = opts?.readOnlyPlanMode ?? chatModeRef.current === 'plan';

      if (
        isReadOnlyPlan &&
        (call.name === 'workspace_write' ||
          call.name === 'workspace_replace' ||
          call.name === 'workspace_delete')
      ) {
        return {
          log: {
            name: call.name,
            args: argsObj,
            output:
              'Planning mode is read-only. Publish or update an Implementation Plan via `artifact_write`; workspace edits unlock once you click Approve & Proceed.',
            ok: false,
            durationMs: 1,
          },
        };
      }

      // Live MCP Server tool execution (`mcp__<server>__<tool>`)
      if (call.name.startsWith('mcp__')) {
        const matchedTool = activeMcpTools.find((t) => t.qualifiedName === call.name);
        const matchedServer = matchedTool
          ? mcpServers.find((s) => s.id === matchedTool.serverId && s.enabled)
          : undefined;
        if (!matchedTool || !matchedServer) {
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: `MCP tool "${call.name}" is unavailable or its server is disabled.`,
              ok: false,
              durationMs: 1,
            },
          };
        }
        const approvedMcp = await requestToolApprovalIfNeeded(call, Boolean(opts?.skipApproval));
        if (!approvedMcp) {
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: `Rejected by user during Review approval.`,
              ok: false,
              durationMs: 1,
            },
          };
        }
        const startedMcp = performance.now();
        const res = await invokeMcpTool(matchedServer, matchedTool.name, argsObj);
        return {
          log: {
            name: call.name,
            args: argsObj,
            output: res.output,
            ok: res.ok,
            durationMs: Math.max(1, Math.round(performance.now() - startedMcp)),
          },
        };
      }

      const builtInName = call.name as AgentToolName;
      const def = TOOL_BY_NAME[builtInName];

      if (!def) {
        return {
          log: {
            name: call.name,
            args: argsObj,
            output: `Unknown tool: ${call.name}`,
            ok: false,
            durationMs: 1,
          },
        };
      }

      if (!enabledTools[builtInName] && !opts?.skipApproval) {
        return {
          log: {
            name: call.name,
            args: argsObj,
            output: `Tool "${call.name}" is disabled in the Tools tab.`,
            ok: false,
            durationMs: 1,
          },
        };
      }

      if (def.requiresOnline && !allowOnlineTools) {
        return {
          log: {
            name: call.name,
            args: argsObj,
            output: `Offline mode is active. Enable Web in the composer to run ${call.name}.`,
            ok: false,
            durationMs: 1,
          },
        };
      }

      const approved = await requestToolApprovalIfNeeded(call, Boolean(opts?.skipApproval));
      if (!approved) {
        return {
          log: {
            name: call.name,
            args: argsObj,
            output: `Rejected by user during Review approval.`,
            ok: false,
            durationMs: 1,
          },
        };
      }

      const started = performance.now();

      const snapshotScratchMap = (): Map<string, string> => {
        const snap = new Map<string, string>();
        for (const f of GLOBAL_BROWSER_FS.listWorkspaceFiles()) {
          if (f.path.startsWith('.scratch/')) snap.set(f.path, f.content);
        }
        return snap;
      };

      const collectScratchVisuals = (
        beforeScratch: Map<string, string>,
        syncedFiles: WorkspaceFile[] | null | undefined,
        runTitlePrefix: string
      ): { visuals: ChatInlineVisual[]; firstArtifact?: AgentArtifact } => {
        const visuals: ChatInlineVisual[] = [];
        let firstArtifact: AgentArtifact | undefined;
        for (const f of syncedFiles ?? []) {
          if (!f.path.startsWith('.scratch/') || f.path === '.scratch/run.py') continue;
          if (!/\.(svg|html)$/i.test(f.path)) continue;
          const prev = beforeScratch.get(f.path);
          if (prev === f.content) continue;
          const baseName = f.path.split('/').pop() || 'scratch-output.svg';
          const title = `${runTitlePrefix} (${baseName})`;
          const art = upsertArtifact(baseName, title, f.content);
          if (!firstArtifact) firstArtifact = art;
          visuals.push({
            name: baseName,
            title,
            kind: baseName.toLowerCase().endsWith('.html') ? 'html' : 'svg',
            content: f.content,
          });
        }
        return { visuals, firstArtifact };
      };

      try {
        if (call.name === 'workspace_list') {
          const liveFiles = (await refreshWorkspaceFiles()) ?? workingFiles;
          const prefix = String(call.arguments.prefix ?? '')
            .trim()
            .replace(/^\/+/, '');
          const filtered = prefix
            ? liveFiles.filter((f) => f.path.startsWith(prefix))
            : liveFiles;
          const out =
            filtered.length > 0
              ? filtered
                  .map((f) => `${f.path} (${f.content.split('\n').length} lines)`)
                  .join('\n')
              : '(no matching workspace files)';
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: out,
              ok: true,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            nextFiles: liveFiles,
          };
        }

        if (call.name === 'workspace_read') {
          const liveFiles = (await refreshWorkspaceFiles()) ?? workingFiles;
          const targetPath = String(call.arguments.path ?? '').trim().replace(/^\/+/, '');
          const resolvedPath = resolveWorkspaceFilePath(
            targetPath,
            liveFiles.map((f) => f.path)
          );
          const found = resolvedPath
            ? liveFiles.find((f) => f.path === resolvedPath)
            : undefined;
          if (!found) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: `File not found in workspace: ${targetPath}.`,
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
              nextFiles: liveFiles,
            };
          }
          const lines = found.content.split('\n');
          const startLine = Math.max(1, Number(call.arguments.startLine ?? 1) || 1);
          const endLine = Math.min(
            lines.length,
            Number(call.arguments.endLine ?? Math.min(lines.length, startLine + 119)) || lines.length
          );
          const numbered = lines
            .slice(startLine - 1, endLine)
            .map((l, idx) => `${startLine + idx}: ${l}`)
            .join('\n');
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: `${found.path} (lines ${startLine}-${endLine} of ${lines.length}):\n${numbered}`,
              ok: true,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            nextFiles: liveFiles,
          };
        }

        if (call.name === 'workspace_grep') {
          const liveFiles = (await refreshWorkspaceFiles()) ?? workingFiles;
          const query = String(call.arguments.query ?? '').trim();
          const caseSensitive = Boolean(call.arguments.caseSensitive);
          const pathPrefix =
            typeof call.arguments.pathPrefix === 'string' ? call.arguments.pathPrefix : undefined;
          const matches = grepWorkspaceFiles(liveFiles, query, {
            caseSensitive,
            pathPrefix,
            maxMatches: 30,
          });
          const out =
            matches.length > 0
              ? matches.map((m) => `${m.path}:${m.line}: ${m.preview}`).join('\n')
              : `No matches for "${query}" across ${liveFiles.length} workspace files.`;
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: out,
              ok: true,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            nextFiles: liveFiles,
          };
        }

        if (call.name === 'workspace_replace') {
          const liveFiles = await getLiveWorkingFiles();
          const rawTargetPath = String(call.arguments.path ?? '').trim().replace(/^\/+/, '');
          const resolvedReplacePath =
            resolveWorkspaceFilePath(
              rawTargetPath,
              liveFiles.map((f) => f.path)
            ) ?? rawTargetPath;
          const targetPath = resolvedReplacePath;
          const target = String(call.arguments.target ?? '');
          const replacement = String(call.arguments.replacement ?? '');
          const replaceAll = Boolean(call.arguments.replaceAll);
          const found = liveFiles.find((f) => f.path === targetPath);
          if (!found) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: `Cannot replace: file not found (${targetPath}).`,
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const applied = applyWorkspaceReplace(found.content, target, replacement, replaceAll);
          if (!applied.ok) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: `${applied.error} Call workspace_read on "${targetPath}" first to copy the exact lines.`,
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const nextFiles = liveFiles.map((f) =>
            f.path === targetPath ? { ...f, content: applied.nextContent, modified: true } : f
          );
          handleChangeFileContent(targetPath, applied.nextContent, { forceSnapshot: true });
          GLOBAL_BROWSER_FS.writeTextFile(targetPath, applied.nextContent, WORKSPACE_MOUNT);
          const origLines = found.content.split('\n').length;
          const nextLines = applied.nextContent.split('\n').length;
          let autoCheckLine = '';
          if (/\.(?:tsx?|jsx?|mts|cts|json|py|rs|cu)$/i.test(targetPath)) {
            const diags = analyzeCodeDiagnostics(applied.nextContent, targetPath, found.language);
            const errItems = diags.filter((d) => d.severity === 'error');
            const warnCount = diags.filter((d) => d.severity === 'warning').length;
            const errTail = errItems
              .slice(0, 3)
              .map((d) => `  L${d.line}:${d.col} ${d.message}`)
              .join('\n');
            autoCheckLine = `\n[Auto-check] ${errItems.length} error(s), ${warnCount} warning(s)${errTail ? `\n${errTail}` : ''}`;
          }
          const edit: ProposedCodeEdit = {
            filePath: targetPath,
            summary: `Replaced ${applied.replacements} occurrence(s) in ${targetPath}`,
            originalContent: found.content,
            proposedContent: applied.nextContent,
            addedLines: Math.max(0, nextLines - origLines) || applied.replacements,
            removedLines: Math.max(0, origLines - nextLines) || applied.replacements,
            uorAddress: manifold.uorAddress,
          };
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: `Updated ${targetPath} (${applied.replacements} replacement${applied.replacements === 1 ? '' : 's'}).${autoCheckLine}`,
              ok: true,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            nextFiles,
            edit,
          };
        }

        if (call.name === 'workspace_write') {
          const liveFiles = await getLiveWorkingFiles();
          const rawWritePath = String(call.arguments.path ?? '').trim().replace(/^\/+/, '').replace(/\\/g, '/');
          const hasExactWriteMatch = liveFiles.some((f) => f.path === rawWritePath);
          const targetPath = hasExactWriteMatch
            ? rawWritePath
            : rawWritePath.replace(/^(?:\.\/|workspace\/)+/i, '');
          const content = String(call.arguments.content ?? '');
          if (!targetPath) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: 'Missing required "path" argument.',
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const existing = liveFiles.find((f) => f.path === targetPath);
          const language = inferWorkspaceLanguage(targetPath);
          const nextFiles = existing
            ? liveFiles.map((f) => (f.path === targetPath ? { ...f, content, modified: true } : f))
            : [...liveFiles, { path: targetPath, language, content, modified: true }];
          handleChangeFileContent(targetPath, content, { forceSnapshot: true });
          GLOBAL_BROWSER_FS.writeTextFile(targetPath, content, WORKSPACE_MOUNT);
          const origLines = existing ? existing.content.split('\n').length : 0;
          const nextLines = content.split('\n').length;
          let autoCheckLine = '';
          if (/\.(?:tsx?|jsx?|mts|cts|json|py|rs|cu)$/i.test(targetPath)) {
            const diags = analyzeCodeDiagnostics(content, targetPath, language);
            const errItems = diags.filter((d) => d.severity === 'error');
            const warnCount = diags.filter((d) => d.severity === 'warning').length;
            const errTail = errItems
              .slice(0, 3)
              .map((d) => `  L${d.line}:${d.col} ${d.message}`)
              .join('\n');
            autoCheckLine = `\n[Auto-check] ${errItems.length} error(s), ${warnCount} warning(s)${errTail ? `\n${errTail}` : ''}`;
          }
          const edit: ProposedCodeEdit = {
            filePath: targetPath,
            summary: existing ? `Updated ${targetPath}` : `Created ${targetPath}`,
            originalContent: existing?.content ?? '',
            proposedContent: content,
            addedLines: Math.max(1, nextLines - origLines),
            removedLines: Math.max(0, origLines - nextLines),
            uorAddress: manifold.uorAddress,
          };
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: `${existing ? 'Updated' : 'Created'} ${targetPath} (${content.split('\n').length} lines).${autoCheckLine}`,
              ok: true,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            nextFiles,
            edit,
          };
        }

        if (call.name === 'workspace_delete') {
          const liveFiles = await getLiveWorkingFiles();
          const rawDelPath = String(call.arguments.path ?? '').trim().replace(/^\/+/, '');
          const targetPath =
            resolveWorkspaceFilePath(
              rawDelPath,
              liveFiles.map((f) => f.path)
            ) ?? rawDelPath.replace(/^(?:\.\/|workspace\/)+/i, '');
          if (!targetPath) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: 'Missing required "path" argument.',
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const existed = liveFiles.some((f) => f.path === targetPath);
          const nextFiles = liveFiles.filter((f) => f.path !== targetPath);
          filesRef.current = nextFiles;
          setFiles(nextFiles);
          setOpenPaths((prev) => prev.filter((p) => p !== targetPath));
          if (activeFilePath === targetPath) {
            setActiveFilePath(nextFiles[0]?.path ?? '');
          }
          GLOBAL_UOR_RUNTIME.indexWorkspace(nextFiles);
          setCliffordVersion((v) => v + 1);
          GLOBAL_BROWSER_FS.remove(targetPath, {
            recursive: false,
            force: true,
            cwd: WORKSPACE_MOUNT,
          });
          if (localFolderHandleRef.current) {
            deleteLocalPcFile(localFolderHandleRef.current, targetPath).catch(() => {});
          }
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: existed
                ? `Deleted ${targetPath} from browser IndexedDB workspace.`
                : `File not present in workspace (${targetPath}).`,
              ok: existed,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            nextFiles,
          };
        }

        if (call.name === 'linux_exec') {
          const command = String(call.arguments.command ?? '').trim();
          const cwd = typeof call.arguments.cwd === 'string' ? call.arguments.cwd : '/workspace';
          const rawEngine = typeof call.arguments.engine === 'string' ? call.arguments.engine.trim().toLowerCase() : '';
          const requestedEngine: BrowserVmExecTarget | undefined =
            rawEngine === 'unified' || rawEngine === 'auto'
              ? 'unified'
              : rawEngine === 'pyodide' || rawEngine === 'python' || rawEngine === 'python3'
                ? 'pyodide'
                : rawEngine === 'mvm-rv64' || rawEngine === 'mvm'
                  ? 'mvm-rv64'
                  : rawEngine === 'linux-v86' || rawEngine === 'linux'
                    ? 'linux-v86'
                    : undefined;
          if (!command) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output:
                  'Missing required "command" argument for linux_exec. Example: {"command": "ls -la /workspace/"}',
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const typecheckReq = isWorkspaceTypecheckCommand(command);
          if (typecheckReq) {
            const liveFiles = await getLiveWorkingFiles();
            const targetFile = typecheckReq.targetPath
              ? resolveWorkspaceFilePath(
                  typecheckReq.targetPath,
                  liveFiles.map((f) => f.path)
                )
              : null;
            const checkFiles = targetFile
              ? liveFiles.filter((f) => f.path === targetFile)
              : liveFiles.filter((f) => /\.(?:tsx?|jsx?|mts|cts|json)$/i.test(f.path));
            if (checkFiles.length === 0) {
              return {
                log: {
                  name: call.name,
                  args: argsObj,
                  output: targetFile
                    ? `No matching TypeScript/JSON file found for "${typecheckReq.targetPath}".`
                    : 'No TypeScript, JavaScript, or JSON files in workspace to check.',
                  ok: true,
                  durationMs: Math.max(1, Math.round(performance.now() - started)),
                },
              };
            }
            const findings: string[] = [];
            let errorCount = 0;
            let warningCount = 0;
            for (const f of checkFiles) {
              const diags = analyzeCodeDiagnostics(f.content, f.path, f.language);
              for (const d of diags) {
                if (d.severity === 'error') errorCount++;
                else if (d.severity === 'warning') warningCount++;
                findings.push(`${f.path}:${d.line}:${d.col} [${d.severity}] ${d.message}`);
              }
            }
            const header = typecheckReq.builtinInstallRedirect
              ? `[Built-in TypeScript Check Ready — no package install needed] Checked ${checkFiles.length} file(s): ${errorCount} error(s), ${warningCount} warning(s).`
              : `[Browser TypeScript/Syntax Check] Checked ${checkFiles.length} file(s): ${errorCount} error(s), ${warningCount} warning(s).`;
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: findings.length > 0 ? `${header}\n${findings.slice(0, 25).join('\n')}` : header,
                ok: errorCount === 0,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const unsupported = detectUnsupportedSandboxBinary(command);
          if (unsupported) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: unsupported.message,
                ok: false,
                durationMs: 1,
              },
            };
          }
          await GLOBAL_BROWSER_FS.hydrateFromIndexedDb();
          if (
            /^git\s+(?:status|diff|branch)\b/i.test(command) &&
            !/[|;&<>]/.test(command) &&
            !GLOBAL_BROWSER_FS.stat('/workspace/.git', '/')
          ) {
            const active = githubConnection.activeRepo;
            const changes = await handleGetGitStatus();
            const header = active
              ? `${active.repo}@${active.branch} (${workingFiles.length} workspace files; .scratch/ excluded)`
              : `No .git directory in /workspace (${workingFiles.length} workspace files). Use github_status/github_pull/github_push for GitHub sync.`;
            const statusBody =
              changes.length === 0
                ? active
                  ? 'Working tree clean.'
                  : 'Connect or pull a repo via github_pull or Settings -> GitHub to track Git diffs.'
                : `${changes.length} uncommitted change(s):\n` +
                  changes
                    .slice(0, 30)
                    .map((c) => `  ${c.status} ${c.path}`)
                    .join('\n');
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: `${header}\n${statusBody}`,
                ok: true,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const beforeScratch = snapshotScratchMap();
          const vmRes = await GLOBAL_VM_ROUTER.exec(command, {
            cwd,
            engine: requestedEngine,
            echoToTerminal: true,
          });
          const exitCode = vmRes.exitCode;
          const resolvedCwd = vmRes.cwd || cwd;
          const ok = exitCode === 0;
          const ansiRe = new RegExp(`${String.fromCharCode(27)}\\[[0-9;]*[a-zA-Z]`, 'g');
          const body = [vmRes.stdout, vmRes.stderr].filter(Boolean).join('\n').replace(ansiRe, '').trim();
          const outText = `[${vmRes.runtimeLabel}] [cwd: ${resolvedCwd}] [exit: ${exitCode}]${body ? `\n${body}` : ''}`;
          setAgentExecMirror({
            id: Date.now(),
            command,
            cwd: resolvedCwd,
            output: body,
            exitCode,
            engine: vmRes.engine,
          });
          const synced = await refreshWorkspaceFiles();
          const captured = collectScratchVisuals(beforeScratch, synced, 'Linux Plot Output');
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: outText.slice(0, 3200),
              ok,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            nextFiles: synced ?? undefined,
            artifact: captured.firstArtifact,
            visuals: captured.visuals.length > 0 ? captured.visuals : undefined,
          };
        }

        if (call.name === 'python_exec') {
          const code = String(call.arguments.code ?? call.arguments.script ?? '').trim();
          const cwd = typeof call.arguments.cwd === 'string' ? call.arguments.cwd : '/workspace';
          if (!code) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output:
                  'Missing required "code" argument for python_exec. Example: {"code": "print(2 + 2)"}',
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          await GLOBAL_BROWSER_FS.hydrateFromIndexedDb();
          try {
            GLOBAL_BROWSER_FS.mkdir('/workspace/.scratch', true, '/');
          } catch {
            // already exists
          }
          for (const f of GLOBAL_BROWSER_FS.listWorkspaceFiles()) {
            if (/^\.scratch\/plot_.*\.svg$/i.test(f.path)) {
              try {
                GLOBAL_BROWSER_FS.remove(f.path, { force: true, cwd: WORKSPACE_MOUNT });
              } catch {
                // ignore
              }
            }
          }
          const pyCmdSpec = !code.includes('\n') ? parsePythonCommand(code) : null;
          if (
            pyCmdSpec &&
            pyCmdSpec.kind !== 'python-code' &&
            pyCmdSpec.kind !== 'python-repl'
          ) {
            const beforeCliScratch = snapshotScratchMap();
            const cliRes = await GLOBAL_VM_ROUTER.exec(code, {
              cwd,
              engine: 'pyodide',
              echoToTerminal: true,
            });
            const ansiCliRe = new RegExp(`${String.fromCharCode(27)}\\[[0-9;]*[a-zA-Z]`, 'g');
            const cliBody = [cliRes.stdout, cliRes.stderr].filter(Boolean).join('\n').replace(ansiCliRe, '').trim();
            const cliOut = `[${cliRes.runtimeLabel}] [cwd: ${cliRes.cwd || cwd}] [exit: ${cliRes.exitCode}]${cliBody ? `\n${cliBody}` : ''}`;
            setAgentExecMirror({
              id: Date.now(),
              command: code,
              cwd: cliRes.cwd || cwd,
              output: cliBody,
              exitCode: cliRes.exitCode,
              engine: cliRes.engine,
            });
            const syncedCli = await refreshWorkspaceFiles();
            const capturedCli =
              cliRes.exitCode === 0
                ? collectScratchVisuals(beforeCliScratch, syncedCli, 'Python Plot Output')
                : { visuals: [], firstArtifact: undefined };
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: cliOut.slice(0, 3200),
                ok: cliRes.exitCode === 0,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
              nextFiles: syncedCli ?? undefined,
              artifact: capturedCli.firstArtifact,
              visuals: capturedCli.visuals.length > 0 ? capturedCli.visuals : undefined,
            };
          }
          const beforeScratch = snapshotScratchMap();
          GLOBAL_BROWSER_FS.writeTextFile('/workspace/.scratch/run.py', code, WORKSPACE_MOUNT, true);
          const vmRes = await GLOBAL_VM_ROUTER.exec('python3 /workspace/.scratch/run.py', {
            cwd,
            engine: 'pyodide',
            echoToTerminal: true,
          });
          const exitCode = vmRes.exitCode;
          const resolvedCwd = vmRes.cwd || cwd;
          const ok = exitCode === 0;
          const ansiPyRe = new RegExp(`${String.fromCharCode(27)}\\[[0-9;]*[a-zA-Z]`, 'g');
          const body = [vmRes.stdout, vmRes.stderr].filter(Boolean).join('\n').replace(ansiPyRe, '').trim();
          const outText = `[${vmRes.runtimeLabel}] [cwd: ${resolvedCwd}] [exit: ${exitCode}]${body ? `\n${body}` : ''}`;
          setAgentExecMirror({
            id: Date.now(),
            command: 'python3 /workspace/.scratch/run.py',
            cwd: resolvedCwd,
            output: body,
            exitCode,
            engine: vmRes.engine,
          });
          const synced = await refreshWorkspaceFiles();
          const captured = ok
            ? collectScratchVisuals(beforeScratch, synced, 'Python Plot Output')
            : { visuals: [], firstArtifact: undefined };
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: outText.slice(0, 3200),
              ok,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            nextFiles: synced ?? undefined,
            artifact: captured.firstArtifact,
            visuals: captured.visuals.length > 0 ? captured.visuals : undefined,
          };
        }

        if (call.name === 'task_plan') {
          const rawSteps = normalizeTaskSteps(call.arguments.steps);
          const steps = rawSteps.filter((s) => !isPlaceholderTaskStepTitle(s.title));
          if (areTaskStepsPlaceholders(rawSteps) || steps.length === 0) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output:
                  'Rejected placeholder checklist titles (such as "Step 1" or "Step 2"). Call task_plan again with 3-5 concrete optimization steps referencing real functions, allocations, or bottlenecks from the file you read.',
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const summary = steps.map((s) => `[${s.status}] ${s.title}`).join('\n');
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: summary,
              ok: true,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            taskSteps: steps,
          };
        }

        if (call.name === 'update_focus') {
          const focus = String(
            argsObj.focus ?? argsObj.title ?? argsObj.label ?? ''
          ).trim();
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: focus ? `Focus updated: ${focus}` : 'Missing `focus` phrase.',
              ok: Boolean(focus),
              durationMs: 1,
            },
            focusLabel: focus || undefined,
          };
        }

        if (call.name === 'ask_question') {
          const normalized = normalizeAskQuestionToolArgs(argsObj);
          if (!normalized) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: 'ask_question requires `questions: [{ question, options (2-6) }]`.',
                ok: false,
                durationMs: 1,
              },
            };
          }
          const fence = serializeAskQuestionFence(normalized);
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: `Presented ${normalized.questions.length} interactive question(s) and paused for user decision.`,
              ok: true,
              durationMs: 1,
            },
            askQuestionFence: fence,
          };
        }

        if (call.name === 'schedule_task') {
          const spec = String(
            argsObj.schedule ?? argsObj.spec ?? argsObj.cron ?? argsObj.prompt ?? ''
          ).trim();
          const res = createScheduledTaskRef.current?.(spec) ?? {
            ok: false,
            message: 'Scheduler not ready.',
          };
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: res.message,
              ok: res.ok,
              durationMs: 1,
            },
          };
        }

        if (call.name === 'spawn_subagent') {
          const role = String(argsObj.role ?? 'Researcher').trim() || 'Researcher';
          const subPrompt = String(argsObj.prompt ?? '').trim();
          if (!subPrompt) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: 'Missing required `prompt` argument for spawn_subagent.',
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const created = launchSubagentRef.current?.(role, subPrompt);
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: created
                ? `Launched ${created.role} background subagent (${created.id}) in Tasks → Subagents.`
                : `Queued ${role} subagent task.`,
              ok: true,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
          };
        }

        if (call.name === 'artifact_write') {
          const name = String(
            call.arguments.name ??
              call.arguments.filename ??
              call.arguments.file ??
              call.arguments.path ??
              'walkthrough.md'
          ).trim();
          const title = String(call.arguments.title ?? call.arguments.heading ?? name).trim();
          const content = String(
            call.arguments.content ??
              call.arguments.body ??
              call.arguments.markdown ??
              call.arguments.text ??
              ''
          ).trim();
          const artifact = upsertArtifact(name, title, content || `# ${title}\n`);
          const mermaidCode = extractMermaidCodeFromMarkdown(artifact.content);
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: `Published artifact ${artifact.name} (${artifact.content.split('\n').length} lines).`,
              ok: true,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            artifact,
            visuals: mermaidCode
              ? [
                  {
                    name: artifact.name,
                    title: artifact.title,
                    kind: 'mermaid' as const,
                    content: mermaidCode,
                  },
                ]
              : undefined,
          };
        }

        if (call.name === 'web_search') {
          const query = String(call.arguments.query ?? '').trim();
          if (!query) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: 'Missing search query.',
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const searchRes = await searchOpenWeb(query, { limitPerSource: 3 });
          const outLines = searchRes.results
            .slice(0, 8)
            .map((r) => `- [${r.source}] ${r.title}: ${r.snippet} (${r.url})`);
          const errNote =
            searchRes.errors.length > 0 && outLines.length === 0
              ? `\nSources unreachable: ${searchRes.errors.join('; ')}`
              : '';
          const outText =
            outLines.length > 0
              ? `Open-web search for "${query}":\n${outLines.join('\n')}`
              : `No search results returned for "${query}".${errNote}`;
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: outText.slice(0, 3200),
              ok: outLines.length > 0 || searchRes.errors.length === 0,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
          };
        }

        if (call.name === 'github_fetch') {
          const repo = String(call.arguments.repo ?? '').trim();
          let data: {
            ok?: boolean;
            description?: string;
            stars?: number;
            language?: string;
            readmeExcerpt?: string;
            error?: string;
          };
          if (isStaticDeployment()) {
            data = await fetchPublicGitHubRepoSummary(repo);
          } else {
            const res = await fetch('/api/net/github', {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                'X-Requested-With': 'uor-r4-studio',
              },
              body: JSON.stringify({ repo }),
            });
            if (probeResponseLooksStatic(res)) {
              data = await fetchPublicGitHubRepoSummary(repo);
            } else {
              if (!res.ok) throw new Error(`GitHub HTTP ${res.status}`);
              data = (await res.json()) as typeof data;
            }
          }
          const out = data.ok
            ? `${repo} (${data.language ?? 'unknown'}, ★${data.stars ?? 0})\n${data.description ?? ''}\n${data.readmeExcerpt ?? ''}`.trim()
            : data.error ?? 'Failed to inspect GitHub repo.';
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: out.slice(0, 2000),
              ok: Boolean(data.ok),
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
          };
        }

        if (call.name === 'github_clone') {
          const repo = String(call.arguments.repo ?? '').trim();
          const maxFiles = Number(call.arguments.maxFiles ?? 12) || 12;
          let data: {
            ok?: boolean;
            files?: Array<{ path: string; content: string }>;
            error?: string;
          };
          if (isStaticDeployment()) {
            data = await fetchPublicGitHubRepoFiles(repo, maxFiles);
          } else {
            const res = await fetch('/api/net/github-clone', {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                'X-Requested-With': 'uor-r4-studio',
              },
              body: JSON.stringify({ repo, maxFiles }),
            });
            if (probeResponseLooksStatic(res)) {
              data = await fetchPublicGitHubRepoFiles(repo, maxFiles);
            } else {
              if (!res.ok) throw new Error(`Clone HTTP ${res.status}`);
              data = (await res.json()) as typeof data;
            }
          }
          const imported = data.files ?? [];
          const liveFiles = await getLiveWorkingFiles();
          const nextFiles = [...liveFiles];
          for (const imp of imported) {
            const wsFile: WorkspaceFile = {
              path: imp.path,
              language: inferWorkspaceLanguage(imp.path),
              content: imp.content,
              modified: false,
            };
            const idx = nextFiles.findIndex((f) => f.path === imp.path);
            if (idx >= 0) nextFiles[idx] = wsFile;
            else nextFiles.push(wsFile);
            syncFileToLinuxWorkspace(imp.path, imp.content);
          }
          if (imported.length > 0) {
            filesRef.current = nextFiles;
            setFiles(nextFiles);
            GLOBAL_UOR_RUNTIME.indexWorkspace(nextFiles);
            setCliffordVersion((v) => v + 1);
          }
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: data.ok
                ? `Imported ${imported.length} files from ${repo}.`
                : data.error ?? 'Failed to clone repository.',
              ok: Boolean(data.ok),
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            nextFiles,
          };
        }

        if (call.name === 'github_pull') {
          const repo = String(call.arguments.repo ?? githubConnection.activeRepo?.repo ?? '').trim();
          const branch = typeof call.arguments.branch === 'string' ? call.arguments.branch.trim() : undefined;
          if (!repo) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: 'Missing repository slug (owner/repo).',
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const pullRes = await handlePullGitHubRepo(repo, branch);
          const nextFiles = GLOBAL_BROWSER_FS.listWorkspaceFiles();
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: pullRes.message,
              ok: pullRes.ok,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
            nextFiles,
          };
        }

        if (call.name === 'github_status') {
          const active = githubConnection.activeRepo;
          const liveFiles = await getLiveWorkingFiles();
          const changes = await handleGetGitStatus();
          const header = active
            ? `${active.repo}@${active.branch} (${liveFiles.length} workspace files; .scratch/ excluded)`
            : `No active GitHub snapshot pulled yet (${liveFiles.length} workspace files).`;
          const body =
            changes.length === 0
              ? active
                ? 'Working tree clean.'
                : 'Pull a repository first with github_pull or Settings -> GitHub.'
              : `${changes.length} uncommitted change(s):\n` +
                changes
                  .slice(0, 30)
                  .map((c) => `  ${c.status} ${c.path}`)
                  .join('\n');
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: `${header}\n${body}`,
              ok: true,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
          };
        }

        if (call.name === 'github_push') {
          const message = String(call.arguments.message ?? '').trim();
          const branch = typeof call.arguments.branch === 'string' ? call.arguments.branch.trim() : undefined;
          const pushRes = await handlePushGitHubRepo(message, branch);
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: pushRes.commitUrl ? `${pushRes.message}\n${pushRes.commitUrl}` : pushRes.message,
              ok: pushRes.ok,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
          };
        }

        if (call.name === 'github_create_branch') {
          const branchRes = await handleCreateGitHubBranch(
            String(call.arguments.branch ?? '').trim(),
            typeof call.arguments.from_branch === 'string'
              ? call.arguments.from_branch.trim()
              : undefined,
            typeof call.arguments.repo === 'string' ? call.arguments.repo.trim() : undefined
          );
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: branchRes.message,
              ok: branchRes.ok,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
          };
        }

        if (call.name === 'github_list_prs') {
          const repo = (
            typeof call.arguments.repo === 'string' && call.arguments.repo.trim()
              ? call.arguments.repo.trim()
              : githubSnapshotRef.current?.repo || githubConnection.activeRepo?.repo || ''
          ).trim();
          if (!repo) {
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: 'No active GitHub repository selected (pass repo="owner/name" or pull a repo first).',
                ok: false,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          const stateRaw = String(call.arguments.state ?? 'open').trim().toLowerCase();
          const state = stateRaw === 'closed' || stateRaw === 'all' ? stateRaw : 'open';
          const prs = await listGitHubPullRequestsDetailed({
            repo,
            state,
            perPage: 15,
            token: loadStoredGitHubToken(),
          });
          const summary =
            prs.length === 0
              ? `No ${state} Pull Requests on ${repo}.`
              : prs
                  .map(
                    (p) =>
                      `#${p.number} [${p.state}${p.draft ? ', draft' : ''}] ${p.title} (${p.head} -> ${p.base}) by @${p.author}\n  ${p.htmlUrl}`
                  )
                  .join('\n');
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: summary.slice(0, 3200),
              ok: true,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
          };
        }

        if (call.name === 'github_create_pr') {
          const prRes = await handleCreateGitHubPr({
            title: String(call.arguments.title ?? '').trim(),
            head: String(call.arguments.head ?? '').trim(),
            base: typeof call.arguments.base === 'string' ? call.arguments.base.trim() : undefined,
            body: typeof call.arguments.body === 'string' ? call.arguments.body : '',
            repo: typeof call.arguments.repo === 'string' ? call.arguments.repo.trim() : undefined,
            draft: Boolean(call.arguments.draft),
          });
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: prRes.htmlUrl ? `${prRes.message}\n${prRes.htmlUrl}` : prRes.message,
              ok: prRes.ok,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
          };
        }

        if (call.name === 'github_merge_pr') {
          const rawMethod = String(call.arguments.merge_method ?? 'squash').trim().toLowerCase();
          const mergeMethod =
            rawMethod === 'merge' || rawMethod === 'rebase' ? rawMethod : 'squash';
          const mergeRes = await handleMergeGitHubPr({
            pullNumber: Number(call.arguments.pull_number ?? 0),
            mergeMethod,
            commitTitle:
              typeof call.arguments.commit_title === 'string'
                ? call.arguments.commit_title.trim()
                : undefined,
            repo: typeof call.arguments.repo === 'string' ? call.arguments.repo.trim() : undefined,
          });
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: mergeRes.message,
              ok: mergeRes.ok,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
          };
        }

        if (call.name === 'studio_view') {
          const viewRaw = String(call.arguments.view ?? '').trim();
          const validViews: readonly CenterView[] = ['agent', 'files', 'traces', 'telemetry', 'scoreboard'];
          if (validViews.includes(viewRaw as CenterView)) {
            setSettingsOpen(false);
            setCenterView(viewRaw as CenterView);
            setMobilePane('main');
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: `Switched studio view to "${viewRaw}".`,
                ok: true,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          if (
            viewRaw === 'general' ||
            viewRaw === 'models' ||
            viewRaw === 'api' ||
            viewRaw === 'tools' ||
            viewRaw === 'rules' ||
            viewRaw === 'plugins' ||
            viewRaw === 'github'
          ) {
            openSettings(viewRaw);
            return {
              log: {
                name: call.name,
                args: argsObj,
                output: `Opened Settings -> ${viewRaw}.`,
                ok: true,
                durationMs: Math.max(1, Math.round(performance.now() - started)),
              },
            };
          }
          return {
            log: {
              name: call.name,
              args: argsObj,
              output: `Invalid studio view "${viewRaw}". Expected agent, files, traces, telemetry, or scoreboard.`,
              ok: false,
              durationMs: Math.max(1, Math.round(performance.now() - started)),
            },
          };
        }

        return {
          log: {
            name: call.name,
            args: argsObj,
            output: `Unhandled tool: ${call.name}`,
            ok: false,
            durationMs: Math.max(1, Math.round(performance.now() - started)),
          },
        };
      } catch (err) {
        return {
          log: {
            name: call.name,
            args: argsObj,
            output: err instanceof Error ? err.message : 'Tool execution error.',
            ok: false,
            durationMs: Math.max(1, Math.round(performance.now() - started)),
          },
        };
      }
    },
    [
      activeFilePath,
      activeMcpTools,
      allowOnlineTools,
      enabledTools,
      files,
      githubConnection.activeRepo?.branch,
      githubConnection.activeRepo?.repo,
      handleChangeFileContent,
      handleCreateGitHubPr,
      handleGetGitStatus,
      handlePullGitHubRepo,
      handlePushGitHubRepo,
      manifold.uorAddress,
      mcpServers,
      openSettings,
      refreshGitHubStatus,
      refreshWorkspaceFiles,
      requestToolApprovalIfNeeded,
      syncFileToLinuxWorkspace,
      upsertArtifact,
    ]
  );

  const handleRunToolSample = useCallback(
    async (name: AgentToolName) => {
      const def = TOOL_BY_NAME[name];
      if (!def) return;
      const liveFiles = filesRef.current;
      const connectedRepo = githubSnapshotRef.current?.repo || githubConnection.activeRepo?.repo;
      const fallbackRepo = connectedRepo || 'Casey-allard/R4';
      const hasToken = Boolean(loadStoredGitHubToken());

      if (
        name === 'github_push' ||
        name === 'github_create_branch' ||
        name === 'github_create_pr' ||
        name === 'github_merge_pr'
      ) {
        if (!hasToken || !connectedRepo) {
          openSettings('github');
          pushToast(
            `Connect GitHub in Settings -> GitHub to use ${name}`,
            'info',
            'Authorize with GitHub and pull a repository before running write/PR actions.'
          );
          return;
        }
        setShowPrDrawer(true);
        pushToast(
          `Opened GitHub PR & Commit Drawer for ${name}`,
          'info',
          `Review changes on ${connectedRepo} before committing or merging.`
        );
        return;
      }

      const sampleArgs: Record<string, unknown> = { ...def.sampleArgs };
      if (name === 'workspace_read') {
        const reqPath = String(sampleArgs.path ?? '');
        if (!liveFiles.some((f) => f.path === reqPath)) {
          const fallbackPath =
            (activeFilePath && liveFiles.some((f) => f.path === activeFilePath)
              ? activeFilePath
              : liveFiles[0]?.path) || 'CHARTER.md';
          sampleArgs.path = fallbackPath;
        }
      } else if (name === 'workspace_replace') {
        const charter = liveFiles.find((f) => f.path === 'CHARTER.md');
        if (charter && charter.content.includes('UOR-R4')) {
          sampleArgs.path = 'CHARTER.md';
          sampleArgs.target = 'UOR-R4';
          sampleArgs.replacement = 'UOR-R4';
        } else {
          const candidate =
            liveFiles.find((f) => f.path === activeFilePath && f.content.trim().length > 0) ??
            liveFiles.find((f) => f.content.trim().length > 0);
          const firstNonEmpty = candidate?.content
            .split('\n')
            .find((line) => line.trim().length > 0);
          if (candidate && firstNonEmpty) {
            sampleArgs.path = candidate.path;
            sampleArgs.target = firstNonEmpty;
            sampleArgs.replacement = firstNonEmpty;
          }
        }
      } else if (name === 'workspace_delete') {
        const scratchPath = String(sampleArgs.path ?? 'notes/scratch.md');
        if (!liveFiles.some((f) => f.path === scratchPath)) {
          await executeAgentTool(
            {
              name: 'workspace_write',
              arguments: { path: scratchPath, content: '# Scratchpad\n\nTemporary sample file.\n' },
            },
            { skipApproval: true, readOnlyPlanMode: false }
          );
        }
      } else if (
        name === 'github_fetch' ||
        name === 'github_clone' ||
        name === 'github_pull' ||
        name === 'github_list_prs'
      ) {
        sampleArgs.repo = fallbackRepo;
      }

      const res = await executeAgentTool(
        { name, arguments: sampleArgs },
        { skipApproval: true, readOnlyPlanMode: false }
      );
      setRecentToolCalls((prev) => [res.log, ...prev].slice(0, 16));
      if (res.artifact) {
        openArtifactInInspector(res.artifact.id);
      }
      if (name === 'linux_exec') {
        setShowTerminal(true);
      }
      const preview = res.log.output.replace(/\s+/g, ' ').trim().slice(0, 120);
      pushToast(
        res.log.ok ? `Ran ${name}` : `${name} error`,
        res.log.ok ? 'success' : 'error',
        preview || undefined
      );
      setPulseCounter((c) => c + 1);
    },
    [
      activeFilePath,
      executeAgentTool,
      githubConnection.activeRepo?.repo,
      openArtifactInInspector,
      openSettings,
      pushToast,
    ]
  );

  // Unified Agent Message Handler:
  // Path 0: Direct browser-local OpenAI-compatible endpoint (zero central server)
  // Path 1: Loaded Local .uor-r4 Model (Qwen2.5-1.5B or Gemma-4 E4B)
  // Path 2: Built-in 4D Hopf Local Agent with silent Linux sandbox & workspace tools
  const handleSendMessage = useCallback(
    async (
      text: string,
      overrideMode?: ChatMode,
      historyBaseMessages?: ChatMessage[],
      attachedImages?: readonly ChatImageAttachment[]
    ) => {
      const effectiveMode = overrideMode ?? chatMode;
      const priorHistory = historyBaseMessages ?? messages;
      const nowLabel = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      const turnStartMs = performance.now();
      const userMsgId = `u-${Date.now()}`;
      const assistantMsgId = `a-${Date.now() + 1}`;
      const isBrowserEndpoint = harnessTarget.kind === 'browser-endpoint';
      const isUorQ40 = harnessTarget.kind === 'uorq40-local';
      const isNativeUorl = harnessTarget.kind === 'native-uorl';
      const useConverted =
        harnessTarget.kind === 'converted-local' &&
        Boolean(convertedStatus.loaded && convertedStatus.config);
      const customInstructionsBlock = generationSettings.customInstructions.trim()
        ? `\n\nCustom user instructions:\n${generationSettings.customInstructions.trim()}`
        : '';

      const userMsg: ChatMessage = {
        id: userMsgId,
        role: 'user',
        content: text,
        mode: effectiveMode,
        attachedPaths: [...attachedPaths],
        attachedImages:
          attachedImages && attachedImages.length > 0 ? [...attachedImages] : undefined,
        timestamp: nowLabel,
      };

      const placeholderAssistant: ChatMessage = {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        mode: effectiveMode,
        engineLabel: isBrowserEndpoint
          ? harnessTarget.model
          : isUorQ40
            ? 'uorq40-wasm-simd128'
            : isNativeUorl
              ? `uorl-v${activeNativeUorl?.version ?? harnessTarget.version}`
              : useConverted
                ? 'converted-uor-r4'
                : '4d-hopf-local',
        thoughtText: '',
        liveTokens: [],
        toolCalls: [],
        isStreaming: true,
        streamPhase: 'thinking',
        streamStats: {
          elapsedMs: 0,
          streamedTokens: 0,
          streamTokPerSec: 0,
          d11IngestTokPerSec: benchmarkResult?.tokensPerSec ?? manifold.tokensPerSec,
          d11ComputeUs: 0,
          modelName: activeModelLabel,
        },
        timestamp: nowLabel,
      };

      const turnCheckpoint = createTurnCheckpoint({
        messageId: userMsgId,
        promptText: text,
        messageCountBefore: priorHistory.length,
        files: filesRef.current,
      });
      setCheckpointsByMessageId((prev) => ({ ...prev, [userMsgId]: turnCheckpoint }));
      setMessages((prev) => [...(historyBaseMessages ?? prev), userMsg, placeholderAssistant]);
      setIsGenerating(true);
      setActiveStreamPhase('thinking');
      setLiveBackdropTokens([]);

      const updateUser = (updater: (msg: ChatMessage) => ChatMessage) => {
        setMessages((prev) => prev.map((m) => (m.id === userMsgId ? updater(m) : m)));
      };

      const updateAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
        setMessages((prev) => prev.map((m) => (m.id === assistantMsgId ? updater(m) : m)));
      };

      const isExecutingPlanTurn =
        /^Execute\s+(?:the\s+remaining\s+planned\s+steps|this\s+planned\s+step)\b/i.test(text);
      const planOriginMessageId = isExecutingPlanTurn
        ? activePlanInfoRef.current.messageId
        : null;
      const initialSeededSteps =
        isExecutingPlanTurn && activePlanInfoRef.current.steps.length > 0
          ? activePlanInfoRef.current.steps.map((s) => ({ ...s }))
          : undefined;
      const syncActivePlanSteps = (nextSteps: AgentTaskStep[] | undefined) => {
        if (!isExecutingPlanTurn || !nextSteps || nextSteps.length === 0) return;
        const cloned = nextSteps.map((s) => ({ ...s }));
        if (planOriginMessageId) {
          setMessages((prev) =>
            prev.map((m) => (m.id === planOriginMessageId ? { ...m, taskSteps: cloned } : m))
          );
        } else {
          setManualPlanSteps(cloned);
        }
      };

      if (historyBaseMessages) {
        pinnedMemoryBySessionRef.current[activeSessionId] = null;
      }

      const attached = files.filter((f) => attachedPaths.includes(f.path));

      const extraBlocks: string[] = [];
      if (extraContextChips.includes('terminal') && agentExecMirror) {
        extraBlocks.push(
          `[Latest Terminal Output (${agentExecMirror.cwd}, exit ${agentExecMirror.exitCode})]\n$ ${agentExecMirror.command}\n${agentExecMirror.output.slice(0, 1400)}`
        );
      }
      if (extraContextChips.includes('diff')) {
        const diffSummaries = files
          .filter((f) => f.modified)
          .slice(0, 6)
          .map((f) => {
            const prev = fileSnapshots[f.path]?.at(-1) ?? '';
            const h = computeDiffHunks(prev, f.content, 1);
            return `${f.path} (+${h.totalAdded}/-${h.totalRemoved})`;
          });
        if (diffSummaries.length > 0) {
          extraBlocks.push(`[Workspace Pending Diffs]\n${diffSummaries.join('\n')}`);
        }
      }
      if (extraContextChips.includes('trace') && traces[0]) {
        const lt = traces[0];
        extraBlocks.push(
          `[Latest 4D Hopf Trace]\nModel: ${lt.provenance?.modelId ?? 'UOR-R4'} · Shell ${manifold.radialShell} · Tokens ${lt.tokens?.length ?? 0}`
        );
      }
      if (extraContextChips.includes('artifact') && artifacts.length > 0) {
        const targetArt = artifacts.find((a) => a.id === activeArtifactId) ?? artifacts[0];
        extraBlocks.push(
          `[Active Artifact: ${targetArt.name}]\n${targetArt.content.slice(0, 1400)}`
        );
      }
      if (extraContextChips.length > 0) {
        setExtraContextChips([]);
      }

      const harnessMode: 'agent' | 'ask' | 'edit' =
        effectiveMode === 'plan' ? 'agent' : effectiveMode;
      const planModeDirective =
        effectiveMode === 'plan'
          ? '[PLANNING MODE — READ-ONLY: Inspect files/terminal without editing workspace files. Draft a concrete step-by-step Implementation Plan (including verification commands) and publish it with `artifact_write` (`implementation_plan.md`).]'
          : '';
      const imageContextNote =
        attachedImages && attachedImages.length > 0
          ? `[Attached screenshot(s): ${attachedImages
              .map((i) => `${i.name} (${i.mimeType}, ${Math.max(1, Math.round(i.sizeBytes / 1024))} KB)`)
              .join(', ')}]`
          : '';
      const promptWithContext = [
        planModeDirective,
        extraBlocks.join('\n\n'),
        imageContextNote,
        text,
      ]
        .filter(Boolean)
        .join('\n\n');

      const finalizePlanArtifactIfNeeded = (
        replyText: string,
        alreadyPublishedCount: number
      ): string | null => {
        if (effectiveMode !== 'plan' || alreadyPublishedCount > 0 || replyText.trim().length < 48) {
          return null;
        }
        const art = upsertArtifact('implementation_plan.md', 'Implementation Plan', replyText.trim());
        openArtifactInInspector(art.id);
        return art.name;
      };

      const notifyTurnCompleteIfAway = (summaryText: string) => {
        if (centerViewRef.current !== 'agent') {
          pushToast('Agent finished', 'success', summaryText.slice(0, 72));
        }
      };

      // Path 0b: Native 40-Layer Pure-Integer UORQ40 (WASM SIMD128 + OPFS SyncAccessHandle)
      if (isUorQ40) {
        try {
          if (!uorQ40ClientRef.current || !uorq40Loaded) {
            throw new Error(
              'No UORQ40 model is loaded. Open Settings → Models to download or boot from OPFS.'
            );
          }
          const maxTokensNum =
            maxOutputTokens === 'auto'
              ? 192
              : Math.min(1024, Math.max(16, Number(maxOutputTokens) || 160));
          const history: Qwen4ChatMessage[] = priorHistory
            .filter((m) => (m.role === 'user' || m.role === 'assistant') && m.content.trim().length > 0)
            .slice(-8)
            .map((m) => ({ role: m.role, content: m.content }));
          history.push({ role: 'user', content: text });

          let streamedText = '';
          const res = await uorQ40ClientRef.current.generate(
            history,
            { maxNewTokens: maxTokensNum },
            (piece, stats) => {
              streamedText += piece;
              updateAssistant((msg) => ({
                ...msg,
                content: streamedText,
                streamPhase: 'streaming',
                streamStats: {
                  elapsedMs: Math.max(1, Math.round(stats.elapsedMs)),
                  streamedTokens: stats.tokensGenerated,
                  streamTokPerSec: stats.tokensPerSec,
                  d11IngestTokPerSec: stats.tokensPerSec,
                  d11ComputeUs: Math.round(stats.elapsedMs * 1000),
                  modelName: uorq40Loaded.name,
                },
              }));
            },
            (pf) => {
              updateAssistant((msg) => ({
                ...msg,
                streamPhase: 'thinking',
                thoughtText: `Prefilling prompt in 40L WASM SIMD128: ${pf.done}/${pf.total} tokens…`,
              }));
            }
          );
          updateAssistant((msg) => ({
            ...msg,
            content: res.text || streamedText || '(empty response)',
            thoughtText: `UORQ40 ${uorq40Loaded.qsaMode} · ${res.promptTokens} prompt + ${res.tokensGenerated} gen tok (${res.stoppedReason})`,
            isStreaming: false,
            streamPhase: 'done',
            streamStats: {
              elapsedMs: Math.max(1, Math.round(res.elapsedMs)),
              streamedTokens: res.tokensGenerated,
              streamTokPerSec: res.tokensPerSec,
              d11IngestTokPerSec: res.tokensPerSec,
              d11ComputeUs: Math.round(res.elapsedMs * 1000),
              modelName: uorq40Loaded.name,
            },
          }));
          setActiveStreamPhase('done');
        } catch (err: unknown) {
          const message = err instanceof Error ? err.message : 'UORQ40 inference error.';
          updateAssistant((msg) => ({
            ...msg,
            content: message,
            isError: true,
            isStreaming: false,
            streamPhase: 'done',
          }));
          setActiveStreamPhase('done');
        } finally {
          setIsGenerating(false);
        }
        return;
      }

      // Path 0a: Native UOR-R4 `.uor-lut` (v2–v10) off-thread Worker execution + unified multi-round tool loop
      if (isNativeUorl) {
        const abortController = new AbortController();
        nativeUorlAbortRef.current = abortController;
        try {
          if (!activeNativeUorl) {
            throw new Error(
              'No native `.uor-lut` model is currently loaded. Open Settings → Models to load or boot a `.uor-lut` binary.'
            );
          }
          setActiveStreamPhase('streaming');
          const maxTokensNum =
            maxOutputTokens === 'auto'
              ? 192
              : Math.min(2048, Math.max(16, Number(maxOutputTokens) || 128));
          const nativeToolCapable =
            effectiveMode !== 'ask' &&
            (activeNativeUorl.dModel ?? 0) >= 512 &&
            (activeNativeUorl.vocabSize ?? 0) >= 4096;
          const nativeSystemHeader = nativeToolCapable
            ? buildConvertedAgentSystemPrompt({
                modelId: activeNativeUorl.filename,
                backend: 'native-wasm',
                mode: harnessMode,
                allowOnlineTools,
                enabledTools,
                mcpTools: activeMcpTools,
                activeFile: activeFile ? { path: activeFile.path, content: activeFile.content } : null,
                filePaths: files.map((f) => f.path),
                activeGithubRepo: githubConnection.activeRepo?.repo ?? null,
                localFolderName,
              })
            : '';

          let roundPrompt = nativeToolCapable
            ? `${nativeSystemHeader}\n\nUser: ${promptWithContext}\nAssistant:`
            : promptWithContext;
          const mcpToolNames = activeMcpTools.map((t) => t.qualifiedName);
          let accumToolLogs: StudioToolCallLog[] = [];
          let latestFocusLabel: string | undefined;
          let pendingAskQuestionFence: string | undefined;
          let latestTaskSteps: AgentTaskStep[] | undefined = initialSeededSteps
            ? initialSeededSteps.map((s) => ({ ...s }))
            : undefined;
          let publishedArtifactNames: string[] = [];
          let accumVisuals: ChatInlineVisual[] = [];
          let latestProposedEdit: ProposedCodeEdit | undefined;
          let currentWorkingFiles = [...files];
          const seenNativeToolSigs = new Set<string>();
          let finalNativeResult = null as Awaited<ReturnType<typeof generateNativeUorlReply>> | null;
          let finalDisplayText = '';
          const MAX_NATIVE_ROUNDS = effectiveMode === 'ask' ? 1 : 4;

          for (let round = 0; round < MAX_NATIVE_ROUNDS; round++) {
            if (abortController.signal.aborted) break;
            let streamedText = '';
            const roundResult = await generateNativeUorlReply(activeNativeUorl, roundPrompt, {
              maxNewTokens: maxTokensNum,
              rawPrompt: round > 0 || nativeToolCapable,
              fastExitStage3A: uorlh2Stage3AFast,
              signal: abortController.signal,
              onToken: (piece, stats) => {
                streamedText += piece;
                if (stats.headBetaQ8) {
                  setNativeHeadTelemetry({
                    headBetaQ8: stats.headBetaQ8,
                    headMemRms: stats.headMemRms ?? [],
                  });
                }
                updateAssistant((msg) => ({
                  ...msg,
                  content: streamedText,
                  streamPhase: 'streaming',
                  streamStats: {
                    elapsedMs: Math.max(1, Math.round(stats.elapsedMs)),
                    streamedTokens: stats.tokensGenerated,
                    streamTokPerSec: stats.tokensPerSec,
                    d11IngestTokPerSec: stats.tokensPerSec,
                    d11ComputeUs: Math.round(stats.elapsedMs * 1000),
                    modelName: activeNativeUorl.filename,
                  },
                }));
              },
            });

            finalNativeResult = roundResult;
            if (roundResult.headBetaQ8) {
              setNativeHeadTelemetry({
                headBetaQ8: roundResult.headBetaQ8,
                headMemRms: roundResult.headMemRms ?? [],
              });
            }
            recordFullTurnTrace(roundResult.trace);
            recordTraceToServer(roundResult.trace);

            const parsed =
              effectiveMode !== 'ask'
                ? parseAgentToolCalls(roundResult.text, mcpToolNames)
                : { calls: [], cleanText: roundResult.text };

            if (parsed.calls.length === 0 || round === MAX_NATIVE_ROUNDS - 1) {
              finalDisplayText = parsed.cleanText || roundResult.text;
              break;
            }

            const xmlResponses: string[] = [];
            for (const call of parsed.calls.slice(0, 4)) {
              const callSig = `${call.name}:${JSON.stringify(call.arguments)}`;
              if (seenNativeToolSigs.has(callSig)) {
                xmlResponses.push(
                  `<tool_response name="${call.name}" ok="false">\nDuplicate tool call skipped.\n</tool_response>`
                );
                continue;
              }
              seenNativeToolSigs.add(callSig);
              setActiveStreamPhase('tool');
              updateAssistant((msg) => ({
                ...msg,
                streamPhase: 'tool',
                activeToolName: call.name,
              }));
              const execRes = await executeAgentTool(call, {
                currentFiles: currentWorkingFiles,
                readOnlyPlanMode: effectiveMode === 'plan',
              });
              if (execRes.nextFiles) currentWorkingFiles = execRes.nextFiles;
              accumToolLogs = [...accumToolLogs, execRes.log];
              setRecentToolCalls((prev) => [execRes.log, ...prev].slice(0, 16));
              if (execRes.taskSteps && execRes.taskSteps.length > 0) {
                latestTaskSteps = execRes.taskSteps;
                syncActivePlanSteps(latestTaskSteps);
              } else if (latestTaskSteps && latestTaskSteps.length > 0 && call.name !== 'task_plan') {
                latestTaskSteps = advanceTaskStepsForTool(
                  latestTaskSteps,
                  call.name,
                  execRes.log.ok
                );
                syncActivePlanSteps(latestTaskSteps);
              }
              if (execRes.artifact && !publishedArtifactNames.includes(execRes.artifact.name)) {
                publishedArtifactNames = [...publishedArtifactNames, execRes.artifact.name];
              }
              if (execRes.visuals && execRes.visuals.length > 0) {
                for (const vis of execRes.visuals) {
                  if (!publishedArtifactNames.includes(vis.name)) {
                    publishedArtifactNames = [...publishedArtifactNames, vis.name];
                  }
                  const idx = accumVisuals.findIndex((v) => v.name === vis.name);
                  if (idx >= 0) accumVisuals[idx] = vis;
                  else accumVisuals = [...accumVisuals, vis];
                }
              }
              if (execRes.edit) latestProposedEdit = execRes.edit;
              if (execRes.focusLabel) latestFocusLabel = execRes.focusLabel;
              if (execRes.askQuestionFence) pendingAskQuestionFence = execRes.askQuestionFence;

              updateAssistant((msg) => ({
                ...msg,
                toolCalls: accumToolLogs,
                taskSteps: isExecutingPlanTurn ? undefined : latestTaskSteps,
                focusLabel: latestFocusLabel ?? msg.focusLabel,
                artifactNames: publishedArtifactNames,
                inlineVisuals: accumVisuals.length > 0 ? accumVisuals : undefined,
                proposedEdit: latestProposedEdit,
                activeToolName: undefined,
              }));
              xmlResponses.push(
                `<tool_response name="${call.name}" ok="${execRes.log.ok}">\n${execRes.log.output}\n</tool_response>`
              );
            }

            if (pendingAskQuestionFence) {
              finalDisplayText = [finalDisplayText.trim(), pendingAskQuestionFence]
                .filter(Boolean)
                .join('\n\n');
              break;
            }

            if (accumToolLogs.length > 0) {
              setActiveStreamPhase('streaming');
              roundPrompt = `${roundPrompt}${roundResult.text}\n${xmlResponses.join('\n')}\nAssistant:`;
            }
          }

          if (finalNativeResult) {
            let finalContent =
              finalDisplayText.trim() ||
              (accumToolLogs.length > 0
                ? accumToolLogs.map((l) => `**${l.name}**:\n\`\`\`\n${l.output}\n\`\`\``).join('\n\n')
                : finalNativeResult.text);
            if (pendingAskQuestionFence && !finalContent.includes('```ask_question')) {
              finalContent = `${finalContent}\n\n${pendingAskQuestionFence}`.trim();
            }
            updateAssistant((msg) => ({
              ...msg,
              content: finalContent,
              toolCalls: accumToolLogs.length > 0 ? accumToolLogs : msg.toolCalls,
              taskSteps: isExecutingPlanTurn ? undefined : latestTaskSteps ?? msg.taskSteps,
              artifactNames:
                publishedArtifactNames.length > 0 ? publishedArtifactNames : msg.artifactNames,
              inlineVisuals: accumVisuals.length > 0 ? accumVisuals : msg.inlineVisuals,
              proposedEdit: latestProposedEdit ?? msg.proposedEdit,
              engineLabel: finalNativeResult.backendLabel,
              isStreaming: false,
              streamPhase: 'done',
              streamStats: {
                elapsedMs: Math.max(1, Math.round(finalNativeResult.elapsedMs)),
                streamedTokens: finalNativeResult.completionTokens,
                streamTokPerSec: finalNativeResult.tokensPerSec,
                d11IngestTokPerSec: finalNativeResult.prefillTokensPerSec,
                d11ComputeUs: Math.round(finalNativeResult.elapsedMs * 1000),
                modelName: activeNativeUorl.filename,
              },
            }));
            setPulseCounter((c) => c + 1);
            setActiveStreamPhase('done');
            notifyTurnCompleteIfAway(finalContent);
          }
        } catch (err: unknown) {
          const message = err instanceof Error ? err.message : 'Native UORL inference error.';
          updateAssistant((msg) => ({
            ...msg,
            content: message,
            isError: true,
            isStreaming: false,
            streamPhase: 'done',
          }));
          setActiveStreamPhase('done');
        } finally {
          nativeUorlAbortRef.current = null;
          setIsGenerating(false);
        }
        return;
      }

      // Path 0: Direct browser fetch to user's saved keyless OpenAI-compatible endpoint WITH full multi-round non-Google tool calling
      if (isBrowserEndpoint) {
        try {
          const matchedProfile =
            (harnessTarget.endpointId
              ? endpointProfiles.find((p) => p.id === harnessTarget.endpointId)
              : undefined) ??
            (harnessTarget.baseUrl
              ? endpointProfiles.find((p) => p.baseUrl === harnessTarget.baseUrl)
              : undefined) ??
            endpointProfiles.find((p) => p.models.includes(harnessTarget.model));
          const resolvedBaseUrl = harnessTarget.baseUrl || matchedProfile?.baseUrl || '';
          if (!resolvedBaseUrl.trim()) {
            throw new Error('No local endpoint URL configured for this model.');
          }
          const chatUrl = normalizeBrowserEndpointUrl(resolvedBaseUrl, '/chat/completions');
          const attachedTotalChars = attached.reduce((s, f) => s + f.content.length, 0);
          const contextSnippet =
            attachedTotalChars > 8000
              ? formatRetrievedChunksForPrompt(
                  retrieveRelevantFileChunks(attached, text, { maxChunks: 6, maxTotalChars: 6000 })
                )
              : formatAttachedFilesForPrompt(attached, 12000);

          const systemContent =
            buildConvertedAgentSystemPrompt({
              modelId: harnessTarget.model,
              backend: 'browser-endpoint',
              mode: harnessMode,
              allowOnlineTools,
              enabledTools,
              mcpTools: activeMcpTools,
              activeFile: activeFile ? { path: activeFile.path, content: activeFile.content } : null,
              filePaths: files.map((f) => f.path),
              activeGithubRepo: githubConnection.activeRepo?.repo ?? null,
              localFolderName,
            }) +
            customInstructionsBlock +
            (projectRulesContext ? `\n\n${projectRulesContext}` : '') +
            (activeSkillsContext ? `\n\n${activeSkillsContext}` : '') +
            (contextSnippet ? `\n\n${contextSnippet}` : '');

          const endpointPrefix = buildPrefixStableMessages({
            systemPrompt: systemContent,
            priorTurns: priorHistory
              .filter((m) => !m.isError && m.content.trim().length > 0)
              .map((m) => ({
                role: m.role,
                content: m.content,
                modelPrompt: m.modelPrompt,
                toolSummary:
                  m.role === 'assistant' ? summarizeTurnToolsForMemory(m.toolCalls) : undefined,
              })),
            currentUserContent: promptWithContext,
            maxPromptChars: 14000,
            pinnedMemory: pinnedMemoryBySessionRef.current[activeSessionId] ?? null,
            maxTurnChars: 2400,
            keepRecentTurnsOnCompact: 6,
          });
          pinnedMemoryBySessionRef.current[activeSessionId] = endpointPrefix.nextPinnedMemory;
          updateUser((msg) => ({ ...msg, modelPrompt: promptWithContext }));

          const endpointMessages: Array<Record<string, unknown>> = endpointPrefix.messages.map(
            (m, idx) => {
              if (
                attachedImages &&
                attachedImages.length > 0 &&
                idx === endpointPrefix.messages.length - 1 &&
                m.role === 'user'
              ) {
                return {
                  role: m.role,
                  content: [
                    { type: 'text', text: m.content },
                    ...attachedImages.map((img) => ({
                      type: 'image_url',
                      image_url: { url: img.dataUrl },
                    })),
                  ],
                };
              }
              return { role: m.role, content: m.content };
            }
          );

          const openAiTools =
            effectiveMode === 'ask'
              ? []
              : buildOpenAiToolSchemas(enabledTools, allowOnlineTools, activeMcpTools);

          let accumToolLogs: StudioToolCallLog[] = [];
          let latestFocusLabel: string | undefined;
          let pendingAskQuestionFence: string | undefined;
          let latestTaskSteps: AgentTaskStep[] | undefined = initialSeededSteps
            ? initialSeededSteps.map((s) => ({ ...s }))
            : undefined;
          let publishedArtifactNames: string[] = [];
          let accumVisuals: ChatInlineVisual[] = [];
          let latestProposedEdit: ProposedCodeEdit | undefined;
          let currentWorkingFiles = [...files];
          let replyText = '';
          let reasoningText = '';
          let stitchedContinuation = '';
          let lengthContinuations = 0;
          let nudgedShortAck = false;
          let endpointSupportsNativeTools = openAiTools.length > 0;
          const seenEndpointToolSigs = new Set<string>();
          const MAX_ROUNDS = effectiveMode === 'ask' ? 1 : 6;
          const resolvedEndpointMaxTokens = resolveEndpointMaxTokens(maxOutputTokens);

          const epAbort = new AbortController();
          endpointAbortRef.current = epAbort;

          for (let round = 0; round < MAX_ROUNDS; round++) {
            const isFinalSynthesisRound = round === MAX_ROUNDS - 1 && accumToolLogs.length > 0;
            const buildRequestBody = (includeTools: boolean) =>
              JSON.stringify({
                model: harnessTarget.model,
                messages: endpointMessages,
                ...(includeTools && !isFinalSynthesisRound && openAiTools.length > 0
                  ? { tools: openAiTools }
                  : {}),
                stream: true,
                max_tokens: resolvedEndpointMaxTokens,
                temperature: generationSettings.temperature,
                top_p: generationSettings.topP,
              });

            const endpointHeaders: Record<string, string> = {
              'Content-Type': 'application/json',
            };
            if (matchedProfile?.apiKey?.trim()) {
              endpointHeaders.Authorization = `Bearer ${matchedProfile.apiKey.trim()}`;
            }

            const roundTimeout = window.setTimeout(() => {
              epAbort.abort(new DOMException('Local endpoint request timed out', 'TimeoutError'));
            }, 120000);
            let res: Response;
            try {
              res = await fetch(chatUrl, {
                method: 'POST',
                headers: endpointHeaders,
                body: buildRequestBody(endpointSupportsNativeTools),
                signal: epAbort.signal,
              });

              // Automatic fallback for endpoints (e.g. Ollama DeepSeek-R1) that reject OpenAI `tools` JSON
              if (!res.ok && (res.status === 400 || res.status === 422) && endpointSupportsNativeTools) {
                endpointSupportsNativeTools = false;
                res = await fetch(chatUrl, {
                  method: 'POST',
                  headers: endpointHeaders,
                  body: buildRequestBody(false),
                  signal: epAbort.signal,
                });
              }
            } finally {
              window.clearTimeout(roundTimeout);
            }

            if (!res.ok) {
              const errText = (await res.text()).slice(0, 300);
              throw new Error(`Endpoint HTTP ${res.status}: ${errText}`);
            }

            let finishReason: string | null = null;
            let rawContent = '';
            let roundReasoning = '';
            let rawToolCalls: unknown = undefined;

            const contentType = (res.headers.get('content-type') || '').toLowerCase();
            if (contentType.includes('text/event-stream') && res.body) {
              const reader = res.body.getReader();
              const decoder = new TextDecoder();
              const acc = createOpenAiSseAccumulator();
              let lineBuffer = '';
              let lastFlushAt = 0;

              const flushStreamUi = (force = false) => {
                const now = performance.now();
                if (!force && now - lastFlushAt < 45) return;
                lastFlushAt = now;
                const split = splitModelThinkingOutput(acc.content, true);
                const combinedReasoning = [reasoningText, acc.reasoning, split.thoughtText]
                  .filter(Boolean)
                  .join('\n\n');
                const sanitizedStream = sanitizeAssistantToolStream(split.answerText, {
                  isStreaming: true,
                  allowTools: effectiveMode !== 'ask',
                });
                const visiblePreview = (
                  stitchedContinuation + sanitizedStream.displayText
                ).trim();
                const livePhase: 'thinking' | 'tool' | 'streaming' =
                  split.isThinking || (acc.reasoning.length > 0 && visiblePreview.length === 0)
                    ? 'thinking'
                    : sanitizedStream.isToolCallActive || acc.toolCallsByIndex.size > 0
                      ? 'tool'
                      : 'streaming';
                setActiveStreamPhase(livePhase);
                updateAssistant((msg) => ({
                  ...msg,
                  content: visiblePreview || (sanitizedStream.isToolCallActive ? '' : msg.content),
                  modelReasoning: combinedReasoning || msg.modelReasoning,
                  streamPhase: livePhase,
                  activeToolName: sanitizedStream.streamingToolName ?? msg.activeToolName,
                }));
              };

              while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                lineBuffer += decoder.decode(value, { stream: true });
                const lines = lineBuffer.split(/\r?\n/);
                lineBuffer = lines.pop() ?? '';
                let sawDone = false;
                for (const line of lines) {
                  const deltaRes = applyOpenAiSseLine(acc, line);
                  if (deltaRes.contentDelta || deltaRes.reasoningDelta) {
                    flushStreamUi(false);
                  }
                  if (deltaRes.done) {
                    sawDone = true;
                    break;
                  }
                }
                if (sawDone) break;
              }
              if (lineBuffer.trim()) {
                applyOpenAiSseLine(acc, lineBuffer);
              }
              flushStreamUi(true);
              rawContent = acc.content;
              roundReasoning = acc.reasoning;
              finishReason = acc.finishReason;
              const streamedTools = getAccumulatedOpenAiToolCalls(acc);
              if (streamedTools.length > 0) {
                rawToolCalls = streamedTools;
              }
            } else {
              // Fallback for non-streaming endpoints that ignore `stream: true`
              const data = (await res.json()) as {
                choices?: Array<{
                  finish_reason?: string | null;
                  message?: {
                    content?: string | null;
                    reasoning_content?: string;
                    tool_calls?: unknown;
                  };
                }>;
              };
              const choice = data.choices?.[0];
              finishReason = choice?.finish_reason ?? null;
              rawContent = typeof choice?.message?.content === 'string' ? choice.message.content : '';
              roundReasoning = choice?.message?.reasoning_content ?? '';
              rawToolCalls = choice?.message?.tool_calls;
            }

            const endpointThoughtSplit = splitModelThinkingOutput(rawContent, false);
            if (roundReasoning) {
              reasoningText = reasoningText
                ? `${reasoningText}\n\n${roundReasoning}`
                : roundReasoning;
            }
            if (endpointThoughtSplit.thoughtText) {
              reasoningText = reasoningText
                ? `${reasoningText}\n\n${endpointThoughtSplit.thoughtText}`
                : endpointThoughtSplit.thoughtText;
            }

            const visibleRawContent = endpointThoughtSplit.answerText;
            const mcpToolNames = activeMcpTools.map((t) => t.qualifiedName);
            const nativeCalls = parseOpenAiToolCalls(rawToolCalls, mcpToolNames);
            const xmlParsed = parseAgentToolCalls(visibleRawContent, mcpToolNames);
            const implicitCalls =
              nativeCalls.length === 0 &&
              xmlParsed.calls.length === 0 &&
              effectiveMode !== 'ask' &&
              round === 0
                ? extractImplicitShellToolCalls(
                    xmlParsed.cleanText || visibleRawContent,
                    text,
                    currentWorkingFiles.map((f) => f.path)
                  )
                : [];
            const roundCalls =
              nativeCalls.length > 0
                ? nativeCalls
                : xmlParsed.calls.length > 0
                  ? xmlParsed.calls
                  : implicitCalls;

            if (roundCalls.length === 0) {
              const candidateText = xmlParsed.cleanText || visibleRawContent;

              // If the endpoint hit max_tokens mid-response in Auto mode, seamlessly continue up to 2 times
              if (
                finishReason === 'length' &&
                maxOutputTokens === 'auto' &&
                lengthContinuations < 2 &&
                candidateText.trim().length > 0
              ) {
                stitchedContinuation += candidateText;
                lengthContinuations++;
                endpointMessages.push({ role: 'assistant', content: candidateText });
                endpointMessages.push({
                  role: 'user',
                  content:
                    'Continue directly from where you stopped without repeating anything.',
                });
                updateAssistant((msg) => ({
                  ...msg,
                  content: stitchedContinuation,
                  streamPhase: 'streaming',
                }));
                continue;
              }

              // Recover immediately if the model only emitted a brief "ok" acknowledgment without acting
              if (
                !nudgedShortAck &&
                round < MAX_ROUNDS - 1 &&
                isPrematureAckOnly(candidateText, text, accumToolLogs.length)
              ) {
                nudgedShortAck = true;
                endpointMessages.push({ role: 'assistant', content: candidateText });
                endpointMessages.push({
                  role: 'user',
                  content:
                    'Please go ahead and complete the request directly (use tools if needed or provide the full answer now).',
                });
                continue;
              }

              const combined = (stitchedContinuation + candidateText).trim();
              replyText =
                combined ||
                (accumToolLogs.length > 0
                  ? accumToolLogs
                      .map((l) => `**${l.name}**:\n\`\`\`\n${l.output}\n\`\`\``)
                      .join('\n\n')
                  : '');
              break;
            }

            if (nativeCalls.length > 0) {
              endpointMessages.push({
                role: 'assistant',
                content: rawContent || null,
                tool_calls: rawToolCalls,
              });
            } else {
              endpointMessages.push({ role: 'assistant', content: rawContent });
            }

            const xmlResponses: string[] = [];
            const nativeResultById = new Map<string, string>();
            for (const call of roundCalls.slice(0, 4)) {
              const callSig = `${call.name}:${JSON.stringify(call.arguments)}`;
              if (seenEndpointToolSigs.has(callSig)) {
                const dupMsg = `Duplicate tool call skipped—do not repeat ${call.name} with identical arguments. Continue to the next step or final answer.`;
                if (nativeCalls.length > 0 && call.id) {
                  nativeResultById.set(call.id, dupMsg);
                  endpointMessages.push({
                    role: 'tool',
                    tool_call_id: call.id,
                    content: dupMsg,
                  });
                } else {
                  xmlResponses.push(
                    `<tool_response name="${call.name}" ok="false">\n${dupMsg}\n</tool_response>`
                  );
                }
                continue;
              }
              seenEndpointToolSigs.add(callSig);

              setActiveStreamPhase('tool');
              updateAssistant((msg) => ({
                ...msg,
                streamPhase: 'tool',
                activeToolName: call.name,
              }));
              const execRes = await executeAgentTool(call, {
                currentFiles: currentWorkingFiles,
                readOnlyPlanMode: effectiveMode === 'plan',
              });
              if (execRes.nextFiles) currentWorkingFiles = execRes.nextFiles;
              accumToolLogs = [...accumToolLogs, execRes.log];
              setRecentToolCalls((prev) => [execRes.log, ...prev].slice(0, 16));
              if (execRes.taskSteps && execRes.taskSteps.length > 0) {
                latestTaskSteps = execRes.taskSteps;
                syncActivePlanSteps(latestTaskSteps);
              } else if (latestTaskSteps && latestTaskSteps.length > 0 && call.name !== 'task_plan') {
                latestTaskSteps = advanceTaskStepsForTool(
                  latestTaskSteps,
                  call.name,
                  execRes.log.ok
                );
                syncActivePlanSteps(latestTaskSteps);
              }
              if (execRes.artifact && !publishedArtifactNames.includes(execRes.artifact.name)) {
                publishedArtifactNames = [...publishedArtifactNames, execRes.artifact.name];
              }
              if (execRes.visuals && execRes.visuals.length > 0) {
                for (const vis of execRes.visuals) {
                  if (!publishedArtifactNames.includes(vis.name)) {
                    publishedArtifactNames = [...publishedArtifactNames, vis.name];
                  }
                  const idx = accumVisuals.findIndex((v) => v.name === vis.name);
                  if (idx >= 0) accumVisuals[idx] = vis;
                  else accumVisuals = [...accumVisuals, vis];
                }
              }
              if (execRes.edit) latestProposedEdit = execRes.edit;
              if (execRes.focusLabel) latestFocusLabel = execRes.focusLabel;
              if (execRes.askQuestionFence) pendingAskQuestionFence = execRes.askQuestionFence;

              updateAssistant((msg) => ({
                ...msg,
                toolCalls: accumToolLogs,
                taskSteps: isExecutingPlanTurn ? undefined : latestTaskSteps,
                focusLabel: latestFocusLabel ?? msg.focusLabel,
                artifactNames: publishedArtifactNames,
                inlineVisuals: accumVisuals.length > 0 ? accumVisuals : undefined,
                proposedEdit: latestProposedEdit,
                activeToolName: undefined,
              }));

              if (nativeCalls.length > 0 && call.id) {
                nativeResultById.set(call.id, execRes.log.output);
                endpointMessages.push({
                  role: 'tool',
                  tool_call_id: call.id,
                  content: execRes.log.output,
                });
              } else {
                xmlResponses.push(
                  `<tool_response name="${call.name}" ok="${execRes.log.ok}">\n${execRes.log.output}\n</tool_response>`
                );
              }
            }

            // Guarantee OpenAI / Ollama / vLLM tool_call_id parity for any unknown or overflow calls
            if (nativeCalls.length > 0 && Array.isArray(rawToolCalls)) {
              for (const rawTc of rawToolCalls) {
                if (!rawTc || typeof rawTc !== 'object') continue;
                const tcId = (rawTc as { id?: unknown }).id;
                if (typeof tcId === 'string' && tcId && !nativeResultById.has(tcId)) {
                  const skipPayload = JSON.stringify({
                    ok: false,
                    error: 'Tool call skipped (unrecognized tool name or per-round cap reached).',
                  });
                  nativeResultById.set(tcId, skipPayload);
                  endpointMessages.push({
                    role: 'tool',
                    tool_call_id: tcId,
                    content: skipPayload,
                  });
                }
              }
            }

            if (xmlResponses.length > 0) {
              const hasFailedXml = xmlResponses.some((r) => r.includes('ok="false"'));
              endpointMessages.push({
                role: 'user',
                content: hasFailedXml
                  ? `${xmlResponses.join('\n')}\nOne or more tool calls returned ok="false". Inspect the error message, fix the tool name/arguments/syntax (remember: no sudo; no npm/cargo; use workspace_read before workspace_replace; use python_exec for Python and github_* for repo actions), and retry once or explain concisely.`
                  : `${xmlResponses.join('\n')}\nUse the tool results above to continue or provide a concise final answer.`,
              });
            }

            if (pendingAskQuestionFence) {
              if (!replyText.includes('```ask_question')) {
                replyText = [replyText.trim(), pendingAskQuestionFence].filter(Boolean).join('\n\n');
              }
              break;
            }

            // If tools executed on the very last round, summarize results cleanly instead of dropping them
            if (round === MAX_ROUNDS - 1 && !replyText) {
              replyText =
                buildDeterministicToolFallbackSummary({
                  executedLogs: accumToolLogs,
                  publishedArtifactNames,
                  taskSteps: latestTaskSteps,
                }) ||
                accumToolLogs
                  .map((l) => `**${l.name}**:\n\`\`\`\n${l.output}\n\`\`\``)
                  .join('\n\n');
            }
          }

          if (!replyText) {
            throw new Error('Endpoint returned an empty completion.');
          }

          const live = GLOBAL_UOR_RUNTIME.ingestStreamChunkLive(replyText, 'distill');
          const traceReport = GLOBAL_UOR_RUNTIME.runD11ForwardPass(replyText.slice(0, 256));
          const elapsedMs = Math.max(1, Math.round(performance.now() - turnStartMs));

          const endpointTokens: FullTurnTokenInput[] = [
            ...tokenizeTextForAudit(text, 36).map((t) => ({
              phase: 'ingest' as const,
              tokenId: t.tokenId,
              piece: t.piece,
              prob: 1,
              entropyBits: 0,
            })),
            ...(reasoningText
              ? tokenizeTextForAudit(reasoningText, 48).map((t) => ({
                  phase: 'thought' as const,
                  tokenId: t.tokenId,
                  piece: t.piece,
                }))
              : []),
            ...accumToolLogs.map((l, idx) => ({
              phase: 'tool' as const,
              tokenId: 40000 + idx,
              piece: `${l.name}()`,
              toolName: l.name,
            })),
            ...tokenizeTextForAudit(replyText, 72).map((t) => ({
              phase: 'answer' as const,
              tokenId: t.tokenId,
              piece: t.piece,
            })),
          ];
          const fullEndpointTrace = buildFullTurnOtelTrace({
            promptSummary: text.slice(0, 96),
            totalDurationUs: elapsedMs * 1000,
            tokens: endpointTokens,
            toolSpans: accumToolLogs.map((l) => ({
              name: l.name,
              ok: l.ok,
              durationMs: 2,
              summary: l.output.slice(0, 140),
            })),
            provenance: {
              promptText: text,
              modelId: harnessTarget.model,
              backend: 'browser-endpoint',
              promptTokens: Math.max(1, Math.ceil(text.length / 4)),
              kvCachedTokens: 0,
              attachedFiles: attachedPaths,
              ragChunks: [],
              activeSkills: installedSkills.filter((s) => s.enabled).map((s) => s.name),
              thinkingBudgetTokens: 0,
              totalToolCalls: accumToolLogs.length,
            },
          });
          recordFullTurnTrace(fullEndpointTrace);
          recordTraceToServer(fullEndpointTrace);

          setManifold(traceReport.manifold);
          setLiveBackdropTokens(live.events.slice(-16));
          setPulseCounter((c) => c + 1);
          const autoPlanName = finalizePlanArtifactIfNeeded(
            replyText,
            publishedArtifactNames.length
          );
          if (autoPlanName) {
            publishedArtifactNames = [...publishedArtifactNames, autoPlanName];
            updateAssistant((msg) => ({ ...msg, artifactNames: publishedArtifactNames }));
          }
          notifyTurnCompleteIfAway(replyText);

          const thoughtSummary = [
            `Direct browser request -> ${harnessTarget.model} (${accumToolLogs.length} tool calls)`,
            `Root κ: ${traceReport.trace.rootKappa}`,
          ].join('\n');

          const settledEndpointSteps = finalizeTurnTaskSteps(latestTaskSteps, {
            ok: true,
            executedActionTools: accumToolLogs.filter((l) => l.name !== 'task_plan').length,
            planOnlyMode: effectiveMode === 'plan',
          });
          latestTaskSteps = settledEndpointSteps;
          syncActivePlanSteps(settledEndpointSteps);

          updateAssistant((msg) => ({
            ...msg,
            content: replyText,
            thoughtText: thoughtSummary,
            modelReasoning: reasoningText.trim() || undefined,
            toolCalls: accumToolLogs,
            taskSteps: isExecutingPlanTurn ? undefined : settledEndpointSteps,
            artifactNames: publishedArtifactNames,
            inlineVisuals: accumVisuals.length > 0 ? accumVisuals : undefined,
            proposedEdit: latestProposedEdit,
            stepReport: traceReport,
            liveTokens: live.events.slice(-24),
            isStreaming: false,
            streamPhase: 'done',
            activeToolName: undefined,
            streamStats: {
              elapsedMs,
              streamedTokens: live.events.length,
              streamTokPerSec: live.d11TokensPerSec,
              d11IngestTokPerSec: live.d11TokensPerSec,
              d11ComputeUs: live.d11ComputeUs,
              modelName: harnessTarget.model,
            },
          }));
          setActiveStreamPhase('done');
        } catch (err) {
          const message = err instanceof Error ? err.message : 'Local endpoint request failed.';
          if (isExecutingPlanTurn) {
            syncActivePlanSteps(
              finalizeTurnTaskSteps(activePlanInfoRef.current.steps, {
                ok: false,
                aborted: /abort/i.test(message),
                executedActionTools: 0,
              })
            );
          }
          updateAssistant((msg) => ({
            ...msg,
            content: message,
            taskSteps: isExecutingPlanTurn
              ? undefined
              : finalizeTurnTaskSteps(msg.taskSteps, {
                  ok: false,
                  aborted: /abort/i.test(message),
                  executedActionTools: msg.toolCalls?.filter((l) => l.name !== 'task_plan').length ?? 0,
                }),
            isError: true,
            isStreaming: false,
            streamPhase: 'done',
            activeToolName: undefined,
          }));
          setActiveStreamPhase('done');
        } finally {
          endpointAbortRef.current = null;
          setIsGenerating(false);
        }
        return;
      }

      // Path 1: Loaded Converted Open-Weights .uor-r4 Model (Qwen2.5-1.5B or Gemma-4 E4B)
      if (useConverted && convertedStatus.config) {
        try {
          const cfg = convertedStatus.config;
          const backendId = convertedStatus.backend ?? 'wasm-popcnt-4x';
          const wantsCodeContext = shouldInjectWorkspaceContext({
            text,
            mode: harnessMode,
            attachedCount: attachedPaths.length,
          });
          const attachedTotalChars = attached.reduce((s, f) => s + f.content.length, 0);
          const attachedSnippet =
            attachedTotalChars > 2000
              ? formatRetrievedChunksForPrompt(
                  retrieveRelevantFileChunks(attached, text, { maxChunks: 4, maxTotalChars: 2200 })
                )
              : formatAttachedFilesForPrompt(attached, 2000);
          const priorHadToolsOrAttachments = priorHistory.some(
            (m) =>
              (m.toolCalls && m.toolCalls.length > 0) ||
              (m.attachedPaths && m.attachedPaths.length > 0)
          );
          const priorPythonCodeToRun =
            effectiveMode !== 'ask' &&
            Boolean(enabledTools.python_exec) &&
            isFollowupRunPriorCodeRequest(text)
              ? extractLastAssistantPythonCode(priorHistory)
              : null;
          const useLightCasual = shouldUseLightCasualPrompt({
            text,
            mode: harnessMode,
            attachedCount: attachedPaths.length,
            allowOnlineTools,
            priorHadToolsOrAttachments:
              priorHadToolsOrAttachments || Boolean(priorPythonCodeToRun),
          });
          // Use lightweight conversational prompt for pure casual chat so tool schemas do not
          // provoke inappropriate tool calls; switch seamlessly to full Agent schema when tools apply.
          const systemPrompt =
            (useLightCasual
              ? buildConvertedCasualSystemPrompt({ modelId: cfg.modelId })
              : buildConvertedAgentSystemPrompt({
                  modelId: cfg.modelId,
                  backend: backendId,
                  mode: harnessMode,
                  allowOnlineTools,
                  enabledTools,
                  mcpTools: activeMcpTools,
                  activeFile: null,
                  filePaths: undefined,
                  activeGithubRepo: githubConnection.activeRepo?.repo ?? null,
                  localFolderName,
                })) + customInstructionsBlock;

          const askModeRetrievedSnippet =
            wantsCodeContext &&
            effectiveMode === 'ask' &&
            attached.length === 0 &&
            files.length > 0
              ? formatRetrievedChunksForPrompt(
                  retrieveRelevantFileChunks(files, text, {
                    maxChunks: 2,
                    maxTotalChars: 620,
                  })
                )
              : undefined;

          // Inject static workspace file lists / project rules at most ONCE per session prefix
          // so follow-up turns stay tiny and preserve the live GPU KV cache.
          const workspaceAlreadyInPrefix = priorHistory.some(
            (m) =>
              m.role === 'user' &&
              Boolean(
                m.modelPrompt &&
                  (m.modelPrompt.includes('Workspace files:') ||
                    m.modelPrompt.includes('Project rules:') ||
                    m.modelPrompt !== m.content)
              )
          );
          const needsDynamicContext =
            (!workspaceAlreadyInPrefix && wantsCodeContext) ||
            attached.length > 0 ||
            Boolean(askModeRetrievedSnippet);

          const dynamicContextLines = needsDynamicContext
            ? buildLocalDynamicContextLines({
                text,
                mode: harnessMode,
                wantsCodeContext: workspaceAlreadyInPrefix ? false : wantsCodeContext,
                projectRulesContext: workspaceAlreadyInPrefix ? '' : projectRulesContext,
                activeSkillsContext: workspaceAlreadyInPrefix ? '' : activeSkillsContext,
                activeMcpTools: workspaceAlreadyInPrefix ? [] : activeMcpTools,
                localFolderName: workspaceAlreadyInPrefix ? null : localFolderName,
                activeGithubRepo: workspaceAlreadyInPrefix
                  ? null
                  : (githubConnection.activeRepo?.repo ?? null),
                filePaths: workspaceAlreadyInPrefix ? [] : files.map((f) => f.path),
                attachedCount: attached.length,
                attachedSnippet,
                askModeRetrievedSnippet,
                activeFile: workspaceAlreadyInPrefix ? null : activeFile,
              })
            : [];

          const userPromptWithFiles =
            dynamicContextLines.length > 0
              ? `${dynamicContextLines.join('\n')}\n\nUser request:\n${promptWithContext}`
              : promptWithContext;

          const MAX_AGENT_ROUNDS = effectiveMode === 'ask' ? 3 : 6;
          // Match the WebGPU WGSL workgroup KV cap (3072) and the worker's 0.35 output reserve
          // so watermark compaction happens cleanly in one step BEFORE fitMessagesToCacheBudget
          // ever slides the window and invalidates the cached KV prefix.
          const localCacheWindow = resolveLocalKvCacheWindow(cfg);
          const resolvedLocalMaxTokens = resolveLocalMaxNewTokens(
            maxOutputTokens,
            localCacheWindow
          );
          const workerReservedOutput = Math.min(
            resolvedLocalMaxTokens,
            Math.max(256, Math.floor(localCacheWindow * 0.35))
          );
          const workerMaxPrompt = Math.max(256, localCacheWindow - workerReservedOutput - 4);
          const promptTokenBudget = Math.max(480, Math.floor(workerMaxPrompt * 0.8));
          const localPrefix = buildPrefixStableMessages({
            systemPrompt,
            priorTurns: priorHistory
              .filter((m) => !m.isError && m.content.trim().length > 0)
              .map((m) => ({
                role: m.role,
                content: m.content,
                modelPrompt: m.modelPrompt,
                modelRawReply: m.role === 'assistant' ? m.modelRawReply : undefined,
                toolSummary:
                  m.role === 'assistant' ? summarizeTurnToolsForMemory(m.toolCalls) : undefined,
              })),
            currentUserContent: userPromptWithFiles,
            maxPromptChars: Math.round(promptTokenBudget * 3.1),
            pinnedMemory: pinnedMemoryBySessionRef.current[activeSessionId] ?? null,
            maxTurnChars: 1800,
            keepRecentTurnsOnCompact: 4,
          });
          pinnedMemoryBySessionRef.current[activeSessionId] = localPrefix.nextPinnedMemory;
          updateUser((msg) => ({ ...msg, modelPrompt: userPromptWithFiles }));

          const chatHistory: ChatTurnMessage[] = localPrefix.messages.map((m) => ({
            role: m.role,
            content: m.content,
          }));

          const backendLabel =
            backendId === 'webgpu-popcnt' ? 'WebGPU countOneBits' : 'WASM SIMD128 1024-bit';
          const thoughtHeader = `${cfg.modelId.split('/').pop()} · ${cfg.numPlanes}-plane Z/256Z · ${backendLabel}`;

          updateAssistant((msg) => ({
            ...msg,
            thoughtText: `${thoughtHeader}\nPrefilling KV cache…`,
            streamPhase: 'thinking',
          }));

          let latestFocusLabel: string | undefined;
          let pendingAskQuestionFence: string | undefined;
          let latestTaskSteps: AgentTaskStep[] | undefined = initialSeededSteps
            ? initialSeededSteps.map((s) => ({ ...s }))
            : undefined;
          let publishedArtifactNames: string[] = [];
          let accumVisuals: ChatInlineVisual[] = [];
          let currentWorkingFiles = [...files];

          const resolvedThinkingBudget = resolveAdaptiveThinkingBudget({
            setting: thinkingBudget,
            prompt: text,
            maxNewTokens: resolvedLocalMaxTokens,
            hasAttachedFiles: attached.length > 0,
          });
          const localAllowedToolNames =
            effectiveMode === 'ask' || useLightCasual
              ? []
              : [
                  ...(Object.keys(enabledTools) as AgentToolName[]).filter(
                    (name) =>
                      enabledTools[name] && (!TOOL_BY_NAME[name]?.requiresOnline || allowOnlineTools)
                  ),
                  ...activeMcpTools.map((t) => t.qualifiedName),
                ];

          let accumLive: LiveTokenEvent[] = [];
          const auditThoughtTokens: FullTurnTokenInput[] = [];
          const auditAnswerTokens: FullTurnTokenInput[] = [];
          let accumToolLogs: StudioToolCallLog[] = [];
          let accumModelThoughts: string[] = [];
          let latestProposedEdit: ProposedCodeEdit | undefined;
          let finalReplyText = '';
          let finalRoundRawReply = '';
          let stitchedLocalContinuation = '';
          let localLengthContinuations = 0;
          let totalGeneratedTokens = 0;
          let totalPopOps = 0;
          let lastTokPerSec = 0;
          let lastCachedPrefill = 0;
          let lastComputedPrefill = 0;
          let lastBackend = backendId;
          let totalSpecDrafted = 0;
          let totalSpecAccepted = 0;
          let nudgedShortAck = false;
          let nudgedMultiStep = false;
          let nudgedLoopRecovery = false;
          let roundTempOverride: number | null = null;
          const seenToolSignatures = new Set<string>();
          const blockedToolNames = new Set<string>();
          let forceStopTools = false;
          let consecutiveZeroExecRounds = 0;

          if (priorPythonCodeToRun) {
            setActiveStreamPhase('tool');
            updateAssistant((msg) => ({
              ...msg,
              streamPhase: 'tool',
              activeToolName: 'python_exec',
              thoughtText: `${thoughtHeader}\nExecuting previous Python snippet in Pyodide…`,
            }));
            const priorPyCall: AgentToolCall = {
              name: 'python_exec',
              arguments: { code: priorPythonCodeToRun },
            };
            const priorPyRes = await executeAgentTool(priorPyCall, {
              currentFiles: currentWorkingFiles,
              readOnlyPlanMode: effectiveMode === 'plan',
            });
            if (priorPyRes.nextFiles) currentWorkingFiles = priorPyRes.nextFiles;
            accumToolLogs = [...accumToolLogs, priorPyRes.log];
            setRecentToolCalls((prev) => [priorPyRes.log, ...prev].slice(0, 16));
            if (priorPyRes.visuals && priorPyRes.visuals.length > 0) {
              for (const vis of priorPyRes.visuals) {
                if (!publishedArtifactNames.includes(vis.name)) {
                  publishedArtifactNames = [...publishedArtifactNames, vis.name];
                }
                const idx = accumVisuals.findIndex((v) => v.name === vis.name);
                if (idx >= 0) accumVisuals[idx] = vis;
                else accumVisuals = [...accumVisuals, vis];
              }
            }
            seenToolSignatures.add(`python_exec:${JSON.stringify(priorPyCall.arguments)}`);
            updateAssistant((msg) => ({
              ...msg,
              toolCalls: accumToolLogs,
              artifactNames: publishedArtifactNames,
              inlineVisuals: accumVisuals.length > 0 ? accumVisuals : undefined,
              activeToolName: undefined,
            }));
            const compactPriorOut =
              priorPyRes.log.output.length > 1050
                ? `${priorPyRes.log.output.slice(0, 1050).trimEnd()}\n…(truncated)`
                : priorPyRes.log.output;
            chatHistory.push({
              role: 'assistant',
              content: `<tool_call>\n${JSON.stringify({ name: 'python_exec', arguments: priorPyCall.arguments })}\n</tool_call>`,
            });
            chatHistory.push({
              role: 'user',
              content: buildPostToolFollowupPrompt({
                userPrompt: text,
                toolResponsesText: `<tool_response name="python_exec" ok="${priorPyRes.log.ok}">\n${compactPriorOut}\n</tool_response>`,
                publishedArtifactCount: publishedArtifactNames.length,
                enabledArtifactWrite: Boolean(enabledTools.artifact_write),
                taskStepCount: latestTaskSteps?.length ?? 0,
                enabledTaskPlan: Boolean(enabledTools.task_plan),
                executedLogs: accumToolLogs,
                enabledWorkspaceList: Boolean(enabledTools.workspace_list),
                enabledLinuxExec: Boolean(enabledTools.linux_exec),
              }),
            });
          }

          for (let round = 0; round < MAX_AGENT_ROUNDS; round++) {
            const roundAllowedTools = resolveRoundAllowedToolNames({
              allAllowedToolNames: forceStopTools ? [] : localAllowedToolNames,
              userPrompt: text,
              executedLogs: accumToolLogs,
              publishedArtifactCount: publishedArtifactNames.length,
              taskStepCount: latestTaskSteps?.length ?? 0,
              blockedToolNames,
            });
            const mandatoryToolPrefix = resolveMandatoryToolPrefix({
              roundAllowedTools,
              userPrompt: text,
              executedLogs: accumToolLogs,
              publishedArtifactCount: publishedArtifactNames.length,
              taskStepCount: latestTaskSteps?.length ?? 0,
              filePaths: currentWorkingFiles.map((f) => f.path),
            });
            let roundRaw = mandatoryToolPrefix ?? '';
            let lastUiFlushAt = 0;
            const roundTemp = roundTempOverride ?? generationSettings.temperature;
            roundTempOverride = null;
            const roundMaxTokens = mandatoryToolPrefix
              ? Math.min(
                  resolvedLocalMaxTokens,
                  mandatoryToolPrefix.includes('"python_exec"') ||
                    mandatoryToolPrefix.includes('"artifact_write"')
                    ? 640
                    : 420
                )
              : resolvedLocalMaxTokens;
            const genResult = await GLOBAL_CONVERTED_MODEL_CLIENT.generateChat(chatHistory, {
              maxNewTokens: roundMaxTokens,
              temperature: roundTemp,
              topP: generationSettings.topP,
              useEpanechnikovSparsemax: useSparsemax,
              preserve4DHopfFiber: preserve4DFiber,
              useSpeculativeD11,
              thinkingBudget: mandatoryToolPrefix ? 0 : resolvedThinkingBudget,
              allowedToolNames: roundAllowedTools,
              forcedAssistantPrefix: mandatoryToolPrefix,
              stopOnToolCallClose: roundAllowedTools.length > 0,
              onPrefill: (done, total, cachedPrefix) => {
                const now = performance.now();
                if (done < total && now - lastUiFlushAt < 80) return;
                lastUiFlushAt = now;
                const cacheNote = cachedPrefix > 0 ? ` (${cachedPrefix} KV-cached)` : '';
                updateAssistant((msg) => ({
                  ...msg,
                  thoughtText: `${thoughtHeader}\nPrefill ${done}/${total}${cacheNote}…`,
                  prefillProgress: { done, total, cached: cachedPrefix },
                  kvCachedTokens: cachedPrefix,
                  streamPhase: 'thinking',
                }));
              },
              onToken: (ev) => {
                roundRaw += ev.piece;
                const phaseDeg = Math.round(
                  (Math.atan2(ev.hopf.fiberSin, ev.hopf.fiberCos) * 180) / Math.PI
                );
                const cellHex = `0x${(ev.tokenId & 0xff).toString(16).padStart(2, '0')}`;
                const cleanPiece = ev.piece.replace(/\n/g, '↵') || '·';
                const tokenEv: LiveTokenEvent = {
                  tokenId: ev.tokenId,
                  piece: cleanPiece,
                  cellHex,
                  cl06Frame: ev.cl06Frame,
                  radialShell: ev.radialShell,
                  phaseDeg,
                  kind: 'decode',
                };
                accumLive = [...accumLive, tokenEv].slice(-24);

                // Record real token-by-token audit data (Top-K probs, entropy, 4D Hopf S^3 coords, spec status)
                const curSplit = splitModelThinkingOutput(roundRaw, true);
                const auditPhase = curSplit.isThinking ? ('thought' as const) : ('answer' as const);
                const auditEntry: FullTurnTokenInput = {
                  phase: auditPhase,
                  tokenId: ev.tokenId,
                  piece: ev.piece,
                  prob: ev.prob,
                  entropyBits: ev.entropyBits,
                  topCandidates: ev.topCandidates,
                  speculativeStatus: ev.speculativeStatus,
                  cl06Frame: ev.cl06Frame,
                  radialShell: ev.radialShell,
                  cellHex,
                  s3: ev.hopf.q,
                  baseS2: ev.hopf.base,
                  fiberPhaseRad: Math.atan2(ev.hopf.fiberSin, ev.hopf.fiberCos),
                };
                if (auditPhase === 'thought') {
                  if (auditThoughtTokens.length < 180) auditThoughtTokens.push(auditEntry);
                } else {
                  if (auditAnswerTokens.length < 220) auditAnswerTokens.push(auditEntry);
                }

                // Coalesce React updates to ~25fps so high-speed streaming never stalls the main thread
                const now = performance.now();
                if (ev.step > 1 && now - lastUiFlushAt < 40) {
                  return;
                }
                lastUiFlushAt = now;

                setManifold((prev) => ({
                  ...prev,
                  s3: ev.hopf.q,
                  baseS2: ev.hopf.base,
                  fiberU1: [ev.hopf.fiberCos, ev.hopf.fiberSin],
                  fiberPhaseRad: Math.atan2(ev.hopf.fiberSin, ev.hopf.fiberCos),
                  radialShell: ev.radialShell,
                  cl06Frame: ev.cl06Frame,
                  tokensPerSec: Math.round(ev.tokensPerSec),
                  stepCount: prev.stepCount + 1,
                  trail: [
                    ...prev.trail.slice(-55),
                    {
                      x: ev.hopf.base[0],
                      y: ev.hopf.base[1],
                      z: ev.hopf.base[2],
                      phase: Math.atan2(ev.hopf.fiberSin, ev.hopf.fiberCos),
                      shell: ev.radialShell,
                      piece: cleanPiece,
                      tokenId: ev.tokenId,
                    },
                  ],
                }));
                setLiveBackdropTokens(accumLive.slice(-16));
                setPulseCounter((c) => c + 1);

                const streamThought = splitModelThinkingOutput(roundRaw, true);
                const sanitizedLocal = sanitizeAssistantToolStream(streamThought.answerText, {
                  isStreaming: true,
                  allowTools: effectiveMode !== 'ask',
                });
                const livePhase: 'thinking' | 'tool' | 'streaming' = streamThought.isThinking
                  ? 'thinking'
                  : sanitizedLocal.isToolCallActive
                    ? 'tool'
                    : 'streaming';
                setActiveStreamPhase(livePhase);

                const displayText = (stitchedLocalContinuation + sanitizedLocal.displayText).trim();
                const liveReasoningText = [
                  ...accumModelThoughts,
                  ...(streamThought.thoughtText ? [streamThought.thoughtText] : []),
                ].join('\n\n');

                updateAssistant((msg) => ({
                  ...msg,
                  content: sanitizedLocal.isToolCallActive ? displayText : displayText || msg.content,
                  modelReasoning: liveReasoningText || msg.modelReasoning,
                  prefillProgress: undefined,
                  liveTokens: accumLive,
                  streamPhase: livePhase,
                  activeToolName: sanitizedLocal.streamingToolName ?? msg.activeToolName,
                  streamStats: {
                    elapsedMs: Math.round(performance.now() - turnStartMs),
                    streamedTokens: totalGeneratedTokens + ev.step,
                    streamTokPerSec: ev.tokensPerSec,
                    d11IngestTokPerSec: Math.round(ev.tokensPerSec),
                    d11ComputeUs: Math.round(ev.elapsedMs * 1000),
                    modelName: cfg.modelId,
                  },
                }));
              },
            });

            totalGeneratedTokens += genResult.generatedTokens;
            totalPopOps += genResult.totalPopcountOps;
            lastTokPerSec = genResult.tokensPerSec;
            lastCachedPrefill = genResult.prefillCachedTokens;
            lastComputedPrefill = genResult.prefillComputedTokens;
            lastBackend = genResult.backend;
            totalSpecDrafted += genResult.speculativeDrafted ?? 0;
            totalSpecAccepted += genResult.speculativeAccepted ?? 0;

            const rawText = genResult.text || roundRaw.trim();
            const roundThoughtSplit = splitModelThinkingOutput(rawText, false);
            if (roundThoughtSplit.thoughtText) {
              accumModelThoughts = [...accumModelThoughts, roundThoughtSplit.thoughtText];
            }
            const visibleAnswer = roundThoughtSplit.answerText;
            const parsed = parseAgentToolCalls(
              visibleAnswer,
              activeMcpTools.map((t) => t.qualifiedName)
            );
            const implicitCalls =
              parsed.calls.length === 0 && effectiveMode !== 'ask' && roundAllowedTools.length > 0
                ? extractImplicitShellToolCalls(
                    parsed.cleanText || visibleAnswer,
                    text,
                    currentWorkingFiles.map((f) => f.path)
                  ).filter((c) => roundAllowedTools.includes(c.name))
                : [];
            const roundCalls =
              roundAllowedTools.length === 0 &&
              (accumToolLogs.length > 0 ||
                publishedArtifactNames.length > 0 ||
                (latestTaskSteps?.length ?? 0) > 0)
                ? []
                : parsed.calls.length > 0
                  ? parsed.calls
                  : implicitCalls;

            if (roundCalls.length === 0) {
              const sanitizedFinal = sanitizeAssistantToolStream(
                parsed.cleanText || visibleAnswer,
                {
                  isStreaming: false,
                  allowTools: effectiveMode !== 'ask',
                }
              );
              const candidateText = sanitizedFinal.displayText;

              // Seamless auto-continuation when local .uor-r4 hits max tokens mid-reply in Auto mode
              // (never auto-continue post-tool summaries, which can turn runaway lists into 1,300+ token loops)
              if (
                genResult.stoppedReason === 'length' &&
                maxOutputTokens === 'auto' &&
                accumToolLogs.length === 0 &&
                localLengthContinuations < 2 &&
                round < MAX_AGENT_ROUNDS - 1 &&
                candidateText.trim().length > 0
              ) {
                stitchedLocalContinuation += candidateText;
                localLengthContinuations++;
                chatHistory.push({ role: 'assistant', content: candidateText });
                chatHistory.push({
                  role: 'user',
                  content: 'Continue directly from where you stopped without repeating anything.',
                });
                updateAssistant((msg) => ({
                  ...msg,
                  content: stitchedLocalContinuation,
                  streamPhase: 'streaming',
                }));
                continue;
              }

              if (
                !nudgedShortAck &&
                genResult.stoppedReason !== 'abort' &&
                round < MAX_AGENT_ROUNDS - 1 &&
                isPrematureAckOnly(candidateText, text, accumToolLogs.length)
              ) {
                nudgedShortAck = true;
                chatHistory.push({ role: 'assistant', content: candidateText });
                chatHistory.push({
                  role: 'user',
                  content:
                    'Please go ahead and complete the request directly (call tools if needed or give the complete answer now).',
                });
                continue;
              }

              if (
                !nudgedMultiStep &&
                genResult.stoppedReason !== 'abort' &&
                round < MAX_AGENT_ROUNDS - 1
              ) {
                const multiStepNudge = detectUnfinishedMultiStepReply({
                  replyText: candidateText,
                  userPrompt: text,
                  toolCallCount: accumToolLogs.length,
                  publishedArtifactCount: publishedArtifactNames.length,
                  enabledArtifactWrite: Boolean(enabledTools.artifact_write),
                  executedLogs: accumToolLogs,
                  enabledWorkspaceList: Boolean(enabledTools.workspace_list),
                  enabledLinuxExec: Boolean(enabledTools.linux_exec),
                  taskStepCount: latestTaskSteps?.length ?? 0,
                  enabledTaskPlan: Boolean(enabledTools.task_plan),
                });
                if (multiStepNudge) {
                  nudgedMultiStep = true;
                  chatHistory.push({ role: 'assistant', content: candidateText });
                  chatHistory.push({ role: 'user', content: multiStepNudge });
                  updateAssistant((msg) => ({ ...msg, content: '' }));
                  continue;
                }
              }
              const trimmedCandidate = candidateText.trim();
              const replaceWithToolSummary = shouldReplaceLoopedReplyWithToolSummary({
                candidateText,
                stoppedReason: genResult.stoppedReason,
                executedLogs: accumToolLogs,
                publishedArtifactNames,
                taskStepCount: latestTaskSteps?.length ?? 0,
              });
              const isBrokenLoopStub =
                isTruncatedLoopFragment(candidateText) &&
                (genResult.stoppedReason === 'loop' ||
                  /(?:\.\.\.|…)\s*$/.test(trimmedCandidate) ||
                  trimmedCandidate.length < 48);
              if (
                isBrokenLoopStub &&
                !replaceWithToolSummary &&
                !nudgedLoopRecovery &&
                genResult.stoppedReason !== 'abort' &&
                round < MAX_AGENT_ROUNDS - 1
              ) {
                nudgedLoopRecovery = true;
                roundTempOverride = Math.min(generationSettings.temperature, 0.1);
                chatHistory.push({
                  role: 'user',
                  content:
                    accumToolLogs.length > 0
                      ? 'Write a complete, concise final answer summarizing ALL tool outputs above with exact command output and file names. Do not truncate with "...".'
                      : 'Answer concisely in 2-3 complete sentences.',
                });
                updateAssistant((msg) => ({ ...msg, content: stitchedLocalContinuation }));
                continue;
              }

              const safeCandidate = replaceWithToolSummary ? '' : candidateText;
              const combinedLocal = replaceWithToolSummary
                ? ''
                : (stitchedLocalContinuation + safeCandidate).trim();
              const cleanToolSummary = buildDeterministicToolFallbackSummary({
                executedLogs: accumToolLogs,
                publishedArtifactNames,
                taskSteps: latestTaskSteps,
              });
              finalReplyText =
                combinedLocal ||
                cleanToolSummary ||
                (roundThoughtSplit.thoughtText
                  ? '(Stopped before closing the thinking block — expand Thinking above or raise Max Output Tokens in Settings.)'
                  : '(empty response)');
              if (accumVisuals.length > 0) {
                finalReplyText = stripHallucinatedPlotImageLinks(finalReplyText) || cleanToolSummary || finalReplyText;
              }
              finalRoundRawReply = roundRaw || genResult.text;
              break;
            }

            // Resolve path typos / grep->read redirects before recording assistant history so subsequent
            // rounds never see corrupted paths, while preserving verbatim roundRaw for 100% KV cache reuse
            // whenever the emitted tool call needed no redirect.
            let anyCallRedirected = false;
            const resolvedRoundCalls: AgentToolCall[] = roundCalls.slice(0, 4).map((rawCall) => {
              let call: AgentToolCall =
                rawCall.name === 'web_search' &&
                enabledTools.workspace_grep &&
                /\b(workspace|codebase|repo|files?)\b/i.test(text) &&
                !/\b(web|internet|online|google|news|latest)\b/i.test(text)
                  ? { name: 'workspace_grep', arguments: { query: String(rawCall.arguments.query ?? '') } }
                  : rawCall;
              if (call !== rawCall) anyCallRedirected = true;
              const readRedirect = resolveWorkspaceReadRedirect({
                callName: call.name,
                callArgs: call.arguments,
                userPrompt: text,
                filePaths: currentWorkingFiles.map((f) => f.path),
                enabledWorkspaceRead: Boolean(enabledTools.workspace_read),
              });
              if (readRedirect) {
                anyCallRedirected = true;
                call = { name: 'workspace_read', arguments: { path: readRedirect.path } };
              }
              return call;
            });

            const canonicalAssistantToolTurn = resolvedRoundCalls
              .map((c) => `<tool_call>\n${JSON.stringify({ name: c.name, arguments: c.arguments })}\n</tool_call>`)
              .join('\n');
            const rawMatchesCanonicalNames = resolvedRoundCalls.every((c) =>
              rawText.includes(`"${c.name}"`)
            );
            const assistantHistoryTurn =
              !anyCallRedirected &&
              parsed.calls.length > 0 &&
              rawText.includes('<tool_call>') &&
              rawMatchesCanonicalNames
                ? rawText.trim()
                : canonicalAssistantToolTurn;
            chatHistory.push({ role: 'assistant', content: assistantHistoryTurn });
            const toolResponses: string[] = [];

            // Clear any intermediate streaming draft from the chat bubble while tools execute
            updateAssistant((msg) => ({
              ...msg,
              content: stitchedLocalContinuation,
            }));

            let executedToolsThisRound = 0;
            for (const call of resolvedRoundCalls) {
              if (roundAllowedTools.length > 0 && !roundAllowedTools.includes(call.name)) {
                blockedToolNames.add(call.name);
                toolResponses.push(
                  `<tool_response name="${call.name}" ok="false">\nTool "${call.name}" is not needed for this step. Call ${roundAllowedTools.join(' or ')} now.\n</tool_response>`
                );
                continue;
              }
              const callSig = `${call.name}:${JSON.stringify(call.arguments)}`;
              if (seenToolSignatures.has(callSig)) {
                blockedToolNames.add(call.name);
                toolResponses.push(
                  `<tool_response name="${call.name}" ok="false">\nDuplicate call skipped—do NOT call ${call.name} again. Proceed directly to the next step or final answer.\n</tool_response>`
                );
                continue;
              }
              seenToolSignatures.add(callSig);
              setActiveStreamPhase('tool');
              updateAssistant((msg) => ({
                ...msg,
                streamPhase: 'tool',
                activeToolName: call.name,
              }));
              const execRes = await executeAgentTool(call, {
                currentFiles: currentWorkingFiles,
                readOnlyPlanMode: effectiveMode === 'plan',
              });
              executedToolsThisRound++;
              consecutiveZeroExecRounds = 0;
              if (execRes.nextFiles) currentWorkingFiles = execRes.nextFiles;
              accumToolLogs = [...accumToolLogs, execRes.log];
              if (
                !execRes.log.ok &&
                call.name === 'python_exec' &&
                accumToolLogs.filter((l) => l.name === 'python_exec' && !l.ok).length === 1
              ) {
                roundTempOverride = Math.max(generationSettings.temperature, 0.35);
              }
              setRecentToolCalls((prev) => [execRes.log, ...prev].slice(0, 16));
              if (execRes.taskSteps && execRes.taskSteps.length > 0) {
                latestTaskSteps = execRes.taskSteps;
                syncActivePlanSteps(latestTaskSteps);
              } else if (latestTaskSteps && latestTaskSteps.length > 0 && call.name !== 'task_plan') {
                latestTaskSteps = advanceTaskStepsForTool(
                  latestTaskSteps,
                  call.name,
                  execRes.log.ok
                );
                syncActivePlanSteps(latestTaskSteps);
              }
              if (execRes.artifact && !publishedArtifactNames.includes(execRes.artifact.name)) {
                publishedArtifactNames = [...publishedArtifactNames, execRes.artifact.name];
              }
              if (execRes.visuals && execRes.visuals.length > 0) {
                for (const vis of execRes.visuals) {
                  if (!publishedArtifactNames.includes(vis.name)) {
                    publishedArtifactNames = [...publishedArtifactNames, vis.name];
                  }
                  const idx = accumVisuals.findIndex((v) => v.name === vis.name);
                  if (idx >= 0) accumVisuals[idx] = vis;
                  else accumVisuals = [...accumVisuals, vis];
                }
              }
              if (execRes.edit) latestProposedEdit = execRes.edit;
              if (execRes.focusLabel) latestFocusLabel = execRes.focusLabel;
              if (execRes.askQuestionFence) pendingAskQuestionFence = execRes.askQuestionFence;
              const compactToolOutput =
                execRes.log.output.length > 1050
                  ? `${execRes.log.output.slice(0, 1050).trimEnd()}\n…(truncated)`
                  : execRes.log.output;
              toolResponses.push(
                `<tool_response name="${call.name}" ok="${execRes.log.ok}">\n${compactToolOutput}\n</tool_response>`
              );
              updateAssistant((msg) => ({
                ...msg,
                toolCalls: accumToolLogs,
                taskSteps: isExecutingPlanTurn ? undefined : latestTaskSteps,
                focusLabel: latestFocusLabel ?? msg.focusLabel,
                artifactNames: publishedArtifactNames,
                inlineVisuals: accumVisuals.length > 0 ? accumVisuals : undefined,
                proposedEdit: latestProposedEdit,
                activeToolName: undefined,
              }));
            }
            if (pendingAskQuestionFence) {
              if (!finalReplyText.includes('```ask_question')) {
                finalReplyText = [finalReplyText.trim(), pendingAskQuestionFence]
                  .filter(Boolean)
                  .join('\n\n');
              }
              break;
            }
            if (executedToolsThisRound === 0) {
              consecutiveZeroExecRounds += 1;
              if (consecutiveZeroExecRounds >= 2) {
                forceStopTools = true;
              }
            }

            chatHistory.push({
              role: 'user',
              content: buildPostToolFollowupPrompt({
                userPrompt: text,
                toolResponsesText: toolResponses.join('\n'),
                publishedArtifactCount: publishedArtifactNames.length,
                enabledArtifactWrite: Boolean(enabledTools.artifact_write),
                taskStepCount: latestTaskSteps?.length ?? 0,
                enabledTaskPlan: Boolean(enabledTools.task_plan),
                executedLogs: accumToolLogs,
                enabledWorkspaceList: Boolean(enabledTools.workspace_list),
                enabledLinuxExec: Boolean(enabledTools.linux_exec),
              }),
            });

            if (round === MAX_AGENT_ROUNDS - 1 && !finalReplyText) {
              finalReplyText = buildDeterministicToolFallbackSummary({
                executedLogs: accumToolLogs,
                publishedArtifactNames,
                taskSteps: latestTaskSteps,
              });
            }
          }

          if (accumVisuals.length > 0) {
            finalReplyText = stripHallucinatedPlotImageLinks(finalReplyText) || finalReplyText;
          }

          const traceReport = GLOBAL_UOR_RUNTIME.runD11ForwardPass(finalReplyText.slice(0, 256));
          const totalElapsed = Math.max(1, Math.round(performance.now() - turnStartMs));
          const localTurnTokens: FullTurnTokenInput[] = [
            ...tokenizeTextForAudit(text, 36).map((t) => ({
              phase: 'ingest' as const,
              tokenId: t.tokenId,
              piece: t.piece,
              prob: 1,
              entropyBits: 0,
            })),
            ...(auditThoughtTokens.length > 0
              ? auditThoughtTokens
              : accumModelThoughts.length > 0
                ? tokenizeTextForAudit(accumModelThoughts.join(' '), 48).map((t) => ({
                    phase: 'thought' as const,
                    tokenId: t.tokenId,
                    piece: t.piece,
                  }))
                : []),
            ...accumToolLogs.map((l, idx) => ({
              phase: 'tool' as const,
              tokenId: 40000 + idx,
              piece: `${l.name}()`,
              toolName: l.name,
            })),
            ...(auditAnswerTokens.length > 0
              ? auditAnswerTokens
              : tokenizeTextForAudit(finalReplyText, 72).map((t) => ({
                  phase: 'answer' as const,
                  tokenId: t.tokenId,
                  piece: t.piece,
                }))),
          ];
          const fullLocalTrace = buildFullTurnOtelTrace({
            promptSummary: text.slice(0, 96),
            totalDurationUs: totalElapsed * 1000,
            tokens: localTurnTokens,
            toolSpans: accumToolLogs.map((l) => ({
              name: l.name,
              ok: l.ok,
              durationMs: 3,
              summary: l.output.slice(0, 140),
            })),
            provenance: {
              promptText: text,
              modelId: cfg.modelId,
              backend: lastBackend,
              promptTokens: lastCachedPrefill + lastComputedPrefill,
              kvCachedTokens: lastCachedPrefill,
              attachedFiles: attachedPaths,
              ragChunks: attached.map((f) => f.path).slice(0, 4),
              activeSkills: installedSkills.filter((s) => s.enabled).map((s) => s.name),
              thinkingBudgetTokens: resolvedThinkingBudget ?? 0,
              totalToolCalls: accumToolLogs.length,
            },
            speculativeStats:
              totalSpecDrafted > 0
                ? { drafted: totalSpecDrafted, accepted: totalSpecAccepted }
                : undefined,
          });
          recordFullTurnTrace(fullLocalTrace);
          recordTraceToServer(fullLocalTrace);

          const specSummary =
            totalSpecDrafted > 0
              ? ` · D11 Spec ${totalSpecAccepted}/${totalSpecDrafted}`
              : '';

          const statsLine = `${thoughtHeader}\n${totalGeneratedTokens} tok · ${lastCachedPrefill > 0 ? `${lastCachedPrefill} cached + ` : ''}${lastComputedPrefill} prefill · ${(totalPopOps / 1e9).toFixed(2)}B popcnt · ${lastTokPerSec.toFixed(1)} tok/s (${lastBackend}${specSummary})`;
          const finalReasoningText = accumModelThoughts.join('\n\n').trim() || undefined;

          const settledLocalSteps = finalizeTurnTaskSteps(latestTaskSteps, {
            ok: true,
            executedActionTools: accumToolLogs.filter((l) => l.name !== 'task_plan').length,
            planOnlyMode: effectiveMode === 'plan',
          });
          latestTaskSteps = settledLocalSteps;
          syncActivePlanSteps(settledLocalSteps);

          updateAssistant((msg) => ({
            ...msg,
            content: finalReplyText,
            modelRawReply:
              accumToolLogs.length === 0 && finalRoundRawReply ? finalRoundRawReply : undefined,
            thoughtText: statsLine,
            modelReasoning: finalReasoningText,
            prefillProgress: undefined,
            kvCachedTokens: lastCachedPrefill > 0 ? lastCachedPrefill : undefined,
            toolCalls: accumToolLogs,
            taskSteps: isExecutingPlanTurn ? undefined : settledLocalSteps,
            artifactNames: publishedArtifactNames,
            inlineVisuals: accumVisuals.length > 0 ? accumVisuals : undefined,
            proposedEdit: latestProposedEdit,
            stepReport: traceReport,
            liveTokens: accumLive,
            isStreaming: false,
            streamPhase: 'done',
            activeToolName: undefined,
            streamStats: {
              elapsedMs: totalElapsed,
              streamedTokens: totalGeneratedTokens,
              streamTokPerSec: lastTokPerSec,
              d11IngestTokPerSec: Math.round(lastTokPerSec),
              d11ComputeUs: totalElapsed * 1000,
              modelName: cfg.modelId,
            },
          }));
          setActiveStreamPhase('done');
          const autoPlanName = finalizePlanArtifactIfNeeded(
            finalReplyText,
            publishedArtifactNames.length
          );
          if (autoPlanName) {
            updateAssistant((msg) => ({
              ...msg,
              artifactNames: [...(msg.artifactNames ?? []), autoPlanName],
            }));
          }
          notifyTurnCompleteIfAway(finalReplyText);
        } catch (err) {
          const message = err instanceof Error ? err.message : 'Model inference error.';
          if (isExecutingPlanTurn) {
            syncActivePlanSteps(
              finalizeTurnTaskSteps(activePlanInfoRef.current.steps, {
                ok: false,
                aborted: /abort/i.test(message),
                executedActionTools: 0,
              })
            );
          }
          updateAssistant((msg) => ({
            ...msg,
            content: message,
            taskSteps: isExecutingPlanTurn
              ? undefined
              : finalizeTurnTaskSteps(msg.taskSteps, {
                  ok: false,
                  aborted: /abort/i.test(message),
                  executedActionTools: msg.toolCalls?.filter((l) => l.name !== 'task_plan').length ?? 0,
                }),
            isError: true,
            isStreaming: false,
            streamPhase: 'done',
            activeToolName: undefined,
          }));
          setActiveStreamPhase('done');
        } finally {
          setIsGenerating(false);
        }
        return;
      }

      // Path 2: Built-in 4D Hopf Local Agent (Antigravity non-Google tool calling + silent Linux sandbox)
      try {
        let accumThought = '';
        let accumReply = '';
        let accumTools: StudioToolCallLog[] = [];
        let accumLiveTokens: LiveTokenEvent[] = [];
        let localTaskSteps: AgentTaskStep[] | undefined;
        let localArtifactNames: string[] = [];

        // Built-in Antigravity tool orchestration for workspace grep, planning checklists, and artifact publishing
        const priorPythonCodeToRun =
          effectiveMode !== 'ask' &&
          Boolean(enabledTools.python_exec) &&
          isFollowupRunPriorCodeRequest(text)
            ? extractLastAssistantPythonCode(priorHistory)
            : null;
        const wantsPythonHopfPlot =
          Boolean(priorPythonCodeToRun) ||
          (effectiveMode !== 'ask' &&
            Boolean(enabledTools.python_exec) &&
            /\b(?:run|execute)\s+python\b/i.test(text) &&
            /\b(?:plot|visualiz|draw|project|hopf|fibration|picture|figure)\b/i.test(text));

        if (wantsPythonHopfPlot) {
          const pythonCodeToExecute = priorPythonCodeToRun ?? HOPF_FIBRATION_PLOT_PY;
          setActiveStreamPhase('tool');
          updateAssistant((msg) => ({
            ...msg,
            streamPhase: 'tool',
            activeToolName: 'python_exec',
            thoughtText: '4D Hopf Local -> Executing Python 3.12 (Pyodide + Matplotlib) in /workspace/.scratch/run.py…',
          }));
          const pyRes = await executeAgentTool(
            { name: 'python_exec', arguments: { code: pythonCodeToExecute } },
            { currentFiles: files, skipApproval: true }
          );
          setRecentToolCalls((prev) => [pyRes.log, ...prev].slice(0, 16));
          const pyVisuals = pyRes.visuals ?? [];
          const pyArtifactNames = pyVisuals.map((v) => v.name);
          const cleanStdout = pyRes.log.output
            .replace(/^\[[^\]]+\](?:\s*\[[^\]]+\])*\s*/g, '')
            .trim();
          const summaryReply = pyRes.log.ok
            ? priorPythonCodeToRun
              ? [
                  `Executed the Python code above in Python 3.12 (Pyodide WASM)${pyVisuals.length > 0 ? ' and rendered the plot inline above' : ''}:`,
                  cleanStdout ? `\n\`\`\`\n${cleanStdout}\n\`\`\`` : '',
                ]
                  .filter(Boolean)
                  .join('\n')
              : [
                  `Executed the stereographic 4D Hopf fibration projection $S^3 \\to S^2 \\times S^1$ in Python 3.12 (Pyodide WASM) and rendered the ${pyVisuals.length > 0 ? 'plot inline above' : 'script output'}:`,
                  cleanStdout ? `\n\`\`\`\n${cleanStdout}\n\`\`\`` : '',
                  `\n- **Fiber Twist & Topology:** For base latitudes $\\theta \\in \\{\\pi/4, \\pi/2, 3\\pi/4\\}$ on $S^2$, varying the fiber phase $\\beta \\in [0, 2\\pi)$ lifts each base point to a linked Villarceau circle on $S^3$. Every pair of distinct $S^1$ fibers has Gauss linking number $\\mathrm{Lk} = +1$ and accumulates $2\\pi$ total $\\mathrm{U}(1)$ phase twist per closed loop.`,
                ]
                  .filter(Boolean)
                  .join('\n')
            : `Python execution failed:\n\`\`\`\n${cleanStdout}\n\`\`\``;

          const traceReport = GLOBAL_UOR_RUNTIME.runD11ForwardPass(summaryReply.slice(0, 256));
          const elapsedMs = Math.max(1, Math.round(performance.now() - turnStartMs));
          const fullPyTrace = buildFullTurnOtelTrace({
            promptSummary: text.slice(0, 96),
            totalDurationUs: elapsedMs * 1000,
            tokens: [
              ...tokenizeTextForAudit(text, 36).map((t) => ({
                phase: 'ingest' as const,
                tokenId: t.tokenId,
                piece: t.piece,
              })),
              { phase: 'tool' as const, tokenId: 40000, piece: 'python_exec()', toolName: 'python_exec' },
              ...tokenizeTextForAudit(summaryReply, 72).map((t) => ({
                phase: 'answer' as const,
                tokenId: t.tokenId,
                piece: t.piece,
              })),
            ],
            toolSpans: [
              {
                name: pyRes.log.name,
                ok: pyRes.log.ok,
                durationMs: pyRes.log.durationMs,
                summary: pyRes.log.output.slice(0, 140),
              },
            ],
            provenance: {
              promptText: text,
              modelId: '4d-hopf-local',
              backend: 'd11-integer-s3',
              promptTokens: Math.max(1, Math.ceil(text.length / 4)),
              kvCachedTokens: 0,
              attachedFiles: attachedPaths,
              ragChunks: [],
              activeSkills: installedSkills.filter((s) => s.enabled).map((s) => s.name),
              thinkingBudgetTokens: 0,
              totalToolCalls: 1,
            },
          });
          recordFullTurnTrace(fullPyTrace);
          recordTraceToServer(fullPyTrace);
          updateAssistant((msg) => ({
            ...msg,
            content: summaryReply,
            thoughtText: `4D Hopf Local · python_exec (${pyRes.log.durationMs}ms · ${pyVisuals.length} plot${pyVisuals.length === 1 ? '' : 's'})`,
            toolCalls: [pyRes.log],
            artifactNames: pyArtifactNames.length > 0 ? pyArtifactNames : undefined,
            inlineVisuals: pyVisuals.length > 0 ? pyVisuals : undefined,
            stepReport: traceReport,
            isStreaming: false,
            streamPhase: 'done',
            activeToolName: undefined,
            streamStats: {
              elapsedMs,
              streamedTokens: summaryReply.length,
              streamTokPerSec: Math.round((summaryReply.length * 1000) / Math.max(1, elapsedMs)),
              d11IngestTokPerSec: 0,
              d11ComputeUs: elapsedMs * 1000,
              modelName: '4d-hopf-local',
            },
          }));
          setManifold(traceReport.manifold);
          setCliffordVersion((v) => v + 1);
          setPulseCounter((c) => c + 1);
          setActiveStreamPhase('done');
          notifyTurnCompleteIfAway(summaryReply);
          return;
        }

        const wantsE8Mermaid =
          effectiveMode !== 'ask' &&
          Boolean(enabledTools.artifact_write) &&
          /\be8\b/i.test(text) &&
          /\b(h4|mermaid|diagram|phi|φ)\b/i.test(text);

        if (wantsE8Mermaid) {
          setActiveStreamPhase('tool');
          updateAssistant((msg) => ({
            ...msg,
            streamPhase: 'tool',
            activeToolName: 'artifact_write',
            thoughtText: '4D Hopf Local -> Composing E8 = H4 + phi*H4 Mermaid architecture artifact…',
          }));
          const e8MermaidDiagram = [
            'flowchart LR',
            '  H4A["H4 Shell (120 roots)"] --> Sum["E8 = H4 + φ·H4 (240)"]',
            '  H4B["φ·H4 Shell (120 roots)"] --> Sum',
            '  Sum --> S3["S³ Carrier · D11 Int"]',
            '  S3 --> Base["Base S² · 256 CSR"]',
            '  S3 --> Fiber["U(1) S¹ Phase Fiber"]',
            '  Base --> Head["Sparse-Parity Readout"]',
            '  Fiber --> Head',
          ].join('\n');
          const e8Markdown = [
            '# E₈ = H₄ + φ·H₄ Quaternionic Lattice Architecture',
            '',
            '## 1. Golden-Ratio Quaternionic Decomposition',
            '- **Inner 600-cell shell ($H_4$):** 120 unit icosians in $\\mathbb{H} \\cong \\mathbb{R}^4$ forming the binary icosahedral group $2I \\subset S^3$.',
            '- **Golden-scaled outer shell ($\\varphi H_4$):** 120 paired vectors scaled by $\\varphi = \\frac{1+\\sqrt{5}}{2}$, orthogonal under the Euclidean vs. $\\mathbb{Z}[\\varphi]$ inner-product split.',
            '- **Direct Sum ($E_8 = H_4 + \\varphi H_4$):** Together they span all **240 roots** of the Gosset $4_{21}$ polytope using native 4D quaternion rotations instead of dense FP32 matmuls.',
            '',
            '## 2. Live Architecture Diagram',
            '```mermaid',
            e8MermaidDiagram,
            '```',
          ].join('\n');
          const e8ArtRes = await executeAgentTool(
            {
              name: 'artifact_write',
              arguments: {
                name: 'e8_architecture.md',
                title: 'E₈ = H₄ + φ·H₄ Architecture',
                content: e8Markdown,
              },
            },
            { readOnlyPlanMode: effectiveMode === 'plan' }
          );
          setRecentToolCalls((prev) => [e8ArtRes.log, ...prev].slice(0, 16));
          const e8Reply = [
            'Published **`e8_architecture.md`** to Artifacts with the live **$E_8 = H_4 + \\varphi \\cdot H_4$** Mermaid architecture diagram rendered above.',
            '',
            '- **$H_4$ Inner Shell (120 roots):** Unit icosians in $2I \\subset S^3$ (600-cell vertices).',
            '- **$\\varphi \\cdot H_4$ Golden Shell (120 roots):** Scaled by the golden ratio $\\varphi = (1 + \\sqrt{5})/2$ to complete the 240-root $E_8$ lattice without matrix multiplication or softmax.',
          ].join('\n');
          const traceReport = GLOBAL_UOR_RUNTIME.runD11ForwardPass(e8Reply.slice(0, 256));
          const elapsedMs = Math.max(1, Math.round(performance.now() - turnStartMs));
          const fullE8Trace = buildFullTurnOtelTrace({
            promptSummary: text.slice(0, 96),
            totalDurationUs: elapsedMs * 1000,
            tokens: [
              ...tokenizeTextForAudit(text, 36).map((t) => ({
                phase: 'ingest' as const,
                tokenId: t.tokenId,
                piece: t.piece,
                prob: 1,
                entropyBits: 0,
              })),
              { phase: 'tool' as const, tokenId: 40000, piece: 'artifact_write()', toolName: 'artifact_write' },
              ...tokenizeTextForAudit(e8Reply, 72).map((t) => ({
                phase: 'answer' as const,
                tokenId: t.tokenId,
                piece: t.piece,
              })),
            ],
            toolSpans: [
              {
                name: e8ArtRes.log.name,
                ok: e8ArtRes.log.ok,
                durationMs: e8ArtRes.log.durationMs,
                summary: e8ArtRes.log.output.slice(0, 140),
              },
            ],
            provenance: {
              promptText: text,
              modelId: '4d-hopf-local',
              backend: 'd11-integer-s3',
              promptTokens: Math.max(1, Math.ceil(text.length / 4)),
              kvCachedTokens: 0,
              attachedFiles: attachedPaths,
              ragChunks: [],
              activeSkills: installedSkills.filter((s) => s.enabled).map((s) => s.name),
              thinkingBudgetTokens: 0,
              totalToolCalls: 1,
            },
          });
          recordFullTurnTrace(fullE8Trace);
          recordTraceToServer(fullE8Trace);
          updateAssistant((msg) => ({
            ...msg,
            content: e8Reply,
            thoughtText: `4D Hopf Local · artifact_write (${e8ArtRes.log.durationMs}ms · e8_architecture.md)`,
            toolCalls: [e8ArtRes.log],
            artifactNames: e8ArtRes.artifact ? [e8ArtRes.artifact.name] : ['e8_architecture.md'],
            inlineVisuals: e8ArtRes.visuals,
            stepReport: traceReport,
            isStreaming: false,
            streamPhase: 'done',
            activeToolName: undefined,
            streamStats: {
              elapsedMs,
              streamedTokens: e8Reply.length,
              streamTokPerSec: Math.round((e8Reply.length * 1000) / Math.max(1, elapsedMs)),
              d11IngestTokPerSec: 0,
              d11ComputeUs: elapsedMs * 1000,
              modelName: '4d-hopf-local',
            },
          }));
          setManifold(traceReport.manifold);
          setCliffordVersion((v) => v + 1);
          setPulseCounter((c) => c + 1);
          setActiveStreamPhase('done');
          notifyTurnCompleteIfAway(e8Reply);
          return;
        }

        const wantsGrep = /\b(grep|search\s+workspace|find\s+in\s+workspace|search\s+files)\b/i.test(text);
        const wantsArtifact = /\b(walkthrough|artifact|implementation\s+plan|write\s+a\s+plan|publish\s+plan)\b/i.test(text);
        const wantsChecklist = /\b(checklist|task\s+plan|plan\s+an\s+optimization|step-by-step\s+plan)\b/i.test(text);

        if (effectiveMode !== 'ask' && (wantsGrep || wantsArtifact || wantsChecklist)) {
          const initialSteps: AgentTaskStep[] = [
            ...(wantsGrep ? [{ title: 'Search workspace for matching symbols', status: 'in_progress' as const }] : []),
            { title: 'Inspect relevant workspace modules', status: wantsGrep ? ('pending' as const) : ('in_progress' as const) },
            ...(wantsArtifact ? [{ title: 'Publish Markdown artifact to Artifacts rail', status: 'pending' as const }] : []),
          ];
          const planStart = await executeAgentTool(
            { name: 'task_plan', arguments: { steps: initialSteps } },
            { readOnlyPlanMode: effectiveMode === 'plan' }
          );
          accumTools = [...accumTools, planStart.log];
          localTaskSteps = planStart.taskSteps;
          setRecentToolCalls((prev) => [planStart.log, ...prev].slice(0, 16));
          updateAssistant((msg) => ({ ...msg, toolCalls: accumTools, taskSteps: localTaskSteps }));

          let grepSummary = '';
          if (wantsGrep) {
            const termMatch = text.match(/(?:for|matching|grep)\s+["'`]?([A-Za-z0-9_.-]{2,40})["'`]?/i);
            const queryTerm = termMatch?.[1] ?? 'Hopf';
            const grepRes = await executeAgentTool(
              {
                name: 'workspace_grep',
                arguments: { query: queryTerm },
              },
              { readOnlyPlanMode: effectiveMode === 'plan' }
            );
            accumTools = [...accumTools, grepRes.log];
            grepSummary = grepRes.log.output;
            setRecentToolCalls((prev) => [grepRes.log, ...prev].slice(0, 16));
            updateAssistant((msg) => ({ ...msg, toolCalls: accumTools }));
          }

          if (wantsArtifact) {
            const artName = /implementation\s+plan/i.test(text)
              ? 'implementation_plan.md'
              : 'walkthrough.md';
            const artTitle =
              artName === 'implementation_plan.md'
                ? 'Workspace Implementation Plan'
                : 'Workspace Walkthrough';
            const mdLines = [
              `# ${artTitle}`,
              '',
              `Generated locally from UOR-R4 workspace (${files.length} files indexed on 4D Hopf S³).`,
              '',
              '## Workspace Summary',
              ...files.slice(0, 6).map((f) => `- \`${f.path}\` (${f.content.split('\n').length} lines)`),
              ...(grepSummary
                ? ['', '## Workspace Search Matches', ...grepSummary.split('\n').slice(0, 12).map((l) => `- \`${l}\``)]
                : []),
            ].join('\n');
            const artRes = await executeAgentTool(
              {
                name: 'artifact_write',
                arguments: { name: artName, title: artTitle, content: mdLines },
              },
              { readOnlyPlanMode: effectiveMode === 'plan' }
            );
            accumTools = [...accumTools, artRes.log];
            if (artRes.artifact) localArtifactNames = [artRes.artifact.name];
            setRecentToolCalls((prev) => [artRes.log, ...prev].slice(0, 16));
            updateAssistant((msg) => ({
              ...msg,
              toolCalls: accumTools,
              artifactNames: localArtifactNames,
            }));
          }

          const completedSteps: AgentTaskStep[] = initialSteps.map((s) => ({ ...s, status: 'done' }));
          const planDone = await executeAgentTool(
            { name: 'task_plan', arguments: { steps: completedSteps } },
            { readOnlyPlanMode: effectiveMode === 'plan' }
          );
          localTaskSteps = planDone.taskSteps;
          updateAssistant((msg) => ({ ...msg, taskSteps: localTaskSteps }));
        }

        const sovereignMode = effectiveMode === 'plan' ? 'agent' : effectiveMode;
        const result = await GLOBAL_SOVEREIGN_ENGINE.runSovereignTurn(
          promptWithContext,
          sovereignMode,
          activeFile ?? undefined,
          attached,
          files,
          {
            allowOnlineTools,
            execLinux: async (command) => {
              await GLOBAL_BROWSER_FS.hydrateFromIndexedDb();
              const vmRes = await GLOBAL_VM_ROUTER.exec(command, {
                cwd: '/workspace',
                echoToTerminal: true,
              });
              const body = [vmRes.stdout, vmRes.stderr].filter(Boolean).join('\n').trim();
              setAgentExecMirror({
                id: Date.now(),
                command,
                cwd: vmRes.cwd || '/workspace',
                output: body,
                exitCode: vmRes.exitCode,
                engine: vmRes.engine,
              });
              void refreshWorkspaceFiles();
              return {
                stdout: vmRes.stdout,
                stderr: vmRes.stderr,
                exitCode: vmRes.exitCode,
                mode: 'browser-virtual-shell' as const,
              };
            },
            webSearch: async (query) => {
              try {
                const res = await searchOpenWeb(query, { limitPerSource: 3 });
                const sources = res.results.map((r) => ({
                  title: `[${r.source}] ${r.title}`,
                  url: r.url,
                  snippet: r.snippet,
                }));
                return {
                  ok: sources.length > 0,
                  summary:
                    sources.length > 0
                      ? `Found ${sources.length} open-web result(s) for "${query}".`
                      : `No results found for "${query}".`,
                  sources,
                };
              } catch (err) {
                return {
                  ok: false,
                  summary: err instanceof Error ? err.message : 'Open-web search failed.',
                  sources: [],
                };
              }
            },
            githubFetch: async (repoSpec) => {
              if (isStaticDeployment()) {
                return fetchPublicGitHubRepoSummary(repoSpec);
              }
              try {
                const res = await fetch('/api/net/github', {
                  method: 'POST',
                  headers: {
                    'Content-Type': 'application/json',
                    'X-Requested-With': 'uor-r4-studio',
                  },
                  body: JSON.stringify({ repo: repoSpec }),
                });
                if (probeResponseLooksStatic(res)) {
                  return fetchPublicGitHubRepoSummary(repoSpec);
                }
                if (res.ok) {
                  return (await res.json()) as {
                    ok: boolean;
                    repo: string;
                    description: string;
                    stars?: number;
                    language?: string;
                    files: { path: string; content: string }[];
                    summary: string;
                  };
                }
              } catch {
                // Offline
              }
              return {
                ok: false,
                repo: repoSpec,
                description: '',
                files: [],
                summary: 'Network unavailable.',
              };
            },
            runStudioAction: (act) => {
              if (act.action === 'run_d11_benchmark') {
                const bench = GLOBAL_UOR_RUNTIME.runThroughputBenchmark(act.steps ?? 25000);
                setBenchmarkResult(bench);
                return `Measured **${bench.tokensPerSec.toLocaleString()} tok/s** (${bench.latencyUsPerToken} µs/tok · D11 integer routing kernel).`;
              }
              return `Completed ${act.action}`;
            },
          },
          {
            onPhase: (phase, activeTool) => {
              setActiveStreamPhase(phase);
              updateAssistant((msg) => ({
                ...msg,
                streamPhase: phase,
                activeToolName: activeTool,
              }));
            },
            onThoughtChunk: (delta, liveEvents, computeUs, tokPerSec) => {
              accumThought += delta;
              accumLiveTokens = [...accumLiveTokens, ...liveEvents].slice(-24);
              setManifold(GLOBAL_UOR_RUNTIME.getLatestManifold());
              setLiveBackdropTokens(accumLiveTokens);
              setPulseCounter((c) => c + 1);
              updateAssistant((msg) => ({
                ...msg,
                thoughtText: accumThought,
                liveTokens: accumLiveTokens,
                streamStats: {
                  elapsedMs: Math.max(1, Math.round(performance.now() - turnStartMs)),
                  streamedTokens: accumLiveTokens.length,
                  streamTokPerSec: tokPerSec,
                  d11IngestTokPerSec: tokPerSec,
                  d11ComputeUs: computeUs,
                  modelName: '4d-hopf-local',
                },
              }));
            },
            onToolStart: (name) => {
              updateAssistant((msg) => ({
                ...msg,
                streamPhase: 'tool',
                activeToolName: name,
              }));
            },
            onToolResult: (entry) => {
              accumTools = [...accumTools, entry];
              setRecentToolCalls((prev) => [entry, ...prev].slice(0, 12));
              updateAssistant((msg) => ({
                ...msg,
                toolCalls: accumTools,
                activeToolName: undefined,
              }));
            },
            onTextChunk: (delta, liveEvents, computeUs, tokPerSec) => {
              accumReply += delta;
              accumLiveTokens = [...accumLiveTokens, ...liveEvents].slice(-24);
              setManifold(GLOBAL_UOR_RUNTIME.getLatestManifold());
              setLiveBackdropTokens(accumLiveTokens);
              setPulseCounter((c) => c + 1);
              updateAssistant((msg) => ({
                ...msg,
                content: accumReply,
                liveTokens: accumLiveTokens,
                streamPhase: 'streaming',
                streamStats: {
                  elapsedMs: Math.max(1, Math.round(performance.now() - turnStartMs)),
                  streamedTokens: accumLiveTokens.length,
                  streamTokPerSec: tokPerSec,
                  d11IngestTokPerSec: tokPerSec,
                  d11ComputeUs: computeUs,
                  modelName: '4d-hopf-local',
                },
              }));
            },
          }
        );

        if (result.importedFiles && result.importedFiles.length > 0) {
          const merged = [...files];
          for (const imp of result.importedFiles) {
            const idx = merged.findIndex((f) => f.path === imp.path);
            if (idx >= 0) merged[idx] = imp;
            else merged.push(imp);
            syncFileToLinuxWorkspace(imp.path, imp.content);
          }
          setFiles(merged);
          GLOBAL_UOR_RUNTIME.indexWorkspace(merged);
        }

        const seenToolKeys = new Set(
          accumTools.map((t) => `${t.name}:${JSON.stringify(t.args)}:${t.output}`)
        );
        const mergedTools = [
          ...accumTools,
          ...result.toolCalls.filter(
            (t) => !seenToolKeys.has(`${t.name}:${JSON.stringify(t.args)}:${t.output}`)
          ),
        ];
        const elapsedMs = Math.max(1, Math.round(performance.now() - turnStartMs));
        const d11TurnTokens: FullTurnTokenInput[] = [
          ...tokenizeTextForAudit(text, 36).map((t) => ({
            phase: 'ingest' as const,
            tokenId: t.tokenId,
            piece: t.piece,
            prob: 1,
            entropyBits: 0,
          })),
          ...(result.thought
            ? tokenizeTextForAudit(result.thought, 48).map((t) => ({
                phase: 'thought' as const,
                tokenId: t.tokenId,
                piece: t.piece,
              }))
            : []),
          ...mergedTools.map((l, idx) => ({
            phase: 'tool' as const,
            tokenId: 40000 + idx,
            piece: `${l.name}()`,
            toolName: l.name,
          })),
          ...tokenizeTextForAudit(result.reply, 72).map((t) => ({
            phase: 'answer' as const,
            tokenId: t.tokenId,
            piece: t.piece,
          })),
        ];
        const fullD11Trace = buildFullTurnOtelTrace({
          promptSummary: text.slice(0, 96),
          totalDurationUs: Math.max(result.totalIntegerComputeUs, elapsedMs * 1000),
          tokens: d11TurnTokens,
          toolSpans: mergedTools.map((l) => ({
            name: l.name,
            ok: l.ok,
            durationMs: 2,
            summary: l.output.slice(0, 140),
          })),
          provenance: {
            promptText: text,
            modelId: '4d-hopf-local',
            backend: 'd11-integer-s3',
            promptTokens: Math.max(1, Math.ceil(text.length / 4)),
            kvCachedTokens: 0,
            attachedFiles: attachedPaths,
            ragChunks: [],
            activeSkills: installedSkills.filter((s) => s.enabled).map((s) => s.name),
            thinkingBudgetTokens: 0,
            totalToolCalls: mergedTools.length,
          },
        });
        recordFullTurnTrace(fullD11Trace);
        recordTraceToServer(fullD11Trace);
        updateAssistant((msg) => ({
          ...msg,
          content: result.reply,
          thoughtText: result.thought,
          toolCalls: mergedTools,
          taskSteps: localTaskSteps,
          artifactNames: localArtifactNames.length > 0 ? localArtifactNames : undefined,
          proposedEdit: result.proposedEdit,
          stepReport: result.stepReport,
          liveTokens: accumLiveTokens,
          isStreaming: false,
          streamPhase: 'done',
          activeToolName: undefined,
          streamStats: {
            elapsedMs,
            streamedTokens: result.tokensProcessed,
            streamTokPerSec: result.trueD11TokensPerSec,
            d11IngestTokPerSec: result.trueD11TokensPerSec,
            d11ComputeUs: result.totalIntegerComputeUs,
            modelName: '4d-hopf-local',
          },
        }));

        setManifold(result.stepReport.manifold);
        setCliffordVersion((v) => v + 1);
        setPulseCounter((c) => c + 1);
        setActiveStreamPhase('done');
        const autoPlanName = finalizePlanArtifactIfNeeded(
          result.reply,
          localArtifactNames.length
        );
        if (autoPlanName) {
          updateAssistant((msg) => ({
            ...msg,
            artifactNames: [...(msg.artifactNames ?? []), autoPlanName],
          }));
        }
        notifyTurnCompleteIfAway(result.reply);
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : 'Local agent error.';
        updateAssistant((msg) => ({
          ...msg,
          content: message,
          taskSteps: finalizeTurnTaskSteps(msg.taskSteps, {
            ok: false,
            aborted: /abort/i.test(message),
            executedActionTools: msg.toolCalls?.filter((l) => l.name !== 'task_plan').length ?? 0,
          }),
          isError: true,
          isStreaming: false,
          streamPhase: 'done',
          activeToolName: undefined,
        }));
        setActiveStreamPhase('done');
      } finally {
        setIsGenerating(false);
      }
    },
    [
      activeArtifactId,
      activeFile,
      activeMcpTools,
      activeModelLabel,
      activeNativeUorl,
      activeSessionId,
      activeSkillsContext,
      agentExecMirror,
      allowOnlineTools,
      artifacts,
      attachedPaths,
      benchmarkResult?.tokensPerSec,
      chatMode,
      convertedStatus,
      enabledTools,
      endpointProfiles,
      executeAgentTool,
      extraContextChips,
      fileSnapshots,
      files,
      generationSettings.customInstructions,
      generationSettings.temperature,
      generationSettings.topP,
      githubConnection.activeRepo?.repo,
      harnessTarget,
      localFolderName,
      manifold.radialShell,
      manifold.tokensPerSec,
      manifold.uorAddress,
      maxOutputTokens,
      messages,
      openArtifactInInspector,
      preserve4DFiber,
      projectRulesContext,
      pushToast,
      recordFullTurnTrace,
      recordTraceToServer,
      syncFileToLinuxWorkspace,
      thinkingBudget,
      traces,
      upsertArtifact,
      useSparsemax,
      useSpeculativeD11,
    ]
  );

  const handleEditMessage = useCallback(
    (messageId: string, newText: string) => {
      const idx = messages.findIndex((m) => m.id === messageId);
      if (idx < 0 || isGenerating) return;
      const targetMsg = messages[idx];
      const prior = messages.slice(0, idx);
      const removedIds = new Set(messages.slice(idx).map((m) => m.id));
      setCheckpointsByMessageId((prev) => {
        const next: Record<string, TurnCheckpoint> = {};
        for (const [k, v] of Object.entries(prev)) {
          if (!removedIds.has(k)) next[k] = v;
        }
        return next;
      });
      GLOBAL_CONVERTED_MODEL_CLIENT.resetConversation().catch(() => {});
      void handleSendMessage(newText, targetMsg.mode, prior, targetMsg.attachedImages);
    },
    [handleSendMessage, isGenerating, messages]
  );

  const handleRegenerateMessage = useCallback(
    (messageId: string) => {
      const idx = messages.findIndex((m) => m.id === messageId);
      if (idx < 0 || isGenerating) return;
      let userIdx = -1;
      for (let i = idx - 1; i >= 0; i--) {
        if (messages[i].role === 'user') {
          userIdx = i;
          break;
        }
      }
      if (userIdx < 0) return;
      const prior = messages.slice(0, userIdx);
      const removedIds = new Set(messages.slice(userIdx).map((m) => m.id));
      setCheckpointsByMessageId((prev) => {
        const next: Record<string, TurnCheckpoint> = {};
        for (const [k, v] of Object.entries(prev)) {
          if (!removedIds.has(k)) next[k] = v;
        }
        return next;
      });
      const userTurn = messages[userIdx];
      GLOBAL_CONVERTED_MODEL_CLIENT.resetConversation().catch(() => {});
      void handleSendMessage(userTurn.content, userTurn.mode, prior, userTurn.attachedImages);
    },
    [handleSendMessage, isGenerating, messages]
  );

  const handleExportConversation = useCallback(() => {
    const activeSession = sessions.find((s) => s.id === activeSessionId);
    const title = activeSession?.title || 'UOR-R4 Conversation';
    const md = formatConversationAsMarkdown(
      title,
      messages.map((m) => ({
        role: m.role,
        content: m.content,
        timestamp: m.timestamp,
        engineLabel: m.role === 'assistant' ? (m.engineLabel ?? activeModelLabel) : undefined,
      }))
    );
    const slug = title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '')
      .slice(0, 40) || 'conversation';
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${slug}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }, [activeModelLabel, activeSessionId, messages, sessions]);

  // Auto-dispatch queued follow-up prompts sequentially once the current stream finishes
  const queuedDispatchLockRef = useRef(false);
  useEffect(() => {
    if (isGenerating || queuedMessages.length === 0 || queuedDispatchLockRef.current) return;
    queuedDispatchLockRef.current = true;
    const [nextPrompt, ...rest] = queuedMessages;
    const [nextImages, ...restImages] = queuedImagesRef.current;
    queuedImagesRef.current = restImages;
    setQueuedMessages(rest);
    void Promise.resolve(handleSendMessage(nextPrompt, undefined, undefined, nextImages)).finally(() => {
      queuedDispatchLockRef.current = false;
    });
  }, [isGenerating, queuedMessages, handleSendMessage]);

  const handleSendQueuedNow = useCallback(
    (index: number) => {
      const target = queuedMessages[index];
      if (!target) return;
      const targetImages = queuedImagesRef.current[index];
      queuedImagesRef.current = queuedImagesRef.current.filter((_, i) => i !== index);
      setQueuedMessages((prev) => prev.filter((_, i) => i !== index));
      if (isGenerating) {
        handleStopGenerating();
        window.setTimeout(() => {
          void handleSendMessage(target, undefined, undefined, targetImages);
        }, 60);
      } else {
        void handleSendMessage(target, undefined, undefined, targetImages);
      }
    },
    [handleSendMessage, handleStopGenerating, isGenerating, queuedMessages]
  );

  sendMessageRef.current = handleSendMessage;

  const activePlanInfo = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      const steps = messages[i].taskSteps;
      if (steps && steps.length > 0) {
        const logs = messages[i].toolCalls ?? [];
        let targetFilePath: string | null = null;
        for (let j = logs.length - 1; j >= 0; j--) {
          const log = logs[j];
          if (
            log.name === 'workspace_read' ||
            log.name === 'workspace_replace' ||
            log.name === 'workspace_write'
          ) {
            const p = typeof log.args?.path === 'string' ? log.args.path.trim() : '';
            if (p) {
              targetFilePath = p;
              break;
            }
          }
        }
        return {
          messageId: messages[i].id,
          steps,
          targetFilePath: targetFilePath ?? (activeFilePath || null),
        };
      }
    }
    return {
      messageId: null as string | null,
      steps: manualPlanSteps,
      targetFilePath: activeFilePath || null,
    };
  }, [activeFilePath, manualPlanSteps, messages]);

  activePlanInfoRef.current = activePlanInfo;

  const handleToggleTaskStep = useCallback(
    (messageId: string | null, stepIndex: number) => {
      if (messageId === null) {
        setManualPlanSteps((prev) =>
          prev.map((s, idx) =>
            idx === stepIndex
              ? { ...s, status: s.status === 'done' ? 'pending' : 'done' }
              : s
          )
        );
        return;
      }
      setMessages((prev) =>
        prev.map((m) => {
          if (m.id !== messageId || !m.taskSteps) return m;
          const nextSteps = m.taskSteps.map((s, idx) =>
            idx === stepIndex
              ? { ...s, status: s.status === 'done' ? ('pending' as const) : ('done' as const) }
              : s
          );
          return { ...m, taskSteps: nextSteps };
        })
      );
    },
    []
  );

  const handleRunTaskStep = useCallback(
    (stepTitle: string) => {
      setCenterView('agent');
      setMobilePane('main');
      const planTarget = activePlanInfo.targetFilePath ?? (activeFilePath || null);
      const prompt = planTarget
        ? `Execute this planned step on ${planTarget} using workspace_read and workspace_replace: ${stepTitle}`
        : `Execute this planned step using workspace_read and workspace_replace: ${stepTitle}`;
      if (plannerExecutorPairingRef.current.enabled) {
        applyPairingTargetRef.current?.(plannerExecutorPairingRef.current.executorTargetKey);
      }
      void sendMessageRef.current?.(prompt, 'agent');
    },
    [activeFilePath, activePlanInfo.targetFilePath]
  );

  const handleExecuteTaskPlan = useCallback(
    (steps: readonly AgentTaskStep[]) => {
      const remaining = steps.filter((s) => s.status !== 'done').map((s) => s.title);
      if (remaining.length === 0) return;
      setCenterView('agent');
      setMobilePane('main');
      const planTarget = activePlanInfo.targetFilePath ?? (activeFilePath || null);
      const prompt = [
        'Execute the remaining planned steps in order and mark progress:',
        ...remaining.map((title, idx) => `${idx + 1}. ${title}`),
        '',
        ...(planTarget ? [`Target file: ${planTarget}`] : []),
        'Inspect the file with workspace_read and apply concrete improvements directly with workspace_replace.',
      ].join('\n');
      if (plannerExecutorPairingRef.current.enabled) {
        applyPairingTargetRef.current?.(plannerExecutorPairingRef.current.executorTargetKey);
      }
      void sendMessageRef.current?.(prompt, 'agent');
    },
    [activeFilePath, activePlanInfo.targetFilePath]
  );

  const handleAddManualPlanStep = useCallback(
    (title: string) => {
      const clean = title.trim();
      if (!clean) return;
      if (activePlanInfo.messageId) {
        const targetId = activePlanInfo.messageId;
        setMessages((prev) =>
          prev.map((m) =>
            m.id === targetId && m.taskSteps
              ? { ...m, taskSteps: [...m.taskSteps, { title: clean, status: 'pending' as const }] }
              : m
          )
        );
      } else {
        setManualPlanSteps((prev) => [...prev, { title: clean, status: 'pending' }]);
      }
    },
    [activePlanInfo.messageId]
  );

  const handleClearTaskPlan = useCallback(() => {
    if (activePlanInfo.messageId) {
      const targetId = activePlanInfo.messageId;
      setMessages((prev) =>
        prev.map((m) => (m.id === targetId ? { ...m, taskSteps: undefined } : m))
      );
    }
    setManualPlanSteps([]);
  }, [activePlanInfo.messageId]);

  const handleLaunchSubagent = useCallback(
    (roleInput: string, promptInput: string): StudioSubagentRecord => {
      const role = roleInput.trim() || 'Researcher';
      const prompt = promptInput.trim();
      const id = `sub-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      const controller = new AbortController();
      subagentAbortsRef.current.set(id, controller);

      const initialRecord: StudioSubagentRecord = {
        id,
        role,
        prompt,
        status: 'running',
        startedAt: Date.now(),
        summary: 'Scanning workspace files…',
        toolCount: 1,
      };
      setSubagents((prev) => [initialRecord, ...prev].slice(0, 12));
      setRightInspectorTab('tasks');
      setShowRightPanel(true);

      void (async () => {
        try {
          const workspaceSnapshot = filesRef.current;
          const stopWords = new Set([
            'find',
            'where',
            'what',
            'with',
            'from',
            'that',
            'this',
            'into',
            'about',
            'how',
            'does',
            'work',
            'show',
            'check',
            'inspect',
            'analyze',
            'summarize',
            'review',
          ]);
          const keywords = Array.from(
            new Set(
              prompt
                .toLowerCase()
                .split(/[^a-z0-9_.-]+/)
                .filter((tok) => tok.length >= 3 && !stopWords.has(tok))
            )
          ).slice(0, 5);

          const matchedFiles = new Map<string, string[]>();
          let grepHitCount = 0;
          for (const kw of keywords) {
            const hits = grepWorkspaceFiles(workspaceSnapshot, kw, { maxMatches: 8 });
            for (const h of hits) {
              grepHitCount += 1;
              const arr = matchedFiles.get(h.path) ?? [];
              if (arr.length < 4) {
                arr.push(`L${h.line}: ${h.preview.trim()}`);
              }
              matchedFiles.set(h.path, arr);
            }
          }
          for (const wf of workspaceSnapshot) {
            const lowerPath = wf.path.toLowerCase();
            if (keywords.some((kw) => lowerPath.includes(kw)) && !matchedFiles.has(wf.path)) {
              matchedFiles.set(wf.path, ['(filename match)']);
            }
          }

          const topPaths = Array.from(matchedFiles.keys()).slice(0, 4);
          const snippetBlocks = topPaths
            .map((path) => {
              const wf = workspaceSnapshot.find((f) => f.path === path);
              const hits = matchedFiles.get(path) ?? [];
              const excerpt = wf ? wf.content.split('\n').slice(0, 28).join('\n') : '';
              return `### ${path}\nHits: ${hits.join(' | ')}\n\`\`\`\n${excerpt}\n\`\`\``;
            })
            .join('\n\n');

          if (controller.signal.aborted) {
            throw new DOMException('Subagent cancelled', 'AbortError');
          }

          let output = '';
          let toolCount = 1 + keywords.length;
          let modeNote = 'workspace scan';

          if (harnessTarget.kind === 'browser-endpoint') {
            const cleanTargetBase = (harnessTarget.baseUrl ?? '').replace(/\/+$/, '');
            const matchedProfile =
              endpointProfilesRef.current.find((p) => p.id === harnessTarget.endpointId) ??
              (cleanTargetBase
                ? endpointProfilesRef.current.find(
                    (p) => p.baseUrl.replace(/\/+$/, '') === cleanTargetBase
                  )
                : undefined);
            const resolvedBase = (cleanTargetBase || matchedProfile?.baseUrl || '').replace(
              /\/+$/,
              ''
            );
            if (resolvedBase) {
              const chatUrl = normalizeBrowserEndpointUrl(resolvedBase, '/chat/completions');
              const headers: Record<string, string> = { 'Content-Type': 'application/json' };
              if (matchedProfile?.apiKey?.trim()) {
                headers.Authorization = `Bearer ${matchedProfile.apiKey.trim()}`;
              }
              const res = await fetch(chatUrl, {
                method: 'POST',
                headers,
                signal: controller.signal,
                body: JSON.stringify({
                  model: harnessTarget.model,
                  messages: [
                    {
                      role: 'system',
                      content: `You are a concise ${role} subagent inside UOR-R4 Studio. Cite exact file paths and summarize findings clearly in Markdown bullet points.`,
                    },
                    {
                      role: 'user',
                      content: `Task: ${prompt}\n\nWorkspace matches (${workspaceSnapshot.length} files indexed):\n${snippetBlocks || workspaceSnapshot.map((f) => `- ${f.path}`).join('\n')}`,
                    },
                  ],
                  stream: false,
                  max_tokens: 380,
                  temperature: 0.2,
                }),
              });
              if (res.ok) {
                const payload = (await res.json()) as {
                  choices?: Array<{ message?: { content?: string } }>;
                };
                const textOut = payload.choices?.[0]?.message?.content?.trim() ?? '';
                if (textOut) {
                  output = textOut;
                  toolCount += 1;
                  modeNote = `endpoint ${harnessTarget.model}`;
                }
              }
            }
          } else if (
            harnessTarget.kind === 'converted-local' &&
            convertedStatus.loaded &&
            !isGeneratingRef.current
          ) {
            const res = await GLOBAL_CONVERTED_MODEL_CLIENT.generateChat(
              [
                {
                  role: 'system',
                  content: `You are a concise ${role} subagent inside UOR-R4 Studio. Summarize findings concisely with exact file paths.`,
                },
                {
                  role: 'user',
                  content: `Task: ${prompt}\n\nMatched files:\n${snippetBlocks || workspaceSnapshot.slice(0, 8).map((f) => `- ${f.path}`).join('\n')}`,
                },
              ],
              { maxNewTokens: 256, temperature: 0.2 }
            );
            const cleaned = splitModelThinkingOutput(res.text, false).answerText.trim();
            if (cleaned) {
              output = cleaned;
              toolCount += 1;
              modeNote = 'local model';
            }
          }

          if (!output) {
            const matchLines = Array.from(matchedFiles.entries())
              .slice(0, 8)
              .map(([p, hits]) => `- ${p}: ${hits.join(' | ')}`);
            output = [
              `Role: ${role} (deterministic workspace scan${isGeneratingRef.current ? ' · main GPU busy' : ''})`,
              `Indexed files: ${workspaceSnapshot.length} · Keywords: ${keywords.join(', ') || 'all files'} · Line hits: ${grepHitCount}`,
              '',
              matchLines.length > 0
                ? matchLines.join('\n')
                : `Workspace files:\n${workspaceSnapshot.slice(0, 10).map((f) => `- ${f.path} (${f.content.split('\n').length} lines)`).join('\n')}`,
            ].join('\n');
          }

          if (controller.signal.aborted) {
            throw new DOMException('Subagent cancelled', 'AbortError');
          }

          const summary =
            matchedFiles.size > 0
              ? `Found ${matchedFiles.size} matching file(s) via ${modeNote}`
              : `Completed via ${modeNote} (${workspaceSnapshot.length} files checked)`;

          setSubagents((prev) =>
            prev.map((item) =>
              item.id === id
                ? {
                    ...item,
                    status: 'done',
                    finishedAt: Date.now(),
                    summary,
                    output,
                    toolCount,
                  }
                : item
            )
          );
          if (subagentAutoHandbackRef.current && output) {
            const payload = `[Subagent Completed · ${role}]:\n${output}`;
            if (isGeneratingRef.current) {
              setQueuedMessages((q) => [...q, payload]);
            } else {
              void sendMessageRef.current?.(payload);
            }
          } else {
            pushToast(`Subagent ${role} finished`, 'success', summary);
          }
        } catch (err) {
          const isAbort = err instanceof DOMException && err.name === 'AbortError';
          const msg = err instanceof Error ? err.message : String(err);
          setSubagents((prev) =>
            prev.map((item) =>
              item.id === id
                ? {
                    ...item,
                    status: isAbort ? 'cancelled' : 'failed',
                    finishedAt: Date.now(),
                    summary: isAbort ? 'Cancelled by user' : `Failed: ${msg.slice(0, 80)}`,
                    output: isAbort ? item.output : msg,
                  }
                : item
            )
          );
        } finally {
          subagentAbortsRef.current.delete(id);
        }
      })();

      return initialRecord;
    },
    [convertedStatus.loaded, harnessTarget]
  );

  launchSubagentRef.current = handleLaunchSubagent;

  const handleCancelSubagent = useCallback((id: string) => {
    subagentAbortsRef.current.get(id)?.abort();
    setSubagents((prev) =>
      prev.map((s) =>
        s.id === id && (s.status === 'running' || s.status === 'queued')
          ? { ...s, status: 'cancelled', finishedAt: Date.now(), summary: 'Cancelled by user' }
          : s
      )
    );
  }, []);

  const handleDismissSubagent = useCallback((id: string) => {
    subagentAbortsRef.current.get(id)?.abort();
    setSubagents((prev) => prev.filter((s) => s.id !== id));
  }, []);

  const handleInsertSubagentResult = useCallback(
    (subagent: StudioSubagentRecord) => {
      const payload = `[Subagent · ${subagent.role}]:\n${subagent.output ?? subagent.summary}`;
      setCenterView('agent');
      setMobilePane('main');
      setPendingComposerInsert({ text: payload, nonce: Date.now() });
      pushToast(`Inserted ${subagent.role} report into chat`, 'info');
    },
    [pushToast]
  );

  const handleSaveSubagentArtifact = useCallback(
    (subagent: StudioSubagentRecord) => {
      const slug = subagent.role.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'worker';
      const art = upsertArtifact(
        `subagent-${slug}.md`,
        `Subagent Report · ${subagent.role}`,
        `# ${subagent.role}\n\n**Task:** ${subagent.prompt}\n\n${subagent.output ?? subagent.summary}\n`
      );
      openArtifactInInspector(art.id);
      pushToast(`Saved ${art.name}`, 'success');
    },
    [openArtifactInInspector, pushToast, upsertArtifact]
  );

  const handleFollowUpSubagent = useCallback(
    (subagentId: string, followUpText: string) => {
      const clean = followUpText.trim();
      if (!clean) return;
      const existing = subagents.find((s) => s.id === subagentId);
      if (!existing) return;
      const priorOut = existing.output ?? existing.summary;
      const controller = new AbortController();
      subagentAbortsRef.current.set(subagentId, controller);
      setSubagents((prev) =>
        prev.map((s) =>
          s.id === subagentId
            ? { ...s, status: 'running', summary: `Follow-up: ${clean.slice(0, 60)}` }
            : s
        )
      );
      void (async () => {
        try {
          const snapshot = filesRef.current;
          let reply = '';
          let toolCount = existing.toolCount;
          if (harnessTarget.kind === 'browser-endpoint') {
            const matchedProfile = endpointProfilesRef.current.find(
              (p) => p.id === harnessTarget.endpointId
            );
            const base = (harnessTarget.baseUrl || matchedProfile?.baseUrl || '').replace(/\/+$/, '');
            if (base) {
              const chatUrl = normalizeBrowserEndpointUrl(base, '/chat/completions');
              const headers: Record<string, string> = { 'Content-Type': 'application/json' };
              if (matchedProfile?.apiKey?.trim()) {
                headers.Authorization = `Bearer ${matchedProfile.apiKey.trim()}`;
              }
              const res = await fetch(chatUrl, {
                method: 'POST',
                headers,
                signal: controller.signal,
                body: JSON.stringify({
                  model: harnessTarget.model,
                  messages: [
                    {
                      role: 'system',
                      content: `You are ${existing.role} subagent. Continue from your prior findings.`,
                    },
                    { role: 'user', content: existing.prompt },
                    { role: 'assistant', content: priorOut },
                    { role: 'user', content: clean },
                  ],
                  stream: false,
                  max_tokens: 320,
                  temperature: 0.2,
                }),
              });
              if (res.ok) {
                const json = (await res.json()) as {
                  choices?: Array<{ message?: { content?: string } }>;
                };
                reply = json.choices?.[0]?.message?.content?.trim() ?? '';
                toolCount += 1;
              }
            }
          }
          if (!reply) {
            const hits = grepWorkspaceFiles(snapshot, clean.split(/\s+/)[0] ?? clean, {
              maxMatches: 6,
            });
            reply =
              hits.length > 0
                ? hits.map((h) => `- ${h.path}:${h.line} ${h.preview.trim()}`).join('\n')
                : `Indexed ${snapshot.length} workspace files for follow-up: "${clean}"`;
            toolCount += 1;
          }
          const combinedOutput = `${priorOut}\n\n---\n**Follow-up:** ${clean}\n${reply}`;
          setSubagents((prev) =>
            prev.map((s) =>
              s.id === subagentId
                ? {
                    ...s,
                    status: 'done',
                    finishedAt: Date.now(),
                    summary: `Updated (${toolCount} tool ops)`,
                    output: combinedOutput,
                    toolCount,
                  }
                : s
            )
          );
          if (subagentAutoHandbackRef.current) {
            const payload = `[Subagent Follow-up · ${existing.role}]:\n${reply}`;
            if (isGeneratingRef.current) setQueuedMessages((q) => [...q, payload]);
            else void sendMessageRef.current?.(payload);
          }
        } catch (err) {
          const isAbort = err instanceof DOMException && err.name === 'AbortError';
          setSubagents((prev) =>
            prev.map((s) =>
              s.id === subagentId
                ? {
                    ...s,
                    status: isAbort ? 'cancelled' : 'failed',
                    finishedAt: Date.now(),
                    summary: isAbort ? 'Cancelled' : 'Follow-up failed',
                  }
                : s
            )
          );
        } finally {
          subagentAbortsRef.current.delete(subagentId);
        }
      })();
    },
    [harnessTarget, subagents]
  );

  // Persist Scheduled Runs & run 1-second timer tick
  useEffect(() => {
    saveScheduledTasks(scheduledTasks);
  }, [scheduledTasks]);

  const handleCreateScheduledTask = useCallback(
    (spec: string): { ok: boolean; message: string } => {
      const parsed = parseScheduleCommandArgs(spec);
      if (parsed.action === 'clear') {
        setScheduledTasks([]);
        return { ok: true, message: 'Cleared all scheduled background runs.' };
      }
      if (parsed.action === 'list') {
        setRightInspectorTab('tasks');
        setShowRightPanel(true);
        return { ok: true, message: `${scheduledTasks.length} scheduled run(s) active.` };
      }
      if (parsed.action === 'error') {
        return { ok: false, message: parsed.message };
      }
      const now = Date.now();
      const newTask: StudioScheduledTask = {
        id: `sched-${now}-${Math.random().toString(36).slice(2, 6)}`,
        label: parsed.label,
        prompt: parsed.prompt,
        kind: parsed.kind,
        intervalMs: parsed.intervalMs,
        nextRunAt: now + parsed.intervalMs,
        runCount: 0,
        paused: false,
        createdAt: now,
      };
      setScheduledTasks((prev) => [newTask, ...prev].slice(0, 16));
      setRightInspectorTab('tasks');
      setShowRightPanel(true);
      return {
        ok: true,
        message: `Scheduled "${parsed.label}": ${parsed.prompt.slice(0, 80)}`,
      };
    },
    [scheduledTasks.length]
  );
  createScheduledTaskRef.current = handleCreateScheduledTask;

  const handleToggleSchedulePause = useCallback((id: string) => {
    setScheduledTasks((prev) =>
      prev.map((t) =>
        t.id === id
          ? {
              ...t,
              paused: !t.paused,
              nextRunAt: t.paused ? Date.now() + t.intervalMs : t.nextRunAt,
            }
          : t
      )
    );
  }, []);

  const handleDeleteScheduledTask = useCallback((id: string) => {
    setScheduledTasks((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const fireScheduledTask = useCallback((task: StudioScheduledTask) => {
    const prompt = `[Scheduled · ${task.label}] ${task.prompt}`;
    if (isGeneratingRef.current) {
      setQueuedMessages((q) => [...q, prompt]);
    } else {
      void sendMessageRef.current?.(prompt);
    }
    const now = Date.now();
    setScheduledTasks((prev) =>
      prev.map((t) =>
        t.id === task.id
          ? {
              ...t,
              runCount: t.runCount + 1,
              lastRunAt: now,
              nextRunAt: t.kind === 'interval' ? now + t.intervalMs : t.nextRunAt,
              paused: t.kind === 'once' ? true : t.paused,
            }
          : t
      )
    );
  }, []);

  const handleRunScheduleNow = useCallback(
    (id: string) => {
      const hit = scheduledTasks.find((t) => t.id === id);
      if (hit) fireScheduledTask(hit);
    },
    [fireScheduledTask, scheduledTasks]
  );

  useEffect(() => {
    const hasActive = scheduledTasks.some((t) => !t.paused);
    if (!hasActive) return;
    const timer = window.setInterval(() => {
      const now = Date.now();
      const due = scheduledTasks.find((t) => !t.paused && t.nextRunAt <= now);
      if (due) fireScheduledTask(due);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [fireScheduledTask, scheduledTasks]);

  const handleChangePlannerExecutorPairing = useCallback((next: PlannerExecutorPairing) => {
    setPlannerExecutorPairing(next);
    savePlannerExecutorPairing(next);
  }, []);

  const applyPairingTargetForMode = useCallback((targetKey: string) => {
    if (targetKey === 'hopf-local') {
      setHarnessTarget({ kind: 'hopf-local' });
      return;
    }
    if (targetKey === 'converted') {
      setHarnessTarget({ kind: 'converted-local' });
      return;
    }
    if (targetKey.startsWith('endpoint:')) {
      const rest = targetKey.slice('endpoint:'.length);
      const sep = rest.indexOf(':');
      if (sep > 0) {
        const endpointId = rest.slice(0, sep);
        const model = rest.slice(sep + 1);
        const prof = endpointProfilesRef.current.find((p) => p.id === endpointId);
        if (prof) {
          setHarnessTarget({
            kind: 'browser-endpoint',
            endpointId: prof.id,
            model,
            baseUrl: prof.baseUrl,
          });
        }
      }
    }
  }, []);
  applyPairingTargetRef.current = applyPairingTargetForMode;

  const handleChangeChatModeWithPairing = useCallback(
    (nextMode: ChatMode) => {
      setChatMode(nextMode);
      const pairing = plannerExecutorPairingRef.current;
      if (pairing.enabled) {
        if (nextMode === 'plan') {
          applyPairingTargetForMode(pairing.plannerTargetKey);
        } else if (nextMode === 'agent') {
          applyPairingTargetForMode(pairing.executorTargetKey);
        }
      }
    },
    [applyPairingTargetForMode]
  );

  const [queuedTerminalCommand, setQueuedTerminalCommand] = useState<QueuedTerminalCommand | null>(
    null
  );

  const handleRunCommandInTerminal = useCallback((command: string) => {
    const trimmed = command.trim();
    if (!trimmed) return;
    setCenterView((prev) =>
      prev === 'traces' || prev === 'telemetry' || prev === 'scoreboard' ? 'agent' : prev
    );
    setMobilePane('main');
    setShowTerminal(true);
    setQueuedTerminalCommand({ id: Date.now(), command: trimmed });
  }, []);

  const handleExecuteSlashCommand = useCallback(
    (name: SlashCommandName, args: string) => {
      if (name === 'clear') {
        handleNewSession();
        return;
      }
      if (name === 'compact') {
        if (messages.length <= 2) {
          pushToast('Conversation already compact', 'info', '2 or fewer turns in active thread');
          return;
        }
        const artifactNames = artifacts.map((a) => a.name);
        setMessages((prev) => {
          if (prev.length <= 2) return prev;
          const keepTail = prev.length > 6 ? 4 : 2;
          const older = prev.slice(0, -keepTail);
          const recent = prev.slice(-keepTail);
          const digest = buildStructuredCompactSummary(older, modifiedPaths, artifactNames);
          const summaryMsg: ChatMessage = {
            id: `compact-${Date.now()}`,
            role: 'assistant',
            mode: chatMode,
            content: digest,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          };
          return [summaryMsg, ...recent];
        });
        pushToast(
          'Compacted earlier turns',
          'success',
          'Built structured Context Summary (goals, files, verified commands)'
        );
        return;
      }
      if (name === 'schedule') {
        const res = handleCreateScheduledTask(args);
        pushToast(
          res.ok ? 'Scheduled Task' : 'Schedule Syntax',
          res.ok ? 'success' : 'info',
          res.message
        );
        return;
      }
      if (name === 'export') {
        if (messages.length === 0) {
          pushToast('Nothing to export yet', 'info', 'Send a message first');
          return;
        }
        handleExportConversation();
        return;
      }
      if (name === 'files') {
        void handleSendMessage(
          args ? `List workspace files matching ${args}.` : 'List all files in the workspace.'
        );
        return;
      }
      if (name === 'plan') {
        setChatMode('plan');
        void handleSendMessage(
          args
            ? `Create an implementation plan artifact for: ${args}`
            : 'Create an implementation plan artifact for the current workspace.',
          'plan'
        );
        return;
      }
      if (name === 'fast' || name === 'ask') {
        const nextMode: ChatMode = name === 'fast' ? 'agent' : 'ask';
        setChatMode(nextMode);
        if (args) {
          void handleSendMessage(args, nextMode);
        } else {
          pushToast(
            nextMode === 'agent' ? 'Switched to Fast Agent mode' : 'Switched to Ask (Read-Only) mode',
            'info'
          );
        }
        return;
      }
      if (name === 'terminal') {
        if (
          centerViewRef.current === 'traces' ||
          centerViewRef.current === 'telemetry' ||
          centerViewRef.current === 'scoreboard'
        ) {
          setCenterView('agent');
          setShowTerminal(true);
        } else {
          setShowTerminal((v) => !v);
        }
        setMobilePane('main');
        return;
      }
      if (name === 'theme') {
        const q = args.trim().toLowerCase();
        const order: readonly StudioThemeId[] = ['obsidian', 'midnight', 'daylight'];
        const labels: Record<StudioThemeId, string> = {
          obsidian: 'Hopf Liquid Glass',
          midnight: 'Midnight Slate',
          daylight: 'Daylight Glass',
        };
        let nextTheme: StudioThemeId;
        if (q === 'obsidian' || q === 'hopf' || q === 'dark') nextTheme = 'obsidian';
        else if (q === 'midnight' || q === 'slate') nextTheme = 'midnight';
        else if (q === 'daylight' || q === 'light') nextTheme = 'daylight';
        else {
          const idx = order.indexOf(studioTheme);
          nextTheme = order[(idx + 1) % order.length];
        }
        setStudioTheme(nextTheme);
        pushToast(`Theme: ${labels[nextTheme]}`, 'info');
        return;
      }
      if (name === 'settings') {
        openSettings('general');
        return;
      }
      if (name === 'help') {
        setShowShortcutsModal(true);
        return;
      }
      if (name === 'split') {
        setCenterView((prev) => (prev === 'agent' || prev === 'files' ? prev : 'agent'));
        setMobilePane('main');
        toggleSplitWorkspace();
        pushToast(
          splitWorkspace ? 'Single-pane view active' : 'Dual-pane Split active',
          'info',
          'Agent & Code Editor side-by-side (⌘\\)'
        );
        return;
      }
      if (name === 'diff') {
        setRightInspectorTab('tasks');
        setShowRightPanel(true);
        if (modifiedPaths.length > 0) {
          if (!splitWorkspace) toggleSplitWorkspace(true);
          handleSelectFileAtLine(modifiedPaths[0], undefined, true);
          pushToast(`Reviewing ${modifiedPaths.length} modified file(s)`, 'info', modifiedPaths[0]);
        } else {
          pushToast('No pending workspace diffs', 'info', 'All workspace files are clean');
        }
        return;
      }
      if (name === 'pr') {
        setPrDrawerMode('create');
        setShowPrDrawer(true);
        return;
      }
      if (name === 'merge') {
        setPrDrawerMode('review');
        setShowPrDrawer(true);
        return;
      }
      if (name === 'hopf') {
        handleToggle4DFiber();
        pushToast(
          preserve4DFiber ? 'Switched to 2D Ablated Hopf control' : 'Enabled 4D Kept-Fibre Hopf manifold',
          'info'
        );
        return;
      }
      if (name === 'bench') {
        setCenterView('scoreboard');
        setMobilePane('main');
        return;
      }
      if (name === 'snippet') {
        setOpenSnippetsNonce((n) => n + 1);
        return;
      }
      if (name === 'learn') {
        const cleanRule = args.trim();
        if (!cleanRule) {
          openSettings('tools', 'rules');
          return;
        }
        const saved = handleAddStudioMemory({ kind: 'rule', content: cleanRule });
        pushToast('Saved rule to Studio Memory', 'success', saved.title);
        setMessages((prev) => [
          ...prev,
          {
            id: `learn-${Date.now()}`,
            role: 'assistant',
            mode: chatMode,
            content: `Saved persistent Studio rule **${saved.title}**:\n> ${saved.content}\n\nManage active rules anytime in **Settings → Rules & Memory**.`,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          },
        ]);
        return;
      }
      if (name === 'focus') {
        toggleFocusMode();
        return;
      }
      if (name === 'rewind') {
        const latestCp = [...messages]
          .reverse()
          .map((m) => checkpointsByMessageId[m.id])
          .find((cp): cp is TurnCheckpoint => Boolean(cp));
        if (latestCp) {
          handleRewindToCheckpoint(latestCp);
        } else {
          pushToast('No turn checkpoint available yet', 'warning');
        }
        return;
      }
      if (name === 'run') {
        const cmd = args.trim() || 'uname -a && ls -la';
        handleRunCommandInTerminal(cmd);
        pushToast('Running in Terminal', 'info', cmd);
      }
    },
    [
      chatMode,
      checkpointsByMessageId,
      handleAddStudioMemory,
      handleExportConversation,
      handleNewSession,
      handleRewindToCheckpoint,
      handleRunCommandInTerminal,
      handleSelectFileAtLine,
      handleSendMessage,
      handleToggle4DFiber,
      messages,
      modifiedPaths,
      openSettings,
      preserve4DFiber,
      pushToast,
      splitWorkspace,
      studioTheme,
      toggleFocusMode,
      toggleSplitWorkspace,
    ]
  );

  const handleExecuteWorkflow = useCallback(
    (workflow: DiscoveredSlashWorkflow, args: string) => {
      setCenterView('agent');
      setMobilePane('main');
      void handleSendMessage(expandWorkflowPrompt(workflow, args));
    },
    [handleSendMessage]
  );

  const handleToggleExtraContext = useCallback((kind: ExtraContextKind) => {
    setExtraContextChips((prev) =>
      prev.includes(kind) ? prev.filter((item) => item !== kind) : [...prev, kind]
    );
  }, []);

  const handleReplaceAcrossFiles = useCallback(
    (updates: ReadonlyArray<{ path: string; nextContent: string }>, summary: string) => {
      for (const u of updates) {
        handleChangeFileContent(u.path, u.nextContent, { forceSnapshot: true });
      }
      pushToast(summary, 'success', 'All replacements synced to workspace with diff undo checkpoints');
    },
    [handleChangeFileContent, pushToast]
  );

  const handleAskAgentToFixError = useCallback(
    (payload: { command?: string; errorSnippet: string; filePath?: string; line?: number }) => {
      if (payload.filePath) {
        setAttachedPaths((prev) =>
          prev.includes(payload.filePath!) ? prev : [...prev, payload.filePath!]
        );
      }
      if (centerViewRef.current === 'files' && !splitWorkspace) {
        toggleSplitWorkspace(true);
      } else if (centerViewRef.current !== 'agent' && centerViewRef.current !== 'files') {
        setCenterView('agent');
      }
      setMobilePane('main');
      setChatMode('agent');
      const loc =
        payload.filePath && payload.line
          ? ` around ${payload.filePath}:L${payload.line}`
          : payload.filePath
            ? ` in ${payload.filePath}`
            : '';
      const cmdNote = payload.command ? ` while running \`${payload.command}\`` : '';
      void handleSendMessage(
        `Please diagnose and fix the error${cmdNote}${loc}:\n\n\`\`\`\n${payload.errorSnippet}\n\`\`\``,
        'agent'
      );
    },
    [handleSendMessage, splitWorkspace, toggleSplitWorkspace]
  );

  const handleAskAboutSelection = useCallback(
    (payload: {
      path: string;
      startLine: number;
      endLine: number;
      selectedText: string;
      instruction: string;
      mode: 'agent' | 'plan' | 'ask';
      autoSend?: boolean;
    }) => {
      setAttachedPaths((prev) => (prev.includes(payload.path) ? prev : [...prev, payload.path]));
      setChatMode(payload.mode);
      if (centerViewRef.current === 'files' && !splitWorkspace) {
        toggleSplitWorkspace(true);
      } else if (centerViewRef.current !== 'agent' && centerViewRef.current !== 'files') {
        setCenterView('agent');
      }
      setMobilePane('main');
      const lineRef =
        payload.endLine > payload.startLine
          ? `${payload.path}:L${payload.startLine}-L${payload.endLine}`
          : `${payload.path}:L${payload.startLine}`;
      const quoted = payload.selectedText
        ? `\n\n\`\`\`\n${payload.selectedText.slice(0, 1800)}\n\`\`\``
        : '';
      if (payload.autoSend === false) {
        const draftBody = `@${lineRef} ${payload.instruction ? `${payload.instruction}` : ''}${quoted}`.trim();
        setPendingComposerInsert({ text: `${draftBody}\n`, nonce: Date.now() });
        return;
      }
      void handleSendMessage(
        `[${lineRef}]\n${payload.instruction}${quoted}`,
        payload.mode
      );
    },
    [handleSendMessage, splitWorkspace, toggleSplitWorkspace]
  );

  const handleApproveArtifact = useCallback(
    (art: AgentArtifact, comments: readonly string[]) => {
      setActiveArtifactId(null);
      handleChangeChatModeWithPairing('agent');
      setCenterView('agent');
      setMobilePane('main');
      const noteBlock =
        comments.length > 0
          ? `\n\nIncorporate these review notes:\n${comments.map((c, i) => `${i + 1}. ${c}`).join('\n')}`
          : '';
      void handleSendMessage(
        `Artifact "${art.title}" (${art.name}) is APPROVED. Proceed to implement the approved plan cleanly in the workspace.${noteBlock}`,
        'agent'
      );
    },
    [handleChangeChatModeWithPairing, handleSendMessage]
  );

  const handleApproveArtifactByName = useCallback(
    (name: string) => {
      const matched = artifacts.find((a) => a.name === name);
      if (matched) {
        handleApproveArtifact(matched, []);
      } else {
        handleChangeChatModeWithPairing('agent');
        void handleSendMessage(
          `Approved plan (${name}). Proceed to implement the plan cleanly in the workspace.`,
          'agent'
        );
      }
    },
    [artifacts, handleApproveArtifact, handleChangeChatModeWithPairing, handleSendMessage]
  );

  const handlePreviewCodeBlockDiff = useCallback(
    (code: string, _lang: string) => {
      const targetPath = activeFilePath || files[0]?.path || 'src/scratch.ts';
      handleChangeFileContent(targetPath, code, { forceSnapshot: true });
      if (!splitWorkspace) toggleSplitWorkspace(true);
      handleSelectFileAtLine(targetPath, undefined, true);
      pushToast(`Reviewing diff in ${targetPath}`, 'info', 'Accept or revert hunks in the Editor');
    },
    [activeFilePath, files, handleChangeFileContent, handleSelectFileAtLine, pushToast, splitWorkspace, toggleSplitWorkspace]
  );

  const handleSubmitReviewComments = useCallback(() => {
    if (reviewComments.length === 0) return;
    const prompt = formatReviewCommentsPrompt(reviewComments);
    setReviewComments([]);
    setChatMode('agent');
    setCenterView('agent');
    setMobilePane('main');
    void handleSendMessage(prompt, 'agent');
  }, [handleSendMessage, reviewComments]);

  const handleFixPreviewError = useCallback(
    (payload: { title: string; errors: readonly string[] }) => {
      const errorList = payload.errors.map((e) => `- ${e}`).join('\n');
      setChatMode('agent');
      setCenterView('agent');
      setMobilePane('main');
      void handleSendMessage(
        `Fix runtime preview error(s) in \`${payload.title}\`:\n${errorList}`,
        'agent'
      );
    },
    [handleSendMessage]
  );

  const handleRequestArtifactRevision = useCallback(
    (art: AgentArtifact, comments: readonly string[]) => {
      setActiveArtifactId(null);
      setChatMode('plan');
      setCenterView('agent');
      setMobilePane('main');
      const feedback =
        comments.length > 0
          ? comments.map((c, i) => `${i + 1}. ${c}`).join('\n')
          : 'Refine the plan with clearer file-level changes and verification steps.';
      void handleSendMessage(
        `Please revise the artifact "${art.title}" (${art.name}) before executing. Feedback:\n${feedback}`,
        'plan'
      );
    },
    [handleSendMessage]
  );

  const handleApplyProposedEdit = useCallback(
    (edit: ProposedCodeEdit) => {
      handleChangeFileContent(edit.filePath, edit.proposedContent, { forceSnapshot: true });
      handleSelectFileAtLine(edit.filePath, undefined, true);
      setPulseCounter((c) => c + 1);
    },
    [handleChangeFileContent, handleSelectFileAtLine]
  );

  const shouldPause4DCanvases =
    settingsOpen ||
    showCommandPalette ||
    showShortcutsModal ||
    Boolean(activeArtifactId) ||
    (gpuInferencePriority && isGenerating);
  const workspacePaths = useMemo(() => files.map((f) => f.path), [files]);

  const handleRunPythonCode = useCallback(
    async (code: string) => {
      const clean = code.trim();
      if (!clean) return;
      setShowTerminal(true);
      const pyRes = await executeAgentTool(
        { name: 'python_exec', arguments: { code: clean } },
        { currentFiles: filesRef.current, skipApproval: true }
      );
      setRecentToolCalls((prev) => [pyRes.log, ...prev].slice(0, 16));
      if (pyRes.artifact) {
        setActiveArtifactId(pyRes.artifact.id);
        setRightInspectorTab('artifact');
        setShowRightPanel(true);
      }
      setPulseCounter((c) => c + 1);
    },
    [executeAgentTool]
  );

  const handleRunActiveFile = useCallback(
    (path: string) => {
      const target = filesRef.current.find((f) => f.path === path);
      if (target) {
        syncFileToLinuxWorkspace(path, target.content);
      }
      const lower = path.toLowerCase();
      const quoted = `'${path.replace(/'/g, "'\\''")}'`;
      const cmd = lower.endsWith('.py')
        ? `python3 ${quoted}`
        : lower.endsWith('.js') || lower.endsWith('.mjs')
          ? `node ${quoted}`
          : lower.endsWith('.sh')
            ? `sh ${quoted}`
            : lower.endsWith('.c')
              ? `cc ${quoted} -o /tmp/uor_run && /tmp/uor_run`
              : `cat ${quoted}`;
      setMobilePane('main');
      setShowTerminal(true);
      setQueuedTerminalCommand({ id: Date.now(), command: cmd });
    },
    [syncFileToLinuxWorkspace]
  );

  const renderChatPanel = (variant: 'center' | 'sidebar') => (
    <CursorChatPanel
      key={activeSessionId}
      variant={variant}
      messages={messages}
      files={files}
      activeFilePath={activeFilePath}
      attachedPaths={attachedPaths}
      onToggleAttachFile={handleToggleAttachFile}
      allowOnlineTools={allowOnlineTools}
      onToggleOnlineTools={() => setAllowOnlineTools((v) => !v)}
      isGenerating={isGenerating}
      onStopGenerating={handleStopGenerating}
      onSendMessage={(text, imgs) => void handleSendMessage(text, undefined, undefined, imgs)}
      onEditMessage={handleEditMessage}
      onRegenerateMessage={handleRegenerateMessage}
      onExecuteSlashCommand={handleExecuteSlashCommand}
      onApplyProposedEdit={handleApplyProposedEdit}
      onInspectTrace={() => {
        setCenterView('traces');
        setMobilePane('main');
      }}
      onOpenModels={() => {
        openSettings('models');
      }}
      onQuickLoadCheckpoint={handleTriggerLoadCheckpoint}
      convertedStatus={convertedStatus}
      convertProgress={convertProgress}
      isConvertingModel={isConvertingModel}
      onAbortConvert={handleAbortConvert}
      harnessTarget={harnessTarget}
      onChangeHarnessTarget={setHarnessTarget}
      nativeUorlModel={
        activeNativeUorl
          ? {
              filename: activeNativeUorl.filename,
              version: activeNativeUorl.version,
              backend: activeNativeUorl.wasmSimdEnabled
                ? 'WASM SIMD128'
                : `UORL v${activeNativeUorl.version}`,
            }
          : null
      }
      uorq40Model={
        uorq40Loaded
          ? {
              modelId: uorq40Loaded.modelId,
              label: uorq40Loaded.name,
              subtitle: `40L Pure-Integer · ${uorq40Loaded.qsaMode} · WASM SIMD128 + OPFS`,
            }
          : null
      }
      onQuickLoadUorQ40={(url) => {
        openSettings('models');
        void handleDownloadLoadUorQ40(url);
      }}
      endpointProfiles={endpointProfiles}
      pendingApproval={pendingApproval}
      onResolveApproval={handleResolveApproval}
      onOpenArtifactByName={handleOpenArtifactByName}
      artifacts={artifacts}
      onOpenFile={handleSelectFile}
      onOpenFileAtLine={(path, line, endLine) => {
        const stayingInAgent = centerViewRef.current === 'agent';
        if (stayingInAgent && !splitWorkspace) {
          toggleSplitWorkspace(true);
        }
        handleSelectFileAtLine(path, line, false, stayingInAgent, endLine);
      }}
      onUploadFilesFromChat={() => handleTriggerUploadFiles(true)}
      onDropFilesToChat={(dropped) => void handleIngestUploadedFiles(dropped, true)}
      onOpenLocalFolder={handleOpenLocalFolder}
      localImportNotice={localImportNotice}
      onClearLocalImportNotice={() => setLocalImportNotice(null)}
      chatMode={chatMode}
      onChangeChatMode={handleChangeChatModeWithPairing}
      projectWorkflows={projectWorkflows}
      projectRules={projectRules}
      projectRulesEnabled={projectRulesEnabled}
      onToggleProjectRules={() => setProjectRulesEnabled((v) => !v)}
      checkpointsByMessageId={checkpointsByMessageId}
      onRewindToCheckpoint={handleRewindToCheckpoint}
      onExecuteWorkflow={handleExecuteWorkflow}
      onOpenDiffForFile={(path) => handleSelectFileAtLine(path, undefined, true)}
      onRunCommandInTerminal={handleRunCommandInTerminal}
      onRunPythonCode={(code) => void handleRunPythonCode(code)}
      onToggleTaskStep={handleToggleTaskStep}
      onRunTaskStep={handleRunTaskStep}
      onExecuteTaskPlan={handleExecuteTaskPlan}
      modifiedPaths={modifiedPaths}
      onAcceptFile={handleAcceptAllDiff}
      onRevertFile={handleUndoFileEdit}
      onAcceptAllFiles={handleAcceptAllModifiedFiles}
      onRevertAllFiles={handleRevertAllModifiedFiles}
      onImportModelUrl={(url) => void handleImportConvertedUrl(url)}
      maxContextTokens={
        harnessTarget.kind === 'converted-local' && convertedStatus.config
          ? resolveLocalKvCacheWindow(convertedStatus.config)
          : 4096
      }
      queuedMessages={queuedMessages}
      onQueueMessage={handleQueueMessage}
      onRemoveQueuedMessage={handleRemoveQueuedMessage}
      onSendQueuedNow={handleSendQueuedNow}
      onForkFromMessage={handleForkFromMessage}
      onApplyCodeBlock={handleApplyCodeBlock}
      onPreviewCodeBlockDiff={handlePreviewCodeBlockDiff}
      onApproveArtifactByName={handleApproveArtifactByName}
      snippets={snippets}
      onAddSnippet={handleAddSnippet}
      onDeleteSnippet={handleDeleteSnippet}
      openSnippetsNonce={openSnippetsNonce}
      preserve4DFiber={preserve4DFiber}
      onToggle4DFiber={() => handleToggle4DFiber()}
      thinkingBudget={thinkingBudget}
      onChangeThinkingBudget={handleChangeThinkingBudget}
      toolPolicy={toolPolicy}
      onChangeToolPolicy={setToolPolicy}
      extraContextChips={extraContextChips}
      onToggleExtraContext={handleToggleExtraContext}
      hasTerminalOutput={Boolean(agentExecMirror)}
      hasLatestTrace={traces.length > 0}
      artifactCount={artifacts.length}
      activeBackgroundCount={
        subagents.filter((s) => s.status === 'running' || s.status === 'queued').length +
        scheduledTasks.filter((t) => !t.paused).length
      }
      onOpenTasksInspector={() => {
        setRightInspectorTab('tasks');
        setShowRightPanel(true);
        setMobilePane('telemetry');
      }}
      plannerExecutorEnabled={plannerExecutorPairing.enabled}
      onOpenProvidersSettings={() => openSettings('models', 'providers')}
      onQuickLoadPresetModel={(url) => void handleImportConvertedUrl(url)}
      manifold={manifold}
      activeStreamPhase={activeStreamPhase}
      activeToolName={messages.find((m) => m.isStreaming)?.activeToolName}
      activePlanSteps={activePlanInfo.steps}
      activePlanMessageId={activePlanInfo.messageId}
      onOpenTelemetry={() => {
        setCenterView('telemetry');
        setMobilePane('main');
      }}
      onOpenPrDrawer={(mode = 'create') => {
        setPrDrawerMode(mode);
        setShowPrDrawer(true);
      }}
      activeGitHubPr={activeGitHubPr}
      onRestoreOfflineModel={() => {
        void GLOBAL_CONVERTED_MODEL_CLIENT.restoreOfflineModel().then((ok) => {
          if (ok) {
            pushToast('Cached model restored', 'success', 'Ready for offline inference');
          } else {
            openSettings('models');
          }
        });
      }}
      isRestoringOfflineModel={isRestoringOfflineModel}
      pendingComposerInsert={pendingComposerInsert}
    />
  );

  const [headerWorkspaceMenuOpen, setHeaderWorkspaceMenuOpen] = useState(false);
  const headerWorkspaceMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!headerWorkspaceMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (headerWorkspaceMenuRef.current && target && !headerWorkspaceMenuRef.current.contains(target)) {
        setHeaderWorkspaceMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setHeaderWorkspaceMenuOpen(false);
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [headerWorkspaceMenuOpen]);

  const handleResetDemoWorkspace = useCallback(async () => {
    setHeaderWorkspaceMenuOpen(false);
    await GLOBAL_BROWSER_FS.resetToDefaultWorkspace();
    const freshFiles = INITIAL_WORKSPACE_FILES.map((f) => ({ ...f, modified: false }));
    setFiles(freshFiles);
    filesRef.current = freshFiles;
    setFileSnapshots({});
    setOpenPaths(freshFiles.slice(0, 2).map((f) => f.path));
    setActiveFilePath(freshFiles[0]?.path ?? 'CHARTER.md');
    setLocalFolderName(null);
    setLocalFolderMode(null);
    setLocalImportNotice(null);
    localFolderHandleRef.current = null;
    GLOBAL_UOR_RUNTIME.indexWorkspace(freshFiles);
    pushToast('Reset Demo Sandbox', 'success', 'Restored clean built-in workspace files');
  }, [pushToast]);

  const isLabView =
    centerView === 'traces' || centerView === 'telemetry' || centerView === 'scoreboard';

  const topNavItems = [
    { id: 'agent' as const, label: 'Agent', active: centerView === 'agent' && mobilePane === 'main' },
    { id: 'files' as const, label: 'Files', active: centerView === 'files' && mobilePane === 'main' },
    { id: 'lab' as const, label: 'Lab', active: isLabView && mobilePane === 'main' },
  ];

  const labSubItems: ReadonlyArray<{
    readonly id: 'traces' | 'telemetry' | 'scoreboard';
    readonly label: string;
  }> = [
    { id: 'traces', label: 'Traces' },
    { id: 'telemetry', label: 'Telemetry' },
    { id: 'scoreboard', label: 'Scoreboard' },
  ];

  const executeStudioOpenAiRequest = useCallback(
    async (
      req: BrowserGatewayRequest,
      opts?: { onSseChunk?: (chunk: string) => void },
    ): Promise<BrowserGatewayResult> => {
      return executeBrowserOpenAiRequest(
        req,
        {
          getModels: () => {
            const list: Array<{ id: string; owned_by?: string }> = [];
            if (convertedStatus.loaded && convertedStatus.config) {
              list.push({ id: convertedStatus.config.modelId, owned_by: 'uor-r4-webgpu' });
            }
            if (activeNativeUorl) {
              list.push({
                id: `uorl-v${activeNativeUorl.version}`,
                owned_by: 'uor-r4-native-wasm',
              });
            }
            list.push({ id: 'uor-r4-d11', owned_by: 'uor-r4-hopf-integer' });
            return list;
          },
          generateText: async ({ model, messages, temperature, maxTokens, onToken }) => {
            const preferConverted =
              convertedStatus.loaded &&
              convertedStatus.config &&
              model !== 'uor-r4-d11' &&
              !model.startsWith('uorl-v');
            if (preferConverted && convertedStatus.config) {
              const chatTurns: ChatTurnMessage[] = messages.map((m) => ({
                role:
                  m.role === 'system' || m.role === 'assistant' ? m.role : 'user',
                content: m.content,
              }));
              const res = await GLOBAL_CONVERTED_MODEL_CLIENT.generateChat(chatTurns, {
                maxNewTokens: maxTokens ?? 256,
                temperature: temperature ?? 0.7,
                topP: generationSettings.topP,
                useEpanechnikovSparsemax: useSparsemax,
                preserve4DHopfFiber: preserve4DFiber,
                useSpeculativeD11,
                thinkingBudget: 0,
                onToken: (ev) => onToken?.(ev.piece),
              });
              return { text: res.text, model: convertedStatus.config.modelId };
            }

            const lastPrompt =
              messages
                .slice()
                .reverse()
                .find((m) => m.role === 'user')?.content ||
              messages[messages.length - 1]?.content ||
              'Hello';

            if (activeNativeUorl && model !== 'uor-r4-d11') {
              const res = await generateNativeUorlReply(activeNativeUorl, lastPrompt, {
                maxNewTokens: Math.min(256, maxTokens ?? 160),
                fastExitStage3A: uorlh2Stage3AFast,
                onToken: (piece) => onToken?.(piece),
              });
              return { text: res.text, model: `uorl-v${activeNativeUorl.version}` };
            }

            const activeF = filesRef.current.find((f) => f.path === activeFilePath);
            const sovRes = await GLOBAL_SOVEREIGN_ENGINE.runSovereignTurn(
              lastPrompt,
              'agent',
              activeF,
              [],
              filesRef.current,
              {
                allowOnlineTools,
                execLinux: async (command) => {
                  const vmRes = await GLOBAL_VM_ROUTER.exec(command, {
                    cwd: '/workspace',
                    echoToTerminal: false,
                  });
                  return {
                    stdout: vmRes.stdout,
                    stderr: vmRes.stderr,
                    exitCode: vmRes.exitCode,
                    mode: 'browser-virtual-shell' as const,
                  };
                },
                webSearch: async (q) => {
                  const res = await searchOpenWeb(q, { limitPerSource: 2 });
                  return {
                    ok: res.results.length > 0,
                    summary: res.results[0]?.snippet || '',
                    sources: res.results.map((r) => ({
                      title: r.title,
                      url: r.url,
                      snippet: r.snippet,
                    })),
                  };
                },
                githubFetch: (r) => fetchPublicGitHubRepoSummary(r),
                runStudioAction: (act) => `Completed ${act.action}`,
              },
              {
                onPhase: () => {},
                onThoughtChunk: () => {},
                onToolStart: () => {},
                onToolResult: () => {},
                onTextChunk: (delta) => onToken?.(delta),
              },
            );
            return { text: sovRes.reply, model: 'uor-r4-d11' };
          },
        },
        opts,
      );
    },
    [
      activeFilePath,
      activeNativeUorl,
      allowOnlineTools,
      convertedStatus.config,
      convertedStatus.loaded,
      generationSettings.topP,
      preserve4DFiber,
      useSparsemax,
      useSpeculativeD11,
    ],
  );

  useEffect(() => {
    GLOBAL_LOOPBACK_BRIDGE.setExecutor(() => ({
      getModels: () => {
        const list: Array<{ id: string; owned_by?: string }> = [];
        if (convertedStatus.loaded && convertedStatus.config) {
          list.push({ id: convertedStatus.config.modelId, owned_by: 'uor-r4-webgpu' });
        }
        if (activeNativeUorl) {
          list.push({ id: `uorl-v${activeNativeUorl.version}`, owned_by: 'uor-r4-native-wasm' });
        }
        list.push({ id: 'uor-r4-d11', owned_by: 'uor-r4-hopf-integer' });
        return list;
      },
      generateText: async (genOpts) => {
        const res = await executeStudioOpenAiRequest({
          method: 'POST',
          path: '/v1/chat/completions',
          body: {
            model: genOpts.model,
            messages: genOpts.messages,
            temperature: genOpts.temperature,
            max_tokens: genOpts.maxTokens,
            stream: Boolean(genOpts.onToken),
          },
        });
        if (res.isStream && res.sseChunks) {
          let full = '';
          for (const ch of res.sseChunks) {
            if (!ch.startsWith('data: ') || ch.includes('[DONE]')) continue;
            try {
              const obj = JSON.parse(ch.slice(6)) as {
                choices?: Array<{ delta?: { content?: string } }>;
              };
              const piece = obj.choices?.[0]?.delta?.content || '';
              if (piece) {
                full += piece;
                genOpts.onToken?.(piece);
              }
            } catch {
              // ignore chunk
            }
          }
          return { text: full, model: genOpts.model };
        }
        const payload = res.body as {
          model?: string;
          choices?: Array<{ message?: { content?: string } }>;
        };
        return {
          text: payload.choices?.[0]?.message?.content || '',
          model: payload.model || genOpts.model,
        };
      },
    }));
  }, [activeNativeUorl, convertedStatus.config, convertedStatus.loaded, executeStudioOpenAiRequest]);

  return (
    <div className="relative flex h-screen w-screen flex-col overflow-hidden bg-[var(--studio-bg-stage)] text-[var(--studio-text-primary)]">
      {checkpointDragOver && (
        <div
          data-testid="global-checkpoint-dropzone"
          className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-[var(--studio-scrim)] backdrop-blur-md transition-opacity"
        >
          <div className="studio-glass-modal flex flex-col items-center gap-2 rounded-2xl border border-dashed border-[var(--studio-accent-border)] px-8 py-6 text-center">
            <span className="text-sm font-semibold text-[var(--studio-text-primary)]">
              Drop .uor-lut or .uor-r4 model checkpoint to load immediately
            </span>
            <span className="text-xs text-[var(--studio-text-secondary)]">
              Supports native .uor-lut LUT weights and converted .uor-r4 / .bin bundles
            </span>
          </div>
        </div>
      )}
      {/* Hopf Liquid Glass Header */}
      <header className="studio-glass-bar relative z-20 flex h-11 shrink-0 items-center justify-between gap-1 border-b border-[var(--studio-border-hairline)] px-2 sm:gap-3 sm:px-3.5">
        <div className="flex shrink-0 items-center gap-1 sm:gap-2">
          {!isLabView && (
            <button
              type="button"
              data-testid="header-sidebar-toggle"
              aria-pressed={showAgentRail || showMobileRail}
              aria-label="Toggle Workspace Sidebar"
              title="Toggle Sidebar (Threads & Files)"
              onClick={() => {
                if (typeof window !== 'undefined' && window.innerWidth >= 1024) {
                  setShowAgentRail((v) => !v);
                } else {
                  setShowMobileRail((v) => !v);
                }
              }}
              className={`flex h-7 w-7 items-center justify-center rounded-md transition-colors cursor-pointer ${
                showAgentRail || showMobileRail
                  ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                  : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              <PanelLeft strokeWidth={1.65} className="h-3.5 w-3.5" />
            </button>
          )}
          <a
            href="#agent"
            onClick={(e) => {
              e.preventDefault();
              setCenterView('agent');
              setMobilePane('main');
            }}
            className="flex shrink-0 items-center gap-1.5 whitespace-nowrap text-[13px] font-semibold tracking-tight text-[var(--studio-text-primary)] transition-opacity hover:opacity-85"
          >
            <HopfBrandMark size={17} className="text-[var(--studio-text-primary)]" />
            <span className="hidden sm:inline">UOR-R4</span>
          </a>

          {/* Quiet Header Workspace Source Switcher */}
          <div ref={headerWorkspaceMenuRef} className="relative">
            <button
              type="button"
              data-testid="header-workspace-pill"
              aria-expanded={headerWorkspaceMenuOpen}
              onClick={() => setHeaderWorkspaceMenuOpen((v) => !v)}
              title="Switch Workspace Source (Local Folder, GitHub Repo, or Sandbox)"
              className="flex items-center gap-1.5 rounded-md px-2 py-1 text-[11.5px] font-medium text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
            >
              {githubConnection.activeRepo?.repo ? (
                <>
                  <Github strokeWidth={1.65} className="h-3 w-3 shrink-0 text-[var(--studio-success)]" />
                  <span className="hidden max-w-[140px] truncate sm:inline">
                    {githubConnection.activeRepo.repo.split('/').pop()} · {githubConnection.activeRepo.branch || 'main'}
                  </span>
                </>
              ) : localFolderName ? (
                <>
                  <FolderOpen strokeWidth={1.65} className="h-3 w-3 shrink-0 text-[var(--studio-accent)]" />
                  <span className="hidden max-w-[140px] truncate sm:inline">{localFolderName}</span>
                </>
              ) : (
                <>
                  <GitBranch strokeWidth={1.65} className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
                  <span className="hidden sm:inline">Sandbox</span>
                </>
              )}
              <ChevronDown className="h-2.5 w-2.5 shrink-0 text-[var(--studio-text-muted)]" />
            </button>

            {headerWorkspaceMenuOpen && (
              <div
                data-testid="header-workspace-menu"
                className="studio-popover-in studio-glass-modal absolute top-full left-0 z-50 mt-1.5 w-56 overflow-hidden rounded-xl border border-[var(--studio-border)] p-1"
              >
                {rememberedFolder && !localFolderName && (
                  <button
                    type="button"
                    data-testid="header-reconnect-folder-btn"
                    onClick={() => {
                      setHeaderWorkspaceMenuOpen(false);
                      void handleReconnectRememberedFolder();
                    }}
                    className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs font-medium text-[var(--studio-accent-text)] hover:bg-[var(--studio-accent-soft)] cursor-pointer"
                  >
                    <RefreshCw className="h-3.5 w-3.5 shrink-0" />
                    <span className="truncate">Reconnect {rememberedFolder.name}</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setHeaderWorkspaceMenuOpen(false);
                    handleOpenLocalFolder();
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                >
                  <FolderOpen className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                  <span>Open Local Folder…</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setHeaderWorkspaceMenuOpen(false);
                    openSettings('github');
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                >
                  <Github className="h-3.5 w-3.5 text-[var(--studio-success)]" />
                  <span>Connect GitHub Repo…</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setHeaderWorkspaceMenuOpen(false);
                    setPrDrawerMode(activeGitHubPr ? 'review' : 'create');
                    setShowPrDrawer(true);
                  }}
                  className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                >
                  {activeGitHubPr?.state === 'merged' ? (
                    <GitMerge className="h-3.5 w-3.5 text-[var(--studio-merged)]" />
                  ) : (
                    <GitPullRequest className="h-3.5 w-3.5 text-[var(--studio-success)]" />
                  )}
                  <span>GitHub PRs &amp; Merge…</span>
                </button>
                {!localFolderName && !githubConnection.activeRepo?.repo && (
                  <button
                    type="button"
                    data-testid="header-reset-sandbox-btn"
                    onClick={() => void handleResetDemoWorkspace()}
                    className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs text-[var(--studio-danger)] hover:bg-[var(--studio-danger-soft)] cursor-pointer"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    <span>Reset Demo Sandbox</span>
                  </button>
                )}
              </div>
            )}
          </div>
        </div>

        <nav
          aria-label="Workspace views"
          className="flex shrink-0 items-center gap-0.5 rounded-lg bg-[var(--studio-bg-hover)] p-0.5 text-[12px] font-medium"
        >
          {topNavItems.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                if (item.id === 'lab') {
                  setCenterView(lastLabView);
                } else {
                  if (splitWorkspace) {
                    toggleSplitWorkspace(false);
                  }
                  setCenterView(item.id);
                  if (item.id === 'files') {
                    setLeftSidebarTab('files');
                  } else if (item.id === 'agent') {
                    setLeftSidebarTab('chats');
                  }
                }
                setMobilePane('main');
              }}
              className={`shrink-0 whitespace-nowrap rounded-md px-2 py-1 transition-colors cursor-pointer sm:px-3 ${
                item.active
                  ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                  : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="flex shrink-0 items-center gap-1">
          {/* Copilot-style Live GitHub PR Pill */}
          <button
            type="button"
            data-testid="header-pr-pill"
            onClick={() => {
              setPrDrawerMode(activeGitHubPr ? 'review' : 'create');
              setShowPrDrawer(true);
            }}
            title={
              activeGitHubPr
                ? `PR #${activeGitHubPr.number}: ${activeGitHubPr.title} (${activeGitHubPr.state})`
                : 'Open GitHub Pull Requests, Branches & Merge Drawer (/pr)'
            }
            className={`hidden h-7 items-center gap-1.5 rounded-full border px-2.5 text-[11px] font-medium transition-all md:inline-flex cursor-pointer ${
              activeGitHubPr?.state === 'merged'
                ? 'studio-pr-merged'
                : activeGitHubPr?.state === 'open'
                  ? 'studio-pr-open'
                  : 'border-[var(--studio-border)] bg-[var(--studio-bg-hover)] text-[var(--studio-text-secondary)] hover:border-[var(--studio-border-strong)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            {activeGitHubPr?.state === 'merged' ? (
              <GitMerge className="h-3.5 w-3.5" />
            ) : (
              <GitPullRequest className="h-3.5 w-3.5" />
            )}
            <span>
              {activeGitHubPr
                ? `#${activeGitHubPr.number} ${
                    activeGitHubPr.state === 'merged'
                      ? 'Merged'
                      : activeGitHubPr.state === 'draft'
                        ? 'Draft'
                        : activeGitHubPr.state === 'closed'
                          ? 'Closed'
                          : 'Open'
                  }`
                : 'PR'}
            </span>
            {!activeGitHubPr && modifiedPaths.length > 0 && (
              <span className="h-1.5 w-1.5 rounded-full bg-[var(--studio-success)]" />
            )}
          </button>

          <button
            type="button"
            data-testid="header-split-toggle"
            aria-pressed={splitWorkspace && (centerView === 'agent' || centerView === 'files')}
            aria-label="Toggle Dual-Pane Split (Agent + Editor)"
            title="Split View: Agent + Editor (⌘\)"
            onClick={() => {
              if (centerView !== 'agent' && centerView !== 'files') {
                setCenterView('agent');
                toggleSplitWorkspace(true);
              } else {
                toggleSplitWorkspace();
              }
              setMobilePane('main');
            }}
            className={`hidden h-7 items-center gap-1.5 rounded-md px-2 text-[11.5px] font-medium transition-colors cursor-pointer md:flex ${
              splitWorkspace && (centerView === 'agent' || centerView === 'files')
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            <Columns2 strokeWidth={1.65} className="h-3.5 w-3.5" />
            <span className="hidden xl:inline">Split</span>
          </button>

          <button
            type="button"
            data-testid="header-terminal-toggle"
            aria-pressed={showTerminal && !isLabView}
            aria-label="Toggle Terminal"
            title="Terminal (Ctrl+`)"
            onClick={() => {
              if (isLabView) {
                setCenterView('agent');
                setMobilePane('main');
                setShowTerminal(true);
                return;
              }
              setMobilePane('main');
              setShowTerminal((v) => !v);
            }}
            className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-md transition-colors cursor-pointer ${
              showTerminal && !isLabView
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            <Terminal strokeWidth={1.65} className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            data-testid="header-command-palette-btn"
            aria-label="Command Palette"
            title="Command Palette & Quick Open (⌘K)"
            onClick={() => {
              setPaletteMode('all');
              setShowCommandPalette(true);
            }}
            className="flex h-7 shrink-0 items-center justify-center gap-1.5 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2 text-[11px] font-medium text-[var(--studio-text-secondary)] transition-colors hover:border-[var(--studio-border-strong)] hover:text-[var(--studio-text-primary)] cursor-pointer"
          >
            <Search strokeWidth={1.65} className="h-3 w-3" />
            <span className="hidden font-mono text-[10px] md:inline">⌘K</span>
          </button>

          {!isLabView && (
            <>
              <button
                type="button"
                aria-pressed={mobilePane === 'telemetry'}
                aria-label={mobilePane === 'telemetry' ? 'Close Right Inspector' : 'Open Right Inspector'}
                title="Toggle Tasks & Activity"
                onClick={() => setMobilePane((p) => (p === 'telemetry' ? 'main' : 'telemetry'))}
                className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-md transition-colors cursor-pointer lg:hidden ${
                  mobilePane === 'telemetry'
                    ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                    : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                <PanelRight strokeWidth={1.65} className="h-3.5 w-3.5" />
              </button>

              <button
                type="button"
                data-testid="header-inspector-toggle-btn"
                aria-pressed={showRightPanel}
                aria-label={showRightPanel ? 'Hide Tasks & Activity Panel' : 'Show Tasks & Activity Panel'}
                title="Toggle Tasks, Plans & Subagents"
                onClick={() => setShowRightPanel((v) => !v)}
                className={`hidden h-7 shrink-0 items-center gap-1.5 rounded-md px-2 text-[11.5px] font-medium whitespace-nowrap transition-colors lg:flex cursor-pointer ${
                  showRightPanel
                    ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                    : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                <PanelRight strokeWidth={1.65} className="h-3.5 w-3.5" />
                <span className="hidden xl:inline">Tasks</span>
                {(isGenerating ||
                  isConvertingModel ||
                  subagents.some((s) => s.status === 'running' || s.status === 'queued')) && (
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[var(--studio-accent)]" />
                )}
              </button>
            </>
          )}

          <button
            type="button"
            data-testid="header-settings-btn"
            aria-label="Open Settings"
            title="Settings & Appearance (⌘,)"
            onClick={() => openSettings('general')}
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
          >
            <Settings strokeWidth={1.65} className="h-3.5 w-3.5" />
          </button>
        </div>
      </header>

      {storageQuotaWarning && (
        <div
          role="alert"
          data-testid="storage-quota-warning"
          className="relative z-20 flex items-center justify-between gap-3 border-b border-[var(--studio-warning-border)] bg-[var(--studio-warning-soft)] px-4 py-1.5 text-xs text-[var(--studio-warning)]"
        >
          <span>{storageQuotaWarning}</span>
          <button
            type="button"
            onClick={() => setStorageQuotaWarning(null)}
            className="shrink-0 rounded border border-[var(--studio-warning-border)] px-2 py-0.5 text-[11px] font-medium hover:bg-[var(--studio-bg-hover)] cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Antigravity Workspace Shell */}
      <main className="relative z-10 flex min-h-0 flex-1 overflow-hidden">
        {/* Unified Calm Left Sidebar (Chats | Files — single docked rail on lg+ / drawer < lg) */}
        {!isLabView && (showAgentRail || showMobileRail) && (
          <>
            {showMobileRail && (
              <div
                aria-hidden="true"
                onClick={() => setShowMobileRail(false)}
                className="absolute inset-0 z-30 bg-[var(--studio-scrim)] backdrop-blur-xs lg:hidden"
              />
            )}
            <div
              data-testid="unified-left-sidebar"
              style={!showMobileRail ? { width: `${paneWidths.leftRail}px` } : undefined}
              className={`min-h-0 flex-col overflow-hidden border-r border-[var(--studio-border-hairline)] ${
                showMobileRail
                  ? 'studio-glass-drawer-mobile absolute inset-y-0 left-0 z-40 flex w-[min(280px,86vw)]'
                  : 'studio-glass-pane hidden'
              } ${showAgentRail ? 'lg:studio-glass-pane lg:static lg:z-auto lg:flex lg:shrink-0 lg:shadow-none' : 'lg:hidden'}`}
            >
              <div className="flex h-10 shrink-0 items-center justify-between gap-1.5 border-b border-[var(--studio-border-hairline)] px-2">
                <div
                  role="tablist"
                  aria-label="Workspace sidebar tabs"
                  className="grid flex-1 grid-cols-2 rounded-md bg-[var(--studio-bg-hover)] p-0.5 text-[11.5px] font-medium"
                >
                  <button
                    type="button"
                    role="tab"
                    data-testid="sidebar-tab-chats"
                    aria-selected={leftSidebarTab === 'chats'}
                    onClick={() => setLeftSidebarTab('chats')}
                    className={`rounded py-1 transition-colors cursor-pointer ${
                      leftSidebarTab === 'chats'
                        ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                        : 'text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]'
                    }`}
                  >
                    Threads
                  </button>
                  <button
                    type="button"
                    role="tab"
                    data-testid="sidebar-tab-files"
                    aria-selected={leftSidebarTab === 'files'}
                    onClick={() => setLeftSidebarTab('files')}
                    className={`flex items-center justify-center gap-1 rounded py-1 transition-colors cursor-pointer ${
                      leftSidebarTab === 'files'
                        ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                        : 'text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]'
                    }`}
                  >
                    <span>Files</span>
                    {modifiedPaths.length > 0 && (
                      <span className="tabular-nums text-[10px] text-[var(--studio-warning)]">
                        {modifiedPaths.length}
                      </span>
                    )}
                  </button>
                </div>
                {leftSidebarTab === 'chats' && (
                  <button
                    type="button"
                    data-testid="rail-new-chat-btn"
                    onClick={() => {
                      handleNewSession();
                      setShowMobileRail(false);
                    }}
                    title="New Chat"
                    aria-label="New Chat"
                    className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                  >
                    <Plus strokeWidth={1.75} className="h-3.5 w-3.5" />
                  </button>
                )}
                {showMobileRail && (
                  <button
                    type="button"
                    onClick={() => setShowMobileRail(false)}
                    aria-label="Close sidebar"
                    className="rounded-md p-1 text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] lg:hidden cursor-pointer"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>

              {leftSidebarTab === 'chats' ? (
                <AntigravityRail
                  embedded
                  sessions={sessionSummaries}
                  activeSessionId={activeSessionId}
                  onSelectSession={(id) => {
                    handleSelectSession(id);
                    setShowMobileRail(false);
                  }}
                  onCreateSession={() => {
                    handleNewSession();
                    setShowMobileRail(false);
                  }}
                  onDeleteSession={handleDeleteSession}
                  onRenameSession={handleRenameSession}
                  onTogglePinSession={handleTogglePinSession}
                  artifacts={artifacts}
                  activeArtifactId={activeArtifactId}
                  onOpenArtifact={(art) => openArtifactInInspector(art.id)}
                  onOpenCommandPalette={() => {
                    setShowMobileRail(false);
                    setShowCommandPalette(true);
                  }}
                  onOpenSettings={() => {
                    setShowMobileRail(false);
                    openSettings('general');
                  }}
                  modifiedFilesCount={modifiedPaths.length}
                  onOpenDiffReview={() => {
                    setShowMobileRail(false);
                    setRightInspectorTab('tasks');
                    setShowRightPanel(true);
                    if (modifiedPaths.length > 0) {
                      toggleSplitWorkspace(true);
                      handleSelectFileAtLine(modifiedPaths[0], undefined, true);
                    }
                  }}
                />
              ) : (
                <StudioErrorBoundary paneName="File Explorer" compact>
                  <Suspense fallback={<GlassPaneLoader label="Loading explorer…" />}>
                    <CursorExplorer
                      embedded
                      files={files}
                      activeFilePath={activeFilePath}
                      attachedPaths={attachedPaths}
                      cliffordFacts={cliffordFacts}
                      onSelectFile={(p) => {
                        handleSelectFile(p);
                        setShowMobileRail(false);
                      }}
                      onSelectFileAtLine={(p, ln, openDiff) => {
                        handleSelectFileAtLine(p, ln, openDiff);
                        setShowMobileRail(false);
                      }}
                      onToggleAttachFile={handleToggleAttachFile}
                      onCreateFile={handleCreateFile}
                      onDeleteFile={handleDeleteWorkspaceFile}
                      onRenameFile={handleRenameWorkspaceFile}
                      explorerTab={explorerTab}
                      onChangeExplorerTab={setExplorerTab}
                      searchFocusNonce={explorerSearchFocusNonce}
                      modifiedPaths={modifiedPaths}
                      onRevertFile={handleUndoFileEdit}
                      onReplaceAcrossFiles={handleReplaceAcrossFiles}
                      localFolderName={localFolderName}
                      localFolderMode={localFolderMode}
                      localImportNotice={localImportNotice}
                      onClearLocalImportNotice={() => setLocalImportNotice(null)}
                      onOpenLocalFolder={handleOpenLocalFolder}
                      onUploadLocalFiles={() => handleTriggerUploadFiles(false)}
                      onDownloadActiveFile={handleDownloadActiveFile}
                      onRefreshLocalFolder={() => void handleRefreshLocalFolder()}
                      onDetachLocalFolder={handleDetachLocalFolder}
                      githubRepoLabel={githubConnection.activeRepo?.repo ?? null}
                      githubBranch={githubConnection.activeRepo?.branch ?? null}
                      githubConnected={githubConnection.connected}
                      onOpenGitHubSettings={() => {
                        if (githubConnection.connected && githubConnection.activeRepo?.repo) {
                          setPrDrawerMode(activeGitHubPr ? 'review' : 'create');
                          setShowPrDrawer(true);
                        } else {
                          openSettings('github');
                        }
                      }}
                      onCreateGitHubBranch={handleCreateGitHubBranch}
                      onPushGitHubRepo={handlePushGitHubRepo}
                    />
                  </Suspense>
                </StudioErrorBoundary>
              )}

              {/* Sleek Single-Row Sidebar Footer: Active Model + Shortcuts */}
              <div
                data-testid="sidebar-bottom-footer"
                className="flex shrink-0 items-center justify-between gap-1 border-t border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-2 py-1.5"
              >
                <button
                  type="button"
                  data-testid="sidebar-models-btn"
                  onClick={() => {
                    setShowMobileRail(false);
                    openSettings('models');
                  }}
                  title={
                    isConvertingModel && convertProgress
                      ? `Loading model (${convertProgress.percent}%): ${convertProgress.message}`
                      : `Configure model (${activeModelLabel})`
                  }
                  className="relative flex min-w-0 flex-1 items-center justify-between gap-2 overflow-hidden rounded-md px-2 py-1 text-left text-[11.5px] text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                >
                  <span className="flex min-w-0 items-center gap-2">
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                        convertedStatus.loaded
                          ? 'bg-[var(--studio-success)]'
                          : activeNativeUorl
                            ? 'bg-[var(--studio-accent)]'
                            : convertedStatus.savedOffline || isConvertingModel
                              ? 'bg-[var(--studio-warning)]'
                              : 'bg-[var(--studio-text-muted)]'
                      }`}
                    />
                    <span className="truncate font-medium">{activeModelLabel}</span>
                  </span>
                  {isConvertingModel && convertProgress && (
                    <span className="shrink-0 font-mono text-[10px] tabular-nums text-[var(--studio-text-secondary)]">
                      {Math.round(convertProgress.percent)}%
                    </span>
                  )}
                  {isConvertingModel && convertProgress && (
                    <span
                      className="pointer-events-none absolute right-0 bottom-0 left-0 h-[2px] bg-[var(--studio-border-hairline)]"
                      aria-hidden="true"
                    >
                      <span
                        className="block h-full bg-[var(--studio-accent)] transition-all duration-200"
                        style={{ width: `${Math.min(100, Math.max(4, convertProgress.percent))}%` }}
                      />
                    </span>
                  )}
                </button>

                <button
                  type="button"
                  data-testid="sidebar-shortcuts-btn"
                  aria-label="Keyboard Shortcuts"
                  title="Keyboard Shortcuts (⌘⇧/)"
                  onClick={() => {
                    setShowMobileRail(false);
                    setShowShortcutsModal(true);
                  }}
                  className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                >
                  <Keyboard strokeWidth={1.65} className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
            {showAgentRail && (
              <PaneResizeHandle
                ariaLabel="Resize workspace sidebar"
                onMouseDown={startPaneResize('leftRail', 1, 200, 380)}
                onDoubleClick={() => resetPaneWidth('leftRail')}
                className="hidden lg:block"
              />
            )}
          </>
        )}

        {/* Primary Center Stage */}
        <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
          {/* True Antigravity Dual-Pane Split Mode: Live Agent + Live Code Editor Side-by-Side */}
          {splitWorkspace && (centerView === 'agent' || centerView === 'files') ? (
            <div
              data-testid="antigravity-dual-pane"
              className="studio-stage-aura relative flex min-h-0 flex-1 overflow-hidden"
            >
              {/* Left Split Pane: Clean Agent Conversation */}
              <div
                style={{ width: `min(${paneWidths.splitChat}px, 46%)` }}
                className="relative flex min-h-0 min-w-[280px] shrink-0 flex-col overflow-hidden bg-transparent"
              >
                {renderChatPanel('sidebar')}
              </div>

              <PaneResizeHandle
                ariaLabel="Resize split agent and editor panes"
                onMouseDown={startPaneResize('splitChat', 1, 340, 720)}
                onDoubleClick={() => resetPaneWidth('splitChat')}
              />

              {/* Right Split Pane: Single-Header Code Editor & Diff Reviewer */}
              <div className="relative flex min-h-0 min-w-[300px] flex-1 flex-col overflow-hidden bg-transparent">
                <StudioErrorBoundary paneName="Code Editor">
                  <Suspense fallback={<GlassPaneLoader label="Loading editor…" />}>
                    <CursorEditor
                      openFiles={openFiles}
                      activeFile={activeFile}
                      previousContent={activeFile ? fileSnapshots[activeFile.path]?.at(-1) : undefined}
                      onSelectTab={handleSelectFile}
                      onCloseTab={handleCloseTab}
                      onChangeContent={handleChangeFileContent}
                      onUndoFileEdit={handleUndoFileEdit}
                      onAcceptHunk={handleAcceptHunk}
                      onRejectHunk={handleRejectHunk}
                      onAcceptAllDiff={handleAcceptAllDiff}
                      jumpToLine={jumpToLine}
                      openDiffSignal={openDiffSignal}
                      onOpenQuickFile={() => {
                        setPaletteMode('files');
                        setShowCommandPalette(true);
                      }}
                      onRunActiveFile={handleRunActiveFile}
                      onAskAboutSelection={handleAskAboutSelection}
                      reviewComments={reviewComments}
                      onAddReviewComment={handleAddReviewComment}
                      onRemoveReviewComment={handleRemoveReviewComment}
                      onSubmitReviewComments={handleSubmitReviewComments}
                      onClearReviewComments={handleClearReviewComments}
                      onCloseSplit={() => toggleSplitWorkspace(false)}
                      onNotifySave={(path) =>
                        pushToast(`Synced ${path}`, 'success', 'Changes saved to browser workspace')
                      }
                    />
                  </Suspense>
                </StudioErrorBoundary>
              </div>
            </div>
          ) : (
            <>
              {/* Homepage: Centered Antigravity Agent Floating Over Luminous 4D Hopf Geometry */}
              {centerView === 'agent' && (
                <div
                  data-testid="hopf-hero-stage"
                  className="studio-stage-aura relative flex min-h-0 flex-1 flex-col overflow-hidden"
                >
                  <div
                    className={`pointer-events-none absolute inset-0 z-0 transition-opacity duration-500 ${
                      messages.length === 0 ? 'opacity-100' : 'opacity-[0.30]'
                    }`}
                  >
                    <StudioErrorBoundary paneName="4D Hopf Canvas" compact>
                      <Living4DManifoldBackdrop
                        manifold={manifold}
                        intensity="live"
                        pulseCounter={pulseCounter}
                        liveTokens={liveBackdropTokens}
                        isStreaming={isGenerating}
                        streamPhase={activeStreamPhase}
                        heroStage
                        embedded
                        activeModelLabel={activeModelLabel}
                        paused={shouldPause4DCanvases}
                      />
                    </StudioErrorBoundary>
                  </div>

                  {renderChatPanel('center')}
                </div>
              )}

              {/* Clean Antigravity Files & Code Editor */}
              {centerView === 'files' && (
                <div className="relative flex min-h-0 flex-1 flex-col bg-[var(--studio-bg-stage)]">
                  <StudioErrorBoundary paneName="Code Editor">
                    <Suspense fallback={<GlassPaneLoader label="Loading editor…" />}>
                      <CursorEditor
                        openFiles={openFiles}
                        activeFile={activeFile}
                        previousContent={activeFile ? fileSnapshots[activeFile.path]?.at(-1) : undefined}
                        onSelectTab={handleSelectFile}
                        onCloseTab={handleCloseTab}
                        onChangeContent={handleChangeFileContent}
                        onUndoFileEdit={handleUndoFileEdit}
                        onAcceptHunk={handleAcceptHunk}
                        onRejectHunk={handleRejectHunk}
                        onAcceptAllDiff={handleAcceptAllDiff}
                        jumpToLine={jumpToLine}
                        openDiffSignal={openDiffSignal}
                        onOpenQuickFile={() => {
                          setPaletteMode('files');
                          setShowCommandPalette(true);
                        }}
                        onRunActiveFile={handleRunActiveFile}
                        onAskAboutSelection={handleAskAboutSelection}
                        reviewComments={reviewComments}
                        onAddReviewComment={handleAddReviewComment}
                        onRemoveReviewComment={handleRemoveReviewComment}
                        onSubmitReviewComments={handleSubmitReviewComments}
                        onClearReviewComments={handleClearReviewComments}
                        onNotifySave={(path) =>
                          pushToast(`Synced ${path}`, 'success', 'Changes saved to browser workspace')
                        }
                      />
                    </Suspense>
                  </StudioErrorBoundary>
                </div>
              )}
            </>
          )}

          {/* Sleek 3-Tab Lab Sub-Bar (Traces · Telemetry · Scoreboard) */}
          {isLabView && (
            <div className="studio-glass-bar flex h-10 shrink-0 items-center justify-between border-b border-[var(--studio-border-hairline)] px-4">
              <div
                role="tablist"
                aria-label="Lab destinations"
                className="flex items-center gap-0.5 rounded-lg bg-[var(--studio-bg-hover)] p-0.5 text-xs font-medium ring-1 ring-inset ring-[var(--studio-border-hairline)]"
              >
                {labSubItems.map((sub) => {
                  const active = centerView === sub.id;
                  return (
                    <button
                      key={sub.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => {
                        setCenterView(sub.id);
                        setMobilePane('main');
                      }}
                      className={`flex items-center gap-1.5 rounded-md px-3 py-1 transition-all cursor-pointer ${
                        active
                          ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)] shadow-[inset_0_1px_0_var(--studio-rim-highlight)]'
                          : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                      }`}
                    >
                      {sub.id === 'traces' && (
                        <>
                          <Compass className="h-3 w-3 text-[var(--studio-accent)]" />
                          <span>{sub.label}</span>
                          {traces.length > 0 && (
                            <span className="font-mono text-[10px] tabular-nums text-[var(--studio-text-muted)]">
                              {traces.length}
                            </span>
                          )}
                        </>
                      )}
                      {sub.id === 'telemetry' && (
                        <>
                          <Activity className="h-3 w-3 text-[var(--studio-success)]" />
                          <span>{sub.label}</span>
                          <span className="h-1.5 w-1.5 rounded-full bg-[var(--studio-success)]" />
                        </>
                      )}
                      {sub.id === 'scoreboard' && (
                        <>
                          <BarChart3 className="h-3 w-3 text-[var(--studio-accent-text)]" />
                          <span>{sub.label}</span>
                          <span className="font-mono text-[10px] text-[var(--studio-accent-text)]">
                            V11
                          </span>
                        </>
                      )}
                    </button>
                  );
                })}
              </div>
              <span className="hidden font-mono text-[10.5px] text-[var(--studio-text-muted)] sm:inline">
                UOR-R4 Lab · {activeModelLabel}
              </span>
            </div>
          )}

          {centerView === 'traces' && (
            <div className="studio-stage-aura relative flex min-h-0 flex-1 flex-col">
              <StudioErrorBoundary paneName="4D Hopf Traces">
                <Suspense fallback={<GlassPaneLoader label="Loading traces…" />}>
                  <TracesView
                    traces={traces}
                    manifold={manifold}
                    preserve4DFiber={preserve4DFiber}
                    onToggle4DFiber={() => handleToggle4DFiber()}
                    initialTraceId={focusedTraceId}
                    initialTraceNonce={focusedTraceNonce}
                    initialTokenIndex={focusedTokenIndex}
                    workspacePaths={workspacePaths}
                    onJumpToCode={(path, line) => handleSelectFileAtLine(path, line)}
                    paused={shouldPause4DCanvases}
                  />
                </Suspense>
              </StudioErrorBoundary>
            </div>
          )}

          {centerView === 'telemetry' && (
            <div className="studio-stage-aura relative flex min-h-0 flex-1 flex-col">
              <StudioErrorBoundary paneName="Telemetry">
                <Suspense fallback={<GlassPaneLoader label="Loading telemetry…" />}>
                  <OtelObservabilityView
                    traces={traces}
                    activeNativeUorl={activeNativeUorl}
                    activeModelLabel={activeModelLabel}
                    manifold={manifold}
                    preserve4DFiber={preserve4DFiber}
                    gpuInferencePriority={gpuInferencePriority}
                    onToggleGpuInferencePriority={toggleGpuInferencePriority}
                    onInspectTrace={(traceId) => {
                      setFocusedTraceId(traceId);
                      setFocusedTokenIndex(null);
                      setFocusedTraceNonce((n) => n + 1);
                      setCenterView('traces');
                      setMobilePane('main');
                    }}
                    onOpenTraces={() => {
                      setFocusedTraceNonce((n) => n + 1);
                      setCenterView('traces');
                      setMobilePane('main');
                    }}
                    onTriggerLoadUorLut={handleTriggerLoadCheckpoint}
                  />
                </Suspense>
              </StudioErrorBoundary>
            </div>
          )}

          {centerView === 'scoreboard' && (
            <div className="studio-stage-aura relative flex min-h-0 flex-1 flex-col">
              <StudioErrorBoundary paneName="Scoreboard">
                <Suspense fallback={<GlassPaneLoader label="Loading scoreboard…" />}>
                  <ScoreboardView
                    loadedCheckpoints={loadedCheckpoints}
                    activeCheckpointId={activeNativeUorl?.id ?? null}
                    onActivateCheckpoint={(record) => handleNativeUorlLoaded(record.session, true)}
                    onTriggerLoadCheckpoint={handleTriggerLoadCheckpoint}
                  />
                </Suspense>
              </StudioErrorBoundary>
            </div>
          )}

          {/* Persistent Global Mini-Linux Terminal Drawer (stays mounted across Lab switches) */}
          {(terminalMounted || showTerminal) && (
            <StudioErrorBoundary paneName="Linux Terminal" compact>
              <Suspense fallback={null}>
                <WorkspaceTerminalDrawer
                  open={showTerminal && !isLabView}
                  onClose={() => setShowTerminal(false)}
                  onWorkspaceMayHaveChanged={refreshWorkspaceFiles}
                  queuedCommand={queuedTerminalCommand}
                  onConsumeQueuedCommand={() => setQueuedTerminalCommand(null)}
                  agentExecMirror={agentExecMirror}
                  workspacePaths={workspacePaths}
                  onJumpToFileLine={(path, line) => {
                    const stayingInSplitAgent = centerViewRef.current === 'agent';
                    if (stayingInSplitAgent && !splitWorkspace) {
                      toggleSplitWorkspace(true);
                    }
                    handleSelectFileAtLine(path, line, false, stayingInSplitAgent);
                  }}
                  onAskAgentToFixError={handleAskAgentToFixError}
                />
              </Suspense>
            </StudioErrorBoundary>
          )}
        </div>

        {/* Unified Right Inspector (Hopf · Artifact · Diff) */}
        {!isLabView && (
          <>
            {mobilePane === 'telemetry' && (
              <div
                aria-hidden="true"
                onClick={() => setMobilePane('main')}
                className="absolute inset-0 z-30 bg-[var(--studio-scrim)] backdrop-blur-xs lg:hidden"
              />
            )}
            {showRightPanel && (
              <PaneResizeHandle
                ariaLabel="Resize right inspector"
                onMouseDown={startPaneResize('rightPanel', -1, 300, 560)}
                onDoubleClick={() => resetPaneWidth('rightPanel')}
                className="hidden lg:block"
              />
            )}
            <div
              className={`min-h-0 overflow-hidden ${
                mobilePane === 'telemetry'
                  ? 'studio-glass-drawer-mobile absolute inset-y-0 right-0 z-40 flex w-[min(380px,92vw)]'
                  : 'hidden'
              } ${
                showRightPanel
                  ? 'lg:static lg:z-auto lg:flex lg:w-auto lg:bg-transparent lg:backdrop-blur-none lg:shadow-none'
                  : 'lg:hidden'
              }`}
            >
              <StudioErrorBoundary paneName="Unified Right Inspector" compact>
                <UnifiedRightInspector
                  activeTab={rightInspectorTab}
                  onChangeTab={setRightInspectorTab}
                  widthPx={paneWidths.rightPanel}
                  hopfContent={
                    <HopfSidePanel
                      embedded
                      manifold={manifold}
                      pulseCounter={pulseCounter}
                      liveTokens={liveBackdropTokens}
                      turnTokens={
                        messages.length === 0
                          ? undefined
                          : isGenerating && liveBackdropTokens.length > 0
                            ? undefined
                            : traces.find((t) => t.tokens && t.tokens.length > 0)?.tokens
                      }
                      selectedTokenIndex={focusedTokenIndex}
                      onSelectToken={(tok: TokenAuditRecord) => setFocusedTokenIndex(tok.index)}
                      onInspectTokenInTraces={(tok: TokenAuditRecord) => {
                        const ownerTrace = traces.find((t) => t.tokens && t.tokens.length > 0);
                        if (ownerTrace) setFocusedTraceId(ownerTrace.traceId);
                        setFocusedTokenIndex(tok.index);
                        setFocusedTraceNonce((n) => n + 1);
                        setCenterView('traces');
                        setMobilePane('main');
                      }}
                      isStreaming={isGenerating}
                      streamPhase={activeStreamPhase}
                      preserve4DFiber={preserve4DFiber}
                      onToggle4DFiber={() => handleToggle4DFiber()}
                      onResetManifold={handleResetManifold}
                      activeModelLabel={activeModelLabel}
                      showExpandHopf
                      onExpandHopf={() => {
                        const ownerTrace = traces.find((t) => t.tokens && t.tokens.length > 0);
                        if (ownerTrace) setFocusedTraceId(ownerTrace.traceId);
                        setFocusedTraceNonce((n) => n + 1);
                        setCenterView('traces');
                        setMobilePane('main');
                      }}
                      onOpenTelemetry={() => {
                        setCenterView('telemetry');
                        setMobilePane('main');
                      }}
                      paused={shouldPause4DCanvases || rightInspectorTab !== 'hopf'}
                      headBetaQ8={
                        harnessTarget.kind === 'native-uorl'
                          ? nativeHeadTelemetry?.headBetaQ8
                          : undefined
                      }
                      headMemRms={
                        harnessTarget.kind === 'native-uorl'
                          ? nativeHeadTelemetry?.headMemRms
                          : undefined
                      }
                      nativeMemoryModeLabel={
                        activeNativeUorl
                          ? `Native v${activeNativeUorl.version}${
                              activeNativeUorl.v2Model?.memMode
                                ? ` · M${activeNativeUorl.v2Model.memMode}`
                                : ''
                            }`
                          : undefined
                      }
                    />
                  }
                  artifacts={artifacts}
                  activeArtifact={activeArtifact}
                  onSelectArtifact={setActiveArtifactId}
                  onSaveArtifactToWorkspace={handleSaveArtifactToWorkspace}
                  onUpdateArtifact={handleUpdateArtifact}
                  onApproveArtifact={handleApproveArtifact}
                  onRequestArtifactRevision={handleRequestArtifactRevision}
                  modifiedPaths={modifiedPaths}
                  files={files}
                  fileSnapshots={fileSnapshots}
                  onOpenDiffInEditor={(path) => {
                    if (!splitWorkspace) toggleSplitWorkspace(true);
                    handleSelectFileAtLine(path, undefined, true);
                  }}
                  onAcceptFile={handleAcceptAllDiff}
                  onRevertFile={handleUndoFileEdit}
                  onAcceptAllFiles={handleAcceptAllModifiedFiles}
                  onRevertAllFiles={handleRevertAllModifiedFiles}
                  onFixPreviewError={handleFixPreviewError}
                  isGenerating={isGenerating}
                  activeStreamPhase={activeStreamPhase}
                  activeToolName={
                    messages[messages.length - 1]?.role === 'assistant'
                      ? messages[messages.length - 1]?.activeToolName
                      : undefined
                  }
                  onStopGenerating={handleStopGenerating}
                  isConvertingModel={isConvertingModel}
                  convertProgress={convertProgress}
                  onCancelModelConversion={handleAbortConvert}
                  queuedMessages={queuedMessages}
                  onSendQueuedNow={handleSendQueuedNow}
                  onRemoveQueued={handleRemoveQueuedMessage}
                  recentToolCalls={recentToolCalls}
                  activePlanMessageId={activePlanInfo.messageId}
                  activePlanSteps={activePlanInfo.steps}
                  onToggleTaskStep={handleToggleTaskStep}
                  onRunTaskStep={handleRunTaskStep}
                  onExecuteTaskPlan={handleExecuteTaskPlan}
                  onAddManualPlanStep={handleAddManualPlanStep}
                  onClearTaskPlan={handleClearTaskPlan}
                  subagents={subagents}
                  onLaunchSubagent={handleLaunchSubagent}
                  onCancelSubagent={handleCancelSubagent}
                  onDismissSubagent={handleDismissSubagent}
                  onInsertSubagentResult={handleInsertSubagentResult}
                  onSaveSubagentArtifact={handleSaveSubagentArtifact}
                  onFollowUpSubagent={handleFollowUpSubagent}
                  subagentAutoHandback={subagentAutoHandback}
                  onToggleSubagentAutoHandback={() => setSubagentAutoHandback((v) => !v)}
                  scheduledTasks={scheduledTasks}
                  onCreateScheduledTask={(spec) => {
                    const res = handleCreateScheduledTask(spec);
                    pushToast(res.ok ? 'Scheduled Run' : 'Schedule Syntax', res.ok ? 'success' : 'info', res.message);
                  }}
                  onToggleSchedulePause={handleToggleSchedulePause}
                  onRunScheduleNow={handleRunScheduleNow}
                  onDeleteScheduledTask={handleDeleteScheduledTask}
                  onClosePanel={() => {
                    if (mobilePane === 'telemetry') {
                      setMobilePane('main');
                    } else {
                      setShowRightPanel(false);
                    }
                  }}
                />
              </StudioErrorBoundary>
            </div>
          </>
        )}
      </main>

      {/* Antigravity Global Settings Modal (Lazy-loaded on demand) */}
      {settingsOpen && (
        <StudioErrorBoundary paneName="Settings">
          <Suspense fallback={null}>
            <SettingsModal
        open={settingsOpen}
        activeTab={settingsTab}
        initialSubTab={settingsSubTab}
        onChangeTab={setSettingsTab}
        onClose={() => setSettingsOpen(false)}
        studioTheme={studioTheme}
        onChangeStudioTheme={setStudioTheme}
        onToggleFocusMode={() => toggleFocusMode()}
        onOpenShortcuts={() => setShowShortcutsModal(true)}
        toolPolicy={toolPolicy}
        onChangeToolPolicy={setToolPolicy}
        allowOnlineTools={allowOnlineTools}
        onToggleOnlineTools={() => setAllowOnlineTools((v) => !v)}
        preserve4DFiber={preserve4DFiber}
        onToggle4DFiber={() => handleToggle4DFiber()}
        gpuInferencePriority={gpuInferencePriority}
        onToggleGpuInferencePriority={toggleGpuInferencePriority}
        onResetWorkspace={() => void handleResetDemoWorkspace()}
        sessionCount={sessions.length}
        artifactCount={artifacts.length}
        onClearSessions={() => {
          const fresh = createEmptySession();
          setSessions([fresh]);
          setActiveSessionId(fresh.id);
          setMessages([]);
          setRecentToolCalls([]);
          try {
            window.localStorage.removeItem(STORAGE_SESSIONS_KEY);
            window.localStorage.removeItem(STORAGE_MESSAGES_KEY);
          } catch {
            // Ignore
          }
        }}
        onClearArtifacts={() => {
          setArtifacts([]);
          setActiveArtifactId(null);
          try {
            window.localStorage.removeItem(STORAGE_ARTIFACTS_KEY);
          } catch {
            // Ignore
          }
        }}
        onExportConversation={handleExportConversation}
        enabledTools={enabledTools}
        onToggleTool={handleToggleTool}
        onRunToolSample={handleRunToolSample}
        recentToolCalls={recentToolCalls}
        convertedStatus={convertedStatus}
        convertProgress={convertProgress}
        isConvertingModel={isConvertingModel}
        convertError={convertError}
        useSparsemax={useSparsemax}
        onToggleSparsemax={() => setUseSparsemax((v) => !v)}
        useSpeculativeD11={useSpeculativeD11}
        onToggleSpeculativeD11={() => setUseSpeculativeD11((v) => !v)}
        maxOutputTokens={maxOutputTokens}
        onChangeMaxOutputTokens={handleChangeMaxOutputTokens}
        thinkingBudget={thinkingBudget}
        onChangeThinkingBudget={handleChangeThinkingBudget}
        generationSettings={generationSettings}
        onChangeGenerationSettings={handleChangeGenerationSettings}
        onConvertPreset={handleConvertPreset}
        onAbortConvert={handleAbortConvert}
        onExportBinary={handleExportConvertedBinary}
        onImportBinaryFile={handleImportConvertedBinary}
        onImportBinaryUrl={handleImportConvertedUrl}
        onImportD11DraftFile={handleImportDistilledDraftFile}
        onClearD11Draft={handleClearDistilledDraft}
        onClearCache={handleClearConvertedCache}
        benchmarkResult={benchmarkResult}
        radialReport={radialReport}
        onRunBenchmark={handleRunBenchmark}
        activeNativeUorl={activeNativeUorl}
        onNativeUorlLoaded={handleNativeUorlLoaded}
        uorlh2Stage3AFast={uorlh2Stage3AFast}
        onToggleUorlh2Stage3AFast={handleToggleUorlh2Stage3AFast}
        uorq40Loaded={uorq40Loaded}
        uorq40Cache={uorq40Cache}
        uorq40Progress={uorq40Progress}
        uorq40Loading={uorq40Loading}
        uorq40Error={uorq40Error}
        onDownloadLoadUorQ40={(url) => void handleDownloadLoadUorQ40(url)}
        onAbortUorQ40={handleAbortUorQ40}
        onUnloadUorQ40={() => void handleUnloadUorQ40()}
        onClearUorQ40Cache={(id) => void handleClearUorQ40Cache(id)}
        endpointProfiles={endpointProfiles}
        onAddEndpointProfile={handleAddEndpointProfile}
        onRemoveEndpointProfile={handleRemoveEndpointProfile}
        onDiscoverEndpointProfile={(id) => discoverEndpointProfileById(id)}
        onDiscoverAllEndpoints={handleDiscoverAllEndpoints}
        discoveringEndpointId={discoveringEndpointId}
        harnessTarget={harnessTarget}
        onSelectEndpointModel={(target) => {
          setHarnessTarget(target);
          setCenterView('agent');
          setMobilePane('main');
        }}
        githubConnection={githubConnection}
        onRefreshGitHubStatus={refreshGitHubStatus}
        onPullGitHubRepo={handlePullGitHubRepo}
        onPushGitHubRepo={handlePushGitHubRepo}
        onTokenConnect={handleGitHubTokenConnect}
        onTokenDisconnect={handleGitHubTokenDisconnect}
        onGetGitStatus={handleGetGitStatus}
        onCreatePullRequest={handleCreateGitHubPr}
        onCreateGitHubBranch={handleCreateGitHubBranch}
        onMergeGitHubPr={handleMergeGitHubPr}
        onExecuteBrowserApiRequest={executeStudioOpenAiRequest}
        recordedTraceCount={traces.length}
        localLoadedModelCount={convertedStatus.loaded || activeNativeUorl || uorq40Loaded ? 1 : 0}
        bridgeState={bridgeState}
        onConnectBridge={() => GLOBAL_LOOPBACK_BRIDGE.connect()}
        onDisconnectBridge={() => GLOBAL_LOOPBACK_BRIDGE.disconnect()}
        plannerExecutorPairing={plannerExecutorPairing}
        onChangePlannerExecutorPairing={handleChangePlannerExecutorPairing}
        installedSkills={installedSkills}
        mcpServers={mcpServers}
        syncingMcpServerId={syncingMcpServerId}
        onInstallCatalogItem={handleInstallCatalogItem}
        onToggleSkill={handleToggleSkill}
        onRemoveSkill={handleRemoveSkill}
        onCreateCustomSkill={handleCreateCustomSkill}
        onAddMcpServer={handleAddMcpServer}
        onToggleMcpServer={handleToggleMcpServer}
        onRemoveMcpServer={handleRemoveMcpServer}
        onSyncMcpServer={(id) => handleSyncMcpServer(id)}
        onImportPluginBundle={handleImportPluginBundle}
        studioMemories={studioMemories}
        onAddStudioMemory={handleAddStudioMemory}
        onToggleStudioMemory={handleToggleStudioMemory}
        onUpdateStudioMemory={handleUpdateStudioMemory}
        onDeleteStudioMemory={handleDeleteStudioMemory}
        projectRules={projectRules}
        projectRulesEnabled={projectRulesEnabled}
        onToggleProjectRules={() => setProjectRulesEnabled((v) => !v)}
        projectWorkflows={projectWorkflows}
        onOpenFile={(path) => {
          handleSelectFileAtLine(path, undefined, false, false);
          setCenterView('files');
          setMobilePane('main');
        }}
        onRunWorkflow={(wf) => handleExecuteWorkflow(wf, '')}
      />
          </Suspense>
        </StudioErrorBoundary>
      )}

      {/* Fallback Modal Artifact Drawer ONLY when the Unified Right Inspector is hidden (full-width Lab views) */}
      {isLabView && (
        <ArtifactDrawer
          artifact={activeArtifact}
          onClose={() => setActiveArtifactId(null)}
          onSaveToWorkspace={handleSaveArtifactToWorkspace}
          onUpdateArtifact={handleUpdateArtifact}
          onApproveAndExecute={handleApproveArtifact}
          onRequestRevision={handleRequestArtifactRevision}
        />
      )}

      {showShortcutsModal && (
        <KeyboardShortcutsModal
          open={showShortcutsModal}
          onClose={() => setShowShortcutsModal(false)}
        />
      )}

      {showPrDrawer && (
        <GitHubPrDrawer
          open={showPrDrawer}
          initialMode={prDrawerMode}
          onClose={() => setShowPrDrawer(false)}
          connection={githubConnection}
          activePr={activeGitHubPr}
          onActivePrChange={setActiveGitHubPr}
          modifiedPaths={modifiedPaths}
          files={files}
          fileSnapshots={fileSnapshots}
          latestSummaryHint={
            [...messages].reverse().find((m) => m.role === 'assistant' && !m.isError)?.content ??
            ''
          }
          onOpenGitHubSettings={() => openSettings('github')}
          onOpenDiffInEditor={(path) => {
            setShowPrDrawer(false);
            handleSelectFileAtLine(path, undefined, true);
          }}
          onPushRepo={handlePushGitHubRepo}
          onCreateBranch={handleCreateGitHubBranch}
          onPullRepo={handlePullGitHubRepo}
          onCreatePullRequest={handleCreateGitHubPr}
          onMergePullRequest={handleMergeGitHubPr}
        />
      )}

      <StudioToastStack toasts={toasts} onDismiss={dismissToast} />

      <CommandPalette
        open={showCommandPalette}
        mode={paletteMode}
        onClose={() => setShowCommandPalette(false)}
        files={files}
        artifacts={artifacts}
        workflows={projectWorkflows}
        sessions={sessionSummaries}
        onSelectSession={handleSelectSession}
        quickActions={(() => {
          const actions: CommandPaletteQuickAction[] = [];
          const activeFileObj = files.find((f) => f.path === activeFilePath);
          if (activeFileObj && /\.(py|sh|js|mjs|c)$/i.test(activeFileObj.path)) {
            const base = activeFileObj.path.split('/').pop() ?? activeFileObj.path;
            actions.push({
              id: 'run-active-file',
              label: `Run ${base}`,
              detail: `Execute ${activeFileObj.path} in the client-side Terminal`,
              run: () => {
                setCenterView('files');
                handleRunCommandInTerminal(
                  activeFileObj.path.endsWith('.py')
                    ? `python3 ${activeFileObj.path}`
                    : activeFileObj.path.endsWith('.sh')
                      ? `sh ${activeFileObj.path}`
                      : activeFileObj.path.endsWith('.c')
                        ? `cc ${activeFileObj.path} -o /tmp/a.out && /tmp/a.out`
                        : `node ${activeFileObj.path}`
                );
              },
            });
          }
          if (modifiedPaths.length > 0) {
            actions.push({
              id: 'review-pending-diffs',
              label: `Review ${modifiedPaths.length} Pending File ${modifiedPaths.length === 1 ? 'Change' : 'Changes'}`,
              detail: modifiedPaths.slice(0, 3).join(', '),
              run: () => {
                setRightInspectorTab('tasks');
                setShowRightPanel(true);
                handleSelectFileAtLine(modifiedPaths[0], undefined, true);
              },
            });
          }
          if (rememberedFolder && !localFolderName) {
            actions.push({
              id: 'reconnect-local-folder',
              label: `Reconnect Local Folder: ${rememberedFolder.name}`,
              detail: 'Re-mount your last PC workspace folder with live disk sync',
              run: () => void handleReconnectRememberedFolder(),
            });
          }
          if (githubConnection.activeRepo?.repo) {
            actions.push({
              id: 'github-prs-merge',
              label: `GitHub: Branches, PRs & Merge (${githubConnection.activeRepo.repo})`,
              detail: `Active branch ${githubConnection.activeRepo.branch} · push, open PR, or squash & merge`,
              run: () => {
                setPrDrawerMode(activeGitHubPr ? 'review' : 'create');
                setShowPrDrawer(true);
              },
            });
          }
          const qwenPreset = PREBUILT_UOR_R4_MODELS.find(
            (m) => m.id === 'caseyallard-qwen25-coder-15b-uor-r4'
          );
          if (!convertedStatus.loaded && convertedStatus.savedOffline) {
            actions.push({
              id: 'resume-offline',
              label: 'Resume Cached Offline Model',
              detail: 'Restore WebGPU/WASM weights from browser IndexedDB',
              run: () => {
                void GLOBAL_CONVERTED_MODEL_CLIENT.restoreOfflineModel();
              },
            });
          } else if (!convertedStatus.loaded && qwenPreset) {
            actions.push({
              id: 'load-qwen',
              label: `Load Qwen2.5-Coder-1.5B (${qwenPreset.sizeLabel})`,
              detail: 'Stream pre-converted 3-Plane Z/256Z model directly into WebGPU',
              run: () => void handleImportConvertedUrl(qwenPreset.url),
            });
          }
          actions.push(
            {
              id: 'new-chat',
              label: 'New Agent Chat',
              detail: 'Start a clean Agent conversation in the center workspace',
              run: () => handleNewSession(),
            },
            {
              id: 'zen-focus',
              label: focusMode ? 'Exit Zen Focus Mode (⌘⇧.)' : 'Toggle Zen Focus Mode (⌘⇧.)',
              detail: 'Collapse side panels for distraction-free coding & chat',
              run: () => toggleFocusMode(),
            },
            {
              id: 'toggle-terminal',
              label: showTerminal ? 'Hide Linux Terminal (Ctrl+`)' : 'Open Linux Terminal (Ctrl+`)',
              detail: 'Open interactive client-side Linux shell & Python runner',
              run: () => {
                if (isLabView) {
                  setCenterView('agent');
                  setShowTerminal(true);
                } else {
                  setShowTerminal((v) => !v);
                }
                setMobilePane('main');
              },
            },
            {
              id: 'split-pane',
              label: splitWorkspace ? 'Close Split Agent + Editor' : 'Toggle Split Agent + Editor',
              detail: 'Place live Agent chat side-by-side with the code editor',
              run: () => toggleSplitWorkspace(),
            },
            {
              id: 'toggle-inspector',
              label: showRightPanel ? 'Hide Right Inspector' : 'Open Right Inspector (Hopf / Artifact / Diff)',
              detail: 'Inspect 4D Hopf fiber, artifacts, and git diffs',
              run: () => {
                if (isLabView) {
                  setCenterView('agent');
                  setShowRightPanel(true);
                  setMobilePane('telemetry');
                } else {
                  setShowRightPanel((v) => {
                    const next = !v;
                    setMobilePane(next ? 'telemetry' : 'main');
                    return next;
                  });
                }
              },
            },
            {
              id: 'open-models',
              label: 'Manage Local & Native Models',
              detail: 'Load .uor-lut checkpoints, Qwen2.5, or SmolLM2-135M',
              run: () => openSettings('models', 'local'),
            },
            {
              id: 'mode-plan',
              label: 'Mode: Plan (Structured Blueprint)',
              detail: 'Switch composer to Plan mode for architecture & multi-step execution',
              run: () => {
                setChatMode('plan');
                setCenterView('agent');
                setMobilePane('main');
                pushToast('Switched to Plan mode', 'info');
              },
            },
            {
              id: 'mode-fast',
              label: 'Mode: Fast Agent',
              detail: 'Switch composer to direct coding & tool-calling execution mode',
              run: () => {
                setChatMode('agent');
                setCenterView('agent');
                setMobilePane('main');
                pushToast('Switched to Fast Agent mode', 'info');
              },
            },
            {
              id: 'mode-ask',
              label: 'Mode: Ask (Read-Only)',
              detail: 'Switch composer to read-only exploration and Q&A mode',
              run: () => {
                setChatMode('ask');
                setCenterView('agent');
                setMobilePane('main');
                pushToast('Switched to Ask (Read-Only) mode', 'info');
              },
            },
            {
              id: 'theme-obsidian',
              label: 'Theme: Hopf Liquid Glass',
              detail: 'Switch appearance to translucent sapphire-obsidian glass',
              run: () => setStudioTheme('obsidian'),
            },
            {
              id: 'theme-midnight',
              label: 'Theme: Midnight Slate',
              detail: 'Switch appearance to cool Midnight blue-slate glass',
              run: () => setStudioTheme('midnight'),
            },
            {
              id: 'theme-daylight',
              label: 'Theme: Daylight Glass',
              detail: 'Switch appearance to crisp light glass mode',
              run: () => setStudioTheme('daylight'),
            },
            {
              id: 'shortcuts-modal',
              label: 'Show Keyboard Shortcuts (⌘⇧/)',
              detail: 'View all Studio navigation, composer, and code editor shortcuts',
              run: () => setShowShortcutsModal(true),
            }
          );
          return actions;
        })()}
        snippets={snippets}
        onInsertSnippet={(snippet) => {
          setCenterView('agent');
          setMobilePane('main');
          setPendingComposerInsert({ text: snippet.prompt, nonce: Date.now() });
        }}
        onNavigateView={(view) => {
          setCenterView(view);
          setMobilePane('main');
        }}
        onOpenSettings={openSettings}
        onOpenFile={handleSelectFile}
        onOpenFileAtLine={(path, line) => handleSelectFileAtLine(path, line, false, false)}
        onOpenArtifact={(art) => openArtifactInInspector(art.id)}
        onRunToolSample={handleRunToolSample}
        onRunWorkflow={(wf) => handleExecuteWorkflow(wf, '')}
        onExecuteSlashCommand={handleExecuteSlashCommand}
        onInsertSlashDraft={(text) => {
          setCenterView('agent');
          setMobilePane('main');
          setPendingComposerInsert({ text, nonce: Date.now() });
        }}
        activeFilePath={activeFilePath}
      />
      {/* Hidden native folder, file & .uor-lut checkpoint pickers (work reliably inside cross-origin iframes and all browsers) */}
      <input
        ref={folderInputRef}
        type="file"
        multiple
        data-testid="local-folder-input"
        aria-label="Select local PC folder"
        className="hidden"
        {...({ webkitdirectory: '', directory: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
        onChange={(e) => void handleLocalFolderInputChange(e)}
      />
      <input
        ref={fileUploadInputRef}
        type="file"
        multiple
        data-testid="local-files-upload-input"
        aria-label="Upload local PC files"
        className="hidden"
        onChange={(e) => {
          const list = e.target.files;
          if (list && list.length > 0) {
            void handleIngestUploadedFiles(list, uploadAutoAttachRef.current);
          }
          e.target.value = '';
        }}
      />
      <input
        ref={checkpointInputRef}
        type="file"
        accept=".uor-lut,.uor-r4,.bin"
        data-testid="quick-checkpoint-file-input"
        aria-label="Load native .uor-lut checkpoint"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) {
            void handleLoadCheckpointFile(file, true);
          }
          e.target.value = '';
        }}
      />
      {updateAvailable && !updateDismissed && (
        <div
          role="status"
          data-testid="studio-update-pill"
          className="studio-popover-in studio-glass-elevated fixed right-4 bottom-4 z-50 flex items-center gap-2 rounded-full border border-[var(--studio-accent-border)] px-3 py-1.5 text-[11.5px] text-[var(--studio-text-primary)]"
        >
          <span className="h-2 w-2 rounded-full bg-[var(--studio-accent)]" />
          <span className="font-medium">Update ready</span>
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="flex items-center gap-1 rounded-full bg-[var(--studio-accent-soft)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--studio-accent-text)] transition-colors hover:bg-[var(--studio-accent)] hover:text-[var(--studio-text-on-accent)] active:scale-95 cursor-pointer"
          >
            <RefreshCw className="h-3 w-3" />
            <span>Reload</span>
          </button>
          <button
            type="button"
            aria-label="Dismiss update notification"
            onClick={() => setUpdateDismissed(true)}
            className="rounded-full p-0.5 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
          >
            <X className="h-3 w-3" />
          </button>
        </div>
      )}
    </div>
  );
}
