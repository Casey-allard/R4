import { useEffect, useMemo, useState, type CSSProperties } from 'react';
import {
  Activity,
  Bot,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  Clock,
  Compass,
  Cpu,
  FileCode2,
  FileDiff,
  FileText,
  ListChecks,
  Loader2,
  MessageSquarePlus,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Send,
  Square,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import {
  AgentArtifact,
  AgentTaskStep,
  StudioSubagentRecord,
} from '../engine/agentToolHarness';
import { StudioToolCallLog, WorkspaceFile } from '../engine/d11Runtime';
import {
  formatDurationCompact,
  StudioScheduledTask,
} from '../engine/antigravityStudioUpgrades';
import { computeDiffHunks } from '../engine/diffAndCheckpoints';
import { ArtifactDrawer } from './ArtifactDrawer';
import { WorkspacePreviewPane } from './ArtifactVisualRenderer';
import { HopfPulseGlyph, MinimalEmptyGlyph } from './StudioGraphics';

export type RightInspectorTab = 'tasks' | 'artifact' | 'hopf';

interface UnifiedRightInspectorProps {
  activeTab: RightInspectorTab;
  onChangeTab: (tab: RightInspectorTab) => void;
  widthPx: number;
  hopfContent: React.ReactNode;
  artifacts: readonly AgentArtifact[];
  activeArtifact: AgentArtifact | null;
  onSelectArtifact: (id: string | null) => void;
  onSaveArtifactToWorkspace: (artifact: AgentArtifact) => void;
  onUpdateArtifact: (id: string, nextContent: string) => void;
  onApproveArtifact: (artifact: AgentArtifact, comments: readonly string[]) => void;
  onRequestArtifactRevision: (artifact: AgentArtifact, comments: readonly string[]) => void;
  modifiedPaths: readonly string[];
  files: readonly WorkspaceFile[];
  fileSnapshots: Record<string, string[]>;
  onOpenDiffInEditor: (path: string) => void;
  onAcceptFile: (path: string) => void;
  onRevertFile: (path: string) => void;
  onAcceptAllFiles: () => void;
  onRevertAllFiles: () => void;
  onFixPreviewError?: (payload: { title: string; errors: readonly string[] }) => void;
  onClosePanel?: () => void;
  // Background Tasks
  isGenerating: boolean;
  activeStreamPhase: string;
  activeToolName?: string;
  onStopGenerating: () => void;
  isConvertingModel: boolean;
  convertProgress?: {
    readonly phase?: string;
    readonly message: string;
    readonly percent: number;
  } | null;
  onCancelModelConversion?: () => void;
  queuedMessages: readonly string[];
  onSendQueuedNow: (index: number) => void;
  onRemoveQueued: (index: number) => void;
  recentToolCalls: readonly StudioToolCallLog[];
  // Active Plan
  activePlanMessageId: string | null;
  activePlanSteps: readonly AgentTaskStep[];
  onToggleTaskStep: (messageId: string | null, stepIndex: number) => void;
  onRunTaskStep: (stepTitle: string) => void;
  onExecuteTaskPlan: (steps: readonly AgentTaskStep[]) => void;
  onAddManualPlanStep: (title: string) => void;
  onClearTaskPlan: () => void;
  // Subagents
  subagents: readonly StudioSubagentRecord[];
  onLaunchSubagent: (role: string, prompt: string) => void;
  onCancelSubagent: (id: string) => void;
  onDismissSubagent: (id: string) => void;
  onInsertSubagentResult: (subagent: StudioSubagentRecord) => void;
  onSaveSubagentArtifact: (subagent: StudioSubagentRecord) => void;
  onFollowUpSubagent?: (subagentId: string, prompt: string) => void;
  subagentAutoHandback?: boolean;
  onToggleSubagentAutoHandback?: () => void;
  // Scheduled Background Tasks (/schedule)
  scheduledTasks?: readonly StudioScheduledTask[];
  onCreateScheduledTask?: (spec: string) => void;
  onToggleSchedulePause?: (id: string) => void;
  onRunScheduleNow?: (id: string) => void;
  onDeleteScheduledTask?: (id: string) => void;
}

const SUBAGENT_PRESET_ROLES = [
  'Researcher',
  'Code Reviewer',
  'Planner',
  'Python Analyst',
] as const;

export function UnifiedRightInspector({
  activeTab,
  onChangeTab,
  widthPx,
  hopfContent,
  artifacts,
  activeArtifact,
  onSelectArtifact,
  onSaveArtifactToWorkspace,
  onUpdateArtifact,
  onApproveArtifact,
  onRequestArtifactRevision,
  modifiedPaths,
  files,
  fileSnapshots,
  onOpenDiffInEditor,
  onAcceptFile,
  onRevertFile,
  onAcceptAllFiles,
  onRevertAllFiles,
  onFixPreviewError,
  onClosePanel,
  isGenerating,
  activeStreamPhase,
  activeToolName,
  onStopGenerating,
  isConvertingModel,
  convertProgress,
  onCancelModelConversion,
  queuedMessages,
  onSendQueuedNow,
  onRemoveQueued,
  recentToolCalls,
  activePlanMessageId,
  activePlanSteps,
  onToggleTaskStep,
  onRunTaskStep,
  onExecuteTaskPlan,
  onAddManualPlanStep,
  onClearTaskPlan,
  subagents,
  onLaunchSubagent,
  onCancelSubagent,
  onDismissSubagent,
  onInsertSubagentResult,
  onSaveSubagentArtifact,
  onFollowUpSubagent,
  subagentAutoHandback = false,
  onToggleSubagentAutoHandback,
  scheduledTasks = [],
  onCreateScheduledTask,
  onToggleSchedulePause,
  onRunScheduleNow,
  onDeleteScheduledTask,
}: UnifiedRightInspectorProps) {
  const [expandedDiffPath, setExpandedDiffPath] = useState<string | null>(null);
  const [artifactSubTab, setArtifactSubTab] = useState<'artifacts' | 'preview'>('artifacts');
  const [expandedToolLogId, setExpandedToolLogId] = useState<string | null>(null);
  const [newPlanStepText, setNewPlanStepText] = useState('');
  const [spawnDrawerOpen, setSpawnDrawerOpen] = useState(false);
  const [subagentRole, setSubagentRole] = useState<string>('Researcher');
  const [subagentPrompt, setSubagentPrompt] = useState('');
  const [expandedSubagentIds, setExpandedSubagentIds] = useState<Record<string, boolean>>({});
  const [subagentFollowUps, setSubagentFollowUps] = useState<Record<string, string>>({});
  const [scheduleDrawerOpen, setScheduleDrawerOpen] = useState(false);
  const [scheduleSpecInput, setScheduleSpecInput] = useState('every 10m ');
  const [pendingChangesExpanded, setPendingChangesExpanded] = useState(true);

  const hasPreviewableFiles = useMemo(
    () => files.some((f) => /\.(html?|svg)$/i.test(f.path)),
    [files]
  );

  const diffItems = useMemo(() => {
    return modifiedPaths.map((path) => {
      const file = files.find((f) => f.path === path);
      const prev = fileSnapshots[path]?.at(-1) ?? '';
      const current = file?.content ?? '';
      const hunkResult = computeDiffHunks(prev, current, 2);
      return {
        path,
        added: hunkResult.totalAdded,
        removed: hunkResult.totalRemoved,
        hunks: hunkResult.hunks,
      };
    });
  }, [modifiedPaths, files, fileSnapshots]);

  const effectiveArtifact = activeArtifact ?? artifacts[0] ?? null;

  const [, setTimerTick] = useState(0);
  const runningSubagentCount = subagents.filter(
    (s) => s.status === 'running' || s.status === 'queued'
  ).length;
  const activeScheduleCount = scheduledTasks.filter((t) => !t.paused).length;
  useEffect(() => {
    if (runningSubagentCount === 0 && activeScheduleCount === 0) return;
    const id = window.setInterval(() => setTimerTick((t) => (t + 1) % 1_000_000), 1000);
    return () => window.clearInterval(id);
  }, [runningSubagentCount, activeScheduleCount]);
  const hasLiveWork = isGenerating || isConvertingModel || runningSubagentCount > 0 || activeScheduleCount > 0;
  const donePlanCount = activePlanSteps.filter((s) => s.status === 'done').length;
  const pendingPlanCount = Math.max(0, activePlanSteps.length - donePlanCount);
  const tasksBadgeCount =
    (isGenerating ? 1 : 0) +
    (isConvertingModel ? 1 : 0) +
    runningSubagentCount +
    activeScheduleCount +
    pendingPlanCount +
    diffItems.length;

  const handleSubmitNewStep = (e: React.FormEvent) => {
    e.preventDefault();
    const clean = newPlanStepText.trim();
    if (!clean) return;
    onAddManualPlanStep(clean);
    setNewPlanStepText('');
  };

  const handleSubmitSubagent = (e: React.FormEvent) => {
    e.preventDefault();
    const cleanPrompt = subagentPrompt.trim();
    if (!cleanPrompt) return;
    onLaunchSubagent(subagentRole.trim() || 'Researcher', cleanPrompt);
    setSubagentPrompt('');
    setSpawnDrawerOpen(false);
  };

  const formatElapsed = (startedAt: number, finishedAt?: number) => {
    const secs = Math.max(0, Math.round(((finishedAt ?? Date.now()) - startedAt) / 1000));
    if (secs < 60) return `${secs}s`;
    const mins = Math.floor(secs / 60);
    const rem = secs % 60;
    return `${mins}m ${rem}s`;
  };

  return (
    <aside
      aria-label="Unified Right Inspector"
      style={{ '--inspector-w': `${widthPx}px` } as CSSProperties}
      className="studio-glass-pane flex h-full w-full shrink-0 flex-col overflow-hidden border-l border-[var(--studio-border-hairline)] bg-transparent lg:w-[var(--inspector-w)]"
    >
      {/* Monochrome 3-Tab Inspector Bar: Tasks (default) · Artifacts · Hopf */}
      <div className="flex h-10 shrink-0 items-center justify-between gap-1.5 border-b border-[var(--studio-border-hairline)] px-2.5">
        <div
          role="tablist"
          aria-label="Inspector tabs"
          className="flex min-w-0 flex-1 items-center gap-0.5 rounded-md bg-[var(--studio-bg-hover)] p-0.5 text-[11.5px] font-medium"
        >
          <button
            type="button"
            role="tab"
            data-testid="inspector-tab-tasks"
            aria-selected={activeTab === 'tasks'}
            onClick={() => onChangeTab('tasks')}
            className={`flex flex-1 items-center justify-center gap-1.5 rounded py-1 transition-colors cursor-pointer ${
              activeTab === 'tasks'
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            <span className="relative flex items-center justify-center">
              <Activity strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0" />
              {hasLiveWork && (
                <span className="absolute -top-0.5 -right-0.5 h-1.5 w-1.5 animate-pulse rounded-full bg-[var(--studio-accent)]" />
              )}
            </span>
            <span>Tasks</span>
            {tasksBadgeCount > 0 && (
              <span className="tabular-nums text-[10px] text-[var(--studio-text-muted)]">
                {tasksBadgeCount}
              </span>
            )}
          </button>

          <button
            type="button"
            role="tab"
            data-testid="inspector-tab-artifact"
            aria-selected={activeTab === 'artifact'}
            onClick={() => onChangeTab('artifact')}
            className={`flex flex-1 items-center justify-center gap-1.5 rounded py-1 transition-colors cursor-pointer ${
              activeTab === 'artifact'
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            <FileText strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0" />
            <span>Artifacts</span>
            {artifacts.length > 0 && (
              <span className="tabular-nums text-[10px] text-[var(--studio-text-muted)]">
                {artifacts.length}
              </span>
            )}
          </button>

          <button
            type="button"
            role="tab"
            data-testid="inspector-tab-hopf"
            aria-selected={activeTab === 'hopf'}
            onClick={() => onChangeTab('hopf')}
            className={`flex flex-1 items-center justify-center gap-1.5 rounded py-1 transition-colors cursor-pointer ${
              activeTab === 'hopf'
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            <Compass strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0" />
            <span>Hopf</span>
          </button>
        </div>

        {onClosePanel && (
          <button
            type="button"
            onClick={onClosePanel}
            aria-label="Close right inspector panel"
            title="Close inspector"
            className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
      </div>

      {/* Tab Body */}
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden bg-transparent">
        {activeTab === 'tasks' && (
          <div
            data-testid="inspector-tasks-panel"
            className="min-h-0 flex-1 divide-y divide-[var(--studio-border-hairline)] overflow-y-auto"
          >
            {/* 1. Background Tasks */}
            <section data-testid="inspector-background-tasks" className="px-3.5 py-3.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--studio-text-muted)]">
                  <Cpu strokeWidth={1.65} className="h-3 w-3" />
                  <span>Background Tasks</span>
                </div>
                {hasLiveWork ? (
                  <span className="inline-flex items-center gap-1 text-[10.5px] font-medium text-[var(--studio-accent-text)]">
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[var(--studio-accent)]" />
                    Active
                  </span>
                ) : (
                  <span className="text-[10.5px] text-[var(--studio-text-muted)]">Idle</span>
                )}
              </div>

              <div className="mt-2.5 space-y-1.5">
                {isGenerating && (
                  <div className="flex items-center justify-between gap-2 rounded-md border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-2.5 py-2 text-[12px]">
                    <div className="flex min-w-0 items-center gap-2">
                      <HopfPulseGlyph size={14} />
                      <div className="min-w-0">
                        <div className="truncate font-medium text-[var(--studio-text-primary)]">
                          {activeToolName
                            ? `Running ${activeToolName}`
                            : activeStreamPhase === 'thinking'
                              ? 'Reasoning…'
                              : activeStreamPhase === 'tool'
                                ? 'Running tool…'
                                : 'Streaming reply…'}
                        </div>
                        <div className="text-[11px] text-[var(--studio-text-muted)]">
                          Primary Agent turn
                        </div>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={onStopGenerating}
                      className="inline-flex shrink-0 items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium text-[var(--studio-danger)] transition-colors hover:bg-[var(--studio-danger-soft)] cursor-pointer"
                    >
                      <Square className="h-2.5 w-2.5 fill-current" />
                      Stop
                    </button>
                  </div>
                )}

                {isConvertingModel && convertProgress && (
                  <div className="rounded-md border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-2.5 py-2 text-[12px]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-medium text-[var(--studio-text-primary)]">
                        {convertProgress.message || 'Loading model…'}
                      </span>
                      <div className="flex shrink-0 items-center gap-2">
                        <span className="font-mono text-[11px] tabular-nums text-[var(--studio-text-secondary)]">
                          {Math.min(100, Math.max(0, Math.round(convertProgress.percent)))}%
                        </span>
                        {onCancelModelConversion && (
                          <button
                            type="button"
                            onClick={onCancelModelConversion}
                            className="text-[11px] text-[var(--studio-danger)] hover:opacity-80 cursor-pointer"
                          >
                            Cancel
                          </button>
                        )}
                      </div>
                    </div>
                    <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-[var(--studio-bg-hover)]">
                      <div
                        className="h-full rounded-full bg-[var(--studio-accent)] transition-all duration-300"
                        style={{
                          width: `${Math.min(100, Math.max(4, Math.round(convertProgress.percent)))}%`,
                        }}
                      />
                    </div>
                  </div>
                )}

                {queuedMessages.length > 0 && (
                  <div className="space-y-1 pt-1">
                    <div className="text-[10.5px] font-medium text-[var(--studio-text-muted)]">
                      Queued Follow-ups ({queuedMessages.length})
                    </div>
                    {queuedMessages.map((qText, idx) => (
                      <div
                        key={`queued-${idx}-${qText.slice(0, 16)}`}
                        className="flex items-center justify-between gap-2 rounded-md px-2 py-1 text-[12px] hover:bg-[var(--studio-bg-hover)]"
                      >
                        <span className="min-w-0 flex-1 truncate text-[var(--studio-text-primary)]">
                          {qText}
                        </span>
                        <div className="flex shrink-0 items-center gap-1">
                          <button
                            type="button"
                            onClick={() => onSendQueuedNow(idx)}
                            title="Send immediately"
                            className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[11px] text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                          >
                            <Send className="h-2.5 w-2.5" />
                            <span>Now</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => onRemoveQueued(idx)}
                            aria-label="Remove queued message"
                            className="rounded p-0.5 text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                          >
                            <X className="h-3 w-3" />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {recentToolCalls.length > 0 ? (
                  <div className="space-y-0.5 pt-0.5">
                    {recentToolCalls.slice(0, 6).map((tc, idx) => {
                      const logKey = `${tc.name}-${idx}`;
                      const isOpen = expandedToolLogId === logKey;
                      return (
                        <div key={logKey} className="rounded-md text-[12px]">
                          <button
                            type="button"
                            onClick={() => setExpandedToolLogId(isOpen ? null : logKey)}
                            className="flex w-full items-center justify-between gap-2 rounded-md px-2 py-1 text-left transition-colors hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                          >
                            <div className="flex min-w-0 items-center gap-1.5">
                              {isOpen ? (
                                <ChevronDown className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
                              ) : (
                                <ChevronRight className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
                              )}
                              <span
                                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                                  tc.ok ? 'bg-[var(--studio-success)]' : 'bg-[var(--studio-danger)]'
                                }`}
                              />
                              <span className="truncate font-mono text-[11px] text-[var(--studio-text-primary)]">
                                {tc.name}
                              </span>
                            </div>
                            <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-[var(--studio-text-muted)]">
                              {tc.ok ? `${tc.durationMs ?? 1}ms` : 'ERR'}
                            </span>
                          </button>
                          {isOpen && (
                            <pre className="studio-code-well mt-1 max-h-28 overflow-auto rounded-md border border-[var(--studio-border-hairline)] p-2 font-mono text-[10.5px] whitespace-pre-wrap text-[#C5D3EE]">
                              {tc.output.slice(0, 500) || '(no output)'}
                            </pre>
                          )}
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  !isGenerating &&
                  !isConvertingModel &&
                  queuedMessages.length === 0 && (
                    <p className="text-[12px] text-[var(--studio-text-muted)]">
                      Turns, model downloads, and tool activity appear here.
                    </p>
                  )
                )}
              </div>
            </section>

            {/* 2. Active Plan */}
            <section data-testid="inspector-plan-section" className="px-3.5 py-3.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--studio-text-muted)]">
                  <ListChecks strokeWidth={1.65} className="h-3 w-3" />
                  <span>Active Plan</span>
                  {activePlanSteps.length > 0 && (
                    <span className="tabular-nums text-[var(--studio-text-secondary)]">
                      {donePlanCount}/{activePlanSteps.length}
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-1">
                  {activePlanSteps.length > 0 && pendingPlanCount > 0 && !isGenerating && (
                    <button
                      type="button"
                      data-testid="plan-execute-all-btn"
                      onClick={() => onExecuteTaskPlan(activePlanSteps)}
                      className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium text-[var(--studio-text-primary)] transition-colors hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                    >
                      <Play className="h-2.5 w-2.5" />
                      <span>Execute</span>
                    </button>
                  )}
                  {activePlanSteps.length > 0 && (
                    <button
                      type="button"
                      data-testid="plan-clear-btn"
                      onClick={onClearTaskPlan}
                      title="Clear checklist"
                      className="rounded-md p-1 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  )}
                </div>
              </div>

              {activePlanSteps.length > 0 && (
                <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-[var(--studio-bg-hover)]">
                  <div
                    className="h-full rounded-full bg-[var(--studio-success)] transition-all duration-300"
                    style={{
                      width: `${Math.round((donePlanCount / Math.max(1, activePlanSteps.length)) * 100)}%`,
                    }}
                  />
                </div>
              )}

              <div className="mt-2.5 space-y-1">
                {activePlanSteps.length === 0 ? (
                  <p className="text-[12px] text-[var(--studio-text-muted)]">
                    No active checklist yet. Add steps below or ask the Agent for a plan.
                  </p>
                ) : (
                  activePlanSteps.map((step, sIdx) => (
                    <div
                      key={`panel-step-${sIdx}-${step.title}`}
                      className="group flex items-center justify-between gap-2 rounded-md px-2 py-1 text-[12px] transition-colors hover:bg-[var(--studio-bg-hover)]"
                    >
                      <div className="flex min-w-0 flex-1 items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onToggleTaskStep(activePlanMessageId, sIdx)}
                          aria-label={`Toggle ${step.title}`}
                          className="shrink-0 cursor-pointer hover:opacity-85"
                        >
                          {step.status === 'done' ? (
                            <CheckCircle2 className="h-3.5 w-3.5 text-[var(--studio-success)]" />
                          ) : step.status === 'in_progress' && isGenerating ? (
                            <HopfPulseGlyph size={14} />
                          ) : step.status === 'in_progress' ? (
                            <Circle className="h-3.5 w-3.5 text-[var(--studio-warning)]" />
                          ) : step.status === 'failed' ? (
                            <XCircle className="h-3.5 w-3.5 text-[var(--studio-danger)]" />
                          ) : (
                            <Circle className="h-3.5 w-3.5 text-[var(--studio-text-muted)]" />
                          )}
                        </button>
                        <span
                          className={
                            step.status === 'done'
                              ? 'truncate text-[var(--studio-text-muted)] line-through'
                              : step.status === 'in_progress'
                                ? 'truncate font-medium text-[var(--studio-text-primary)]'
                                : step.status === 'failed'
                                  ? 'truncate text-[var(--studio-danger)]'
                                  : 'truncate text-[var(--studio-text-primary)]'
                          }
                          title={step.title}
                        >
                          {step.title}
                        </span>
                      </div>
                      {step.status === 'pending' && !isGenerating && (
                        <button
                          type="button"
                          onClick={() => onRunTaskStep(step.title)}
                          className="shrink-0 rounded px-1.5 py-0.5 text-[11px] font-medium text-[var(--studio-text-secondary)] opacity-0 transition-all group-hover:opacity-100 focus-visible:opacity-100 hover:bg-[var(--studio-bg-active)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                        >
                          Run
                        </button>
                      )}
                    </div>
                  ))
                )}

                <form onSubmit={handleSubmitNewStep} className="flex items-center gap-1.5 pt-1.5">
                  <input
                    type="text"
                    data-testid="plan-add-step-input"
                    value={newPlanStepText}
                    onChange={(e) => setNewPlanStepText(e.target.value)}
                    placeholder="+ Add a step…"
                    className="min-w-0 flex-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1 text-[12px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                  />
                  <button
                    type="submit"
                    data-testid="plan-add-step-btn"
                    disabled={!newPlanStepText.trim()}
                    aria-label="Add plan step"
                    className="flex h-6.5 w-6.5 shrink-0 items-center justify-center rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] disabled:opacity-35 cursor-pointer"
                  >
                    <Plus className="h-3.5 w-3.5" />
                  </button>
                </form>
              </div>
            </section>

            {/* 3. Subagents */}
            <section data-testid="inspector-subagents-section" className="px-3.5 py-3.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--studio-text-muted)]">
                  <Bot strokeWidth={1.65} className="h-3 w-3" />
                  <span>Subagents</span>
                  {subagents.length > 0 && (
                    <span className="tabular-nums text-[var(--studio-text-secondary)]">
                      {runningSubagentCount > 0 ? `${runningSubagentCount} live` : subagents.length}
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-1.5">
                  {onToggleSubagentAutoHandback && (
                    <button
                      type="button"
                      onClick={onToggleSubagentAutoHandback}
                      aria-pressed={subagentAutoHandback}
                      title="Automatically send completed subagent results back into the active agent thread"
                      className={`rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition-colors cursor-pointer ${
                        subagentAutoHandback
                          ? 'border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                          : 'border-[var(--studio-border)] text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                      }`}
                    >
                      Auto-handback
                    </button>
                  )}
                  <button
                    type="button"
                    data-testid="spawn-subagent-toggle"
                    onClick={() => setSpawnDrawerOpen((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                >
                    <Plus className="h-3 w-3" />
                    <span>{spawnDrawerOpen ? 'Close' : 'Spawn'}</span>
                  </button>
                </div>
              </div>

              {spawnDrawerOpen && (
                <form
                  onSubmit={handleSubmitSubagent}
                  data-testid="spawn-subagent-form"
                  className="mt-2.5 space-y-2 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-2.5"
                >
                  <div className="flex flex-wrap gap-1">
                    {SUBAGENT_PRESET_ROLES.map((rolePreset) => (
                      <button
                        key={rolePreset}
                        type="button"
                        onClick={() => setSubagentRole(rolePreset)}
                        className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition-colors cursor-pointer ${
                          subagentRole === rolePreset
                            ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                            : 'bg-[var(--studio-bg-hover)] text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                        }`}
                      >
                        {rolePreset}
                      </button>
                    ))}
                  </div>
                  <input
                    type="text"
                    value={subagentRole}
                    onChange={(e) => setSubagentRole(e.target.value)}
                    aria-label="Subagent role"
                    placeholder="Role (e.g. Researcher)"
                    className="w-full rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-[12px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                  />
                  <textarea
                    rows={2}
                    data-testid="subagent-prompt-input"
                    value={subagentPrompt}
                    onChange={(e) => setSubagentPrompt(e.target.value)}
                    placeholder="Assignment (e.g. Find where hopfProjectBaseQ30 is implemented)"
                    className="w-full resize-none rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1.5 text-[12px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                  />
                  <div className="flex justify-end">
                    <button
                      type="submit"
                      data-testid="subagent-launch-btn"
                      disabled={!subagentPrompt.trim()}
                      className="inline-flex items-center gap-1 rounded-md bg-[var(--studio-cta-bg)] px-2.5 py-1 text-[11.5px] font-semibold text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 disabled:opacity-40 cursor-pointer"
                    >
                      <Play className="h-3 w-3" />
                      <span>Launch Worker</span>
                    </button>
                  </div>
                </form>
              )}

              <div className="mt-2.5 space-y-1.5">
                {subagents.length === 0 ? (
                  <p className="text-[12px] text-[var(--studio-text-muted)]">
                    Delegate workspace research or review tasks to background workers.
                  </p>
                ) : (
                  subagents.map((sub) => {
                    const isOpen = expandedSubagentIds[sub.id] ?? sub.status === 'done';
                    const isActive = sub.status === 'running' || sub.status === 'queued';
                    return (
                      <div
                        key={sub.id}
                        data-testid={`subagent-card-${sub.id}`}
                        className="studio-glass-card rounded-xl border border-[var(--studio-border)] p-2.5 text-[12px]"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedSubagentIds((prev) => ({
                                ...prev,
                                [sub.id]: !isOpen,
                              }))
                            }
                            className="flex min-w-0 flex-1 items-center gap-1.5 text-left cursor-pointer"
                          >
                            {isActive ? (
                              <HopfPulseGlyph size={14} />
                            ) : sub.status === 'done' ? (
                              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--studio-success)]" />
                            ) : (
                              <XCircle className="h-3.5 w-3.5 shrink-0 text-[var(--studio-danger)]" />
                            )}
                            <span className="truncate font-medium text-[var(--studio-text-primary)]">
                              {sub.role}
                            </span>
                            <span className="text-[11px] tabular-nums text-[var(--studio-text-muted)]">
                              · {formatElapsed(sub.startedAt, sub.finishedAt)}
                            </span>
                          </button>
                          <span
                            className={`shrink-0 rounded px-1.5 py-0.5 text-[10.5px] font-medium ${
                              isActive
                                ? 'bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                                : sub.status === 'done'
                                  ? 'bg-[var(--studio-success-soft)] text-[var(--studio-success)]'
                                  : 'bg-[var(--studio-danger-soft)] text-[var(--studio-danger)]'
                            }`}
                          >
                            {sub.status}
                          </span>
                        </div>

                        <p className="mt-1 line-clamp-2 text-[11.5px] text-[var(--studio-text-muted)]">
                          {sub.prompt}
                        </p>
                        <div className="mt-1 text-[11.5px] text-[var(--studio-text-primary)]">
                          {sub.summary}
                        </div>

                        {isOpen && sub.output && (
                          <pre className="studio-code-well mt-2 max-h-40 overflow-auto rounded-lg border border-[var(--studio-border-hairline)] p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-[#C5D3EE]">
                            {sub.output}
                          </pre>
                        )}

                        <div className="mt-2 flex flex-wrap items-center justify-end gap-1.5">
                          {isActive ? (
                            <button
                              type="button"
                              onClick={() => onCancelSubagent(sub.id)}
                              className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] text-[var(--studio-danger)] hover:bg-[var(--studio-danger-soft)] cursor-pointer"
                            >
                              <Square className="h-2.5 w-2.5 fill-current" />
                              <span>Stop</span>
                            </button>
                          ) : (
                            <>
                              {sub.output && (
                                <button
                                  type="button"
                                  data-testid="subagent-send-to-chat-btn"
                                  onClick={() => onInsertSubagentResult(sub)}
                                  className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                                >
                                  <MessageSquarePlus className="h-3 w-3" />
                                  <span>Send to Chat</span>
                                </button>
                              )}
                              {sub.output && (
                                <button
                                  type="button"
                                  onClick={() => onSaveSubagentArtifact(sub)}
                                  className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                                >
                                  <FileText className="h-3 w-3" />
                                  <span>Save Artifact</span>
                                </button>
                              )}
                              <button
                                type="button"
                                onClick={() => onDismissSubagent(sub.id)}
                                className="rounded px-2 py-0.5 text-[11px] text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                              >
                                Dismiss
                              </button>
                            </>
                          )}
                        </div>

                        {!isActive && onFollowUpSubagent && (
                          <form
                            onSubmit={(e) => {
                              e.preventDefault();
                              const txt = (subagentFollowUps[sub.id] ?? '').trim();
                              if (!txt) return;
                              onFollowUpSubagent(sub.id, txt);
                              setSubagentFollowUps((prev) => ({ ...prev, [sub.id]: '' }));
                            }}
                            className="mt-2 flex items-center gap-1 border-t border-[var(--studio-border-hairline)] pt-2"
                          >
                            <input
                              type="text"
                              value={subagentFollowUps[sub.id] ?? ''}
                              onChange={(e) =>
                                setSubagentFollowUps((prev) => ({ ...prev, [sub.id]: e.target.value }))
                              }
                              placeholder="Send follow-up to this subagent…"
                              aria-label={`Follow up subagent ${sub.role}`}
                              className="min-w-0 flex-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2 py-1 text-[11px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                            />
                            <button
                              type="submit"
                              disabled={!(subagentFollowUps[sub.id] ?? '').trim()}
                              title="Send follow-up message"
                              className="rounded-md bg-[var(--studio-bg-hover)] p-1.5 text-[var(--studio-accent-text)] transition-colors hover:bg-[var(--studio-bg-active)] disabled:opacity-35 cursor-pointer"
                            >
                              <Send className="h-3 w-3" />
                            </button>
                          </form>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
            </section>

            {/* 3b. Scheduled Tasks (/schedule) */}
            <section data-testid="inspector-schedules-section" className="px-3.5 py-3.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--studio-text-muted)]">
                  <Clock strokeWidth={1.65} className="h-3 w-3" />
                  <span>Scheduled Runs</span>
                  {scheduledTasks.length > 0 && (
                    <span className="tabular-nums text-[var(--studio-text-secondary)]">
                      {activeScheduleCount}/{scheduledTasks.length}
                    </span>
                  )}
                </div>
                {onCreateScheduledTask && (
                  <button
                    type="button"
                    data-testid="schedule-add-toggle"
                    onClick={() => setScheduleDrawerOpen((v) => !v)}
                    className="inline-flex items-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                  >
                    <Plus className="h-3 w-3" />
                    <span>Schedule</span>
                  </button>
                )}
              </div>

              {scheduleDrawerOpen && onCreateScheduledTask && (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    const clean = scheduleSpecInput.trim();
                    if (!clean) return;
                    onCreateScheduledTask(clean);
                    setScheduleDrawerOpen(false);
                  }}
                  className="mt-2.5 flex items-center gap-1.5 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-2"
                >
                  <input
                    type="text"
                    data-testid="schedule-spec-input"
                    value={scheduleSpecInput}
                    onChange={(e) => setScheduleSpecInput(e.target.value)}
                    placeholder="every 10m Check build status"
                    aria-label="Schedule specification"
                    className="min-w-0 flex-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-1 text-[11.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                  />
                  <button
                    type="submit"
                    className="shrink-0 rounded-md bg-[var(--studio-accent)] px-2.5 py-1 text-[11px] font-semibold text-[var(--studio-text-on-accent)] cursor-pointer"
                  >
                    Add
                  </button>
                </form>
              )}

              <div className="mt-2 space-y-1.5">
                {scheduledTasks.length === 0 ? (
                  <p className="text-[12px] text-[var(--studio-text-muted)]">
                    Use <code className="font-mono text-[11px]">/schedule every 10m &lt;prompt&gt;</code> or click Schedule to automate background runs.
                  </p>
                ) : (
                  scheduledTasks.map((task) => {
                    const remainingMs = Math.max(0, task.nextRunAt - Date.now());
                    return (
                      <div
                        key={task.id}
                        data-testid={`scheduled-task-${task.id}`}
                        className="studio-glass-card rounded-xl border border-[var(--studio-border)] p-2.5 text-[12px]"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-medium text-[var(--studio-text-primary)]">
                            {task.label}
                          </span>
                          <span className="font-mono text-[10.5px] tabular-nums text-[var(--studio-text-muted)]">
                            {task.paused
                              ? 'Paused'
                              : `next ${formatDurationCompact(remainingMs)}`}
                            {task.runCount > 0 ? ` · ${task.runCount}×` : ''}
                          </span>
                        </div>
                        <p className="mt-1 line-clamp-2 text-[11.5px] text-[var(--studio-text-secondary)]">
                          {task.prompt}
                        </p>
                        <div className="mt-2 flex items-center justify-end gap-1.5">
                          {onRunScheduleNow && (
                            <button
                              type="button"
                              onClick={() => onRunScheduleNow(task.id)}
                              className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] text-[var(--studio-accent-text)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                            >
                              <Play className="h-2.5 w-2.5" />
                              <span>Run</span>
                            </button>
                          )}
                          {onToggleSchedulePause && (
                            <button
                              type="button"
                              onClick={() => onToggleSchedulePause(task.id)}
                              className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] cursor-pointer"
                            >
                              {task.paused ? (
                                <>
                                  <Play className="h-2.5 w-2.5" />
                                  <span>Resume</span>
                                </>
                              ) : (
                                <>
                                  <Pause className="h-2.5 w-2.5" />
                                  <span>Pause</span>
                                </>
                              )}
                            </button>
                          )}
                          {onDeleteScheduledTask && (
                            <button
                              type="button"
                              onClick={() => onDeleteScheduledTask(task.id)}
                              className="rounded px-2 py-0.5 text-[11px] text-[var(--studio-text-muted)] hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger)] cursor-pointer"
                            >
                              Delete
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </section>

            {/* 4. Consolidated Pending Changes (only rendered when diffs exist) */}
            {diffItems.length > 0 && (
              <section data-testid="inspector-pending-changes-section" className="px-3.5 py-3.5">
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setPendingChangesExpanded((v) => !v)}
                    className="flex items-center gap-1.5 font-medium uppercase tracking-[0.06em] text-[var(--studio-warning)] cursor-pointer"
                  >
                    {pendingChangesExpanded ? (
                      <ChevronDown className="h-3 w-3" />
                    ) : (
                      <ChevronRight className="h-3 w-3" />
                    )}
                    <FileDiff strokeWidth={1.65} className="h-3 w-3" />
                    <span>Pending Changes ({diffItems.length})</span>
                  </button>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={onAcceptAllFiles}
                      className="flex items-center gap-1 rounded-md bg-[var(--studio-cta-bg)] px-2 py-0.5 text-[11px] font-medium text-[var(--studio-cta-fg)] hover:opacity-90 cursor-pointer"
                    >
                      <Check className="h-2.5 w-2.5" />
                      <span>Keep All</span>
                    </button>
                    <button
                      type="button"
                      onClick={onRevertAllFiles}
                      className="flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] text-[var(--studio-text-secondary)] hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger)] cursor-pointer"
                    >
                      <RotateCcw className="h-2.5 w-2.5" />
                      <span>Undo All</span>
                    </button>
                  </div>
                </div>

                {pendingChangesExpanded && (
                  <div className="mt-2 divide-y divide-[var(--studio-border-hairline)]">
                    {diffItems.map((item) => {
                      const isOpen = expandedDiffPath === item.path;
                      return (
                        <div key={item.path} className="py-1.5 text-xs">
                          <div className="flex items-center justify-between gap-2 rounded-md px-1.5 py-1 hover:bg-[var(--studio-bg-hover)]">
                            <button
                              type="button"
                              onClick={() => setExpandedDiffPath(isOpen ? null : item.path)}
                              className="flex min-w-0 flex-1 items-center gap-1.5 text-left cursor-pointer"
                            >
                              {isOpen ? (
                                <ChevronDown className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
                              ) : (
                                <ChevronRight className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
                              )}
                              <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-secondary)]" />
                              <span className="truncate font-mono text-[11.5px] text-[var(--studio-text-primary)]">
                                {item.path}
                              </span>
                            </button>
                            <span className="flex shrink-0 items-center gap-1.5 font-mono text-[10.5px] tabular-nums">
                              {item.added > 0 && (
                                <span className="text-[var(--studio-success)]">+{item.added}</span>
                              )}
                              {item.removed > 0 && (
                                <span className="text-[var(--studio-danger)]">−{item.removed}</span>
                              )}
                            </span>
                          </div>

                          <div className="flex items-center justify-end gap-1.5 px-1.5 pt-1 text-[11px]">
                            <button
                              type="button"
                              onClick={() => onOpenDiffInEditor(item.path)}
                              className="rounded px-2 py-0.5 text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                            >
                              Split Diff
                            </button>
                            <button
                              type="button"
                              onClick={() => onAcceptFile(item.path)}
                              className="rounded px-2 py-0.5 text-[var(--studio-text-primary)] hover:bg-[var(--studio-success-soft)] hover:text-[var(--studio-success)] cursor-pointer"
                            >
                              Keep
                            </button>
                            <button
                              type="button"
                              onClick={() => onRevertFile(item.path)}
                              className="rounded px-2 py-0.5 text-[var(--studio-text-secondary)] hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger)] cursor-pointer"
                            >
                              Undo
                            </button>
                          </div>

                          {isOpen && item.hunks.length > 0 && (
                            <div className="studio-code-well mt-1.5 max-h-44 overflow-auto rounded-md border border-[var(--studio-border-hairline)] p-2 font-mono text-[10.5px] leading-relaxed">
                              {item.hunks.slice(0, 3).map((hunk) => (
                                <div key={hunk.id} className="mb-2 last:mb-0">
                                  {hunk.lines.slice(0, 10).map((ln, idx) => (
                                    <div
                                      key={`${hunk.id}-${idx}`}
                                      className={`px-1.5 py-0.5 whitespace-pre ${
                                        ln.kind === 'added'
                                          ? 'bg-emerald-500/15 text-[#86EFAC]'
                                          : ln.kind === 'removed'
                                            ? 'bg-rose-500/15 text-[#FCA5A5]'
                                            : 'text-[#8C98AF]'
                                      }`}
                                    >
                                      {ln.kind === 'added' ? '+' : ln.kind === 'removed' ? '-' : ' '}{' '}
                                      {ln.text}
                                    </div>
                                  ))}
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>
            )}
          </div>
        )}

        {activeTab === 'artifact' && (
          <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
            <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-2.5 py-1.5">
              <div className="inline-flex items-center gap-0.5 rounded-md bg-[var(--studio-bg-hover)] p-0.5 text-[11px]">
                <button
                  type="button"
                  onClick={() => setArtifactSubTab('artifacts')}
                  className={`rounded px-2.5 py-0.5 font-medium transition-colors cursor-pointer ${
                    artifactSubTab === 'artifacts'
                      ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                      : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  Docs{artifacts.length > 0 ? ` (${artifacts.length})` : ''}
                </button>
                <button
                  type="button"
                  onClick={() => setArtifactSubTab('preview')}
                  className={`flex items-center gap-1 rounded px-2.5 py-0.5 font-medium transition-colors cursor-pointer ${
                    artifactSubTab === 'preview'
                      ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                      : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  <span>Live Preview</span>
                  {hasPreviewableFiles && (
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--studio-success)]" />
                  )}
                </button>
              </div>
            </div>

            {artifactSubTab === 'preview' ? (
              <WorkspacePreviewPane files={files} onFixPreviewError={onFixPreviewError} />
            ) : (
              <>
                {artifacts.length > 1 && (
                  <div className="flex shrink-0 flex-wrap items-center gap-1 border-b border-[var(--studio-border-hairline)] px-2.5 py-1.5">
                    {artifacts.map((art) => {
                      const selected = effectiveArtifact?.id === art.id;
                      return (
                        <button
                          key={art.id}
                          type="button"
                          onClick={() => onSelectArtifact(art.id)}
                          title={art.name}
                          className={`max-w-[140px] truncate rounded px-2 py-0.5 font-mono text-[11px] transition-colors cursor-pointer ${
                            selected
                              ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                              : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                          }`}
                        >
                          {art.name}
                        </button>
                      );
                    })}
                  </div>
                )}

                {effectiveArtifact ? (
                  <ArtifactDrawer
                    embedded
                    artifact={effectiveArtifact}
                    onClose={() => {
                      onSelectArtifact(null);
                      onChangeTab('tasks');
                    }}
                    onSaveToWorkspace={onSaveArtifactToWorkspace}
                    onUpdateArtifact={onUpdateArtifact}
                    onApproveAndExecute={onApproveArtifact}
                    onRequestRevision={onRequestArtifactRevision}
                  />
                ) : (
                  <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
                    <div className="max-w-[230px] space-y-2.5">
                      <MinimalEmptyGlyph kind="artifacts" className="mx-auto" />
                      <div className="text-[13px] font-medium text-[var(--studio-text-primary)]">
                        No artifacts yet
                      </div>
                      <p className="text-[12px] leading-relaxed text-[var(--studio-text-muted)]">
                        Plans, diagrams, and interactive plots saved by the Agent appear here.
                      </p>
                      <button
                        type="button"
                        onClick={() => onChangeTab('tasks')}
                        className="mt-1 inline-flex items-center rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-3 py-1 text-[11.5px] font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-border-strong)] cursor-pointer"
                      >
                        Back to Tasks
                      </button>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {activeTab === 'hopf' && (
          <div className="flex min-h-0 flex-1 flex-col overflow-hidden">{hopfContent}</div>
        )}
      </div>
    </aside>
  );
}
