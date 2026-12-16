import { useMemo, useState, type CSSProperties } from 'react';
import {
  Activity,
  Bot,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  Compass,
  Cpu,
  FileCode2,
  FileDiff,
  FileText,
  ListChecks,
  Loader2,
  MessageSquarePlus,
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
import { computeDiffHunks } from '../engine/diffAndCheckpoints';
import { ArtifactDrawer } from './ArtifactDrawer';
import { WorkspacePreviewPane } from './ArtifactVisualRenderer';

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
}: UnifiedRightInspectorProps) {
  const [expandedDiffPath, setExpandedDiffPath] = useState<string | null>(null);
  const [artifactSubTab, setArtifactSubTab] = useState<'artifacts' | 'preview'>('artifacts');
  const [expandedToolLogId, setExpandedToolLogId] = useState<string | null>(null);
  const [newPlanStepText, setNewPlanStepText] = useState('');
  const [spawnDrawerOpen, setSpawnDrawerOpen] = useState(false);
  const [subagentRole, setSubagentRole] = useState<string>('Researcher');
  const [subagentPrompt, setSubagentPrompt] = useState('');
  const [expandedSubagentIds, setExpandedSubagentIds] = useState<Record<string, boolean>>({});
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

  const runningSubagentCount = subagents.filter(
    (s) => s.status === 'running' || s.status === 'queued'
  ).length;
  const hasLiveWork = isGenerating || isConvertingModel || runningSubagentCount > 0;
  const donePlanCount = activePlanSteps.filter((s) => s.status === 'done').length;
  const pendingPlanCount = Math.max(0, activePlanSteps.length - donePlanCount);
  const tasksBadgeCount =
    (isGenerating ? 1 : 0) +
    (isConvertingModel ? 1 : 0) +
    runningSubagentCount +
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
      className="flex h-full w-full shrink-0 flex-col overflow-hidden border-l border-white/[0.06] bg-[#090B0F]/95 backdrop-blur-2xl lg:w-[var(--inspector-w)] lg:bg-[#090B0F]/84"
    >
      {/* Crisp Unified 3-Tab Inspector Bar: Tasks (default) · Artifacts · Hopf */}
      <div className="flex h-10 shrink-0 items-center justify-between gap-1.5 border-b border-white/[0.06] px-2.5">
        <div
          role="tablist"
          aria-label="Inspector tabs"
          className="flex min-w-0 flex-1 items-center gap-0.5 rounded-lg bg-white/[0.03] p-0.5 text-[11px] font-medium ring-1 ring-inset ring-white/[0.05]"
        >
          <button
            type="button"
            role="tab"
            data-testid="inspector-tab-tasks"
            aria-selected={activeTab === 'tasks'}
            onClick={() => onChangeTab('tasks')}
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-1 transition-all cursor-pointer ${
              activeTab === 'tasks'
                ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                : 'text-[#828B9E] hover:bg-white/[0.04] hover:text-[#DDE4F2]'
            }`}
          >
            <span className="relative flex items-center justify-center">
              <Activity className="h-3 w-3 shrink-0 text-[#38BDF8]" />
              {hasLiveWork && (
                <span className="absolute -top-0.5 -right-0.5 h-1.5 w-1.5 animate-pulse rounded-full bg-[#38BDF8]" />
              )}
            </span>
            <span>Tasks</span>
            {tasksBadgeCount > 0 && (
              <span className="font-mono text-[9.5px] tabular-nums text-[#7DD3FC]">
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
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-1 transition-all cursor-pointer ${
              activeTab === 'artifact'
                ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                : 'text-[#828B9E] hover:bg-white/[0.04] hover:text-[#DDE4F2]'
            }`}
          >
            <FileText className="h-3 w-3 shrink-0 text-[#34D399]" />
            <span>Artifacts</span>
            {artifacts.length > 0 && (
              <span className="font-mono text-[9.5px] tabular-nums text-[#6EE7B7]">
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
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-1 transition-all cursor-pointer ${
              activeTab === 'hopf'
                ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                : 'text-[#828B9E] hover:bg-white/[0.04] hover:text-[#DDE4F2]'
            }`}
          >
            <Compass className="h-3 w-3 shrink-0 text-[#A78BFA]" />
            <span>Hopf</span>
          </button>
        </div>

        {onClosePanel && (
          <button
            type="button"
            onClick={onClosePanel}
            aria-label="Close right inspector panel"
            title="Close inspector"
            className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-[#707A8F] transition-colors hover:bg-white/[0.07] hover:text-white cursor-pointer"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
      </div>

      {/* Tab Body */}
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
        {activeTab === 'tasks' && (
          <div
            data-testid="inspector-tasks-panel"
            className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3"
          >
            {/* 1. Background Tasks */}
            <section
              data-testid="inspector-background-tasks"
              className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3 shadow-[inset_0_1px_0_rgba(255,255,255,0.03)]"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wide text-[#DCE4F5]">
                  <Cpu className="h-3.5 w-3.5 text-[#38BDF8]" />
                  <span>Background Tasks</span>
                </div>
                {hasLiveWork ? (
                  <span className="inline-flex items-center gap-1 rounded-full border border-[#38BDF8]/30 bg-[#38BDF8]/12 px-2 py-0.5 text-[10px] font-medium text-[#7DD3FC]">
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#38BDF8]" />
                    Active
                  </span>
                ) : (
                  <span className="text-[10px] text-[#6E7990]">Idle</span>
                )}
              </div>

              <div className="mt-2.5 space-y-2">
                {isGenerating && (
                  <div className="flex items-center justify-between gap-2 rounded-lg border border-[#38BDF8]/25 bg-[#38BDF8]/[0.08] px-2.5 py-2 text-[11px]">
                    <div className="flex min-w-0 items-center gap-2">
                      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#38BDF8]" />
                      <div className="min-w-0">
                        <div className="truncate font-medium text-white">
                          {activeToolName
                            ? `Running ${activeToolName}`
                            : activeStreamPhase === 'thought'
                              ? 'Reasoning…'
                              : activeStreamPhase === 'prefill'
                                ? 'Prefilling prompt…'
                                : 'Streaming reply…'}
                        </div>
                        <div className="text-[10px] text-[#8FA2BD]">Primary Agent turn</div>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={onStopGenerating}
                      className="inline-flex shrink-0 items-center gap-1 rounded-md border border-rose-500/30 bg-rose-500/15 px-2 py-0.5 text-[10px] font-medium text-rose-200 transition-colors hover:bg-rose-500/25 cursor-pointer"
                    >
                      <Square className="h-2.5 w-2.5 fill-current" />
                      Stop
                    </button>
                  </div>
                )}

                {isConvertingModel && convertProgress && (
                  <div className="rounded-lg border border-[#A78BFA]/25 bg-[#A78BFA]/[0.07] px-2.5 py-2 text-[11px]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-medium text-[#E9D5FF]">
                        {convertProgress.message || 'Loading model…'}
                      </span>
                      <div className="flex shrink-0 items-center gap-1.5">
                        <span className="font-mono text-[10px] tabular-nums text-[#C4B5FD]">
                          {Math.min(100, Math.max(0, Math.round(convertProgress.percent)))}%
                        </span>
                        {onCancelModelConversion && (
                          <button
                            type="button"
                            onClick={onCancelModelConversion}
                            className="text-[10px] text-[#FCA5A5] hover:text-white cursor-pointer"
                          >
                            Cancel
                          </button>
                        )}
                      </div>
                    </div>
                    <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-white/[0.08]">
                      <div
                        className="h-full rounded-full bg-[#A78BFA] transition-all duration-300"
                        style={{
                          width: `${Math.min(100, Math.max(4, Math.round(convertProgress.percent)))}%`,
                        }}
                      />
                    </div>
                  </div>
                )}

                {queuedMessages.length > 0 && (
                  <div className="space-y-1">
                    <div className="text-[10px] font-medium uppercase tracking-wider text-[#7A8499]">
                      Queued Follow-ups ({queuedMessages.length})
                    </div>
                    {queuedMessages.map((qText, idx) => (
                      <div
                        key={`queued-${idx}-${qText.slice(0, 16)}`}
                        className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-white/[0.025] px-2 py-1.5 text-[11px]"
                      >
                        <span className="min-w-0 flex-1 truncate text-[#C9D2E3]">{qText}</span>
                        <div className="flex shrink-0 items-center gap-1">
                          <button
                            type="button"
                            onClick={() => onSendQueuedNow(idx)}
                            title="Send immediately"
                            className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] text-[#7DD3FC] hover:bg-[#38BDF8]/15 cursor-pointer"
                          >
                            <Send className="h-2.5 w-2.5" />
                            <span>Now</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => onRemoveQueued(idx)}
                            aria-label="Remove queued message"
                            className="rounded p-0.5 text-[#7A8499] hover:text-white cursor-pointer"
                          >
                            <X className="h-3 w-3" />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {recentToolCalls.length > 0 ? (
                  <div className="space-y-1 pt-0.5">
                    <div className="text-[10px] font-medium uppercase tracking-wider text-[#707B92]">
                      Recent Activity
                    </div>
                    {recentToolCalls.slice(0, 6).map((tc, idx) => {
                      const logKey = `${tc.name}-${idx}`;
                      const isOpen = expandedToolLogId === logKey;
                      return (
                        <div
                          key={logKey}
                          className="rounded-lg border border-white/[0.05] bg-[#0B0E16]/70 text-[11px]"
                        >
                          <button
                            type="button"
                            onClick={() => setExpandedToolLogId(isOpen ? null : logKey)}
                            className="flex w-full items-center justify-between gap-2 px-2 py-1.5 text-left hover:bg-white/[0.03] cursor-pointer"
                          >
                            <div className="flex min-w-0 items-center gap-1.5">
                              {isOpen ? (
                                <ChevronDown className="h-3 w-3 shrink-0 text-[#68738A]" />
                              ) : (
                                <ChevronRight className="h-3 w-3 shrink-0 text-[#68738A]" />
                              )}
                              <span
                                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                                  tc.ok ? 'bg-[#34D399]' : 'bg-[#F87171]'
                                }`}
                              />
                              <span className="truncate font-mono text-[10.5px] text-[#DCE4F4]">
                                {tc.name}
                              </span>
                            </div>
                            <span className="shrink-0 font-mono text-[10px] tabular-nums text-[#6F7B91]">
                              {tc.ok ? `${tc.durationMs ?? 1}ms` : 'ERR'}
                            </span>
                          </button>
                          {isOpen && (
                            <pre className="max-h-28 overflow-auto border-t border-white/[0.05] bg-[#06080E]/80 p-2 font-mono text-[10px] whitespace-pre-wrap text-[#9AA6BD]">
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
                    <p className="text-[11px] text-[#727E95]">
                      Live turns, model downloads, and tool runs appear here in real time.
                    </p>
                  )
                )}
              </div>
            </section>

            {/* 2. Active Plan */}
            <section
              data-testid="inspector-plan-section"
              className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3 shadow-[inset_0_1px_0_rgba(255,255,255,0.03)]"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wide text-[#DCE4F5]">
                  <ListChecks className="h-3.5 w-3.5 text-[#34D399]" />
                  <span>Active Plan</span>
                  {activePlanSteps.length > 0 && (
                    <span className="font-mono text-[10px] tabular-nums text-[#8F9BB3]">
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
                      className="inline-flex items-center gap-1 rounded-md border border-[#38BDF8]/30 bg-[#38BDF8]/12 px-2 py-0.5 text-[10px] font-medium text-[#7DD3FC] transition-colors hover:bg-[#38BDF8]/24 hover:text-white cursor-pointer"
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
                      className="rounded-md p-1 text-[#727D93] transition-colors hover:bg-white/[0.06] hover:text-white cursor-pointer"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  )}
                </div>
              </div>

              {activePlanSteps.length > 0 && (
                <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-white/[0.07]">
                  <div
                    className="h-full rounded-full bg-[#34D399] transition-all duration-300"
                    style={{
                      width: `${Math.round((donePlanCount / Math.max(1, activePlanSteps.length)) * 100)}%`,
                    }}
                  />
                </div>
              )}

              <div className="mt-2.5 space-y-1.5">
                {activePlanSteps.length === 0 ? (
                  <p className="text-[11px] text-[#727E95]">
                    No active checklist yet. Ask the Agent for a plan or add your own steps below.
                  </p>
                ) : (
                  activePlanSteps.map((step, sIdx) => (
                    <div
                      key={`panel-step-${sIdx}-${step.title}`}
                      className="group flex items-center justify-between gap-2 rounded-lg border border-white/[0.05] bg-[#0B0E16]/60 px-2 py-1.5 text-[11.5px]"
                    >
                      <div className="flex min-w-0 flex-1 items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onToggleTaskStep(activePlanMessageId, sIdx)}
                          aria-label={`Toggle ${step.title}`}
                          className="shrink-0 cursor-pointer hover:opacity-85"
                        >
                          {step.status === 'done' ? (
                            <CheckCircle2 className="h-3.5 w-3.5 text-[#34D399]" />
                          ) : step.status === 'in_progress' && isGenerating ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin text-[#38BDF8]" />
                          ) : step.status === 'in_progress' ? (
                            <Circle className="h-3.5 w-3.5 text-[#FBBF24]" />
                          ) : step.status === 'failed' ? (
                            <XCircle className="h-3.5 w-3.5 text-[#F87171]" />
                          ) : (
                            <Circle className="h-3.5 w-3.5 text-[#556075]" />
                          )}
                        </button>
                        <span
                          className={
                            step.status === 'done'
                              ? 'truncate text-[#8490A7] line-through decoration-white/20'
                              : step.status === 'in_progress'
                                ? 'truncate font-medium text-white'
                                : step.status === 'failed'
                                  ? 'truncate text-[#FCA5A5]'
                                  : 'truncate text-[#DCE4F4]'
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
                          className="shrink-0 rounded border border-white/[0.08] bg-white/[0.04] px-1.5 py-0.5 text-[10px] font-medium text-[#93B8FF] transition-colors hover:border-[#38BDF8]/40 hover:bg-[#38BDF8]/15 hover:text-white cursor-pointer"
                        >
                          Run
                        </button>
                      )}
                    </div>
                  ))
                )}

                <form onSubmit={handleSubmitNewStep} className="flex items-center gap-1.5 pt-1">
                  <input
                    type="text"
                    data-testid="plan-add-step-input"
                    value={newPlanStepText}
                    onChange={(e) => setNewPlanStepText(e.target.value)}
                    placeholder="+ Add a step…"
                    className="min-w-0 flex-1 rounded-lg border border-white/[0.08] bg-[#0B0E16]/85 px-2.5 py-1 text-[11px] text-[#E6ECF8] placeholder-[#68738A] focus:border-[#34D399]/50 focus:outline-none"
                  />
                  <button
                    type="submit"
                    data-testid="plan-add-step-btn"
                    disabled={!newPlanStepText.trim()}
                    aria-label="Add plan step"
                    className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#9AA6BD] transition-colors hover:text-white disabled:opacity-40 cursor-pointer"
                  >
                    <Plus className="h-3 w-3" />
                  </button>
                </form>
              </div>
            </section>

            {/* 3. Subagents */}
            <section
              data-testid="inspector-subagents-section"
              className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3 shadow-[inset_0_1px_0_rgba(255,255,255,0.03)]"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wide text-[#DCE4F5]">
                  <Bot className="h-3.5 w-3.5 text-[#A78BFA]" />
                  <span>Subagents</span>
                  {subagents.length > 0 && (
                    <span className="font-mono text-[10px] tabular-nums text-[#C4B5FD]">
                      {runningSubagentCount > 0 ? `${runningSubagentCount} live` : subagents.length}
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  data-testid="spawn-subagent-toggle"
                  onClick={() => setSpawnDrawerOpen((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-md border border-[#A78BFA]/30 bg-[#A78BFA]/12 px-2 py-0.5 text-[10px] font-medium text-[#DDD6FE] transition-colors hover:bg-[#A78BFA]/24 hover:text-white cursor-pointer"
                >
                  <Plus className="h-2.5 w-2.5" />
                  <span>{spawnDrawerOpen ? 'Close' : 'Spawn'}</span>
                </button>
              </div>

              {spawnDrawerOpen && (
                <form
                  onSubmit={handleSubmitSubagent}
                  data-testid="spawn-subagent-form"
                  className="mt-2.5 space-y-2 rounded-lg border border-[#A78BFA]/25 bg-[#0C0F19]/90 p-2.5"
                >
                  <div className="flex flex-wrap gap-1">
                    {SUBAGENT_PRESET_ROLES.map((rolePreset) => (
                      <button
                        key={rolePreset}
                        type="button"
                        onClick={() => setSubagentRole(rolePreset)}
                        className={`rounded-md px-2 py-0.5 text-[10px] font-medium transition-colors cursor-pointer ${
                          subagentRole === rolePreset
                            ? 'bg-[#A78BFA]/25 text-white ring-1 ring-inset ring-[#A78BFA]/45'
                            : 'bg-white/[0.04] text-[#96A1B6] hover:text-white'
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
                    className="w-full rounded-md border border-white/[0.08] bg-[#07090F] px-2.5 py-1 text-[11px] text-white placeholder-[#68738A] focus:border-[#A78BFA]/50 focus:outline-none"
                  />
                  <textarea
                    rows={2}
                    data-testid="subagent-prompt-input"
                    value={subagentPrompt}
                    onChange={(e) => setSubagentPrompt(e.target.value)}
                    placeholder="Assignment (e.g. Find where task_plan or Hopf Q8 projection is implemented)"
                    className="w-full resize-none rounded-md border border-white/[0.08] bg-[#07090F] px-2.5 py-1.5 text-[11px] text-white placeholder-[#68738A] focus:border-[#A78BFA]/50 focus:outline-none"
                  />
                  <div className="flex justify-end">
                    <button
                      type="submit"
                      data-testid="subagent-launch-btn"
                      disabled={!subagentPrompt.trim()}
                      className="inline-flex items-center gap-1 rounded-md bg-[#E9D5FF] px-2.5 py-1 text-[11px] font-semibold text-[#110D1D] transition-colors hover:bg-white disabled:opacity-40 cursor-pointer"
                    >
                      <Play className="h-3 w-3" />
                      <span>Launch Worker</span>
                    </button>
                  </div>
                </form>
              )}

              <div className="mt-2.5 space-y-2">
                {subagents.length === 0 ? (
                  <p className="text-[11px] text-[#727E95]">
                    Delegate workspace research, code review, or analysis to parallel workers.
                  </p>
                ) : (
                  subagents.map((sub) => {
                    const isOpen = expandedSubagentIds[sub.id] ?? sub.status === 'done';
                    const isActive = sub.status === 'running' || sub.status === 'queued';
                    return (
                      <div
                        key={sub.id}
                        data-testid={`subagent-card-${sub.id}`}
                        className="rounded-lg border border-white/[0.07] bg-[#0B0E16]/85 p-2.5 text-[11px]"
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
                              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#A78BFA]" />
                            ) : sub.status === 'done' ? (
                              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#34D399]" />
                            ) : (
                              <XCircle className="h-3.5 w-3.5 shrink-0 text-[#F87171]" />
                            )}
                            <span className="truncate font-semibold text-white">{sub.role}</span>
                            <span className="font-mono text-[9.5px] text-[#7D88A0]">
                              · {formatElapsed(sub.startedAt, sub.finishedAt)}
                            </span>
                          </button>
                          <span
                            className={`shrink-0 rounded-full px-1.5 py-0.5 font-mono text-[9.5px] ${
                              isActive
                                ? 'bg-[#38BDF8]/15 text-[#7DD3FC]'
                                : sub.status === 'done'
                                  ? 'bg-[#34D399]/15 text-[#6EE7B7]'
                                  : 'bg-rose-500/15 text-rose-300'
                            }`}
                          >
                            {sub.status}
                          </span>
                        </div>

                        <p className="mt-1 line-clamp-2 text-[10.5px] text-[#8E99B0]">{sub.prompt}</p>
                        <div className="mt-1 text-[10.5px] text-[#C5D0E4]">{sub.summary}</div>

                        {isOpen && sub.output && (
                          <pre className="mt-2 max-h-40 overflow-auto rounded-md border border-white/[0.06] bg-[#06080E] p-2 font-mono text-[10px] leading-relaxed whitespace-pre-wrap text-[#B9C5DC]">
                            {sub.output}
                          </pre>
                        )}

                        <div className="mt-2 flex flex-wrap items-center justify-end gap-1.5">
                          {isActive ? (
                            <button
                              type="button"
                              onClick={() => onCancelSubagent(sub.id)}
                              className="inline-flex items-center gap-1 rounded border border-rose-500/30 bg-rose-500/12 px-2 py-0.5 text-[10px] text-rose-200 hover:bg-rose-500/24 cursor-pointer"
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
                                  className="inline-flex items-center gap-1 rounded border border-[#38BDF8]/25 bg-[#38BDF8]/10 px-2 py-0.5 text-[10px] text-[#7DD3FC] hover:bg-[#38BDF8]/20 hover:text-white cursor-pointer"
                                >
                                  <MessageSquarePlus className="h-2.5 w-2.5" />
                                  <span>Send to Chat</span>
                                </button>
                              )}
                              {sub.output && (
                                <button
                                  type="button"
                                  onClick={() => onSaveSubagentArtifact(sub)}
                                  className="inline-flex items-center gap-1 rounded border border-[#34D399]/25 bg-[#34D399]/10 px-2 py-0.5 text-[10px] text-[#6EE7B7] hover:bg-[#34D399]/20 hover:text-white cursor-pointer"
                                >
                                  <FileText className="h-2.5 w-2.5" />
                                  <span>Save Artifact</span>
                                </button>
                              )}
                              <button
                                type="button"
                                onClick={() => onDismissSubagent(sub.id)}
                                className="rounded border border-white/[0.08] bg-white/[0.03] px-2 py-0.5 text-[10px] text-[#8E99B0] hover:text-white cursor-pointer"
                              >
                                Dismiss
                              </button>
                            </>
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
              <section
                data-testid="inspector-pending-changes-section"
                className="rounded-xl border border-amber-400/20 bg-amber-400/[0.03] shadow-[inset_0_1px_0_rgba(255,255,255,0.03)]"
              >
                <div className="flex items-center justify-between gap-2 px-3 py-2 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setPendingChangesExpanded((v) => !v)}
                    className="flex items-center gap-1.5 font-semibold text-[#FDE68A] cursor-pointer"
                  >
                    {pendingChangesExpanded ? (
                      <ChevronDown className="h-3 w-3" />
                    ) : (
                      <ChevronRight className="h-3 w-3" />
                    )}
                    <FileDiff className="h-3.5 w-3.5 text-[#FBBF24]" />
                    <span>Pending Changes ({diffItems.length})</span>
                  </button>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={onAcceptAllFiles}
                      className="flex items-center gap-1 rounded-md bg-[#34D399]/14 px-2 py-0.5 text-[10px] font-medium text-[#6EE7B7] ring-1 ring-inset ring-[#34D399]/25 hover:bg-[#34D399]/24 hover:text-white cursor-pointer"
                    >
                      <Check className="h-2.5 w-2.5" />
                      <span>Keep All</span>
                    </button>
                    <button
                      type="button"
                      onClick={onRevertAllFiles}
                      className="flex items-center gap-1 rounded-md border border-white/[0.08] bg-white/[0.03] px-2 py-0.5 text-[10px] text-[#FCA5A5] hover:bg-rose-500/15 hover:text-white cursor-pointer"
                    >
                      <RotateCcw className="h-2.5 w-2.5" />
                      <span>Undo All</span>
                    </button>
                  </div>
                </div>

                {pendingChangesExpanded && (
                  <div className="divide-y divide-white/[0.05] border-t border-white/[0.06]">
                    {diffItems.map((item) => {
                      const isOpen = expandedDiffPath === item.path;
                      return (
                        <div key={item.path} className="text-xs">
                          <div className="flex items-center justify-between gap-2 px-3 py-2 hover:bg-white/[0.03]">
                            <button
                              type="button"
                              onClick={() => setExpandedDiffPath(isOpen ? null : item.path)}
                              className="flex min-w-0 flex-1 items-center gap-1.5 text-left cursor-pointer"
                            >
                              {isOpen ? (
                                <ChevronDown className="h-3 w-3 shrink-0 text-[#667085]" />
                              ) : (
                                <ChevronRight className="h-3 w-3 shrink-0 text-[#667085]" />
                              )}
                              <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[#7AA8FF]" />
                              <span className="truncate font-mono text-[11px] text-[#E2E8F5]">
                                {item.path}
                              </span>
                            </button>
                            <span className="flex shrink-0 items-center gap-1.5 font-mono text-[10px] tabular-nums">
                              {item.added > 0 && (
                                <span className="text-[#4ADE80]">+{item.added}</span>
                              )}
                              {item.removed > 0 && (
                                <span className="text-[#F87171]">−{item.removed}</span>
                              )}
                            </span>
                          </div>

                          <div className="flex items-center justify-end gap-1.5 px-3 pb-2 text-[10.5px]">
                            <button
                              type="button"
                              onClick={() => onOpenDiffInEditor(item.path)}
                              className="rounded border border-white/[0.08] bg-white/[0.04] px-2 py-0.5 text-[#93B8FF] hover:text-white cursor-pointer"
                            >
                              Split Diff
                            </button>
                            <button
                              type="button"
                              onClick={() => onAcceptFile(item.path)}
                              className="rounded border border-[#34D399]/25 bg-[#34D399]/10 px-2 py-0.5 text-[#6EE7B7] hover:bg-[#34D399]/20 hover:text-white cursor-pointer"
                            >
                              Keep
                            </button>
                            <button
                              type="button"
                              onClick={() => onRevertFile(item.path)}
                              className="rounded border border-white/[0.08] bg-white/[0.03] px-2 py-0.5 text-[#FCA5A5] hover:bg-rose-500/15 hover:text-white cursor-pointer"
                            >
                              Undo
                            </button>
                          </div>

                          {isOpen && item.hunks.length > 0 && (
                            <div className="max-h-44 overflow-auto border-t border-white/[0.04] bg-[#06080E]/80 p-2 font-mono text-[10.5px] leading-relaxed">
                              {item.hunks.slice(0, 3).map((hunk) => (
                                <div key={hunk.id} className="mb-2 last:mb-0">
                                  {hunk.lines.slice(0, 10).map((ln, idx) => (
                                    <div
                                      key={`${hunk.id}-${idx}`}
                                      className={`px-1.5 py-0.5 whitespace-pre ${
                                        ln.kind === 'added'
                                          ? 'bg-[#11261C]/80 text-[#86EFAC]'
                                          : ln.kind === 'removed'
                                            ? 'bg-[#261419]/80 text-[#FCA5A5]'
                                            : 'text-[#8B95A8]'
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
            <div className="flex shrink-0 items-center justify-between gap-2 border-b border-white/[0.05] bg-white/[0.015] px-2.5 py-1.5">
              <div className="inline-flex items-center gap-0.5 rounded-lg bg-white/[0.03] p-0.5 text-[10.5px]">
                <button
                  type="button"
                  onClick={() => setArtifactSubTab('artifacts')}
                  className={`rounded-md px-2.5 py-0.5 font-medium transition-colors cursor-pointer ${
                    artifactSubTab === 'artifacts'
                      ? 'bg-white/[0.1] text-white'
                      : 'text-[#828B9E] hover:text-white'
                  }`}
                >
                  Docs{artifacts.length > 0 ? ` (${artifacts.length})` : ''}
                </button>
                <button
                  type="button"
                  onClick={() => setArtifactSubTab('preview')}
                  className={`flex items-center gap-1 rounded-md px-2.5 py-0.5 font-medium transition-colors cursor-pointer ${
                    artifactSubTab === 'preview'
                      ? 'bg-white/[0.1] text-white'
                      : 'text-[#828B9E] hover:text-white'
                  }`}
                >
                  <span>Live Preview</span>
                  {hasPreviewableFiles && (
                    <span className="h-1.5 w-1.5 rounded-full bg-[#34D399]" />
                  )}
                </button>
              </div>
            </div>

            {artifactSubTab === 'preview' ? (
              <WorkspacePreviewPane files={files} onFixPreviewError={onFixPreviewError} />
            ) : (
              <>
                {artifacts.length > 1 && (
                  <div className="flex shrink-0 flex-wrap items-center gap-1 border-b border-white/[0.05] bg-white/[0.02] px-2.5 py-1.5">
                    {artifacts.map((art) => {
                      const selected = effectiveArtifact?.id === art.id;
                      return (
                        <button
                          key={art.id}
                          type="button"
                          onClick={() => onSelectArtifact(art.id)}
                          title={art.name}
                          className={`max-w-[140px] truncate rounded-md px-2 py-0.5 font-mono text-[10.5px] transition-colors cursor-pointer ${
                            selected
                              ? 'bg-white/[0.1] text-white'
                              : 'text-[#7F899E] hover:bg-white/[0.05] hover:text-white'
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
                    <div className="w-full max-w-[248px] rounded-2xl border border-white/[0.07] bg-white/[0.025] p-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]">
                      <FileText className="mx-auto h-5 w-5 text-[#34D399]/80" />
                      <div className="mt-2.5 text-xs font-medium text-white">No artifacts yet</div>
                      <p className="mt-1 text-[11px] leading-relaxed text-[#7E899F]">
                        Plans, diagrams, and interactive plots saved by the Agent appear here for review.
                      </p>
                      <button
                        type="button"
                        onClick={() => onChangeTab('tasks')}
                        className="mt-3 w-full rounded-xl border border-white/[0.08] bg-white/[0.04] px-3 py-1.5 text-[11px] font-medium text-[#CFD8EA] transition-colors hover:border-white/[0.15] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                      >
                        Back to Tasks & Activity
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
