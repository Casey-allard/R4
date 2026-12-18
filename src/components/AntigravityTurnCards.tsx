import { useMemo, useState } from 'react';
import {
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  FileCode2,
  FileDiff,
  FileText,
  History,
  Layers,
  Loader2,
  Play,
  RotateCcw,
  Search,
  Terminal,
  Wrench,
  XCircle,
} from 'lucide-react';
import { AgentTaskStep } from '../engine/agentToolHarness';
import {
  deriveLiveFocusLabel,
  summarizeToolActivityPhases,
} from '../engine/antigravityStudioUpgrades';
import { StudioToolCallLog } from '../engine/d11Runtime';
import { TurnCheckpoint } from '../engine/diffAndCheckpoints';

interface TouchedFileSummary {
  readonly path: string;
  readonly kind: 'edit' | 'write' | 'delete';
  readonly addedLines: number;
  readonly removedLines: number;
  readonly diagErrors?: number;
  readonly diagWarnings?: number;
}

function summarizeTouchedFiles(toolCalls: readonly StudioToolCallLog[]): TouchedFileSummary[] {
  const byPath = new Map<string, TouchedFileSummary>();
  for (const tc of toolCalls) {
    if (
      tc.name !== 'workspace_write' &&
      tc.name !== 'workspace_replace' &&
      tc.name !== 'workspace_delete'
    ) {
      continue;
    }
    const path = typeof tc.args.path === 'string' ? tc.args.path.trim() : '';
    if (!path) continue;

    let added = 0;
    let removed = 0;
    let kind: TouchedFileSummary['kind'] = 'edit';

    if (tc.name === 'workspace_replace') {
      const oldText =
        typeof tc.args.target === 'string'
          ? tc.args.target
          : typeof tc.args.old_text === 'string'
            ? tc.args.old_text
            : '';
      const newText =
        typeof tc.args.replacement === 'string'
          ? tc.args.replacement
          : typeof tc.args.new_text === 'string'
            ? tc.args.new_text
            : '';
      removed = oldText ? oldText.split('\n').length : 0;
      added = newText ? newText.split('\n').length : 0;
      kind = 'edit';
    } else if (tc.name === 'workspace_write') {
      const content = typeof tc.args.content === 'string' ? tc.args.content : '';
      added = content ? content.split('\n').length : 0;
      kind = 'write';
    } else {
      kind = 'delete';
    }

    let diagErrors: number | undefined;
    let diagWarnings: number | undefined;
    if (tc.ok && (tc.name === 'workspace_replace' || tc.name === 'workspace_write')) {
      const diagMatch = /\[Auto-check\]\s+(\d+)\s+error\(s\),\s+(\d+)\s+warning\(s\)/i.exec(
        tc.output ?? ''
      );
      if (diagMatch) {
        diagErrors = Number(diagMatch[1]);
        diagWarnings = Number(diagMatch[2]);
      }
    }

    const prev = byPath.get(path);
    if (prev) {
      byPath.set(path, {
        path,
        kind: kind === 'delete' ? 'delete' : prev.kind,
        addedLines: prev.addedLines + added,
        removedLines: prev.removedLines + removed,
        diagErrors: diagErrors ?? prev.diagErrors,
        diagWarnings: diagWarnings ?? prev.diagWarnings,
      });
    } else {
      byPath.set(path, {
        path,
        kind,
        addedLines: added,
        removedLines: removed,
        diagErrors,
        diagWarnings,
      });
    }
  }
  return Array.from(byPath.values());
}

function summarizePythonPreview(rawCode: unknown): string {
  const lines = String(rawCode ?? '')
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (lines.length === 0) return 'Python snippet';
  const meaningful =
    lines.find((line) => !/^(?:import\s+|from\s+\S+\s+import\s+)/.test(line)) ?? lines[0];
  const normalized = meaningful.replace(/^#\s*/, '');
  const snippet = normalized.length > 52 ? `${normalized.slice(0, 49).trimEnd()}…` : normalized;
  return lines.length > 1 ? `${snippet} · ${lines.length} lines` : snippet;
}

function getToolActionMeta(tc: StudioToolCallLog): { title: string; preview: string } {
  const preview =
    tc.name === 'python_exec'
      ? summarizePythonPreview(tc.args.code ?? tc.args.script)
      : tc.name === 'linux_exec'
        ? String(tc.args.command ?? '')
        : tc.name === 'workspace_grep'
          ? String(tc.args.query ?? '')
          : tc.name === 'workspace_list'
            ? String(tc.args.prefix ?? 'all files')
            : tc.name === 'task_plan'
              ? (() => {
                  const count = Array.isArray(tc.args.steps) ? tc.args.steps.length : 0;
                  return `${count} ${count === 1 ? 'step' : 'steps'}`;
                })()
              : tc.name === 'studio_view'
                ? String(tc.args.view ?? '')
                : tc.name === 'artifact_write'
                  ? String(tc.args.name ?? '')
                  : tc.name === 'workspace_read' ||
                      tc.name === 'workspace_write' ||
                      tc.name === 'workspace_replace' ||
                      tc.name === 'workspace_delete'
                    ? String(tc.args.path ?? '')
                    : tc.name === 'web_search'
                      ? String(tc.args.query ?? '')
                      : tc.name === 'github_fetch' ||
                          tc.name === 'github_clone' ||
                          tc.name === 'github_pull'
                        ? String(tc.args.repo ?? 'active repo')
                        : tc.name === 'github_push'
                          ? String(tc.args.message ?? '')
                          : tc.name === 'github_create_pr'
                            ? String(tc.args.title ?? tc.args.head ?? '')
                            : tc.name === 'github_create_branch'
                              ? String(tc.args.branch ?? '')
                              : tc.name === 'github_list_prs'
                                ? String(tc.args.state ?? 'open')
                                : tc.name === 'github_merge_pr'
                                  ? `#${String(tc.args.pull_number ?? '')} (${String(tc.args.merge_method ?? 'squash')})`
                                  : tc.name === 'github_status'
                                    ? String(tc.args.dir ?? 'active repo')
                                    : tc.name === 'spawn_subagent'
                                      ? `${String(tc.args.role ?? 'Worker')}: ${String(tc.args.prompt ?? '').slice(0, 42)}`
                                      : tc.name === 'update_focus'
                                        ? String(tc.args.focus ?? '')
                                        : tc.name === 'ask_question'
                                          ? `${Array.isArray(tc.args.questions) ? tc.args.questions.length : 1} decision prompt(s)`
                                          : tc.name === 'schedule_task'
                                            ? String(tc.args.schedule ?? '')
                                            : JSON.stringify(tc.args).slice(0, 60);

  const title =
    tc.name === 'python_exec'
      ? 'Ran Python'
      : tc.name === 'linux_exec'
        ? 'Ran command'
        : tc.name === 'workspace_grep'
          ? 'Searched workspace'
          : tc.name === 'workspace_list'
            ? 'Listed files'
            : tc.name === 'workspace_read'
              ? 'Read file'
              : tc.name === 'workspace_replace'
                ? 'Edited file'
                : tc.name === 'workspace_write'
                  ? 'Wrote file'
                  : tc.name === 'workspace_delete'
                    ? 'Deleted file'
                    : tc.name === 'task_plan'
                      ? 'Updated plan'
                      : tc.name === 'artifact_write'
                        ? 'Published artifact'
                        : tc.name === 'web_search'
                          ? 'Searched web'
                          : tc.name === 'github_fetch'
                            ? 'Inspected GitHub'
                            : tc.name === 'github_clone'
                              ? 'Cloned repo'
                              : tc.name === 'github_pull'
                                ? 'Pulled repo'
                                : tc.name === 'github_status'
                                  ? 'Checked git status'
                                  : tc.name === 'github_push'
                                    ? 'Pushed to GitHub'
                                    : tc.name === 'github_create_pr'
                                      ? 'Created PR'
                                      : tc.name === 'github_create_branch'
                                        ? 'Created branch'
                                        : tc.name === 'github_list_prs'
                                          ? 'Listed PRs'
                                          : tc.name === 'github_merge_pr'
                                            ? 'Merged PR'
                                            : tc.name === 'spawn_subagent'
                                              ? 'Spawned subagent'
                                              : tc.name === 'update_focus'
                                                ? 'Updated focus'
                                                : tc.name === 'ask_question'
                                                  ? 'Asked question'
                                                  : tc.name === 'schedule_task'
                                                    ? 'Scheduled task'
                                                    : tc.name === 'studio_view'
                                                      ? 'Switched view'
                                                      : tc.name;

  return { title, preview };
}

interface AntigravityTaskBoundaryCardProps {
  messageId: string;
  taskSteps?: readonly AgentTaskStep[];
  toolCalls?: readonly StudioToolCallLog[];
  focusLabel?: string | null;
  isStreaming?: boolean;
  activeToolName?: string;
  onOpenFile: (path: string) => void;
  onOpenDiffForFile?: (path: string) => void;
  onRunCommandInTerminal?: (command: string) => void;
  onOpenArtifactByName: (name: string) => void;
  onToggleTaskStep?: (messageId: string, stepIndex: number) => void;
  onRunTaskStep?: (stepTitle: string) => void;
  onExecuteTaskPlan?: (steps: readonly AgentTaskStep[]) => void;
}

export function AntigravityTaskBoundaryCard({
  messageId,
  taskSteps = [],
  toolCalls = [],
  focusLabel,
  isStreaming = false,
  activeToolName,
  onOpenFile,
  onOpenDiffForFile,
  onRunCommandInTerminal,
  onOpenArtifactByName,
  onToggleTaskStep,
  onRunTaskStep,
  onExecuteTaskPlan,
}: AntigravityTaskBoundaryCardProps) {
  const hasSteps = taskSteps.length > 0;
  const hasTools = toolCalls.length > 0;
  const [expanded, setExpanded] = useState<boolean>(isStreaming || hasSteps);
  const [expandedToolIdx, setExpandedToolIdx] = useState<number | null>(null);

  const visibleTools = useMemo(() => {
    const filtered = toolCalls.filter((tc) => {
      if (tc.name === 'task_plan' && hasSteps) return false;
      if (tc.name === 'update_focus' && toolCalls.length > 1) return false;
      return true;
    });
    return filtered;
  }, [toolCalls, hasSteps]);

  const phaseSummaries = useMemo(() => summarizeToolActivityPhases(toolCalls), [toolCalls]);
  const liveFocus = useMemo(
    () => deriveLiveFocusLabel(focusLabel, toolCalls, activeToolName),
    [focusLabel, toolCalls, activeToolName]
  );

  if (!hasSteps && !hasTools && !liveFocus) return null;

  const doneCount = taskSteps.filter((s) => s.status === 'done').length;
  const activeStep = taskSteps.find((s) => s.status === 'in_progress');
  const totalDurationMs = toolCalls.reduce((acc, tc) => acc + (tc.durationMs || 0), 0);
  const errorCount = visibleTools.filter((tc) => !tc.ok).length;

  const headerTitle = isStreaming
    ? liveFocus ?? activeStep?.title ?? (activeToolName ? `Running ${activeToolName}…` : 'Executing task…')
    : hasSteps
      ? doneCount === taskSteps.length
        ? `Completed ${doneCount}/${taskSteps.length} steps`
        : `${doneCount}/${taskSteps.length} steps complete`
      : visibleTools.length >= 2 && liveFocus
        ? liveFocus
        : `Completed ${visibleTools.length} ${visibleTools.length === 1 ? 'action' : 'actions'}`;

  return (
    <div data-testid="antigravity-task-card" className="text-[11.5px]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="flex min-w-0 items-center gap-1.5 py-0.5 text-left text-[var(--studio-text-secondary)] transition-colors hover:text-[var(--studio-text-primary)] cursor-pointer"
        >
          {isStreaming ? (
            <Loader2 className="h-3 w-3 shrink-0 animate-spin text-[var(--studio-accent)]" />
          ) : expanded ? (
            <ChevronDown className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
          ) : (
            <ChevronRight className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
          )}
          <span className="truncate font-medium text-[var(--studio-text-primary)]">{headerTitle}</span>
          {phaseSummaries.length > 0 && !expanded && (
            <span className="hidden items-center gap-1 sm:inline-flex">
              {phaseSummaries.map((p) => (
                <span
                  key={p.kind}
                  className="rounded border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-1.5 py-0.5 text-[10px] text-[var(--studio-text-muted)]"
                >
                  {p.label} {p.count}
                </span>
              ))}
            </span>
          )}
          {visibleTools.length > 0 && (
            <span className="font-mono text-[10.5px] tabular-nums text-[var(--studio-text-muted)]">
              · {visibleTools.length} {visibleTools.length === 1 ? 'step' : 'steps'}
              {totalDurationMs > 0 ? ` (${totalDurationMs}ms)` : ''}
            </span>
          )}
          {!isStreaming && errorCount > 0 && (
            <span className="font-mono text-[10.5px] tabular-nums text-[var(--studio-danger)]">
              · {errorCount} failed
            </span>
          )}
        </button>

        {!isStreaming && hasSteps && doneCount < taskSteps.length && onExecuteTaskPlan && (
          <button
            type="button"
            data-testid="task-card-execute-plan"
            onClick={() => onExecuteTaskPlan(taskSteps)}
            className="inline-flex shrink-0 items-center gap-1 rounded-md border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--studio-accent-text)] transition-colors hover:brightness-110 cursor-pointer"
          >
            <Play className="h-2.5 w-2.5" />
            <span>Execute Plan</span>
          </button>
        )}
      </div>

      {expanded && (
        <div className="mt-1.5 ml-1.5 space-y-1.5 border-l border-[var(--studio-accent-border)] pl-3">
          {hasSteps && (
            <div className="space-y-1 py-0.5">
              {taskSteps.map((step, sIdx) => (
                <div
                  key={`${messageId}-step-${sIdx}-${step.title}`}
                  className="group flex items-center justify-between gap-2 text-[12px]"
                >
                  <div className="flex min-w-0 flex-1 items-center gap-2">
                    <button
                      type="button"
                      disabled={!onToggleTaskStep}
                      onClick={() => onToggleTaskStep?.(messageId, sIdx)}
                      aria-label={`Toggle step ${step.title}`}
                      className={`shrink-0 ${onToggleTaskStep ? 'cursor-pointer hover:opacity-85' : 'cursor-default'}`}
                    >
                      {step.status === 'done' ? (
                        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--studio-success)]" />
                      ) : step.status === 'in_progress' && isStreaming ? (
                        <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--studio-accent)]" />
                      ) : step.status === 'in_progress' ? (
                        <Circle className="h-3.5 w-3.5 shrink-0 text-[var(--studio-warning)]" />
                      ) : step.status === 'failed' ? (
                        <XCircle className="h-3.5 w-3.5 shrink-0 text-[var(--studio-danger)]" />
                      ) : (
                        <Circle className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                      )}
                    </button>
                    <span
                      className={
                        step.status === 'done'
                          ? 'text-[var(--studio-text-muted)] line-through'
                          : step.status === 'in_progress'
                            ? 'font-medium text-[var(--studio-text-primary)]'
                            : step.status === 'failed'
                              ? 'text-[var(--studio-danger)]'
                              : 'text-[var(--studio-text-secondary)]'
                      }
                    >
                      {step.title}
                    </span>
                  </div>
                  {!isStreaming && step.status === 'pending' && onRunTaskStep && (
                    <button
                      type="button"
                      onClick={() => onRunTaskStep(step.title)}
                      className="shrink-0 rounded border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--studio-accent-text)] opacity-0 transition-all group-hover:opacity-100 focus-visible:opacity-100 hover:border-[var(--studio-accent-border)] cursor-pointer"
                    >
                      Run
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}

          {visibleTools.length > 0 && (
            <div className="space-y-0.5 py-0.5">
              {visibleTools.map((tc, tIdx) => {
                const { title, preview } = getToolActionMeta(tc);
                const isOpen = expandedToolIdx === tIdx;
                const isFileTool =
                  (tc.name === 'workspace_read' ||
                    tc.name === 'workspace_write' ||
                    tc.name === 'workspace_replace') &&
                  typeof tc.args.path === 'string' &&
                  tc.args.path.length > 0;

                return (
                  <div key={`${messageId}-tool-${tIdx}`}>
                    <div className="flex items-center justify-between gap-2 py-1 text-[12px]">
                      <button
                        type="button"
                        onClick={() => setExpandedToolIdx(isOpen ? null : tIdx)}
                        aria-expanded={isOpen}
                        className="flex min-w-0 flex-1 items-center gap-2 text-left transition-colors hover:text-[var(--studio-text-primary)] cursor-pointer"
                      >
                        {isOpen ? (
                          <ChevronDown className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
                        ) : (
                          <ChevronRight className="h-3 w-3 shrink-0 text-[var(--studio-text-muted)]" />
                        )}
                        {tc.name === 'python_exec' ? (
                          <FileCode2 strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                        ) : tc.name === 'linux_exec' ? (
                          <Terminal strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                        ) : tc.name === 'workspace_grep' ? (
                          <Search strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                        ) : tc.name === 'artifact_write' ? (
                          <FileText strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                        ) : isFileTool ? (
                          <FileCode2 strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                        ) : (
                          <Wrench strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                        )}
                        <span className="shrink-0 whitespace-nowrap font-medium text-[var(--studio-text-primary)]">
                          {title}
                        </span>
                        <span className="truncate font-mono text-[11px] text-[var(--studio-text-muted)]">
                          {preview}
                        </span>
                      </button>

                      <div className="flex shrink-0 items-center gap-2">
                        {isFileTool && (
                          <button
                            type="button"
                            onClick={() => onOpenFile(String(tc.args.path))}
                            className="whitespace-nowrap text-[10.5px] text-[var(--studio-accent-text)] transition-colors hover:underline cursor-pointer"
                          >
                            Open
                          </button>
                        )}
                        {(tc.name === 'workspace_write' || tc.name === 'workspace_replace') &&
                          typeof tc.args.path === 'string' &&
                          onOpenDiffForFile && (
                            <button
                              type="button"
                              onClick={() => onOpenDiffForFile(String(tc.args.path))}
                              className="whitespace-nowrap text-[10.5px] text-[var(--studio-warning)] transition-colors hover:underline cursor-pointer"
                            >
                              Diff
                            </button>
                          )}
                        {tc.name === 'linux_exec' &&
                          typeof tc.args.command === 'string' &&
                          tc.args.command.trim().length > 0 &&
                          onRunCommandInTerminal && (
                            <button
                              type="button"
                              data-testid="tool-run-in-terminal"
                              onClick={() =>
                                onRunCommandInTerminal(String(tc.args.command).trim())
                              }
                              className="whitespace-nowrap text-[10.5px] text-[var(--studio-success)] transition-colors hover:underline cursor-pointer"
                            >
                              Run
                            </button>
                          )}
                        {tc.name === 'artifact_write' && typeof tc.args.name === 'string' && (
                          <button
                            type="button"
                            onClick={() => onOpenArtifactByName(String(tc.args.name))}
                            className="whitespace-nowrap text-[10.5px] text-[var(--studio-success)] transition-colors hover:underline cursor-pointer"
                          >
                            View
                          </button>
                        )}
                        <span
                          className={`font-mono text-[10px] tabular-nums ${
                            tc.ok ? 'text-[var(--studio-text-muted)]' : 'text-[var(--studio-danger)]'
                          }`}
                        >
                          {tc.ok ? `${tc.durationMs}ms` : 'ERR'}
                        </span>
                      </div>
                    </div>

                    {isOpen && (
                      <div className="studio-code-well max-h-52 overflow-auto rounded-md border border-[var(--studio-border)] p-3 font-mono text-[11px] leading-relaxed">
                        {tc.name === 'workspace_replace' &&
                        typeof (tc.args.target ?? tc.args.old_text) === 'string' &&
                        typeof (tc.args.replacement ?? tc.args.new_text) === 'string' ? (
                          <div className="space-y-2">
                            <div className="overflow-x-auto rounded-md border border-white/[0.06] bg-[#0B101D]">
                              {String(tc.args.target ?? tc.args.old_text)
                                .split('\n')
                                .slice(0, 14)
                                .map((line, li) => (
                                  <div
                                    key={`del-${li}`}
                                    className="bg-rose-500/15 px-2.5 py-0.5 whitespace-pre text-[#FCA5A5]"
                                  >
                                    - {line}
                                  </div>
                                ))}
                              {String(tc.args.replacement ?? tc.args.new_text)
                                .split('\n')
                                .slice(0, 14)
                                .map((line, li) => (
                                  <div
                                    key={`add-${li}`}
                                    className="bg-emerald-500/15 px-2.5 py-0.5 whitespace-pre text-[#86EFAC]"
                                  >
                                    + {line}
                                  </div>
                                ))}
                            </div>
                            <div className="text-[10.5px] text-[#9FB0CC]">{tc.output}</div>
                          </div>
                        ) : tc.name === 'python_exec' &&
                          typeof (tc.args.code ?? tc.args.script) === 'string' &&
                          String(tc.args.code ?? tc.args.script).trim().length > 0 ? (
                          <div className="space-y-2">
                            <pre className="overflow-x-auto rounded-lg border border-white/[0.06] bg-[#0B101D] px-2.5 py-2 whitespace-pre-wrap text-[#DCE6FA]">
                              {String(tc.args.code ?? tc.args.script)
                                .split(/\r?\n/)
                                .slice(0, 16)
                                .join('\n')}
                            </pre>
                            <pre className="whitespace-pre-wrap text-[#C5CBD6]">{tc.output}</pre>
                          </div>
                        ) : (
                          <pre className="whitespace-pre-wrap text-[#C5CBD6]">{tc.output}</pre>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

interface AntigravityTurnReviewCardProps {
  toolCalls?: readonly StudioToolCallLog[];
  artifactNames?: readonly string[];
  modifiedPaths?: readonly string[];
  checkpointForTurn?: TurnCheckpoint;
  isGenerating?: boolean;
  onOpenArtifactByName: (name: string) => void;
  onOpenFile: (path: string) => void;
  onOpenDiffForFile?: (path: string) => void;
  onUndoFileEdit?: (path: string) => void;
  onAcceptAllFiles?: () => void;
  onRewindToCheckpoint?: (checkpoint: TurnCheckpoint) => void;
}

export function AntigravityTurnReviewCard({
  toolCalls = [],
  artifactNames = [],
  modifiedPaths = [],
  checkpointForTurn,
  isGenerating = false,
  onOpenArtifactByName,
  onOpenFile,
  onOpenDiffForFile,
  onUndoFileEdit,
  onAcceptAllFiles,
  onRewindToCheckpoint,
}: AntigravityTurnReviewCardProps) {
  const touchedFiles = useMemo(() => summarizeTouchedFiles(toolCalls), [toolCalls]);
  const hasArtifacts = artifactNames.length > 0;
  const hasEdits = touchedFiles.length > 0;

  if (!hasArtifacts && !hasEdits) return null;

  const totalAdded = touchedFiles.reduce((s, f) => s + f.addedLines, 0);
  const totalRemoved = touchedFiles.reduce((s, f) => s + f.removedLines, 0);
  const hasPendingModifications = touchedFiles.some((f) => modifiedPaths.includes(f.path));

  return (
    <div
      data-testid="antigravity-review-card"
      className="studio-glass-card overflow-hidden rounded-xl border border-[var(--studio-border)]"
    >
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] px-3.5 py-2 text-[12px]">
        <div className="flex min-w-0 items-center gap-2">
          <FileDiff strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
          <span className="font-medium text-[var(--studio-text-primary)]">
            {hasEdits && hasArtifacts
              ? 'Changes & Artifacts'
              : hasEdits
                ? `Edited ${touchedFiles.length} ${touchedFiles.length === 1 ? 'file' : 'files'}`
                : `${artifactNames.length} ${artifactNames.length === 1 ? 'Artifact' : 'Artifacts'} ready`}
          </span>
          {hasEdits && (totalAdded > 0 || totalRemoved > 0) && (
            <span className="flex items-center gap-1.5 font-mono text-[11px] tabular-nums">
              {totalAdded > 0 && <span className="text-[var(--studio-success)]">+{totalAdded}</span>}
              {totalRemoved > 0 && <span className="text-[var(--studio-danger)]">−{totalRemoved}</span>}
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {hasPendingModifications && onAcceptAllFiles && !isGenerating && (
            <button
              type="button"
              onClick={onAcceptAllFiles}
              className="flex items-center gap-1 rounded-md bg-[var(--studio-cta-bg)] px-2.5 py-1 text-[11px] font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 cursor-pointer"
            >
              <Check className="h-3 w-3" />
              <span>Accept All</span>
            </button>
          )}
          {checkpointForTurn && onRewindToCheckpoint && !isGenerating && (
            <button
              type="button"
              onClick={() => onRewindToCheckpoint(checkpointForTurn)}
              title="Restore conversation & workspace files to before this turn"
              className="flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
            >
              <History className="h-3 w-3" />
              <span>Rewind</span>
            </button>
          )}
        </div>
      </div>

      {/* Body Rows: Artifacts + Edited Files */}
      <div className="divide-y divide-[var(--studio-border-hairline)]">
        {artifactNames.map((artName) => (
          <div
            key={`art-${artName}`}
            className="flex items-center justify-between gap-2 px-3.5 py-2 text-xs transition-colors hover:bg-[var(--studio-bg-hover)]"
          >
            <button
              type="button"
              onClick={() => onOpenArtifactByName(artName)}
              className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
            >
              <FileText strokeWidth={1.65} className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
              <span className="truncate font-mono text-[11.5px] font-medium text-[var(--studio-text-primary)]">
                {artName}
              </span>
              <span className="shrink-0 text-[11px] text-[var(--studio-text-muted)]">Artifact</span>
            </button>
            <button
              type="button"
              onClick={() => onOpenArtifactByName(artName)}
              className="shrink-0 rounded-md px-2 py-0.5 text-[11px] font-medium text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
            >
              Review
            </button>
          </div>
        ))}

        {touchedFiles.map((file) => {
          const isStillModified = modifiedPaths.includes(file.path);
          return (
            <div
              key={`edit-${file.path}`}
              className="flex items-center justify-between gap-2 px-3.5 py-2 text-xs transition-colors hover:bg-[var(--studio-bg-hover)]"
            >
              <button
                type="button"
                onClick={() =>
                  isStillModified && onOpenDiffForFile
                    ? onOpenDiffForFile(file.path)
                    : onOpenFile(file.path)
                }
                className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
              >
                <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[var(--studio-accent-text)]" />
                <span className="truncate font-mono text-[11.5px] text-[var(--studio-text-primary)]">
                  {file.path}
                </span>
                <span className="flex shrink-0 items-center gap-1 font-mono text-[10.5px] tabular-nums">
                  {file.addedLines > 0 && (
                    <span className="text-[var(--studio-success)]">+{file.addedLines}</span>
                  )}
                  {file.removedLines > 0 && (
                    <span className="text-[var(--studio-danger)]">−{file.removedLines}</span>
                  )}
                </span>
              </button>
              <div className="flex shrink-0 items-center gap-1.5">
                {file.diagErrors !== undefined && (
                  <span
                    data-testid="file-diag-pill"
                    className={`rounded-md border px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${
                      file.diagErrors === 0
                        ? 'border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] text-[var(--studio-success-text)]'
                        : 'border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] text-[var(--studio-danger-text)]'
                    }`}
                    title={`${file.diagErrors} error(s), ${file.diagWarnings ?? 0} warning(s)`}
                  >
                    {file.diagErrors === 0 ? '✓ 0 err' : `${file.diagErrors} err`}
                  </span>
                )}
                {isStillModified && onUndoFileEdit && !isGenerating && (
                  <button
                    type="button"
                    onClick={() => onUndoFileEdit(file.path)}
                    title={`Revert ${file.path} to before this edit`}
                    className="inline-flex items-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-0.5 text-[10.5px] text-[var(--studio-text-secondary)] transition-colors hover:border-[var(--studio-danger-border)] hover:text-[var(--studio-danger-text)] cursor-pointer"
                  >
                    <RotateCcw className="h-2.5 w-2.5" />
                    <span>Undo</span>
                  </button>
                )}
                {isStillModified && onOpenDiffForFile ? (
                  <button
                    type="button"
                    onClick={() => onOpenDiffForFile(file.path)}
                    className="rounded-md border border-[var(--studio-warning-border)] bg-[var(--studio-warning-soft)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--studio-warning)] transition-colors hover:brightness-110 cursor-pointer"
                  >
                    Review Diff
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => onOpenFile(file.path)}
                    className="rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-0.5 text-[10.5px] text-[var(--studio-text-secondary)] transition-colors hover:text-[var(--studio-text-primary)] cursor-pointer"
                  >
                    Open
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
