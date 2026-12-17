import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Bookmark,
  FileCode2,
  FileText,
  Layers,
  MessageSquare,
  Play,
  Search,
  Settings,
  Sparkles,
  Terminal,
  Wrench,
  X,
} from 'lucide-react';
import { AGENT_TOOL_REGISTRY, AgentArtifact, AgentToolName } from '../engine/agentToolHarness';
import { WorkspaceFile } from '../engine/d11Runtime';
import { extractFileSymbols } from '../engine/editorIdeHelpers';
import { DiscoveredSlashWorkflow } from '../engine/projectRulesAndWorkflows';
import type { PromptSnippet } from '../engine/promptSnippets';
import { SettingsTab } from './SettingsModal';

export type SettingsDeepLinkSubTab = 'tools' | 'rules' | 'plugins' | 'local' | 'providers';

export interface CommandPaletteAction {
  readonly id: string;
  readonly group:
    | 'Quick Actions'
    | 'Views'
    | 'Workflows'
    | 'Snippets'
    | 'Settings'
    | 'Workspace Files'
    | 'Symbols'
    | 'Threads'
    | 'Artifacts'
    | 'Agent Tools';
  readonly label: string;
  readonly detail: string;
  readonly run: () => void;
}

export interface CommandPaletteQuickAction {
  readonly id: string;
  readonly label: string;
  readonly detail: string;
  readonly run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  mode?: 'all' | 'files';
  onClose: () => void;
  files: readonly WorkspaceFile[];
  artifacts: readonly AgentArtifact[];
  workflows?: readonly DiscoveredSlashWorkflow[];
  sessions?: readonly {
    readonly id: string;
    readonly title: string;
    readonly updatedAt: string;
    readonly messageCount: number;
  }[];
  onSelectSession?: (id: string) => void;
  quickActions?: readonly CommandPaletteQuickAction[];
  snippets?: readonly PromptSnippet[];
  onInsertSnippet?: (snippet: PromptSnippet) => void;
  onNavigateView: (view: 'agent' | 'files' | 'traces' | 'telemetry' | 'scoreboard') => void;
  onOpenSettings: (tab: SettingsTab, subTab?: SettingsDeepLinkSubTab) => void;
  onOpenFile: (path: string) => void;
  onOpenFileAtLine?: (path: string, line?: number) => void;
  onOpenArtifact: (artifact: AgentArtifact) => void;
  onRunToolSample: (tool: AgentToolName) => void;
  onRunWorkflow?: (workflow: DiscoveredSlashWorkflow) => void;
}

export function CommandPalette({
  open,
  mode = 'all',
  onClose,
  files,
  artifacts,
  workflows = [],
  sessions = [],
  onSelectSession,
  quickActions = [],
  snippets = [],
  onInsertSnippet,
  onNavigateView,
  onOpenSettings,
  onOpenFile,
  onOpenFileAtLine,
  onOpenArtifact,
  onRunToolSample,
  onRunWorkflow,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setQuery('');
    setSelectedIndex(0);
    const focusTimer = window.setTimeout(() => inputRef.current?.focus(), 20);
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.clearTimeout(focusTimer);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [open, mode, onClose]);

  const actions = useMemo<CommandPaletteAction[]>(() => {
    const fileActions: CommandPaletteAction[] = files.map((f) => ({
      id: `f-${f.path}`,
      group: 'Workspace Files',
      label: f.path,
      detail: `${f.content.split('\n').length} lines${f.modified ? ' · Modified' : ''}`,
      run: () => onOpenFile(f.path),
    }));

    if (mode === 'files') {
      return fileActions;
    }

    const views: CommandPaletteAction[] = [
      {
        id: 'v-agent',
        group: 'Views',
        label: 'Open Agent Workspace',
        detail: '4D Hopf + Antigravity Chat',
        run: () => onNavigateView('agent'),
      },
      {
        id: 'v-files',
        group: 'Views',
        label: 'Open Files & Code Editor',
        detail: 'Browse, search, diff & edit Linux workspace files',
        run: () => onNavigateView('files'),
      },
      {
        id: 'v-traces',
        group: 'Views',
        label: 'Open 4D Hopf Trace Explorer',
        detail: 'Inspect OpenTelemetry + UOR canonical spans & anomalies',
        run: () => onNavigateView('traces'),
      },
      {
        id: 'v-telemetry',
        group: 'Views',
        label: 'Open OpenTelemetry Observability',
        detail: 'Live CPU, GPU, memory, network traffic & LLM stats over time',
        run: () => onNavigateView('telemetry'),
      },
      {
        id: 'v-scoreboard',
        group: 'Views',
        label: 'Open Eval Scoreboard',
        detail: 'Verified JSON eval receipts, baselines & null ablations',
        run: () => onNavigateView('scoreboard'),
      },
    ];

    const workflowActions: CommandPaletteAction[] = workflows.map((wf) => ({
      id: `wf-${wf.id}`,
      group: 'Workflows',
      label: `${wf.command} — ${wf.title}`,
      detail: `${wf.description} (${wf.sourcePath})`,
      run: () => onRunWorkflow?.(wf),
    }));

    const settingsActions: CommandPaletteAction[] = [
      {
        id: 's-general',
        group: 'Settings',
        label: 'Settings: General & Autonomy',
        detail: 'Execution policy, Open-Web toggle, and 4D Hopf defaults',
        run: () => onOpenSettings('general'),
      },
      {
        id: 's-rules',
        group: 'Settings',
        label: 'Settings: Rules & Memory',
        detail: 'Manage persistent Studio rules, memories, AGENTS.md & workflows (/learn)',
        run: () => onOpenSettings('tools', 'rules'),
      },
      {
        id: 's-tools',
        group: 'Settings',
        label: 'Settings: Agent Tools',
        detail: 'Enable, disable, or test-run workspace & sandbox tools',
        run: () => onOpenSettings('tools', 'tools'),
      },
      {
        id: 's-models',
        group: 'Settings',
        label: 'Settings: Models & Gemma-4 Hub',
        detail: 'Load Qwen2.5-1.5B, Gemma-4, or upload .uor-r4 weights',
        run: () => onOpenSettings('models', 'local'),
      },
      {
        id: 's-plugins',
        group: 'Settings',
        label: 'Settings: Plugins, Skills & MCP',
        detail: 'Install skills and connect live MCP servers',
        run: () => onOpenSettings('tools', 'plugins'),
      },
      {
        id: 's-github',
        group: 'Settings',
        label: 'Settings: GitHub Sync',
        detail: 'Pull and push workspace branches via OAuth',
        run: () => onOpenSettings('github'),
      },
      {
        id: 's-api',
        group: 'Settings',
        label: 'Settings: API Harness',
        detail: 'Free zero-auth OpenAI v1 gateway & local endpoints',
        run: () => onOpenSettings('models', 'providers'),
      },
    ];

    const artifactActions: CommandPaletteAction[] = artifacts.map((art) => ({
      id: `a-${art.id}`,
      group: 'Artifacts',
      label: art.name,
      detail: art.title,
      run: () => onOpenArtifact(art),
    }));

    const threadActions: CommandPaletteAction[] = onSelectSession
      ? sessions.map((s) => ({
          id: `th-${s.id}`,
          group: 'Threads',
          label: s.title,
          detail: `${s.messageCount} message(s) · ${s.updatedAt}`,
          run: () => onSelectSession(s.id),
        }))
      : [];

    const toolActions: CommandPaletteAction[] = AGENT_TOOL_REGISTRY.map((t) => ({
      id: `t-${t.name}`,
      group: 'Agent Tools',
      label: `Run ${t.name}`,
      detail: t.description,
      run: () => onRunToolSample(t.name),
    }));

    const quickActionEntries: CommandPaletteAction[] = quickActions.map((qa) => ({
      id: `qa-${qa.id}`,
      group: 'Quick Actions',
      label: qa.label,
      detail: qa.detail,
      run: qa.run,
    }));

    const snippetActions: CommandPaletteAction[] = snippets.map((sn) => ({
      id: `sn-${sn.id}`,
      group: 'Snippets',
      label: sn.title,
      detail: sn.prompt,
      run: () => onInsertSnippet?.(sn),
    }));

    return [
      ...quickActionEntries,
      ...views,
      ...workflowActions,
      ...snippetActions,
      ...settingsActions,
      ...threadActions,
      ...artifactActions,
      ...fileActions,
      ...toolActions,
    ];
  }, [
    artifacts,
    files,
    mode,
    onInsertSnippet,
    onNavigateView,
    onOpenArtifact,
    onOpenFile,
    onOpenSettings,
    onRunToolSample,
    onRunWorkflow,
    onSelectSession,
    quickActions,
    sessions,
    snippets,
    workflows,
  ]);

  const symbolMatches = useMemo<CommandPaletteAction[]>(() => {
    const q = query.trim().toLowerCase();
    if (!open || mode !== 'all' || q.length < 2) return [];
    const results: CommandPaletteAction[] = [];
    for (const f of files) {
      const syms = extractFileSymbols(f.content, f.path, f.language);
      for (const sym of syms) {
        if (sym.name.toLowerCase().includes(q)) {
          results.push({
            id: `sym-${f.path}-${sym.line}-${sym.name}`,
            group: 'Symbols',
            label: `${sym.kind} ${sym.name}`,
            detail: `${f.path}:${sym.line}`,
            run: () => (onOpenFileAtLine ? onOpenFileAtLine(f.path, sym.line) : onOpenFile(f.path)),
          });
          if (results.length >= 12) return results;
        }
      }
    }
    return results;
  }, [files, mode, onOpenFile, onOpenFileAtLine, open, query]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions.slice(0, 16);
    const matched = actions.filter(
      (a) =>
        a.label.toLowerCase().includes(q) ||
        a.detail.toLowerCase().includes(q) ||
        a.group.toLowerCase().includes(q)
    );
    if (symbolMatches.length === 0) return matched.slice(0, 18);
    return [...matched.slice(0, 12), ...symbolMatches.slice(0, 6)];
  }, [actions, query, symbolMatches]);

  useEffect(() => {
    setSelectedIndex(0);
  }, [query]);

  useEffect(() => {
    if (!open) return;
    const container = listRef.current;
    if (!container) return;
    const activeItem = container.querySelector<HTMLElement>(`[data-palette-idx="${selectedIndex}"]`);
    activeItem?.scrollIntoView({ block: 'nearest' });
  }, [open, selectedIndex]);

  if (!open) return null;

  const execute = (action: CommandPaletteAction) => {
    onClose();
    action.run();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={mode === 'files' ? 'Quick Open File' : 'Antigravity Command Palette'}
      className="studio-fade-in fixed inset-0 z-[55] flex items-start justify-center bg-[var(--studio-scrim)] px-3 pt-[11vh] backdrop-blur-md sm:px-4 sm:pt-[13vh]"
      onClick={onClose}
    >
      <div
        className="studio-modal-in studio-glass-modal w-full max-w-xl overflow-hidden rounded-2xl border border-[var(--studio-border)]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2 border-b border-[var(--studio-border-hairline)] px-3.5 py-3 sm:gap-2.5 sm:px-4 sm:py-3.5">
          <Search className="h-4 w-4 shrink-0 text-[var(--studio-accent-text)]" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'ArrowDown') {
                e.preventDefault();
                setSelectedIndex((i) => Math.min(filtered.length - 1, i + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setSelectedIndex((i) => Math.max(0, i - 1));
              } else if (e.key === 'Enter' && filtered[selectedIndex]) {
                e.preventDefault();
                execute(filtered[selectedIndex]);
              }
            }}
            placeholder={
              mode === 'files'
                ? 'Quick Open file (⌘P)…'
                : 'Jump to view, thread, file, tool…'
            }
            aria-label={
              mode === 'files'
                ? 'Quick open workspace file'
                : 'Search commands, workflows, files, artifacts, and tools'
            }
            className="min-w-0 flex-1 border-0 bg-transparent text-[13.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:outline-none"
          />
          <span className="hidden rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--studio-text-muted)] sm:inline">
            {mode === 'files' ? '⌘P' : '⌘K'}
          </span>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close command palette"
            className="shrink-0 rounded-lg p-1 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        <div ref={listRef} className="max-h-80 overflow-y-auto p-1.5">
          {filtered.length === 0 ? (
            <div className="px-4 py-8 text-center text-xs text-[var(--studio-text-muted)]">
              No matching {mode === 'files' ? 'workspace files' : 'views, workflows, files, or tools'}.
            </div>
          ) : (
            filtered.map((item, idx) => {
              const selected = idx === selectedIndex;
              const Icon =
                item.group === 'Quick Actions'
                  ? Sparkles
                  : item.group === 'Views'
                    ? Layers
                    : item.group === 'Workflows'
                      ? Terminal
                      : item.group === 'Snippets'
                        ? Bookmark
                        : item.group === 'Settings'
                          ? Settings
                          : item.group === 'Threads'
                            ? MessageSquare
                            : item.group === 'Workspace Files'
                              ? FileCode2
                              : item.group === 'Artifacts'
                                ? FileText
                                : Wrench;
              return (
                <button
                  key={item.id}
                  data-palette-idx={idx}
                  type="button"
                  onMouseEnter={() => setSelectedIndex(idx)}
                  onClick={() => execute(item)}
                  className={`flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2 text-left transition-colors cursor-pointer ${
                    selected
                      ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)] shadow-[inset_0_1px_0_var(--studio-rim-highlight)]'
                      : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)]'
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <Icon
                      className={`h-3.5 w-3.5 shrink-0 transition-colors ${
                        selected ? 'text-[var(--studio-accent)]' : 'text-[var(--studio-text-muted)]'
                      }`}
                    />
                    <div className="min-w-0">
                      <div className="truncate text-xs font-medium text-[var(--studio-text-primary)]">
                        {item.label}
                      </div>
                      <div className="truncate text-[11px] text-[var(--studio-text-muted)]">
                        {item.detail}
                      </div>
                    </div>
                  </div>
                  <span className="flex shrink-0 items-center gap-1 font-mono text-[10px] text-[var(--studio-text-muted)]">
                    {(item.group === 'Agent Tools' ||
                      item.group === 'Workflows' ||
                      item.group === 'Quick Actions') && (
                      <Play className="h-2.5 w-2.5 text-[var(--studio-success)]" />
                    )}
                    <span>{item.group}</span>
                  </span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}

