import { useEffect, useMemo, useRef, useState } from 'react';
import {
  FileCode2,
  FileText,
  Layers,
  Play,
  Search,
  Settings,
  Wrench,
  X,
} from 'lucide-react';
import { AGENT_TOOL_REGISTRY, AgentArtifact, AgentToolName } from '../engine/agentToolHarness';
import { WorkspaceFile } from '../engine/d11Runtime';
import { SettingsTab } from './SettingsModal';

export interface CommandPaletteAction {
  readonly id: string;
  readonly group: 'Views' | 'Settings' | 'Workspace Files' | 'Artifacts' | 'Agent Tools';
  readonly label: string;
  readonly detail: string;
  readonly run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  files: readonly WorkspaceFile[];
  artifacts: readonly AgentArtifact[];
  onNavigateView: (view: 'agent' | 'files' | 'traces') => void;
  onOpenSettings: (tab: SettingsTab) => void;
  onOpenFile: (path: string) => void;
  onOpenArtifact: (artifact: AgentArtifact) => void;
  onRunToolSample: (tool: AgentToolName) => void;
}

export function CommandPalette({
  open,
  onClose,
  files,
  artifacts,
  onNavigateView,
  onOpenSettings,
  onOpenFile,
  onOpenArtifact,
  onRunToolSample,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setSelectedIndex(0);
      setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  const actions = useMemo<CommandPaletteAction[]>(() => {
    const views: CommandPaletteAction[] = [
      { id: 'v-agent', group: 'Views', label: 'Open Agent Workspace', detail: '4D Hopf + Antigravity Chat', run: () => onNavigateView('agent') },
      { id: 'v-files', group: 'Views', label: 'Open Files & Code Editor', detail: 'Browse & edit Linux workspace files', run: () => onNavigateView('files') },
      { id: 'v-traces', group: 'Views', label: 'Open Traces & Audit Logs', detail: 'Inspect OpenTelemetry + UOR canonical spans', run: () => onNavigateView('traces') },
    ];

    const settingsActions: CommandPaletteAction[] = [
      { id: 's-general', group: 'Settings', label: 'Settings: General & Autonomy', detail: 'Execution policy, Open-Web toggle, and 4D Hopf defaults', run: () => onOpenSettings('general') },
      { id: 's-tools', group: 'Settings', label: 'Settings: Agent Tools (13)', detail: 'Enable, disable, or test-run non-Google tools', run: () => onOpenSettings('tools') },
      { id: 's-models', group: 'Settings', label: 'Settings: Models & Gemma-4 Hub', detail: 'Load Qwen2.5-1.5B or upload .uor-r4 weights', run: () => onOpenSettings('models') },
      { id: 's-api', group: 'Settings', label: 'Settings: API Harness', detail: 'Free zero-auth OpenAI v1 gateway & local endpoints', run: () => onOpenSettings('api') },
    ];

    const fileActions: CommandPaletteAction[] = files.map((f) => ({
      id: `f-${f.path}`,
      group: 'Workspace Files',
      label: f.path,
      detail: `${f.content.split('\n').length} lines`,
      run: () => onOpenFile(f.path),
    }));

    const artifactActions: CommandPaletteAction[] = artifacts.map((art) => ({
      id: `a-${art.id}`,
      group: 'Artifacts',
      label: art.name,
      detail: art.title,
      run: () => onOpenArtifact(art),
    }));

    const toolActions: CommandPaletteAction[] = AGENT_TOOL_REGISTRY.map((t) => ({
      id: `t-${t.name}`,
      group: 'Agent Tools',
      label: `Run ${t.name}`,
      detail: t.description,
      run: () => onRunToolSample(t.name),
    }));

    return [...views, ...settingsActions, ...artifactActions, ...fileActions, ...toolActions];
  }, [artifacts, files, onNavigateView, onOpenArtifact, onOpenFile, onOpenSettings, onRunToolSample]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions.slice(0, 14);
    return actions
      .filter(
        (a) =>
          a.label.toLowerCase().includes(q) ||
          a.detail.toLowerCase().includes(q) ||
          a.group.toLowerCase().includes(q)
      )
      .slice(0, 14);
  }, [actions, query]);

  useEffect(() => {
    setSelectedIndex(0);
  }, [query]);

  if (!open) return null;

  const execute = (action: CommandPaletteAction) => {
    onClose();
    action.run();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Antigravity Command Palette"
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/65 px-4 pt-20 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl overflow-hidden rounded-xl border border-[#262D3D] bg-[#0E1118] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2.5 border-b border-[#1D222E] px-4 py-3">
          <Search className="h-4 w-4 shrink-0 text-[#7AA8FF]" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.preventDefault();
                onClose();
              } else if (e.key === 'ArrowDown') {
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
            placeholder="Jump to view, workspace file, artifact, or run an agent tool…"
            aria-label="Search commands, files, artifacts, and tools"
            className="min-w-0 flex-1 bg-transparent text-sm text-white placeholder-[#687182] focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close command palette"
            className="rounded p-1 text-[#7D8596] hover:bg-[#191F2C] hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="max-h-80 overflow-y-auto py-1.5">
          {filtered.length === 0 ? (
            <div className="px-4 py-8 text-center text-xs text-[#737B8C]">
              No matching views, files, artifacts, or tools.
            </div>
          ) : (
            filtered.map((item, idx) => {
              const selected = idx === selectedIndex;
              const Icon =
                item.group === 'Views'
                  ? Layers
                  : item.group === 'Settings'
                    ? Settings
                    : item.group === 'Workspace Files'
                      ? FileCode2
                      : item.group === 'Artifacts'
                        ? FileText
                        : Wrench;
              return (
                <button
                  key={item.id}
                  type="button"
                  onMouseEnter={() => setSelectedIndex(idx)}
                  onClick={() => execute(item)}
                  className={`flex w-full items-center justify-between gap-3 px-4 py-2 text-left transition-colors ${
                    selected ? 'bg-[#171E2E] text-white' : 'text-[#C5CBD6] hover:bg-[#131722]'
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <Icon className="h-3.5 w-3.5 shrink-0 text-[#7AA8FF]" />
                    <div className="min-w-0">
                      <div className="truncate text-xs font-medium">{item.label}</div>
                      <div className="truncate text-[11px] text-[#7D8698]">{item.detail}</div>
                    </div>
                  </div>
                  <span className="flex shrink-0 items-center gap-1 font-mono text-[10px] text-[#6B7384]">
                    {item.group === 'Agent Tools' && <Play className="h-2.5 w-2.5 text-[#4ADE80]" />}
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
