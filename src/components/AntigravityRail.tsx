import {
  FileText,
  MessageSquare,
  Plus,
  Search,
  Settings,
  Trash2,
} from 'lucide-react';
import { AgentArtifact } from '../engine/agentToolHarness';

export interface AgentSessionSummary {
  readonly id: string;
  readonly title: string;
  readonly updatedAt: string;
  readonly messageCount: number;
}

interface AntigravityRailProps {
  sessions: readonly AgentSessionSummary[];
  activeSessionId: string;
  onSelectSession: (id: string) => void;
  onCreateSession: () => void;
  onDeleteSession: (id: string) => void;
  artifacts: readonly AgentArtifact[];
  activeArtifactId: string | null;
  onOpenArtifact: (artifact: AgentArtifact) => void;
  onOpenCommandPalette: () => void;
  onOpenSettings: () => void;
  widthPx?: number;
}

export function AntigravityRail({
  sessions,
  activeSessionId,
  onSelectSession,
  onCreateSession,
  onDeleteSession,
  artifacts,
  activeArtifactId,
  onOpenArtifact,
  onOpenCommandPalette,
  onOpenSettings,
  widthPx,
}: AntigravityRailProps) {
  return (
    <aside
      aria-label="Workspace Rail"
      style={widthPx ? { width: `${widthPx}px` } : undefined}
      className={`flex h-full shrink-0 flex-col border-r border-white/[0.06] bg-[#090B0F]/78 backdrop-blur-2xl ${
        widthPx ? '' : 'w-[224px]'
      }`}
    >
      {/* Quick Command Trigger */}
      <div className="p-2.5">
        <button
          type="button"
          onClick={onOpenCommandPalette}
          className="flex w-full items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-white/[0.03] px-2.5 py-1.5 text-xs text-[#848EA3] shadow-[inset_0_1px_0_rgba(255,255,255,0.04)] transition-all hover:border-white/[0.12] hover:bg-white/[0.06] hover:text-white active:scale-[0.985]"
        >
          <span className="flex items-center gap-2 truncate">
            <Search className="h-3.5 w-3.5 shrink-0 text-[#6D778C]" />
            <span>Search</span>
          </span>
          <span className="shrink-0 font-mono text-[10px] text-[#5C667A]">⌘K</span>
        </button>
      </div>

      <div className="flex min-h-0 flex-1 flex-col space-y-5 overflow-y-auto px-2.5 py-2">
        {/* Conversations / Agent Threads */}
        <section className="space-y-1">
          <div className="flex items-center justify-between px-1.5 pb-0.5">
            <span className="text-[11px] font-medium text-[#6B7489]">Threads</span>
            <button
              type="button"
              onClick={onCreateSession}
              aria-label="Start new conversation"
              title="New conversation"
              className="flex h-5 w-5 items-center justify-center rounded-md text-[#6B7489] transition-colors hover:bg-white/[0.07] hover:text-white"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="space-y-0.5">
            {sessions.map((session) => {
              const active = session.id === activeSessionId;
              return (
                <div
                  key={session.id}
                  className={`group flex items-center justify-between gap-1 rounded-lg px-2 py-1.5 text-xs transition-all ${
                    active
                      ? 'bg-white/[0.08] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
                      : 'text-[#8A93A6] hover:bg-white/[0.04] hover:text-[#DCE2F0]'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectSession(session.id)}
                    className="flex min-w-0 flex-1 items-center gap-2 text-left"
                  >
                    <MessageSquare
                      className={`h-3.5 w-3.5 shrink-0 ${
                        active ? 'text-[#38BDF8]' : 'text-[#556075]'
                      }`}
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-[12px] font-medium">{session.title}</div>
                      <div className="font-mono text-[10px] tabular-nums text-[#5E687C]">
                        {session.messageCount} turns
                      </div>
                    </div>
                  </button>
                  {sessions.length > 1 && (
                    <button
                      type="button"
                      onClick={() => onDeleteSession(session.id)}
                      aria-label={`Delete conversation ${session.title}`}
                      className="opacity-0 rounded-md p-1 text-[#5E677A] transition-all hover:bg-white/[0.08] hover:text-[#FCA5A5] group-hover:opacity-100 focus:opacity-100"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* Agent Artifacts (only show section prominently when artifacts exist) */}
        {artifacts.length > 0 && (
          <section className="space-y-1 border-t border-white/[0.05] pt-3">
            <div className="flex items-center justify-between px-1.5 pb-0.5">
              <span className="text-[11px] font-medium text-[#646D80]">Artifacts</span>
              <span className="font-mono text-[10px] tabular-nums text-[#525B6E]">
                {artifacts.length}
              </span>
            </div>

            <div className="space-y-0.5">
              {artifacts.map((art) => {
                const isOpen = art.id === activeArtifactId;
                return (
                  <button
                    key={art.id}
                    type="button"
                    onClick={() => onOpenArtifact(art)}
                    className={`flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-xs transition-colors ${
                      isOpen
                        ? 'bg-white/[0.06] text-white'
                        : 'text-[#8A93A6] hover:bg-white/[0.03] hover:text-white'
                    }`}
                  >
                    <FileText className="h-3.5 w-3.5 shrink-0 text-[#34D399]" />
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-mono text-[11.5px]">{art.name}</div>
                      <div className="truncate text-[10px] text-[#596275]">{art.title}</div>
                    </div>
                  </button>
                );
              })}
            </div>
          </section>
        )}
      </div>

      {/* Bottom Settings Entry */}
      <div className="border-t border-white/[0.05] p-2.5">
        <button
          type="button"
          onClick={onOpenSettings}
          className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-xs font-medium text-[#80899D] transition-colors hover:bg-white/[0.04] hover:text-white"
        >
          <span className="flex items-center gap-2">
            <Settings className="h-3.5 w-3.5 text-[#667085]" />
            <span>Settings</span>
          </span>
          <span className="font-mono text-[10px] text-[#555E70]">⌘,</span>
        </button>
      </div>
    </aside>
  );
}
