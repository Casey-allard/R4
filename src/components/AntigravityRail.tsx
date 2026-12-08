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
}: AntigravityRailProps) {
  return (
    <aside
      aria-label="Antigravity Workspace Rail"
      className="flex h-full w-[236px] shrink-0 flex-col border-r border-[#1C1F28] bg-[#0C0E13]"
    >
      {/* Quick Command Trigger */}
      <div className="border-b border-[#1A1D26] p-2.5">
        <button
          type="button"
          onClick={onOpenCommandPalette}
          className="flex w-full items-center justify-between gap-2 rounded-md border border-[#222735] bg-[#12151E] px-2.5 py-1.5 text-xs text-[#9AA2B2] transition-colors hover:border-[#3A4766] hover:text-white"
        >
          <span className="flex items-center gap-1.5 truncate">
            <Search className="h-3.5 w-3.5 shrink-0 text-[#7AA8FF]" />
            <span>Quick actions…</span>
          </span>
          <span className="shrink-0 font-mono text-[10px] text-[#6B7384]">⌘K</span>
        </button>
      </div>

      <div className="flex min-h-0 flex-1 flex-col space-y-5 overflow-y-auto px-2.5 py-3">
        {/* Conversations / Agent Threads */}
        <section className="space-y-1.5">
          <div className="flex items-center justify-between px-1">
            <span className="text-[11px] font-medium text-[#7F8798]">Conversations</span>
            <button
              type="button"
              onClick={onCreateSession}
              aria-label="Start new conversation"
              title="New conversation"
              className="flex h-5 w-5 items-center justify-center rounded text-[#8B92A0] transition-colors hover:bg-[#191E2A] hover:text-white"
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
                  className={`group flex items-center justify-between gap-1 rounded-md px-2 py-1.5 text-xs transition-colors ${
                    active
                      ? 'bg-[#171C28] text-white'
                      : 'text-[#9BA2B0] hover:bg-[#121620] hover:text-[#E2E6F0]'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectSession(session.id)}
                    className="flex min-w-0 flex-1 items-center gap-2 text-left"
                  >
                    <MessageSquare
                      className={`h-3.5 w-3.5 shrink-0 ${
                        active ? 'text-[#7AA8FF]' : 'text-[#666E7F]'
                      }`}
                    />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-[12px] font-medium">{session.title}</div>
                      <div className="font-mono text-[10px] tabular-nums text-[#677082]">
                        {session.messageCount} turns · {session.updatedAt}
                      </div>
                    </div>
                  </button>
                  {sessions.length > 1 && (
                    <button
                      type="button"
                      onClick={() => onDeleteSession(session.id)}
                      aria-label={`Delete conversation ${session.title}`}
                      className="opacity-0 rounded p-1 text-[#6E7789] transition-opacity hover:bg-[#222836] hover:text-[#FCA5A5] group-hover:opacity-100 focus:opacity-100"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* Agent Artifacts (Plans, Walkthroughs, Reports) */}
        <section className="space-y-1.5 border-t border-[#181B24] pt-3">
          <div className="flex items-center justify-between px-1">
            <span className="text-[11px] font-medium text-[#7F8798]">Artifacts</span>
            <span className="font-mono text-[10px] tabular-nums text-[#666E7F]">
              {artifacts.length}
            </span>
          </div>

          {artifacts.length === 0 ? (
            <p className="px-1 text-[11px] leading-relaxed text-[#656D7D]">
              Plans and walkthroughs published by the Agent appear here.
            </p>
          ) : (
            <div className="space-y-0.5">
              {artifacts.map((art) => {
                const isOpen = art.id === activeArtifactId;
                return (
                  <button
                    key={art.id}
                    type="button"
                    onClick={() => onOpenArtifact(art)}
                    className={`flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs transition-colors ${
                      isOpen
                        ? 'bg-[#171C28] text-white'
                        : 'text-[#9BA2B0] hover:bg-[#121620] hover:text-white'
                    }`}
                  >
                    <FileText className="h-3.5 w-3.5 shrink-0 text-[#4ADE80]" />
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-mono text-[11.5px]">{art.name}</div>
                      <div className="truncate text-[10px] text-[#677082]">
                        {art.title} · {art.updatedAt}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* Bottom Settings Entry */}
      <div className="border-t border-[#1A1D26] p-2.5">
        <button
          type="button"
          onClick={onOpenSettings}
          className="flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-xs font-medium text-[#9AA2B2] transition-colors hover:bg-[#141822] hover:text-white"
        >
          <span className="flex items-center gap-2">
            <Settings className="h-3.5 w-3.5 text-[#7AA8FF]" />
            <span>Settings</span>
          </span>
          <span className="font-mono text-[10px] text-[#666E7F]">⌘,</span>
        </button>
      </div>
    </aside>
  );
}
