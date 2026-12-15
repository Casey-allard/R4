import { useMemo, useState } from 'react';
import {
  FileDiff,
  FileText,
  Inbox,
  Loader2,
  MessageSquare,
  Plus,
  Search,
  Settings,
  Trash2,
  X,
} from 'lucide-react';
import { AgentArtifact } from '../engine/agentToolHarness';

export interface AgentSessionSummary {
  readonly id: string;
  readonly title: string;
  readonly updatedAt: string;
  readonly messageCount: number;
  readonly status?: 'running' | 'unread' | 'idle';
  readonly editedFilesCount?: number;
  readonly artifactCount?: number;
  readonly preview?: string;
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
  modifiedFilesCount?: number;
  onOpenDiffReview?: () => void;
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
  modifiedFilesCount = 0,
  onOpenDiffReview,
  widthPx,
}: AntigravityRailProps) {
  const [filterQuery, setFilterQuery] = useState('');
  const [showFilter, setShowFilter] = useState(false);

  const filteredSessions = useMemo(() => {
    const q = filterQuery.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter(
      (s) =>
        s.title.toLowerCase().includes(q) ||
        (s.preview && s.preview.toLowerCase().includes(q))
    );
  }, [sessions, filterQuery]);

  const unreadOrRunningCount = useMemo(
    () => sessions.filter((s) => s.status === 'running' || s.status === 'unread').length,
    [sessions]
  );

  return (
    <aside
      aria-label="Mission Inbox Rail"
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

      {/* Pending Workspace Changes Quick Banner */}
      {modifiedFilesCount > 0 && onOpenDiffReview && (
        <div className="px-2.5 pb-1">
          <button
            type="button"
            onClick={onOpenDiffReview}
            className="flex w-full items-center justify-between gap-2 rounded-lg border border-[#FBBF24]/25 bg-[#FBBF24]/8 px-2.5 py-1.5 text-left text-[11px] font-medium text-[#FCD34D] transition-colors hover:bg-[#FBBF24]/15 hover:text-white"
          >
            <span className="flex items-center gap-1.5 truncate">
              <FileDiff className="h-3.5 w-3.5 shrink-0" />
              <span className="truncate">Review Changes</span>
            </span>
            <span className="shrink-0 font-mono text-[10px] tabular-nums">{modifiedFilesCount}</span>
          </button>
        </div>
      )}

      <div className="flex min-h-0 flex-1 flex-col space-y-5 overflow-y-auto px-2.5 py-2">
        {/* Antigravity Mission Inbox */}
        <section className="space-y-1.5">
          <div className="flex items-center justify-between px-1.5">
            <span className="flex items-center gap-1.5 text-[11px] font-medium text-[#758096]">
              <Inbox className="h-3 w-3 text-[#657087]" />
              <span>Missions</span>
              {unreadOrRunningCount > 0 && (
                <span className="font-mono text-[10px] tabular-nums text-[#38BDF8]">
                  · {unreadOrRunningCount}
                </span>
              )}
            </span>
            <div className="flex items-center gap-0.5">
              {sessions.length > 2 && (
                <button
                  type="button"
                  onClick={() => {
                    setShowFilter((v) => !v);
                    if (showFilter) setFilterQuery('');
                  }}
                  aria-label="Filter missions"
                  title="Filter missions"
                  className={`flex h-5 w-5 items-center justify-center rounded-md transition-colors ${
                    showFilter || filterQuery
                      ? 'bg-white/[0.08] text-white'
                      : 'text-[#6B7489] hover:bg-white/[0.07] hover:text-white'
                  }`}
                >
                  <Search className="h-3 w-3" />
                </button>
              )}
              <button
                type="button"
                onClick={onCreateSession}
                aria-label="Start new mission"
                title="New mission"
                className="flex h-5 w-5 items-center justify-center rounded-md text-[#6B7489] transition-colors hover:bg-white/[0.07] hover:text-white"
              >
                <Plus className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {showFilter && (
            <div className="relative px-0.5">
              <input
                type="text"
                value={filterQuery}
                onChange={(e) => setFilterQuery(e.target.value)}
                placeholder="Filter missions…"
                className="w-full rounded-lg border border-white/[0.08] bg-white/[0.03] py-1 pr-6 pl-2 text-[11.5px] text-white placeholder-[#606A7E] focus:border-[#38BDF8]/40 focus:outline-none"
              />
              {filterQuery && (
                <button
                  type="button"
                  onClick={() => setFilterQuery('')}
                  aria-label="Clear filter"
                  className="absolute top-1/2 right-2 -translate-y-1/2 text-[#6B7489] hover:text-white"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          )}

          <div className="space-y-0.5">
            {filteredSessions.map((session) => {
              const active = session.id === activeSessionId;
              const isRunning = session.status === 'running';
              const isUnread = session.status === 'unread' && !active;

              return (
                <div
                  key={session.id}
                  className={`group flex items-center justify-between gap-1 rounded-xl px-2 py-1.5 text-xs transition-all ${
                    active
                      ? 'bg-white/[0.08] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
                      : 'text-[#8A93A6] hover:bg-white/[0.04] hover:text-[#DCE2F0]'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectSession(session.id)}
                    className="flex min-w-0 flex-1 items-start gap-2 text-left"
                  >
                    <span className="mt-0.5 shrink-0">
                      {isRunning ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-[#38BDF8]" />
                      ) : isUnread ? (
                        <span
                          aria-label="Completed mission"
                          className="mt-1 block h-2 w-2 rounded-full bg-[#34D399] shadow-[0_0_8px_rgba(52,211,153,0.65)]"
                        />
                      ) : (
                        <MessageSquare
                          className={`h-3.5 w-3.5 ${
                            active ? 'text-[#38BDF8]' : 'text-[#556075]'
                          }`}
                        />
                      )}
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="truncate text-[12px] font-medium">{session.title}</span>
                        <span className="shrink-0 font-mono text-[9.5px] tabular-nums text-[#556075]">
                          {session.updatedAt}
                        </span>
                      </div>
                      <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px] tabular-nums text-[#5E687C]">
                        <span>{session.messageCount} turns</span>
                        {Boolean(session.editedFilesCount) && (
                          <span className="text-[#FBBF24]/85">
                            · {session.editedFilesCount}f
                          </span>
                        )}
                        {Boolean(session.artifactCount) && (
                          <span className="text-[#34D399]/85">
                            · {session.artifactCount} art
                          </span>
                        )}
                      </div>
                    </div>
                  </button>
                  {sessions.length > 1 && (
                    <button
                      type="button"
                      onClick={() => onDeleteSession(session.id)}
                      aria-label={`Delete mission ${session.title}`}
                      className="rounded-md p-1 text-[#5E677A] opacity-0 transition-all hover:bg-white/[0.08] hover:text-[#FCA5A5] group-hover:opacity-100 focus:opacity-100"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* Agent Artifacts */}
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
                        ? 'bg-white/[0.08] text-white'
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
