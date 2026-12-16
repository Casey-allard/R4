import { useMemo, useState } from 'react';
import {
  FileDiff,
  FileText,
  Loader2,
  MessageSquare,
  Pencil,
  Pin,
  Plus,
  Search,
  Sparkles,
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
  readonly pinned?: boolean;
}

interface AntigravityRailProps {
  sessions: readonly AgentSessionSummary[];
  activeSessionId: string;
  onSelectSession: (id: string) => void;
  onCreateSession: () => void;
  onDeleteSession: (id: string) => void;
  onRenameSession?: (id: string, nextTitle: string) => void;
  onTogglePinSession?: (id: string) => void;
  artifacts: readonly AgentArtifact[];
  activeArtifactId: string | null;
  onOpenArtifact: (artifact: AgentArtifact) => void;
  onOpenCommandPalette: () => void;
  onOpenSettings?: () => void;
  modifiedFilesCount?: number;
  onOpenDiffReview?: () => void;
  widthPx?: number;
  embedded?: boolean;
}

export function AntigravityRail({
  sessions,
  activeSessionId,
  onSelectSession,
  onCreateSession,
  onDeleteSession,
  onRenameSession,
  onTogglePinSession,
  artifacts,
  activeArtifactId,
  onOpenArtifact,
  onOpenCommandPalette,
  modifiedFilesCount = 0,
  onOpenDiffReview,
  widthPx,
  embedded = false,
}: AntigravityRailProps) {
  const [filterQuery, setFilterQuery] = useState('');
  const [showFilter, setShowFilter] = useState(false);
  const [renamingSessionId, setRenamingSessionId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');

  const filteredSessions = useMemo(() => {
    const q = filterQuery.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter(
      (s) =>
        s.title.toLowerCase().includes(q) ||
        (s.preview && s.preview.toLowerCase().includes(q))
    );
  }, [sessions, filterQuery]);

  const pinnedSessions = useMemo(
    () => filteredSessions.filter((s) => s.pinned),
    [filteredSessions]
  );
  const unpinnedSessions = useMemo(
    () => filteredSessions.filter((s) => !s.pinned),
    [filteredSessions]
  );

  const unreadOrRunningCount = useMemo(
    () => sessions.filter((s) => s.status === 'running' || s.status === 'unread').length,
    [sessions]
  );

  const renderSessionRow = (session: AgentSessionSummary) => {
    const active = session.id === activeSessionId;
    const isRunning = session.status === 'running';
    const isUnread = session.status === 'unread' && !active;
    const isRenaming = renamingSessionId === session.id;

    return (
      <div
        key={session.id}
        className={`group flex items-center justify-between gap-1 rounded-xl px-2 py-1.5 text-xs transition-all ${
          active
            ? 'bg-white/[0.08] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]'
            : 'text-[#8A93A6] hover:bg-white/[0.04] hover:text-[#DCE2F0]'
        }`}
      >
        {isRenaming ? (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const clean = renameDraft.trim();
              if (clean && onRenameSession) {
                onRenameSession(session.id, clean);
              }
              setRenamingSessionId(null);
            }}
            className="flex flex-1 items-center gap-1 py-0.5"
          >
            <input
              type="text"
              value={renameDraft}
              onChange={(e) => setRenameDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Escape') {
                  e.preventDefault();
                  setRenamingSessionId(null);
                }
              }}
              onBlur={() => setRenamingSessionId(null)}
              autoFocus
              aria-label={`Rename ${session.title}`}
              className="min-w-0 flex-1 rounded-md border border-[#38BDF8]/50 bg-[#090B0F] px-2 py-0.5 text-[11.5px] text-white focus:outline-none"
            />
          </form>
        ) : (
          <>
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
                    aria-label="Completed chat"
                    className="mt-1 block h-2 w-2 rounded-full bg-[#34D399] shadow-[0_0_8px_rgba(52,211,153,0.65)]"
                  />
                ) : (
                  <MessageSquare
                    className={`h-3.5 w-3.5 ${active ? 'text-[#38BDF8]' : 'text-[#556075]'}`}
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
                    <span className="text-[#FBBF24]/85">· {session.editedFilesCount}f</span>
                  )}
                  {Boolean(session.artifactCount) && (
                    <span className="text-[#34D399]/85">· {session.artifactCount} art</span>
                  )}
                </div>
              </div>
            </button>
            <div className="flex shrink-0 items-center gap-0.5">
              {onTogglePinSession && (
                <button
                  type="button"
                  onClick={() => onTogglePinSession(session.id)}
                  aria-label={session.pinned ? `Unpin ${session.title}` : `Pin ${session.title}`}
                  title={session.pinned ? 'Unpin chat' : 'Pin chat'}
                  className={`rounded-md p-1 transition-all ${
                    session.pinned
                      ? 'text-[#38BDF8]'
                      : 'text-[#5E677A] opacity-0 group-hover:opacity-100 hover:bg-white/[0.08] hover:text-white focus:opacity-100'
                  }`}
                >
                  <Pin className="h-3 w-3" />
                </button>
              )}
              {onRenameSession && (
                <button
                  type="button"
                  onClick={() => {
                    setRenamingSessionId(session.id);
                    setRenameDraft(session.title);
                  }}
                  aria-label={`Rename chat ${session.title}`}
                  title="Rename chat"
                  className="rounded-md p-1 text-[#5E677A] opacity-0 transition-all hover:bg-white/[0.08] hover:text-white group-hover:opacity-100 focus:opacity-100"
                >
                  <Pencil className="h-3 w-3" />
                </button>
              )}
              {sessions.length > 1 && (
                <button
                  type="button"
                  onClick={() => onDeleteSession(session.id)}
                  aria-label={`Delete chat ${session.title}`}
                  className="rounded-md p-1 text-[#5E677A] opacity-0 transition-all hover:bg-white/[0.08] hover:text-[#FCA5A5] group-hover:opacity-100 focus:opacity-100"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              )}
            </div>
          </>
        )}
      </div>
    );
  };

  return (
    <aside
      aria-label="Conversations Rail"
      style={!embedded && widthPx ? { width: `${widthPx}px` } : undefined}
      className={
        embedded
          ? 'flex min-h-0 flex-1 flex-col bg-transparent'
          : `flex h-full shrink-0 flex-col border-r border-white/[0.06] bg-[#07090D]/88 backdrop-blur-2xl ${
              widthPx ? '' : 'w-[224px]'
            }`
      }
    >
      {/* Prominent New Chat Primary CTA */}
      <div className="px-2.5 pt-2.5">
        <button
          type="button"
          data-testid="rail-new-chat-btn"
          onClick={onCreateSession}
          className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-[#38BDF8]/25 bg-[#38BDF8]/10 px-3 py-1.5 text-xs font-medium text-[#BBE6FE] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)] transition-all hover:border-[#38BDF8]/45 hover:bg-[#38BDF8]/18 hover:text-white active:scale-[0.98] cursor-pointer"
        >
          <Plus className="h-3.5 w-3.5 text-[#38BDF8]" />
          <span>New Chat</span>
        </button>
      </div>

      {/* Pending Workspace Changes Quick Banner */}
      {modifiedFilesCount > 0 && onOpenDiffReview && (
        <div className="px-2.5 pt-2">
          <button
            type="button"
            onClick={onOpenDiffReview}
            className="flex w-full items-center justify-between gap-2 rounded-lg border border-[#FBBF24]/25 bg-[#FBBF24]/8 px-2.5 py-1.5 text-left text-[11px] font-medium text-[#FCD34D] transition-colors hover:bg-[#FBBF24]/15 hover:text-white cursor-pointer"
          >
            <span className="flex items-center gap-1.5 truncate">
              <FileDiff className="h-3.5 w-3.5 shrink-0" />
              <span className="truncate">Review Changes</span>
            </span>
            <span className="shrink-0 font-mono text-[10px] tabular-nums">{modifiedFilesCount}</span>
          </button>
        </div>
      )}

      <div className="flex min-h-0 flex-1 flex-col space-y-5 overflow-y-auto px-2.5 py-2.5">
        {/* Chats List */}
        <section className="space-y-1.5">
          <div className="flex items-center justify-between px-1.5">
            <span className="flex items-center gap-1.5 text-[11px] font-medium text-[#758096]">
              <MessageSquare className="h-3 w-3 text-[#657087]" />
              <span>Chats</span>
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
                  aria-label="Filter chats"
                  title="Filter chats"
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
                onClick={onOpenCommandPalette}
                aria-label="Search commands"
                title="Command Palette (⌘K)"
                className="flex h-5 w-5 items-center justify-center rounded-md text-[#6B7489] transition-colors hover:bg-white/[0.07] hover:text-white"
              >
                <Sparkles className="h-3 w-3" />
              </button>
            </div>
          </div>

          {showFilter && (
            <div className="relative px-0.5">
              <input
                type="text"
                value={filterQuery}
                onChange={(e) => setFilterQuery(e.target.value)}
                placeholder="Filter chats…"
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

          {pinnedSessions.length > 0 && (
            <div className="space-y-0.5 pb-1.5">
              <div className="px-1.5 text-[10px] font-medium uppercase tracking-wider text-[#5A6478]">
                Pinned
              </div>
              {pinnedSessions.map(renderSessionRow)}
            </div>
          )}

          <div className="space-y-0.5">
            {pinnedSessions.length > 0 && unpinnedSessions.length > 0 && (
              <div className="px-1.5 text-[10px] font-medium uppercase tracking-wider text-[#5A6478]">
                Recent
              </div>
            )}
            {unpinnedSessions.map(renderSessionRow)}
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
    </aside>
  );
}
