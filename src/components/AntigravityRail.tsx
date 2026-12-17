import { useMemo, useState } from 'react';
import {
  MessageSquare,
  Pencil,
  Pin,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { AgentArtifact } from '../engine/agentToolHarness';
import { HopfPulseGlyph } from './StudioGraphics';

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
  artifacts?: readonly AgentArtifact[];
  activeArtifactId?: string | null;
  onOpenArtifact?: (artifact: AgentArtifact) => void;
  onOpenCommandPalette?: () => void;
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
  onDeleteSession,
  onRenameSession,
  onTogglePinSession,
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
        className={`group relative rounded-lg px-2.5 py-2 text-xs transition-colors ${
          active
            ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
            : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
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
              className="min-w-0 flex-1 rounded-md border border-[var(--studio-accent-border)] bg-[var(--studio-bg-recessed)] px-2 py-0.5 text-[12px] text-[var(--studio-text-primary)] focus:outline-none"
            />
          </form>
        ) : (
          <>
            <button
              type="button"
              onClick={() => onSelectSession(session.id)}
              className="flex w-full min-w-0 items-start gap-2 text-left transition-[padding] group-hover:pr-14 group-focus-within:pr-14 cursor-pointer"
            >
              <span className="mt-0.5 shrink-0">
                {isRunning ? (
                  <HopfPulseGlyph size={14} />
                ) : isUnread ? (
                  <span
                    aria-label="Completed chat"
                    className="mt-1 block h-2 w-2 rounded-full bg-[var(--studio-success)]"
                  />
                ) : (
                  <MessageSquare
                    strokeWidth={1.6}
                    className={`h-3.5 w-3.5 ${
                      active ? 'text-[var(--studio-accent)]' : 'text-[var(--studio-text-muted)]'
                    }`}
                  />
                )}
              </span>
              <div className="min-w-0 flex-1">
                <div
                  className="truncate text-[12.5px] font-medium leading-snug text-[var(--studio-text-primary)]"
                  title={session.title}
                >
                  {session.title}
                </div>
                <div className="mt-0.5 flex items-center gap-1.5 whitespace-nowrap text-[11px] tabular-nums text-[var(--studio-text-muted)]">
                  <span>{session.messageCount} turns</span>
                  <span>·</span>
                  <span>{session.updatedAt}</span>
                  {Boolean(session.editedFilesCount) && (
                    <span className="text-[var(--studio-warning)]">· {session.editedFilesCount}f</span>
                  )}
                </div>
              </div>
            </button>

            <div className="pointer-events-none absolute top-1/2 right-1.5 flex -translate-y-1/2 items-center gap-0.5 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-elevated)] px-1 py-0.5 opacity-0 shadow-sm transition-opacity group-hover:pointer-events-auto group-hover:opacity-100 focus-within:pointer-events-auto focus-within:opacity-100">
              {onTogglePinSession && (
                <button
                  type="button"
                  onClick={() => onTogglePinSession(session.id)}
                  aria-label={session.pinned ? `Unpin ${session.title}` : `Pin ${session.title}`}
                  title={session.pinned ? 'Unpin chat' : 'Pin chat'}
                  className={`rounded p-1 transition-colors cursor-pointer ${
                    session.pinned
                      ? 'text-[var(--studio-accent)]'
                      : 'text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  <Pin strokeWidth={1.65} className="h-3 w-3" />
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
                  className="rounded p-1 text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                >
                  <Pencil strokeWidth={1.65} className="h-3 w-3" />
                </button>
              )}
              {sessions.length > 1 && (
                <button
                  type="button"
                  onClick={() => onDeleteSession(session.id)}
                  aria-label={`Delete chat ${session.title}`}
                  title="Delete chat"
                  className="rounded p-1 text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-danger-soft)] hover:text-[var(--studio-danger)] cursor-pointer"
                >
                  <Trash2 strokeWidth={1.65} className="h-3 w-3" />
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
          : `studio-glass-pane flex h-full shrink-0 flex-col border-r border-[var(--studio-border-hairline)] ${
              widthPx ? '' : 'w-[228px]'
            }`
      }
    >
      <div className="flex min-h-0 flex-1 flex-col overflow-y-auto px-2 py-2">
        <section className="space-y-1.5">
          {(!embedded || sessions.length > 2) && (
            <div className="flex items-center justify-between px-1.5">
              {!embedded ? (
                <span className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--studio-text-muted)]">
                  <span>Threads</span>
                  {unreadOrRunningCount > 0 && (
                    <span className="tabular-nums text-[var(--studio-accent)]">
                      · {unreadOrRunningCount}
                    </span>
                  )}
                </span>
              ) : (
                <span className="text-[11px] text-[var(--studio-text-muted)]">
                  {sessions.length} conversations
                  {unreadOrRunningCount > 0 ? ` · ${unreadOrRunningCount} active` : ''}
                </span>
              )}
              {sessions.length > 2 && (
                <button
                  type="button"
                  onClick={() => {
                    setShowFilter((v) => !v);
                    if (showFilter) setFilterQuery('');
                  }}
                  aria-label="Filter threads"
                  title="Filter threads"
                  className={`flex h-5 w-5 items-center justify-center rounded-md transition-colors cursor-pointer ${
                    showFilter || filterQuery
                      ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                      : 'text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  <Search strokeWidth={1.65} className="h-3 w-3" />
                </button>
              )}
            </div>
          )}

          {showFilter && (
            <div className="relative px-0.5">
              <input
                type="text"
                value={filterQuery}
                onChange={(e) => setFilterQuery(e.target.value)}
                placeholder="Filter threads…"
                className="w-full rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] py-1 pr-6 pl-2 text-[12px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
              {filterQuery && (
                <button
                  type="button"
                  onClick={() => setFilterQuery('')}
                  aria-label="Clear filter"
                  className="absolute top-1/2 right-2 -translate-y-1/2 text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          )}

          {pinnedSessions.length > 0 && (
            <div className="space-y-0.5 pb-1.5">
              <div className="px-1.5 text-[10px] font-medium uppercase tracking-wider text-[var(--studio-text-muted)]">
                Pinned
              </div>
              {pinnedSessions.map(renderSessionRow)}
            </div>
          )}

          <div className="space-y-0.5">
            {pinnedSessions.length > 0 && unpinnedSessions.length > 0 && (
              <div className="px-1.5 text-[10px] font-medium uppercase tracking-wider text-[var(--studio-text-muted)]">
                Recent
              </div>
            )}
            {unpinnedSessions.map(renderSessionRow)}
          </div>
        </section>
      </div>
    </aside>
  );
}
