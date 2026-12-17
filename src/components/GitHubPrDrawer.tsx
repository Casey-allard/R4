import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock3,
  ExternalLink,
  FileCode2,
  GitBranch,
  GitCommitHorizontal,
  GitMerge,
  GitPullRequest,
  Github,
  Loader2,
  MessageSquarePlus,
  Plus,
  RefreshCw,
  Sparkles,
  X,
} from 'lucide-react';
import { WorkspaceFile } from '../engine/d11Runtime';
import { computeSideBySideDiff } from '../engine/chatRuntimeLogic';
import {
  commentOnGitHubIssueOrPr,
  getGitHubCommitChecks,
  listGitHubBranches,
  listGitHubPullRequestsDetailed,
  loadStoredGitHubToken,
  type GitHubBranchSummary,
  type GitHubCommitChecksSummary,
  type GitHubPullRequestSummary,
} from '../engine/githubBrowserClient';
import { GitHubConnectionState } from './GitHubSettingsPanel';

export interface ActiveGitHubPrState {
  readonly number: number;
  readonly title: string;
  readonly state: 'open' | 'merged' | 'closed' | 'draft';
  readonly htmlUrl?: string;
  readonly head: string;
  readonly base: string;
  readonly sha?: string;
}

interface GitHubPrDrawerProps {
  open: boolean;
  initialMode?: 'create' | 'review';
  onClose: () => void;
  connection: GitHubConnectionState;
  activePr: ActiveGitHubPrState | null;
  onActivePrChange: (next: ActiveGitHubPrState | null) => void;
  modifiedPaths: readonly string[];
  files: readonly WorkspaceFile[];
  fileSnapshots: Record<string, string[]>;
  latestSummaryHint?: string;
  onOpenGitHubSettings: () => void;
  onOpenDiffInEditor?: (path: string) => void;
  onPushRepo: (
    message: string,
    branch?: string,
    selectedPaths?: readonly string[]
  ) => Promise<{ ok: boolean; message: string; commitUrl?: string; branch?: string }>;
  onCreateBranch: (
    branch: string,
    fromBranch?: string
  ) => Promise<{ ok: boolean; message: string; branch?: string }>;
  onPullRepo: (repo: string, branch?: string) => Promise<{ ok: boolean; message: string }>;
  onCreatePullRequest: (opts: {
    title: string;
    body: string;
    head: string;
    base?: string;
    draft?: boolean;
  }) => Promise<{
    ok: boolean;
    message: string;
    htmlUrl?: string;
    prNumber?: number;
    title?: string;
    head?: string;
    base?: string;
  }>;
  onMergePullRequest: (opts: {
    pullNumber: number;
    mergeMethod?: 'squash' | 'merge' | 'rebase';
    commitTitle?: string;
  }) => Promise<{ ok: boolean; message: string; sha?: string }>;
}

export function GitHubPrDrawer({
  open,
  initialMode = 'create',
  onClose,
  connection,
  activePr,
  onActivePrChange,
  modifiedPaths,
  files,
  fileSnapshots,
  latestSummaryHint = '',
  onOpenGitHubSettings,
  onOpenDiffInEditor,
  onPushRepo,
  onCreateBranch,
  onPullRepo,
  onCreatePullRequest,
  onMergePullRequest,
}: GitHubPrDrawerProps) {
  const [mode, setMode] = useState<'create' | 'review'>(initialMode);
  const [branches, setBranches] = useState<GitHubBranchSummary[]>([]);
  const [prs, setPrs] = useState<GitHubPullRequestSummary[]>([]);
  const [loadingMeta, setLoadingMeta] = useState(false);
  const [showNewBranch, setShowNewBranch] = useState(false);
  const [newBranchName, setNewBranchName] = useState('');
  const [commitMessage, setCommitMessage] = useState('');
  const [prTitle, setPrTitle] = useState('');
  const [prBody, setPrBody] = useState('');
  const [baseBranch, setBaseBranch] = useState('main');
  const [isDraft, setIsDraft] = useState(false);
  const [mergeMethod, setMergeMethod] = useState<'squash' | 'merge' | 'rebase'>('squash');
  const [commentText, setCommentText] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [feedback, setFeedback] = useState<{ ok: boolean; text: string } | null>(null);
  const [selectedPrNumber, setSelectedPrNumber] = useState<number | null>(null);
  const [selectedPaths, setSelectedPaths] = useState<string[]>([]);
  const [commitChecks, setCommitChecks] = useState<GitHubCommitChecksSummary | null>(null);
  const [loadingChecks, setLoadingChecks] = useState(false);
  const [checksExpanded, setChecksExpanded] = useState(false);
  const lastDraftKeyRef = useRef<string>('');
  const dirtyDraftRef = useRef<{ commit: boolean; title: boolean; body: boolean }>({
    commit: false,
    title: false,
    body: false,
  });

  const repoFull = connection.activeRepo?.repo || '';
  const currentBranch = connection.activeRepo?.branch || 'main';
  const hasToken = Boolean(loadStoredGitHubToken());
  const changeSetKey = `${repoFull}|${currentBranch}|${modifiedPaths.join(',')}`;

  const diffStats = useMemo(() => {
    return modifiedPaths.map((p) => {
      const f = files.find((item) => item.path === p);
      const before = fileSnapshots[p]?.at(-1) ?? '';
      const after = f?.content ?? '';
      const d = computeSideBySideDiff(before, after);
      return { path: p, added: d.addedCount, removed: d.removedCount };
    });
  }, [modifiedPaths, files, fileSnapshots]);

  const stagedPathSet = useMemo(() => new Set(selectedPaths), [selectedPaths]);
  const stagedDiffStats = useMemo(
    () => diffStats.filter((d) => stagedPathSet.has(d.path)),
    [diffStats, stagedPathSet]
  );

  const selectedPrSummary: GitHubPullRequestSummary | null = useMemo(() => {
    return (
      prs.find((p) => p.number === selectedPrNumber) ??
      (activePr
        ? {
            number: activePr.number,
            title: activePr.title,
            state: activePr.state === 'merged' || activePr.state === 'closed' ? 'closed' : 'open',
            merged: activePr.state === 'merged',
            mergedAt: null,
            htmlUrl: activePr.htmlUrl || '',
            author: connection.user?.login || 'you',
            head: activePr.head,
            headSha: activePr.sha,
            base: activePr.base,
            draft: activePr.state === 'draft',
            createdAt: '',
            updatedAt: '',
          }
        : prs[0] ?? null)
    );
  }, [activePr, connection.user?.login, prs, selectedPrNumber]);

  const buildPrDraftFromDiffs = useCallback(
    (statsToSummarize: typeof diffStats) => {
      const activeStats = statsToSummarize.length > 0 ? statsToSummarize : diffStats;
      const totalAdd = activeStats.reduce((s, d) => s + d.added, 0);
      const totalDel = activeStats.reduce((s, d) => s + d.removed, 0);
      const highlights: string[] = [];
      for (const item of activeStats.slice(0, 6)) {
        const after = files.find((f) => f.path === item.path)?.content ?? '';
        const before = fileSnapshots[item.path]?.at(-1) ?? '';
        const diff = computeSideBySideDiff(before, after);
        const symbolLine = diff.rows
          .filter((r) => r.type !== 'context')
          .map((r) => r.newText || r.oldText)
          .find((line) => /\b(?:function|const|class|interface|export|def|fn)\s+[A-Za-z0-9_]+/.test(line));
        const cleanSymbol = symbolLine ? ` — \`${symbolLine.trim().slice(0, 64)}\`` : '';
        highlights.push(`- \`${item.path}\` (+${item.added} / −${item.removed})${cleanSymbol}`);
      }
      const fileLines =
        highlights.length > 0 ? highlights.join('\n') : '- Workspace synced from UOR-R4 Studio';
      const summaryLead = latestSummaryHint
        ? latestSummaryHint.slice(0, 240)
        : activeStats.length > 0
          ? `Updated ${activeStats.length} file${activeStats.length === 1 ? '' : 's'} (+${totalAdd} / −${totalDel}).`
          : `Synced branch \`${currentBranch}\` from UOR-R4 Studio.`;
      return {
        title:
          activeStats.length > 0
            ? `Update ${activeStats[0].path.split('/').pop()}${activeStats.length > 1 ? ` and ${activeStats.length - 1} file(s)` : ''}`
            : `Studio update from ${currentBranch}`,
        body: `### Summary\n${summaryLead}\n\n### Changed Files\n${fileLines}`,
      };
    },
    [currentBranch, diffStats, fileSnapshots, files, latestSummaryHint]
  );

  useEffect(() => {
    setSelectedPaths([...modifiedPaths]);
  }, [changeSetKey]);

  const checkRef = selectedPrSummary?.headSha || selectedPrSummary?.head || '';
  useEffect(() => {
    if (!open || !repoFull || !checkRef || mode !== 'review') {
      setCommitChecks(null);
      return;
    }
    let cancelled = false;
    setLoadingChecks(true);
    setChecksExpanded(false);
    const token = loadStoredGitHubToken();
    getGitHubCommitChecks({ repo: repoFull, ref: checkRef, token })
      .then((res) => {
        if (!cancelled) setCommitChecks(res);
      })
      .catch(() => {
        if (!cancelled) setCommitChecks(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingChecks(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, repoFull, checkRef, mode]);

  const refreshGitHubMeta = useCallback(async () => {
    if (!repoFull) return;
    const token = loadStoredGitHubToken();
    setLoadingMeta(true);
    try {
      const [branchList, prList] = await Promise.all([
        listGitHubBranches(repoFull, token).catch(() => []),
        listGitHubPullRequestsDetailed({ repo: repoFull, state: 'all', perPage: 15, token }).catch(
          () => []
        ),
      ]);
      setBranches(branchList);
      setPrs(prList);
      const matchingOpen = prList.find(
        (p) => p.state === 'open' && (!currentBranch || p.head === currentBranch)
      );
      if (matchingOpen) {
        onActivePrChange({
          number: matchingOpen.number,
          title: matchingOpen.title,
          state: matchingOpen.draft ? 'draft' : 'open',
          htmlUrl: matchingOpen.htmlUrl,
          head: matchingOpen.head,
          base: matchingOpen.base,
        });
        setSelectedPrNumber(matchingOpen.number);
      }
    } finally {
      setLoadingMeta(false);
    }
  }, [repoFull, currentBranch, onActivePrChange]);

  useEffect(() => {
    if (!open) return;
    setMode(initialMode);
    setFeedback(null);

    const changeSetChanged = lastDraftKeyRef.current !== changeSetKey;
    if (changeSetChanged) {
      lastDraftKeyRef.current = changeSetKey;
      dirtyDraftRef.current = { commit: false, title: false, body: false };
    }

    if (changeSetChanged || !commitMessage.trim()) {
      if (!dirtyDraftRef.current.commit) {
        if (modifiedPaths.length > 0) {
          const shortList = modifiedPaths.slice(0, 3).map((p) => p.split('/').pop()).join(', ');
          setCommitMessage(
            `feat(studio): update ${shortList}${modifiedPaths.length > 3 ? ` (+${modifiedPaths.length - 3})` : ''}`
          );
        } else {
          setCommitMessage('');
        }
      }
    }
    const generatedDraft = buildPrDraftFromDiffs(stagedDiffStats);
    if ((changeSetChanged && !dirtyDraftRef.current.title) || !prTitle.trim()) {
      setPrTitle(generatedDraft.title);
    }
    if ((changeSetChanged && !dirtyDraftRef.current.body) || !prBody.trim()) {
      setPrBody(generatedDraft.body);
    }
    void refreshGitHubMeta();
  }, [open, initialMode, changeSetKey]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const isSelectedMerged = selectedPrSummary
    ? selectedPrSummary.merged ||
      Boolean(activePr && activePr.number === selectedPrSummary.number && activePr.state === 'merged')
    : false;
  const isSelectedClosedUnmerged = Boolean(
    selectedPrSummary && !isSelectedMerged && selectedPrSummary.state !== 'open'
  );

  const handleBranchPullChange = async (nextBr: string) => {
    if (!repoFull || !nextBr) return;
    setSubmitting(true);
    setFeedback(null);
    try {
      const res = await onPullRepo(repoFull, nextBr);
      setFeedback({ ok: res.ok, text: res.message });
      if (res.ok) {
        onActivePrChange(null);
        await refreshGitHubMeta();
      }
    } catch (err) {
      setFeedback({
        ok: false,
        text: err instanceof Error ? err.message : `Failed to pull ${nextBr}.`,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleCreateBranchSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const clean = newBranchName.trim();
    if (!clean) return;
    setSubmitting(true);
    setFeedback(null);
    const res = await onCreateBranch(clean, currentBranch);
    setSubmitting(false);
    setFeedback({ ok: res.ok, text: res.message });
    if (res.ok) {
      setShowNewBranch(false);
      setNewBranchName('');
      onActivePrChange(null);
      await refreshGitHubMeta();
    }
  };

  const handleCommitPushOpenPr = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!repoFull) return;
    if (modifiedPaths.length > 0 && selectedPaths.length === 0) {
      setFeedback({ ok: false, text: 'Select at least one modified file to stage and commit.' });
      return;
    }

    setSubmitting(true);
    setFeedback(null);

    let headBranch = currentBranch;
    if (headBranch === baseBranch && modifiedPaths.length > 0) {
      const autoBranch = `studio/${Date.now().toString(36).slice(-5)}`;
      const brRes = await onCreateBranch(autoBranch, baseBranch);
      if (!brRes.ok) {
        setSubmitting(false);
        setFeedback({ ok: false, text: brRes.message });
        return;
      }
      headBranch = brRes.branch || autoBranch;
    }

    const pushRes = await onPushRepo(
      commitMessage.trim() || `chore: sync changes from UOR-R4 Studio`,
      headBranch,
      selectedPaths.length > 0 ? selectedPaths : undefined
    );
    if (!pushRes.ok) {
      setSubmitting(false);
      setFeedback({ ok: false, text: pushRes.message });
      return;
    }

    const prRes = await onCreatePullRequest({
      title: prTitle.trim() || commitMessage.trim() || `Studio PR (${headBranch})`,
      body: prBody.trim(),
      head: headBranch,
      base: baseBranch.trim() || 'main',
      draft: isDraft,
    });
    setSubmitting(false);
    setFeedback({ ok: prRes.ok, text: prRes.message });

    if (prRes.ok && prRes.prNumber) {
      const nextPr: ActiveGitHubPrState = {
        number: prRes.prNumber,
        title: prRes.title || prTitle.trim(),
        state: isDraft ? 'draft' : 'open',
        htmlUrl: prRes.htmlUrl,
        head: prRes.head || headBranch,
        base: prRes.base || baseBranch.trim() || 'main',
      };
      onActivePrChange(nextPr);
      setSelectedPrNumber(prRes.prNumber);
      setMode('review');
      await refreshGitHubMeta();
    }
  };

  const handleMergeSelectedPr = async () => {
    if (!selectedPrSummary) return;
    setSubmitting(true);
    setFeedback(null);
    const res = await onMergePullRequest({
      pullNumber: selectedPrSummary.number,
      mergeMethod,
      commitTitle: `${selectedPrSummary.title} (#${selectedPrSummary.number})`,
    });
    setSubmitting(false);
    setFeedback({ ok: res.ok, text: res.message });
    if (res.ok) {
      onActivePrChange({
        number: selectedPrSummary.number,
        title: selectedPrSummary.title,
        state: 'merged',
        htmlUrl: selectedPrSummary.htmlUrl,
        head: selectedPrSummary.head,
        base: selectedPrSummary.base,
        sha: res.sha,
      });
      await refreshGitHubMeta();
    }
  };

  const handlePostComment = async (e: React.FormEvent) => {
    e.preventDefault();
    const token = loadStoredGitHubToken();
    if (!token || !repoFull || !selectedPrSummary || !commentText.trim()) return;
    setSubmitting(true);
    try {
      await commentOnGitHubIssueOrPr({
        repo: repoFull,
        issueNumber: selectedPrSummary.number,
        body: commentText.trim(),
        token,
      });
      setCommentText('');
      setFeedback({ ok: true, text: `Posted comment on PR #${selectedPrSummary.number}.` });
    } catch (err) {
      setFeedback({
        ok: false,
        text: err instanceof Error ? err.message : 'Failed to post PR comment.',
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="GitHub Pull Request Workflow"
      data-testid="github-pr-drawer"
      className="studio-fade-in fixed inset-0 z-50 flex justify-end bg-[var(--studio-scrim)] backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="studio-drawer-in studio-glass-modal flex h-full w-full max-w-xl flex-col border-l border-[var(--studio-border)] text-[var(--studio-text-primary)]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Drawer Header */}
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-[var(--studio-border-hairline)] px-5 py-3.5">
          <div className="flex min-w-0 items-center gap-2.5">
            {activePr?.state === 'merged' ? (
              <span className="studio-pr-merged flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border">
                <GitMerge className="h-4 w-4" />
              </span>
            ) : activePr?.state === 'open' ? (
              <span className="studio-pr-open flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border">
                <GitPullRequest className="h-4 w-4" />
              </span>
            ) : (
              <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] text-[var(--studio-accent-text)]">
                <Github className="h-4 w-4" />
              </span>
            )}
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 className="truncate text-sm font-semibold tracking-tight text-[var(--studio-text-primary)]">
                  {repoFull || 'GitHub Pull Requests'}
                </h2>
                {activePr && (
                  <span
                    data-testid="pr-drawer-status-badge"
                    className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10.5px] font-medium ${
                      activePr.state === 'merged'
                        ? 'studio-pr-merged'
                        : activePr.state === 'open'
                          ? 'studio-pr-open'
                          : 'border-[var(--studio-border)] bg-[var(--studio-bg-card)] text-[var(--studio-text-muted)]'
                    }`}
                  >
                    {activePr.state === 'merged' ? (
                      <GitMerge className="h-3 w-3" />
                    ) : (
                      <GitPullRequest className="h-3 w-3" />
                    )}
                    <span>
                      #{activePr.number}{' '}
                      {activePr.state === 'merged'
                        ? 'Merged'
                        : activePr.state === 'closed'
                          ? 'Closed'
                          : activePr.state === 'draft'
                            ? 'Draft'
                            : 'Open'}
                    </span>
                  </span>
                )}
              </div>
              <p className="mt-0.5 truncate text-[11px] text-[var(--studio-text-muted)]">
                Branch <span className="font-mono text-[var(--studio-text-primary)]">{currentBranch}</span>
                {modifiedPaths.length > 0
                  ? ` · ${modifiedPaths.length} modified file(s)`
                  : ' · Clean working tree'}
              </p>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            {repoFull && (
              <button
                type="button"
                onClick={() => void refreshGitHubMeta()}
                disabled={loadingMeta}
                title="Refresh branches & pull requests"
                className="cursor-pointer rounded-lg p-1.5 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loadingMeta ? 'animate-spin' : ''}`} />
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close GitHub PR drawer"
              className="cursor-pointer rounded-lg p-1.5 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Disconnected Empty State */}
        {!repoFull || !hasToken ? (
          <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
            <div className="studio-glass-card max-w-sm space-y-3 rounded-2xl border border-[var(--studio-border)] p-6">
              <Github className="mx-auto h-7 w-7 text-[var(--studio-accent-text)]" />
              <h3 className="text-sm font-semibold text-[var(--studio-text-primary)]">
                {!hasToken ? 'Connect GitHub Account' : 'Pull a Repository First'}
              </h3>
              <p className="text-xs leading-relaxed text-[var(--studio-text-secondary)]">
                Sign in with your GitHub OAuth or Personal Access Token and pull a repo to create
                branches, submit Pull Requests, and{' '}
                <span className="font-medium text-[var(--studio-text-primary)]">
                  merge them straight into your repository
                </span>{' '}
                from Studio.
              </p>
              <button
                type="button"
                data-testid="pr-drawer-connect-github-btn"
                onClick={() => {
                  onClose();
                  onOpenGitHubSettings();
                }}
                className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-4 py-2 text-xs font-medium text-[var(--studio-accent-text)] transition-all hover:brightness-110"
              >
                <Github className="h-3.5 w-3.5" />
                <span>Open GitHub Connection Settings</span>
              </button>
            </div>
          </div>
        ) : (
          <>
            {/* Branch Switcher + Mode Tabs */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-5 py-2.5">
              <div className="flex items-center gap-1.5">
                <GitBranch className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                <select
                  aria-label="Active GitHub branch"
                  disabled={submitting}
                  value={currentBranch}
                  onChange={(e) => {
                    const nextBr = e.target.value;
                    if (nextBr) void handleBranchPullChange(nextBr);
                  }}
                  className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2 py-1 font-mono text-[11px] text-[var(--studio-text-primary)] focus:border-[var(--studio-accent-border)] focus:outline-none disabled:opacity-50"
                >
                  {branches.length === 0 ? (
                    <option value={currentBranch}>{currentBranch}</option>
                  ) : (
                    branches.map((b) => (
                      <option key={b.name} value={b.name}>
                        {b.name}
                      </option>
                    ))
                  )}
                </select>
                <button
                  type="button"
                  onClick={() => setShowNewBranch((v) => !v)}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-1 text-[11px] text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                >
                  <Plus className="h-3 w-3" />
                  <span>New Branch</span>
                </button>
              </div>

              <div className="inline-flex rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-0.5 text-[11.5px] font-medium">
                <button
                  type="button"
                  data-testid="pr-mode-create-tab"
                  onClick={() => setMode('create')}
                  className={`cursor-pointer rounded-md px-2.5 py-1 transition-colors ${
                    mode === 'create'
                      ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                      : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  Open PR
                </button>
                <button
                  type="button"
                  data-testid="pr-mode-review-tab"
                  onClick={() => setMode('review')}
                  className={`flex cursor-pointer items-center gap-1.5 rounded-md px-2.5 py-1 transition-colors ${
                    mode === 'review'
                      ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                      : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                  }`}
                >
                  <span>Review &amp; Merge</span>
                  {prs.filter((p) => p.state === 'open').length > 0 && (
                    <span className="font-mono text-[10px] text-[var(--studio-success-text)]">
                      {prs.filter((p) => p.state === 'open').length}
                    </span>
                  )}
                </button>
              </div>
            </div>

            {/* Inline New Branch Form */}
            {showNewBranch && (
              <form
                onSubmit={(e) => void handleCreateBranchSubmit(e)}
                className="flex items-center gap-2 border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-5 py-2.5"
              >
                <input
                  type="text"
                  value={newBranchName}
                  onChange={(e) => setNewBranchName(e.target.value)}
                  placeholder={`feat/new-branch (from ${currentBranch})`}
                  className="min-w-0 flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 font-mono text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={submitting || !newBranchName.trim()}
                  className="cursor-pointer rounded-lg bg-[var(--studio-accent)] px-3 py-1.5 text-xs font-medium text-[var(--studio-text-on-accent)] hover:brightness-110 disabled:opacity-40"
                >
                  Create
                </button>
              </form>
            )}

            {/* Status Banner */}
            {feedback && (
              <div
                className={`mx-5 mt-4 flex items-center gap-2 rounded-xl border px-3 py-2 text-xs ${
                  feedback.ok
                    ? activePr?.state === 'merged'
                      ? 'studio-pr-merged'
                      : 'studio-pr-open'
                    : 'border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] text-[var(--studio-danger-text)]'
                }`}
              >
                {feedback.ok ? (
                  activePr?.state === 'merged' ? (
                    <GitMerge className="h-3.5 w-3.5 shrink-0" />
                  ) : (
                    <Check className="h-3.5 w-3.5 shrink-0" />
                  )
                ) : (
                  <X className="h-3.5 w-3.5 shrink-0" />
                )}
                <span className="min-w-0 flex-1">{feedback.text}</span>
              </div>
            )}

            <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-5">
              {mode === 'create' ? (
                <form onSubmit={(e) => void handleCommitPushOpenPr(e)} className="space-y-4">
                  {/* Diff Summary & Staged File Checkboxes */}
                  <div className="studio-glass-card space-y-2 rounded-2xl border border-[var(--studio-border)] p-3.5">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="flex items-center gap-1.5 font-medium text-[var(--studio-text-primary)]">
                        <GitCommitHorizontal className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                        <span>
                          Workspace Changes ({selectedPaths.length}/{diffStats.length} staged)
                        </span>
                      </span>
                      <div className="flex items-center gap-2">
                        {diffStats.length > 0 && (
                          <button
                            type="button"
                            onClick={() =>
                              setSelectedPaths(
                                selectedPaths.length === diffStats.length
                                  ? []
                                  : diffStats.map((d) => d.path)
                              )
                            }
                            className="cursor-pointer font-mono text-[10.5px] text-[var(--studio-accent-text)] hover:underline"
                          >
                            {selectedPaths.length === diffStats.length ? 'Clear' : 'Select all'}
                          </button>
                        )}
                        <span className="font-mono text-[10.5px] text-[var(--studio-text-muted)]">
                          {currentBranch} → {baseBranch}
                        </span>
                      </div>
                    </div>
                    {diffStats.length === 0 ? (
                      <p className="text-[11.5px] text-[var(--studio-text-muted)]">
                        No local edits pending push. Editing files or applying an agent patch adds them here.
                      </p>
                    ) : (
                      <div className="max-h-36 space-y-1 overflow-y-auto">
                        {diffStats.map((item) => {
                          const checked = stagedPathSet.has(item.path);
                          return (
                            <div
                              key={item.path}
                              className="flex items-center justify-between gap-2 rounded-lg bg-[var(--studio-bg-recessed)] px-2.5 py-1 text-[11px]"
                            >
                              <div className="flex min-w-0 flex-1 items-center gap-2">
                                <input
                                  type="checkbox"
                                  checked={checked}
                                  onChange={(e) =>
                                    setSelectedPaths((prev) =>
                                      e.target.checked
                                        ? [...new Set([...prev, item.path])]
                                        : prev.filter((p) => p !== item.path)
                                    )
                                  }
                                  aria-label={`Stage ${item.path}`}
                                  className="h-3.5 w-3.5 shrink-0 cursor-pointer accent-[var(--studio-accent)]"
                                />
                                <button
                                  type="button"
                                  onClick={() => onOpenDiffInEditor?.(item.path)}
                                  className="flex min-w-0 flex-1 cursor-pointer items-center gap-1.5 truncate font-mono text-[var(--studio-text-primary)] hover:text-[var(--studio-accent-text)]"
                                >
                                  <FileCode2 className="h-3 w-3 shrink-0 text-[var(--studio-accent-text)]" />
                                  <span className="truncate">{item.path}</span>
                                </button>
                              </div>
                              <span className="shrink-0 font-mono text-[10.5px] tabular-nums">
                                <span className="text-[var(--studio-success-text)]">+{item.added}</span>{' '}
                                <span className="text-[var(--studio-danger-text)]">−{item.removed}</span>
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  {/* Commit + PR Details */}
                  <div className="space-y-3">
                    <div>
                      <label className="mb-1 block text-[11px] font-medium text-[var(--studio-text-secondary)]">
                        Commit Message
                      </label>
                      <input
                        type="text"
                        value={commitMessage}
                        onChange={(e) => {
                          dirtyDraftRef.current.commit = true;
                          setCommitMessage(e.target.value);
                        }}
                        placeholder="feat(studio): summarize changes"
                        className="w-full rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-2 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                      />
                    </div>
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                      <div className="sm:col-span-2">
                        <label className="mb-1 block text-[11px] font-medium text-[var(--studio-text-secondary)]">
                          Pull Request Title
                        </label>
                        <input
                          type="text"
                          data-testid="github-pr-title-input"
                          value={prTitle}
                          onChange={(e) => {
                            dirtyDraftRef.current.title = true;
                            setPrTitle(e.target.value);
                          }}
                          placeholder="Descriptive PR title"
                          className="w-full rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-2 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                        />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-medium text-[var(--studio-text-secondary)]">
                          Base Branch
                        </label>
                        <input
                          type="text"
                          value={baseBranch}
                          onChange={(e) => setBaseBranch(e.target.value)}
                          className="w-full rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-2 font-mono text-xs text-[var(--studio-text-primary)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                        />
                      </div>
                    </div>
                    <div>
                      <div className="mb-1 flex items-center justify-between gap-2">
                        <label className="block text-[11px] font-medium text-[var(--studio-text-secondary)]">
                          Description (Markdown)
                        </label>
                        <button
                          type="button"
                          onClick={() => {
                            const regenerated = buildPrDraftFromDiffs(stagedDiffStats);
                            dirtyDraftRef.current.body = false;
                            setPrBody(regenerated.body);
                            if (!prTitle.trim() || !dirtyDraftRef.current.title) {
                              setPrTitle(regenerated.title);
                            }
                          }}
                          className="inline-flex cursor-pointer items-center gap-1 rounded-md px-1.5 py-0.5 text-[10.5px] text-[var(--studio-accent-text)] transition-colors hover:bg-[var(--studio-accent-soft)]"
                        >
                          <Sparkles className="h-3 w-3" />
                          <span>Regenerate from diff</span>
                        </button>
                      </div>
                      <textarea
                        rows={4}
                        value={prBody}
                        onChange={(e) => {
                          dirtyDraftRef.current.body = true;
                          setPrBody(e.target.value);
                        }}
                        className="w-full resize-y rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-2 text-xs leading-relaxed text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                      />
                    </div>
                    <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-[var(--studio-text-secondary)]">
                      <input
                        type="checkbox"
                        checked={isDraft}
                        onChange={(e) => setIsDraft(e.target.checked)}
                        className="rounded border-[var(--studio-border)] bg-transparent accent-[var(--studio-accent)]"
                      />
                      <span>Create as Draft Pull Request</span>
                    </label>
                  </div>

                  <button
                    type="submit"
                    data-testid="github-pr-create-btn"
                    disabled={submitting}
                    className="flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl border border-[var(--studio-success-border)] bg-[var(--studio-success)] px-4 py-2.5 text-xs font-semibold text-[var(--studio-text-on-accent)] transition-all hover:brightness-110 disabled:opacity-50"
                  >
                    {submitting ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <GitPullRequest className="h-3.5 w-3.5" />
                    )}
                    <span>Commit, Push &amp; Open Pull Request</span>
                  </button>
                </form>
              ) : (
                <div className="space-y-4">
                  {/* Pull Request Selector List */}
                  {prs.length > 0 && (
                    <div className="space-y-1.5">
                      <div className="text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--studio-text-muted)]">
                        Repository Pull Requests
                      </div>
                      <div className="max-h-36 space-y-1 overflow-y-auto">
                        {prs.map((pr) => {
                          const isSelected = selectedPrSummary?.number === pr.number;
                          const prMerged =
                            pr.merged ||
                            Boolean(isSelected && activePr?.state === 'merged');
                          const prClosedUnmerged = !prMerged && pr.state !== 'open';
                          return (
                            <button
                              key={pr.number}
                              type="button"
                              onClick={() => setSelectedPrNumber(pr.number)}
                              className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left text-xs transition-all ${
                                isSelected
                                  ? 'border-[var(--studio-accent-border)] bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                                  : 'border-[var(--studio-border)] bg-[var(--studio-bg-card)] text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]'
                              }`}
                            >
                              <span className="flex min-w-0 items-center gap-2 truncate">
                                {prMerged ? (
                                  <GitMerge className="h-3.5 w-3.5 shrink-0 text-[var(--studio-merged)]" />
                                ) : prClosedUnmerged ? (
                                  <GitPullRequest className="h-3.5 w-3.5 shrink-0 text-[var(--studio-text-muted)]" />
                                ) : (
                                  <GitPullRequest className="h-3.5 w-3.5 shrink-0 text-[var(--studio-success)]" />
                                )}
                                <span className="font-mono text-[11px] text-[var(--studio-text-muted)]">
                                  #{pr.number}
                                </span>
                                <span className="truncate font-medium">{pr.title}</span>
                              </span>
                              <span
                                className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                                  prMerged
                                    ? 'studio-pr-merged'
                                    : prClosedUnmerged
                                      ? 'border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] text-[var(--studio-text-muted)]'
                                      : pr.draft
                                        ? 'border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] text-[var(--studio-text-secondary)]'
                                        : 'studio-pr-open'
                                }`}
                              >
                                {prMerged
                                  ? 'Merged'
                                  : prClosedUnmerged
                                    ? 'Closed'
                                    : pr.draft
                                      ? 'Draft'
                                      : 'Open'}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Selected PR Details + 1-Click Merge */}
                  {selectedPrSummary ? (
                    <div
                      className={`studio-glass-card space-y-4 rounded-2xl border p-4 transition-all ${
                        isSelectedMerged
                          ? 'border-[var(--studio-merged-border)]'
                          : 'border-[var(--studio-border)]'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0 space-y-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span
                              data-testid="selected-pr-pill"
                              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${
                                isSelectedMerged
                                  ? 'studio-pr-merged'
                                  : isSelectedClosedUnmerged
                                    ? 'border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] text-[var(--studio-text-muted)]'
                                    : selectedPrSummary.draft
                                      ? 'border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] text-[var(--studio-text-secondary)]'
                                      : 'studio-pr-open'
                              }`}
                            >
                              {isSelectedMerged ? (
                                <GitMerge className="h-3.5 w-3.5" />
                              ) : (
                                <GitPullRequest className="h-3.5 w-3.5" />
                              )}
                              <span>
                                #{selectedPrSummary.number}{' '}
                                {isSelectedMerged
                                  ? 'Merged'
                                  : isSelectedClosedUnmerged
                                    ? 'Closed'
                                    : selectedPrSummary.draft
                                      ? 'Draft'
                                      : 'Open'}
                              </span>
                            </span>
                            <span className="font-mono text-[11px] text-[var(--studio-text-muted)]">
                              {selectedPrSummary.head} → {selectedPrSummary.base}
                            </span>
                          </div>
                          <h3 className="text-sm font-semibold text-[var(--studio-text-primary)]">
                            {selectedPrSummary.title}
                          </h3>
                        </div>

                        {selectedPrSummary.htmlUrl && (
                          <a
                            href={selectedPrSummary.htmlUrl}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1 text-[11px] text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
                          >
                            <span>GitHub</span>
                            <ExternalLink className="h-3 w-3" />
                          </a>
                        )}
                      </div>

                      {(loadingChecks || (commitChecks && commitChecks.total > 0)) && (
                        <div className="rounded-xl border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-3 py-2 text-xs">
                          <div className="flex items-center justify-between gap-2">
                            <span className="flex items-center gap-1.5 font-medium">
                              {loadingChecks ? (
                                <>
                                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--studio-text-muted)]" />
                                  <span className="text-[var(--studio-text-secondary)]">
                                    Checking CI status…
                                  </span>
                                </>
                              ) : commitChecks?.overall === 'success' ? (
                                <>
                                  <CheckCircle2 className="h-3.5 w-3.5 text-[var(--studio-success-text)]" />
                                  <span className="text-[var(--studio-success-text)]">
                                    Checks passed ({commitChecks.passed}/{commitChecks.total})
                                  </span>
                                </>
                              ) : commitChecks?.overall === 'failure' ? (
                                <>
                                  <AlertCircle className="h-3.5 w-3.5 text-[var(--studio-danger-text)]" />
                                  <span className="text-[var(--studio-danger-text)]">
                                    Checks failed ({commitChecks.failed}/{commitChecks.total})
                                  </span>
                                </>
                              ) : (
                                <>
                                  <Clock3 className="h-3.5 w-3.5 animate-pulse text-[var(--studio-warning)]" />
                                  <span className="text-[var(--studio-warning)]">
                                    Checks running ({commitChecks?.pending ?? 0} pending ·{' '}
                                    {commitChecks?.passed ?? 0} passed)
                                  </span>
                                </>
                              )}
                            </span>
                            {commitChecks && commitChecks.runs.length > 0 && (
                              <button
                                type="button"
                                onClick={() => setChecksExpanded((v) => !v)}
                                className="inline-flex cursor-pointer items-center gap-1 text-[11px] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]"
                              >
                                <span>{checksExpanded ? 'Hide' : 'Details'}</span>
                                {checksExpanded ? (
                                  <ChevronDown className="h-3 w-3" />
                                ) : (
                                  <ChevronRight className="h-3 w-3" />
                                )}
                              </button>
                            )}
                          </div>
                          {checksExpanded && commitChecks && (
                            <div className="mt-2 space-y-1 border-t border-[var(--studio-border-hairline)] pt-2">
                              {commitChecks.runs.map((run) => (
                                <div
                                  key={run.id}
                                  className="flex items-center justify-between gap-2 text-[11px]"
                                >
                                  <span className="truncate font-mono text-[var(--studio-text-primary)]">
                                    {run.name}
                                  </span>
                                  <span className="flex shrink-0 items-center gap-2 font-mono text-[10.5px] text-[var(--studio-text-muted)]">
                                    <span>
                                      {run.status === 'completed'
                                        ? run.conclusion || 'done'
                                        : run.status}
                                    </span>
                                    {run.htmlUrl && (
                                      <a
                                        href={run.htmlUrl}
                                        target="_blank"
                                        rel="noreferrer"
                                        className="text-[var(--studio-accent-text)] hover:underline"
                                      >
                                        Logs
                                      </a>
                                    )}
                                  </span>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}

                      {!isSelectedMerged && selectedPrSummary.state === 'open' ? (
                        <div className="space-y-3 border-t border-[var(--studio-border-hairline)] pt-3">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <select
                              aria-label="Merge method"
                              value={mergeMethod}
                              onChange={(e) =>
                                setMergeMethod(e.target.value as 'squash' | 'merge' | 'rebase')
                              }
                              className="rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 text-xs text-[var(--studio-text-primary)] focus:outline-none"
                            >
                              <option value="squash">Squash &amp; merge</option>
                              <option value="merge">Create merge commit</option>
                              <option value="rebase">Rebase &amp; merge</option>
                            </select>

                            <button
                              type="button"
                              data-testid="github-pr-merge-btn"
                              disabled={submitting}
                              onClick={() => void handleMergeSelectedPr()}
                              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-[var(--studio-merged-border)] bg-[var(--studio-merged)] px-4 py-2 text-xs font-semibold text-white transition-all hover:brightness-110 disabled:opacity-50"
                            >
                              {submitting ? (
                                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              ) : (
                                <GitMerge className="h-3.5 w-3.5" />
                              )}
                              <span>Merge Pull Request</span>
                            </button>
                          </div>

                          <form onSubmit={(e) => void handlePostComment(e)} className="flex gap-2">
                            <input
                              type="text"
                              value={commentText}
                              onChange={(e) => setCommentText(e.target.value)}
                              placeholder="Leave a review comment on this PR…"
                              className="min-w-0 flex-1 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                            />
                            <button
                              type="submit"
                              disabled={submitting || !commentText.trim()}
                              className="inline-flex cursor-pointer items-center gap-1 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-xs text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] disabled:opacity-40"
                            >
                              <MessageSquarePlus className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                              <span>Comment</span>
                            </button>
                          </form>
                        </div>
                      ) : isSelectedMerged ? (
                        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--studio-merged-border)] pt-3">
                          <div className="flex items-center gap-2 text-xs text-[var(--studio-merged)]">
                            <GitMerge className="h-4 w-4" />
                            <span>
                              Pull Request merged cleanly
                              {activePr?.sha ? ` · ${activePr.sha.slice(0, 7)}` : ''}.
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => {
                              setShowNewBranch(true);
                              setMode('create');
                            }}
                            className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1 text-xs font-medium text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)]"
                          >
                            Start New Branch
                          </button>
                        </div>
                      ) : (
                        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--studio-border-hairline)] pt-3">
                          <div className="flex items-center gap-2 text-xs text-[var(--studio-text-muted)]">
                            <GitPullRequest className="h-4 w-4" />
                            <span>Pull Request closed without merging.</span>
                          </div>
                          <button
                            type="button"
                            onClick={() => {
                              setShowNewBranch(true);
                              setMode('create');
                            }}
                            className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1 text-xs font-medium text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)]"
                          >
                            Start New Branch
                          </button>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="studio-glass-card rounded-2xl border border-[var(--studio-border)] p-6 text-center text-xs text-[var(--studio-text-muted)]">
                      No Pull Requests loaded yet for <span className="font-mono">{repoFull}</span>.
                      Switch to <strong>Open PR</strong> to push changes and open one.
                    </div>
                  )}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
