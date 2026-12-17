import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Check,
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
  X,
} from 'lucide-react';
import { WorkspaceFile } from '../engine/d11Runtime';
import { computeSideBySideDiff } from '../engine/chatRuntimeLogic';
import {
  commentOnGitHubIssueOrPr,
  listGitHubBranches,
  listGitHubPullRequestsDetailed,
  loadStoredGitHubToken,
  type GitHubBranchSummary,
  type GitHubPullRequestSummary,
} from '../engine/githubBrowserClient';
import { GitHubConnectionState } from './GitHubSettingsPanel';

export interface ActiveGitHubPrState {
  readonly number: number;
  readonly title: string;
  readonly state: 'open' | 'merged' | 'draft';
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
    branch?: string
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

  const repoFull = connection.activeRepo?.repo || '';
  const currentBranch = connection.activeRepo?.branch || 'main';
  const hasToken = Boolean(loadStoredGitHubToken());

  const diffStats = useMemo(() => {
    return modifiedPaths.map((p) => {
      const f = files.find((item) => item.path === p);
      const before = fileSnapshots[p]?.[0] ?? '';
      const after = f?.content ?? '';
      const d = computeSideBySideDiff(before, after);
      return { path: p, added: d.addedCount, removed: d.removedCount };
    });
  }, [modifiedPaths, files, fileSnapshots]);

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
    if (!commitMessage.trim() && modifiedPaths.length > 0) {
      const shortList = modifiedPaths.slice(0, 3).map((p) => p.split('/').pop()).join(', ');
      setCommitMessage(`feat(studio): update ${shortList}${modifiedPaths.length > 3 ? ` (+${modifiedPaths.length - 3})` : ''}`);
    }
    if (!prTitle.trim()) {
      setPrTitle(
        modifiedPaths.length > 0
          ? `Update ${modifiedPaths[0].split('/').pop()}${modifiedPaths.length > 1 ? ` and ${modifiedPaths.length - 1} file(s)` : ''}`
          : `Studio update from ${currentBranch}`
      );
    }
    if (!prBody.trim()) {
      const fileLines =
        diffStats.length > 0
          ? diffStats.map((d) => `- \`${d.path}\` (+${d.added} / −${d.removed})`).join('\n')
          : '- Workspace synced from UOR-R4 Studio';
      setPrBody(
        `### Summary\n${latestSummaryHint ? `${latestSummaryHint.slice(0, 240)}\n\n` : ''}### Changed Files\n${fileLines}`
      );
    }
    void refreshGitHubMeta();
  }, [open, initialMode]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const selectedPrSummary =
    prs.find((p) => p.number === selectedPrNumber) ??
    (activePr
      ? {
          number: activePr.number,
          title: activePr.title,
          state: activePr.state === 'merged' ? 'closed' : 'open',
          htmlUrl: activePr.htmlUrl || '',
          author: connection.user?.login || 'you',
          head: activePr.head,
          base: activePr.base,
          draft: activePr.state === 'draft',
          createdAt: '',
          updatedAt: '',
        }
      : prs[0] ?? null);

  const isSelectedMerged =
    Boolean(activePr && selectedPrSummary && activePr.number === selectedPrSummary.number && activePr.state === 'merged') ||
    (selectedPrSummary?.state === 'closed' && activePr?.state === 'merged');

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
      headBranch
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
      className="studio-fade-in fixed inset-0 z-50 flex justify-end bg-black/55 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="studio-drawer-in studio-glass-modal flex h-full w-full max-w-xl flex-col border-l border-white/[0.14] text-[#F2F6FF]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Drawer Header */}
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-white/[0.09] px-5 py-3.5">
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
              <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-white/[0.12] bg-white/[0.06] text-[#93C5FD]">
                <Github className="h-4 w-4" />
              </span>
            )}
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 className="truncate text-sm font-semibold tracking-tight text-white">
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
                          : 'border-white/[0.14] bg-white/[0.06] text-[#A9B8D6]'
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
                        : activePr.state === 'draft'
                          ? 'Draft'
                          : 'Open'}
                    </span>
                  </span>
                )}
              </div>
              <p className="mt-0.5 truncate text-[11px] text-[#8FA3C8]">
                Branch <span className="font-mono text-[#D5E3FF]">{currentBranch}</span>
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
                className="rounded-lg p-1.5 text-[#8FA3C8] transition-colors hover:bg-white/[0.08] hover:text-white cursor-pointer"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loadingMeta ? 'animate-spin' : ''}`} />
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close GitHub PR drawer"
              className="rounded-lg p-1.5 text-[#8FA3C8] transition-colors hover:bg-white/[0.08] hover:text-white cursor-pointer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Disconnected Empty State */}
        {!repoFull || !hasToken ? (
          <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
            <div className="studio-glass-card max-w-sm space-y-3 rounded-2xl border border-white/[0.12] p-6">
              <Github className="mx-auto h-7 w-7 text-[#7DD3FC]" />
              <h3 className="text-sm font-semibold text-white">
                {!hasToken ? 'Connect GitHub Account' : 'Pull a Repository First'}
              </h3>
              <p className="text-xs leading-relaxed text-[#A9B8D6]">
                Sign in with your GitHub OAuth or Personal Access Token and pull a repo to create
                branches, submit Pull Requests, and merge them straight into{' '}
                <span className="font-medium text-[#D8B4FE]">GitHub Purple</span> from Studio.
              </p>
              <button
                type="button"
                data-testid="pr-drawer-connect-github-btn"
                onClick={() => {
                  onClose();
                  onOpenGitHubSettings();
                }}
                className="inline-flex items-center gap-2 rounded-xl border border-[#38BDF8]/40 bg-[#38BDF8]/20 px-4 py-2 text-xs font-medium text-white transition-all hover:bg-[#38BDF8]/30 cursor-pointer"
              >
                <Github className="h-3.5 w-3.5" />
                <span>Open GitHub Connection Settings</span>
              </button>
            </div>
          </div>
        ) : (
          <>
            {/* Branch Switcher + Mode Tabs */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] bg-white/[0.02] px-5 py-2.5">
              <div className="flex items-center gap-1.5">
                <GitBranch className="h-3.5 w-3.5 text-[#38BDF8]" />
                <select
                  aria-label="Active GitHub branch"
                  value={currentBranch}
                  onChange={(e) => {
                    const nextBr = e.target.value;
                    if (nextBr) void onPullRepo(repoFull, nextBr);
                  }}
                  className="rounded-lg border border-white/[0.1] bg-[#091226]/90 px-2 py-1 font-mono text-[11px] text-white focus:border-[#38BDF8]/50 focus:outline-none"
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
                  className="inline-flex items-center gap-1 rounded-lg border border-white/[0.1] bg-white/[0.04] px-2 py-1 text-[11px] text-[#B8CAE8] hover:bg-white/[0.09] hover:text-white cursor-pointer"
                >
                  <Plus className="h-3 w-3" />
                  <span>New Branch</span>
                </button>
              </div>

              <div className="inline-flex rounded-lg border border-white/[0.08] bg-white/[0.03] p-0.5 text-[11.5px] font-medium">
                <button
                  type="button"
                  data-testid="pr-mode-create-tab"
                  onClick={() => setMode('create')}
                  className={`rounded-md px-2.5 py-1 transition-colors cursor-pointer ${
                    mode === 'create'
                      ? 'bg-white/[0.12] text-white'
                      : 'text-[#8FA3C8] hover:text-white'
                  }`}
                >
                  Open PR
                </button>
                <button
                  type="button"
                  data-testid="pr-mode-review-tab"
                  onClick={() => setMode('review')}
                  className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 transition-colors cursor-pointer ${
                    mode === 'review'
                      ? 'bg-white/[0.12] text-white'
                      : 'text-[#8FA3C8] hover:text-white'
                  }`}
                >
                  <span>Review &amp; Merge</span>
                  {prs.filter((p) => p.state === 'open').length > 0 && (
                    <span className="font-mono text-[10px] text-[#6EE7B7]">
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
                className="flex items-center gap-2 border-b border-white/[0.08] bg-[#0B152B]/70 px-5 py-2.5"
              >
                <input
                  type="text"
                  value={newBranchName}
                  onChange={(e) => setNewBranchName(e.target.value)}
                  placeholder={`feat/new-branch (from ${currentBranch})`}
                  className="min-w-0 flex-1 rounded-lg border border-white/[0.12] bg-[#050A18]/90 px-2.5 py-1.5 font-mono text-xs text-white placeholder-[#6E80A3] focus:border-[#38BDF8]/55 focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={submitting || !newBranchName.trim()}
                  className="rounded-lg bg-[#38BDF8]/25 px-3 py-1.5 text-xs font-medium text-white hover:bg-[#38BDF8]/35 disabled:opacity-40 cursor-pointer"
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
                    : 'border-rose-400/35 bg-rose-500/15 text-rose-200'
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

            <div className="min-h-0 flex-1 overflow-y-auto p-5 space-y-4">
              {mode === 'create' ? (
                <form onSubmit={(e) => void handleCommitPushOpenPr(e)} className="space-y-4">
                  {/* Diff Summary */}
                  <div className="studio-glass-card rounded-2xl border border-white/[0.1] p-3.5 space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="flex items-center gap-1.5 font-medium text-white">
                        <GitCommitHorizontal className="h-3.5 w-3.5 text-[#38BDF8]" />
                        <span>Workspace Changes ({diffStats.length})</span>
                      </span>
                      <span className="font-mono text-[10.5px] text-[#8FA3C8]">
                        {currentBranch} → {baseBranch}
                      </span>
                    </div>
                    {diffStats.length === 0 ? (
                      <p className="text-[11.5px] text-[#8FA3C8]">
                        No local edits pending push. Editing files or applying an agent patch adds them here.
                      </p>
                    ) : (
                      <div className="max-h-32 space-y-1 overflow-y-auto">
                        {diffStats.map((item) => (
                          <div
                            key={item.path}
                            className="flex items-center justify-between gap-2 rounded-lg bg-white/[0.03] px-2.5 py-1 text-[11px]"
                          >
                            <button
                              type="button"
                              onClick={() => onOpenDiffInEditor?.(item.path)}
                              className="flex min-w-0 items-center gap-1.5 truncate font-mono text-[#D5E3FF] hover:text-white cursor-pointer"
                            >
                              <FileCode2 className="h-3 w-3 shrink-0 text-[#7DD3FC]" />
                              <span className="truncate">{item.path}</span>
                            </button>
                            <span className="shrink-0 font-mono text-[10.5px] tabular-nums">
                              <span className="text-[#34D399]">+{item.added}</span>{' '}
                              <span className="text-[#F87171]">−{item.removed}</span>
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Commit + PR Details */}
                  <div className="space-y-3">
                    <div>
                      <label className="mb-1 block text-[11px] font-medium text-[#A9B8D6]">
                        Commit Message
                      </label>
                      <input
                        type="text"
                        value={commitMessage}
                        onChange={(e) => setCommitMessage(e.target.value)}
                        placeholder="feat(studio): summarize changes"
                        className="w-full rounded-xl border border-white/[0.12] bg-[#060C1D]/85 px-3 py-2 text-xs text-white placeholder-[#6E80A3] focus:border-[#38BDF8]/55 focus:outline-none"
                      />
                    </div>
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                      <div className="sm:col-span-2">
                        <label className="mb-1 block text-[11px] font-medium text-[#A9B8D6]">
                          Pull Request Title
                        </label>
                        <input
                          type="text"
                          data-testid="github-pr-title-input"
                          value={prTitle}
                          onChange={(e) => setPrTitle(e.target.value)}
                          placeholder="Descriptive PR title"
                          className="w-full rounded-xl border border-white/[0.12] bg-[#060C1D]/85 px-3 py-2 text-xs text-white placeholder-[#6E80A3] focus:border-[#38BDF8]/55 focus:outline-none"
                        />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-medium text-[#A9B8D6]">
                          Base Branch
                        </label>
                        <input
                          type="text"
                          value={baseBranch}
                          onChange={(e) => setBaseBranch(e.target.value)}
                          className="w-full rounded-xl border border-white/[0.12] bg-[#060C1D]/85 px-3 py-2 font-mono text-xs text-white focus:border-[#38BDF8]/55 focus:outline-none"
                        />
                      </div>
                    </div>
                    <div>
                      <label className="mb-1 block text-[11px] font-medium text-[#A9B8D6]">
                        Description (Markdown)
                      </label>
                      <textarea
                        rows={4}
                        value={prBody}
                        onChange={(e) => setPrBody(e.target.value)}
                        className="w-full resize-y rounded-xl border border-white/[0.12] bg-[#060C1D]/85 px-3 py-2 text-xs leading-relaxed text-white placeholder-[#6E80A3] focus:border-[#38BDF8]/55 focus:outline-none"
                      />
                    </div>
                    <label className="inline-flex items-center gap-2 text-xs text-[#A9B8D6] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={isDraft}
                        onChange={(e) => setIsDraft(e.target.checked)}
                        className="rounded border-white/20 bg-transparent accent-[#38BDF8]"
                      />
                      <span>Create as Draft Pull Request</span>
                    </label>
                  </div>

                  <button
                    type="submit"
                    data-testid="github-pr-create-btn"
                    disabled={submitting}
                    className="flex w-full items-center justify-center gap-2 rounded-xl border border-[#3FB950]/45 bg-[#238636] px-4 py-2.5 text-xs font-semibold text-white shadow-[0_0_24px_rgba(46,160,67,0.28)] transition-all hover:bg-[#2EA043] disabled:opacity-50 cursor-pointer"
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
                      <div className="text-[11px] font-medium uppercase tracking-[0.06em] text-[#8FA3C8]">
                        Repository Pull Requests
                      </div>
                      <div className="max-h-36 space-y-1 overflow-y-auto">
                        {prs.map((pr) => {
                          const isSelected = selectedPrSummary?.number === pr.number;
                          const mergedVisual =
                            pr.state !== 'open' &&
                            (isSelected && isSelectedMerged ? true : pr.state === 'closed');
                          return (
                            <button
                              key={pr.number}
                              type="button"
                              onClick={() => setSelectedPrNumber(pr.number)}
                              className={`flex w-full items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left text-xs transition-all cursor-pointer ${
                                isSelected
                                  ? 'border-[#38BDF8]/45 bg-white/[0.08] text-white'
                                  : 'border-white/[0.07] bg-white/[0.025] text-[#C5D3EE] hover:bg-white/[0.06]'
                              }`}
                            >
                              <span className="flex min-w-0 items-center gap-2 truncate">
                                {mergedVisual ? (
                                  <GitMerge className="h-3.5 w-3.5 shrink-0 text-[#C084FC]" />
                                ) : (
                                  <GitPullRequest className="h-3.5 w-3.5 shrink-0 text-[#3FB950]" />
                                )}
                                <span className="font-mono text-[11px] text-[#8FA3C8]">
                                  #{pr.number}
                                </span>
                                <span className="truncate font-medium">{pr.title}</span>
                              </span>
                              <span
                                className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                                  mergedVisual
                                    ? 'studio-pr-merged'
                                    : pr.draft
                                      ? 'border-white/15 bg-white/5 text-[#A9B8D6]'
                                      : 'studio-pr-open'
                                }`}
                              >
                                {mergedVisual ? 'Merged' : pr.draft ? 'Draft' : 'Open'}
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
                      className={`studio-glass-card rounded-2xl border p-4 space-y-4 transition-all ${
                        isSelectedMerged ? 'border-[#A371F7]/50' : 'border-white/[0.12]'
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
                                  : selectedPrSummary.draft
                                    ? 'border-white/15 bg-white/5 text-[#A9B8D6]'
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
                                {isSelectedMerged ? 'Merged' : selectedPrSummary.draft ? 'Draft' : 'Open'}
                              </span>
                            </span>
                            <span className="font-mono text-[11px] text-[#9EB2D6]">
                              {selectedPrSummary.head} → {selectedPrSummary.base}
                            </span>
                          </div>
                          <h3 className="text-sm font-semibold text-white">
                            {selectedPrSummary.title}
                          </h3>
                        </div>

                        {selectedPrSummary.htmlUrl && (
                          <a
                            href={selectedPrSummary.htmlUrl}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-white/[0.1] bg-white/[0.04] px-2.5 py-1 text-[11px] text-[#B8CAE8] hover:bg-white/[0.09] hover:text-white"
                          >
                            <span>GitHub</span>
                            <ExternalLink className="h-3 w-3" />
                          </a>
                        )}
                      </div>

                      {!isSelectedMerged && selectedPrSummary.state === 'open' ? (
                        <div className="space-y-3 border-t border-white/[0.08] pt-3">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <select
                              aria-label="Merge method"
                              value={mergeMethod}
                              onChange={(e) =>
                                setMergeMethod(e.target.value as 'squash' | 'merge' | 'rebase')
                              }
                              className="rounded-xl border border-white/[0.12] bg-[#060C1D]/90 px-2.5 py-1.5 text-xs text-white focus:outline-none"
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
                              className="inline-flex items-center gap-1.5 rounded-xl border border-[#A371F7]/50 bg-[#8957E5] px-4 py-2 text-xs font-semibold text-white shadow-[0_0_24px_rgba(137,87,229,0.38)] transition-all hover:bg-[#9B6DF0] disabled:opacity-50 cursor-pointer"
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
                              className="min-w-0 flex-1 rounded-xl border border-white/[0.1] bg-[#060C1D]/85 px-3 py-1.5 text-xs text-white placeholder-[#6E80A3] focus:border-[#38BDF8]/50 focus:outline-none"
                            />
                            <button
                              type="submit"
                              disabled={submitting || !commentText.trim()}
                              className="inline-flex items-center gap-1 rounded-xl border border-white/[0.12] bg-white/[0.06] px-3 py-1.5 text-xs text-white hover:bg-white/[0.12] disabled:opacity-40 cursor-pointer"
                            >
                              <MessageSquarePlus className="h-3.5 w-3.5 text-[#7DD3FC]" />
                              <span>Comment</span>
                            </button>
                          </form>
                        </div>
                      ) : (
                        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#A371F7]/25 pt-3">
                          <div className="flex items-center gap-2 text-xs text-[#E9D5FF]">
                            <GitMerge className="h-4 w-4 text-[#C084FC]" />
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
                            className="rounded-lg border border-white/[0.14] bg-white/[0.08] px-3 py-1 text-xs font-medium text-white hover:bg-white/[0.14] cursor-pointer"
                          >
                            Start New Branch
                          </button>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="studio-glass-card rounded-2xl border border-white/[0.09] p-6 text-center text-xs text-[#9EB2D6]">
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
