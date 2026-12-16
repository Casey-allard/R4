import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Copy,
  ExternalLink,
  GitBranch,
  GitCommitHorizontal,
  GitPullRequest,
  GitPullRequestArrow,
  Github,
  KeyRound,
  Loader2,
  Lock,
  LogOut,
  RefreshCw,
  Search,
  Upload,
} from 'lucide-react';
import { isTrustedOAuthOrigin } from '../lib/oauthOrigin';
import { isStaticDeployment } from '../engine/runtimeEnv';
import {
  clearStoredGitHubToken,
  createGitHubBranch,
  createGitHubPullRequest,
  fetchGitHubUser,
  GITHUB_OAUTH_CLOUDFLARE_WORKER_SNIPPET,
  GITHUB_OAUTH_PKCE_STATE_KEY,
  buildGitHubOAuthAuthorizeUrl,
  generatePkceVerifierAndChallenge,
  listGitHubBranches,
  listGitHubPullRequestsDetailed,
  listGitHubUserRepos,
  loadGitHubOAuthConfig,
  loadStoredGitHubToken,
  mergeGitHubPullRequest,
  saveGitHubOAuthConfig,
  saveStoredGitHubToken,
  type GitHubBranchSummary,
  type GitHubPullRequestSummary,
  type GitHubRepoSummary,
} from '../engine/githubBrowserClient';

export interface GitHubAuthUser {
  login: string;
  name: string;
  avatarUrl: string;
  email: string;
}

export interface GitHubActiveRepo {
  repo: string;
  branch: string;
  dir: string;
  lastSyncedAt?: string;
}

export interface GitHubConnectionState {
  configured: boolean;
  connected: boolean;
  user: GitHubAuthUser | null;
  activeRepo: GitHubActiveRepo | null;
  callbackUrl: string;
  authMode?: 'pat' | 'oauth' | 'public';
}

interface GitHubSettingsPanelProps {
  connection: GitHubConnectionState;
  onRefreshStatus: () => Promise<void>;
  onPullRepo: (repo: string, branch?: string) => Promise<{ ok: boolean; message: string }>;
  onPushRepo: (
    message: string,
    branch?: string,
  ) => Promise<{ ok: boolean; message: string; commitUrl?: string; branch?: string }>;
  onTokenConnect?: (token: string, remember: boolean) => Promise<{ ok: boolean; message: string }>;
  onTokenDisconnect?: () => Promise<void>;
  onGetGitStatus?: () => Promise<Array<{ status: string; path: string }>>;
  onCreatePullRequest?: (opts: {
    title: string;
    body: string;
    head: string;
    base?: string;
    draft?: boolean;
  }) => Promise<{ ok: boolean; message: string; htmlUrl?: string }>;
  onCreateBranch?: (
    branch: string,
    fromBranch?: string,
  ) => Promise<{ ok: boolean; message: string; branch?: string }>;
  onMergePullRequest?: (opts: {
    pullNumber: number;
    mergeMethod?: 'squash' | 'merge' | 'rebase';
    commitTitle?: string;
  }) => Promise<{ ok: boolean; message: string; sha?: string }>;
}

const CREATE_PAT_URL =
  'https://github.com/settings/personal-access-tokens/new?name=UOR-R4-Studio&description=Browser+Workspace+Sync+and+PRs';

export const GitHubSettingsPanel: React.FC<GitHubSettingsPanelProps> = ({
  connection,
  onRefreshStatus,
  onPullRepo,
  onPushRepo,
  onTokenConnect,
  onTokenDisconnect,
  onGetGitStatus,
  onCreatePullRequest,
  onCreateBranch,
  onMergePullRequest,
}) => {
  const [connecting, setConnecting] = useState(false);
  const [disconnecting, setDisconnecting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [noticeUrl, setNoticeUrl] = useState<string | null>(null);
  const [copiedCallback, setCopiedCallback] = useState(false);

  const [patInput, setPatInput] = useState('');
  const [rememberToken, setRememberToken] = useState(true);

  const [repos, setRepos] = useState<GitHubRepoSummary[]>([]);
  const [loadingRepos, setLoadingRepos] = useState(false);
  const [repoQuery, setRepoQuery] = useState('');
  const [manualRepo, setManualRepo] = useState('');
  const [manualBranch, setManualBranch] = useState('');
  const [pullingRepo, setPullingRepo] = useState<string | null>(null);

  const [branches, setBranches] = useState<GitHubBranchSummary[]>([]);
  const [selectedPullBranch, setSelectedPullBranch] = useState('');
  const [targetPushBranch, setTargetPushBranch] = useState('');
  const [newBranchName, setNewBranchName] = useState('');
  const [creatingBranch, setCreatingBranch] = useState(false);
  const [commitMessage, setCommitMessage] = useState('');
  const [pushing, setPushing] = useState(false);

  const [openPrs, setOpenPrs] = useState<GitHubPullRequestSummary[]>([]);
  const [loadingPrs, setLoadingPrs] = useState(false);
  const [mergingPrNumber, setMergingPrNumber] = useState<number | null>(null);

  const [oauthCfg, setOauthCfg] = useState(() => loadGitHubOAuthConfig());
  const [showWorkerSnippet, setShowWorkerSnippet] = useState(false);
  const [copiedWorker, setCopiedWorker] = useState(false);

  const [showPrForm, setShowPrForm] = useState(false);
  const [prTitle, setPrTitle] = useState('');
  const [prBody, setPrBody] = useState('');
  const [prHead, setPrHead] = useState('');
  const [prBase, setPrBase] = useState('');
  const [creatingPr, setCreatingPr] = useState(false);

  const [publicRepoInput, setPublicRepoInput] = useState('casey-allard/R4');
  const [publicBranchInput, setPublicBranchInput] = useState('');
  const staticMode = isStaticDeployment();
  const [gitChanges, setGitChanges] = useState<Array<{ status: string; path: string }>>([]);
  const [loadingGitStatus, setLoadingGitStatus] = useState(false);

  const popupRef = useRef<Window | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const loadRepos = useCallback(async () => {
    const token = loadStoredGitHubToken();
    if (!token && staticMode) {
      setRepos([]);
      return;
    }
    setLoadingRepos(true);
    setError(null);
    try {
      if (token) {
        const list = await listGitHubUserRepos(token, { perPage: 60 });
        setRepos(list);
      } else {
        const resp = await fetch('/api/github/repos', { credentials: 'include' });
        const data = (await resp.json()) as {
          ok?: boolean;
          repos?: GitHubRepoSummary[];
          error?: string;
        };
        if (!resp.ok || !data.ok) {
          throw new Error(data.error || 'Could not load GitHub repositories.');
        }
        setRepos(data.repos ?? []);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load repositories.');
    } finally {
      setLoadingRepos(false);
    }
  }, [staticMode]);

  const loadGitStatus = useCallback(async () => {
    setLoadingGitStatus(true);
    try {
      if (onGetGitStatus) {
        const changes = await onGetGitStatus();
        setGitChanges(changes);
      } else {
        setGitChanges([]);
      }
    } catch {
      setGitChanges([]);
    } finally {
      setLoadingGitStatus(false);
    }
  }, [onGetGitStatus]);

  const loadActiveBranches = useCallback(async () => {
    if (!connection.activeRepo?.repo) {
      setBranches([]);
      return;
    }
    const token = loadStoredGitHubToken();
    try {
      const list = await listGitHubBranches(connection.activeRepo.repo, token);
      setBranches(list);
    } catch {
      setBranches([]);
    }
  }, [connection.activeRepo?.repo]);

  const loadActivePullRequests = useCallback(async () => {
    if (!connection.activeRepo?.repo) {
      setOpenPrs([]);
      return;
    }
    const token = loadStoredGitHubToken();
    setLoadingPrs(true);
    try {
      const list = await listGitHubPullRequestsDetailed({
        repo: connection.activeRepo.repo,
        state: 'open',
        perPage: 15,
        token,
      });
      setOpenPrs(list);
    } catch {
      setOpenPrs([]);
    } finally {
      setLoadingPrs(false);
    }
  }, [connection.activeRepo?.repo]);

  useEffect(() => {
    if (connection.connected) {
      void loadRepos();
    } else {
      setRepos([]);
    }
  }, [connection.connected, loadRepos]);

  useEffect(() => {
    if (connection.activeRepo) {
      setSelectedPullBranch(connection.activeRepo.branch);
      setTargetPushBranch(connection.activeRepo.branch);
      setPrBase((prev) => prev || connection.activeRepo?.branch || 'main');
      void loadGitStatus();
      void loadActiveBranches();
      void loadActivePullRequests();
    } else {
      setGitChanges([]);
      setBranches([]);
      setOpenPrs([]);
    }
  }, [
    connection.activeRepo?.repo,
    connection.activeRepo?.branch,
    loadGitStatus,
    loadActiveBranches,
    loadActivePullRequests,
  ]);

  useEffect(() => {
    const handleMessage = (event: MessageEvent) => {
      if (!isTrustedOAuthOrigin(event.origin)) return;
      if (!popupRef.current || event.source !== popupRef.current) return;
      if (event.data?.type === 'OAUTH_AUTH_SUCCESS') {
        stopPolling();
        popupRef.current = null;
        setConnecting(false);
        setError(null);
        setNoticeUrl(null);
        setNotice('GitHub connected. You and the Agent can now pull and push repositories.');
        void onRefreshStatus();
      } else if (event.data?.type === 'OAUTH_AUTH_ERROR') {
        stopPolling();
        popupRef.current = null;
        setConnecting(false);
        setError(event.data.error || 'GitHub sign-in failed.');
      }
    };
    window.addEventListener('message', handleMessage);
    return () => {
      window.removeEventListener('message', handleMessage);
      stopPolling();
    };
  }, [onRefreshStatus, stopPolling]);

  const handleTokenSubmit = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const clean = patInput.trim();
    if (!clean) {
      setError('Paste a GitHub Personal Access Token (Fine-Grained or classic) first.');
      return;
    }
    setConnecting(true);
    setError(null);
    setNotice(null);
    setNoticeUrl(null);
    try {
      if (onTokenConnect) {
        const res = await onTokenConnect(clean, rememberToken);
        if (!res.ok) {
          throw new Error(res.message);
        }
        setNotice(res.message);
      } else {
        const user = await fetchGitHubUser(clean);
        saveStoredGitHubToken(clean, rememberToken);
        await onRefreshStatus();
        setNotice(`Connected as @${user.login} via direct browser GitHub API.`);
      }
      setPatInput('');
      await loadRepos();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'GitHub token validation failed.');
    } finally {
      setConnecting(false);
    }
  };

  const handleOAuthConnect = async () => {
    setError(null);
    setNotice(null);
    setNoticeUrl(null);
    setConnecting(true);
    try {
      const resp = await fetch('/api/auth/github/url', { credentials: 'include' });
      const data = (await resp.json()) as { url?: string; error?: string };
      if (!resp.ok || !data.url) {
        throw new Error(data.error || 'GitHub OAuth is not configured yet.');
      }

      const popup = window.open(data.url, 'github_oauth_popup', 'width=600,height=720');
      if (!popup) {
        setConnecting(false);
        setError(
          'Browser blocked the OAuth popup (common inside embedded previews). Allow popups for this site or paste a Personal Access Token above.',
        );
        return;
      }

      popupRef.current = popup;
      stopPolling();
      pollTimerRef.current = window.setInterval(async () => {
        if (!popup.closed) return;
        stopPolling();
        popupRef.current = null;
        setConnecting(false);
        try {
          await onRefreshStatus();
        } catch {
          // Ignore transient close check error
        }
      }, 500);
    } catch (err) {
      setConnecting(false);
      setError(err instanceof Error ? err.message : 'Unable to start GitHub OAuth.');
    }
  };

  const handlePkceOAuthLogin = async () => {
    setError(null);
    setNotice(null);
    setNoticeUrl(null);
    const cleanClient = oauthCfg.clientId.trim();
    const cleanExchange = oauthCfg.exchangeUrl.trim();
    if (!cleanClient) {
      setError('Enter your GitHub OAuth App Client ID first.');
      return;
    }
    if (!cleanExchange) {
      setError('Enter your OAuth token exchange Worker URL (GitHub token exchange requires client_secret server-side).');
      return;
    }
    saveGitHubOAuthConfig({ clientId: cleanClient, exchangeUrl: cleanExchange });
    try {
      const { codeVerifier, codeChallenge, state } = await generatePkceVerifierAndChallenge();
      const redirectUri = `${window.location.origin}${window.location.pathname}`;
      window.sessionStorage.setItem(
        GITHUB_OAUTH_PKCE_STATE_KEY,
        JSON.stringify({
          state,
          codeVerifier,
          clientId: cleanClient,
          exchangeUrl: cleanExchange,
          redirectUri,
        }),
      );
      const authUrl = buildGitHubOAuthAuthorizeUrl({
        clientId: cleanClient,
        redirectUri,
        state,
        codeChallenge,
      });
      window.location.assign(authUrl);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start GitHub OAuth PKCE flow.');
    }
  };

  const handleCreateNewBranch = async () => {
    if (!connection.activeRepo) return;
    const branch = newBranchName.trim();
    if (!branch) return;
    setCreatingBranch(true);
    setError(null);
    setNotice(null);
    try {
      if (onCreateBranch) {
        const res = await onCreateBranch(branch, selectedPullBranch || connection.activeRepo.branch);
        if (!res.ok) throw new Error(res.message);
        setNotice(res.message);
      } else {
        const token = loadStoredGitHubToken();
        if (!token) throw new Error('Connect a GitHub token before creating a branch.');
        const res = await createGitHubBranch({
          repo: connection.activeRepo.repo,
          branch,
          fromBranch: selectedPullBranch || connection.activeRepo.branch,
          token,
        });
        setNotice(`Created branch ${res.branch} from ${selectedPullBranch || connection.activeRepo.branch}.`);
      }
      setTargetPushBranch(branch);
      setPrHead(branch);
      setNewBranchName('');
      await loadActiveBranches();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create branch.');
    } finally {
      setCreatingBranch(false);
    }
  };

  const handleMergePr = async (prNumber: number, method: 'squash' | 'merge' | 'rebase' = 'squash') => {
    if (!connection.activeRepo) return;
    setMergingPrNumber(prNumber);
    setError(null);
    setNotice(null);
    try {
      if (onMergePullRequest) {
        const res = await onMergePullRequest({ pullNumber: prNumber, mergeMethod: method });
        if (!res.ok) throw new Error(res.message);
        setNotice(res.message);
      } else {
        const token = loadStoredGitHubToken();
        if (!token) throw new Error('Connect a GitHub token before merging a Pull Request.');
        const res = await mergeGitHubPullRequest({
          repo: connection.activeRepo.repo,
          pullNumber: prNumber,
          mergeMethod: method,
          token,
        });
        setNotice(res.merged ? `Merged PR #${prNumber} (${method}).` : res.message);
      }
      await loadActivePullRequests();
      await loadActiveBranches();
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed to merge PR #${prNumber}.`);
    } finally {
      setMergingPrNumber(null);
    }
  };

  const handleDisconnect = async () => {
    setDisconnecting(true);
    setError(null);
    setNotice(null);
    setNoticeUrl(null);
    try {
      clearStoredGitHubToken();
      if (onTokenDisconnect) {
        await onTokenDisconnect();
      } else if (!staticMode) {
        await fetch('/api/auth/github/logout', {
          method: 'POST',
          credentials: 'include',
        }).catch(() => {});
        await onRefreshStatus();
      }
      setRepos([]);
      setNotice('Disconnected GitHub token from browser.');
    } catch {
      setError('Failed to disconnect from GitHub.');
    } finally {
      setDisconnecting(false);
    }
  };

  const handlePull = async (repoSlug: string, branch?: string) => {
    const clean = repoSlug.trim();
    if (!clean) return;
    setPullingRepo(clean);
    setError(null);
    setNotice(null);
    setNoticeUrl(null);
    try {
      const res = await onPullRepo(clean, branch?.trim() || undefined);
      if (res.ok) {
        setNotice(res.message);
        await onRefreshStatus();
        await loadGitStatus();
        await loadActiveBranches();
      } else {
        setError(res.message);
      }
    } finally {
      setPullingRepo(null);
    }
  };

  const handlePush = async () => {
    const msg = commitMessage.trim();
    if (!msg) {
      setError('Enter a commit message before pushing.');
      return;
    }
    const pushBranch = targetPushBranch.trim() || connection.activeRepo?.branch;
    setPushing(true);
    setError(null);
    setNotice(null);
    setNoticeUrl(null);
    try {
      const res = await onPushRepo(msg, pushBranch);
      if (res.ok) {
        setCommitMessage('');
        setNotice(res.message);
        if (res.commitUrl) setNoticeUrl(res.commitUrl);
        if (pushBranch) {
          setPrHead(pushBranch);
        }
        await loadGitStatus();
        await loadActiveBranches();
      } else {
        setError(res.message);
      }
    } finally {
      setPushing(false);
    }
  };

  const handleOpenPr = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!connection.activeRepo) return;
    const title = prTitle.trim();
    const head = (prHead || targetPushBranch || connection.activeRepo.branch).trim();
    const base = (prBase || 'main').trim();
    if (!title || !head) {
      setError('PR title and head branch are required.');
      return;
    }
    setCreatingPr(true);
    setError(null);
    setNotice(null);
    setNoticeUrl(null);
    try {
      if (onCreatePullRequest) {
        const res = await onCreatePullRequest({
          title,
          body: prBody,
          head,
          base,
        });
        if (!res.ok) throw new Error(res.message);
        setNotice(res.message);
        if (res.htmlUrl) setNoticeUrl(res.htmlUrl);
      } else {
        const token = loadStoredGitHubToken();
        if (!token) throw new Error('Connect a GitHub token before opening a Pull Request.');
        const pr = await createGitHubPullRequest({
          repo: connection.activeRepo.repo,
          title,
          body: prBody,
          head,
          base,
          token,
        });
        setNotice(`Opened PR #${pr.number}: ${pr.title}`);
        setNoticeUrl(pr.htmlUrl);
      }
      setPrTitle('');
      setPrBody('');
      setShowPrForm(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create Pull Request.');
    } finally {
      setCreatingPr(false);
    }
  };

  const handleCopyCallback = () => {
    const url = connection.callbackUrl || `${window.location.origin}/auth/callback`;
    navigator.clipboard?.writeText(url).catch(() => {});
    setCopiedCallback(true);
    window.setTimeout(() => setCopiedCallback(false), 1800);
  };

  const filteredRepos = repos.filter((r) => {
    const q = repoQuery.trim().toLowerCase();
    if (!q) return true;
    return (
      r.fullName.toLowerCase().includes(q) ||
      r.description.toLowerCase().includes(q)
    );
  });

  const displayCallbackUrl =
    connection.callbackUrl ||
    (typeof window !== 'undefined' ? `${window.location.origin}/auth/callback` : '/auth/callback');

  const hasBrowserToken = Boolean(loadStoredGitHubToken());

  return (
    <div className="space-y-4">
      <div className="space-y-3 rounded-2xl border border-white/[0.07] bg-white/[0.025] p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-white/[0.08] bg-white/[0.05] text-[#f3f4f6]">
              <Github className="h-4 w-4" />
            </div>
            <div>
              <div className="text-[13px] font-medium text-[#f3f4f6]">
                GitHub Direct Connect &amp; Workspace Sync
              </div>
              <div className="text-[11px] text-[#8d94a3]">
                Pure-browser GitHub REST &amp; Git Data sync directly into IndexedDB + Linux <code className="font-mono text-[#c7cdd9]">/workspace</code>. Zero backend proxy required.
              </div>
                <button
                  type="button"
                  onClick={() => void loadActivePullRequests()}
                  disabled={loadingPrs}
                  className="px-2 py-1 rounded border border-[#2a2f3a] bg-[#161922] text-[10.5px] text-[#8d94a3] hover:text-white cursor-pointer"
                  title="Refresh Pull Requests"
                >
                  PRs ({openPrs.length})
                </button>
              </div>
            </div>

          {(hasBrowserToken || !staticMode) && (
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                data-testid="github-new-branch-input"
                value={newBranchName}
                onChange={(e) => setNewBranchName(e.target.value)}
                placeholder="New remote branch (e.g. feat/studio-ui)"
                className="min-w-0 flex-1 rounded-md border border-[#262a35] bg-[#0d0e11] px-2.5 py-1 font-mono text-[11px] text-[#f3f4f6] placeholder-[#6b7280] focus:border-indigo-500/60 focus:outline-none"
              />
              <button
                type="button"
                data-testid="github-create-branch-btn"
                disabled={creatingBranch || !newBranchName.trim()}
                onClick={() => void handleCreateNewBranch()}
                className="flex shrink-0 items-center gap-1 rounded-md border border-[#2a2f3a] bg-[#161922] px-2.5 py-1 text-[11px] text-[#DCE4F5] hover:text-white cursor-pointer disabled:opacity-45"
              >
                <GitBranch className="h-3 w-3 text-[#38BDF8]" />
                <span>{creatingBranch ? 'Creating…' : '+ New Branch'}</span>
              </button>
            </div>
          )}

          {connection.connected && connection.user ? (
            <div className="flex items-center gap-2">
              <div
                data-testid="github-connected-user"
                className="flex items-center gap-2 rounded-lg border border-emerald-500/25 bg-emerald-500/10 px-2.5 py-1 text-[11px] text-emerald-300"
              >
                {connection.user.avatarUrl && (
                  <img
                    src={connection.user.avatarUrl}
                    alt={connection.user.login}
                    className="h-4 w-4 rounded-full"
                  />
                )}
                <span>@{connection.user.login}</span>
              </div>
              <button
                type="button"
                onClick={handleDisconnect}
                disabled={disconnecting}
                data-testid="github-disconnect-btn"
                className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-white/[0.08] bg-white/[0.04] px-2.5 py-1 text-[11px] text-[#c7cdd9] transition-colors hover:border-white/[0.16] hover:bg-white/[0.08] hover:text-white disabled:opacity-50"
              >
                <LogOut className="h-3 w-3" />
                <span>{disconnecting ? 'Signing out…' : 'Disconnect'}</span>
              </button>
            </div>
          ) : !staticMode && connection.configured ? (
            <button
              type="button"
              onClick={handleOAuthConnect}
              disabled={connecting}
              data-testid="github-connect-btn"
              className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-[#EDF2FC] px-3 py-1.5 text-[12px] font-medium text-[#090B0F] transition-all hover:bg-white active:scale-[0.98] disabled:opacity-50"
            >
              {connecting ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Github className="w-3.5 h-3.5" />
              )}
              <span>{connecting ? 'Connecting…' : 'Connect OAuth'}</span>
            </button>
          ) : (
            <span className="rounded-lg border border-indigo-400/25 bg-indigo-500/10 px-2.5 py-1 text-[11px] text-indigo-300">
              Pure-Browser HTTPS API
            </span>
          )}
        </div>

        {/* Direct Token Connect (always works on GitHub Pages + local) */}
        {!connection.connected && (
          <form
            onSubmit={handleTokenSubmit}
            className="rounded-xl border border-indigo-500/20 bg-indigo-500/[0.05] px-3.5 py-3 text-[11px] text-[#c7cdd9] space-y-2.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-medium text-[#f3f4f6]">
                <KeyRound className="h-3.5 w-3.5 text-indigo-300" />
                <span>Direct GitHub Token Connect (Private Repos, Commits &amp; PRs)</span>
              </div>
              <a
                href={CREATE_PAT_URL}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-[10.5px] text-indigo-300 hover:text-indigo-200 underline underline-offset-2"
              >
                <span>Create Fine-Grained Token</span>
                <ExternalLink className="h-2.5 w-2.5" />
              </a>
            </div>
            <p className="text-[#9aa3b4] leading-relaxed">
              Grant <code className="font-mono text-[#e5e7eb]">Contents: Read &amp; Write</code> and{' '}
              <code className="font-mono text-[#e5e7eb]">Pull requests: Read &amp; Write</code>. Your token stays inside this browser and talks directly to <code className="font-mono text-[#c7cdd9]">api.github.com</code> over CORS.
            </p>
            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                type="password"
                value={patInput}
                onChange={(e) => setPatInput(e.target.value)}
                data-testid="github-pat-input"
                aria-label="GitHub Personal Access Token"
                placeholder="github_pat_... or ghp_..."
                className="min-w-0 flex-1 rounded-md border border-[#262a35] bg-[#0d0e11] px-2.5 py-1.5 font-mono text-[11.5px] text-[#f3f4f6] placeholder-[#6b7280] focus:border-indigo-500/60 focus:outline-none"
              />
              <button
                type="submit"
                disabled={connecting || !patInput.trim()}
                data-testid="github-token-connect-btn"
                className="flex shrink-0 items-center justify-center gap-1.5 rounded-md bg-indigo-500 px-3 py-1.5 text-[11.5px] font-medium text-white transition-colors hover:bg-indigo-400 disabled:opacity-50 cursor-pointer"
              >
                {connecting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <KeyRound className="w-3.5 h-3.5" />}
                <span>{connecting ? 'Connecting…' : 'Connect GitHub'}</span>
              </button>
            </div>
            <label className="inline-flex items-center gap-2 text-[10.5px] text-[#8d94a3] cursor-pointer select-none">
              <input
                type="checkbox"
                checked={rememberToken}
                onChange={(e) => setRememberToken(e.target.checked)}
                className="rounded border-[#2d3342] bg-[#0d0e11]"
              />
              <span>Remember token in browser localStorage on this device</span>
            </label>
          </form>
        )}

        {/* OAuth 2.0 + PKCE Native Login Setup (optional CORS Worker shim for Static Sites) */}
        {!connection.connected && (
          <div
            data-testid="github-oauth-pkce-card"
            className="rounded-xl border border-white/[0.08] bg-white/[0.02] px-3.5 py-3 text-[11px] text-[#c7cdd9] space-y-2.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-medium text-[#f3f4f6]">
                <Github className="h-3.5 w-3.5 text-[#34D399]" />
                <span>Sign in with GitHub (OAuth / PKCE)</span>
              </div>
              <button
                type="button"
                onClick={() => setShowWorkerSnippet((v) => !v)}
                className="text-[10.5px] text-[#7DD3FC] hover:text-white underline underline-offset-2 cursor-pointer"
              >
                {showWorkerSnippet ? 'Hide Cloudflare Worker' : 'Why an exchange URL?'}
              </button>
            </div>
            <p className="text-[#8d94a3] leading-relaxed">
              Point to your GitHub OAuth App Client ID + lightweight CORS exchange endpoint (GitHub’s{' '}
              <code className="font-mono text-[#c7cdd9]">/login/oauth/access_token</code> blocks direct browser CORS without a secret relay).
            </p>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <input
                type="text"
                data-testid="github-oauth-client-id-input"
                value={oauthCfg.clientId}
                onChange={(e) => {
                  const next = { ...oauthCfg, clientId: e.target.value };
                  setOauthCfg(next);
                  saveGitHubOAuthConfig(next);
                }}
                aria-label="GitHub OAuth Client ID"
                placeholder="GitHub OAuth Client ID (Ov23li...)"
                className="rounded-md border border-[#262a35] bg-[#0d0e11] px-2.5 py-1.5 font-mono text-[11px] text-[#f3f4f6] placeholder-[#6b7280] focus:border-[#34D399]/60 focus:outline-none"
              />
              <input
                type="url"
                data-testid="github-oauth-exchange-url-input"
                value={oauthCfg.exchangeUrl}
                onChange={(e) => {
                  const next = { ...oauthCfg, exchangeUrl: e.target.value };
                  setOauthCfg(next);
                  saveGitHubOAuthConfig(next);
                }}
                aria-label="OAuth Token Exchange URL"
                placeholder="https://your-worker.workers.dev/exchange"
                className="rounded-md border border-[#262a35] bg-[#0d0e11] px-2.5 py-1.5 font-mono text-[11px] text-[#f3f4f6] placeholder-[#6b7280] focus:border-[#34D399]/60 focus:outline-none"
              />
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="truncate font-mono text-[10px] text-[#7A8499]">
                Callback: {typeof window !== 'undefined' ? `${window.location.origin}${window.location.pathname}` : '/'}
              </span>
              <button
                type="button"
                data-testid="github-pkce-login-btn"
                onClick={() => void handlePkceOAuthLogin()}
                className="flex items-center gap-1.5 rounded-md border border-[#34D399]/35 bg-[#34D399]/14 px-3 py-1.5 text-[11.5px] font-medium text-[#6EE7B7] transition-colors hover:bg-[#34D399]/24 hover:text-white cursor-pointer"
              >
                <Github className="h-3.5 w-3.5" />
                <span>Sign in with GitHub (PKCE)</span>
              </button>
            </div>
            {showWorkerSnippet && (
              <div className="space-y-1.5 rounded-lg border border-white/[0.08] bg-[#090B0F] p-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10px] text-[#9AA4B8]">
                    Cloudflare Worker (Free tier · zero secrets in browser)
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(GITHUB_OAUTH_CLOUDFLARE_WORKER_SNIPPET).catch(() => {});
                      setCopiedWorker(true);
                      setTimeout(() => setCopiedWorker(false), 1600);
                    }}
                    className="flex items-center gap-1 rounded border border-white/[0.1] bg-white/[0.05] px-2 py-0.5 text-[10px] text-[#DCE4F4] hover:text-white cursor-pointer"
                  >
                    {copiedWorker ? <Check className="h-3 w-3 text-[#34D399]" /> : <Copy className="h-3 w-3" />}
                    <span>{copiedWorker ? 'Copied' : 'Copy Worker'}</span>
                  </button>
                </div>
                <pre className="max-h-40 overflow-auto font-mono text-[10px] leading-relaxed text-[#B8C4DA]">
                  {GITHUB_OAUTH_CLOUDFLARE_WORKER_SNIPPET}
                </pre>
              </div>
            )}
          </div>
        )}

        {/* Public Repository Quick Import */}
        <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] px-3.5 py-3 text-[11px] text-[#c7cdd9] space-y-2">
          <div className="font-medium text-[#f3f4f6]">
            Quick Import Public Repository (No Token Needed for Public Reads)
          </div>
          <div className="flex flex-col gap-2 sm:flex-row">
            <input
              type="text"
              value={publicRepoInput}
              onChange={(e) => setPublicRepoInput(e.target.value)}
              data-testid="github-public-repo-input"
              aria-label="Public GitHub repository owner/repo"
              placeholder="casey-allard/R4"
              className="min-w-0 flex-1 rounded-md border border-[#262a35] bg-[#0d0e11] px-2.5 py-1.5 font-mono text-[11.5px] text-[#f3f4f6] placeholder-[#6b7280] focus:border-indigo-500/60 focus:outline-none"
            />
            <input
              type="text"
              value={publicBranchInput}
              onChange={(e) => setPublicBranchInput(e.target.value)}
              aria-label="Optional branch"
              placeholder="branch (default)"
              className="w-full sm:w-36 rounded-md border border-[#262a35] bg-[#0d0e11] px-2.5 py-1.5 font-mono text-[11.5px] text-[#f3f4f6] placeholder-[#6b7280] focus:border-indigo-500/60 focus:outline-none"
            />
            <button
              type="button"
              onClick={() => void handlePull(publicRepoInput, publicBranchInput)}
              disabled={pullingRepo !== null || !publicRepoInput.trim()}
              data-testid="github-public-import-btn"
              className="flex shrink-0 items-center justify-center gap-1.5 rounded-md bg-[#EDF2FC] px-3 py-1.5 text-[11.5px] font-medium text-[#090B0F] transition-colors hover:bg-white disabled:opacity-50 cursor-pointer"
            >
              {pullingRepo === publicRepoInput.trim() ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <GitPullRequestArrow className="w-3.5 h-3.5" />
              )}
              <span>{pullingRepo === publicRepoInput.trim() ? 'Importing…' : 'Import into Workspace'}</span>
            </button>
          </div>
        </div>

        {!staticMode && !connection.configured && !connection.connected && (
          <div className="rounded-md border border-white/[0.06] bg-[#101218] px-3 py-2 text-[10.5px] text-[#8d94a3] space-y-1.5">
            <div>Optional server OAuth callback URL (if hosting with backend proxy):</div>
            <div className="flex items-center gap-2 rounded border border-[#222632] bg-[#0d0e11]/80 px-2.5 py-1 font-mono text-[10px] text-[#d5dae6]">
              <span className="truncate flex-1" data-testid="github-callback-url">
                {displayCallbackUrl}
              </span>
              <button
                type="button"
                onClick={handleCopyCallback}
                className="flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#1b1f29] hover:bg-[#252a36] text-[#d5dae6] cursor-pointer shrink-0"
              >
                {copiedCallback ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                <span>{copiedCallback ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[11.5px] text-rose-300"
          >
            {error}
          </div>
        )}
        {notice && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-emerald-500/25 bg-emerald-500/10 px-3 py-2 text-[11.5px] text-emerald-300">
            <span>{notice}</span>
            {noticeUrl && (
              <a
                href={noticeUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 font-mono text-[11px] text-emerald-200 underline underline-offset-2 hover:text-white"
              >
                <span>Open on GitHub</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>
        )}
      </div>

      {/* Active Workspace Repo: Branch Switcher, Real Diff Status, Atomic Push & PR */}
      {connection.activeRepo && (
        <div className="rounded-lg border border-[#22252d] bg-[#12141a] p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 text-[12px] text-[#f3f4f6] font-medium">
              <GitBranch className="w-3.5 h-3.5 text-indigo-400" />
              <span>{connection.activeRepo.repo}</span>
              {branches.length > 0 ? (
                <select
                  aria-label="Active branch"
                  value={selectedPullBranch || connection.activeRepo.branch}
                  onChange={(e) => setSelectedPullBranch(e.target.value)}
                  className="rounded bg-[#1b1f29] border border-[#2a2f3a] px-1.5 py-0.5 font-mono text-[10.5px] text-[#d5dae6] focus:outline-none"
                >
                  {!branches.some((b) => b.name === connection.activeRepo?.branch) && (
                    <option value={connection.activeRepo.branch}>{connection.activeRepo.branch}</option>
                  )}
                  {branches.map((b) => (
                    <option key={b.name} value={b.name}>
                      {b.name}
                    </option>
                  ))}
                </select>
              ) : (
                <span className="px-1.5 py-0.5 rounded bg-[#1b1f29] border border-[#2a2f3a] font-mono text-[10px] text-[#aeb4c2]">
                  {connection.activeRepo.branch}
                </span>
              )}
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() =>
                  handlePull(
                    connection.activeRepo!.repo,
                    selectedPullBranch || connection.activeRepo!.branch,
                  )
                }
                disabled={pullingRepo !== null}
                className="flex items-center gap-1 px-2 py-1 rounded border border-[#2a2f3a] bg-[#161922] text-[11px] text-[#c7cdd9] hover:text-white cursor-pointer disabled:opacity-50"
              >
                <GitPullRequestArrow className="w-3 h-3" />
                <span>Pull Latest</span>
              </button>
              <button
                type="button"
                onClick={() => void loadGitStatus()}
                disabled={loadingGitStatus}
                className="p-1 rounded border border-[#2a2f3a] bg-[#161922] text-[#8d94a3] hover:text-white cursor-pointer"
                title="Refresh git status"
              >
                <RefreshCw className={`w-3 h-3 ${loadingGitStatus ? 'animate-spin' : ''}`} />
              </button>
                <button
                  type="button"
                  onClick={() => void loadActivePullRequests()}
                  disabled={loadingPrs}
                  className="px-2 py-1 rounded border border-[#2a2f3a] bg-[#161922] text-[10.5px] text-[#8d94a3] hover:text-white cursor-pointer"
                  title="Refresh Pull Requests"
                >
                  PRs ({openPrs.length})
                </button>
              </div>
            </div>

          {(hasBrowserToken || !staticMode) && (
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                data-testid="github-new-branch-input"
                value={newBranchName}
                onChange={(e) => setNewBranchName(e.target.value)}
                placeholder="New remote branch (e.g. feat/studio-ui)"
                className="min-w-0 flex-1 rounded-md border border-[#262a35] bg-[#0d0e11] px-2.5 py-1 font-mono text-[11px] text-[#f3f4f6] placeholder-[#6b7280] focus:border-indigo-500/60 focus:outline-none"
              />
              <button
                type="button"
                data-testid="github-create-branch-btn"
                disabled={creatingBranch || !newBranchName.trim()}
                onClick={() => void handleCreateNewBranch()}
                className="flex shrink-0 items-center gap-1 rounded-md border border-[#2a2f3a] bg-[#161922] px-2.5 py-1 text-[11px] text-[#DCE4F5] hover:text-white cursor-pointer disabled:opacity-45"
              >
                <GitBranch className="h-3 w-3 text-[#38BDF8]" />
                <span>{creatingBranch ? 'Creating…' : '+ New Branch'}</span>
              </button>
            </div>
          )}

          <div className="text-[11px] text-[#8d94a3]">
            {gitChanges.length === 0 ? (
              <span>
                Working tree clean in <code className="font-mono text-[#c7cdd9]">{connection.activeRepo.dir}/</code>{' '}
                (scratchpad files in <code className="font-mono text-[#c7cdd9]">.scratch/</code> are automatically excluded).
              </span>
            ) : (
              <div className="space-y-1">
                <div className="text-amber-300 font-medium">
                  {gitChanges.length} uncommitted change{gitChanges.length === 1 ? '' : 's'} ready to commit:
                </div>
                <div className="max-h-28 overflow-y-auto rounded bg-[#0d0e11] border border-[#1e212a] p-2 font-mono text-[10.5px] space-y-0.5">
                  {gitChanges.slice(0, 30).map((ch, idx) => (
                    <div key={`${ch.path}-${idx}`} className="flex items-center gap-2 text-[#c7cdd9]">
                      <span
                        className={`w-4 shrink-0 font-semibold ${
                          ch.status === 'A'
                            ? 'text-emerald-400'
                            : ch.status === 'D'
                              ? 'text-rose-400'
                              : 'text-amber-300'
                        }`}
                      >
                        {ch.status}
                      </span>
                      <span className="truncate">{ch.path}</span>
                    </div>
                  ))}
                  {gitChanges.length > 30 && (
                    <div className="text-[#6b7280]">…and {gitChanges.length - 30} more files</div>
                  )}
                </div>
              </div>
            )}
          </div>

          <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
            <input
              type="text"
              value={targetPushBranch}
              onChange={(e) => setTargetPushBranch(e.target.value)}
              aria-label="Target push branch"
              placeholder="target branch (new or existing)"
              className="w-full sm:w-44 px-2.5 py-1.5 rounded-md border border-[#262a35] bg-[#0d0e11] font-mono text-[11.5px] text-[#f3f4f6] placeholder-[#6b7280] focus:outline-none focus:border-indigo-500/60"
            />
            <div className="relative flex-1">
              <GitCommitHorizontal className="w-3.5 h-3.5 text-[#6b7280] absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={commitMessage}
                onChange={(e) => setCommitMessage(e.target.value)}
                placeholder="Commit message (e.g. Fix Hopf step edge case)"
                className="w-full pl-8 pr-2.5 py-1.5 rounded-md border border-[#262a35] bg-[#0d0e11] text-[12px] text-[#f3f4f6] placeholder-[#6b7280] focus:outline-none focus:border-indigo-500/60"
              />
            </div>
            <button
              type="button"
              onClick={handlePush}
              disabled={pushing || !commitMessage.trim() || (!hasBrowserToken && staticMode)}
              title={!hasBrowserToken && staticMode ? 'Connect a GitHub token above to commit and push' : undefined}
              className="flex shrink-0 items-center justify-center gap-1.5 px-3 py-1.5 rounded-md bg-indigo-500 hover:bg-indigo-400 text-white text-[12px] font-medium cursor-pointer disabled:opacity-50"
            >
              {pushing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Upload className="w-3.5 h-3.5" />}
              <span>{pushing ? 'Pushing…' : 'Commit & Push'}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setPrHead((prev) => prev || targetPushBranch || connection.activeRepo?.branch || '');
                setShowPrForm((v) => !v);
              }}
              className="flex shrink-0 items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-md border border-[#2a2f3a] bg-[#161922] hover:bg-[#1f2431] text-[11.5px] text-[#d5dae6] cursor-pointer"
            >
              <GitPullRequest className="w-3.5 h-3.5 text-emerald-400" />
              <span>Open PR</span>
            </button>
          </div>

          {showPrForm && (
            <form
              onSubmit={handleOpenPr}
              className="rounded-md border border-[#232836] bg-[#0d0f14] p-3 space-y-2.5 text-[11.5px]"
            >
              <div className="font-medium text-[#e5e7eb]">Create Pull Request on {connection.activeRepo.repo}</div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <input
                  type="text"
                  value={prHead}
                  onChange={(e) => setPrHead(e.target.value)}
                  placeholder="head branch (e.g. feat/studio-fix)"
                  className="px-2.5 py-1.5 rounded border border-[#262a35] bg-[#0a0c10] font-mono text-[11px] text-[#f3f4f6]"
                />
                <input
                  type="text"
                  value={prBase}
                  onChange={(e) => setPrBase(e.target.value)}
                  placeholder="base branch (e.g. main)"
                  className="px-2.5 py-1.5 rounded border border-[#262a35] bg-[#0a0c10] font-mono text-[11px] text-[#f3f4f6]"
                />
              </div>
              <input
                type="text"
                value={prTitle}
                onChange={(e) => setPrTitle(e.target.value)}
                placeholder="PR Title"
                className="w-full px-2.5 py-1.5 rounded border border-[#262a35] bg-[#0a0c10] text-[12px] text-[#f3f4f6]"
              />
              <textarea
                rows={2}
                value={prBody}
                onChange={(e) => setPrBody(e.target.value)}
                placeholder="PR description / test summary…"
                className="w-full px-2.5 py-1.5 rounded border border-[#262a35] bg-[#0a0c10] text-[11.5px] text-[#e5e7eb]"
              />
              <div className="flex items-center justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowPrForm(false)}
                  className="px-2.5 py-1 rounded border border-[#2a2f3a] text-[#9ca3af] hover:text-white cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={creatingPr || !prTitle.trim() || !prHead.trim() || (!hasBrowserToken && staticMode)}
                  className="flex items-center gap-1.5 px-3 py-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-medium cursor-pointer disabled:opacity-50"
                >
                  {creatingPr ? <Loader2 className="w-3 h-3 animate-spin" /> : <GitPullRequest className="w-3 h-3" />}
                  <span>{creatingPr ? 'Creating…' : 'Create Pull Request'}</span>
                </button>
              </div>
            </form>
          )}

          {/* Open Pull Requests + 1-Click Squash/Merge */}
          <div
            data-testid="github-open-prs-section"
            className="space-y-2 border-t border-white/[0.06] pt-3"
          >
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-[#DCE4F5]">
                Open Pull Requests ({openPrs.length})
              </span>
              <button
                type="button"
                onClick={() => void loadActivePullRequests()}
                disabled={loadingPrs}
                className="flex items-center gap-1 text-[10.5px] text-[#8d94a3] hover:text-white cursor-pointer"
              >
                <RefreshCw className={`h-3 w-3 ${loadingPrs ? 'animate-spin' : ''}`} />
                <span>Refresh</span>
              </button>
            </div>
            {openPrs.length === 0 ? (
              <div className="text-[11px] text-[#6E788E]">
                No open Pull Requests on {connection.activeRepo.repo}.
              </div>
            ) : (
              <div className="max-h-44 space-y-1.5 overflow-y-auto">
                {openPrs.map((pr) => (
                  <div
                    key={pr.number}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#1f2430] bg-[#0d0e11] px-2.5 py-1.5 text-[11px]"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <a
                          href={pr.htmlUrl}
                          target="_blank"
                          rel="noreferrer"
                          className="truncate font-medium text-[#E6ECF8] hover:text-[#7DD3FC] hover:underline"
                        >
                          #{pr.number} {pr.title}
                        </a>
                        {pr.draft && (
                          <span className="rounded bg-white/[0.07] px-1 py-0.2 font-mono text-[9.5px] text-[#9AA4B8]">
                            draft
                          </span>
                        )}
                      </div>
                      <div className="font-mono text-[10px] text-[#7A8499]">
                        {pr.head} → {pr.base} · @{pr.author}
                      </div>
                    </div>
                    {(hasBrowserToken || !staticMode) && (
                      <div className="flex shrink-0 items-center gap-1">
                        <button
                          type="button"
                          disabled={mergingPrNumber !== null || pr.draft}
                          onClick={() => void handleMergePr(pr.number, 'squash')}
                          className="rounded border border-emerald-500/30 bg-emerald-500/14 px-2 py-0.5 text-[10.5px] font-medium text-[#6EE7B7] hover:bg-emerald-500/24 hover:text-white cursor-pointer disabled:opacity-40"
                        >
                          {mergingPrNumber === pr.number ? 'Merging…' : 'Squash & Merge'}
                        </button>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Authenticated Repository Picker */}
      {connection.connected && (
        <div className="rounded-lg border border-[#22252d] bg-[#12141a] p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="text-[12px] font-medium text-[#f3f4f6]">
              Your GitHub Repositories
            </div>
            <button
              type="button"
              onClick={() => void loadRepos()}
              disabled={loadingRepos}
              className="flex items-center gap-1 text-[11px] text-[#8d94a3] hover:text-white cursor-pointer"
            >
              <RefreshCw className={`w-3 h-3 ${loadingRepos ? 'animate-spin' : ''}`} />
              <span>Refresh</span>
            </button>
          </div>

          <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
            <input
              type="text"
              value={manualRepo}
              onChange={(e) => setManualRepo(e.target.value)}
              placeholder="owner/repo (pull any accessible repo)"
              className="flex-1 px-2.5 py-1.5 rounded-md border border-[#262a35] bg-[#0d0e11] text-[12px] text-[#f3f4f6] placeholder-[#6b7280] focus:outline-none focus:border-indigo-500/60"
            />
            <input
              type="text"
              value={manualBranch}
              onChange={(e) => setManualBranch(e.target.value)}
              placeholder="branch (optional)"
              className="w-full sm:w-36 px-2.5 py-1.5 rounded-md border border-[#262a35] bg-[#0d0e11] font-mono text-[11.5px] text-[#f3f4f6] placeholder-[#6b7280] focus:outline-none focus:border-indigo-500/60"
            />
            <button
              type="button"
              onClick={() => handlePull(manualRepo, manualBranch)}
              disabled={!manualRepo.trim() || pullingRepo !== null}
              className="px-3 py-1.5 rounded-md border border-[#2a2f3a] bg-[#1a1d26] hover:bg-[#232734] text-[12px] text-[#f3f4f6] cursor-pointer disabled:opacity-50"
            >
              {pullingRepo === manualRepo.trim() ? 'Pulling…' : 'Pull'}
            </button>
          </div>

          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[#6b7280] absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={repoQuery}
              onChange={(e) => setRepoQuery(e.target.value)}
              placeholder="Filter your GitHub repositories…"
              className="w-full pl-8 pr-2.5 py-1.5 rounded-md border border-[#22252d] bg-[#0d0e11] text-[11.5px] text-[#e5e7eb] placeholder-[#6b7280] focus:outline-none focus:border-[#383e4f]"
            />
          </div>

          <div className="max-h-52 overflow-y-auto divide-y divide-[#1d2028] rounded-md border border-[#1e212a] bg-[#0d0e11]">
            {loadingRepos && repos.length === 0 ? (
              <div className="p-4 text-center text-[11.5px] text-[#8d94a3]">
                Loading repositories…
              </div>
            ) : filteredRepos.length === 0 ? (
              <div className="p-4 text-center text-[11.5px] text-[#8d94a3]">
                No matching repositories found.
              </div>
            ) : (
              filteredRepos.map((repo) => (
                <div
                  key={repo.fullName}
                  className="flex items-center justify-between gap-3 px-3 py-2 hover:bg-[#141720]"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 text-[12px] text-[#e5e7eb] font-medium truncate">
                      {repo.private && <Lock className="w-3 h-3 text-amber-400 shrink-0" />}
                      <span className="truncate">{repo.fullName}</span>
                      <span className="text-[10px] font-mono text-[#6b7280]">
                        {repo.defaultBranch}
                      </span>
                    </div>
                    {repo.description && (
                      <div className="text-[10.5px] text-[#8d94a3] truncate">
                        {repo.description}
                      </div>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => handlePull(repo.fullName, repo.defaultBranch)}
                    disabled={pullingRepo !== null}
                    className="shrink-0 px-2.5 py-1 rounded border border-[#2a2f3a] bg-[#161922] hover:bg-[#212533] text-[11px] text-[#d5dae6] cursor-pointer disabled:opacity-50"
                  >
                    {pullingRepo === repo.fullName ? 'Pulling…' : 'Pull'}
                  </button>
                </div>
              ))
            )}
          </div>
        </div>
      )}

      <div className="rounded-lg border border-[#1e212a] bg-[#101218] px-3.5 py-2.5 text-[11px] text-[#8d94a3] leading-relaxed">
        <span className="text-[#d5dae6] font-medium">Agent Access:</span> Every loaded model gets real{' '}
        <code className="font-mono text-[#c7cdd9]">github_pull</code>,{' '}
        <code className="font-mono text-[#c7cdd9]">github_status</code>,{' '}
        <code className="font-mono text-[#c7cdd9]">github_create_branch</code>,{' '}
        <code className="font-mono text-[#c7cdd9]">github_push</code>,{' '}
        <code className="font-mono text-[#c7cdd9]">github_list_prs</code>,{' '}
        <code className="font-mono text-[#c7cdd9]">github_create_pr</code>,{' '}
        <code className="font-mono text-[#c7cdd9]">github_merge_pr</code>, and{' '}
        <code className="font-mono text-[#c7cdd9]">python_exec</code> tools to branch, edit, test, commit, open PRs, and merge directly from the browser.
      </div>
    </div>
  );
};
