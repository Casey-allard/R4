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
    <div className="space-y-4 pb-6">
      <div className="space-y-3 rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] text-[var(--studio-text-primary)]">
              <Github className="h-4 w-4" />
            </div>
            <div>
              <div className="text-[13px] font-medium text-[var(--studio-text-primary)]">
                GitHub Direct Connect &amp; Workspace Sync
              </div>
              <div className="text-[11px] text-[var(--studio-text-muted)]">
                Pure-browser GitHub REST &amp; Git Data sync directly into IndexedDB + Linux{' '}
                <code className="font-mono text-[var(--studio-text-secondary)]">/workspace</code>. Zero backend proxy required.
              </div>
            </div>
          </div>

          {connection.connected && connection.user ? (
            <div className="flex items-center gap-2">
              <div
                data-testid="github-connected-user"
                className="flex items-center gap-2 rounded-lg border border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] px-2.5 py-1 text-[11px] text-[var(--studio-success-text)]"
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
                className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1 text-[11px] text-[var(--studio-text-secondary)] transition-colors hover:border-[var(--studio-border-strong)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] disabled:opacity-50"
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
              className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--studio-accent)] px-3 py-1.5 text-[12px] font-medium text-[var(--studio-text-on-accent)] transition-all hover:brightness-110 active:scale-[0.98] disabled:opacity-50"
            >
              {connecting ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Github className="h-3.5 w-3.5" />
              )}
              <span>{connecting ? 'Connecting…' : 'Connect OAuth'}</span>
            </button>
          ) : (
            <span className="rounded-lg border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-2.5 py-1 text-[11px] text-[var(--studio-accent-text)]">
              Pure-Browser HTTPS API
            </span>
          )}
        </div>

        {/* Direct Token Connect (always works on GitHub Pages + local) */}
        {!connection.connected && (
          <form
            onSubmit={handleTokenSubmit}
            className="space-y-2.5 rounded-xl border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-3.5 py-3 text-[11px] text-[var(--studio-text-secondary)]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-medium text-[var(--studio-text-primary)]">
                <KeyRound className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
                <span>Direct GitHub Token Connect (Private Repos, Commits &amp; PRs)</span>
              </div>
              <a
                href={CREATE_PAT_URL}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-[10.5px] text-[var(--studio-accent-text)] underline underline-offset-2 hover:brightness-110"
              >
                <span>Create Fine-Grained Token</span>
                <ExternalLink className="h-2.5 w-2.5" />
              </a>
            </div>
            <p className="leading-relaxed text-[var(--studio-text-secondary)]">
              Grant <code className="font-mono text-[var(--studio-text-primary)]">Contents: Read &amp; Write</code> and{' '}
              <code className="font-mono text-[var(--studio-text-primary)]">Pull requests: Read &amp; Write</code>. Your token stays inside this browser and talks directly to{' '}
              <code className="font-mono text-[var(--studio-text-primary)]">api.github.com</code> over CORS.
            </p>
            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                type="password"
                value={patInput}
                onChange={(e) => setPatInput(e.target.value)}
                data-testid="github-pat-input"
                aria-label="GitHub Personal Access Token"
                placeholder="github_pat_... or ghp_..."
                className="min-w-0 flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 font-mono text-[11.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
              <button
                type="submit"
                disabled={connecting || !patInput.trim()}
                data-testid="github-token-connect-btn"
                className="flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-[var(--studio-accent)] px-3 py-1.5 text-[11.5px] font-medium text-[var(--studio-text-on-accent)] transition-all hover:brightness-110 disabled:opacity-50 cursor-pointer"
              >
                {connecting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <KeyRound className="h-3.5 w-3.5" />}
                <span>{connecting ? 'Connecting…' : 'Connect GitHub'}</span>
              </button>
            </div>
            <label className="inline-flex cursor-pointer select-none items-center gap-2 text-[10.5px] text-[var(--studio-text-muted)]">
              <input
                type="checkbox"
                checked={rememberToken}
                onChange={(e) => setRememberToken(e.target.checked)}
                className="rounded border-[var(--studio-border)] bg-[var(--studio-bg-input)] accent-[var(--studio-accent)]"
              />
              <span>Remember token in browser localStorage on this device</span>
            </label>
          </form>
        )}

        {/* OAuth 2.0 + PKCE Native Login Setup (optional CORS Worker shim for Static Sites) */}
        {!connection.connected && (
          <div
            data-testid="github-oauth-pkce-card"
            className="space-y-2.5 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3.5 py-3 text-[11px] text-[var(--studio-text-secondary)]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-medium text-[var(--studio-text-primary)]">
                <Github className="h-3.5 w-3.5 text-[var(--studio-success)]" />
                <span>Sign in with GitHub (OAuth / PKCE)</span>
              </div>
              <button
                type="button"
                onClick={() => setShowWorkerSnippet((v) => !v)}
                className="cursor-pointer text-[10.5px] text-[var(--studio-accent-text)] underline underline-offset-2 hover:text-[var(--studio-text-primary)]"
              >
                {showWorkerSnippet ? 'Hide Cloudflare Worker' : 'Why an exchange URL?'}
              </button>
            </div>
            <p className="leading-relaxed text-[var(--studio-text-muted)]">
              Point to your GitHub OAuth App Client ID + lightweight CORS exchange endpoint (GitHub’s{' '}
              <code className="font-mono text-[var(--studio-text-secondary)]">/login/oauth/access_token</code> blocks direct browser CORS without a secret relay).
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
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-success-border)] focus:outline-none"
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
                className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-success-border)] focus:outline-none"
              />
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="truncate font-mono text-[10px] text-[var(--studio-text-muted)]">
                Callback: {typeof window !== 'undefined' ? `${window.location.origin}${window.location.pathname}` : '/'}
              </span>
              <button
                type="button"
                data-testid="github-pkce-login-btn"
                onClick={() => void handlePkceOAuthLogin()}
                className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] px-3 py-1.5 text-[11.5px] font-medium text-[var(--studio-success-text)] transition-colors hover:brightness-110"
              >
                <Github className="h-3.5 w-3.5" />
                <span>Sign in with GitHub (PKCE)</span>
              </button>
            </div>
            {showWorkerSnippet && (
              <div className="space-y-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] p-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10px] text-[var(--studio-text-muted)]">
                    Cloudflare Worker (Free tier · zero secrets in browser)
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(GITHUB_OAUTH_CLOUDFLARE_WORKER_SNIPPET).catch(() => {});
                      setCopiedWorker(true);
                      setTimeout(() => setCopiedWorker(false), 1600);
                    }}
                    className="flex cursor-pointer items-center gap-1 rounded border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2 py-0.5 text-[10px] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]"
                  >
                    {copiedWorker ? <Check className="h-3 w-3 text-[var(--studio-success)]" /> : <Copy className="h-3 w-3" />}
                    <span>{copiedWorker ? 'Copied' : 'Copy Worker'}</span>
                  </button>
                </div>
                <pre className="max-h-40 overflow-auto font-mono text-[10px] leading-relaxed text-[var(--studio-text-secondary)]">
                  {GITHUB_OAUTH_CLOUDFLARE_WORKER_SNIPPET}
                </pre>
              </div>
            )}
          </div>
        )}

        {/* Public Repository Quick Import */}
        <div className="space-y-2 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3.5 py-3 text-[11px] text-[var(--studio-text-secondary)]">
          <div className="font-medium text-[var(--studio-text-primary)]">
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
              className="min-w-0 flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 font-mono text-[11.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
            />
            <input
              type="text"
              value={publicBranchInput}
              onChange={(e) => setPublicBranchInput(e.target.value)}
              aria-label="Optional branch"
              placeholder="branch (default)"
              className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 font-mono text-[11.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none sm:w-36"
            />
            <button
              type="button"
              onClick={() => void handlePull(publicRepoInput, publicBranchInput)}
              disabled={pullingRepo !== null || !publicRepoInput.trim()}
              data-testid="github-public-import-btn"
              className="flex shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-lg bg-[var(--studio-cta-bg)] px-3 py-1.5 text-[11.5px] font-medium text-[var(--studio-cta-fg)] transition-opacity hover:opacity-90 disabled:opacity-50"
            >
              {pullingRepo === publicRepoInput.trim() ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <GitPullRequestArrow className="h-3.5 w-3.5" />
              )}
              <span>{pullingRepo === publicRepoInput.trim() ? 'Importing…' : 'Import into Workspace'}</span>
            </button>
          </div>
        </div>

        {!staticMode && !connection.configured && !connection.connected && (
          <div className="space-y-1.5 rounded-lg border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-3 py-2 text-[10.5px] text-[var(--studio-text-muted)]">
            <div>Optional server OAuth callback URL (if hosting with backend proxy):</div>
            <div className="flex items-center gap-2 rounded border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1 font-mono text-[10px] text-[var(--studio-text-primary)]">
              <span className="flex-1 truncate" data-testid="github-callback-url">
                {displayCallbackUrl}
              </span>
              <button
                type="button"
                onClick={handleCopyCallback}
                className="flex shrink-0 cursor-pointer items-center gap-1 rounded bg-[var(--studio-bg-card)] px-1.5 py-0.5 text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)]"
              >
                {copiedCallback ? <Check className="h-3 w-3 text-[var(--studio-success)]" /> : <Copy className="h-3 w-3" />}
                <span>{copiedCallback ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="rounded-lg border border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] px-3 py-2 text-[11.5px] text-[var(--studio-danger-text)]"
          >
            {error}
          </div>
        )}
        {notice && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] px-3 py-2 text-[11.5px] text-[var(--studio-success-text)]">
            <span>{notice}</span>
            {noticeUrl && (
              <a
                href={noticeUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--studio-success-text)] underline underline-offset-2 hover:brightness-110"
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
        <div className="space-y-3 rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 text-[12px] font-medium text-[var(--studio-text-primary)]">
              <GitBranch className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
              <span>{connection.activeRepo.repo}</span>
              {branches.length > 0 ? (
                <select
                  aria-label="Active branch"
                  value={selectedPullBranch || connection.activeRepo.branch}
                  onChange={(e) => setSelectedPullBranch(e.target.value)}
                  className="rounded border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--studio-text-primary)] focus:outline-none"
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
                <span className="rounded border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--studio-text-secondary)]">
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
                className="flex cursor-pointer items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2 py-1 text-[11px] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)] disabled:opacity-50"
              >
                <GitPullRequestArrow className="h-3 w-3" />
                <span>Pull Latest</span>
              </button>
              <button
                type="button"
                onClick={() => void loadGitStatus()}
                disabled={loadingGitStatus}
                className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-1 text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]"
                title="Refresh git status"
              >
                <RefreshCw className={`h-3 w-3 ${loadingGitStatus ? 'animate-spin' : ''}`} />
              </button>
              <button
                type="button"
                onClick={() => void loadActivePullRequests()}
                disabled={loadingPrs}
                className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2 py-1 text-[10.5px] text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]"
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
                className="min-w-0 flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1 font-mono text-[11px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
              <button
                type="button"
                data-testid="github-create-branch-btn"
                disabled={creatingBranch || !newBranchName.trim()}
                onClick={() => void handleCreateNewBranch()}
                className="flex shrink-0 cursor-pointer items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1 text-[11px] text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] disabled:opacity-45"
              >
                <GitBranch className="h-3 w-3 text-[var(--studio-accent-text)]" />
                <span>{creatingBranch ? 'Creating…' : '+ New Branch'}</span>
              </button>
            </div>
          )}

          <div className="text-[11px] text-[var(--studio-text-muted)]">
            {gitChanges.length === 0 ? (
              <span>
                Working tree clean in{' '}
                <code className="font-mono text-[var(--studio-text-secondary)]">
                  {connection.activeRepo.dir}/
                </code>{' '}
                (scratchpad files in{' '}
                <code className="font-mono text-[var(--studio-text-secondary)]">.scratch/</code> are automatically excluded).
              </span>
            ) : (
              <div className="space-y-1">
                <div className="font-medium text-[var(--studio-warning-text)]">
                  {gitChanges.length} uncommitted change{gitChanges.length === 1 ? '' : 's'} ready to commit:
                </div>
                <div className="max-h-28 space-y-0.5 overflow-y-auto rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] p-2 font-mono text-[10.5px]">
                  {gitChanges.slice(0, 30).map((ch, idx) => (
                    <div
                      key={`${ch.path}-${idx}`}
                      className="flex items-center gap-2 text-[var(--studio-text-secondary)]"
                    >
                      <span
                        className={`w-4 shrink-0 font-semibold ${
                          ch.status === 'A'
                            ? 'text-[var(--studio-success-text)]'
                            : ch.status === 'D'
                              ? 'text-[var(--studio-danger-text)]'
                              : 'text-[var(--studio-warning-text)]'
                        }`}
                      >
                        {ch.status}
                      </span>
                      <span className="truncate">{ch.path}</span>
                    </div>
                  ))}
                  {gitChanges.length > 30 && (
                    <div className="text-[var(--studio-text-muted)]">
                      …and {gitChanges.length - 30} more files
                    </div>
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
              className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 font-mono text-[11.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none sm:w-44"
            />
            <div className="relative flex-1">
              <GitCommitHorizontal className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--studio-text-muted)]" />
              <input
                type="text"
                value={commitMessage}
                onChange={(e) => setCommitMessage(e.target.value)}
                placeholder="Commit message (e.g. Fix Hopf step edge case)"
                className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] py-1.5 pl-8 pr-2.5 text-[12px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
              />
            </div>
            <button
              type="button"
              onClick={handlePush}
              disabled={pushing || !commitMessage.trim() || (!hasBrowserToken && staticMode)}
              title={!hasBrowserToken && staticMode ? 'Connect a GitHub token above to commit and push' : undefined}
              className="flex shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-lg bg-[var(--studio-accent)] px-3 py-1.5 text-[12px] font-medium text-[var(--studio-text-on-accent)] hover:brightness-110 disabled:opacity-50"
            >
              {pushing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Upload className="h-3.5 w-3.5" />}
              <span>{pushing ? 'Pushing…' : 'Commit & Push'}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setPrHead((prev) => prev || targetPushBranch || connection.activeRepo?.branch || '');
                setShowPrForm((v) => !v);
              }}
              className="flex shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1.5 text-[11.5px] text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)]"
            >
              <GitPullRequest className="h-3.5 w-3.5 text-[var(--studio-success)]" />
              <span>Open PR</span>
            </button>
          </div>

          {showPrForm && (
            <form
              onSubmit={handleOpenPr}
              className="space-y-2.5 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-3 text-[11.5px]"
            >
              <div className="font-medium text-[var(--studio-text-primary)]">
                Create Pull Request on {connection.activeRepo.repo}
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <input
                  type="text"
                  value={prHead}
                  onChange={(e) => setPrHead(e.target.value)}
                  placeholder="head branch (e.g. feat/studio-fix)"
                  className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)]"
                />
                <input
                  type="text"
                  value={prBase}
                  onChange={(e) => setPrBase(e.target.value)}
                  placeholder="base branch (e.g. main)"
                  className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)]"
                />
              </div>
              <input
                type="text"
                value={prTitle}
                onChange={(e) => setPrTitle(e.target.value)}
                placeholder="PR Title"
                className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 text-[12px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)]"
              />
              <textarea
                rows={2}
                value={prBody}
                onChange={(e) => setPrBody(e.target.value)}
                placeholder="PR description / test summary…"
                className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 text-[11.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)]"
              />
              <div className="flex items-center justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowPrForm(false)}
                  className="cursor-pointer rounded-lg border border-[var(--studio-border)] px-2.5 py-1 text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)]"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={creatingPr || !prTitle.trim() || !prHead.trim() || (!hasBrowserToken && staticMode)}
                  className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--studio-success)] px-3 py-1 font-medium text-[var(--studio-text-on-accent)] hover:brightness-110 disabled:opacity-50"
                >
                  {creatingPr ? <Loader2 className="h-3 w-3 animate-spin" /> : <GitPullRequest className="h-3 w-3" />}
                  <span>{creatingPr ? 'Creating…' : 'Create Pull Request'}</span>
                </button>
              </div>
            </form>
          )}

          {/* Open Pull Requests + 1-Click Squash/Merge */}
          <div
            data-testid="github-open-prs-section"
            className="space-y-2 border-t border-[var(--studio-border-hairline)] pt-3"
          >
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-[var(--studio-text-primary)]">
                Open Pull Requests ({openPrs.length})
              </span>
              <button
                type="button"
                onClick={() => void loadActivePullRequests()}
                disabled={loadingPrs}
                className="flex cursor-pointer items-center gap-1 text-[10.5px] text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]"
              >
                <RefreshCw className={`h-3 w-3 ${loadingPrs ? 'animate-spin' : ''}`} />
                <span>Refresh</span>
              </button>
            </div>
            {openPrs.length === 0 ? (
              <div className="text-[11px] text-[var(--studio-text-muted)]">
                No open Pull Requests on {connection.activeRepo.repo}.
              </div>
            ) : (
              <div className="max-h-44 space-y-1.5 overflow-y-auto">
                {openPrs.map((pr) => (
                  <div
                    key={pr.number}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1.5 text-[11px]"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <a
                          href={pr.htmlUrl}
                          target="_blank"
                          rel="noreferrer"
                          className="truncate font-medium text-[var(--studio-text-primary)] hover:text-[var(--studio-accent-text)] hover:underline"
                        >
                          #{pr.number} {pr.title}
                        </a>
                        {pr.draft && (
                          <span className="rounded bg-[var(--studio-bg-active)] px-1 py-0.2 font-mono text-[9.5px] text-[var(--studio-text-muted)]">
                            draft
                          </span>
                        )}
                      </div>
                      <div className="font-mono text-[10px] text-[var(--studio-text-muted)]">
                        {pr.head} → {pr.base} · @{pr.author}
                      </div>
                    </div>
                    {(hasBrowserToken || !staticMode) && (
                      <div className="flex shrink-0 items-center gap-1">
                        <button
                          type="button"
                          disabled={mergingPrNumber !== null || pr.draft}
                          onClick={() => void handleMergePr(pr.number, 'squash')}
                          className="cursor-pointer rounded-md border border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--studio-success-text)] hover:brightness-110 disabled:opacity-40"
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
        <div className="space-y-3 rounded-2xl border border-[var(--studio-border)] bg-[var(--studio-bg-card)] p-4">
          <div className="flex items-center justify-between gap-2">
            <div className="text-[12px] font-medium text-[var(--studio-text-primary)]">
              Your GitHub Repositories
            </div>
            <button
              type="button"
              onClick={() => void loadRepos()}
              disabled={loadingRepos}
              className="flex cursor-pointer items-center gap-1 text-[11px] text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]"
            >
              <RefreshCw className={`h-3 w-3 ${loadingRepos ? 'animate-spin' : ''}`} />
              <span>Refresh</span>
            </button>
          </div>

          <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
            <input
              type="text"
              value={manualRepo}
              onChange={(e) => setManualRepo(e.target.value)}
              placeholder="owner/repo (pull any accessible repo)"
              className="flex-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 text-[12px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
            />
            <input
              type="text"
              value={manualBranch}
              onChange={(e) => setManualBranch(e.target.value)}
              placeholder="branch (optional)"
              className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] px-2.5 py-1.5 font-mono text-[11.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none sm:w-36"
            />
            <button
              type="button"
              onClick={() => handlePull(manualRepo, manualBranch)}
              disabled={!manualRepo.trim() || pullingRepo !== null}
              className="cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3 py-1.5 text-[12px] text-[var(--studio-text-primary)] hover:bg-[var(--studio-bg-hover)] disabled:opacity-50"
            >
              {pullingRepo === manualRepo.trim() ? 'Pulling…' : 'Pull'}
            </button>
          </div>

          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--studio-text-muted)]" />
            <input
              type="text"
              value={repoQuery}
              onChange={(e) => setRepoQuery(e.target.value)}
              placeholder="Filter your GitHub repositories…"
              className="w-full rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)] py-1.5 pl-8 pr-2.5 text-[11.5px] text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
            />
          </div>

          <div className="max-h-52 divide-y divide-[var(--studio-border-hairline)] overflow-y-auto rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-input)]">
            {loadingRepos && repos.length === 0 ? (
              <div className="p-4 text-center text-[11.5px] text-[var(--studio-text-muted)]">
                Loading repositories…
              </div>
            ) : filteredRepos.length === 0 ? (
              <div className="p-4 text-center text-[11.5px] text-[var(--studio-text-muted)]">
                No matching repositories found.
              </div>
            ) : (
              filteredRepos.map((repo) => (
                <div
                  key={repo.fullName}
                  className="flex items-center justify-between gap-3 px-3 py-2 hover:bg-[var(--studio-bg-hover)]"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 truncate text-[12px] font-medium text-[var(--studio-text-primary)]">
                      {repo.private && <Lock className="h-3 w-3 shrink-0 text-[var(--studio-warning-text)]" />}
                      <span className="truncate">{repo.fullName}</span>
                      <span className="font-mono text-[10px] text-[var(--studio-text-muted)]">
                        {repo.defaultBranch}
                      </span>
                    </div>
                    {repo.description && (
                      <div className="truncate text-[10.5px] text-[var(--studio-text-muted)]">
                        {repo.description}
                      </div>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => handlePull(repo.fullName, repo.defaultBranch)}
                    disabled={pullingRepo !== null}
                    className="shrink-0 cursor-pointer rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-[11px] text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] disabled:opacity-50"
                  >
                    {pullingRepo === repo.fullName ? 'Pulling…' : 'Pull'}
                  </button>
                </div>
              ))
            )}
          </div>
        </div>
      )}

      <div className="rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-3.5 py-2.5 text-[11px] leading-relaxed text-[var(--studio-text-muted)]">
        <span className="font-medium text-[var(--studio-text-primary)]">Agent Access:</span> Every loaded model gets real{' '}
        <code className="font-mono text-[var(--studio-text-secondary)]">github_pull</code>,{' '}
        <code className="font-mono text-[var(--studio-text-secondary)]">github_status</code>,{' '}
        <code className="font-mono text-[var(--studio-text-secondary)]">github_create_branch</code>,{' '}
        <code className="font-mono text-[var(--studio-text-secondary)]">github_push</code>,{' '}
        <code className="font-mono text-[var(--studio-text-secondary)]">github_list_prs</code>,{' '}
        <code className="font-mono text-[var(--studio-text-secondary)]">github_create_pr</code>,{' '}
        <code className="font-mono text-[var(--studio-text-secondary)]">github_merge_pr</code>, and{' '}
        <code className="font-mono text-[var(--studio-text-secondary)]">python_exec</code> tools to branch, edit, test, commit, open PRs, and merge directly from the browser.
      </div>
    </div>
  );
};
