import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Copy,
  GitBranch,
  GitCommitHorizontal,
  GitPullRequestArrow,
  Github,
  Loader2,
  Lock,
  LogOut,
  RefreshCw,
  Search,
  Upload,
} from 'lucide-react';
import { isTrustedOAuthOrigin } from '../lib/oauthOrigin';
import { isStaticDeployment } from '../engine/runtimeEnv';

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
}

interface GitHubRepoSummary {
  fullName: string;
  name: string;
  private: boolean;
  defaultBranch: string;
  description: string;
  updatedAt: string;
}

interface GitHubSettingsPanelProps {
  connection: GitHubConnectionState;
  onRefreshStatus: () => Promise<void>;
  onPullRepo: (repo: string, branch?: string) => Promise<{ ok: boolean; message: string }>;
  onPushRepo: (message: string, branch?: string) => Promise<{ ok: boolean; message: string }>;
}

export const GitHubSettingsPanel: React.FC<GitHubSettingsPanelProps> = ({
  connection,
  onRefreshStatus,
  onPullRepo,
  onPushRepo,
}) => {
  const [connecting, setConnecting] = useState(false);
  const [disconnecting, setDisconnecting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [copiedCallback, setCopiedCallback] = useState(false);

  const [repos, setRepos] = useState<GitHubRepoSummary[]>([]);
  const [loadingRepos, setLoadingRepos] = useState(false);
  const [repoQuery, setRepoQuery] = useState('');
  const [manualRepo, setManualRepo] = useState('');
  const [pullingRepo, setPullingRepo] = useState<string | null>(null);

  const [commitMessage, setCommitMessage] = useState('');
  const [pushing, setPushing] = useState(false);
  const [publicRepoInput, setPublicRepoInput] = useState('casey-allard/R4');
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
    setLoadingRepos(true);
    setError(null);
    try {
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
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load repositories.');
    } finally {
      setLoadingRepos(false);
    }
  }, []);

  const loadGitStatus = useCallback(async () => {
    // Server-side git subprocesses are disabled; imported files live in client-side IndexedDB VFS.
    setGitChanges([]);
    setLoadingGitStatus(false);
  }, []);

  useEffect(() => {
    if (connection.connected) {
      void loadRepos();
      void loadGitStatus();
    } else {
      setRepos([]);
      setGitChanges([]);
    }
  }, [connection.connected, connection.activeRepo?.repo, loadRepos, loadGitStatus]);

  useEffect(() => {
    const handleMessage = (event: MessageEvent) => {
      if (!isTrustedOAuthOrigin(event.origin)) return;
      if (!popupRef.current || event.source !== popupRef.current) return;
      if (event.data?.type === 'OAUTH_AUTH_SUCCESS') {
        stopPolling();
        popupRef.current = null;
        setConnecting(false);
        setError(null);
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

  const handleConnect = async () => {
    setError(null);
    setNotice(null);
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
          'Browser blocked the OAuth popup (common inside embedded previews). Allow popups for this site or open the studio in a standalone browser tab to complete GitHub sign-in.'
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

  const handleDisconnect = async () => {
    setDisconnecting(true);
    setError(null);
    setNotice(null);
    try {
      await fetch('/api/auth/github/logout', {
        method: 'POST',
        credentials: 'include',
      });
      await onRefreshStatus();
      setNotice('Disconnected from GitHub.');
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
    try {
      const res = await onPullRepo(clean, branch);
      if (res.ok) {
        setNotice(res.message);
        await onRefreshStatus();
        await loadGitStatus();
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
    setPushing(true);
    setError(null);
    setNotice(null);
    try {
      const res = await onPushRepo(msg, connection.activeRepo?.branch);
      if (res.ok) {
        setCommitMessage('');
        setNotice(res.message);
        await loadGitStatus();
      } else {
        setError(res.message);
      }
    } finally {
      setPushing(false);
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
                GitHub OAuth &amp; Workspace Sync
              </div>
              <div className="text-[11px] text-[#8d94a3]">
                Import repositories via GitHub HTTPS API directly into your browser&apos;s IndexedDB workspace (no server-side git shell).
              </div>
            </div>
          </div>

          {connection.connected && connection.user ? (
            <div className="flex items-center gap-2">
              <div className="flex items-center gap-2 rounded-lg border border-emerald-500/25 bg-emerald-500/10 px-2.5 py-1 text-[11px] text-emerald-300">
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
          ) : staticMode ? (
            <span className="rounded-lg border border-emerald-500/25 bg-emerald-500/10 px-2.5 py-1 text-[11px] text-emerald-300">
              Browser-Only Public Import
            </span>
          ) : (
            <button
              type="button"
              onClick={handleConnect}
              disabled={connecting}
              data-testid="github-connect-btn"
              className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-[#EDF2FC] px-3 py-1.5 text-[12px] font-medium text-[#090B0F] transition-all hover:bg-white active:scale-[0.98] disabled:opacity-50"
            >
              {connecting ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Github className="w-3.5 h-3.5" />
              )}
              <span>{connecting ? 'Connecting…' : 'Connect GitHub'}</span>
            </button>
          )}
        </div>

        {staticMode ? (
          <div className="rounded-md border border-white/[0.08] bg-white/[0.03] px-3 py-3 text-[11px] text-[#c7cdd9] space-y-2.5">
            <div className="font-medium text-[#f3f4f6]">
              Public Repository Import (Browser-Only)
            </div>
            <p className="text-[#8d94a3] leading-relaxed">
              Hosted statically on GitHub Pages with zero backend servers or API keys. Import any public GitHub repository directly into your browser&apos;s IndexedDB workspace via GitHub&apos;s HTTPS API.
            </p>
            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                type="text"
                value={publicRepoInput}
                onChange={(e) => setPublicRepoInput(e.target.value)}
                aria-label="Public GitHub repository owner/repo"
                placeholder="casey-allard/R4"
                className="min-w-0 flex-1 rounded-md border border-[#262a35] bg-[#0d0e11] px-2.5 py-1.5 font-mono text-[11.5px] text-[#f3f4f6] placeholder-[#6b7280] focus:border-indigo-500/60 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => void handlePull(publicRepoInput)}
                disabled={pullingRepo !== null || !publicRepoInput.trim()}
                className="flex shrink-0 items-center justify-center gap-1.5 rounded-md bg-[#EDF2FC] px-3 py-1.5 text-[11.5px] font-medium text-[#090B0F] transition-colors hover:bg-white disabled:opacity-50 cursor-pointer"
              >
                {pullingRepo ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <GitPullRequestArrow className="w-3.5 h-3.5" />
                )}
                <span>{pullingRepo ? 'Importing…' : 'Import into Workspace'}</span>
              </button>
            </div>
          </div>
        ) : (
          !connection.configured &&
          !connection.connected && (
            <div className="rounded-md border border-amber-500/25 bg-amber-500/10 px-3 py-2.5 text-[11px] text-amber-200 space-y-2">
              <div className="font-medium">One-time OAuth App Setup Required</div>
              <p className="text-amber-200/85 leading-relaxed">
                Create a GitHub OAuth App in GitHub Developer Settings, add the callback URL below,
                and save <code className="font-mono text-amber-100">GITHUB_CLIENT_ID</code> and{' '}
                <code className="font-mono text-amber-100">GITHUB_CLIENT_SECRET</code> in your app secrets.
              </p>
              <div className="flex items-center gap-2 rounded border border-amber-500/25 bg-[#0d0e11]/80 px-2.5 py-1.5 font-mono text-[10.5px] text-[#d5dae6]">
                <span className="truncate flex-1" data-testid="github-callback-url">
                  {displayCallbackUrl}
                </span>
                <button
                  type="button"
                  onClick={handleCopyCallback}
                  className="flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#1b1f29] hover:bg-[#252a36] text-[#d5dae6] cursor-pointer shrink-0"
                >
                  {copiedCallback ? (
                    <Check className="w-3 h-3 text-emerald-400" />
                  ) : (
                    <Copy className="w-3 h-3" />
                  )}
                  <span>{copiedCallback ? 'Copied' : 'Copy'}</span>
                </button>
              </div>
            </div>
          )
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
          <div className="rounded-md border border-emerald-500/25 bg-emerald-500/10 px-3 py-2 text-[11.5px] text-emerald-300">
            {notice}
          </div>
        )}
      </div>

      {connection.connected && (
        <>
          {/* Active Workspace Repo & Commit/Push */}
          {connection.activeRepo && (
            <div className="rounded-lg border border-[#22252d] bg-[#12141a] p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-[12px] text-[#f3f4f6] font-medium">
                  <GitBranch className="w-3.5 h-3.5 text-indigo-400" />
                  <span>{connection.activeRepo.repo}</span>
                  <span className="px-1.5 py-0.5 rounded bg-[#1b1f29] border border-[#2a2f3a] font-mono text-[10px] text-[#aeb4c2]">
                    {connection.activeRepo.branch}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => handlePull(connection.activeRepo!.repo, connection.activeRepo!.branch)}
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
                </div>
              </div>

              <div className="text-[11px] text-[#8d94a3]">
                {gitChanges.length === 0 ? (
                  <span>Working tree clean in <code className="font-mono text-[#c7cdd9]">{connection.activeRepo.dir}/</code>.</span>
                ) : (
                  <div className="space-y-1">
                    <div className="text-amber-300 font-medium">
                      {gitChanges.length} uncommitted change{gitChanges.length === 1 ? '' : 's'}:
                    </div>
                    <div className="max-h-24 overflow-y-auto rounded bg-[#0d0e11] border border-[#1e212a] p-2 font-mono text-[10.5px] space-y-0.5">
                      {gitChanges.slice(0, 12).map((ch, idx) => (
                        <div key={`${ch.path}-${idx}`} className="flex items-center gap-2 text-[#c7cdd9]">
                          <span className="text-amber-300 w-4 shrink-0">{ch.status}</span>
                          <span className="truncate">{ch.path}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              <div className="flex items-center gap-2">
                <div className="relative flex-1">
                  <GitCommitHorizontal className="w-3.5 h-3.5 text-[#6b7280] absolute left-2.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={commitMessage}
                    onChange={(e) => setCommitMessage(e.target.value)}
                    placeholder="Commit message (e.g. Fix parser edge case)"
                    className="w-full pl-8 pr-2.5 py-1.5 rounded-md border border-[#262a35] bg-[#0d0e11] text-[12px] text-[#f3f4f6] placeholder-[#6b7280] focus:outline-none focus:border-indigo-500/60"
                  />
                </div>
                <button
                  type="button"
                  onClick={handlePush}
                  disabled={pushing || !commitMessage.trim()}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-indigo-500 hover:bg-indigo-400 text-white text-[12px] font-medium cursor-pointer disabled:opacity-50"
                >
                  {pushing ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Upload className="w-3.5 h-3.5" />
                  )}
                  <span>{pushing ? 'Pushing…' : 'Commit & Push'}</span>
                </button>
              </div>
            </div>
          )}

          {/* Repository Picker */}
          <div className="rounded-lg border border-[#22252d] bg-[#12141a] p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="text-[12px] font-medium text-[#f3f4f6]">
                Import a Repository into the Browser IndexedDB Workspace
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

            <div className="flex items-center gap-2">
              <input
                type="text"
                value={manualRepo}
                onChange={(e) => setManualRepo(e.target.value)}
                placeholder="owner/repo (pull any accessible repo)"
                className="flex-1 px-2.5 py-1.5 rounded-md border border-[#262a35] bg-[#0d0e11] text-[12px] text-[#f3f4f6] placeholder-[#6b7280] focus:outline-none focus:border-indigo-500/60"
              />
              <button
                type="button"
                onClick={() => handlePull(manualRepo)}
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
        </>
      )}

      <div className="rounded-lg border border-[#1e212a] bg-[#101218] px-3.5 py-2.5 text-[11px] text-[#8d94a3] leading-relaxed">
        <span className="text-[#d5dae6] font-medium">Agent Access:</span> Every loaded model (including local{' '}
        <code className="font-mono text-[#c7cdd9]">.uor-r4</code> checkpoints like Gemma-4 E4B and DeepSeek endpoints)
        automatically gets <code className="font-mono text-[#c7cdd9]">github_pull</code>,{' '}
        <code className="font-mono text-[#c7cdd9]">github_status</code>, and{' '}
        <code className="font-mono text-[#c7cdd9]">github_push</code> tools to pull, edit, test, and push your code seamlessly.
      </div>
    </div>
  );
};
