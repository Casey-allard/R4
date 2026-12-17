import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildGitHubOAuthAuthorizeUrl,
  clearStoredGitHubToken,
  commitAndPushToGitHub,
  computeGitWorkspaceStatus,
  createGitHubBranch,
  createGitHubPullRequest,
  decodeBase64Utf8,
  exchangeGitHubOAuthCode,
  fetchGitHubUser,
  generatePkceVerifierAndChallenge,
  getGitHubCommitChecks,
  isScratchOrIgnoredPath,
  listGitHubPullRequestsDetailed,
  loadStoredGitHubToken,
  mergeGitHubPullRequest,
  parseGitHubRepoSlug,
  pullGitHubRepoTree,
  saveStoredGitHubToken,
  type FetchLike,
} from './githubBrowserClient.ts';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

test('parseGitHubRepoSlug handles owner/repo and full GitHub URLs', () => {
  assert.deepEqual(parseGitHubRepoSlug('Casey-allard/R4'), {
    owner: 'Casey-allard',
    repo: 'R4',
    fullName: 'Casey-allard/R4',
  });
  assert.deepEqual(parseGitHubRepoSlug('https://github.com/Casey-allard/R4.git'), {
    owner: 'Casey-allard',
    repo: 'R4',
    fullName: 'Casey-allard/R4',
  });
  assert.throws(() => parseGitHubRepoSlug('invalid'));
});

test('isScratchOrIgnoredPath ignores .scratch and .git files', () => {
  assert.equal(isScratchOrIgnoredPath('.scratch/plot.svg'), true);
  assert.equal(isScratchOrIgnoredPath('/workspace/.scratch/tmp.py'), true);
  assert.equal(isScratchOrIgnoredPath('.git/HEAD'), true);
  assert.equal(isScratchOrIgnoredPath('src/App.tsx'), false);
  assert.equal(isScratchOrIgnoredPath('/workspace/README.md'), false);
});

test('computeGitWorkspaceStatus tracks A/M/D and excludes .scratch/', () => {
  const base = {
    'README.md': 'hello',
    'old.txt': 'remove me',
    'same.ts': 'unchanged',
  };
  const current = {
    '/workspace/README.md': 'hello updated',
    '/workspace/new.ts': 'added',
    '/workspace/same.ts': 'unchanged',
    '/workspace/.scratch/plot.svg': '<svg/>',
    '.scratch/notes.txt': 'ignored',
  };
  const changes = computeGitWorkspaceStatus(base, current);
  assert.deepEqual(changes, [
    { path: 'new.ts', status: 'A' },
    { path: 'old.txt', status: 'D' },
    { path: 'README.md', status: 'M' },
  ]);
});

test('pullGitHubRepoTree fetches ref, commit, recursive tree, and decodes UTF-8 blobs', async () => {
  const mockFetch: FetchLike = async (input) => {
    const url = String(input);
    if (url.endsWith('/repos/casey/demo')) {
      return jsonResponse({ default_branch: 'main' });
    }
    if (url.endsWith('/repos/casey/demo/git/ref/heads/main')) {
      return jsonResponse({ object: { sha: 'commit-1' } });
    }
    if (url.endsWith('/repos/casey/demo/git/commits/commit-1')) {
      return jsonResponse({ tree: { sha: 'tree-1' } });
    }
    if (url.includes('/repos/casey/demo/git/trees/tree-1')) {
      return jsonResponse({
        tree: [
          { path: 'README.md', type: 'blob', sha: 'blob-readme', size: 12 },
          { path: 'logo.png', type: 'blob', sha: 'blob-png', size: 100 },
          { path: '.scratch/temp.py', type: 'blob', sha: 'blob-scratch', size: 10 },
        ],
      });
    }
    if (url.endsWith('/repos/casey/demo/git/blobs/blob-readme')) {
      return jsonResponse({
        encoding: 'base64',
        content: Buffer.from('# Demo ✅\n', 'utf-8').toString('base64'),
      });
    }
    return jsonResponse({ message: `unexpected ${url}` }, 404);
  };

  const pulled = await pullGitHubRepoTree({ repo: 'casey/demo' }, mockFetch);
  assert.equal(pulled.branch, 'main');
  assert.equal(pulled.baseCommitSha, 'commit-1');
  assert.equal(pulled.baseTreeSha, 'tree-1');
  assert.deepEqual(pulled.files, { 'README.md': '# Demo ✅\n' });
  assert.equal(pulled.skipped.length, 1);
  assert.equal(pulled.skipped[0].path, 'logo.png');
  assert.equal(decodeBase64Utf8(Buffer.from('hopf-π', 'utf-8').toString('base64')), 'hopf-π');
});

test('commitAndPushToGitHub creates blobs, tree (with deletions), commit, and creates new branch when 404', async () => {
  const requests: Array<{ method: string; url: string; body: unknown }> = [];
  let blobCount = 0;

  const mockFetch: FetchLike = async (input, init) => {
    const url = String(input);
    const method = init?.method || 'GET';
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    requests.push({ method, url, body });

    if (method === 'GET' && url.endsWith('/git/ref/heads/feat/v11')) {
      return jsonResponse({ message: 'Not Found' }, 404);
    }
    if (method === 'GET' && url.endsWith('/git/commits/base-commit-sha')) {
      return jsonResponse({ tree: { sha: 'base-tree-sha' } });
    }
    if (method === 'POST' && url.endsWith('/git/blobs')) {
      blobCount += 1;
      return jsonResponse({ sha: `blob-sha-${blobCount}` }, 201);
    }
    if (method === 'POST' && url.endsWith('/git/trees')) {
      return jsonResponse({ sha: 'new-tree-sha' }, 201);
    }
    if (method === 'POST' && url.endsWith('/git/commits')) {
      return jsonResponse({
        sha: 'new-commit-sha',
        html_url: 'https://github.com/casey/demo/commit/new-commit-sha',
      }, 201);
    }
    if (method === 'POST' && url.endsWith('/git/refs')) {
      return jsonResponse({ ref: 'refs/heads/feat/v11' }, 201);
    }
    return jsonResponse({ message: `unexpected ${method} ${url}` }, 500);
  };

  const result = await commitAndPushToGitHub(
    {
      repo: 'casey/demo',
      branch: 'feat/v11',
      baseCommitSha: 'base-commit-sha',
      baseFiles: { 'a.ts': 'old', 'gone.ts': 'bye' },
      currentFiles: {
        'a.ts': 'new',
        'b.ts': 'added',
        '.scratch/plot.svg': '<svg/>',
      },
      message: 'Update a.ts and add b.ts',
      token: 'ghp_test_token',
    },
    mockFetch,
  );

  assert.equal(result.ok, true);
  assert.equal(result.createdBranch, true);
  assert.equal(result.commitSha, 'new-commit-sha');
  assert.equal(result.changedCount, 3);
  const treeReq = requests.find((r) => r.method === 'POST' && r.url.endsWith('/git/trees'));
  assert.ok(treeReq);
  const treePayload = treeReq.body as { base_tree: string; tree: Array<{ path: string; sha: string | null }> };
  assert.equal(treePayload.base_tree, 'base-tree-sha');
  assert.ok(treePayload.tree.some((e) => e.path === 'gone.ts' && e.sha === null));
  assert.ok(!treePayload.tree.some((e) => e.path.includes('.scratch')));
});

test('commitAndPushToGitHub PATCHes existing branch ref and createGitHubPullRequest opens PR', async () => {
  const requests: Array<{ method: string; url: string; body: unknown }> = [];
  const mockFetch: FetchLike = async (input, init) => {
    const url = String(input);
    const method = init?.method || 'GET';
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    requests.push({ method, url, body });

    if (method === 'GET' && url.endsWith('/git/ref/heads/main')) {
      return jsonResponse({ object: { sha: 'tip-sha' } });
    }
    if (method === 'GET' && url.endsWith('/git/commits/tip-sha')) {
      return jsonResponse({ tree: { sha: 'tip-tree' } });
    }
    if (method === 'POST' && url.endsWith('/git/blobs')) {
      return jsonResponse({ sha: 'blob-1' }, 201);
    }
    if (method === 'POST' && url.endsWith('/git/trees')) {
      return jsonResponse({ sha: 'tree-2' }, 201);
    }
    if (method === 'POST' && url.endsWith('/git/commits')) {
      return jsonResponse({ sha: 'commit-2' }, 201);
    }
    if (method === 'PATCH' && url.endsWith('/git/refs/heads/main')) {
      return jsonResponse({ ref: 'refs/heads/main' }, 200);
    }
    if (method === 'POST' && url.endsWith('/pulls')) {
      return jsonResponse({
        number: 42,
        url: 'https://api.github.com/repos/casey/demo/pulls/42',
        html_url: 'https://github.com/casey/demo/pull/42',
        title: 'Add Hopf widget',
        state: 'open',
        head: { ref: 'feat/hopf' },
        base: { ref: 'main' },
        draft: false,
      }, 201);
    }
    return jsonResponse({}, 404);
  };

  const pushRes = await commitAndPushToGitHub(
    {
      repo: 'casey/demo',
      branch: 'main',
      baseFiles: { 'x.ts': '1' },
      currentFiles: { 'x.ts': '2' },
      message: 'Bump x',
      token: 'ghp_123',
    },
    mockFetch,
  );
  assert.equal(pushRes.createdBranch, false);
  assert.ok(requests.some((r) => r.method === 'PATCH' && r.url.endsWith('/git/refs/heads/main')));

  const pr = await createGitHubPullRequest(
    {
      repo: 'casey/demo',
      title: 'Add Hopf widget',
      body: 'Summary',
      head: 'feat/hopf',
      base: 'main',
      token: 'ghp_123',
    },
    mockFetch,
  );
  assert.equal(pr.number, 42);
  assert.equal(pr.htmlUrl, 'https://github.com/casey/demo/pull/42');
});

test('fetchGitHubUser and session memory token persistence work cleanly', async () => {
  saveStoredGitHubToken('github_pat_test_abc', false);
  assert.equal(loadStoredGitHubToken(), 'github_pat_test_abc');

  const user = await fetchGitHubUser('github_pat_test_abc', async () =>
    jsonResponse({ login: 'casey-allard', name: 'Casey', avatar_url: 'https://x/a.png', email: 'c@example.com' }),
  );
  assert.equal(user.login, 'casey-allard');
  assert.equal(user.name, 'Casey');

  clearStoredGitHubToken();
  assert.equal(loadStoredGitHubToken(), null);
});

test('createGitHubBranch, listGitHubPullRequestsDetailed, and mergeGitHubPullRequest call exact GitHub REST routes', async () => {
  const calls: Array<{ method: string; url: string; body: unknown }> = [];
  const mockFetch: FetchLike = async (input, init) => {
    const url = String(input);
    const method = init?.method || 'GET';
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ method, url, body });

    if (method === 'GET' && url.endsWith('/git/ref/heads/main')) {
      return jsonResponse({ object: { sha: 'base-sha-99' } });
    }
    if (method === 'POST' && url.endsWith('/git/refs')) {
      return jsonResponse({ ref: 'refs/heads/feat/oidc', object: { sha: 'base-sha-99' } }, 201);
    }
    if (method === 'GET' && url.includes('/pulls?state=open')) {
      return jsonResponse([
        {
          number: 77,
          title: 'Add OIDC PKCE + Merge tools',
          state: 'open',
          html_url: 'https://github.com/casey/demo/pull/77',
          user: { login: 'casey-allard' },
          head: { ref: 'feat/oidc' },
          base: { ref: 'main' },
          draft: false,
          created_at: '2026-12-16T10:00:00Z',
          updated_at: '2026-12-16T10:15:00Z',
          mergeable_state: 'clean',
        },
      ]);
    }
    if (method === 'PUT' && url.endsWith('/pulls/77/merge')) {
      return jsonResponse({
        merged: true,
        sha: 'merge-sha-123',
        message: 'Pull Request successfully merged',
      });
    }
    return jsonResponse({}, 404);
  };

  const created = await createGitHubBranch(
    { repo: 'casey/demo', branch: 'feat/oidc', fromBranch: 'main', token: 'ghp_123' },
    mockFetch,
  );
  assert.equal(created.branch, 'feat/oidc');
  assert.equal(created.commitSha, 'base-sha-99');

  const prs = await listGitHubPullRequestsDetailed(
    { repo: 'casey/demo', state: 'open', token: 'ghp_123' },
    mockFetch,
  );
  assert.equal(prs.length, 1);
  assert.equal(prs[0].number, 77);
  assert.equal(prs[0].head, 'feat/oidc');
  assert.equal(prs[0].base, 'main');

  const merged = await mergeGitHubPullRequest(
    { repo: 'casey/demo', pullNumber: 77, mergeMethod: 'squash', token: 'ghp_123' },
    mockFetch,
  );
  assert.equal(merged.merged, true);
  assert.equal(merged.sha, 'merge-sha-123');
  assert.ok(calls.some((c) => c.method === 'PUT' && c.url.endsWith('/pulls/77/merge')));
});

test('PKCE OAuth URL generation and exchangeGitHubOAuthCode work cleanly', async () => {
  const { codeVerifier, codeChallenge, state } = await generatePkceVerifierAndChallenge();
  assert.ok(codeVerifier.length >= 32);
  assert.ok(codeChallenge.length >= 32);
  assert.ok(state.length >= 16);

  const authUrl = buildGitHubOAuthAuthorizeUrl({
    clientId: 'Iv1.testclient',
    redirectUri: 'https://casey-allard.github.io/R4/',
    state,
    codeChallenge,
  });
  assert.ok(authUrl.startsWith('https://github.com/login/oauth/authorize?'));
  assert.ok(authUrl.includes('code_challenge_method=S256'));
  assert.ok(authUrl.includes('client_id=Iv1.testclient'));

  const tokenRes = await exchangeGitHubOAuthCode(
    {
      exchangeUrl: 'https://oauth.example.workers.dev/exchange',
      code: 'gh_code_abc',
      codeVerifier,
      clientId: 'Iv1.testclient',
      redirectUri: 'https://casey-allard.github.io/R4/',
    },
    async () =>
      jsonResponse({
        access_token: 'gho_pkce_token',
        scope: 'repo,read:user',
        token_type: 'bearer',
      }),
  );
  assert.equal(tokenRes.accessToken, 'gho_pkce_token');
  assert.equal(tokenRes.scope, 'repo,read:user');
});

test('listGitHubPullRequestsDetailed distinguishes open, merged, and closed-unmerged PRs', async () => {
  const prs = await listGitHubPullRequestsDetailed(
    { repo: 'casey/demo', state: 'all', token: 'ghp_123' },
    async () =>
      jsonResponse([
        {
          number: 101,
          title: 'Open feature PR',
          state: 'open',
          merged_at: null,
          html_url: 'https://github.com/casey/demo/pull/101',
          user: { login: 'casey-allard' },
          head: { ref: 'feat/open' },
          base: { ref: 'main' },
          draft: false,
          created_at: '2026-12-16T08:00:00Z',
          updated_at: '2026-12-16T08:05:00Z',
        },
        {
          number: 102,
          title: 'Merged PR',
          state: 'closed',
          merged_at: '2026-12-16T09:00:00Z',
          html_url: 'https://github.com/casey/demo/pull/102',
          user: { login: 'casey-allard' },
          head: { ref: 'feat/merged' },
          base: { ref: 'main' },
          draft: false,
          created_at: '2026-12-16T07:00:00Z',
          updated_at: '2026-12-16T09:00:00Z',
        },
        {
          number: 103,
          title: 'Closed unmerged PR',
          state: 'closed',
          merged_at: null,
          html_url: 'https://github.com/casey/demo/pull/103',
          user: { login: 'casey-allard' },
          head: { ref: 'feat/abandoned' },
          base: { ref: 'main' },
          draft: false,
          created_at: '2026-12-16T06:00:00Z',
          updated_at: '2026-12-16T06:30:00Z',
        },
      ]),
  );

  assert.equal(prs.length, 3);
  assert.equal(prs[0].merged, false);
  assert.equal(prs[0].state, 'open');
  assert.equal(prs[1].merged, true);
  assert.equal(prs[1].mergedAt, '2026-12-16T09:00:00Z');
  assert.equal(prs[2].merged, false);
  assert.equal(prs[2].state, 'closed');
});

test('getGitHubCommitChecks aggregates success, pending, failure, and empty check runs cleanly', async () => {
  const success = await getGitHubCommitChecks(
    { repo: 'Casey-allard/R4', ref: 'abc123' },
    async () =>
      jsonResponse({
        total_count: 2,
        check_runs: [
          { id: 1, name: 'lint', status: 'completed', conclusion: 'success', html_url: 'https://github.com/1' },
          { id: 2, name: 'test', status: 'completed', conclusion: 'skipped' },
        ],
      }),
  );
  assert.equal(success.overall, 'success');
  assert.equal(success.total, 2);
  assert.equal(success.passed, 2);
  assert.equal(success.failed, 0);
  assert.equal(success.pending, 0);

  const pending = await getGitHubCommitChecks(
    { repo: 'Casey-allard/R4', ref: 'abc123' },
    async () =>
      jsonResponse({
        total_count: 2,
        check_runs: [
          { id: 1, name: 'lint', status: 'completed', conclusion: 'success' },
          { id: 2, name: 'build', status: 'in_progress', conclusion: null },
        ],
      }),
  );
  assert.equal(pending.overall, 'pending');
  assert.equal(pending.pending, 1);
  assert.equal(pending.passed, 1);

  const failure = await getGitHubCommitChecks(
    { repo: 'Casey-allard/R4', ref: 'abc123' },
    async () =>
      jsonResponse({
        total_count: 2,
        check_runs: [
          { id: 1, name: 'lint', status: 'in_progress', conclusion: null },
          { id: 2, name: 'test', status: 'completed', conclusion: 'failure' },
        ],
      }),
  );
  assert.equal(failure.overall, 'failure');
  assert.equal(failure.failed, 1);

  const empty = await getGitHubCommitChecks(
    { repo: 'Casey-allard/R4', ref: 'abc123' },
    async () => jsonResponse({ total_count: 0, check_runs: [] }),
  );
  assert.equal(empty.overall, 'none');
  assert.equal(empty.total, 0);
});
