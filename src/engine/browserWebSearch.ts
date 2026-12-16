/**
 * browserWebSearch.ts — Zero-API-key pure-browser CORS open-web search.
 *
 * Queries public CORS-friendly endpoints (Wikipedia REST summary & search,
 * Hacker News Algolia, GitHub public repositories) in parallel via
 * Promise.allSettled so the agent and built-in MCPs have working live search
 * on static GitHub Pages without any proxy or paid API keys.
 */

export type WebSearchSource = 'wikipedia' | 'hn' | 'github';

export interface BrowserWebSearchResult {
  source: WebSearchSource;
  title: string;
  url: string;
  snippet: string;
  score?: number;
  meta?: Record<string, string | number>;
}

export interface BrowserWebSearchResponse {
  query: string;
  sourcesQueried: WebSearchSource[];
  results: BrowserWebSearchResult[];
  errors: string[];
}

export type FetchLike = typeof fetch;

function stripHtml(text: string): string {
  return String(text || '')
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export async function searchWikipedia(
  query: string,
  limit = 4,
  fetchImpl: FetchLike = globalThis.fetch,
): Promise<BrowserWebSearchResult[]> {
  const q = query.trim();
  if (!q) return [];
  const out: BrowserWebSearchResult[] = [];

  // Exact REST summary first for clean encyclopedic overview
  const slug = encodeURIComponent(q.replace(/\s+/g, '_'));
  try {
    const sumResp = await fetchImpl(`https://en.wikipedia.org/api/rest_v1/page/summary/${slug}`, {
      headers: { Accept: 'application/json' },
    });
    if (sumResp.ok) {
      const data = (await sumResp.json()) as {
        title?: string;
        extract?: string;
        content_urls?: { desktop?: { page?: string } };
      };
      if (data.title && data.extract) {
        out.push({
          source: 'wikipedia',
          title: data.title,
          url:
            data.content_urls?.desktop?.page ||
            `https://en.wikipedia.org/wiki/${encodeURIComponent(data.title.replace(/\s+/g, '_'))}`,
          snippet: data.extract.slice(0, 320),
          score: 1.0,
        });
      }
    }
  } catch {
    // fallback to search API below
  }

  const searchUrl = `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(
    q,
  )}&srlimit=${Math.max(1, limit)}&utf8=&format=json&origin=*`;
  const resp = await fetchImpl(searchUrl, { headers: { Accept: 'application/json' } });
  if (!resp.ok) {
    throw new Error(`Wikipedia HTTP ${resp.status}`);
  }
  const payload = (await resp.json()) as {
    query?: { search?: Array<{ title: string; snippet?: string; pageid?: number }> };
  };
  for (const item of payload.query?.search || []) {
    const title = item.title;
    if (out.some((r) => r.title.toLowerCase() === title.toLowerCase())) continue;
    out.push({
      source: 'wikipedia',
      title,
      url: `https://en.wikipedia.org/wiki/${encodeURIComponent(title.replace(/\s+/g, '_'))}`,
      snippet: stripHtml(item.snippet || '').slice(0, 280),
      meta: item.pageid ? { pageid: item.pageid } : undefined,
    });
    if (out.length >= limit) break;
  }

  return out.slice(0, limit);
}

export async function searchHackerNews(
  query: string,
  limit = 4,
  fetchImpl: FetchLike = globalThis.fetch,
): Promise<BrowserWebSearchResult[]> {
  const q = query.trim();
  if (!q) return [];
  const url = `https://hn.algolia.com/api/v1/search?query=${encodeURIComponent(
    q,
  )}&tags=story&hitsPerPage=${Math.max(1, limit)}`;
  const resp = await fetchImpl(url, { headers: { Accept: 'application/json' } });
  if (!resp.ok) {
    throw new Error(`HN Algolia HTTP ${resp.status}`);
  }
  const data = (await resp.json()) as {
    hits?: Array<{
      objectID?: string;
      title?: string;
      url?: string;
      story_text?: string;
      points?: number;
      num_comments?: number;
      author?: string;
    }>;
  };
  return (data.hits || [])
    .filter((h) => h.title)
    .slice(0, limit)
    .map((h) => ({
      source: 'hn' as const,
      title: h.title || 'HN Story',
      url: h.url || `https://news.ycombinator.com/item?id=${h.objectID || ''}`,
      snippet:
        stripHtml(h.story_text || '').slice(0, 220) ||
        `${h.points ?? 0} pts · ${h.num_comments ?? 0} comments by ${h.author || 'anon'}`,
      score: h.points,
      meta: {
        points: h.points ?? 0,
        comments: h.num_comments ?? 0,
      },
    }));
}

export async function searchGitHubRepos(
  query: string,
  limit = 4,
  fetchImpl: FetchLike = globalThis.fetch,
): Promise<BrowserWebSearchResult[]> {
  const q = query.trim();
  if (!q) return [];
  const url = `https://api.github.com/search/repositories?q=${encodeURIComponent(
    q,
  )}&sort=stars&per_page=${Math.max(1, limit)}`;
  const resp = await fetchImpl(url, {
    headers: { Accept: 'application/vnd.github+json' },
  });
  if (!resp.ok) {
    throw new Error(`GitHub Search HTTP ${resp.status}`);
  }
  const data = (await resp.json()) as {
    items?: Array<{
      full_name: string;
      html_url: string;
      description?: string | null;
      stargazers_count?: number;
      language?: string | null;
    }>;
  };
  return (data.items || []).slice(0, limit).map((repo) => ({
    source: 'github' as const,
    title: repo.full_name,
    url: repo.html_url,
    snippet: `${repo.description || 'No description'} (${repo.language || 'Code'} · ★${
      repo.stargazers_count ?? 0
    })`,
    score: repo.stargazers_count,
    meta: {
      stars: repo.stargazers_count ?? 0,
      language: repo.language || 'Unknown',
    },
  }));
}

export async function searchOpenWeb(
  query: string,
  options: {
    sources?: WebSearchSource[];
    limitPerSource?: number;
    fetchImpl?: FetchLike;
  } = {},
): Promise<BrowserWebSearchResponse> {
  const q = query.trim();
  const sources = options.sources?.length
    ? options.sources
    : (['wikipedia', 'hn', 'github'] as WebSearchSource[]);
  const limit = Math.max(1, Math.min(8, options.limitPerSource ?? 4));
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;

  if (!q) {
    return { query: q, sourcesQueried: sources, results: [], errors: [] };
  }

  const tasks = sources.map(async (src) => {
    if (src === 'wikipedia') return searchWikipedia(q, limit, fetchImpl);
    if (src === 'hn') return searchHackerNews(q, limit, fetchImpl);
    return searchGitHubRepos(q, limit, fetchImpl);
  });

  const settled = await Promise.allSettled(tasks);
  const results: BrowserWebSearchResult[] = [];
  const errors: string[] = [];

  settled.forEach((res, idx) => {
    const src = sources[idx];
    if (res.status === 'fulfilled') {
      results.push(...res.value);
    } else {
      errors.push(`${src}: ${res.reason instanceof Error ? res.reason.message : String(res.reason)}`);
    }
  });

  return {
    query: q,
    sourcesQueried: sources,
    results,
    errors,
  };
}
