import assert from 'node:assert/strict';
import test from 'node:test';
import { searchOpenWeb, type FetchLike } from './browserWebSearch.ts';

test('searchOpenWeb aggregates Wikipedia, HN Algolia, and GitHub repositories', async () => {
  const mockFetch: FetchLike = async (input) => {
    const url = String(input);
    if (url.includes('en.wikipedia.org/api/rest_v1/page/summary')) {
      return new Response(
        JSON.stringify({
          title: 'Hopf fibration',
          extract: 'In mathematics, the Hopf fibration describes a 3-sphere in terms of circles and a 2-sphere.',
          content_urls: { desktop: { page: 'https://en.wikipedia.org/wiki/Hopf_fibration' } },
        }),
        { status: 200 },
      );
    }
    if (url.includes('en.wikipedia.org/w/api.php')) {
      return new Response(
        JSON.stringify({
          query: {
            search: [
              { title: 'Hopf fibration', snippet: 'already seen' },
              { title: 'Quaternions and spatial rotation', snippet: '<b>Unit quaternions</b> form S^3.' },
            ],
          },
        }),
        { status: 200 },
      );
    }
    if (url.includes('hn.algolia.com/api/v1/search')) {
      return new Response(
        JSON.stringify({
          hits: [
            {
              objectID: '123',
              title: 'Show HN: Integer Transformers without Softmax',
              url: 'https://example.com/int-transformer',
              points: 210,
              num_comments: 45,
              author: 'researcher',
            },
          ],
        }),
        { status: 200 },
      );
    }
    if (url.includes('api.github.com/search/repositories')) {
      return new Response(
        JSON.stringify({
          items: [
            {
              full_name: 'Casey-allard/R4',
              html_url: 'https://github.com/Casey-allard/R4',
              description: 'UOR-R4 Studio',
              stargazers_count: 88,
              language: 'TypeScript',
            },
          ],
        }),
        { status: 200 },
      );
    }
    return new Response('{}', { status: 404 });
  };

  const out = await searchOpenWeb('Hopf fibration', { fetchImpl: mockFetch });
  assert.equal(out.errors.length, 0);
  assert.equal(out.results.length, 4);
  assert.ok(out.results.some((r) => r.source === 'wikipedia' && r.title === 'Hopf fibration'));
  assert.ok(out.results.some((r) => r.source === 'wikipedia' && r.title === 'Quaternions and spatial rotation'));
  assert.ok(out.results.some((r) => r.source === 'hn' && r.title.includes('Integer Transformers')));
  assert.ok(out.results.some((r) => r.source === 'github' && r.title === 'Casey-allard/R4'));
});

test('searchOpenWeb preserves surviving sources when one source fails', async () => {
  const mockFetch: FetchLike = async (input) => {
    const url = String(input);
    if (url.includes('hn.algolia.com')) {
      return new Response('rate limit', { status: 429 });
    }
    if (url.includes('api.github.com')) {
      return new Response(
        JSON.stringify({
          items: [{ full_name: 'org/repo', html_url: 'https://github.com/org/repo', stargazers_count: 10 }],
        }),
        { status: 200 },
      );
    }
    return new Response(JSON.stringify({ query: { search: [] } }), { status: 200 });
  };

  const out = await searchOpenWeb('lattice', {
    sources: ['hn', 'github'],
    fetchImpl: mockFetch,
  });
  assert.equal(out.results.length, 1);
  assert.equal(out.results[0].source, 'github');
  assert.equal(out.errors.length, 1);
  assert.ok(out.errors[0].includes('hn:'));
});
