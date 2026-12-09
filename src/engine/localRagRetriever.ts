/**
 * Instant In-Browser Local BM25 / Keyword Chunk Retriever (Zero Dependencies, Zero Network)
 *
 * Splits large attached files, PDFs, logs, and mounted local PC folder files into overlapping
 * line-numbered chunks and ranks the most query-relevant passages in <3 ms so local 1.5B-4B
 * `.uor-r4` models can inspect huge documents while prefilling only ~400-600 tokens.
 */

export interface RagDocument {
  readonly path: string;
  readonly content: string;
}

export interface RetrievedChunk {
  readonly path: string;
  readonly startLine: number;
  readonly endLine: number;
  readonly text: string;
  readonly score: number;
}

export interface RetrieveChunksOptions {
  readonly maxChunks?: number;
  readonly maxTotalChars?: number;
  readonly chunkLines?: number;
  readonly overlapLines?: number;
  readonly prioritizePaths?: readonly string[];
}

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'that', 'this', 'with', 'from', 'have', 'what', 'when',
  'where', 'which', 'about', 'into', 'your', 'please', 'could', 'would', 'should',
  'there', 'their', 'they', 'them', 'then', 'than', 'some', 'more', 'also', 'just',
  'like', 'does', 'doing', 'done', 'been', 'being', 'were', 'will', 'can', 'how',
  'why', 'who', 'are', 'was', 'not', 'but', 'all', 'any', 'our', 'out', 'use',
  'using', 'file', 'files', 'review', 'read', 'open', 'check', 'look', 'tell',
  'summarize', 'explain', 'analyze', 'inspect', 'show', 'give', 'help',
]);

function tokenizeForBm25(text: string): string[] {
  const raw = text
    .toLowerCase()
    .split(/[^a-z0-9_./-]+/)
    .filter((t) => t.length >= 2);

  const tokens: string[] = [];
  for (const tok of raw) {
    if (!STOP_WORDS.has(tok)) {
      tokens.push(tok);
    }
    // Also split camel/snake/path segments so `workspace_read` matches `workspace` and `read`
    if (tok.includes('_') || tok.includes('/') || tok.includes('.') || tok.includes('-')) {
      const subParts = tok.split(/[_./-]+/).filter((p) => p.length >= 2 && !STOP_WORDS.has(p));
      for (const p of subParts) {
        if (p !== tok) tokens.push(p);
      }
    }
  }
  return tokens;
}

interface RawChunk {
  readonly path: string;
  readonly startLine: number;
  readonly endLine: number;
  readonly text: string;
  readonly terms: string[];
  readonly tf: Map<string, number>;
}

function splitDocumentIntoChunks(
  doc: RagDocument,
  chunkLines: number,
  overlapLines: number,
  maxChunkChars: number
): RawChunk[] {
  const lines = doc.content.split('\n');
  const chunks: RawChunk[] = [];
  if (lines.length === 0) return chunks;

  let i = 0;
  while (i < lines.length) {
    let end = i;
    let charLen = 0;
    const pickedLines: string[] = [];

    while (end < lines.length && pickedLines.length < chunkLines) {
      const line = lines[end];
      const addedLen = pickedLines.length === 0 ? line.length : line.length + 1;
      if (pickedLines.length > 0 && charLen + addedLen > maxChunkChars) {
        break;
      }
      if (pickedLines.length === 0 && line.length > maxChunkChars) {
        pickedLines.push(line.slice(0, maxChunkChars));
        charLen = maxChunkChars;
        end += 1;
        break;
      }
      pickedLines.push(line);
      charLen += addedLen;
      end += 1;
    }

    const text = pickedLines.join('\n');
    if (text.trim().length > 0) {
      const terms = tokenizeForBm25(`${doc.path} ${text}`);
      const tf = new Map<string, number>();
      for (const t of terms) {
        tf.set(t, (tf.get(t) ?? 0) + 1);
      }
      chunks.push({
        path: doc.path,
        startLine: i + 1,
        endLine: end,
        text,
        terms,
        tf,
      });
    }
    if (end >= lines.length) break;
    const effectiveOverlap = Math.min(overlapLines, Math.max(0, end - i - 1));
    i = Math.max(i + 1, end - effectiveOverlap);
  }

  return chunks;
}

/**
 * Retrieve the most relevant line-numbered chunks across `documents` for `query`
 * using BM25 + path/identifier boosts, strictly bounded by `maxTotalChars`.
 */
export function retrieveRelevantFileChunks(
  documents: readonly RagDocument[],
  query: string,
  options: RetrieveChunksOptions = {}
): RetrievedChunk[] {
  const maxChunks = options.maxChunks ?? 4;
  const maxTotalChars = options.maxTotalChars ?? 1800;
  const chunkLines = options.chunkLines ?? 28;
  const overlapLines = options.overlapLines ?? 6;
  const maxChunkChars = Math.max(260, Math.min(900, Math.floor(maxTotalChars / Math.max(1, Math.min(maxChunks, 2)))));
  const prioritySet = new Set(options.prioritizePaths ?? []);

  const validDocs = documents.filter((d) => d.content.trim().length > 0);
  if (validDocs.length === 0) return [];

  const allChunks: RawChunk[] = [];
  for (const doc of validDocs) {
    // Cap per-document chunking to first 3,000 lines for instant <3ms retrieval
    const boundedDoc =
      doc.content.length > 180_000
        ? { path: doc.path, content: doc.content.slice(0, 180_000) }
        : doc;
    const docChunks = splitDocumentIntoChunks(boundedDoc, chunkLines, overlapLines, maxChunkChars);
    for (const c of docChunks) {
      allChunks.push(c);
    }
  }
  if (allChunks.length === 0) return [];

  const queryTerms = Array.from(new Set(tokenizeForBm25(query)));
  const lowerQuery = query.toLowerCase();

  // If the user asked a broad summary question ("summarize this file") with no specific keywords,
  // return evenly sampled lead + middle/end chunks from the prioritized/first documents.
  if (queryTerms.length === 0) {
    const picked: RetrievedChunk[] = [];
    let usedChars = 0;
    const ordered = [...allChunks].sort((a, b) => {
      const aPri = prioritySet.has(a.path) ? 1 : 0;
      const bPri = prioritySet.has(b.path) ? 1 : 0;
      if (aPri !== bPri) return bPri - aPri;
      return a.startLine - b.startLine;
    });
    for (const chunk of ordered) {
      if (picked.length >= maxChunks) break;
      const trimmed =
        usedChars + chunk.text.length > maxTotalChars
          ? chunk.text.slice(0, Math.max(0, maxTotalChars - usedChars))
          : chunk.text;
      if (trimmed.length < 40) break;
      picked.push({
        path: chunk.path,
        startLine: chunk.startLine,
        endLine: chunk.endLine,
        text: trimmed,
        score: 1,
      });
      usedChars += trimmed.length;
    }
    return picked;
  }

  // Compute document frequency (DF) and average chunk length for BM25
  const N = allChunks.length;
  const df = new Map<string, number>();
  let totalLen = 0;
  for (const chunk of allChunks) {
    totalLen += chunk.terms.length;
    for (const q of queryTerms) {
      if (chunk.tf.has(q)) {
        df.set(q, (df.get(q) ?? 0) + 1);
      }
    }
  }
  const avgLen = Math.max(1, totalLen / N);
  const k1 = 1.5;
  const b = 0.75;

  const scored: RetrievedChunk[] = [];
  for (const chunk of allChunks) {
    let score = 0;
    const dl = chunk.terms.length;
    for (const q of queryTerms) {
      const f = chunk.tf.get(q) ?? 0;
      if (f <= 0) continue;
      const nq = df.get(q) ?? 0;
      const idf = Math.log(1 + (N - nq + 0.5) / (nq + 0.5));
      const num = f * (k1 + 1);
      const den = f + k1 * (1 - b + b * (dl / avgLen));
      score += idf * (num / den);
    }

    // Exact path / filename match bonus
    const lowerPath = chunk.path.toLowerCase();
    const baseName = lowerPath.split('/').pop() ?? lowerPath;
    if (lowerQuery.includes(baseName) || lowerQuery.includes(lowerPath)) {
      score += 2.5;
    }
    if (prioritySet.has(chunk.path)) {
      score = score > 0 ? score * 1.35 + 0.4 : 0.25;
    }

    if (score > 0) {
      scored.push({
        path: chunk.path,
        startLine: chunk.startLine,
        endLine: chunk.endLine,
        text: chunk.text,
        score,
      });
    }
  }

  // Fallback to lead chunks if no keyword matched (e.g., phrasing mismatch on attached file)
  if (scored.length === 0) {
    return retrieveRelevantFileChunks(validDocs, '', options);
  }

  scored.sort((a, b) => b.score - a.score || a.startLine - b.startLine);

  const selected: RetrievedChunk[] = [];
  let usedChars = 0;
  for (const cand of scored) {
    if (selected.length >= maxChunks) break;
    // Avoid near-duplicate overlapping chunks from the same file
    const overlapsExisting = selected.some(
      (s) =>
        s.path === cand.path &&
        Math.min(s.endLine, cand.endLine) - Math.max(s.startLine, cand.startLine) > Math.floor(overlapLines / 2)
    );
    if (overlapsExisting) continue;

    const remaining = maxTotalChars - usedChars;
    if (remaining < 120) break;
    const text = cand.text.length > remaining ? `${cand.text.slice(0, remaining - 3)}...` : cand.text;
    selected.push({ ...cand, text });
    usedChars += text.length;
  }

  return selected;
}

/**
 * Format retrieved BM25 passages into a tight, line-numbered prompt block.
 */
export function formatRetrievedChunksForPrompt(
  chunks: readonly RetrievedChunk[],
  header = 'Relevant workspace passages (retrieved automatically):'
): string {
  if (chunks.length === 0) return '';
  const body = chunks
    .map(
      (c) =>
        `File: ${c.path} (lines ${c.startLine}-${c.endLine})\n\`\`\`\n${c.text}\n\`\`\``
    )
    .join('\n\n');
  return (
    `${header}\n${body}\n` +
    `These passages are already provided above—answer directly without printing a bash, cat, or open command.`
  );
}
