/**
 * Browser Local PC Folder & File Ingestion Bridge
 *
 * Works seamlessly in TWO environments:
 * 1. Direct File System Access API (`window.showDirectoryPicker`) when running in a
 *    top-level Chromium tab — supports live read/write sync straight to PC disk.
 * 2. Universal Browser Fallback (`<input type="file" webkitdirectory>` + multi-file upload
 *    + drag-and-drop) when running inside cross-origin iframes (like AI Studio preview) or
 *    Firefox/Safari — loads real local folders & files into the workspace, Linux sandbox,
 *    Clifford Object Store, and chat prompt context.
 */

export interface MountedLocalFile {
  readonly path: string;
  readonly language: 'typescript' | 'rust' | 'markdown' | 'json';
  readonly content: string;
  readonly modified: boolean;
}

export type LocalFolderSyncMode = 'direct-disk' | 'browser-import';

export interface LocalFolderSession {
  readonly name: string;
  readonly rootHandle: FileSystemDirectoryHandle | null;
  readonly mode: LocalFolderSyncMode;
  readonly files: MountedLocalFile[];
  readonly skippedCount: number;
}

export interface UploadedFilesResult {
  readonly files: MountedLocalFile[];
  readonly skippedNames: string[];
  readonly warnings: string[];
}

const IGNORED_DIRS = new Set([
  '.git',
  'node_modules',
  'dist',
  'build',
  '.next',
  '.nuxt',
  '.venv',
  'venv',
  'target',
  '__pycache__',
  '.playwright-cli',
  '.cache',
  'coverage',
]);

const ALLOWED_DOT_DIRS = new Set(['.github', '.antigravity', '.agent', '.cursor']);

const MAX_FILES = 600;
const MAX_FILE_BYTES = 512 * 1024;
const MAX_PDF_BYTES = 4 * 1024 * 1024;

const TEXT_EXT_RE =
  /\.(ts|tsx|js|jsx|mjs|cjs|json|jsonl|md|mdx|txt|text|csv|tsv|py|rs|toml|yaml|yml|css|scss|less|html|htm|xml|svg|sh|bash|zsh|ps1|bat|c|h|cc|cpp|cxx|hpp|go|java|kt|kts|swift|rb|php|lua|r|sql|graphql|gql|proto|env|ini|conf|cfg|log|tex|gitignore|dockerignore|dockerfile|Makefile)$/i;

const EXTENSIONLESS_TEXT_NAMES = new Set([
  'Makefile',
  'Dockerfile',
  'README',
  'LICENSE',
  'CHANGELOG',
  'Procfile',
  'Gemfile',
  'Rakefile',
  'Justfile',
  'Vagrantfile',
  'Caddyfile',
]);

export function isRunningInIframe(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return window.self !== window.top;
  } catch {
    return true;
  }
}

export function isLocalFolderPickerSupported(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof (window as unknown as { showDirectoryPicker?: unknown }).showDirectoryPicker === 'function'
  );
}

/**
 * `showDirectoryPicker` throws `SecurityError: Cross origin sub frames aren't allowed to show a file picker`
 * when called inside cross-origin iframes (such as AI Studio preview). Only use it directly when top-level.
 */
export function canUseDirectDiskPicker(): boolean {
  return isLocalFolderPickerSupported() && !isRunningInIframe();
}

export function inferWorkspaceLanguage(filePath: string): 'typescript' | 'rust' | 'markdown' | 'json' {
  const lower = filePath.toLowerCase();
  if (lower.endsWith('.rs')) return 'rust';
  if (lower.endsWith('.md') || lower.endsWith('.mdx') || lower.endsWith('.txt') || lower.endsWith('.log') || lower.endsWith('.csv') || lower.endsWith('.tsv')) {
    return 'markdown';
  }
  if (lower.endsWith('.json') || lower.endsWith('.jsonl')) return 'json';
  return 'typescript';
}

export function isPdfFileName(name: string, mimeType?: string): boolean {
  return name.toLowerCase().endsWith('.pdf') || mimeType === 'application/pdf';
}

export function isReadableSourceFile(name: string, mimeType?: string): boolean {
  const base = name.split('/').pop() ?? name;
  if (EXTENSIONLESS_TEXT_NAMES.has(base)) return true;
  if (TEXT_EXT_RE.test(base)) return true;
  if (mimeType && (mimeType.startsWith('text/') || mimeType === 'application/json' || mimeType === 'application/xml')) {
    return true;
  }
  return false;
}

export function hasIgnoredDirSegment(segments: readonly string[]): boolean {
  for (let i = 0; i < segments.length - 1; i++) {
    const seg = segments[i];
    if (IGNORED_DIRS.has(seg) || (seg.startsWith('.') && !ALLOWED_DOT_DIRS.has(seg))) {
      return true;
    }
  }
  return false;
}

export function parseSimpleGitignore(content: string): string[] {
  return content
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith('#') && !line.startsWith('!'));
}

export function isPathIgnoredByGitignore(
  relPath: string,
  patterns: readonly string[]
): boolean {
  if (patterns.length === 0) return false;
  const normalized = relPath.replace(/^\/+/, '');
  const segments = normalized.split('/');
  const base = segments[segments.length - 1] ?? normalized;

  for (const rawPattern of patterns) {
    const dirOnly = rawPattern.endsWith('/');
    const pat = rawPattern.replace(/^\/+/, '').replace(/\/+$/, '');
    if (!pat) continue;

    if (pat.includes('*')) {
      const escaped = pat
        .replace(/[.+?^${}()|[\]\\]/g, '\\$&')
        .replace(/\*/g, '.*');
      const rx = new RegExp(`^${escaped}$`);
      if (pat.includes('/')) {
        if (rx.test(normalized)) return true;
      } else if (rx.test(base) || segments.some((seg) => rx.test(seg))) {
        return true;
      }
      continue;
    }

    if (pat.includes('/')) {
      if (normalized === pat || normalized.startsWith(`${pat}/`)) return true;
    } else if (dirOnly) {
      if (segments.slice(0, -1).includes(pat) || normalized === pat) return true;
    } else if (segments.includes(pat) || base === pat) {
      return true;
    }
  }
  return false;
}

function decodePdfLiteralString(raw: string): string {
  let out = '';
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (ch === '\\' && i + 1 < raw.length) {
      const next = raw[++i];
      if (next === 'n') out += '\n';
      else if (next === 'r') out += '\r';
      else if (next === 't') out += '\t';
      else if (next === 'b') out += '\b';
      else if (next === 'f') out += '\f';
      else if (next === '(' || next === ')' || next === '\\') out += next;
      else if (/[0-7]/.test(next)) {
        let oct = next;
        while (oct.length < 3 && i + 1 < raw.length && /[0-7]/.test(raw[i + 1])) {
          oct += raw[++i];
        }
        out += String.fromCharCode(parseInt(oct, 8));
      } else {
        out += next;
      }
    } else {
      out += ch;
    }
  }
  return out;
}

function extractTextOpsFromPdfChunk(chunk: string): string[] {
  const parts: string[] = [];
  const btRegex = /BT([\s\S]*?)ET/g;
  let blockMatch: RegExpExecArray | null;
  while ((blockMatch = btRegex.exec(chunk)) !== null) {
    const body = blockMatch[1];
    const lineChunks: string[] = [];
    // Match either `(text) Tj` or `[(text) -20 (more)] TJ`
    const opRegex = /\(((?:\\.|[^\\)])*)\)\s*Tj|\[((?:\\.|[^\]])*)\]\s*TJ/g;
    let opMatch: RegExpExecArray | null;
    while ((opMatch = opRegex.exec(body)) !== null) {
      if (opMatch[1] !== undefined) {
        const decoded = decodePdfLiteralString(opMatch[1]);
        if (decoded) lineChunks.push(decoded);
      } else if (opMatch[2] !== undefined) {
        const inner = opMatch[2];
        const segRegex = /\(((?:\\.|[^\\)])*)\)/g;
        let segMatch: RegExpExecArray | null;
        let joined = '';
        while ((segMatch = segRegex.exec(inner)) !== null) {
          joined += decodePdfLiteralString(segMatch[1]);
        }
        if (joined) lineChunks.push(joined);
      }
    }
    if (lineChunks.length > 0) {
      parts.push(lineChunks.join(' ').replace(/\s+/g, ' ').trim());
    }
  }
  return parts;
}

async function tryInflateFlateBytes(bytes: Uint8Array): Promise<string | null> {
  if (typeof DecompressionStream === 'undefined') return null;
  for (const format of ['deflate', 'deflate-raw'] as const) {
    try {
      const ds = new DecompressionStream(format);
      const writer = ds.writable.getWriter();
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      void writer.write(copy).then(() => writer.close()).catch(() => {});
      const inflated = await new Response(ds.readable).arrayBuffer();
      return new TextDecoder('latin1').decode(inflated);
    } catch {
      // Try next deflate format
    }
  }
  return null;
}

/**
 * Pure client-side PDF text extractor (no external servers).
 * Extracts readable text from uncompressed PDF streams and FlateDecode-compressed streams.
 */
export async function extractTextFromPdfBytes(bytes: Uint8Array): Promise<string> {
  const latin1 = new TextDecoder('latin1').decode(bytes);
  const extractedLines: string[] = [];

  // 1. Direct uncompressed BT...ET text blocks
  extractedLines.push(...extractTextOpsFromPdfChunk(latin1));

  // 2. Attempt FlateDecode stream inflation when browser DecompressionStream is available
  let searchPos = 0;
  let streamsChecked = 0;
  while (streamsChecked < 48) {
    const streamIdx = latin1.indexOf('stream', searchPos);
    if (streamIdx === -1) break;
    let start = streamIdx + 6;
    if (latin1[start] === '\r' && latin1[start + 1] === '\n') start += 2;
    else if (latin1[start] === '\n' || latin1[start] === '\r') start += 1;
    const endIdx = latin1.indexOf('endstream', start);
    if (endIdx === -1) break;
    searchPos = endIdx + 9;
    streamsChecked++;

    const headerWindow = latin1.slice(Math.max(0, streamIdx - 220), streamIdx);
    if (!headerWindow.includes('FlateDecode')) continue;

    let trimEnd = endIdx;
    while (trimEnd > start && (bytes[trimEnd - 1] === 0x0a || bytes[trimEnd - 1] === 0x0d)) {
      trimEnd--;
    }
    if (trimEnd <= start || trimEnd - start > 1024 * 1024) continue;

    const inflated = await tryInflateFlateBytes(bytes.subarray(start, trimEnd));
    if (inflated && inflated.includes('BT')) {
      extractedLines.push(...extractTextOpsFromPdfChunk(inflated));
    }
  }

  const cleaned = extractedLines
    .map((line) => line.replace(/[^\x20-\x7E\t\n\u00A0-\u024F]/g, '').trim())
    .filter((line) => line.length > 0);

  return cleaned.join('\n').trim();
}

async function readSingleBrowserFile(
  file: File
): Promise<{ content: string; effectiveExt?: string } | { skipReason: string }> {
  if (isPdfFileName(file.name, file.type)) {
    if (file.size > MAX_PDF_BYTES) {
      return { skipReason: `${file.name} exceeds 4 MB PDF limit` };
    }
    const buf = await file.arrayBuffer();
    const extracted = await extractTextFromPdfBytes(new Uint8Array(buf));
    if (!extracted) {
      return {
        skipReason: `${file.name} appears to be a scanned/image-only PDF (no selectable text found)`,
      };
    }
    return {
      content: `# Extracted PDF Text: ${file.name}\n\n${extracted}\n`,
      effectiveExt: '.md',
    };
  }

  if (file.size > MAX_FILE_BYTES) {
    return { skipReason: `${file.name} exceeds 512 KB text limit` };
  }

  const text = await file.text();
  // Reject binary payloads containing null bytes unless explicitly known text
  if (text.includes('\u0000')) {
    return { skipReason: `${file.name} is a binary file (only text/code/PDF documents can be read)` };
  }
  return { content: text };
}

async function walkDirectoryHandle(
  dirHandle: FileSystemDirectoryHandle,
  prefix: string,
  out: MountedLocalFile[],
  stats: { skipped: number },
  gitignorePatterns: readonly string[] = []
): Promise<void> {
  if (out.length >= MAX_FILES) return;

  const entries: Array<[string, FileSystemHandle]> = [];
  const iterable = dirHandle as unknown as {
    entries(): AsyncIterableIterator<[string, FileSystemHandle]>;
  };
  for await (const [name, handle] of iterable.entries()) {
    entries.push([name, handle]);
  }
  entries.sort((a, b) => a[0].localeCompare(b[0]));

  let activePatterns = gitignorePatterns;
  if (!prefix) {
    const giEntry = entries.find(([n, h]) => n === '.gitignore' && h.kind === 'file');
    if (giEntry) {
      try {
        const giFile = await (giEntry[1] as FileSystemFileHandle).getFile();
        if (giFile.size <= MAX_FILE_BYTES) {
          activePatterns = parseSimpleGitignore(await giFile.text());
        }
      } catch {
        // ignore unreadable .gitignore
      }
    }
  }

  for (const [name, handle] of entries) {
    if (out.length >= MAX_FILES) break;
    const relPath = prefix ? `${prefix}/${name}` : name;
    if (handle.kind === 'directory') {
      if (IGNORED_DIRS.has(name) || (name.startsWith('.') && !ALLOWED_DOT_DIRS.has(name))) continue;
      if (isPathIgnoredByGitignore(`${relPath}/`, activePatterns)) continue;
      await walkDirectoryHandle(
        handle as FileSystemDirectoryHandle,
        relPath,
        out,
        stats,
        activePatterns
      );
    } else if (handle.kind === 'file') {
      if (isPathIgnoredByGitignore(relPath, activePatterns)) {
        stats.skipped++;
        continue;
      }
      if (!isReadableSourceFile(name) && !isPdfFileName(name)) {
        stats.skipped++;
        continue;
      }
      try {
        const file = await (handle as FileSystemFileHandle).getFile();
        const result = await readSingleBrowserFile(file);
        if ('skipReason' in result) {
          stats.skipped++;
          continue;
        }
        const storedPath = result.effectiveExt && !relPath.endsWith(result.effectiveExt)
          ? `${relPath}${result.effectiveExt}`
          : relPath;
        out.push({
          path: storedPath,
          language: inferWorkspaceLanguage(storedPath),
          content: result.content,
          modified: false,
        });
      } catch {
        stats.skipped++;
      }
    }
  }
}

export async function pickLocalPcFolderDirect(): Promise<LocalFolderSession> {
  if (!canUseDirectDiskPicker()) {
    throw new DOMException(
      'Direct folder picker is unavailable inside embedded frames; using universal folder import.',
      'SecurityError'
    );
  }
  const picker = (
    window as unknown as {
      showDirectoryPicker: (opts?: { mode?: 'read' | 'readwrite' }) => Promise<FileSystemDirectoryHandle>;
    }
  ).showDirectoryPicker;
  const rootHandle = await picker({ mode: 'readwrite' });
  const files: MountedLocalFile[] = [];
  const stats = { skipped: 0 };
  await walkDirectoryHandle(rootHandle, '', files, stats);
  return {
    name: rootHandle.name,
    rootHandle,
    mode: 'direct-disk',
    files,
    skippedCount: stats.skipped,
  };
}

/**
 * Universal local folder importer backed by `<input type="file" webkitdirectory multiple />`.
 * Works inside cross-origin iframes (AI Studio preview) and across Chrome, Edge, Firefox, and Safari.
 */
export async function ingestFolderFileList(
  fileList: FileList | readonly File[]
): Promise<LocalFolderSession> {
  const rawFiles = Array.from(fileList);
  const files: MountedLocalFile[] = [];
  let skippedCount = 0;

  // Detect shared top-level directory name from webkitRelativePath
  let rootName = 'local-folder';
  const relPaths = rawFiles.map((f) => {
    const withRel = f as File & { webkitRelativePath?: string };
    return (withRel.webkitRelativePath || f.name).replace(/\\/g, '/').replace(/^\/+/, '');
  });
  const firstSlash = relPaths[0]?.indexOf('/') ?? -1;
  if (firstSlash > 0) {
    const candidateRoot = relPaths[0].slice(0, firstSlash);
    if (relPaths.every((p) => p.startsWith(`${candidateRoot}/`))) {
      rootName = candidateRoot;
    }
  }

  const paired = rawFiles
    .map((file, idx) => ({ file, rawRel: relPaths[idx] }))
    .sort((a, b) => a.rawRel.localeCompare(b.rawRel));

  let gitignorePatterns: string[] = [];
  const rootGi = paired.find(({ rawRel }) => {
    const stripped = rawRel.startsWith(`${rootName}/`) ? rawRel.slice(rootName.length + 1) : rawRel;
    return stripped === '.gitignore';
  });
  if (rootGi && rootGi.file.size <= MAX_FILE_BYTES) {
    try {
      gitignorePatterns = parseSimpleGitignore(await rootGi.file.text());
    } catch {
      // ignore
    }
  }

  for (const { file, rawRel } of paired) {
    if (files.length >= MAX_FILES) {
      skippedCount++;
      continue;
    }
    const stripped =
      rawRel.startsWith(`${rootName}/`) ? rawRel.slice(rootName.length + 1) : rawRel;
    const segments = stripped.split('/').filter(Boolean);
    if (segments.length === 0 || hasIgnoredDirSegment(segments)) {
      continue;
    }
    const cleanRel = segments.join('/');
    if (isPathIgnoredByGitignore(cleanRel, gitignorePatterns)) {
      skippedCount++;
      continue;
    }
    const fileName = segments[segments.length - 1];
    if (!isReadableSourceFile(fileName, file.type) && !isPdfFileName(fileName, file.type)) {
      skippedCount++;
      continue;
    }
    try {
      const result = await readSingleBrowserFile(file);
      if ('skipReason' in result) {
        skippedCount++;
        continue;
      }
      const cleanRel = segments.join('/');
      const storedPath =
        result.effectiveExt && !cleanRel.endsWith(result.effectiveExt)
          ? `${cleanRel}${result.effectiveExt}`
          : cleanRel;
      files.push({
        path: storedPath,
        language: inferWorkspaceLanguage(storedPath),
        content: result.content,
        modified: false,
      });
    } catch {
      skippedCount++;
    }
  }

  return {
    name: rootName,
    rootHandle: null,
    mode: 'browser-import',
    files,
    skippedCount,
  };
}

/**
 * Ingests one or more individual files uploaded via `<input type="file" multiple>` or drag-and-drop.
 */
export async function ingestUploadedFiles(
  fileList: FileList | readonly File[],
  existingPaths: readonly string[] = []
): Promise<UploadedFilesResult> {
  const rawFiles = Array.from(fileList);
  const files: MountedLocalFile[] = [];
  const skippedNames: string[] = [];
  const warnings: string[] = [];
  const taken = new Set(existingPaths);

  for (const file of rawFiles) {
    const safeName = file.name.replace(/[\\/]+/g, '_').replace(/^\.+/, '') || 'uploaded_file.txt';
    const isSupported = isReadableSourceFile(safeName, file.type) || isPdfFileName(safeName, file.type);

    // Even for unknown extensions (e.g. .dat, .cfg, .prompt), try reading if small & non-binary
    if (!isSupported && file.size > MAX_FILE_BYTES) {
      skippedNames.push(file.name);
      warnings.push(`${file.name} is too large or unsupported for local text ingestion.`);
      continue;
    }

    try {
      const result = await readSingleBrowserFile(file);
      if ('skipReason' in result) {
        skippedNames.push(file.name);
        warnings.push(result.skipReason);
        continue;
      }
      const basePath =
        result.effectiveExt && !safeName.endsWith(result.effectiveExt)
          ? `uploads/${safeName}${result.effectiveExt}`
          : `uploads/${safeName}`;
      let targetPath = basePath;
      let suffix = 2;
      while (taken.has(targetPath)) {
        const dotIdx = basePath.lastIndexOf('.');
        targetPath =
          dotIdx > 0
            ? `${basePath.slice(0, dotIdx)}_${suffix}${basePath.slice(dotIdx)}`
            : `${basePath}_${suffix}`;
        suffix++;
      }
      taken.add(targetPath);
      files.push({
        path: targetPath,
        language: inferWorkspaceLanguage(targetPath),
        content: result.content,
        modified: false,
      });
    } catch {
      skippedNames.push(file.name);
      warnings.push(`Could not read ${file.name}.`);
    }
  }

  return { files, skippedNames, warnings };
}

/**
 * Formats attached workspace/uploaded files into a concise prompt block that fits safely inside
 * local `.uor-r4` KV cache budgets (Qwen2.5 / Gemma-4 E4B) as well as external OpenAI endpoints.
 */
export function formatAttachedFilesForPrompt(
  attached: readonly Pick<MountedLocalFile, 'path' | 'content'>[],
  maxTotalChars = 3600
): string {
  if (attached.length === 0 || maxTotalChars <= 0) return '';
  const perFileBudget = Math.max(400, Math.floor(maxTotalChars / attached.length));
  const sections: string[] = [];

  for (const file of attached) {
    const totalLines = file.content.split('\n').length;
    const isTruncated = file.content.length > perFileBudget;
    const excerpt = isTruncated
      ? `${file.content.slice(0, perFileBudget)}\n... [truncated — ${file.content.length - perFileBudget} more chars; call workspace_read("${file.path}") or workspace_grep to inspect the rest]`
      : file.content;
    sections.push(`File: ${file.path} (${totalLines} lines)\n\`\`\`\n${excerpt}\n\`\`\``);
  }

  return (
    `Attached files (ingested and ready to read):\n${sections.join('\n\n')}\n` +
    `The attached file content is already provided above—answer directly without printing a bash, cat, or open command to open it.`
  );
}

export async function readLocalPcFolderFiles(
  rootHandle: FileSystemDirectoryHandle
): Promise<MountedLocalFile[]> {
  const files: MountedLocalFile[] = [];
  const stats = { skipped: 0 };
  await walkDirectoryHandle(rootHandle, '', files, stats);
  return files;
}

export async function writeLocalPcFile(
  rootHandle: FileSystemDirectoryHandle,
  relPath: string,
  content: string
): Promise<void> {
  const parts = relPath
    .replace(/^\/+/, '')
    .split('/')
    .filter((p) => p.length > 0 && p !== '.' && p !== '..');
  if (parts.length === 0) throw new Error('Invalid local file path.');

  let currentDir = rootHandle;
  for (let i = 0; i < parts.length - 1; i++) {
    currentDir = await currentDir.getDirectoryHandle(parts[i], { create: true });
  }
  const fileHandle = await currentDir.getFileHandle(parts[parts.length - 1], { create: true });
  const writable = await fileHandle.createWritable();
  await writable.write(content);
  await writable.close();
}

export async function deleteLocalPcFile(
  rootHandle: FileSystemDirectoryHandle,
  relPath: string
): Promise<void> {
  const parts = relPath
    .replace(/^\/+/, '')
    .split('/')
    .filter((p) => p.length > 0 && p !== '.' && p !== '..');
  if (parts.length === 0) return;

  let currentDir = rootHandle;
  for (let i = 0; i < parts.length - 1; i++) {
    currentDir = await currentDir.getDirectoryHandle(parts[i], { create: false });
  }
  await currentDir.removeEntry(parts[parts.length - 1]);
}

export function downloadWorkspaceFileToPc(filePath: string, content: string): void {
  if (typeof document === 'undefined') return;
  const filename = filePath.split('/').pop() || 'file.txt';
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const FOLDER_HANDLE_DB = 'uor-r4-folder-handles-v1';
const FOLDER_HANDLE_STORE = 'handles';
const LAST_FOLDER_KEY = 'last-folder';

function openFolderHandleDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(FOLDER_HANDLE_DB, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(FOLDER_HANDLE_STORE)) {
          db.createObjectStore(FOLDER_HANDLE_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveRememberedFolderHandle(handle: FileSystemDirectoryHandle): Promise<void> {
  const db = await openFolderHandleDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(FOLDER_HANDLE_STORE, 'readwrite');
      tx.objectStore(FOLDER_HANDLE_STORE).put(handle, LAST_FOLDER_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function loadRememberedFolderHandle(): Promise<{
  name: string;
  handle: FileSystemDirectoryHandle;
} | null> {
  const db = await openFolderHandleDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(FOLDER_HANDLE_STORE, 'readonly');
      const req = tx.objectStore(FOLDER_HANDLE_STORE).get(LAST_FOLDER_KEY);
      req.onsuccess = () => {
        const handle = req.result as FileSystemDirectoryHandle | undefined;
        if (handle && typeof handle.name === 'string') {
          resolve({ name: handle.name, handle });
        } else {
          resolve(null);
        }
      };
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function clearRememberedFolderHandle(): Promise<void> {
  const db = await openFolderHandleDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(FOLDER_HANDLE_STORE, 'readwrite');
      tx.objectStore(FOLDER_HANDLE_STORE).delete(LAST_FOLDER_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function reconnectRememberedFolderHandle(
  handle: FileSystemDirectoryHandle
): Promise<LocalFolderSession> {
  type PermissionCapable = FileSystemDirectoryHandle & {
    queryPermission?: (opts: { mode: 'read' | 'readwrite' }) => Promise<PermissionState>;
    requestPermission?: (opts: { mode: 'read' | 'readwrite' }) => Promise<PermissionState>;
  };
  const h = handle as PermissionCapable;
  let perm: PermissionState = 'granted';
  if (typeof h.queryPermission === 'function') {
    perm = await h.queryPermission({ mode: 'readwrite' });
  }
  if (perm !== 'granted' && typeof h.requestPermission === 'function') {
    perm = await h.requestPermission({ mode: 'readwrite' });
  }
  if (perm !== 'granted') {
    throw new Error(`Permission denied to reconnect "${handle.name}".`);
  }
  const files: MountedLocalFile[] = [];
  const stats = { skipped: 0 };
  await walkDirectoryHandle(handle, '', files, stats);
  return {
    name: handle.name,
    rootHandle: handle,
    mode: 'direct-disk',
    files,
    skippedCount: stats.skipped,
  };
}
