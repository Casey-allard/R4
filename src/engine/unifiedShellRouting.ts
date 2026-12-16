// Pure command routing & classification for the Unified Client-Side Browser Linux Runtime.
// Combines three 100% client-side engines sharing /workspace (IndexedDB):
//   1. 'pyodide'   : Real CPython 3.12 WebAssembly + micropip (`python`, `python3`, `pip`, `pip3`, `pytest`)
//   2. 'mvm-rv64'  : Instant (<100ms) RV64IMAC MVM MicroVM (`cc`, `make`, `git`, `jq`, `curl`, CoW POSIX)
//   3. 'linux-v86' : Full x86 Linux 6.18.7 kernel + interactive PTY (`vi`, `dmesg`, `ip`, `ping`, `mount`, etc.)

export type UnifiedRuntimeTarget = 'pyodide' | 'mvm-rv64' | 'linux-v86';

export interface ParsedPythonCommand {
  readonly kind: 'python-version' | 'python-code' | 'python-file' | 'python-module' | 'python-repl' | 'pip-install' | 'pip-list' | 'pip-uninstall' | 'pip-show' | 'install-python';
  readonly code?: string;
  readonly filePath?: string;
  readonly moduleName?: string;
  readonly args: readonly string[];
  readonly packages?: readonly string[];
}

export interface RoutedCommandSegment {
  readonly raw: string;
  readonly effectiveCommand: string;
  readonly target: UnifiedRuntimeTarget;
  readonly explicitPrefix: boolean;
  readonly pythonSpec?: ParsedPythonCommand;
  readonly op: '&&' | ';' | null;
}

const LINUX_KERNEL_OR_TTY_CMDS = new Set([
  'vi',
  'vim',
  'dmesg',
  'mount',
  'umount',
  'mountpoint',
  'ip',
  'ifconfig',
  'route',
  'netstat',
  'ping',
  'vmstat',
  'watch',
  'sysctl',
  'crond',
  'syslogd',
  'klogd',
  'stty',
  'setarch',
  'linux32',
  'linux64',
  'dd',
  'more',
  'top',
  'kill',
  'pidof',
  'sleep',
  'usleep',
  'setpriv',
  'setserial',
  'lsattr',
  'chattr',
  'mknod',
  'cpio',
  'su',
]);

const MVM_SPECIALTY_CMDS = new Set([
  'cc',
  'mvm-cc',
  'gcc',
  'clang',
  'make',
  'git',
  'jq',
  'pkg',
  'curl',
  'fetch',
  'net-fetch',
  'net-status',
  'stitch-status',
  'stitch-fetch',
]);

export const PREINSTALLED_SYSTEM_PKGS = new Set([
  'build-essential',
  'gcc',
  'g++',
  'clang',
  'make',
  'cmake',
  'git',
  'curl',
  'wget',
  'jq',
  'bash',
  'sh',
  'sudo',
  'ca-certificates',
  'vim',
  'vi',
  'nano',
  'coreutils',
  'findutils',
  'grep',
  'sed',
  'gawk',
  'tar',
  'gzip',
  'unzip',
  'nodejs',
  'npm',
  'python3-dev',
  'python3-venv',
  'python3-setuptools',
  'python3-wheel',
  'python3-pip',
  'pip',
  'pip3',
]);

export function normalizeDebianPythonPkg(pkg: string): string {
  const clean = pkg.trim();
  const lower = clean.toLowerCase();
  if (lower.startsWith('python3-') && !PREINSTALLED_SYSTEM_PKGS.has(lower)) {
    return clean.slice('python3-'.length);
  }
  if (lower.startsWith('python-') && !PREINSTALLED_SYSTEM_PKGS.has(lower)) {
    return clean.slice('python-'.length);
  }
  return clean;
}

/**
 * Strips leading `sudo` (and flags like `-E`, `-H`, `-n`, `-u <user>`) and normalizes
 * BusyBox `ash`-incompatible shell constructs (`set -euo pipefail`, `set -o pipefail`,
 * `source <file>`) at unquoted command-start boundaries (`&&`, `||`, `;`, `|`, newlines),
 * while preserving quoted text verbatim.
 */
export function sanitizeLinuxCommand(raw: string): string {
  const src = String(raw || '');
  let out = '';
  let i = 0;
  let quote: '"' | "'" | null = null;
  let atCmdStart = true;

  const consumeSudoAtCursor = (): boolean => {
    let j = i;
    while (j < src.length && (src[j] === ' ' || src[j] === '\t')) j += 1;
    const slice = src.slice(j);
    const m = /^(?:\/usr\/bin\/|\/bin\/)?sudo(?=$|[\s;|&])/i.exec(slice);
    if (!m) return false;
    j += m[0].length;
    while (j < src.length) {
      while (j < src.length && (src[j] === ' ' || src[j] === '\t')) j += 1;
      const rest = src.slice(j);
      if (rest.startsWith('--') && (rest.length === 2 || /[\s;|&]/.test(rest[2]))) {
        j += 2;
        break;
      }
      const argOpt = /^-(?:u|g|C|p|h|R|T)\s+\S+/.exec(rest);
      if (argOpt) {
        j += argOpt[0].length;
        continue;
      }
      const boolOpt = /^-[A-Za-z]+(?=$|[\s;|&])/.exec(rest);
      if (boolOpt) {
        j += boolOpt[0].length;
        continue;
      }
      break;
    }
    while (j < src.length && (src[j] === ' ' || src[j] === '\t')) j += 1;
    i = j;
    return true;
  };

  const rewriteAshCompatAtCursor = (): boolean => {
    const rest = src.slice(i);
    // BusyBox ash does not support bash's `set -o pipefail` / `set -euo pipefail`
    const setCombined = /^set\s+((?:-[A-Za-z]+\s+)*)-([A-Za-z]*)o([A-Za-z]*)\s+pipefail(?=$|[\s;|&])/.exec(
      rest
    );
    if (setCombined) {
      const priorFlags = setCombined[1].trim();
      const mergedFlags = (setCombined[2] + setCombined[3]).trim();
      const parts = ['set'];
      if (priorFlags) parts.push(priorFlags);
      if (mergedFlags) parts.push(`-${mergedFlags}`);
      out += parts.length > 1 ? parts.join(' ') : 'true';
      i += setCombined[0].length;
      return true;
    }
    const setPlusO = /^set\s+\+o\s+pipefail(?=$|[\s;|&])/.exec(rest);
    if (setPlusO) {
      out += 'true';
      i += setPlusO[0].length;
      return true;
    }
    // BusyBox ash uses POSIX `. <file>` instead of `source <file>`
    const sourceMatch = /^source(?=\s+\S)/.exec(rest);
    if (sourceMatch) {
      out += '.';
      i += sourceMatch[0].length;
      return true;
    }
    return false;
  };

  while (i < src.length) {
    if (quote === null && atCmdStart) {
      // Preserve leading spaces before the first real command, only trim sudo prefix
      let spacesEnd = i;
      while (spacesEnd < src.length && (src[spacesEnd] === ' ' || src[spacesEnd] === '\t')) {
        spacesEnd += 1;
      }
      if (spacesEnd > i) {
        out += src.slice(i, spacesEnd);
        i = spacesEnd;
      }
      while (consumeSudoAtCursor()) {
        // strip repeated sudo prefixes if any
      }
      atCmdStart = false;
      if (i >= src.length) break;
      if (rewriteAshCompatAtCursor()) {
        continue;
      }
    }

    const ch = src[i];
    if (quote) {
      out += ch;
      if (ch === '\\' && quote === '"' && i + 1 < src.length) {
        out += src[i + 1];
        i += 2;
        continue;
      }
      if (ch === quote) quote = null;
      i += 1;
      continue;
    }

    if (ch === '\\' && i + 1 < src.length) {
      out += ch + src[i + 1];
      i += 2;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      out += ch;
      i += 1;
      continue;
    }
    if (ch === '&' && src[i + 1] === '&') {
      out += '&&';
      i += 2;
      atCmdStart = true;
      continue;
    }
    if (ch === '|' && src[i + 1] === '|') {
      out += '||';
      i += 2;
      atCmdStart = true;
      continue;
    }
    if (ch === ';' || ch === '|' || ch === '\n') {
      out += ch;
      i += 1;
      atCmdStart = true;
      continue;
    }
    out += ch;
    i += 1;
  }

  return out.trim();
}

/**
 * Splits a shell command line into tokens respecting single/double quotes and backslash escapes.
 */
export function tokenizeShellArgs(raw: string): string[] {
  const out: string[] = [];
  let cur = '';
  let quote: '"' | "'" | null = null;
  let hasToken = false;

  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (quote) {
      if (ch === '\\' && quote === '"' && i + 1 < raw.length) {
        const next = raw[i + 1];
        if (next === '"' || next === '\\' || next === '$' || next === '`') {
          cur += next;
          i += 1;
          continue;
        }
      }
      if (ch === quote) {
        quote = null;
        continue;
      }
      cur += ch;
      continue;
    }
    if (ch === '\\' && i + 1 < raw.length) {
      cur += raw[++i];
      hasToken = true;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      hasToken = true;
      continue;
    }
    if (/\s/.test(ch)) {
      if (hasToken) {
        out.push(cur);
        cur = '';
        hasToken = false;
      }
      continue;
    }
    cur += ch;
    hasToken = true;
  }
  if (hasToken) out.push(cur);
  return out;
}

/**
 * Splits unquoted `&&` and `;` command lists while preserving quotes and pipes inside segments.
 */
export function splitShellSegments(
  raw: string
): Array<{ cmd: string; op: '&&' | ';' | null }> {
  const parts: Array<{ cmd: string; op: '&&' | ';' | null }> = [];
  let cur = '';
  let quote: '"' | "'" | null = null;
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (quote) {
      cur += ch;
      if (ch === '\\' && quote === '"' && i + 1 < raw.length) {
        cur += raw[++i];
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '\\' && i + 1 < raw.length) {
      cur += ch + raw[++i];
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      cur += ch;
      continue;
    }
    if (ch === '&' && raw[i + 1] === '&') {
      if (cur.trim()) parts.push({ cmd: cur.trim(), op: '&&' });
      cur = '';
      i += 1;
      continue;
    }
    if (ch === ';') {
      if (cur.trim()) parts.push({ cmd: cur.trim(), op: ';' });
      cur = '';
      continue;
    }
    cur += ch;
  }
  if (cur.trim()) parts.push({ cmd: cur.trim(), op: null });
  return parts;
}

/**
 * Parses Python / pip / "install python" commands for Pyodide WebAssembly execution.
 * Returns null if the command is not a Python/pip command.
 */
export function parsePythonCommand(raw: string): ParsedPythonCommand | null {
  const trimmed = sanitizeLinuxCommand(raw).trim();
  if (!trimmed) return null;

  // Handle explicit package-manager requests to install Python (e.g. `apt install python3`, `apk add python3`, `install python`)
  if (
    /^(?:(?:apt(?:-get)?|apk|yum|dnf|brew|pkg)\s+(?:install|add)\s+(?:-[a-zA-Z]+\s+)*(?:python3?(?:-[a-z0-9._-]+)?|python3-pip|pip3?)|install[-\s]+python3?)(?:\s|$)/i.test(
      trimmed
    )
  ) {
    const tokens = tokenizeShellArgs(trimmed);
    const extraPkgs = tokens
      .filter(
        (t) =>
          !/^(apt|apt-get|apk|yum|dnf|brew|pkg|install|add|install-python3?|python3?|python3-pip|pip3?|-y|--yes|-q|--quiet)$/i.test(
            t
          ) && !t.startsWith('-')
      )
      .filter((t) => !PREINSTALLED_SYSTEM_PKGS.has(t.toLowerCase()))
      .map(normalizeDebianPythonPkg)
      .filter((t) => t.length > 0 && !PREINSTALLED_SYSTEM_PKGS.has(t.toLowerCase()));
    return {
      kind: 'install-python',
      args: [],
      packages: extraPkgs,
    };
  }

  const tokens = tokenizeShellArgs(trimmed);
  if (tokens.length === 0) return null;

  // Strip leading `env` or simple VAR=VAL assignments if present
  let idx = 0;
  while (idx < tokens.length && /^[A-Za-z_][A-Za-z0-9_]*=/.test(tokens[idx])) {
    idx += 1;
  }
  const head = (tokens[idx] || '').toLowerCase();
  const rest = tokens.slice(idx + 1);

  if (head === 'pip' || head === 'pip3' || head === 'micropip') {
    return parsePipSubcommand(rest);
  }

  if (head === 'pytest') {
    return {
      kind: 'python-module',
      moduleName: 'pytest',
      args: rest,
    };
  }

  if (head === 'python' || head === 'python3' || head === 'py') {
    if (rest.length === 0) {
      return { kind: 'python-repl', args: [] };
    }
    const first = rest[0];
    if (first === '-V' || first === '--version') {
      return { kind: 'python-version', args: [] };
    }
    if (first === '-c') {
      return {
        kind: 'python-code',
        code: rest[1] ?? '',
        args: rest.slice(2),
      };
    }
    if (first.startsWith('-c') && first.length > 2) {
      return {
        kind: 'python-code',
        code: first.slice(2),
        args: rest.slice(1),
      };
    }
    if (first === '-m' && rest[1]) {
      const mod = rest[1];
      const modArgs = rest.slice(2);
      if (mod === 'pip' || mod === 'micropip') {
        return parsePipSubcommand(modArgs);
      }
      return {
        kind: 'python-module',
        moduleName: mod,
        args: modArgs,
      };
    }
    if (first === '-i' && rest.length === 1) {
      return { kind: 'python-repl', args: [] };
    }
    // Skip common flags like -u, -B before script path
    let scriptIdx = 0;
    while (scriptIdx < rest.length && /^-[uBEOsS]+$/.test(rest[scriptIdx])) {
      scriptIdx += 1;
    }
    if (scriptIdx >= rest.length) {
      return { kind: 'python-repl', args: [] };
    }
    if (rest[scriptIdx] === '-c') {
      return {
        kind: 'python-code',
        code: rest[scriptIdx + 1] ?? '',
        args: rest.slice(scriptIdx + 2),
      };
    }
    if (rest[scriptIdx] === '-m' && rest[scriptIdx + 1]) {
      const mod = rest[scriptIdx + 1];
      const modArgs = rest.slice(scriptIdx + 2);
      if (mod === 'pip' || mod === 'micropip') {
        return parsePipSubcommand(modArgs);
      }
      return {
        kind: 'python-module',
        moduleName: mod,
        args: modArgs,
      };
    }
    return {
      kind: 'python-file',
      filePath: rest[scriptIdx],
      args: rest.slice(scriptIdx + 1),
    };
  }

  return null;
}

function parsePipSubcommand(args: string[]): ParsedPythonCommand {
  const sub = (args[0] || '').toLowerCase();
  const rest = args.slice(1);
  if (sub === 'install' || sub === 'add') {
    const hasUpgrade = rest.some((t) => t === '-U' || t === '--upgrade');
    const pkgs: string[] = [];
    for (let i = 0; i < rest.length; i += 1) {
      const tok = rest[i];
      if (tok === '-r' || tok === '--requirement') {
        // Skip -r <file> for now or pass through as flag
        pkgs.push(tok);
        if (rest[i + 1]) pkgs.push(rest[++i]);
        continue;
      }
      if (tok.startsWith('-')) continue;
      pkgs.push(tok);
    }
    const filtered = pkgs.filter(
      (p) => !/^(pip|pip3|setuptools|wheel)$/i.test(p.split(/[=<>!~]/)[0]),
    );
    if ((hasUpgrade || pkgs.length > 0) && filtered.length === 0) {
      return { kind: 'pip-list', args: rest };
    }
    return { kind: 'pip-install', args: rest, packages: filtered };
  }
  if (sub === 'uninstall' || sub === 'remove') {
    const pkgs = rest.filter((t) => !t.startsWith('-'));
    return { kind: 'pip-uninstall', args: rest, packages: pkgs };
  }
  if (sub === 'show') {
    const pkgs = rest.filter((t) => !t.startsWith('-'));
    return { kind: 'pip-show', args: rest, packages: pkgs };
  }
  // list, freeze, or bare `pip`
  return { kind: 'pip-list', args: rest };
}

/**
 * Classifies a single shell command segment for Unified Best-of-Both-Worlds execution.
 */
export function classifyUnifiedSegment(
  rawSegment: string,
  options?: { linuxOnline?: boolean; defaultFallback?: 'mvm-rv64' | 'linux-v86' }
): Omit<RoutedCommandSegment, 'op'> {
  const trimmed = rawSegment.trim();
  const defaultFallback = options?.defaultFallback ?? 'mvm-rv64';

  // Explicit runtime escape prefixes: `linux <cmd>`, `v86 <cmd>`, `mvm <cmd>`
  const linuxPrefix = trimmed.match(/^(?:linux|v86)\s+(.+)$/i);
  if (linuxPrefix) {
    return {
      raw: trimmed,
      effectiveCommand: linuxPrefix[1].trim(),
      target: 'linux-v86',
      explicitPrefix: true,
    };
  }

  const mvmPrefix = trimmed.match(/^mvm\s+(.+)$/i);
  if (mvmPrefix) {
    return {
      raw: trimmed,
      effectiveCommand: mvmPrefix[1].trim(),
      target: 'mvm-rv64',
      explicitPrefix: true,
    };
  }

  // Python 3.12 / pip / micropip / `apt install python3` -> Pyodide WASM
  const pythonSpec = parsePythonCommand(trimmed);
  if (pythonSpec) {
    return {
      raw: trimmed,
      effectiveCommand: trimmed,
      target: 'pyodide',
      explicitPrefix: false,
      pythonSpec,
    };
  }

  // Extract first executable word (ignoring leading env assignments)
  const tokens = tokenizeShellArgs(trimmed);
  let idx = 0;
  while (idx < tokens.length && /^[A-Za-z_][A-Za-z0-9_]*=/.test(tokens[idx])) {
    idx += 1;
  }
  const head = (tokens[idx] || '').replace(/^.*\//, '').toLowerCase();

  // MVM specialty tools (C compiler, make, git, jq, browser curl/fetch) -> always MVM!
  if (MVM_SPECIALTY_CMDS.has(head)) {
    // Normalize `gcc` / `clang` invocations to MVM's `cc`
    const effective =
      head === 'gcc' || head === 'clang'
        ? trimmed.replace(/^(?:gcc|clang)\b/, 'cc')
        : trimmed;
    return {
      raw: trimmed,
      effectiveCommand: effective,
      target: 'mvm-rv64',
      explicitPrefix: false,
    };
  }

  // Real Linux kernel / interactive TTY commands -> Linux 6.18.7 (v86)
  if (LINUX_KERNEL_OR_TTY_CMDS.has(head)) {
    return {
      raw: trimmed,
      effectiveCommand: trimmed,
      target: 'linux-v86',
      explicitPrefix: false,
    };
  }

  // If Linux 6.18.7 is already online and user ran `uname`, prefer Linux kernel identity unless fallback is MVM
  if (head === 'uname' && options?.linuxOnline) {
    return {
      raw: trimmed,
      effectiveCommand: trimmed,
      target: 'linux-v86',
      explicitPrefix: false,
    };
  }

  return {
    raw: trimmed,
    effectiveCommand: trimmed,
    target: defaultFallback,
    explicitPrefix: false,
  };
}

/**
 * Plans execution across one or more `&&` / `;` chained segments in Unified mode.
 */
export function planUnifiedCommand(
  rawCommand: string,
  options?: { linuxOnline?: boolean; defaultFallback?: 'mvm-rv64' | 'linux-v86' }
): RoutedCommandSegment[] {
  const segments = splitShellSegments(rawCommand);
  return segments.map((seg) => ({
    ...classifyUnifiedSegment(seg.cmd, options),
    op: seg.op,
  }));
}
