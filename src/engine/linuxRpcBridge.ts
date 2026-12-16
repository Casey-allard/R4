// Pure 9p Host-RPC Bridge protocol & guest shim generator for the unified Linux 6.18.7 VM.
// Installs transparent /usr/bin/* shims inside the real Linux 6.18.7 rootfs so users and the AI agent
// get ONE single Linux terminal with full interactive TTY + real CPython 3.12 / pip (Pyodide WASM)
// + C99 cc/gcc, make, git, jq, curl (RV64IMAC MVM WASM) — 100% client-side, zero GCP backend.

import {
  normalizeDebianPythonPkg,
  parsePythonCommand,
  PREINSTALLED_SYSTEM_PKGS,
  sanitizeLinuxCommand,
  type ParsedPythonCommand,
} from './unifiedShellRouting.ts';
export { sanitizeLinuxCommand };

const dec = new TextDecoder();

export const RPC_GO_PREFIX = '.uor_rpc_go_';
export const RPC_REQ_PREFIX = '.uor_rpc_req_';
export const RPC_IN_PREFIX = '.uor_rpc_in_';
export const RPC_OUT_PREFIX = '.uor_rpc_out_';
export const RPC_ERR_PREFIX = '.uor_rpc_err_';
export const RPC_RC_PREFIX = '.uor_rpc_rc_';
export const RPC_DONE_PREFIX = '.uor_rpc_done_';

export const RPC_REPL_EXIT_CODE = 42;
export const RPC_REPL_MORE_CODE = 43;

export interface DecodedRpcRequest {
  readonly tool: string;
  readonly cwd: string;
  readonly args: readonly string[];
}

export const MVM_BRIDGED_TOOLS = [
  'git',
  'jq',
  'make',
  'curl',
  'wget',
  'cc',
  'gcc',
  'clang',
  'mvm-run',
  'net-status',
  'stitch-status',
  'stitch-fetch',
] as const;

export const NODE_BRIDGED_TOOLS = ['node', 'js', 'qjs'] as const;

export const PYTHON_BRIDGED_TOOLS = [
  'python3',
  'python',
  'py',
  'pip',
  'pip3',
  'micropip',
  'pytest',
  'apt',
  'apt-get',
  'apk',
  'yum',
  'dnf',
  'brew',
  'pkg',
] as const;

export function extractRpcGoId(fileName: string): string | null {
  const clean = String(fileName || '').replace(/^\/+/, '');
  if (!clean.startsWith(RPC_GO_PREFIX)) return null;
  const id = clean.slice(RPC_GO_PREFIX.length);
  return /^[A-Za-z0-9._-]+$/.test(id) ? id : null;
}

/**
 * Decodes NUL-delimited `[tool, cwd, ...args]` written by `/usr/bin/_uor_rpc`.
 */
export function decodeNullSeparatedArgs(bytes: Uint8Array): DecodedRpcRequest | null {
  if (!bytes || bytes.byteLength === 0) return null;
  const raw = dec.decode(bytes);
  const parts = raw.split('\0');
  // `printf '%s\0' ...` always writes a trailing NUL byte
  if (parts.length > 0 && parts[parts.length - 1] === '') {
    parts.pop();
  }
  if (parts.length < 2) return null;
  const tool = parts[0].trim();
  const cwd = parts[1].trim() || '/workspace';
  if (!tool) return null;
  return {
    tool,
    cwd,
    args: parts.slice(2),
  };
}

export function shellQuoteArg(value: string): string {
  const s = String(value);
  if (s.length > 0 && /^[A-Za-z0-9_./:=,@+-]+$/.test(s)) {
    return s;
  }
  return `'${s.replace(/'/g, `'\\''`)}'`;
}

export function buildShellCommandFromArgv(tool: string, args: readonly string[]): string {
  const normalizedTool = tool === 'gcc' || tool === 'clang' ? 'cc' : tool;
  if (args.length === 0) return normalizedTool;
  return `${normalizedTool} ${args.map(shellQuoteArg).join(' ')}`;
}

const PKG_MANAGERS = new Set(['apt', 'apt-get', 'apk', 'yum', 'dnf', 'brew', 'pkg']);

function extractPkgSubcommand(args: readonly string[]): {
  sub: string;
  rest: readonly string[];
} {
  let idx = 0;
  while (idx < args.length && args[idx].startsWith('-')) {
    idx += 1;
  }
  const sub = (args[idx] || '').toLowerCase();
  return { sub, rest: args.slice(idx + 1).filter((t) => !t.startsWith('-')) };
}

export function resolveAptNoopMessage(tool: string, args: readonly string[]): string | null {
  const lowerTool = tool.toLowerCase();
  if (!PKG_MANAGERS.has(lowerTool)) {
    return null;
  }
  const { sub, rest: pkgs } = extractPkgSubcommand(args);
  if (
    sub === 'update' ||
    sub === 'upgrade' ||
    sub === 'dist-upgrade' ||
    sub === 'full-upgrade' ||
    sub === 'autoremove' ||
    sub === 'clean' ||
    sub === 'autoclean'
  ) {
    return 'Package index up to date (Pyodide micropip + preinstalled C99/git/curl/jq/node toolchain).\n';
  }
  if (sub === 'install' || sub === 'add') {
    if (pkgs.length > 0 && pkgs.every((p) => PREINSTALLED_SYSTEM_PKGS.has(p.toLowerCase()))) {
      return `Already preinstalled in client-side Linux toolchain: ${pkgs.join(', ')}\n`;
    }
  }
  return null;
}

/**
 * Resolves a bridged Python/pip/apt RPC invocation into a structured `ParsedPythonCommand`,
 * handling `-` piped stdin (`echo "print(1)" | python3 -`) and `apt install <pkg>`.
 */
export function resolvePythonRpcSpec(
  tool: string,
  args: readonly string[],
  stdinText: string
): ParsedPythonCommand | null {
  const lowerTool = tool.toLowerCase();

  // `python3 -` reads script from piped stdin
  if ((lowerTool === 'python3' || lowerTool === 'python' || lowerTool === 'py') && args[0] === '-') {
    return {
      kind: 'python-code',
      code: stdinText,
      args: args.slice(1),
    };
  }

  // `apt install <pkgs>` / `apt-get -y install <pkgs>` / `apk add <pkgs>` / `brew install <pkgs>`
  if (PKG_MANAGERS.has(lowerTool)) {
    const { sub, rest } = extractPkgSubcommand(args);
    if (sub === 'install' || sub === 'add') {
      const asksPython = rest.some((t) => /^(?:python3?|python3-pip|pip3?)$/i.test(t));
      const extraPkgs = rest
        .filter((t) => !/^(?:python3?|python3-pip|pip3?)$/i.test(t))
        .filter((t) => !PREINSTALLED_SYSTEM_PKGS.has(t.toLowerCase()))
        .map(normalizeDebianPythonPkg)
        .filter((t) => t.length > 0 && !PREINSTALLED_SYSTEM_PKGS.has(t.toLowerCase()));
      if (asksPython) {
        return { kind: 'install-python', args: args.slice(1), packages: extraPkgs };
      }
      if (extraPkgs.length > 0) {
        return { kind: 'pip-install', args: args.slice(1), packages: extraPkgs };
      }
      if (rest.length === 0) {
        return null;
      }
    }
    if (sub === 'list' || sub === 'search') {
      return { kind: 'pip-list', args: args.slice(1) };
    }
    return null;
  }

  const reconstructed = `${lowerTool}${args.length ? ' ' + args.map(shellQuoteArg).join(' ') : ''}`;
  return parsePythonCommand(reconstructed);
}

/**
 * Generates a self-contained POSIX sh script that installs all `/usr/bin/*` Host-RPC shims
 * directly inside the real Linux 6.18.7 guest rootfs (and can be baked into the VM snapshot!).
 */
export function buildGuestRpcBootstrapScript(): string {
  const rpcRunner = `#!/bin/sh
tool="$1"
shift
if [ -r /proc/sys/kernel/random/uuid ]; then
  id=$(cat /proc/sys/kernel/random/uuid | tr -d '-')
else
  id="$$_$(date +%s 2>/dev/null || echo 0)"
fi
req="/mnt/${RPC_REQ_PREFIX}\${id}"
fin="/mnt/${RPC_IN_PREFIX}\${id}"
go="/mnt/${RPC_GO_PREFIX}\${id}"
fout="/mnt/${RPC_OUT_PREFIX}\${id}"
ferr="/mnt/${RPC_ERR_PREFIX}\${id}"
frc="/mnt/${RPC_RC_PREFIX}\${id}"
donef="/mnt/${RPC_DONE_PREFIX}\${id}"

if [ ! -t 0 ] && [ "$tool" != "_py_repl_init" ] && [ "$tool" != "_py_repl_line" ] && [ "$tool" != "_py_repl_reset" ]; then
  cat > "$fin"
fi
printf '%s\\0' "$tool" "$PWD" "$@" > "$req"
printf '1' > "$go"

while [ ! -f "$donef" ]; do
  usleep 25000 2>/dev/null || sleep 1
done

[ -s "$fout" ] && cat "$fout"
[ -s "$ferr" ] && cat "$ferr" >&2
rc=0
[ -f "$frc" ] && rc=$(cat "$frc")
rm -f "$req" "$fin" "$go" "$fout" "$ferr" "$frc" "$donef" 2>/dev/null
exit "$rc"
`;

  const pythonWrapper = `#!/bin/sh
if [ "$#" -eq 0 ] && [ -t 0 ]; then
  /usr/bin/_uor_rpc _py_repl_init || exit $?
  _prompt=">>> "
  while :; do
    printf "%s" "$_prompt"
    IFS= read -r _line || { printf "\\n"; break; }
    /usr/bin/_uor_rpc _py_repl_line "$_line"
    _rc=$?
    if [ "$_rc" -eq ${RPC_REPL_EXIT_CODE} ]; then
      break
    elif [ "$_rc" -eq ${RPC_REPL_MORE_CODE} ]; then
      _prompt="... "
    else
      _prompt=">>> "
    fi
  done
  /usr/bin/_uor_rpc _py_repl_reset >/dev/null 2>&1
  exit 0
fi
exec /usr/bin/_uor_rpc python3 "$@"
`;

  const helpWrapper = `#!/bin/sh
printf '\\033[1;38;5;78mLinux 6.18.7 · Full Client-Side Browser Workstation (/workspace synced)\\033[0m\\n'
printf '  \\033[38;5;111mLinux Kernel & TTY\\033[0m   vi, top, watch, dmesg, ps, ping, ip, mount, sh, pipes, Ctrl-C\\n'
printf '  \\033[38;5;221mPython 3.12 + pip\\033[0m    python3 (REPL/scripts/-c), pip install <pkg>, pytest, apt install python3\\n'
printf '  \\033[38;5;141mDev & Net Tooling\\033[0m    cc / gcc (C99), make, git, jq, curl (Browser Fetch), net-status\\n'
printf '  \\033[38;5;244mZero Google Cloud backend — 100%% client-side in your browser.\\033[0m\\n'
`;

  const sudoWrapper = `#!/bin/sh
while [ "$#" -gt 0 ]; do
  case "$1" in
    --) shift; break ;;
    -u|-g|-C|-p|-h|-R|-T) shift 2 2>/dev/null || shift ;;
    -*) shift ;;
    *) break ;;
  esac
done
[ "$#" -eq 0 ] && exit 0
exec "$@"
`;

  const rgWrapper = `#!/bin/sh
files_only=0
case_flag=""
skip_next=0
args=""
set -- "$@"
while [ "$#" -gt 0 ]; do
  a="$1"
  shift
  if [ "$skip_next" -eq 1 ]; then
    skip_next=0
    continue
  fi
  case "$a" in
    --files) files_only=1 ;;
    -S|--smart-case) case_flag="-i" ;;
    --no-heading|--with-filename|--line-number|-n|--hidden|--no-ignore|--vimgrep|--no-messages) ;;
    --color|--color=*|--sort|--sort=*|--max-depth|--max-depth=*)
      case "$a" in
        *=*) ;;
        *) skip_next=1 ;;
      esac
      ;;
    -g|--glob|-t|--type|-T|--type-not|-A|-B|-C|-m|--max-count) skip_next=1 ;;
    *)
      esc=$(printf '%s' "$a" | sed "s/'/'\\\\''/g")
      args="$args '$esc'"
      ;;
  esac
done
if [ "$files_only" -eq 1 ]; then
  eval "set -- $args"
  exec find "\${1:-.}" -type f
fi
eval "set -- $case_flag -rn $args"
exec grep "$@"
`;

  const treeWrapper = `#!/bin/sh
dir="."
for a in "$@"; do
  case "$a" in
    -*) ;;
    *) dir="$a"; break ;;
  esac
done
find "$dir" -maxdepth 4 2>/dev/null | sed 's|^\\./||' | sort
`;

  const wsListWrapper = `#!/bin/sh
exec find /workspace/\${1:-} -maxdepth 4 -type f 2>/dev/null | sed 's|^/workspace/||' | sort
`;

  const wsReadWrapper = `#!/bin/sh
p="\${1#./}"
p="\${p#/workspace/}"
p="\${p#/}"
[ -z "$p" ] && { echo "Usage: workspace_read <path>" >&2; exit 2; }
exec cat "/workspace/$p"
`;

  const wsGrepWrapper = `#!/bin/sh
q="$1"
[ -z "$q" ] && { echo "Usage: workspace_grep <query> [path]" >&2; exit 2; }
shift
target="\${1:-/workspace}"
case "$target" in
  /*) ;;
  *) target="/workspace/$target" ;;
esac
exec grep -rn -i "$q" "$target"
`;

  const simpleTools = [
    'pip',
    'pip3',
    'micropip',
    'pytest',
    'apt',
    'apt-get',
    'apk',
    'yum',
    'dnf',
    'brew',
    'pkg',
    ...NODE_BRIDGED_TOOLS,
    ...MVM_BRIDGED_TOOLS,
  ];

  const bashWrapper = `#!/bin/sh
filtered=""
for a in "$@"; do
  case "$a" in
    --login|--noprofile|--norc|-l) ;;
    -lc|-cl) filtered="$filtered '-c'" ;;
    *)
      esc=$(printf '%s' "$a" | sed "s/'/'\\\\''/g")
      filtered="$filtered '$esc'"
      ;;
  esac
done
eval "set -- $filtered"
exec /bin/sh "$@"
`;

  const lines: string[] = [
    'mkdir -p /mnt /usr/bin /bin',
    "cat <<'__UOR_RPC_EOF__' > /usr/bin/_uor_rpc",
    rpcRunner.trimEnd(),
    '__UOR_RPC_EOF__',
    'chmod +x /usr/bin/_uor_rpc',
    "cat <<'__UOR_PY_EOF__' > /usr/bin/python3",
    pythonWrapper.trimEnd(),
    '__UOR_PY_EOF__',
    'chmod +x /usr/bin/python3',
    'ln -sf /usr/bin/python3 /usr/bin/python',
    'ln -sf /usr/bin/python3 /usr/bin/py',
    "cat <<'__UOR_SUDO_EOF__' > /usr/bin/sudo",
    sudoWrapper.trimEnd(),
    '__UOR_SUDO_EOF__',
    'chmod +x /usr/bin/sudo',
    "rm -f /bin/bash && cat <<'__UOR_BASH_EOF__' > /bin/bash\n" +
      bashWrapper.trimEnd() +
      '\n__UOR_BASH_EOF__\nchmod +x /bin/bash',
    "rm -f /usr/bin/bash && cat <<'__UOR_UBASH_EOF__' > /usr/bin/bash\n" +
      bashWrapper.trimEnd() +
      '\n__UOR_UBASH_EOF__\nchmod +x /usr/bin/bash',
    "cat <<'__UOR_RG_EOF__' > /usr/bin/rg\n" + rgWrapper.trimEnd() + '\n__UOR_RG_EOF__\nchmod +x /usr/bin/rg',
    '[ -x /usr/bin/tree ] || { cat <<\'__UOR_TREE_EOF__\' > /usr/bin/tree\n' +
      treeWrapper.trimEnd() +
      '\n__UOR_TREE_EOF__\nchmod +x /usr/bin/tree; }',
    "cat <<'__UOR_WSL_EOF__' > /usr/bin/workspace_list\n" +
      wsListWrapper.trimEnd() +
      '\n__UOR_WSL_EOF__\nchmod +x /usr/bin/workspace_list',
    "cat <<'__UOR_WSR_EOF__' > /usr/bin/workspace_read\n" +
      wsReadWrapper.trimEnd() +
      '\n__UOR_WSR_EOF__\nchmod +x /usr/bin/workspace_read',
    "cat <<'__UOR_WSG_EOF__' > /usr/bin/workspace_grep\n" +
      wsGrepWrapper.trimEnd() +
      '\n__UOR_WSG_EOF__\nchmod +x /usr/bin/workspace_grep',
    "cat <<'__UOR_HELP_EOF__' > /usr/bin/help",
    helpWrapper.trimEnd(),
    '__UOR_HELP_EOF__',
    'chmod +x /usr/bin/help',
  ];

  for (const t of simpleTools) {
    lines.push(
      `printf '#!/bin/sh\\nexec /usr/bin/_uor_rpc ${t} "$@"\\n' > /usr/bin/${t} && chmod +x /usr/bin/${t}`
    );
  }

  lines.push('touch /usr/bin/.uor_rpc_v4');

  return `${lines.join('\n')}\n`;
}
