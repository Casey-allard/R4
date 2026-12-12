import { newQuickJSWASMModuleFromVariant, type QuickJSWASMModule } from 'quickjs-emscripten-core';
import quickJsVariant from '@jitl/quickjs-singlefile-browser-release-sync';
import {
  ConsoleStdout,
  Directory,
  File as WasiFile,
  OpenFile,
  PreopenDirectory,
  WASI,
  type Inode,
} from '@bjorn3/browser_wasi_shim';
import {
  BrowserIndexedDbFs,
  WORKSPACE_MOUNT,
  basenamePosix,
  normalizePosixPath,
  parentPosixDir,
} from './browserIndexedDbFs';

export interface WasmExecResult {
  readonly stdout: string;
  readonly stderr: string;
  readonly exitCode: number;
  readonly engine: 'quickjs-wasm' | 'wasi-preview1';
}

let cachedQuickJsModule: Promise<QuickJSWASMModule> | null = null;

async function getQuickJsWasmModule(): Promise<QuickJSWASMModule> {
  if (!cachedQuickJsModule) {
    cachedQuickJsModule = newQuickJSWASMModuleFromVariant(quickJsVariant);
  }
  return cachedQuickJsModule;
}

/**
 * Execute JavaScript code inside a real C-compiled QuickJS WebAssembly runtime
 * with strict memory/CPU limits and VFS bindings to the IndexedDB filesystem.
 * Zero host `eval` or `Function` is used.
 */
export async function runQuickJsWasm(options: {
  code: string;
  filename?: string;
  argv?: readonly string[];
  cwd: string;
  env: Record<string, string>;
  fs: BrowserIndexedDbFs;
  timeoutMs?: number;
}): Promise<WasmExecResult> {
  const stdoutLines: string[] = [];
  const stderrLines: string[] = [];
  const timeoutMs = options.timeoutMs ?? 2500;

  try {
    const QuickJS = await getQuickJsWasmModule();
    const runtime = QuickJS.newRuntime();
    runtime.setMemoryLimit(16 * 1024 * 1024); // 16 MB isolated Wasm heap
    runtime.setMaxStackSize(512 * 1024);
    const deadline = Date.now() + timeoutMs;
    runtime.setInterruptHandler(() => Date.now() > deadline);

    const vm = runtime.newContext();
    try {
      const writeHostStdout = vm.newFunction('__hostStdout', (textHandle) => {
        stdoutLines.push(vm.getString(textHandle));
      });
      vm.setProp(vm.global, '__hostStdout', writeHostStdout);
      writeHostStdout.dispose();

      const writeHostStderr = vm.newFunction('__hostStderr', (textHandle) => {
        stderrLines.push(vm.getString(textHandle));
      });
      vm.setProp(vm.global, '__hostStderr', writeHostStderr);
      writeHostStderr.dispose();

      const fsReadFn = vm.newFunction('__fsRead', (pathHandle) => {
        const p = vm.getString(pathHandle);
        return vm.newString(options.fs.readTextFile(p, options.cwd));
      });
      vm.setProp(vm.global, '__fsRead', fsReadFn);
      fsReadFn.dispose();

      const fsWriteFn = vm.newFunction('__fsWrite', (pathHandle, dataHandle) => {
        const p = vm.getString(pathHandle);
        const content = vm.getString(dataHandle);
        options.fs.writeTextFile(p, content, options.cwd);
      });
      vm.setProp(vm.global, '__fsWrite', fsWriteFn);
      fsWriteFn.dispose();

      const fsExistsFn = vm.newFunction('__fsExists', (pathHandle) => {
        const p = vm.getString(pathHandle);
        return options.fs.exists(p, options.cwd) ? vm.true : vm.false;
      });
      vm.setProp(vm.global, '__fsExists', fsExistsFn);
      fsExistsFn.dispose();

      const fsReaddirFn = vm.newFunction('__fsReaddir', (pathHandle) => {
        const p = vm.getString(pathHandle);
        const names = options.fs.readdir(p, options.cwd).map((st) => basenamePosix(st.path));
        return vm.newString(JSON.stringify(names));
      });
      vm.setProp(vm.global, '__fsReaddir', fsReaddirFn);
      fsReaddirFn.dispose();

      const fsMkdirFn = vm.newFunction('__fsMkdir', (pathHandle) => {
        const p = vm.getString(pathHandle);
        options.fs.mkdir(p, true, options.cwd);
      });
      vm.setProp(vm.global, '__fsMkdir', fsMkdirFn);
      fsMkdirFn.dispose();

      const fsUnlinkFn = vm.newFunction('__fsUnlink', (pathHandle) => {
        const p = vm.getString(pathHandle);
        options.fs.remove(p, { recursive: false, force: false, cwd: options.cwd });
      });
      vm.setProp(vm.global, '__fsUnlink', fsUnlinkFn);
      fsUnlinkFn.dispose();

      const fsStatFn = vm.newFunction('__fsStat', (pathHandle) => {
        const p = vm.getString(pathHandle);
        const st = options.fs.stat(p, options.cwd);
        if (!st) throw new Error(`ENOENT: no such file or directory: ${p}`);
        return vm.newString(JSON.stringify(st));
      });
      vm.setProp(vm.global, '__fsStat', fsStatFn);
      fsStatFn.dispose();

      const bootstrap = `
        const __fmt = (...args) => args.map(a => {
          if (typeof a === 'string') return a;
          if (a === undefined) return 'undefined';
          if (a === null) return 'null';
          try { return JSON.stringify(a); } catch { return String(a); }
        }).join(' ');
        globalThis.console = {
          log: (...args) => __hostStdout(__fmt(...args) + '\\n'),
          info: (...args) => __hostStdout(__fmt(...args) + '\\n'),
          warn: (...args) => __hostStderr(__fmt(...args) + '\\n'),
          error: (...args) => __hostStderr(__fmt(...args) + '\\n'),
        };
        const __fsMod = {
          readFileSync: (p) => __fsRead(String(p)),
          writeFileSync: (p, data) => __fsWrite(String(p), String(data)),
          existsSync: (p) => __fsExists(String(p)),
          readdirSync: (p = '.') => JSON.parse(__fsReaddir(String(p))),
          mkdirSync: (p) => __fsMkdir(String(p)),
          unlinkSync: (p) => __fsUnlink(String(p)),
          statSync: (p) => {
            const s = JSON.parse(__fsStat(String(p)));
            return { ...s, isFile: () => s.kind === 'file', isDirectory: () => s.kind === 'dir' };
          },
        };
        const __pathMod = {
          join: (...parts) => parts.filter(Boolean).join('/').replace(/\\/+/g, '/'),
          basename: (p) => String(p).replace(/\\/+$/, '').split('/').pop() || '/',
          dirname: (p) => {
            const s = String(p).replace(/\\/+$/, '');
            const i = s.lastIndexOf('/');
            return i <= 0 ? (s.startsWith('/') ? '/' : '.') : s.slice(0, i);
          },
          extname: (p) => {
            const b = String(p).split('/').pop() || '';
            const i = b.lastIndexOf('.');
            return i > 0 ? b.slice(i) : '';
          },
        };
        globalThis.fs = __fsMod;
        globalThis.path = __pathMod;
        globalThis.process = {
          argv: ${JSON.stringify(['node', ...(options.argv ?? [])])},
          env: ${JSON.stringify(options.env)},
          cwd: () => ${JSON.stringify(options.cwd)},
          platform: 'wasm32',
          arch: 'wasm32',
          version: 'v20.0.0-quickjs-wasm',
          versions: { quickjs: '0.32.0-wasm', wasm: '1.0' },
          stdout: { write: (s) => __hostStdout(String(s)) },
          stderr: { write: (s) => __hostStderr(String(s)) },
          exit: (code = 0) => { throw new Error('__EXIT_' + Number(code)); },
        };
        globalThis.require = (mod) => {
          const clean = String(mod).replace(/^node:/, '');
          if (clean === 'fs') return __fsMod;
          if (clean === 'path') return __pathMod;
          if (clean === 'process') return globalThis.process;
          throw new Error('Module not available in browser QuickJS-Wasm sandbox: ' + mod);
        };
      `;

      const bootRes = vm.evalCode(bootstrap, '<quickjs-wasm-bootstrap>');
      if (bootRes.error) {
        const errVal = vm.dump(bootRes.error);
        bootRes.error.dispose();
        return {
          stdout: stdoutLines.join(''),
          stderr: `QuickJS bootstrap error: ${String(errVal)}\n`,
          exitCode: 1,
          engine: 'quickjs-wasm',
        };
      }
      bootRes.value.dispose();

      const evalRes = vm.evalCode(options.code, options.filename ?? '<eval>');
      if (evalRes.error) {
        const dumped = vm.dump(evalRes.error) as { message?: string; name?: string } | string;
        evalRes.error.dispose();
        const msg =
          typeof dumped === 'object' && dumped && typeof dumped.message === 'string'
            ? dumped.message
            : String(dumped);
        const exitMatch = msg.match(/^__EXIT_(-?\d+)$/);
        if (exitMatch) {
          return {
            stdout: stdoutLines.join(''),
            stderr: stderrLines.join(''),
            exitCode: Number(exitMatch[1]) || 0,
            engine: 'quickjs-wasm',
          };
        }
        const errName =
          typeof dumped === 'object' && dumped && typeof dumped.name === 'string'
            ? `${dumped.name}: `
            : '';
        stderrLines.push(`${errName}${msg}\n`);
        return {
          stdout: stdoutLines.join(''),
          stderr: stderrLines.join(''),
          exitCode: 1,
          engine: 'quickjs-wasm',
        };
      }
      evalRes.value.dispose();
      return {
        stdout: stdoutLines.join(''),
        stderr: stderrLines.join(''),
        exitCode: 0,
        engine: 'quickjs-wasm',
      };
    } finally {
      vm.dispose();
      runtime.dispose();
    }
  } catch (err) {
    return {
      stdout: stdoutLines.join(''),
      stderr: `${stderrLines.join('')}${err instanceof Error ? err.message : String(err)}\n`,
      exitCode: 1,
      engine: 'quickjs-wasm',
    };
  }
}

/**
 * Valid WASI Preview 1 binary (compiled WAT -> wasm bytes) that calls
 * `wasi_snapshot_preview1.fd_write(1, iov, 1, nwritten)` to print
 * "WASI Preview 1 runtime OK (client-side WebAssembly, 0 server shells)\n"
 * and exits with code 0. Used by `wasm --self-test` and unit tests.
 */
export function buildWasiSelfTestBinary(): Uint8Array {
  const msg = 'WASI Preview 1 runtime OK (client-side WebAssembly, 0 server shells)\n';
  const msgBytes = new TextEncoder().encode(msg);
  // Linear memory layout:
  // 0..3: iov.buf = 16 (u32 LE)
  // 4..7: iov.len = msgBytes.length (u32 LE)
  // 8..11: nwritten (u32 LE)
  // 16..: message UTF-8 bytes
  const leb = (n: number): number[] => {
    const out: number[] = [];
    let v = n >>> 0;
    do {
      let b = v & 0x7f;
      v >>>= 7;
      if (v !== 0) b |= 0x80;
      out.push(b);
    } while (v !== 0);
    return out;
  };
  const section = (id: number, body: number[]): number[] => [id, ...leb(body.length), ...body];
  const str = (s: string): number[] => {
    const b = Array.from(new TextEncoder().encode(s));
    return [...leb(b.length), ...b];
  };

  // Type 0: (i32, i32, i32, i32) -> (i32) [fd_write]
  // Type 1: () -> () [_start]
  const typeSec = section(1, [
    2,
    0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f,
    0x60, 0, 0,
  ]);
  // Import: wasi_snapshot_preview1.fd_write : func type 0
  const importSec = section(2, [
    1,
    ...str('wasi_snapshot_preview1'),
    ...str('fd_write'),
    0x00, 0,
  ]);
  // Function 1 (_start) has type 1
  const funcSec = section(3, [1, 1]);
  // Memory: 1 page min
  const memSec = section(5, [1, 0x00, 1]);
  // Exports: "memory" -> mem 0, "_start" -> func 1
  const exportSec = section(7, [
    2,
    ...str('memory'), 0x02, 0,
    ...str('_start'), 0x00, 1,
  ]);
  // Code for _start: call fd_write(1, 0, 1, 8); drop; end
  const startBody = [
    0, // 0 locals
    0x41, 1, // i32.const 1 (stdout fd)
    0x41, 0, // i32.const 0 (iovs ptr)
    0x41, 1, // i32.const 1 (iovs len)
    0x41, 8, // i32.const 8 (nwritten ptr)
    0x10, 0, // call 0 (fd_write)
    0x1a, // drop
    0x0b, // end
  ];
  const codeSec = section(10, [1, ...leb(startBody.length), ...startBody]);

  // Active data segment at offset 0: [16, 0, 0, 0, len, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...msgBytes]
  const len = msgBytes.length;
  const memInit = [
    16, 0, 0, 0,
    len & 0xff, (len >> 8) & 0xff, (len >> 16) & 0xff, (len >> 24) & 0xff,
    0, 0, 0, 0,
    0, 0, 0, 0,
    ...Array.from(msgBytes),
  ];
  const dataSec = section(11, [
    1,
    0x00, // memory 0 active segment
    0x41, 0, 0x0b, // offset i32.const 0
    ...leb(memInit.length),
    ...memInit,
  ]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, // \0asm
    0x01, 0x00, 0x00, 0x00, // version 1
    ...typeSec,
    ...importSec,
    ...funcSec,
    ...memSec,
    ...exportSec,
    ...codeSec,
    ...dataSec,
  ]);
}

function buildWasiDirectoryMap(fs: BrowserIndexedDbFs, rootDir: string): Map<string, Inode> {
  const root = new Map<string, Inode>();
  const normRoot = normalizePosixPath(rootDir, '/');
  const prefix = normRoot === '/' ? '/' : `${normRoot}/`;

  const ensureSubdir = (relSegments: string[]): Map<string, Inode> => {
    let cur = root;
    for (const seg of relSegments) {
      const existing = cur.get(seg);
      let dir: Directory;
      if (existing instanceof Directory) {
        dir = existing;
      } else {
        dir = new Directory(new Map<string, Inode>());
        cur.set(seg, dir);
      }
      cur = dir.contents;
    }
    return cur;
  };

  for (const entry of fs.listAllEntries(normRoot)) {
    if (entry.path === normRoot) continue;
    const rel = entry.path.startsWith(prefix) ? entry.path.slice(prefix.length) : entry.path;
    const parts = rel.split('/').filter(Boolean);
    if (parts.length === 0) continue;
    if (entry.kind === 'dir') {
      ensureSubdir(parts);
    } else {
      const parentMap = ensureSubdir(parts.slice(0, -1));
      const data = entry.bytes
        ? new Uint8Array(entry.bytes)
        : new TextEncoder().encode(entry.content ?? '');
      parentMap.set(parts[parts.length - 1], new WasiFile(data));
    }
  }
  return root;
}

function syncWasiDirectoryBack(
  fs: BrowserIndexedDbFs,
  map: Map<string, Inode>,
  basePosixPath: string
): void {
  const decoder = new TextDecoder('utf-8', { fatal: false });
  for (const [name, inode] of map.entries()) {
    const abs = normalizePosixPath(`${basePosixPath}/${name}`, '/');
    if (inode instanceof Directory) {
      fs.ensureDirSync(abs, true);
      syncWasiDirectoryBack(fs, inode.contents, abs);
    } else if (inode instanceof WasiFile) {
      const data = inode.data;
      const isBinary = data.slice(0, 512).some((b) => b === 0);
      if (isBinary) {
        fs.writeBinaryFile(abs, data, '/', true);
      } else {
        fs.writeTextFile(abs, decoder.decode(data), '/', true);
      }
    }
  }
}

/**
 * Execute any WASI Preview 1 `.wasm` binary directly inside the browser
 * against the client-side IndexedDB/in-memory filesystem.
 */
export async function runWasiBinary(options: {
  wasmBytes: Uint8Array;
  args: readonly string[];
  env: Record<string, string>;
  cwd: string;
  fs: BrowserIndexedDbFs;
}): Promise<WasmExecResult> {
  const stdoutChunks: string[] = [];
  const stderrChunks: string[] = [];

  try {
    const preopenContents = buildWasiDirectoryMap(options.fs, WORKSPACE_MOUNT);
    const preopenDir = new PreopenDirectory('.', preopenContents);
    const fds = [
      new OpenFile(new WasiFile(new Uint8Array(0))), // stdin
      ConsoleStdout.lineBuffered((line) => stdoutChunks.push(`${line}\n`)),
      ConsoleStdout.lineBuffered((line) => stderrChunks.push(`${line}\n`)),
      preopenDir,
    ];
    const envPairs = Object.entries(options.env).map(([k, v]) => `${k}=${v}`);
    const wasi = new WASI([...options.args], envPairs, fds, { debug: false });
    const wasmBuf = options.wasmBytes.buffer.slice(
      options.wasmBytes.byteOffset,
      options.wasmBytes.byteOffset + options.wasmBytes.byteLength
    ) as ArrayBuffer;
    const module = await WebAssembly.compile(wasmBuf);
    const instance = await WebAssembly.instantiate(module, {
      wasi_snapshot_preview1: wasi.wasiImport,
    });
    const exitCode = wasi.start(instance as unknown as { exports: { memory: WebAssembly.Memory; _start: () => unknown } });
    // Sync any newly created/updated files from the WASI sandbox back to IndexedDB VFS
    syncWasiDirectoryBack(options.fs, preopenDir.dir.contents, WORKSPACE_MOUNT);
    return {
      stdout: stdoutChunks.join(''),
      stderr: stderrChunks.join(''),
      exitCode: typeof exitCode === 'number' ? exitCode : 0,
      engine: 'wasi-preview1',
    };
  } catch (err) {
    return {
      stdout: stdoutChunks.join(''),
      stderr: `${stderrChunks.join('')}${err instanceof Error ? err.message : String(err)}\n`,
      exitCode: 1,
      engine: 'wasi-preview1',
    };
  }
}

export function describeWasmParentDir(rawPath: string, cwd: string): string {
  return parentPosixDir(normalizePosixPath(rawPath, cwd));
}
