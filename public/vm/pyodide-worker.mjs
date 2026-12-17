// Dedicated Module Web Worker hosting real CPython 3.12+ WebAssembly (Pyodide)
// 100% Client-Side in the user's browser — zero Google Cloud backend, zero server shells.

const PYODIDE_INDEX_URL = 'https://cdn.jsdelivr.net/pyodide/v0.27.5/full/';
const PYODIDE_MODULE_URL = `${PYODIDE_INDEX_URL}pyodide.mjs`;

let pyodide = null;
let loadPromise = null;
let micropipReady = false;
let replNamespace = null;
let replBuffer = '';

async function ensurePyodide() {
  if (pyodide) return pyodide;
  if (!loadPromise) {
    loadPromise = (async () => {
      self.postMessage({ kind: 'progress', message: 'Loading CPython 3.12 WebAssembly runtime (Pyodide)...' });
      const mod = await import(/* @vite-ignore */ PYODIDE_MODULE_URL);
      const instance = await mod.loadPyodide({
        indexURL: PYODIDE_INDEX_URL,
      });
      // Ensure /workspace exists inside Pyodide MEMFS
      try {
        instance.FS.mkdirTree('/workspace');
      } catch {
        // ignore if already exists
      }
      instance.FS.chdir('/workspace');
      // Add /workspace to sys.path so `import mymod` works directly from /workspace
      instance.runPython(`
import sys, os
os.environ['MPLBACKEND'] = 'Agg'
if '/workspace' not in sys.path:
    sys.path.insert(0, '/workspace')
os.chdir('/workspace')
`);
      pyodide = instance;
      self.postMessage({ kind: 'progress', message: `Python ${instance.runPython('import sys; sys.version.split()[0]')} ready in browser WASM.` });
      return instance;
    })().catch((err) => {
      loadPromise = null;
      throw err;
    });
  }
  return loadPromise;
}

async function ensureMicropip(py) {
  if (micropipReady) return;
  self.postMessage({ kind: 'progress', message: 'Loading micropip package manager...' });
  await py.loadPackage('micropip');
  micropipReady = true;
}

function writeWorkspaceFiles(py, files) {
  py.FS.mkdirTree('/workspace');
  const incomingPaths = new Set();
  for (const item of files || []) {
    const rel = String(item.path || '').replace(/^\/+/, '');
    if (!rel) continue;
    incomingPaths.add(rel);
    const fullPath = `/workspace/${rel}`;
    const lastSlash = fullPath.lastIndexOf('/');
    if (lastSlash > 0) {
      py.FS.mkdirTree(fullPath.slice(0, lastSlash));
    }
    const bytes = item.bytes instanceof Uint8Array ? item.bytes : new Uint8Array(item.bytes || []);
    py.FS.writeFile(fullPath, bytes);
  }
}

function collectWorkspaceFiles(py, dirPath = '/workspace', prefix = '', out = []) {
  if (out.length >= 256) return out;
  let entries = [];
  try {
    entries = py.FS.readdir(dirPath);
  } catch {
    return out;
  }
  for (const name of entries) {
    if (name === '.' || name === '..' || name === '__pycache__') continue;
    const full = `${dirPath}/${name}`;
    const rel = prefix ? `${prefix}/${name}` : name;
    try {
      const stat = py.FS.stat(full);
      if (py.FS.isDir(stat.mode)) {
        collectWorkspaceFiles(py, full, rel, out);
      } else if (py.FS.isFile(stat.mode) && stat.size <= 512 * 1024) {
        const bytes = py.FS.readFile(full);
        out.push({ path: rel, bytes: new Uint8Array(bytes) });
        if (out.length >= 256) break;
      }
    } catch {
      // ignore unreadable entry
    }
  }
  return out;
}

function detectPythonPreambleFlags(source) {
  const wantsMpl =
    /\b(?:matplotlib|pyplot|pylab|plt\.|mpl_toolkits|mplot3d|mpl_3d|Axes3D|plot3D|plot3d)\b|projection\s*=\s*['"]3d['"]/.test(
      source
    );
  const wantsNumpy = wantsMpl || /\b(?:numpy|np\.)/.test(source);
  const wantsMath = /\bmath\./.test(source);
  return { wantsMpl, wantsNumpy, wantsMath };
}

function buildPythonExecutionScript({ includeFileGlobal = false }) {
  const nsInit = includeFileGlobal
    ? `_uor_ns = {'__name__': '__main__', '__file__': __uor_file}`
    : `_uor_ns = {'__name__': '__main__'}`;
  const pathSetup = includeFileGlobal
    ? `script_dir = os.path.dirname(__uor_file)
if script_dir and script_dir not in sys.path:
    sys.path.insert(0, script_dir)
`
    : '';
  const compileTarget = includeFileGlobal
    ? `exec(compile(__uor_source, __uor_file, 'exec'), _uor_ns)`
    : `exec(compile(__uor_code, '<string>', 'exec'), _uor_ns)`;

  return `
import sys, os
os.environ['MPLBACKEND'] = 'Agg'
_uor_scratch = '/workspace/.scratch'
os.makedirs(_uor_scratch, exist_ok=True)
for _f in os.listdir(_uor_scratch):
    if _f.startswith('plot_') and _f.endswith('.svg'):
        try:
            os.remove(os.path.join(_uor_scratch, _f))
        except Exception:
            pass

_uor_plot_seq = [0]

def __uor_capture_plots():
    if 'matplotlib.pyplot' not in sys.modules:
        return
    _plt = sys.modules['matplotlib.pyplot']
    _nums = list(_plt.get_fignums())
    if not _nums:
        return
    os.makedirs(_uor_scratch, exist_ok=True)
    for _n in _nums:
        _uor_plot_seq[0] += 1
        _fig = _plt.figure(_n)
        _out = f'{_uor_scratch}/plot_{_uor_plot_seq[0]}.svg'
        _fig.savefig(_out, format='svg', bbox_inches='tight', facecolor=_fig.get_facecolor())
        print(f'[Saved plot: .scratch/plot_{_uor_plot_seq[0]}.svg]')
    _plt.close('all')

${nsInit}
if __uor_wants_np:
    import numpy as _uor_np
    _uor_ns['np'] = _uor_np
if __uor_wants_math:
    import math as _uor_math
    _uor_ns['math'] = _uor_math
if __uor_wants_mpl or 'matplotlib' in sys.modules:
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as _uor_plt
    import matplotlib.figure as _uor_mpl_fig
    _uor_plt.show = lambda *a, **kw: __uor_capture_plots()
    _uor_ns['plt'] = _uor_plt
    if not getattr(_uor_mpl_fig.Figure, '_uor_gca_guarded', False):
        _orig_fig_gca = _uor_mpl_fig.Figure.gca
        def _uor_safe_fig_gca(self, *args, **kwargs):
            if 'projection' in kwargs:
                return self.add_subplot(111, **kwargs)
            return _orig_fig_gca(self, *args, **kwargs)
        _uor_mpl_fig.Figure.gca = _uor_safe_fig_gca
        _uor_mpl_fig.Figure._uor_gca_guarded = True
    if not getattr(_uor_plt, '_uor_plt_gca_guarded', False):
        _orig_plt_gca = _uor_plt.gca
        def _uor_safe_plt_gca(*args, **kwargs):
            if 'projection' in kwargs:
                return _uor_plt.gcf().add_subplot(111, **kwargs)
            return _orig_plt_gca(*args, **kwargs)
        _uor_plt.gca = _uor_safe_plt_gca
        _uor_plt._uor_plt_gca_guarded = True
    try:
        import mpl_toolkits.mplot3d as _uor_mplot3d
        from mpl_toolkits.mplot3d import Axes3D as _uor_Axes3D
        import matplotlib.axes as _uor_mpl_axes
        import numpy as _uor_np3d
        sys.modules.setdefault('mpl_3d', _uor_mplot3d)
        _uor_ns['Axes3D'] = _uor_Axes3D

        def _uor_get_or_make_3d_ax(_cand=None):
            _fig = _cand.figure if (_cand is not None and getattr(_cand, 'figure', None) is not None) else _uor_plt.gcf()
            for _ex in list(getattr(_fig, 'axes', [])):
                if isinstance(_ex, _uor_Axes3D):
                    return _ex
            if _cand is not None and isinstance(_cand, _uor_mpl_axes.Axes):
                try:
                    _cand.remove()
                except Exception:
                    pass
            return _fig.add_subplot(111, projection='3d')

        def _uor_sanitize_3d_plot_kwargs(_kw):
            _clean = dict(_kw)
            if 'linewidths' in _clean and 'linewidth' not in _clean and 'lw' not in _clean:
                _clean['linewidth'] = _clean.pop('linewidths')
            else:
                _clean.pop('linewidths', None)
            if 'c' in _clean:
                _c_val = _clean.pop('c')
                if isinstance(_c_val, str) and 'color' not in _clean:
                    _clean['color'] = _c_val
            for _bad_k in ('cmap', 's', 'rstride', 'cstride', 'antialiased', 'edgecolor', 'edgecolors', 'facecolor', 'facecolors', 'shade', 'vmin', 'vmax', 'norm', 'depthshade', 'projection'):
                _clean.pop(_bad_k, None)
            return _clean

        def _uor_whitelist_3d_plot_kwargs(_kw):
            _ok_keys = ('color', 'label', 'linewidth', 'lw', 'linestyle', 'ls', 'alpha', 'marker', 'markersize', 'ms', 'zorder', 'zdir')
            return {k: v for k, v in _kw.items() if k in _ok_keys}

        if not getattr(_uor_Axes3D, '_uor_3d_guarded', False):
            _orig_axes3d_init = _uor_Axes3D.__init__
            def _uor_safe_axes3d_init(self, fig, *args, **kwargs):
                _orig_axes3d_init(self, fig, *args, **kwargs)
                try:
                    if fig is not None and self not in fig.axes:
                        fig.add_axes(self)
                except Exception:
                    pass
            _uor_Axes3D.__init__ = _uor_safe_axes3d_init

            _orig_plot_surface = _uor_Axes3D.plot_surface
            def _uor_safe_plot_surface(self, X, Y, Z, *args, **kwargs):
                _z = _uor_np3d.asarray(Z)
                if _z.ndim == 1:
                    _plot_kw = {k: v for k, v in kwargs.items() if k in ('color', 'label', 'linewidth', 'lw', 'linestyle', 'ls', 'alpha', 'marker')}
                    return self.plot(_uor_np3d.asarray(X), _uor_np3d.asarray(Y), _z, **_plot_kw)
                return _orig_plot_surface(self, X, Y, Z, *args, **kwargs)
            _uor_Axes3D.plot_surface = _uor_safe_plot_surface

            _orig_plot_wireframe = _uor_Axes3D.plot_wireframe
            def _uor_safe_plot_wireframe(self, X, Y, Z, *args, **kwargs):
                _z = _uor_np3d.asarray(Z)
                if _z.ndim == 1:
                    _plot_kw = {k: v for k, v in kwargs.items() if k in ('color', 'label', 'linewidth', 'lw', 'linestyle', 'ls', 'alpha', 'marker')}
                    return self.plot(_uor_np3d.asarray(X), _uor_np3d.asarray(Y), _z, **_plot_kw)
                return _orig_plot_wireframe(self, X, Y, Z, *args, **kwargs)
            _uor_Axes3D.plot_wireframe = _uor_safe_plot_wireframe

            _orig_plot_trisurf = _uor_Axes3D.plot_trisurf
            def _uor_safe_plot_trisurf(self, *args, **kwargs):
                if len(args) >= 3:
                    _x, _y, _z = _uor_np3d.asarray(args[0]), _uor_np3d.asarray(args[1]), _uor_np3d.asarray(args[2])
                    if _x.ndim > 1 or _y.ndim > 1 or _z.ndim > 1:
                        return _orig_plot_trisurf(self, _x.ravel(), _y.ravel(), _z.ravel(), *args[3:], **kwargs)
                return _orig_plot_trisurf(self, *args, **kwargs)
            _uor_Axes3D.plot_trisurf = _uor_safe_plot_trisurf

            _orig_plot_3d = _uor_Axes3D.plot
            def _uor_safe_plot_3d(self, *args, **kwargs):
                if not isinstance(self, _uor_Axes3D):
                    if isinstance(self, _uor_mpl_axes.Axes):
                        self = _uor_get_or_make_3d_ax(self)
                    else:
                        args = (self,) + args
                        self = _uor_get_or_make_3d_ax(None)
                _clean_kw = _uor_sanitize_3d_plot_kwargs(kwargs)
                if len(args) >= 3 and not isinstance(args[2], str):
                    _clean_kw.pop('zs', None)
                    _x = _uor_np3d.asarray(args[0])
                    _y = _uor_np3d.asarray(args[1])
                    _z = _uor_np3d.asarray(args[2])
                    _rest = tuple(a for a in args[3:] if isinstance(a, str))
                    def _call_orig(_ax, _xa, _ya, _za, _fmt, _kw):
                        try:
                            return _orig_plot_3d(_ax, _xa, _ya, _za, *_fmt, **_kw)
                        except TypeError:
                            return _orig_plot_3d(_ax, _uor_np3d.asarray(_xa).ravel(), _uor_np3d.asarray(_ya).ravel(), _uor_np3d.asarray(_za).ravel(), **_uor_whitelist_3d_plot_kwargs(_kw))
                    if _x.ndim >= 2 or _y.ndim >= 2 or _z.ndim >= 2:
                        if _x.shape == _y.shape == _z.shape and _x.ndim == 2:
                            _lines = []
                            for _ri in range(_x.shape[0]):
                                _lines.extend(_call_orig(self, _x[_ri], _y[_ri], _z[_ri], _rest, _clean_kw))
                            return _lines
                        return _call_orig(self, _x.ravel(), _y.ravel(), _z.ravel(), _rest, _clean_kw)
                    return _call_orig(self, _x, _y, _z, _rest, _clean_kw)
                try:
                    return _orig_plot_3d(self, *args, **_clean_kw)
                except TypeError:
                    return _orig_plot_3d(self, *args, **_uor_whitelist_3d_plot_kwargs(_clean_kw))
            _uor_Axes3D.plot = _uor_safe_plot_3d
            _uor_Axes3D.plot3D = _uor_safe_plot_3d
            _uor_Axes3D.plot3d = _uor_safe_plot_3d
            if hasattr(_uor_Axes3D, 'scatter'):
                _uor_Axes3D.scatter3D = _uor_Axes3D.scatter
                _uor_Axes3D.scatter3d = _uor_Axes3D.scatter
            if not hasattr(_uor_mpl_axes.Axes, 'plot3D'):
                _uor_mpl_axes.Axes.plot3D = _uor_safe_plot_3d
            if not hasattr(_uor_mpl_axes.Axes, 'plot3d'):
                _uor_mpl_axes.Axes.plot3d = _uor_safe_plot_3d
            _uor_Axes3D._uor_3d_guarded = True
    except Exception:
        pass

sys.argv = list(__uor_argv)
${pathSetup}_uor_ok = False
try:
    ${compileTarget}
    _uor_ok = True
finally:
    if _uor_ok:
        __uor_capture_plots()
    elif 'matplotlib.pyplot' in sys.modules:
        sys.modules['matplotlib.pyplot'].close('all')
`;
}

function safeChdir(py, cwd) {
  const target = cwd && cwd.startsWith('/') ? cwd : '/workspace';
  try {
    py.FS.mkdirTree('/workspace');
    py.FS.chdir(target);
  } catch {
    py.FS.chdir('/workspace');
  }
  return py.FS.cwd();
}

async function execPythonPayload(py, payload) {
  const stdoutChunks = [];
  const stderrChunks = [];
  py.setStdout({
    batched: (line) => {
      if (/^Matplotlib is building the font cache/i.test(String(line))) return;
      stdoutChunks.push(line);
    },
  });
  py.setStderr({
    batched: (line) => {
      if (/^Matplotlib is building the font cache/i.test(String(line))) return;
      stderrChunks.push(line);
    },
  });

  if (Array.isArray(payload.workspaceFiles)) {
    writeWorkspaceFiles(py, payload.workspaceFiles);
  }
  const cwd = safeChdir(py, payload.cwd || '/workspace');
  const spec = payload.spec || {};
  let exitCode = 0;

  try {
    if (spec.kind === 'install-python') {
      const version = py.runPython('import sys; sys.version');
      stdoutChunks.push(`Python ${version.split('\n')[0]} (Pyodide WebAssembly) is installed and ready in /workspace.`);
      await ensureMicropip(py);
      const extras = Array.isArray(spec.packages) ? spec.packages : [];
      if (extras.length > 0 && !payload.offline) {
        py.globals.set('__uor_pkgs', py.toPy(extras));
        await py.runPythonAsync(`
import micropip
await micropip.install(list(__uor_pkgs))
`);
        stdoutChunks.push(`Installed packages: ${extras.join(', ')}`);
      }
    } else if (spec.kind === 'python-version') {
      const ver = py.runPython('import sys; f"Python {sys.version.split()[0]} (Pyodide WASM)"');
      stdoutChunks.push(String(ver));
    } else if (spec.kind === 'pip-list') {
      await ensureMicropip(py);
      const out = await py.runPythonAsync(`
import micropip
pkgs = micropip.list()
lines = ["Package                  Version", "------------------------ ---------------"]
for name in sorted(pkgs.keys(), key=str.lower):
    lines.append(f"{name:<24} {pkgs[name].version}")
"\\n".join(lines)
`);
      stdoutChunks.push(String(out));
    } else if (spec.kind === 'pip-show') {
      await ensureMicropip(py);
      py.globals.set('__uor_pkgs', py.toPy(spec.packages || []));
      const out = await py.runPythonAsync(`
import micropip
pkgs = micropip.list()
found = []
for req in list(__uor_pkgs):
    match = next((k for k in pkgs.keys() if k.lower() == req.lower()), None)
    if match:
        info = pkgs[match]
        found.append(f"Name: {match}\\nVersion: {info.version}\\nSource: {info.source}")
    else:
        found.append(f"WARNING: Package(s) not found: {req}")
"\\n---\\n".join(found) if found else "Usage: pip show <package>"
`);
      stdoutChunks.push(String(out));
    } else if (spec.kind === 'pip-uninstall') {
      await ensureMicropip(py);
      const pkgs = Array.isArray(spec.packages) ? spec.packages : [];
      if (pkgs.length === 0) {
        stderrChunks.push('Usage: pip uninstall <package>');
        exitCode = 2;
      } else {
        py.globals.set('__uor_pkgs', py.toPy(pkgs));
        await py.runPythonAsync(`
import micropip
micropip.uninstall(list(__uor_pkgs))
`);
        stdoutChunks.push(`Successfully uninstalled ${pkgs.join(', ')}`);
      }
    } else if (spec.kind === 'pip-install') {
      if (payload.offline) {
        stderrChunks.push('pip install blocked: VM networking is set to Offline (Air-Gapped). Switch to Browser Net to install packages from PyPI.');
        exitCode = 1;
      } else {
        await ensureMicropip(py);
        const rawPkgs = Array.isArray(spec.packages) ? spec.packages : [];
        // Resolve `-r requirements.txt` if supplied
        const resolvedPkgs = [];
        for (let i = 0; i < rawPkgs.length; i += 1) {
          if ((rawPkgs[i] === '-r' || rawPkgs[i] === '--requirement') && rawPkgs[i + 1]) {
            const reqPath = rawPkgs[++i];
            const absReq = reqPath.startsWith('/') ? reqPath : `${cwd}/${reqPath}`;
            const reqText = new TextDecoder().decode(py.FS.readFile(absReq));
            for (const line of reqText.split(/\r?\n/)) {
              const clean = line.replace(/#.*$/, '').trim();
              if (clean) resolvedPkgs.push(clean);
            }
          } else {
            resolvedPkgs.push(rawPkgs[i]);
          }
        }
        if (resolvedPkgs.length === 0) {
          stderrChunks.push('Usage: pip install <package> [package2 ...] or pip install -r requirements.txt');
          exitCode = 2;
        } else {
          self.postMessage({ kind: 'progress', message: `Installing Python packages: ${resolvedPkgs.join(', ')}...` });
          py.globals.set('__uor_pkgs', py.toPy(resolvedPkgs));
          await py.runPythonAsync(`
import micropip
await micropip.install(list(__uor_pkgs))
`);
          stdoutChunks.push(`Successfully installed ${resolvedPkgs.join(', ')}`);
        }
      }
    } else if (spec.kind === 'python-code') {
      const code = String(spec.code || '');
      const args = Array.isArray(spec.args) ? spec.args : [];
      const { wantsMpl, wantsNumpy, wantsMath } = detectPythonPreambleFlags(code);
      py.globals.set('__uor_argv', py.toPy(['-c', ...args]));
      py.globals.set('__uor_code', code);
      py.globals.set('__uor_wants_mpl', wantsMpl);
      py.globals.set('__uor_wants_np', wantsNumpy);
      py.globals.set('__uor_wants_math', wantsMath);
      if (!payload.offline) {
        try {
          const importHints = `${wantsNumpy ? 'import numpy\n' : ''}${wantsMpl ? 'import matplotlib\n' : ''}`;
          await py.loadPackagesFromImports(importHints + code);
        } catch {
          // Non-pyodide imports will be resolved normally or via micropip
        }
      }
      await py.runPythonAsync(buildPythonExecutionScript({ includeFileGlobal: false }));
    } else if (spec.kind === 'python-file') {
      const rawFile = String(spec.filePath || '');
      const absFile = rawFile.startsWith('/') ? rawFile : `${cwd}/${rawFile}`;
      const args = Array.isArray(spec.args) ? spec.args : [];
      const source = new TextDecoder().decode(py.FS.readFile(absFile));
      const { wantsMpl, wantsNumpy, wantsMath } = detectPythonPreambleFlags(source);
      if (!payload.offline) {
        try {
          const importHints = `${wantsNumpy ? 'import numpy\n' : ''}${wantsMpl ? 'import matplotlib\n' : ''}`;
          await py.loadPackagesFromImports(importHints + source);
        } catch {
          // ignore
        }
      }
      py.globals.set('__uor_argv', py.toPy([absFile, ...args]));
      py.globals.set('__uor_file', absFile);
      py.globals.set('__uor_source', source);
      py.globals.set('__uor_wants_mpl', wantsMpl);
      py.globals.set('__uor_wants_np', wantsNumpy);
      py.globals.set('__uor_wants_math', wantsMath);
      await py.runPythonAsync(buildPythonExecutionScript({ includeFileGlobal: true }));
    } else if (spec.kind === 'python-module') {
      const modName = String(spec.moduleName || '');
      const args = Array.isArray(spec.args) ? spec.args : [];
      py.globals.set('__uor_mod', modName);
      py.globals.set('__uor_argv', py.toPy([modName, ...args]));
      await py.runPythonAsync(`
import sys, runpy
sys.argv = list(__uor_argv)
runpy.run_module(__uor_mod, run_name='__main__', alter_sys=True)
`);
    }
  } catch (err) {
    const msg = String(err?.message || err);
    // Clean SystemExit(0) should still exit 0
    if (/SystemExit:\s*0\b/.test(msg)) {
      exitCode = 0;
    } else {
      stderrChunks.push(msg);
      exitCode = 1;
    }
  }

  const outFiles = collectWorkspaceFiles(py);
  return {
    ok: exitCode === 0,
    exitCode,
    stdout: stdoutChunks.join('\n') + (stdoutChunks.length ? '\n' : ''),
    stderr: stderrChunks.join('\n') + (stderrChunks.length ? '\n' : ''),
    cwd: py.FS.cwd(),
    files: outFiles,
  };
}

async function execReplLine(py, payload) {
  const stdoutChunks = [];
  const stderrChunks = [];
  py.setStdout({
    batched: (line) => {
      if (/^Matplotlib is building the font cache/i.test(String(line))) return;
      stdoutChunks.push(line);
    },
  });
  py.setStderr({
    batched: (line) => {
      if (/^Matplotlib is building the font cache/i.test(String(line))) return;
      stderrChunks.push(line);
    },
  });

  if (Array.isArray(payload.workspaceFiles)) {
    writeWorkspaceFiles(py, payload.workspaceFiles);
  }
  safeChdir(py, payload.cwd || '/workspace');

  if (!replNamespace) {
    replNamespace = py.runPython(`{'__name__': '__main__'}`);
  }

  const line = String(payload.line ?? '');
  if (!replBuffer && (line.trim() === 'exit()' || line.trim() === 'quit()')) {
    replBuffer = '';
    return {
      exited: true,
      needsMore: false,
      stdout: '',
      stderr: '',
      files: collectWorkspaceFiles(py),
    };
  }

  replBuffer = replBuffer ? `${replBuffer}\n${line}` : line;
  py.globals.set('__uor_repl_src', replBuffer);
  py.globals.set('__uor_repl_ns', replNamespace);

  try {
    const status = await py.runPythonAsync(`
import codeop
__uor_res = "ok"
try:
    __uor_compiled = codeop.compile_command(__uor_repl_src, "<stdin>", "single")
    if __uor_compiled is None:
        __uor_res = "more"
    else:
        exec(__uor_compiled, __uor_repl_ns)
except SystemExit:
    __uor_res = "exit"
__uor_res
`);
    if (status === 'more') {
      return {
        exited: false,
        needsMore: true,
        stdout: stdoutChunks.join('\n') + (stdoutChunks.length ? '\n' : ''),
        stderr: stderrChunks.join('\n') + (stderrChunks.length ? '\n' : ''),
        files: [],
      };
    }
    replBuffer = '';
    return {
      exited: status === 'exit',
      needsMore: false,
      stdout: stdoutChunks.join('\n') + (stdoutChunks.length ? '\n' : ''),
      stderr: stderrChunks.join('\n') + (stderrChunks.length ? '\n' : ''),
      files: collectWorkspaceFiles(py),
    };
  } catch (err) {
    replBuffer = '';
    stderrChunks.push(String(err?.message || err));
    return {
      exited: false,
      needsMore: false,
      stdout: stdoutChunks.join('\n') + (stdoutChunks.length ? '\n' : ''),
      stderr: stderrChunks.join('\n') + (stderrChunks.length ? '\n' : ''),
      files: collectWorkspaceFiles(py),
    };
  }
}

self.onmessage = async ({ data }) => {
  const { id, action, payload = {} } = data || {};
  try {
    if (action === 'init') {
      const py = await ensurePyodide();
      const version = String(py.runPython('import sys; sys.version.split()[0]'));
      self.postMessage({ id, ok: true, version });
      return;
    }

    if (action === 'exec') {
      const py = await ensurePyodide();
      const result = await execPythonPayload(py, payload);
      self.postMessage({ id, ok: true, result });
      return;
    }

    if (action === 'repl_line') {
      const py = await ensurePyodide();
      const result = await execReplLine(py, payload);
      self.postMessage({ id, ok: true, result });
      return;
    }

    if (action === 'repl_reset') {
      replBuffer = '';
      replNamespace = null;
      self.postMessage({ id, ok: true });
      return;
    }

    throw new Error(`Unknown Pyodide worker action: ${action}`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: String(err?.message || err),
    });
  }
};
