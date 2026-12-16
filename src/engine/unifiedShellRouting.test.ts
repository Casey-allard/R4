import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  tokenizeShellArgs,
  splitShellSegments,
  parsePythonCommand,
  sanitizeLinuxCommand,
  classifyUnifiedSegment,
  planUnifiedCommand,
} from './unifiedShellRouting.ts';

describe('unifiedShellRouting', () => {
  describe('tokenizeShellArgs', () => {
    it('respects single/double quotes and escaped characters', () => {
      assert.deepEqual(
        tokenizeShellArgs(`python3 -c "print('hello world')" arg\\ 2`),
        ['python3', '-c', "print('hello world')", 'arg 2']
      );
      assert.deepEqual(
        tokenizeShellArgs(`pip install "numpy>=1.26" 'six'`),
        ['pip', 'install', 'numpy>=1.26', 'six']
      );
    });
  });

  describe('splitShellSegments', () => {
    it('splits unquoted && and ; while preserving quoted semicolons and &&', () => {
      const segs = splitShellSegments(
        `pip install six && python3 -c "import six; print('a && b')" ; ls -la`
      );
      assert.deepEqual(segs, [
        { cmd: 'pip install six', op: '&&' },
        { cmd: `python3 -c "import six; print('a && b')"`, op: ';' },
        { cmd: 'ls -la', op: null },
      ]);
    });
  });

  describe('parsePythonCommand', () => {
    it('parses python3 --version and -V', () => {
      assert.equal(parsePythonCommand('python3 --version')?.kind, 'python-version');
      assert.equal(parsePythonCommand('python -V')?.kind, 'python-version');
    });

    it('parses python3 -c inline code with trailing args', () => {
      const parsed = parsePythonCommand(`python3 -c "import sys; print(sys.argv[1])" hello`);
      assert.ok(parsed);
      assert.equal(parsed.kind, 'python-code');
      assert.equal(parsed.code, 'import sys; print(sys.argv[1])');
      assert.deepEqual(parsed.args, ['hello']);
    });

    it('parses python3 script.py with arguments and flags', () => {
      const parsed = parsePythonCommand('python3 -u scripts/demo.py --count 3');
      assert.ok(parsed);
      assert.equal(parsed.kind, 'python-file');
      assert.equal(parsed.filePath, 'scripts/demo.py');
      assert.deepEqual(parsed.args, ['--count', '3']);
    });

    it('parses bare python / python3 as interactive REPL', () => {
      assert.equal(parsePythonCommand('python3')?.kind, 'python-repl');
      assert.equal(parsePythonCommand('python')?.kind, 'python-repl');
      assert.equal(parsePythonCommand('python3 -i')?.kind, 'python-repl');
    });

    it('parses pip, pip3, micropip, and python3 -m pip commands', () => {
      const p1 = parsePythonCommand('pip install numpy sympy');
      assert.ok(p1);
      assert.equal(p1.kind, 'pip-install');
      assert.deepEqual(p1.packages, ['numpy', 'sympy']);

      const p2 = parsePythonCommand('python3 -m pip install -q six');
      assert.ok(p2);
      assert.equal(p2.kind, 'pip-install');
      assert.deepEqual(p2.packages, ['six']);

      const p3 = parsePythonCommand('pip3 list');
      assert.equal(p3?.kind, 'pip-list');

      const p4 = parsePythonCommand('pip show six');
      assert.equal(p4?.kind, 'pip-show');
      assert.deepEqual(p4?.packages, ['six']);

      const p5 = parsePythonCommand('pip uninstall -y six');
      assert.equal(p5?.kind, 'pip-uninstall');
      assert.deepEqual(p5?.packages, ['six']);
    });

    it('parses package-manager install python requests into install-python', () => {
      const p1 = parsePythonCommand('apt install -y python3');
      assert.ok(p1);
      assert.equal(p1.kind, 'install-python');
      assert.deepEqual(p1.packages, []);

      const p2 = parsePythonCommand('apk add python3 numpy');
      assert.ok(p2);
      assert.equal(p2.kind, 'install-python');
      assert.deepEqual(p2.packages, ['numpy']);

      const p3 = parsePythonCommand('install python');
      assert.ok(p3);
      assert.equal(p3.kind, 'install-python');

      const p4 = parsePythonCommand('sudo -E apt-get install -y python3 python3-numpy build-essential');
      assert.ok(p4);
      assert.equal(p4.kind, 'install-python');
      assert.deepEqual(p4.packages, ['numpy']);

      const p5 = parsePythonCommand('pip install --upgrade pip setuptools wheel');
      assert.ok(p5);
      assert.equal(p5.kind, 'pip-list');
      assert.equal(sanitizeLinuxCommand('sudo python3 -V'), 'python3 -V');
    });

    it('returns null for non-Python commands', () => {
      assert.equal(parsePythonCommand('ls -la'), null);
      assert.equal(parsePythonCommand('cc hello.c -o hello'), null);
      assert.equal(parsePythonCommand('dmesg'), null);
    });
  });

  describe('classifyUnifiedSegment', () => {
    it('routes Python & pip to pyodide', () => {
      assert.equal(classifyUnifiedSegment('python3 -c "print(1)"').target, 'pyodide');
      assert.equal(classifyUnifiedSegment('pip install six').target, 'pyodide');
      assert.equal(classifyUnifiedSegment('apt install python3').target, 'pyodide');
    });

    it('routes MVM specialty tools to mvm-rv64 and normalizes gcc/clang to cc', () => {
      const gccSeg = classifyUnifiedSegment('gcc main.c -o main');
      assert.equal(gccSeg.target, 'mvm-rv64');
      assert.equal(gccSeg.effectiveCommand, 'cc main.c -o main');

      const clangSeg = classifyUnifiedSegment('clang app.c -o app');
      assert.equal(clangSeg.target, 'mvm-rv64');
      assert.equal(clangSeg.effectiveCommand, 'cc app.c -o app');

      assert.equal(classifyUnifiedSegment('make build').target, 'mvm-rv64');
      assert.equal(classifyUnifiedSegment('git status').target, 'mvm-rv64');
      assert.equal(classifyUnifiedSegment('jq . package.json').target, 'mvm-rv64');
    });

    it('routes Linux kernel & interactive TTY commands to linux-v86', () => {
      assert.equal(classifyUnifiedSegment('vi notes.txt').target, 'linux-v86');
      assert.equal(classifyUnifiedSegment('dmesg | tail -n 10').target, 'linux-v86');
      assert.equal(classifyUnifiedSegment('ping -c 1 1.1.1.1').target, 'linux-v86');
      assert.equal(classifyUnifiedSegment('mount').target, 'linux-v86');
    });

    it('respects explicit linux/v86 and mvm escape prefixes', () => {
      const l = classifyUnifiedSegment('linux uname -sr');
      assert.equal(l.target, 'linux-v86');
      assert.equal(l.explicitPrefix, true);
      assert.equal(l.effectiveCommand, 'uname -sr');

      const v = classifyUnifiedSegment('v86 ps aux');
      assert.equal(v.target, 'linux-v86');
      assert.equal(v.explicitPrefix, true);
      assert.equal(v.effectiveCommand, 'ps aux');

      const m = classifyUnifiedSegment('mvm ls -la');
      assert.equal(m.target, 'mvm-rv64');
      assert.equal(m.explicitPrefix, true);
      assert.equal(m.effectiveCommand, 'ls -la');
    });

    it('routes uname to linux-v86 when Linux is already online, otherwise fallback', () => {
      assert.equal(classifyUnifiedSegment('uname -a', { linuxOnline: false }).target, 'mvm-rv64');
      assert.equal(classifyUnifiedSegment('uname -a', { linuxOnline: true }).target, 'linux-v86');
    });
  });

  describe('planUnifiedCommand', () => {
    it('plans mixed multi-runtime chains across pyodide, mvm-rv64, and linux-v86', () => {
      const plan = planUnifiedCommand(
        `pip install six && python3 -c "import six; print(1)" && ls -la ; linux uname -sr`
      );
      assert.equal(plan.length, 4);
      assert.equal(plan[0].target, 'pyodide');
      assert.equal(plan[0].pythonSpec?.kind, 'pip-install');
      assert.equal(plan[0].op, '&&');

      assert.equal(plan[1].target, 'pyodide');
      assert.equal(plan[1].pythonSpec?.kind, 'python-code');
      assert.equal(plan[1].op, '&&');

      assert.equal(plan[2].target, 'mvm-rv64');
      assert.equal(plan[2].effectiveCommand, 'ls -la');
      assert.equal(plan[2].op, ';');

      assert.equal(plan[3].target, 'linux-v86');
      assert.equal(plan[3].effectiveCommand, 'uname -sr');
      assert.equal(plan[3].op, null);
    });
  });

  describe('sanitizeLinuxCommand BusyBox ash compatibility', () => {
    it('strips sudo and normalizes pipefail and source while preserving quoted text', () => {
      assert.equal(sanitizeLinuxCommand('set -euo pipefail && echo ok'), 'set -eu && echo ok');
      assert.equal(sanitizeLinuxCommand('set -o pipefail && uname -s'), 'true && uname -s');
      assert.equal(
        sanitizeLinuxCommand('sudo source .env && python3 -V'),
        '. .env && python3 -V'
      );
      assert.equal(
        sanitizeLinuxCommand('echo "set -euo pipefail; source x" && set -eo pipefail && pwd'),
        'echo "set -euo pipefail; source x" && set -e && pwd'
      );
    });
  });
});
