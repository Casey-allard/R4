// Stage P7-L1A: Live 30-Task Coding `pass@1` Harness for Native `uor-r4-q40-serve`
// Zero llama.cpp, zero Python tooling (python3 invoked ONLY as target code test interpreter).

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { spawn, spawnSync } from "node:child_process";

const args = process.argv.slice(2);
let bin = "/mnt/nvme2tb/claude/uor-native/runs/r4-main/uor-r4-native/target/release/uor-r4-q40-serve";
let modelDir = "/mnt/nvme2tb/claude/uor-native/runs/p7-l1a-native/uorq40";
let tasksPath = "/mnt/nvme2tb/claude/uor-native/runs/p6b2d-muse-rlvr/heldout_tasks_p5_32k.jsonl";
let qsaMode = "cubic";
let label = "q40_native_cubic";
let maxTokens = 256;
let outJson = null;

for (let i = 0; i < args.length; i++) {
  if (args[i] === "--bin") bin = args[++i];
  else if (args[i] === "--model-dir") modelDir = args[++i];
  else if (args[i] === "--tasks") tasksPath = args[++i];
  else if (args[i] === "--qsa-mode") qsaMode = args[++i];
  else if (args[i] === "--label") label = args[++i];
  else if (args[i] === "--max-tokens") maxTokens = Number(args[++i]);
  else if (args[i] === "--out") outJson = args[++i];
}

function extractCandidate(language, prompt, completion) {
  let clean = completion.replace(/^```[a-zA-Z0-9]*\n?/, "");
  const fenceIdx = clean.indexOf("```");
  if (fenceIdx >= 0) clean = clean.slice(0, fenceIdx);
  const full = prompt + "\n" + clean;
  if (language === "python") {
    const lines = full.split("\n");
    const kept = [lines[0]];
    for (let i = 1; i < lines.length; i++) {
      const ln = lines[i];
      if (ln.trim() === "" || ln.startsWith(" ") || ln.startsWith("\t")) kept.push(ln);
      else break;
    }
    return kept.join("\n").trimEnd() + "\n";
  }
  if (language === "rustc") {
    let depth = 0, started = false, endIdx = full.length;
    for (let i = 0; i < full.length; i++) {
      if (full[i] === "{") { depth++; started = true; }
      else if (full[i] === "}") { depth--; if (started && depth === 0) { endIdx = i + 1; break; } }
    }
    return full.slice(0, endIdx).trimEnd() + "\n";
  }
  const first = full.split("\n")[0];
  if (first.includes("=>") && !first.trimEnd().endsWith("{")) {
    const semi = clean.indexOf(";");
    if (semi >= 0) return prompt + " " + clean.slice(0, semi + 1).trim() + "\n";
    return prompt + " " + (clean.split("\n")[0] ?? "").trim() + "\n";
  }
  let depth = 0, started = false, endIdx = full.length;
  for (let i = 0; i < full.length; i++) {
    if (full[i] === "{") { depth++; started = true; }
    else if (full[i] === "}") { depth--; if (started && depth === 0) { endIdx = full[i + 1] === ";" ? i + 2 : i + 1; break; } }
  }
  return full.slice(0, endIdx).trimEnd() + "\n";
}

function gradeOne(language, code, testCode) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "uor_q40_eval_"));
  try {
    if (language === "python") {
      const fp = path.join(dir, "t.py");
      fs.writeFileSync(fp, code + "\n" + testCode + "\n");
      const r = spawnSync("python3", [fp], { timeout: 5000, encoding: "utf8" });
      return { ok: r.status === 0, err: (r.stderr || "").trim().slice(0, 180) };
    }
    if (language === "rustc") {
      const fp = path.join(dir, "t.rs");
      const ob = path.join(dir, "tbin");
      fs.writeFileSync(fp, code + "\nfn main() {\n" + testCode + "\n}\n");
      const c = spawnSync("rustc", ["--edition=2021", "-O", fp, "-o", ob], { timeout: 15000, encoding: "utf8" });
      if (c.status !== 0) return { ok: false, err: (c.stderr || "").trim().slice(0, 180) };
      const r = spawnSync(ob, [], { timeout: 5000, encoding: "utf8" });
      return { ok: r.status === 0, err: (r.stderr || "").trim().slice(0, 180) };
    }
    const f = path.join(dir, "sol.cjs");
    const t = path.join(dir, "test.cjs");
    fs.writeFileSync(f, code, "utf8");
    fs.writeFileSync(t, `const sol = require("./sol.cjs");\n${testCode}\n`, "utf8");
    const r = spawnSync("node", [t], { cwd: dir, timeout: 5000, encoding: "utf8" });
    return { ok: r.status === 0, err: (r.stderr || "").trim().slice(0, 180) };
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

async function main() {
  const tasks = fs.readFileSync(tasksPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));
  const proc = spawn(bin, ["--model-dir", modelDir, "--cuda", "--qsa-mode", qsaMode, "--serve-stdio"], {
    stdio: ["pipe", "pipe", "pipe"],
  });
  proc.stderr.on("data", (d) => process.stderr.write(d));
  const rl = readline.createInterface({ input: proc.stdout });
  const lines = [];
  let pendingResolve = null;
  rl.on("line", (ln) => {
    if (!ln.startsWith("{")) { process.stderr.write(ln + "\n"); return; }
    if (pendingResolve) { const r = pendingResolve; pendingResolve = null; r(ln); }
    else lines.push(ln);
  });
  const nextLine = () => new Promise((res) => {
    if (lines.length > 0) res(lines.shift());
    else pendingResolve = res;
  });

  let passed = 0;
  const byLang = {};
  const results = [];
  const t0 = Date.now();
  for (const t of tasks) {
    const req = JSON.stringify({ id: t.task_id, prompt: t.prompt + "\n", max_tokens: maxTokens });
    proc.stdin.write(req + "\n");
    const resp = JSON.parse(await nextLine());
    const cand = extractCandidate(t.language, t.prompt, resp.completion);
    const g = gradeOne(t.language, cand, t.test_code);
    byLang[t.language] = byLang[t.language] || { pass: 0, total: 0 };
    byLang[t.language].total++;
    if (g.ok) { passed++; byLang[t.language].pass++; }
    results.push({
      task_id: t.task_id,
      language: t.language,
      ok: g.ok,
      tok_s: resp.tok_s,
      n_gen: resp.n_gen,
      err: g.err,
      candidate: cand,
      raw_completion: resp.completion,
    });
    console.log(`[${g.ok ? "PASS" : "FAIL"}] ${t.task_id.padEnd(20)} ${resp.n_gen}tok ${resp.tok_s.toFixed(1)}t/s ${g.ok ? "" : "| " + g.err.replace(/\n/g, " ")}`);
  }
  proc.stdin.end();
  await new Promise((res) => proc.on("close", res));
  const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`[Q40-PASS1] label=${label} mode=${qsaMode} pass=${passed}/${tasks.length} (${(100 * passed / tasks.length).toFixed(1)}%) elapsed=${elapsed}s by_lang=${JSON.stringify(byLang)}`);
  if (outJson) {
    fs.writeFileSync(outJson, JSON.stringify({ label, qsaMode, passed, total: tasks.length, byLang, elapsed_s: Number(elapsed), results }, null, 2));
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
