import assert from 'node:assert/strict';
import { execFile, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);
import {
  decodeUordPacket,
  encodeUordPacket,
  floatLogProbToQ88,
  parseUordShardManifest,
  q88ToFloatLogProb,
} from './uorDistillSchema.ts';

test('UORD v1 packet round-trips sparse top-K teacher logits and rejects 1-byte tamper', () => {
  const tokens = [
    {
      tokenId: 42,
      candidates: [
        { id: 100, q88LogProb: floatLogProbToQ88(-0.25) },
        { id: 200, q88LogProb: floatLogProbToQ88(-1.5) },
        { id: 300, q88LogProb: floatLogProbToQ88(-4.125) },
      ],
    },
    {
      tokenId: 999,
      candidates: [
        { id: 5, q88LogProb: floatLogProbToQ88(-0.125) },
        { id: 77, q88LogProb: floatLogProbToQ88(-2.75) },
        { id: 1234, q88LogProb: floatLogProbToQ88(-6.5) },
      ],
    },
  ];

  const encoded = encodeUordPacket({ vocabSize: 32000, topK: 3, tokens });
  const decoded = decodeUordPacket(encoded);
  assert.equal(decoded.version, 1);
  assert.equal(decoded.numTokens, 2);
  assert.equal(decoded.topK, 3);
  assert.equal(decoded.vocabSize, 32000);
  assert.equal(q88ToFloatLogProb(decoded.tokens[0].candidates[0].q88LogProb), -0.25);
  assert.deepEqual(decoded.tokens, tokens);

  // Planted 1-byte corruption inside payload must fail SHA-256 verification
  const tampered = encoded.slice();
  tampered[26] ^= 0x01;
  assert.throws(() => decodeUordPacket(tampered), /SHA-256 mismatch/i);

  // Cross-language byte-exact verification against Python Lane 2 packager
  const pyHex = execFileSync(
    'python3',
    ['scripts/lane2/distill_and_rlvr.py', '--emit-fixture-hex'],
    { encoding: 'utf8' }
  ).trim();
  const tsHex = Buffer.from(encoded).toString('hex');
  assert.equal(tsHex, pyHex);
});

test('Python streaming corpus chunker exports deterministic UORD v1 shards readable byte-exact by TypeScript', async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'uor_uord_shards_'));
  try {
    const corpusPath = path.join(tmpRoot, 'corpus.jsonl');
    const outDir = path.join(tmpRoot, 'shards');
    const records = [
      {
        tokenId: 11,
        candidates: [
          { id: 1, logProb: -0.25 },
          { id: 2, logProb: -1.5 },
        ],
      },
      {
        tokenId: 22,
        candidates: [
          { id: 3, logProb: -0.5 },
          { id: 4, logProb: -2.25 },
        ],
      },
      {
        tokenId: 33,
        candidates: [
          { id: 5, logProb: -0.125 },
          { id: 6, logProb: -3.0 },
        ],
      },
    ];
    fs.writeFileSync(corpusPath, records.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');

    execFileSync(
      'python3',
      [
        'scripts/lane2/distill_and_rlvr.py',
        '--chunk-corpus',
        corpusPath,
        outDir,
        '--vocab-size',
        '256',
        '--top-k',
        '2',
        '--tokens-per-shard',
        '2',
      ],
      { encoding: 'utf8' }
    );

    const verifyJson = execFileSync(
      'python3',
      [
        'scripts/lane2/distill_and_rlvr.py',
        '--verify-manifest',
        path.join(outDir, 'manifest.uord.json'),
      ],
      { encoding: 'utf8' }
    );
    const verified = JSON.parse(verifyJson) as { valid: boolean; shardCount: number; totalTokens: number };
    assert.equal(verified.valid, true);
    assert.equal(verified.shardCount, 2);
    assert.equal(verified.totalTokens, 3);

    const manifest = parseUordShardManifest(
      fs.readFileSync(path.join(outDir, 'manifest.uord.json'), 'utf8')
    );
    assert.equal(manifest.shards.length, 2);
    let totalDecoded = 0;
    for (const shard of manifest.shards) {
      const bytes = new Uint8Array(fs.readFileSync(path.join(outDir, shard.filename)));
      assert.equal(bytes.byteLength, shard.byteLength);
      const pkt = decodeUordPacket(bytes);
      assert.equal(pkt.numTokens, shard.numTokens);
      assert.equal(pkt.topK, 2);
      assert.equal(pkt.vocabSize, 256);
      totalDecoded += pkt.numTokens;
    }
    assert.equal(totalDecoded, 3);

    const benchJson = execFileSync(
      'python3',
      ['scripts/lane2/distill_and_rlvr.py', '--bench-rlvr', '--tasks', '6', '--workers', '2'],
      { encoding: 'utf8' }
    );
    const bench = JSON.parse(benchJson) as {
      task_count: number;
      passed_count: number;
      failed_count: number;
      tasks_per_sec: number;
    };
    assert.equal(bench.task_count, 6);
    assert.equal(bench.passed_count, 5);
    assert.equal(bench.failed_count, 1);
    assert.ok(bench.tasks_per_sec > 0);

    const bench32Json = execFileSync(
      'python3',
      ['scripts/lane2/distill_and_rlvr.py', '--bench-rlvr', '--tasks', '32', '--workers', '4'],
      { encoding: 'utf8' }
    );
    const bench32 = JSON.parse(bench32Json) as {
      task_count: number;
      passed_count: number;
      failed_count: number;
      tasks_per_sec: number;
      domains: Record<string, { total: number; passed: number }>;
    };
    assert.equal(bench32.task_count, 32);
    assert.equal(bench32.passed_count, 28);
    assert.equal(bench32.failed_count, 4);
    assert.ok(bench32.tasks_per_sec > 0);
    assert.ok(Object.keys(bench32.domains).length >= 5);

    const corpusSrc = path.join(tmpRoot, 'src_sample');
    const corpusPacked = path.join(tmpRoot, 'packed_corpus');
    fs.mkdirSync(corpusSrc, { recursive: true });
    fs.writeFileSync(path.join(corpusSrc, 'one.ts'), 'export const one = 1;\n', 'utf8');
    fs.writeFileSync(path.join(corpusSrc, 'dup.ts'), 'export const one = 1;\n', 'utf8');
    fs.writeFileSync(path.join(corpusSrc, 'two.py'), 'def two():\n    return 2\n', 'utf8');

    const packJson = execFileSync(
      'python3',
      ['scripts/lane2/distill_and_rlvr.py', '--pack-coding-corpus', corpusSrc, corpusPacked],
      { encoding: 'utf8' }
    );
    const packedManifest = JSON.parse(packJson) as {
      uniqueFiles: number;
      deduplicatedFiles: number;
      totalChunks: number;
      corpusSha256: string;
    };
    assert.equal(packedManifest.uniqueFiles, 2);
    assert.equal(packedManifest.deduplicatedFiles, 1);
    assert.equal(packedManifest.totalChunks, 2);
    assert.equal(packedManifest.corpusSha256.length, 64);

    // Cross-runtime verification of Python --export-teacher-uord -> TypeScript decodeUordPacket
    const teacherIn = path.join(corpusPacked, 'corpus.jsonl');
    const teacherOut = path.join(tmpRoot, 'teacher_uord');
    const srv = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            choices: [
              {
                logprobs: {
                  content: [
                    {
                      token: 'export',
                      logprob: -0.125,
                      top_logprobs: [
                        { token: 'export', logprob: -0.125 },
                        { token: 'const', logprob: -1.5 },
                        { token: 'let', logprob: -3.25 },
                      ],
                    },
                  ],
                },
              },
            ],
          })
        );
      });
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    try {
      const addr = srv.address();
      if (!addr || typeof addr === 'string') throw new Error('Expected TCP port');
      const { stdout: expJson } = await execFileAsync(
        'python3',
        [
          'scripts/lane2/distill_and_rlvr.py',
          '--export-teacher-uord',
          teacherIn,
          teacherOut,
          '--endpoint',
          `http://127.0.0.1:${addr.port}/v1/chat/completions`,
          '--model',
          'mock-qwen-coder',
          '--top-k',
          '3',
          '--vocab-size',
          '1024',
          '--tokens-per-shard',
          '1',
        ],
        { encoding: 'utf8' }
      );
      const exp = JSON.parse(expJson) as {
        exportedRecords: number;
        totalTokens: number;
        shardCount: number;
      };
      assert.equal(exp.exportedRecords, 2);
      assert.equal(exp.totalTokens, 2);
      assert.equal(exp.shardCount, 2);

      const tManifest = parseUordShardManifest(
        fs.readFileSync(path.join(teacherOut, 'manifest.uord.json'), 'utf8')
      );
      assert.equal(tManifest.shards.length, 2);
      const s0 = decodeUordPacket(
        new Uint8Array(fs.readFileSync(path.join(teacherOut, tManifest.shards[0].filename)))
      );
      assert.equal(s0.topK, 3);
      assert.equal(s0.vocabSize, 1024);
      assert.equal(s0.tokens[0].candidates[0].q88LogProb, floatLogProbToQ88(-0.125));
    } finally {
      srv.close();
    }
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
