/**
 * Pure line-level Diff Hunk engine (Accept/Reject per hunk) & Turn Checkpoint Rewind store.
 * Decoupled from React so every edit/revert/rewind operation is deterministic and unit-tested.
 */

import type { WorkspaceFile } from './d11Runtime';

export interface DiffHunkLine {
  readonly kind: 'context' | 'removed' | 'added';
  readonly oldLineNum: number | null;
  readonly newLineNum: number | null;
  readonly text: string;
}

export interface DiffHunk {
  readonly id: string;
  readonly index: number;
  readonly oldStart: number;
  readonly oldCount: number;
  readonly newStart: number;
  readonly newCount: number;
  readonly addedCount: number;
  readonly removedCount: number;
  readonly lines: readonly DiffHunkLine[];
  readonly oldLines: readonly string[];
  readonly newLines: readonly string[];
  /** Internal anchor slice bounds into the raw old/new arrays */
  readonly rawOldStart: number;
  readonly rawOldEnd: number;
  readonly rawNewStart: number;
  readonly rawNewEnd: number;
}

export interface HunkedFileDiff {
  readonly hunks: readonly DiffHunk[];
  readonly totalAdded: number;
  readonly totalRemoved: number;
  readonly identical: boolean;
}

interface RawOp {
  readonly kind: 'equal' | 'remove' | 'add';
  readonly oldIdx: number;
  readonly newIdx: number;
  readonly text: string;
}

function computeLineOps(oldLines: readonly string[], newLines: readonly string[]): RawOp[] {
  const m = oldLines.length;
  const n = newLines.length;

  // Fast trim of identical prefix & suffix
  let prefix = 0;
  while (prefix < m && prefix < n && oldLines[prefix] === newLines[prefix]) {
    prefix++;
  }
  let suffix = 0;
  while (
    suffix < m - prefix &&
    suffix < n - prefix &&
    oldLines[m - 1 - suffix] === newLines[n - 1 - suffix]
  ) {
    suffix++;
  }

  const ops: RawOp[] = [];
  for (let i = 0; i < prefix; i++) {
    ops.push({ kind: 'equal', oldIdx: i, newIdx: i, text: oldLines[i] });
  }

  const midOld = oldLines.slice(prefix, m - suffix);
  const midNew = newLines.slice(prefix, n - suffix);
  const aLen = midOld.length;
  const bLen = midNew.length;

  if (aLen === 0 && bLen > 0) {
    for (let j = 0; j < bLen; j++) {
      ops.push({ kind: 'add', oldIdx: prefix, newIdx: prefix + j, text: midNew[j] });
    }
  } else if (bLen === 0 && aLen > 0) {
    for (let i = 0; i < aLen; i++) {
      ops.push({ kind: 'remove', oldIdx: prefix + i, newIdx: prefix, text: midOld[i] });
    }
  } else if (aLen > 0 && bLen > 0) {
    // Bounded DP LCS for clean minimal diffs (fallback to block replace if huge)
    if (aLen * bLen <= 160_000) {
      const dp = new Int32Array((aLen + 1) * (bLen + 1));
      const stride = bLen + 1;
      for (let i = aLen - 1; i >= 0; i--) {
        for (let j = bLen - 1; j >= 0; j--) {
          if (midOld[i] === midNew[j]) {
            dp[i * stride + j] = dp[(i + 1) * stride + (j + 1)] + 1;
          } else {
            const down = dp[(i + 1) * stride + j];
            const right = dp[i * stride + (j + 1)];
            dp[i * stride + j] = down >= right ? down : right;
          }
        }
      }
      let i = 0;
      let j = 0;
      while (i < aLen && j < bLen) {
        if (midOld[i] === midNew[j]) {
          ops.push({
            kind: 'equal',
            oldIdx: prefix + i,
            newIdx: prefix + j,
            text: midOld[i],
          });
          i++;
          j++;
        } else if (dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
          ops.push({
            kind: 'remove',
            oldIdx: prefix + i,
            newIdx: prefix + j,
            text: midOld[i],
          });
          i++;
        } else {
          ops.push({
            kind: 'add',
            oldIdx: prefix + i,
            newIdx: prefix + j,
            text: midNew[j],
          });
          j++;
        }
      }
      while (i < aLen) {
        ops.push({ kind: 'remove', oldIdx: prefix + i, newIdx: prefix + j, text: midOld[i] });
        i++;
      }
      while (j < bLen) {
        ops.push({ kind: 'add', oldIdx: prefix + i, newIdx: prefix + j, text: midNew[j] });
        j++;
      }
    } else {
      for (let i = 0; i < aLen; i++) {
        ops.push({ kind: 'remove', oldIdx: prefix + i, newIdx: prefix, text: midOld[i] });
      }
      for (let j = 0; j < bLen; j++) {
        ops.push({ kind: 'add', oldIdx: prefix + aLen, newIdx: prefix + j, text: midNew[j] });
      }
    }
  }

  for (let k = 0; k < suffix; k++) {
    const oi = m - suffix + k;
    const ni = n - suffix + k;
    ops.push({ kind: 'equal', oldIdx: oi, newIdx: ni, text: oldLines[oi] });
  }

  return ops;
}

/**
 * Group line-level diff operations into reviewable hunks with surrounding context lines.
 */
export function computeDiffHunks(
  oldContent: string,
  newContent: string,
  contextLines = 2
): HunkedFileDiff {
  if (oldContent === newContent) {
    return { hunks: [], totalAdded: 0, totalRemoved: 0, identical: true };
  }

  const oldLines = oldContent.split('\n');
  const newLines = newContent.split('\n');
  const ops = computeLineOps(oldLines, newLines);

  // Locate contiguous change clusters separated by more than 2 * contextLines equal lines
  const changeIndices: number[] = [];
  for (let i = 0; i < ops.length; i++) {
    if (ops[i].kind !== 'equal') changeIndices.push(i);
  }
  if (changeIndices.length === 0) {
    return { hunks: [], totalAdded: 0, totalRemoved: 0, identical: true };
  }

  const groups: Array<{ startOp: number; endOp: number }> = [];
  let grpStart = changeIndices[0];
  let grpEnd = changeIndices[0];

  for (let k = 1; k < changeIndices.length; k++) {
    const idx = changeIndices[k];
    if (idx - grpEnd <= contextLines * 2 + 1) {
      grpEnd = idx;
    } else {
      groups.push({ startOp: grpStart, endOp: grpEnd });
      grpStart = idx;
      grpEnd = idx;
    }
  }
  groups.push({ startOp: grpStart, endOp: grpEnd });

  let totalAdded = 0;
  let totalRemoved = 0;

  const hunks: DiffHunk[] = groups.map((g, hIdx) => {
    const ctxStart = Math.max(0, g.startOp - contextLines);
    const ctxEnd = Math.min(ops.length - 1, g.endOp + contextLines);
    const slice = ops.slice(ctxStart, ctxEnd + 1);

    const lines: DiffHunkLine[] = [];
    const hunkOldLines: string[] = [];
    const hunkNewLines: string[] = [];
    let added = 0;
    let removed = 0;

    // Exact raw indices of the non-context change range for surgical revert/accept
    let rawOldStart = oldLines.length;
    let rawOldEnd = 0;
    let rawNewStart = newLines.length;
    let rawNewEnd = 0;

    for (let i = g.startOp; i <= g.endOp; i++) {
      const op = ops[i];
      if (op.kind === 'equal') {
        rawOldStart = Math.min(rawOldStart, op.oldIdx);
        rawOldEnd = Math.max(rawOldEnd, op.oldIdx + 1);
        rawNewStart = Math.min(rawNewStart, op.newIdx);
        rawNewEnd = Math.max(rawNewEnd, op.newIdx + 1);
        hunkOldLines.push(op.text);
        hunkNewLines.push(op.text);
      } else if (op.kind === 'remove') {
        rawOldStart = Math.min(rawOldStart, op.oldIdx);
        rawOldEnd = Math.max(rawOldEnd, op.oldIdx + 1);
        rawNewStart = Math.min(rawNewStart, op.newIdx);
        rawNewEnd = Math.max(rawNewEnd, op.newIdx);
        hunkOldLines.push(op.text);
      } else {
        rawOldStart = Math.min(rawOldStart, op.oldIdx);
        rawOldEnd = Math.max(rawOldEnd, op.oldIdx);
        rawNewStart = Math.min(rawNewStart, op.newIdx);
        rawNewEnd = Math.max(rawNewEnd, op.newIdx + 1);
        hunkNewLines.push(op.text);
      }
    }

    if (rawOldEnd < rawOldStart) rawOldEnd = rawOldStart;
    if (rawNewEnd < rawNewStart) rawNewEnd = rawNewStart;

    let firstOld = Infinity;
    let firstNew = Infinity;
    let oldCount = 0;
    let newCount = 0;

    for (const op of slice) {
      if (op.kind === 'equal') {
        firstOld = Math.min(firstOld, op.oldIdx + 1);
        firstNew = Math.min(firstNew, op.newIdx + 1);
        oldCount++;
        newCount++;
        lines.push({
          kind: 'context',
          oldLineNum: op.oldIdx + 1,
          newLineNum: op.newIdx + 1,
          text: op.text,
        });
      } else if (op.kind === 'remove') {
        firstOld = Math.min(firstOld, op.oldIdx + 1);
        oldCount++;
        removed++;
        totalRemoved++;
        lines.push({
          kind: 'removed',
          oldLineNum: op.oldIdx + 1,
          newLineNum: null,
          text: op.text,
        });
      } else {
        firstNew = Math.min(firstNew, op.newIdx + 1);
        newCount++;
        added++;
        totalAdded++;
        lines.push({
          kind: 'added',
          oldLineNum: null,
          newLineNum: op.newIdx + 1,
          text: op.text,
        });
      }
    }

    return {
      id: `hunk-${hIdx}-${rawOldStart}-${rawNewStart}`,
      index: hIdx,
      oldStart: Number.isFinite(firstOld) ? firstOld : rawOldStart + 1,
      oldCount,
      newStart: Number.isFinite(firstNew) ? firstNew : rawNewStart + 1,
      newCount,
      addedCount: added,
      removedCount: removed,
      lines,
      oldLines: hunkOldLines,
      newLines: hunkNewLines,
      rawOldStart,
      rawOldEnd,
      rawNewStart,
      rawNewEnd,
    };
  });

  return {
    hunks,
    totalAdded,
    totalRemoved,
    identical: false,
  };
}

/**
 * Reject a single hunk from `newContent`, restoring that hunk's lines back to `oldContent`
 * while preserving all other hunks untouched.
 */
export function rejectSingleHunk(
  oldContent: string,
  newContent: string,
  hunkId: string
): string {
  const diff = computeDiffHunks(oldContent, newContent);
  const target = diff.hunks.find((h) => h.id === hunkId);
  if (!target) return newContent;

  const newLines = newContent.split('\n');
  const next = [
    ...newLines.slice(0, target.rawNewStart),
    ...target.oldLines,
    ...newLines.slice(target.rawNewEnd),
  ];
  return next.join('\n');
}

/**
 * Accept a single hunk by advancing the baseline `oldContent` to match `newContent` for that hunk.
 * Returns the updated baseline so only remaining unreviewed hunks stay highlighted in Diff view.
 */
export function acceptSingleHunkIntoBaseline(
  oldContent: string,
  newContent: string,
  hunkId: string
): string {
  const diff = computeDiffHunks(oldContent, newContent);
  const target = diff.hunks.find((h) => h.id === hunkId);
  if (!target) return oldContent;

  const oldLines = oldContent.split('\n');
  const next = [
    ...oldLines.slice(0, target.rawOldStart),
    ...target.newLines,
    ...oldLines.slice(target.rawOldEnd),
  ];
  return next.join('\n');
}

/**
 * Turn Checkpoint snapshot enabling safe one-click Rewind of both chat messages & workspace files.
 */
export interface TurnCheckpoint {
  readonly id: string;
  readonly messageId: string;
  readonly promptPreview: string;
  readonly createdAt: string;
  readonly messageCountBefore: number;
  readonly filesSnapshot: readonly WorkspaceFile[];
  readonly editedPaths: readonly string[];
}

export function createTurnCheckpoint(params: {
  readonly messageId: string;
  readonly promptText: string;
  readonly messageCountBefore: number;
  readonly files: readonly WorkspaceFile[];
  readonly createdAt?: string;
}): TurnCheckpoint {
  return {
    id: `chk-${params.messageId}`,
    messageId: params.messageId,
    promptPreview: params.promptText.trim().slice(0, 64),
    createdAt:
      params.createdAt ??
      new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    messageCountBefore: params.messageCountBefore,
    filesSnapshot: params.files.map((f) => ({ ...f })),
    editedPaths: [],
  };
}

/**
 * Compute which file paths changed between a checkpoint snapshot and the current workspace.
 */
export function diffCheckpointEditedPaths(
  snapshot: readonly WorkspaceFile[],
  current: readonly WorkspaceFile[]
): string[] {
  const snapMap = new Map(snapshot.map((f) => [f.path, f.content]));
  const currMap = new Map(current.map((f) => [f.path, f.content]));
  const changed = new Set<string>();

  for (const [p, content] of currMap.entries()) {
    if (!snapMap.has(p) || snapMap.get(p) !== content) {
      changed.add(p);
    }
  }
  for (const p of snapMap.keys()) {
    if (!currMap.has(p)) {
      changed.add(p);
    }
  }
  return Array.from(changed).sort();
}
