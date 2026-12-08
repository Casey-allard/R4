/**
 * Sovereign Browser-Local Model Weight & Manifold Checkpoint Store (IndexedDB)
 *
 * Keeps the user's UOR-R4 integer model weights, corpus shards, Clifford Object Store,
 * and workspace files 100% sovereign inside the user's own browser space — works
 * completely offline with zero external cloud dependency, and supports one-click
 * export/import of `.uor-r4.json` portable integer checkpoints (like local Ollama weights).
 */

export interface SovereignCheckpointPayload {
  readonly schema: 'uor-r4-sovereign-checkpoint-v1';
  readonly savedAt: string;
  readonly distilledTokens: number;
  readonly trainingSteps: number;
  readonly bpbEstimate: number;
  readonly wUpInt8: number[];
  readonly wDownInt8: number[];
  readonly shadowUpQ15: number[];
  readonly shadowDownQ15: number[];
  readonly cliffordBindings: {
    entity: string;
    attribute: string;
    value: string;
    source: string;
  }[];
  readonly corpusShards: {
    id: string;
    title: string;
    source: 'workspace' | 'conversation' | 'github' | 'web' | 'user-corpus';
    text: string;
    addedAt: string;
  }[];
}

const DB_NAME = 'uor-r4-sovereign-browser-db';
const DB_VERSION = 1;
const STORE_NAME = 'checkpoints';
const CHECKPOINT_KEY = 'active-sovereign-model';

function hasIndexedDb(): boolean {
  return typeof indexedDB !== 'undefined';
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
  });
}

export async function saveSovereignCheckpoint(
  payload: SovereignCheckpointPayload
): Promise<{ ok: boolean; bytes: number; storage: 'indexeddb' | 'memory' }> {
  const serialized = JSON.stringify(payload);
  const bytes = serialized.length;

  if (!hasIndexedDb()) {
    return { ok: true, bytes, storage: 'memory' };
  }

  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(payload, CHECKPOINT_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('IndexedDB write failed'));
    });
    db.close();
    return { ok: true, bytes, storage: 'indexeddb' };
  } catch {
    return { ok: false, bytes, storage: 'memory' };
  }
}

export async function loadSovereignCheckpoint(): Promise<SovereignCheckpointPayload | null> {
  if (!hasIndexedDb()) return null;
  try {
    const db = await openDb();
    const result = await new Promise<SovereignCheckpointPayload | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(CHECKPOINT_KEY);
      req.onsuccess = () => resolve((req.result as SovereignCheckpointPayload | undefined) ?? null);
      req.onerror = () => reject(req.error ?? new Error('IndexedDB read failed'));
    });
    db.close();
    return result && result.schema === 'uor-r4-sovereign-checkpoint-v1' ? result : null;
  } catch {
    return null;
  }
}

export async function clearSovereignCheckpoint(): Promise<void> {
  if (!hasIndexedDb()) return;
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(CHECKPOINT_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch {
    // Ignore storage clear errors
  }
}
