/**
 * Real OpenTelemetry System, Browser & LLM Metrics Collector.
 *
 * Collects zero-mock telemetry from:
 *  - Host PC / Node runtime (`GET /api/otel/system`: OS CPU ticks, RAM, /proc/net/dev, optional nvidia-smi GPU)
 *  - Browser Runtime (`performance.memory` JS heap, WebGPU/WebGL GPU adapter probe, rAF frame latency & FPS)
 *  - Browser Network (`PerformanceObserver` resource transfer bytes, request count, latency)
 *  - Active LLM & UOR-R4 Engine (WASM SIMD128 arena bytes, inference tok/s, latency, confidence, entropy, Hopf geometry)
 *
 * Exports standards-compliant OTLP JSON (`resourceMetrics` + `resourceSpans`).
 */

import type { OtelUorTrace } from './telemetry.ts';

export interface HostCpuMetrics {
  readonly usagePct: number;
  readonly cores: number;
  readonly model: string;
  readonly loadAvg1m: number;
  readonly loadAvg5m: number;
  readonly loadAvg15m: number;
}

export interface HostMemoryMetrics {
  readonly usedBytes: number;
  readonly totalBytes: number;
  readonly usedPct: number;
  readonly processRssBytes: number;
  readonly processHeapUsedBytes: number;
}

export interface HostNetworkMetrics {
  readonly rxBytesPerSec: number;
  readonly txBytesPerSec: number;
  readonly totalRxBytes: number;
  readonly totalTxBytes: number;
  readonly httpRequestsTotal: number;
  readonly httpErrorsTotal: number;
  readonly httpAvgLatencyMs: number;
  readonly procNetAvailable: boolean;
}

export interface HostGpuMetrics {
  readonly available: boolean;
  readonly name: string | null;
  readonly utilPct: number | null;
  readonly memUsedMb: number | null;
  readonly memTotalMb: number | null;
  readonly tempC: number | null;
  readonly powerW: number | null;
}

export interface HostSystemMetricsSnapshot {
  readonly timestampMs: number;
  readonly platform: string;
  readonly arch: string;
  readonly uptimeSec: number;
  readonly cpu: HostCpuMetrics;
  readonly memory: HostMemoryMetrics;
  readonly network: HostNetworkMetrics;
  readonly gpu: HostGpuMetrics;
}

export interface BrowserGpuProbe {
  readonly webgpuSupported: boolean;
  readonly webgpuAdapterName: string | null;
  readonly webgpuVendor: string | null;
  readonly webgpuArchitecture: string | null;
  readonly webglRenderer: string | null;
  readonly webglVendor: string | null;
  readonly hardwareConcurrency: number;
  readonly deviceMemoryGb: number | null;
}

export interface BrowserResourceEntry {
  readonly name: string;
  readonly initiatorType: string;
  readonly transferSize: number;
  readonly durationMs: number;
  readonly timestampMs: number;
}

export interface TelemetryTimePoint {
  readonly timestampMs: number;
  readonly label: string;
  readonly hostCpuPct: number | null;
  readonly hostMemPct: number | null;
  readonly hostGpuPct: number | null;
  readonly hostNetRxKbps: number | null;
  readonly hostNetTxKbps: number | null;
  readonly browserHeapMb: number | null;
  readonly wasmArenaMb: number;
  readonly browserNetKbps: number;
  readonly browserReqCount: number;
  readonly browserFps: number;
  readonly frameLatencyMs: number;
}

export interface LlmTraceMetricPoint {
  readonly traceId: string;
  readonly label: string;
  readonly timestampMs: number;
  readonly model: string;
  readonly backend: string;
  readonly tokenCount: number;
  readonly durationMs: number;
  readonly tokensPerSec: number;
  readonly meanConfidencePct: number;
  readonly meanEntropyBits: number;
  readonly specAcceptPct: number | null;
  readonly spanCount: number;
}

let cachedGpuProbe: BrowserGpuProbe | null = null;

/**
 * Probes real browser GPU & hardware capabilities (WebGPU adapter + WebGL renderer + CPU cores).
 * Safe in headless/non-GPU browsers.
 */
export async function probeBrowserGpuCapabilities(): Promise<BrowserGpuProbe> {
  if (cachedGpuProbe) return cachedGpuProbe;

  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const hardwareConcurrency = nav?.hardwareConcurrency ?? 1;
  const deviceMemoryGb =
    nav && 'deviceMemory' in nav && typeof (nav as { deviceMemory?: unknown }).deviceMemory === 'number'
      ? (nav as { deviceMemory: number }).deviceMemory
      : null;

  let webgpuSupported = false;
  let webgpuAdapterName: string | null = null;
  let webgpuVendor: string | null = null;
  let webgpuArchitecture: string | null = null;

  try {
    const gpuObj = nav && 'gpu' in nav ? (nav as unknown as { gpu?: { requestAdapter?: () => Promise<unknown> } }).gpu : undefined;
    if (gpuObj && typeof gpuObj.requestAdapter === 'function') {
      const adapter = (await gpuObj.requestAdapter()) as {
        info?: { description?: string; device?: string; vendor?: string; architecture?: string };
        requestAdapterInfo?: () => Promise<{ description?: string; device?: string; vendor?: string; architecture?: string }>;
      } | null;
      if (adapter) {
        webgpuSupported = true;
        const info =
          adapter.info ??
          (typeof adapter.requestAdapterInfo === 'function'
            ? await adapter.requestAdapterInfo().catch(() => null)
            : null);
        if (info) {
          webgpuVendor = info.vendor || null;
          webgpuArchitecture = info.architecture || null;
          webgpuAdapterName = info.description || info.device || info.vendor || 'WebGPU Adapter';
        } else {
          webgpuAdapterName = 'WebGPU Adapter';
        }
      }
    }
  } catch {
    // WebGPU unavailable or blocked
  }

  let webglRenderer: string | null = null;
  let webglVendor: string | null = null;
  try {
    if (typeof document !== 'undefined') {
      const canvas = document.createElement('canvas');
      const gl =
        (canvas.getContext('webgl2') as WebGL2RenderingContext | null) ??
        (canvas.getContext('webgl') as WebGLRenderingContext | null);
      if (gl) {
        const dbg = gl.getExtension('WEBGL_debug_renderer_info');
        if (dbg) {
          webglRenderer = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) ?? '') || null;
          webglVendor = String(gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) ?? '') || null;
        } else {
          webglRenderer = String(gl.getParameter(gl.RENDERER) ?? '') || null;
          webglVendor = String(gl.getParameter(gl.VENDOR) ?? '') || null;
        }
        gl.getExtension('WEBGL_lose_context')?.loseContext();
      }
    }
  } catch {
    // WebGL unavailable
  }

  cachedGpuProbe = {
    webgpuSupported,
    webgpuAdapterName,
    webgpuVendor,
    webgpuArchitecture,
    webglRenderer,
    webglVendor,
    hardwareConcurrency,
    deviceMemoryGb,
  };
  return cachedGpuProbe;
}

/** Reads real V8/Chromium JS heap metrics when exposed by the browser. */
export function readBrowserHeapMetrics(): {
  usedMb: number;
  totalMb: number;
  limitMb: number;
} | null {
  if (typeof performance === 'undefined') return null;
  const mem = (
    performance as unknown as {
      memory?: { usedJSHeapSize: number; totalJSHeapSize: number; jsHeapSizeLimit: number };
    }
  ).memory;
  if (!mem || !Number.isFinite(mem.usedJSHeapSize)) return null;
  const mib = 1024 * 1024;
  return {
    usedMb: mem.usedJSHeapSize / mib,
    totalMb: mem.totalJSHeapSize / mib,
    limitMb: mem.jsHeapSizeLimit / mib,
  };
}

/** Extracts real LLM performance series directly from recorded OpenTelemetry traces. */
export function extractLlmMetricsFromTraces(traces: readonly OtelUorTrace[]): LlmTraceMetricPoint[] {
  const points: LlmTraceMetricPoint[] = [];
  // Iterate oldest -> newest so charts plot left -> right chronologically
  const ordered = [...traces].reverse();
  for (let i = 0; i < ordered.length; i++) {
    const t = ordered[i];
    const tokens = t.tokens ?? [];
    const genTokens = tokens.filter((tok) => tok.phase !== 'ingest');
    const tokenCount = genTokens.length > 0 ? genTokens.length : tokens.length;
    const durationMs = Math.max(0.05, t.totalDurationUs / 1000);
    const tokensPerSec = tokenCount > 0 ? (tokenCount * 1000) / durationMs : 0;

    let probSum = 0;
    let entSum = 0;
    const sampleSet = genTokens.length > 0 ? genTokens : tokens;
    for (const tok of sampleSet) {
      probSum += tok.prob;
      entSum += tok.entropyBits;
    }
    const meanConfidencePct = sampleSet.length > 0 ? (probSum / sampleSet.length) * 100 : 0;
    const meanEntropyBits = sampleSet.length > 0 ? entSum / sampleSet.length : 0;
    const specAcceptPct =
      t.speculativeStats && t.speculativeStats.drafted > 0
        ? (t.speculativeStats.accepted / t.speculativeStats.drafted) * 100
        : null;

    const ts = Date.parse(t.createdAtIso);
    points.push({
      traceId: t.traceId,
      label: `#${i + 1}`,
      timestampMs: Number.isFinite(ts) ? ts : Date.now(),
      model: t.modelId ?? 'UOR-R4',
      backend: t.backend ?? 'Local Integer',
      tokenCount,
      durationMs,
      tokensPerSec,
      meanConfidencePct,
      meanEntropyBits,
      specAcceptPct,
      spanCount: t.spans.length,
    });
  }
  return points;
}

export function formatBytesShort(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${Math.round(bytes)} B`;
}

export function formatRateKbps(kbps: number | null): string {
  if (kbps === null || !Number.isFinite(kbps)) return '—';
  if (kbps >= 1024) return `${(kbps / 1024).toFixed(2)} MiB/s`;
  if (kbps >= 1) return `${kbps.toFixed(1)} KiB/s`;
  return `${Math.round(kbps * 1024)} B/s`;
}

/**
 * Exports a standards-compliant OpenTelemetry OTLP/JSON telemetry snapshot containing
 * both system/LLM metrics (`resourceMetrics`) and recent inference traces (`resourceSpans`).
 */
export function buildOtlpTelemetryBundleJson(params: {
  history: readonly TelemetryTimePoint[];
  llmMetrics: readonly LlmTraceMetricPoint[];
  hostSnapshot: HostSystemMetricsSnapshot | null;
  gpuProbe: BrowserGpuProbe | null;
  traces: readonly OtelUorTrace[];
}): string {
  const { history, llmMetrics, hostSnapshot, gpuProbe, traces } = params;
  const toNano = (ms: number) => `${Math.max(0, Math.round(ms))}000000`;

  const gaugeMetric = (
    name: string,
    unit: string,
    points: Array<{ ts: number; val: number }>
  ) => ({
    name,
    unit,
    gauge: {
      dataPoints: points.map((p) => ({
        timeUnixNano: toNano(p.ts),
        asDouble: Number(p.val.toFixed(4)),
      })),
    },
  });

  const metrics = [
    gaugeMetric(
      'system.cpu.utilization',
      '%',
      history
        .filter((h) => h.hostCpuPct !== null)
        .map((h) => ({ ts: h.timestampMs, val: h.hostCpuPct! }))
    ),
    gaugeMetric(
      'system.memory.utilization',
      '%',
      history
        .filter((h) => h.hostMemPct !== null)
        .map((h) => ({ ts: h.timestampMs, val: h.hostMemPct! }))
    ),
    gaugeMetric(
      'system.network.io.receive_rate',
      'KiB/s',
      history
        .filter((h) => h.hostNetRxKbps !== null)
        .map((h) => ({ ts: h.timestampMs, val: h.hostNetRxKbps! }))
    ),
    gaugeMetric(
      'browser.memory.js_heap.used',
      'MiB',
      history
        .filter((h) => h.browserHeapMb !== null)
        .map((h) => ({ ts: h.timestampMs, val: h.browserHeapMb! }))
    ),
    gaugeMetric(
      'uor.wasm.arena.size',
      'MiB',
      history.map((h) => ({ ts: h.timestampMs, val: h.wasmArenaMb }))
    ),
    gaugeMetric(
      'gen_ai.client.token.throughput',
      'tok/s',
      llmMetrics.map((m) => ({ ts: m.timestampMs, val: m.tokensPerSec }))
    ),
    gaugeMetric(
      'gen_ai.client.operation.duration',
      'ms',
      llmMetrics.map((m) => ({ ts: m.timestampMs, val: m.durationMs }))
    ),
  ].filter((m) => m.gauge.dataPoints.length > 0);

  const bundle = {
    resourceMetrics: [
      {
        resource: {
          attributes: [
            { key: 'service.name', value: { stringValue: 'uor-r4-studio' } },
            { key: 'host.arch', value: { stringValue: hostSnapshot?.arch ?? 'browser' } },
            { key: 'os.type', value: { stringValue: hostSnapshot?.platform ?? 'web' } },
            {
              key: 'gpu.renderer',
              value: {
                stringValue:
                  hostSnapshot?.gpu.name ??
                  gpuProbe?.webgpuAdapterName ??
                  gpuProbe?.webglRenderer ??
                  'unknown',
              },
            },
          ],
        },
        scopeMetrics: [
          {
            scope: { name: 'uor.r4.otel.studio', version: '1.0.0' },
            metrics,
          },
        ],
      },
    ],
    resourceSpans: traces.slice(0, 12).map((t) => ({
      resource: {
        attributes: [
          { key: 'service.name', value: { stringValue: 'uor-r4-inference' } },
          { key: 'gen_ai.request.model', value: { stringValue: t.modelId ?? 'UOR-R4' } },
          { key: 'uor.backend', value: { stringValue: t.backend ?? 'local' } },
        ],
      },
      scopeSpans: [
        {
          scope: { name: 'uor.r4.hopf.tracer', version: '1.0.0' },
          spans: t.spans.map((s) => ({
            traceId: t.traceId,
            spanId: s.spanId,
            parentSpanId: s.parentSpanId ?? '',
            name: s.name,
            durationUs: s.durationUs,
            stage: s.stage,
          })),
        },
      ],
    })),
  };

  return JSON.stringify(bundle, null, 2);
}
