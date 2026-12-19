import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowUpRight,
  Check,
  Copy,
  Cpu,
  Download,
  Gauge,
  HardDrive,
  Network,
  Pause,
  Play,
  RotateCcw,
  Upload,
} from 'lucide-react';
import type { LiveManifoldSnapshot } from '../engine/d11Runtime';
import type { NativeUorlLoadedSession } from '../engine/nativeUorlChat';
import { isStaticDeployment, probeResponseLooksStatic } from '../engine/runtimeEnv';
import type { OtelUorTrace } from '../engine/telemetry';
import {
  type OpfsRuntimeTelemetrySnapshot,
  type OpfsStorageStats,
  type OpfsStoredPackage,
  getLatestOpfsRuntimeTelemetry,
  getOpfsStorageStats,
  isOpfsSupported,
  listOpfsPackages,
  subscribeOpfsRuntimeTelemetry,
} from '../engine/uorOpfsStore';
import {
  buildOtlpTelemetryBundleJson,
  extractLlmMetricsFromTraces,
  formatBytesShort,
  formatRateKbps,
  probeBrowserGpuCapabilities,
  readBrowserHeapMetrics,
  type BrowserGpuProbe,
  type BrowserResourceEntry,
  type HostSystemMetricsSnapshot,
  type LlmTraceMetricPoint,
  type TelemetryTimePoint,
} from '../engine/otelMetricsCollector';

interface OtelObservabilityViewProps {
  traces: readonly OtelUorTrace[];
  apiTraces?: readonly {
    id: string;
    source: 'api' | 'studio';
    model: string;
    trace: OtelUorTrace;
  }[];
  activeNativeUorl: NativeUorlLoadedSession | null;
  activeModelLabel: string;
  manifold: LiveManifoldSnapshot;
  preserve4DFiber: boolean;
  gpuInferencePriority: boolean;
  onToggleGpuInferencePriority: () => void;
  onInspectTrace: (traceId: string) => void;
  onOpenTraces?: () => void;
  onOpenScoreboard?: () => void;
  onTriggerLoadUorLut: () => void;
}

interface ChartSeries {
  readonly id: string;
  readonly label: string;
  readonly color: string;
  readonly unit: string;
  readonly values: readonly (number | null)[];
  readonly formatValue?: (v: number) => string;
}

interface TimeSeriesChartProps {
  title: string;
  subtitle: string;
  labels: readonly string[];
  series: readonly ChartSeries[];
  emptyMessage?: string;
  onPointClick?: (index: number) => void;
  yMaxHint?: number;
  headerAction?: React.ReactNode;
  normalizeSeries?: boolean;
}

function TimeSeriesChart({
  title,
  subtitle,
  labels,
  series,
  emptyMessage = 'Collecting live samples…',
  onPointClick,
  yMaxHint,
  headerAction,
  normalizeSeries = false,
}: TimeSeriesChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const visibleSeries = series.filter((s) => s.values.some((v) => v !== null && Number.isFinite(v)));
  const count = labels.length;

  const seriesMaxById = useMemo(() => {
    const map = new Map<string, number>();
    for (const s of visibleSeries) {
      let peak = 0;
      for (const v of s.values) {
        if (v !== null && Number.isFinite(v) && v > peak) peak = v;
      }
      map.set(s.id, peak > 0 ? peak : 1);
    }
    return map;
  }, [visibleSeries]);

  const { maxVal, yTicks } = useMemo(() => {
    if (normalizeSeries) {
      return { maxVal: 100, yTicks: [100, 50, 0] };
    }
    let max = yMaxHint ?? 0;
    for (const s of visibleSeries) {
      for (const v of s.values) {
        if (v !== null && Number.isFinite(v) && v > max) max = v;
      }
    }
    if (max <= 0) max = 10;
    // Nice clean upper bound
    const mag = Math.pow(10, Math.floor(Math.log10(max)));
    const niceMax = Math.ceil(max / (mag * 0.5)) * (mag * 0.5);
    return {
      maxVal: niceMax,
      yTicks: [niceMax, niceMax * 0.5, 0],
    };
  }, [normalizeSeries, visibleSeries, yMaxHint]);

  const W = 460;
  const H = 148;
  const padL = 38;
  const padR = 10;
  const padT = 10;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xFor = (i: number) =>
    count <= 1 ? padL + plotW / 2 : padL + (i / (count - 1)) * plotW;
  const plotValueFor = (s: ChartSeries, raw: number) => {
    if (!normalizeSeries) return raw;
    const peak = seriesMaxById.get(s.id) ?? 1;
    return (raw / peak) * 100;
  };
  const yFor = (v: number) =>
    padT + plotH - Math.max(0, Math.min(1, v / maxVal)) * plotH;

  const activeIdx = hoverIdx !== null && hoverIdx < count ? hoverIdx : count > 0 ? count - 1 : null;

  return (
    <div className="studio-glass-card flex flex-col rounded-2xl p-4">
      <div className="flex flex-wrap items-start justify-between gap-2 mb-2.5">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="text-[12px] font-medium leading-snug text-[var(--studio-text-primary)]">{title}</span>
            {headerAction}
          </div>
          <div className="text-[10.5px] leading-snug text-[var(--studio-text-muted)]">{subtitle}</div>
        </div>
        <div className="flex items-center gap-3 flex-wrap justify-end shrink-0">
          {visibleSeries.map((s) => {
            const latest =
              activeIdx !== null ? s.values[activeIdx] : null;
            const formatted =
              latest !== null && latest !== undefined
                ? s.formatValue
                  ? s.formatValue(latest)
                  : `${latest.toFixed(1)}${s.unit}`
                : '—';
            return (
              <div key={s.id} className="flex items-center gap-1.5 text-[10.5px] font-mono tabular-nums">
                <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: s.color }} />
                <span className="text-[var(--studio-text-muted)]">{s.label}</span>
                <span className="text-[var(--studio-text-primary)] font-medium">{formatted}</span>
              </div>
            );
          })}
        </div>
      </div>

      {count === 0 || visibleSeries.length === 0 ? (
        <div className="h-[148px] flex items-center justify-center text-[11px] text-[var(--studio-text-muted)] border border-dashed border-[var(--studio-border)] rounded-xl">
          {emptyMessage}
        </div>
      ) : (
        <div className="relative">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full h-[148px] select-none overflow-visible"
            onMouseLeave={() => setHoverIdx(null)}
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const relX = ((e.clientX - rect.left) / rect.width) * W;
              const clamped = Math.max(padL, Math.min(W - padR, relX));
              const idx =
                count <= 1 ? 0 : Math.round(((clamped - padL) / plotW) * (count - 1));
              setHoverIdx(Math.max(0, Math.min(count - 1, idx)));
            }}
            onClick={() => {
              if (onPointClick && hoverIdx !== null && hoverIdx < count) {
                onPointClick(hoverIdx);
              }
            }}
          >
            {/* Horizontal hairline gridlines */}
            {yTicks.map((tick, idx) => {
              const y = yFor(tick);
              return (
                <g key={idx}>
                  <line
                    x1={padL}
                    x2={W - padR}
                    y1={y}
                    y2={y}
                    stroke="var(--studio-border-hairline)"
                    strokeWidth="1"
                  />
                  <text
                    x={padL - 6}
                    y={y + 3}
                    textAnchor="end"
                    className="fill-[var(--studio-text-subtle)] font-mono text-[9px]"
                  >
                    {normalizeSeries
                      ? `${Math.round(tick)}%`
                      : tick >= 100
                        ? Math.round(tick)
                        : tick % 1 === 0
                          ? tick
                          : tick.toFixed(1)}
                  </text>
                </g>
              );
            })}

            {/* X-axis edge labels */}
            {count > 0 && (
              <>
                <text
                  x={padL}
                  y={H - 5}
                  textAnchor="start"
                  className="fill-[var(--studio-text-subtle)] font-mono text-[9px]"
                >
                  {labels[0]}
                </text>
                {count > 2 && (
                  <text
                    x={padL + plotW / 2}
                    y={H - 5}
                    textAnchor="middle"
                    className="fill-[var(--studio-text-subtle)] font-mono text-[9px]"
                  >
                    {labels[Math.floor(count / 2)]}
                  </text>
                )}
                {count > 1 && (
                  <text
                    x={W - padR}
                    y={H - 5}
                    textAnchor="end"
                    className="fill-[var(--studio-text-subtle)] font-mono text-[9px]"
                  >
                    {labels[count - 1]}
                  </text>
                )}
              </>
            )}

            {/* Series paths */}
            {visibleSeries.map((s) => {
              const pts: Array<{ x: number; y: number }> = [];
              for (let i = 0; i < count; i++) {
                const v = s.values[i];
                if (v !== null && Number.isFinite(v)) {
                  pts.push({ x: xFor(i), y: yFor(plotValueFor(s, v)) });
                }
              }
              if (pts.length === 0) return null;
              const linePath = pts
                .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`)
                .join(' ');
              const areaPath =
                pts.length > 1
                  ? `${linePath} L${pts[pts.length - 1].x.toFixed(1)},${(padT + plotH).toFixed(1)} L${pts[0].x.toFixed(1)},${(padT + plotH).toFixed(1)} Z`
                  : '';

              return (
                <g key={s.id}>
                  {areaPath && (
                    <path d={areaPath} fill={s.color} fillOpacity="0.08" />
                  )}
                  <path
                    d={linePath}
                    fill="none"
                    stroke={s.color}
                    strokeWidth="1.65"
                    strokeLinejoin="round"
                    strokeLinecap="round"
                  />
                  {pts.length === 1 && (
                    <circle cx={pts[0].x} cy={pts[0].y} r="3" fill={s.color} />
                  )}
                </g>
              );
            })}

            {/* Hover crosshair */}
            {hoverIdx !== null && hoverIdx < count && (
              <g>
                <line
                  x1={xFor(hoverIdx)}
                  x2={xFor(hoverIdx)}
                  y1={padT}
                  y2={padT + plotH}
                  stroke="var(--studio-border)"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
                {visibleSeries.map((s) => {
                  const v = s.values[hoverIdx];
                  if (v === null || !Number.isFinite(v)) return null;
                  return (
                    <circle
                      key={s.id}
                      cx={xFor(hoverIdx)}
                      cy={yFor(plotValueFor(s, v))}
                      r="3.2"
                      fill="var(--studio-bg-surface)"
                      stroke={s.color}
                      strokeWidth="1.8"
                    />
                  );
                })}
              </g>
            )}
          </svg>
          {onPointClick && hoverIdx !== null && (
            <div className="studio-glass-modal absolute right-2 top-1 text-[9.5px] font-mono text-[var(--studio-text-muted)] px-1.5 py-0.5 rounded pointer-events-none">
              Click to inspect trace
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function formatUptime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return '—';
  const d = Math.floor(seconds / 86400);
  const h = Math.floor((seconds % 86400) / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  if (d > 0) return `${d}d ${h}h`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}

function shortResourceName(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl, window.location.origin);
    const pathname = parsed.pathname || '/';
    return pathname.length > 36 ? `…${pathname.slice(-34)}` : pathname;
  } catch {
    return rawUrl.slice(-36);
  }
}

export function OtelObservabilityView({
  traces,
  apiTraces = [],
  activeNativeUorl,
  activeModelLabel,
  manifold,
  preserve4DFiber,
  gpuInferencePriority,
  onToggleGpuInferencePriority,
  onInspectTrace,
  onOpenTraces,
  onTriggerLoadUorLut,
}: OtelObservabilityViewProps) {
  const [samplingPaused, setSamplingPaused] = useState(false);
  const [hostSnapshot, setHostSnapshot] = useState<HostSystemMetricsSnapshot | null>(null);
  const [hostReachable, setHostReachable] = useState<boolean>(true);
  const [gpuProbe, setGpuProbe] = useState<BrowserGpuProbe | null>(null);
  const [history, setHistory] = useState<TelemetryTimePoint[]>([]);
  const [recentResources, setRecentResources] = useState<BrowserResourceEntry[]>([]);
  const [copiedOtlp, setCopiedOtlp] = useState(false);
  const [chartFocus, setChartFocus] = useState<'inference' | 'system'>('inference');
  const [llmNormalized, setLlmNormalized] = useState(false);
  const [opfsTelemetry, setOpfsTelemetry] = useState<OpfsRuntimeTelemetrySnapshot>(() =>
    getLatestOpfsRuntimeTelemetry()
  );
  const [opfsStorageStats, setOpfsStorageStats] = useState<OpfsStorageStats | null>(null);
  const [opfsPackages, setOpfsPackages] = useState<OpfsStoredPackage[]>([]);

  useEffect(() => {
    return subscribeOpfsRuntimeTelemetry((snap) => {
      setOpfsTelemetry(snap);
    });
  }, []);

  useEffect(() => {
    let active = true;
    const refresh = async () => {
      try {
        if (!isOpfsSupported()) return;
        const [stats, pkgs] = await Promise.all([getOpfsStorageStats(), listOpfsPackages()]);
        if (active) {
          setOpfsStorageStats(stats);
          setOpfsPackages(pkgs);
        }
      } catch {
        // Non-fatal in restricted browser contexts
      }
    };
    void refresh();
    return () => {
      active = false;
    };
  }, [opfsTelemetry.updatedAtIso]);

  // Real browser rAF FPS & frame-time measurement
  const frameStatsRef = useRef({ frames: 0, lastReset: performance.now(), fps: 60, frameMs: 16.7 });
  // Real browser network transfer bytes between samples
  const browserNetAccumRef = useRef({ bytes: 0, requests: 0, lastReset: performance.now() });

  // Measure active WASM SIMD128 arena size (bytes -> MiB)
  const wasmArenaBytes = useMemo(() => {
    const fullBytes = activeNativeUorl?.v2Model?.fullWasmEngine?.memory.buffer.byteLength ?? 0;
    if (fullBytes > 0) return fullBytes;
    if (activeNativeUorl?.v9Runner) return activeNativeUorl.fileBytes;
    return 0;
  }, [activeNativeUorl]);
  const wasmArenaMb = wasmArenaBytes / (1024 * 1024);

  // Probe real browser WebGPU / WebGL capabilities once
  useEffect(() => {
    let active = true;
    void probeBrowserGpuCapabilities().then((probe) => {
      if (active) setGpuProbe(probe);
    });
    return () => {
      active = false;
    };
  }, []);

  // Measure real rAF frame rate & frame latency
  useEffect(() => {
    if (samplingPaused) return;
    let rafId = 0;
    let lastTs = performance.now();
    const tick = (now: number) => {
      const dt = now - lastTs;
      lastTs = now;
      if (dt > 0 && dt < 500) {
        frameStatsRef.current.frameMs = frameStatsRef.current.frameMs * 0.85 + dt * 0.15;
      }
      frameStatsRef.current.frames += 1;
      const elapsed = now - frameStatsRef.current.lastReset;
      if (elapsed >= 900) {
        frameStatsRef.current.fps = (frameStatsRef.current.frames * 1000) / elapsed;
        frameStatsRef.current.frames = 0;
        frameStatsRef.current.lastReset = now;
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [samplingPaused]);

  // Observe real browser network resource traffic via PerformanceObserver
  useEffect(() => {
    if (typeof PerformanceObserver === 'undefined') return;
    const captureEntries = (entries: PerformanceEntryList) => {
      const next: BrowserResourceEntry[] = [];
      for (const e of entries) {
        const res = e as PerformanceResourceTiming;
        if (res.name.includes('/api/otel/system')) continue;
        const size = res.transferSize || res.encodedBodySize || 0;
        browserNetAccumRef.current.bytes += size;
        browserNetAccumRef.current.requests += 1;
        next.push({
          name: shortResourceName(res.name),
          initiatorType: res.initiatorType || 'fetch',
          transferSize: size,
          durationMs: Number(res.duration.toFixed(1)),
          timestampMs: Date.now(),
        });
      }
      if (next.length > 0) {
        setRecentResources((prev) => [...next.reverse(), ...prev].slice(0, 18));
      }
    };

    try {
      // Seed with recent existing entries
      const existing = performance.getEntriesByType('resource').slice(-12);
      captureEntries(existing);

      const obs = new PerformanceObserver((list) => {
        captureEntries(list.getEntries());
      });
      obs.observe({ type: 'resource', buffered: false });
      return () => obs.disconnect();
    } catch {
      return undefined;
    }
  }, []);

  const [serverApiTraces, setServerApiTraces] = useState<
    Array<{ source: 'api' | 'studio'; model: string; trace: OtelUorTrace }>
  >([]);

  // Fetch server-recorded API traces so Telemetry ties into external OpenAI-compatible traffic too
  useEffect(() => {
    if (isStaticDeployment()) return;
    let active = true;
    const loadServerTraces = async () => {
      if (isStaticDeployment()) return;
      try {
        const resp = await fetch('/api/v1/traces?limit=40', {
          headers: { 'X-Requested-With': 'uor-r4-studio' },
          cache: 'no-store',
        });
        if (probeResponseLooksStatic(resp) || !resp.ok || !active) return;
        const json = (await resp.json()) as {
          data?: Array<OtelUorTrace & { source?: 'api' | 'studio'; model?: string }>;
        };
        if (active && Array.isArray(json.data)) {
          setServerApiTraces(
            json.data.map((entry) => ({
              source: entry.source === 'api' ? 'api' : 'studio',
              model: entry.model ?? entry.modelId ?? 'UOR-R4',
              trace: entry,
            }))
          );
        }
      } catch {
        // Non-blocking
      }
    };
    void loadServerTraces();
    const t = window.setInterval(() => {
      if (!samplingPaused) void loadServerTraces();
    }, 6000);
    return () => {
      active = false;
      window.clearInterval(t);
    };
  }, [samplingPaused]);

  // Poll real host system telemetry (`/api/otel/system`) + sample browser telemetry every 1.5s
  useEffect(() => {
    if (samplingPaused) return;
    let cancelled = false;

    const sampleOnce = async () => {
      let host: HostSystemMetricsSnapshot | null = null;
      if (!isStaticDeployment()) {
        try {
          const resp = await fetch('/api/otel/system', {
            headers: { 'X-Requested-With': 'uor-r4-studio' },
            cache: 'no-store',
          });
          if (!probeResponseLooksStatic(resp) && resp.ok) {
            host = (await resp.json()) as HostSystemMetricsSnapshot;
            if (!cancelled) {
              setHostSnapshot(host);
              setHostReachable(true);
            }
          } else if (!cancelled) {
            setHostReachable(false);
          }
        } catch {
          if (!cancelled) setHostReachable(false);
        }
      } else if (!cancelled) {
        setHostReachable(false);
      }

      if (cancelled) return;

      const now = Date.now();
      const dtSec = Math.max(0.2, (performance.now() - browserNetAccumRef.current.lastReset) / 1000);
      const browserNetKbps = browserNetAccumRef.current.bytes / 1024 / dtSec;
      const browserReqCount = browserNetAccumRef.current.requests;
      browserNetAccumRef.current = { bytes: 0, requests: 0, lastReset: performance.now() };

      const heap = readBrowserHeapMetrics();
      const timeStr = new Date(now).toLocaleTimeString([], {
        hour12: false,
        minute: '2-digit',
        second: '2-digit',
      });

      const point: TelemetryTimePoint = {
        timestampMs: now,
        label: timeStr,
        hostCpuPct: host ? host.cpu.usagePct : null,
        hostMemPct: host ? host.memory.usedPct : null,
        hostGpuPct: host && host.gpu.available ? host.gpu.utilPct : null,
        hostNetRxKbps: host && host.network.procNetAvailable ? host.network.rxBytesPerSec / 1024 : null,
        hostNetTxKbps: host && host.network.procNetAvailable ? host.network.txBytesPerSec / 1024 : null,
        browserHeapMb: heap ? Number(heap.usedMb.toFixed(1)) : null,
        wasmArenaMb: Number(wasmArenaMb.toFixed(2)),
        browserNetKbps: Number(browserNetKbps.toFixed(2)),
        browserReqCount,
        browserFps: Math.round(frameStatsRef.current.fps),
        frameLatencyMs: Number(frameStatsRef.current.frameMs.toFixed(1)),
      };

      setHistory((prev) => [...prev.slice(-59), point]);
    };

    void sampleOnce();
    const timer = window.setInterval(() => {
      void sampleOnce();
    }, 1500);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [samplingPaused, wasmArenaMb]);

  // Unified trace list (Studio + API, deduplicated by traceId)
  const unifiedTraces = useMemo(() => {
    const map = new Map<
      string,
      { source: 'studio' | 'api'; model: string; trace: OtelUorTrace }
    >();
    for (const t of traces) {
      map.set(t.traceId, {
        source: 'studio',
        model: t.modelId ?? activeModelLabel,
        trace: t,
      });
    }
    for (const a of [...apiTraces, ...serverApiTraces]) {
      if (!map.has(a.trace.traceId)) {
        map.set(a.trace.traceId, {
          source: a.source,
          model: a.model,
          trace: a.trace,
        });
      }
    }
    return Array.from(map.values()).sort(
      (a, b) => Date.parse(b.trace.createdAtIso) - Date.parse(a.trace.createdAtIso)
    );
  }, [traces, apiTraces, serverApiTraces, activeModelLabel]);

  const llmMetrics: LlmTraceMetricPoint[] = useMemo(
    () => extractLlmMetricsFromTraces(unifiedTraces.map((u) => u.trace)),
    [unifiedTraces]
  );

  const latestPoint = history.length > 0 ? history[history.length - 1] : null;
  const latestLlm = llmMetrics.length > 0 ? llmMetrics[llmMetrics.length - 1] : null;
  const avgLlmTokSec = useMemo(() => {
    if (llmMetrics.length === 0) return null;
    const sum = llmMetrics.reduce((acc, m) => acc + m.tokensPerSec, 0);
    return sum / llmMetrics.length;
  }, [llmMetrics]);

  // Compute S^3 quaternion norm |q| for authenticity readout
  const s3Norm = useMemo(() => {
    const [w, x, y, z] = manifold.s3;
    return Math.hypot(w, x, y, z);
  }, [manifold.s3]);

  const activeCellCount = manifold.admittedCells.length;

  // Determine exact engine authenticity summary
  const engineVerification = useMemo(() => {
    if (activeNativeUorl) {
      const hdr = activeNativeUorl.v2Model?.header;
      const isV10 = activeNativeUorl.version === 10;
      const hasFullWasm = Boolean(activeNativeUorl.v2Model?.fullWasmEngine);
      const isV9Wasm = Boolean(activeNativeUorl.v9Runner);
      const backendTag = hasFullWasm
        ? isV10
          ? 'Full WASM SIMD128 · E8 2.75 bpw'
          : 'Full WASM SIMD128 · Ternary'
        : isV9Wasm
          ? 'WASM SIMD128 · v9'
          : 'Bit-Exact Integer CPU';
      const v2Model = activeNativeUorl.v2Model;
      return {
        isTrainedWeights: true,
        label: activeNativeUorl.filename,
        format: `UORL v${activeNativeUorl.version}`,
        backend: backendTag,
        arch: activeNativeUorl.archSummary,
        parityHex: hdr?.parityChecksumHex ?? null,
        trainSteps: hdr?.trainSteps ?? null,
        valBpb: hdr && hdr.valBpb > 0 ? hdr.valBpb : null,
        p4Vocab: hdr?.vocabSize ?? null,
        csrTopK: v2Model?.csrReadout?.topKCells ?? null,
        mtpHeads: v2Model?.mtp?.numHeads ?? null,
      };
    }
    return {
      isTrainedWeights: false,
      label: activeModelLabel,
      format: 'Built-in 4D Hopf Local',
      backend: 'Deterministic Integer Runtime (no .uor-lut loaded)',
      arch: 'S³ → S² × S¹ · Cl+(0,6) · 256-cell CSR',
      parityHex: null,
      trainSteps: null,
      valBpb: null,
      p4Vocab: null,
      csrTopK: null,
      mtpHeads: null,
    };
  }, [activeNativeUorl, activeModelLabel]);

  const handleExportOtlp = () => {
    const json = buildOtlpTelemetryBundleJson({
      history,
      llmMetrics,
      hostSnapshot,
      gpuProbe,
      traces: unifiedTraces.map((u) => u.trace),
    });
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `uor-r4-otel-telemetry-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopyOtlp = () => {
    const json = buildOtlpTelemetryBundleJson({
      history,
      llmMetrics,
      hostSnapshot,
      gpuProbe,
      traces: unifiedTraces.map((u) => u.trace),
    });
    void navigator.clipboard
      ?.writeText(json)
      .then(() => {
        setCopiedOtlp(true);
        window.setTimeout(() => setCopiedOtlp(false), 1800);
      })
      .catch(() => {});
  };

  const timeLabels = useMemo(() => history.map((h) => h.label), [history]);
  const llmLabels = useMemo(() => llmMetrics.map((m) => m.label), [llmMetrics]);

  return (
    <div className="flex-1 min-h-0 flex flex-col bg-[var(--studio-bg-stage)] text-[var(--studio-text-primary)] backdrop-blur-xl overflow-y-auto">
      <div className="w-full max-w-[1440px] mx-auto px-5 py-6 md:px-8 space-y-4">
        {/* Header Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-[var(--studio-border-hairline)]">
          <div className="flex items-center gap-2.5 min-w-0">
            <Activity className="w-4 h-4 text-[var(--studio-accent-ink)] shrink-0" />
            <div className="min-w-0">
              <h1 className="text-base font-semibold tracking-tight text-[var(--studio-text-primary)] leading-tight">
                OpenTelemetry
              </h1>
              <div className="flex items-center gap-2 text-[11px] text-[var(--studio-text-muted)] mt-0.5 flex-wrap">
                <span className="inline-flex items-center gap-1.5 font-mono tabular-nums">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      samplingPaused
                        ? 'bg-[var(--studio-text-subtle)]'
                        : hostReachable
                          ? 'bg-emerald-400'
                          : 'bg-amber-400'
                    }`}
                  />
                  {samplingPaused
                    ? 'Paused'
                    : hostReachable
                      ? 'Live 1.5s · Host + Browser'
                      : 'Live 1.5s · Browser'}
                </span>
                <span className="text-[var(--studio-text-subtle)]">·</span>
                <span className="font-mono tabular-nums">
                  {history.length === 1 ? '1 sample' : `${history.length} samples`} ·{' '}
                  {unifiedTraces.length === 1 ? '1 trace' : `${unifiedTraces.length} traces`}
                </span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-1 flex-wrap">
            <button
              type="button"
              onClick={() => setSamplingPaused((p) => !p)}
              className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[var(--studio-text-secondary)] transition-all hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] active:scale-[0.98] cursor-pointer"
            >
              {samplingPaused ? (
                <Play className="w-3.5 h-3.5 text-[var(--studio-success-text)]" />
              ) : (
                <Pause className="w-3.5 h-3.5 text-[var(--studio-warning-text)]" />
              )}
              {samplingPaused ? 'Resume' : 'Pause'}
            </button>
            <button
              type="button"
              onClick={() => setHistory([])}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs text-[var(--studio-text-muted)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] transition-colors cursor-pointer"
              title="Clear rolling chart history"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Clear
            </button>
            <button
              type="button"
              onClick={handleCopyOtlp}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] transition-colors cursor-pointer"
            >
              {copiedOtlp ? (
                <Check className="w-3.5 h-3.5 text-[var(--studio-success-text)]" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              {copiedOtlp ? 'Copied' : 'Copy OTLP'}
            </button>
            <button
              type="button"
              onClick={handleExportOtlp}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] transition-colors cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Export
            </button>
          </div>
        </div>

        {/* Active Model Verification & Live Geometric State Strip */}
        <div className="studio-glass-card rounded-2xl px-4 py-3 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start gap-3 min-w-0">
            <span
              className={`mt-1.5 w-2 h-2 rounded-full shrink-0 ${
                engineVerification.isTrainedWeights ? 'bg-emerald-400' : 'bg-amber-400'
              }`}
            />
            <div className="min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-[12.5px] font-semibold text-[var(--studio-text-primary)] truncate">
                  {engineVerification.label}
                </span>
                <span className="text-[11px] font-mono text-[var(--studio-accent-ink)]">
                  {engineVerification.format}
                </span>
                <span className="text-[var(--studio-text-subtle)]">·</span>
                <span className="text-[11px] font-mono text-[var(--studio-text-muted)]">
                  {engineVerification.backend}
                </span>
              </div>
              <div className="flex items-center gap-2.5 text-[10.5px] font-mono tabular-nums text-[var(--studio-text-muted)] mt-1 flex-wrap">
                <span>{engineVerification.arch}</span>
                {engineVerification.parityHex && (
                  <>
                    <span className="text-[var(--studio-text-subtle)]">·</span>
                    <span className="text-[var(--studio-success-text)]">
                      Parity {engineVerification.parityHex.slice(0, 10)}
                    </span>
                  </>
                )}
                {engineVerification.trainSteps !== null && engineVerification.trainSteps > 0 && (
                  <>
                    <span className="text-[var(--studio-text-subtle)]">·</span>
                    <span>{engineVerification.trainSteps.toLocaleString()} steps</span>
                  </>
                )}
                {engineVerification.valBpb !== null && (
                  <>
                    <span className="text-[var(--studio-text-subtle)]">·</span>
                    <span>val {engineVerification.valBpb.toFixed(3)} bpb</span>
                  </>
                )}
                {wasmArenaMb > 0 && (
                  <>
                    <span className="text-[var(--studio-text-subtle)]">·</span>
                    <span>WASM Arena {wasmArenaMb.toFixed(1)} MiB</span>
                  </>
                )}
                {engineVerification.p4Vocab !== null && engineVerification.p4Vocab >= 1024 && (
                  <>
                    <span className="text-[var(--studio-text-subtle)]">·</span>
                    <span>{Math.round(engineVerification.p4Vocab / 1024)}k vocab</span>
                  </>
                )}
                {engineVerification.csrTopK !== null && (
                  <>
                    <span className="text-[var(--studio-text-subtle)]">·</span>
                    <span className="text-[var(--studio-accent-ink)]">CSR top-{engineVerification.csrTopK}</span>
                  </>
                )}
                {engineVerification.mtpHeads !== null && engineVerification.mtpHeads > 0 && (
                  <>
                    <span className="text-[var(--studio-text-subtle)]">·</span>
                    <span className="text-[var(--studio-accent-ink)]">MTP γ={1 + engineVerification.mtpHeads}</span>
                  </>
                )}
                {opfsTelemetry.uortV2Manifest && (
                  <>
                    <span className="text-[var(--studio-text-subtle)]">·</span>
                    <span>
                      UORT v2 {opfsTelemetry.uortV2Manifest.domainsLoaded}/{opfsTelemetry.uortV2Manifest.totalDomains} dom
                    </span>
                  </>
                )}
                {opfsTelemetry.parallelPool && opfsTelemetry.parallelPool.workersUsed > 0 && (
                  <>
                    <span className="text-[var(--studio-text-subtle)]">·</span>
                    <span>
                      Pool W={opfsTelemetry.parallelPool.workersUsed}
                      {opfsTelemetry.parallelPool.aggregateTokensPerSec !== null
                        ? ` (${Math.round(opfsTelemetry.parallelPool.aggregateTokensPerSec).toLocaleString()} tok/s)`
                        : ''}
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-4 flex-wrap text-[11px] font-mono tabular-nums">
            <div className="flex items-center gap-3 flex-wrap text-[var(--studio-text-muted)]">
              <span>
                S³ |q| <strong className="text-[var(--studio-text-primary)] font-medium">{s3Norm.toFixed(3)}</strong>
              </span>
              <span className="text-[var(--studio-text-subtle)]">·</span>
              <span>
                Cl+(0,6) <strong className="text-[var(--studio-text-primary)] font-medium">f{manifold.cl06Frame}</strong>
              </span>
              <span className="text-[var(--studio-text-subtle)]">·</span>
              <span>
                CSR <strong className="text-[var(--studio-text-primary)] font-medium">{activeCellCount}/256</strong>
              </span>
              <span className="text-[var(--studio-text-subtle)]">·</span>
              <span className={preserve4DFiber ? 'text-[var(--studio-accent-ink)]' : 'text-[var(--studio-warning-text)]'}>
                {preserve4DFiber ? '4D Kept-Fibre' : '2D Ablated'}
              </span>
            </div>
            {!engineVerification.isTrainedWeights && (
              <button
                type="button"
                onClick={onTriggerLoadUorLut}
                className="inline-flex items-center gap-1.5 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2.5 py-1 text-[11px] font-sans font-medium text-[var(--studio-text-primary)] transition-colors hover:bg-[var(--studio-bg-active)] cursor-pointer"
              >
                <Upload className="w-3 h-3 text-[var(--studio-text-muted)]" />
                Load .uor-lut
              </button>
            )}
          </div>
        </div>

        {/* 4-Column Live System KPI Strip */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-px bg-[var(--studio-border-hairline)] border border-[var(--studio-border)] rounded-2xl overflow-hidden shadow-[var(--studio-shadow-sm)]">
          {/* CPU */}
          <div className="bg-[var(--studio-bg-surface)] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[11px] text-[var(--studio-text-muted)]">
              <span className="inline-flex items-center gap-1.5 font-medium text-[var(--studio-text-secondary)] whitespace-nowrap">
                <Cpu className="w-3.5 h-3.5 shrink-0 text-[var(--studio-accent-ink)]" />
                CPU &amp; Frame
              </span>
              <span className="font-mono tabular-nums shrink-0">
                {hostSnapshot ? `${hostSnapshot.cpu.cores} cores` : `${gpuProbe?.hardwareConcurrency ?? '—'} threads`}
              </span>
            </div>
            <div className="mt-2 flex items-baseline gap-2 font-mono tabular-nums flex-wrap">
              <span className="text-[22px] font-semibold text-[var(--studio-text-primary)] leading-none">
                {hostSnapshot ? `${hostSnapshot.cpu.usagePct.toFixed(1)}%` : '—'}
              </span>
              <span className="text-[11px] text-[var(--studio-text-muted)]">
                {latestPoint ? `${latestPoint.browserFps} fps · ${latestPoint.frameLatencyMs.toFixed(1)} ms` : 'sampling'}
              </span>
            </div>
            <div className="mt-1.5 text-[10.5px] font-mono tabular-nums text-[var(--studio-text-subtle)] truncate">
              {hostSnapshot
                ? `Load ${hostSnapshot.cpu.loadAvg1m.toFixed(2)} / ${hostSnapshot.cpu.loadAvg5m.toFixed(2)} / ${hostSnapshot.cpu.loadAvg15m.toFixed(2)}`
                : 'Browser WebGPU / WASM runtime'}
            </div>
          </div>

          {/* GPU */}
          <div className="bg-[var(--studio-bg-surface)] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[11px] text-[var(--studio-text-muted)]">
              <span className="inline-flex items-center gap-1.5 font-medium text-[var(--studio-text-secondary)] whitespace-nowrap">
                <Gauge className="w-3.5 h-3.5 shrink-0 text-[var(--studio-warning-text)]" />
                GPU &amp; Compute
              </span>
              <button
                type="button"
                onClick={onToggleGpuInferencePriority}
                className={`text-[10.5px] font-mono transition-colors shrink-0 cursor-pointer ${
                  gpuInferencePriority
                    ? 'text-[var(--studio-success-text)]'
                    : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                }`}
                title="Toggle GPU Inference Priority (pauses background 3D motion during generation)"
              >
                {gpuInferencePriority ? 'Priority On' : 'Priority Off'}
              </button>
            </div>
            <div className="mt-2 flex items-baseline gap-2 font-mono tabular-nums flex-wrap">
              {hostSnapshot?.gpu.available ? (
                <>
                  <span className="text-[22px] font-semibold text-[var(--studio-text-primary)] leading-none">
                    {hostSnapshot.gpu.utilPct !== null ? `${hostSnapshot.gpu.utilPct}%` : 'Active'}
                  </span>
                  <span className="text-[11px] text-[var(--studio-text-muted)]">
                    {hostSnapshot.gpu.memUsedMb !== null && hostSnapshot.gpu.memTotalMb !== null
                      ? `${Math.round(hostSnapshot.gpu.memUsedMb)} / ${Math.round(hostSnapshot.gpu.memTotalMb)} MiB`
                      : ''}
                    {hostSnapshot.gpu.tempC !== null ? ` · ${hostSnapshot.gpu.tempC}°C` : ''}
                  </span>
                </>
              ) : (
                <>
                  <span className="text-[17px] font-semibold text-[var(--studio-text-primary)] leading-none">
                    {gpuProbe?.webgpuSupported ? 'WebGPU' : gpuProbe?.webglRenderer ? 'WebGL2' : 'CPU Only'}
                  </span>
                  <span className="text-[11px] text-[var(--studio-text-muted)]">
                    {hostSnapshot ? 'No host nvidia-smi' : 'Browser probe'}
                  </span>
                </>
              )}
            </div>
            <div className="mt-1.5 text-[10.5px] font-mono text-[var(--studio-text-subtle)] truncate">
              {hostSnapshot?.gpu.name ||
                gpuProbe?.webgpuAdapterName ||
                gpuProbe?.webglRenderer ||
                'Detecting graphics adapter…'}
            </div>
          </div>

          {/* Memory */}
          <div className="bg-[var(--studio-bg-surface)] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[11px] text-[var(--studio-text-muted)]">
              <span className="inline-flex items-center gap-1.5 font-medium text-[var(--studio-text-secondary)] whitespace-nowrap">
                <HardDrive className="w-3.5 h-3.5 shrink-0 text-[var(--studio-success-text)]" />
                Memory &amp; Arena
              </span>
              <span className="font-mono tabular-nums shrink-0">
                {wasmArenaMb > 0 ? `WASM ${wasmArenaMb.toFixed(1)} MiB` : 'Sandbox active'}
              </span>
            </div>
            <div className="mt-2 flex items-baseline gap-2 font-mono tabular-nums flex-wrap">
              <span className="text-[22px] font-semibold text-[var(--studio-text-primary)] leading-none">
                {hostSnapshot
                  ? `${hostSnapshot.memory.usedPct.toFixed(1)}%`
                  : latestPoint?.browserHeapMb !== null && latestPoint?.browserHeapMb !== undefined
                    ? `${latestPoint.browserHeapMb.toFixed(1)} MiB`
                    : '—'}
              </span>
              <span className="text-[11px] text-[var(--studio-text-muted)]">
                {hostSnapshot
                  ? `${formatBytesShort(hostSnapshot.memory.usedBytes)} / ${formatBytesShort(hostSnapshot.memory.totalBytes)}`
                  : 'JS Heap'}
              </span>
            </div>
            <div className="mt-1.5 text-[10.5px] font-mono tabular-nums text-[var(--studio-text-subtle)] truncate">
              {hostSnapshot
                ? `${
                    latestPoint?.browserHeapMb !== null && latestPoint?.browserHeapMb !== undefined
                      ? `JS Heap ${latestPoint.browserHeapMb.toFixed(1)} MiB · `
                      : ''
                  }Node RSS ${formatBytesShort(hostSnapshot.memory.processRssBytes)}`
                : latestPoint?.browserHeapMb !== null && latestPoint?.browserHeapMb !== undefined
                  ? 'Active managed tab heap'
                  : 'JS Heap private in browser'}
            </div>
          </div>

          {/* Network & LLM */}
          <div className="bg-[var(--studio-bg-surface)] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[11px] text-[var(--studio-text-muted)]">
              <span className="inline-flex items-center gap-1.5 font-medium text-[var(--studio-text-secondary)] whitespace-nowrap">
                <Network className="w-3.5 h-3.5 shrink-0 text-[var(--studio-accent-ink)]" />
                Network &amp; LLM
              </span>
              <span className="font-mono tabular-nums shrink-0">
                {hostSnapshot ? `${hostSnapshot.network.httpRequestsTotal} API req` : `${recentResources.length} res`}
              </span>
            </div>
            <div className="mt-2 flex items-baseline gap-2 font-mono tabular-nums flex-wrap">
              <span className="text-[22px] font-semibold text-[var(--studio-text-primary)] leading-none">
                {latestLlm ? `${latestLlm.tokensPerSec.toFixed(1)}` : '—'}
              </span>
              <span className="text-[11px] text-[var(--studio-text-muted)]">
                {latestLlm ? `tok/s · ${latestLlm.meanConfidencePct.toFixed(0)}% conf` : 'No LLM turns yet'}
              </span>
            </div>
            <div className="mt-1.5 text-[10.5px] font-mono tabular-nums text-[var(--studio-text-subtle)] truncate">
              {hostSnapshot?.network.procNetAvailable
                ? `Rx ${formatRateKbps(hostSnapshot.network.rxBytesPerSec / 1024)} · Tx ${formatRateKbps(hostSnapshot.network.txBytesPerSec / 1024)}`
                : `Browser Net ${formatRateKbps(latestPoint?.browserNetKbps ?? 0)}`}
              {avgLlmTokSec !== null ? ` · Avg ${avgLlmTokSec.toFixed(1)} tok/s` : ''}
            </div>
          </div>
        </div>

        {/* 2-Mode Chart Focus Bar + Filtered OpenTelemetry Charts */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div
            data-testid="telemetry-focus-tabs"
            role="tablist"
            aria-label="Telemetry chart focus"
            className="inline-flex items-center gap-1 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] p-1 text-xs font-medium"
          >
            <button
              type="button"
              role="tab"
              aria-selected={chartFocus === 'inference'}
              onClick={() => setChartFocus('inference')}
              className={`rounded-lg px-3 py-1 transition-colors cursor-pointer ${
                chartFocus === 'inference'
                  ? 'bg-[var(--studio-bg-surface)] text-[var(--studio-text-primary)] shadow-[var(--studio-shadow-sm)]'
                  : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              Inference &amp; Memory
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={chartFocus === 'system'}
              onClick={() => setChartFocus('system')}
              className={`rounded-lg px-3 py-1 transition-colors cursor-pointer ${
                chartFocus === 'system'
                  ? 'bg-[var(--studio-bg-surface)] text-[var(--studio-text-primary)] shadow-[var(--studio-shadow-sm)]'
                  : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
              }`}
            >
              System &amp; Network
            </button>
          </div>
          <span className="font-mono text-[10.5px] text-[var(--studio-text-muted)]">
            {chartFocus === 'inference'
              ? 'Active LLM & WASM performance'
              : 'Host OS metrics & browser transfers'}
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
          {chartFocus === 'inference' ? (
          <>
          <TimeSeriesChart
            title="LLM Inference Throughput & Confidence Over Time"
            subtitle="Recorded generation turns from Studio & API · click any point to inspect its 4D trace"
            labels={llmLabels}
            normalizeSeries={llmNormalized}
            headerAction={
              <button
                type="button"
                data-testid="telemetry-llm-scale-toggle"
                onClick={() => setLlmNormalized((v) => !v)}
                title="Toggle between raw metric units and per-series normalized percentage scale"
                className={`rounded-md border px-1.5 py-0.5 font-mono text-[9.5px] transition-colors cursor-pointer ${
                  llmNormalized
                    ? 'border-[var(--studio-accent)]/40 bg-[var(--studio-accent-soft)] text-[var(--studio-accent-ink)]'
                    : 'border-[var(--studio-border)] bg-[var(--studio-bg-hover)] text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                {llmNormalized ? '% Peak' : 'Raw'}
              </button>
            }
            emptyMessage="Send a prompt in Agent Chat or hit /api/v1/chat/completions to chart real LLM inference metrics."
            onPointClick={(idx) => {
              const pt = llmMetrics[idx];
              if (pt) onInspectTrace(pt.traceId);
            }}
            series={[
              {
                id: 'llm-toks',
                label: 'Speed',
                color: '#0EA5E9',
                unit: ' tok/s',
                values: llmMetrics.map((m) => m.tokensPerSec),
                formatValue: (v) => `${v.toFixed(1)} tok/s`,
              },
              {
                id: 'llm-conf',
                label: 'Conf',
                color: '#10B981',
                unit: '%',
                values: llmMetrics.map((m) => m.meanConfidencePct),
                formatValue: (v) => `${v.toFixed(0)}%`,
              },
              {
                id: 'llm-ent',
                label: 'Entropy',
                color: '#F59E0B',
                unit: 'b',
                values: llmMetrics.map((m) => m.meanEntropyBits),
                formatValue: (v) => `${v.toFixed(2)} b`,
              },
            ]}
          />

          <TimeSeriesChart
            title="Memory, WASM Arena & GPU Utilization"
            subtitle="Host RAM %, active browser JS heap / WASM arena, and host GPU % when available"
            labels={timeLabels}
            yMaxHint={100}
            series={[
              {
                id: 'host-mem',
                label: 'Host RAM',
                color: '#10B981',
                unit: '%',
                values: history.map((h) => h.hostMemPct),
              },
              {
                id: 'host-gpu',
                label: 'Host GPU',
                color: '#F59E0B',
                unit: '%',
                values: history.map((h) => h.hostGpuPct),
              },
              {
                id: 'browser-heap',
                label: 'JS Heap',
                color: '#A78BFA',
                unit: ' MiB',
                values: history.map((h) => h.browserHeapMb),
                formatValue: (v) => `${v.toFixed(1)} MiB`,
              },
              {
                id: 'wasm-mb',
                label: 'WASM',
                color: '#4F8BFF',
                unit: ' MiB',
                values: history.map((h) => (h.wasmArenaMb > 0 ? h.wasmArenaMb : null)),
                formatValue: (v) => `${v.toFixed(1)} MiB`,
              },
            ]}
          />
          </>
          ) : (
          <>
          <TimeSeriesChart
            title="CPU Utilization & Main-Thread Frame Latency"
            subtitle="Host OS CPU tick delta (%) and browser render frame duration (ms)"
            labels={timeLabels}
            yMaxHint={100}
            series={[
              {
                id: 'host-cpu',
                label: 'Host CPU',
                color: '#0EA5E9',
                unit: '%',
                values: history.map((h) => h.hostCpuPct),
              },
              {
                id: 'frame-ms',
                label: 'Frame',
                color: '#A78BFA',
                unit: 'ms',
                values: history.map((h) => h.frameLatencyMs),
              },
            ]}
          />

          <TimeSeriesChart
            title="Network Traffic Over Time"
            subtitle="Host interface Rx/Tx (/proc/net/dev) and browser resource transfer throughput (KiB/s)"
            labels={timeLabels}
            series={[
              {
                id: 'host-rx',
                label: 'Host Rx',
                color: '#0EA5E9',
                unit: ' KiB/s',
                values: history.map((h) => h.hostNetRxKbps),
                formatValue: (v) => formatRateKbps(v),
              },
              {
                id: 'host-tx',
                label: 'Host Tx',
                color: '#10B981',
                unit: ' KiB/s',
                values: history.map((h) => h.hostNetTxKbps),
                formatValue: (v) => formatRateKbps(v),
              },
              {
                id: 'browser-net',
                label: 'Browser',
                color: '#F59E0B',
                unit: ' KiB/s',
                values: history.map((h) => h.browserNetKbps),
                formatValue: (v) => formatRateKbps(v),
              },
            ]}
          />
          </>
          )}
        </div>

        {/* Bottom 12-Column Detail Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5">
          {/* Compact Recent Turn Summary (links to Lab -> Traces for full inspection) */}
          <div className="studio-glass-card lg:col-span-8 rounded-2xl flex flex-col">
            <div className="px-4 py-3 border-b border-[var(--studio-border-hairline)] flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-[12px] font-medium text-[var(--studio-text-primary)]">
                  Recent Turn Telemetry
                </div>
                <div className="text-[10.5px] text-[var(--studio-text-muted)]">
                  Live per-turn speed and span summary · open Traces for full 4D token inspection
                </div>
              </div>
              {onOpenTraces && (
                <button
                  type="button"
                  onClick={onOpenTraces}
                  className="inline-flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-hover)] px-2.5 py-1 text-[11px] font-medium text-[var(--studio-accent-ink)] transition-colors hover:border-[var(--studio-accent)]/40 hover:text-[var(--studio-text-primary)] cursor-pointer"
                >
                  <span>Open Traces ({unifiedTraces.length})</span>
                  <ArrowUpRight className="w-3 h-3" />
                </button>
              )}
            </div>

            {unifiedTraces.length === 0 ? (
              <div className="flex-1 flex flex-col items-center justify-center p-6 text-center text-[11.5px] text-[var(--studio-text-muted)]">
                <p>No inference turns recorded yet.</p>
                <p className="text-[10.5px] text-[var(--studio-text-subtle)] mt-1">
                  Send a prompt in Agent Chat to record throughput, confidence, and 4D Hopf metrics.
                </p>
              </div>
            ) : (
              <div className="divide-y divide-[var(--studio-border-hairline)] p-2">
                {unifiedTraces.slice(0, 5).map((item) => {
                  const t = item.trace;
                  const genCount =
                    (t.tokens ?? []).filter((tok) => tok.phase !== 'ingest').length ||
                    (t.tokens?.length ?? 0);
                  const durMs = Math.max(0.05, t.totalDurationUs / 1000);
                  const tokSec = genCount > 0 ? (genCount * 1000) / durMs : 0;
                  return (
                    <button
                      key={t.traceId}
                      type="button"
                      onClick={() => onInspectTrace(t.traceId)}
                      className="flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2 text-left transition-colors hover:bg-[var(--studio-bg-hover)] cursor-pointer group"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-[11.5px] font-medium text-[var(--studio-text-primary)]">
                          {t.promptSummary || 'Inference turn'}
                        </div>
                        <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px] text-[var(--studio-text-muted)]">
                          <span className="truncate">{item.model}</span>
                          <span>·</span>
                          <span>{t.spans.length} spans</span>
                          <span>·</span>
                          <span>{genCount} tok</span>
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-3 font-mono text-[10.5px] tabular-nums">
                        <span className="text-[var(--studio-accent-ink)]">
                          {tokSec > 0 ? `${tokSec.toFixed(1)} tok/s` : '—'}
                        </span>
                        <span className="text-[var(--studio-text-muted)]">{durMs.toFixed(0)} ms</span>
                        <ArrowUpRight className="w-3.5 h-3.5 text-[var(--studio-text-subtle)] group-hover:text-[var(--studio-accent-ink)] transition-colors" />
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Hardware Inventory & Browser Network Activity (4 cols) */}
          <div className="lg:col-span-4 space-y-3.5">
            {/* Hardware Inventory */}
            <div className="studio-glass-card rounded-2xl p-4">
              <div className="text-[12px] font-medium text-[var(--studio-text-primary)] mb-2.5">
                {hostSnapshot ? 'Host & Browser Hardware' : 'Browser Compute Environment'}
              </div>
              <dl className="space-y-1.5 text-[11px]">
                {[
                  ...(hostSnapshot
                    ? [
                        {
                          k: 'Host OS / Arch',
                          v: `${hostSnapshot.platform} · ${hostSnapshot.arch}`,
                        },
                        {
                          k: 'Host CPU',
                          v: hostSnapshot.cpu.model,
                        },
                        {
                          k: 'Host GPU (NVML)',
                          v: hostSnapshot.gpu.available
                            ? `${hostSnapshot.gpu.name}${hostSnapshot.gpu.powerW !== null ? ` (${hostSnapshot.gpu.powerW.toFixed(0)}W)` : ''}`
                            : 'Not present',
                        },
                        {
                          k: 'Host Uptime',
                          v: formatUptime(hostSnapshot.uptimeSec),
                        },
                      ]
                    : [
                        {
                          k: 'Execution Mode',
                          v: 'Client-side Browser Sandbox',
                        },
                        {
                          k: 'CPU Threads',
                          v: gpuProbe?.hardwareConcurrency ? `${gpuProbe.hardwareConcurrency} logical` : 'Browser worker',
                        },
                      ]),
                  {
                    k: 'Browser WebGPU',
                    v: gpuProbe?.webgpuSupported
                      ? gpuProbe.webgpuAdapterName || 'Enabled'
                      : 'WebGL / WASM fallback',
                  },
                  {
                    k: 'WebGL Renderer',
                    v: gpuProbe?.webglRenderer || 'Hardware 2D/3D',
                  },
                  ...(hostSnapshot
                    ? [
                        {
                          k: 'API Traffic',
                          v: `${hostSnapshot.network.httpRequestsTotal} req · ${hostSnapshot.network.httpErrorsTotal} err · ${hostSnapshot.network.httpAvgLatencyMs} ms avg`,
                        },
                      ]
                    : []),
                ].map((row) => (
                  <div
                    key={row.k}
                    className="flex items-baseline justify-between gap-3 py-1 border-b border-[var(--studio-border-hairline)] last:border-b-0"
                  >
                    <dt className="text-[var(--studio-text-muted)] shrink-0">{row.k}</dt>
                    <dd className="text-[var(--studio-text-primary)] font-mono tabular-nums text-right truncate">
                      {row.v}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>

            {/* OPFS Chunk Pager & UOR-ADDR Tile Deduplication */}
            <div
              data-testid="telemetry-opfs-uor-addr-card"
              className="studio-glass-card rounded-2xl p-4"
            >
              <div className="flex items-center justify-between mb-2.5">
                <div className="text-[12px] font-medium text-[var(--studio-text-primary)]">
                  OPFS Pager &amp; UOR-ADDR Tiles
                </div>
                <span className="font-mono text-[10px] text-[var(--studio-accent-ink)]">
                  {opfsTelemetry.source === 'worker' ? 'Worker LRU' : 'Standby'}
                </span>
              </div>
              {(() => {
                const storedTilePkg = opfsPackages.find((p) => p.tileBankStats);
                const tileStats =
                  opfsTelemetry.activeTileBank?.compression ?? storedTilePkg?.tileBankStats ?? null;
                const pager = opfsTelemetry.pager;
                return (
                  <dl className="space-y-1.5 text-[11px]">
                    {[
                      {
                        k: 'Pager Cache Hits',
                        v: `${pager.hits} hit · ${pager.misses} miss (${(pager.hitRate * 100).toFixed(0)}%)`,
                      },
                      {
                        k: 'Pager Hot RAM',
                        v: `${formatBytesShort(pager.hotBytes)} / ${formatBytesShort(pager.maxHotBytes)} (${pager.cachedChunks} ch · ${pager.evictions} ev)`,
                      },
                      {
                        k: 'Cache vs Disk Read',
                        v: `${formatBytesShort(pager.bytesReadFromCache)} cache · ${formatBytesShort(pager.bytesReadFromDisk)} disk`,
                      },
                      {
                        k: 'OPFS SSD Dedup',
                        v: opfsStorageStats?.supported
                          ? `${opfsStorageStats.packageCount} pkg · ${formatBytesShort(opfsStorageStats.storedDiskBytes)} SSD · ${formatBytesShort(opfsStorageStats.dedupSavedBytes)} saved`
                          : 'OPFS unavailable',
                      },
                      {
                        k: 'UOR-ADDR 8×8 Tiles',
                        v: tileStats
                          ? `${tileStats.uniqueTiles}/${tileStats.totalTileSlots} unique · ${tileStats.dedupRatio.toFixed(1)}× · ${tileStats.effectiveBitsPerWeight.toFixed(2)} bpw`
                          : 'No tile bank loaded',
                      },
                      {
                        k: 'Worker Decode Batch',
                        v: `${opfsTelemetry.decodeBatchSize} tok/batch · ${opfsTelemetry.totalBatchedTokens} tok (${opfsTelemetry.totalDecodeBatches})`,
                      },
                      {
                        k: 'UORT v2 Multi-Domain',
                        v: opfsTelemetry.uortV2Manifest
                          ? `${opfsTelemetry.uortV2Manifest.domainsLoaded}/${opfsTelemetry.uortV2Manifest.totalDomains} dom · ${(opfsTelemetry.uortV2Manifest.addressableParams / 1e9).toFixed(1)}B · ${(opfsTelemetry.uortV2Manifest.totalPackageBytes / (1024 ** 3)).toFixed(2)}/${(opfsTelemetry.uortV2Manifest.hotCoreBytes / (1024 ** 3)).toFixed(2)} GB · ${opfsTelemetry.uortV2Manifest.effectiveBitsPerWeight.toFixed(2)} bpw`
                          : 'No v2 manifest loaded',
                      },
                      {
                        k: 'P4 Readout / MTP',
                        v: opfsTelemetry.p4ServingMeta
                          ? `${opfsTelemetry.p4ServingMeta.vocabSize >= 1024 ? `${Math.round(opfsTelemetry.p4ServingMeta.vocabSize / 1024)}k` : opfsTelemetry.p4ServingMeta.vocabSize} · ${opfsTelemetry.p4ServingMeta.csrActive ? `CSR top-${opfsTelemetry.p4ServingMeta.csrTopK}` : 'Full'}${opfsTelemetry.p4ServingMeta.mtpHeads > 0 ? ` · MTP γ=${1 + opfsTelemetry.p4ServingMeta.mtpHeads}` : ''}${opfsTelemetry.p4ServingMeta.mtpAcceptRate !== null ? ` · ${(opfsTelemetry.p4ServingMeta.mtpAcceptRate * 100).toFixed(0)}%` : ''}`
                          : 'Standby',
                      },
                      {
                        k: 'WASM Pool (W=4/W=8)',
                        v:
                          opfsTelemetry.parallelPool && opfsTelemetry.parallelPool.workersUsed > 0
                            ? `W=${opfsTelemetry.parallelPool.workersUsed} · ${opfsTelemetry.parallelPool.mode}${opfsTelemetry.parallelPool.aggregateTokensPerSec !== null ? ` · ${Math.round(opfsTelemetry.parallelPool.aggregateTokensPerSec).toLocaleString()} tok/s` : ''}`
                            : 'Standby',
                      },
                    ].map((row) => (
                      <div
                        key={row.k}
                        className="flex items-baseline justify-between gap-3 py-1 border-b border-[var(--studio-border-hairline)] last:border-b-0"
                      >
                        <dt className="text-[var(--studio-text-muted)] shrink-0">{row.k}</dt>
                        <dd className="text-[var(--studio-text-primary)] font-mono tabular-nums text-right truncate">
                          {row.v}
                        </dd>
                      </div>
                    ))}
                  </dl>
                );
              })()}
            </div>

            {/* Live Browser Network Requests */}
            <div className="studio-glass-card rounded-2xl p-4">
              <div className="flex items-center justify-between mb-2">
                <div className="text-[12px] font-medium text-[var(--studio-text-primary)]">
                  Recent Browser Network
                </div>
                <span className="text-[10px] font-mono tabular-nums text-[var(--studio-text-subtle)]">
                  {recentResources.length} entries
                </span>
              </div>
              {recentResources.length === 0 ? (
                <div className="text-[11px] text-[var(--studio-text-muted)] py-4 text-center">
                  No browser network transfers captured yet.
                </div>
              ) : (
                <div className="space-y-1 max-h-[168px] overflow-y-auto pr-1">
                  {recentResources.slice(0, 10).map((r, i) => (
                    <div
                      key={`${r.name}-${r.timestampMs}-${i}`}
                      className="flex items-center justify-between gap-2 text-[10.5px] font-mono tabular-nums py-1 border-b border-[var(--studio-border-hairline)] last:border-b-0"
                    >
                      <span className="text-[var(--studio-text-secondary)] truncate" title={r.name}>
                        {r.name}
                      </span>
                      <span className="text-[var(--studio-text-muted)] shrink-0">
                        {r.transferSize > 0 ? formatBytesShort(r.transferSize) : r.initiatorType} · {r.durationMs}ms
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
