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
  Search,
  Upload,
} from 'lucide-react';
import type { LiveManifoldSnapshot } from '../engine/d11Runtime';
import type { NativeUorlLoadedSession } from '../engine/nativeUorlChat';
import { isStaticDeployment, probeResponseLooksStatic } from '../engine/runtimeEnv';
import type { OtelUorTrace } from '../engine/telemetry';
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
  onOpenTraces: () => void;
  onOpenScoreboard: () => void;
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
}

function TimeSeriesChart({
  title,
  subtitle,
  labels,
  series,
  emptyMessage = 'Collecting live samples…',
  onPointClick,
  yMaxHint,
}: TimeSeriesChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const visibleSeries = series.filter((s) => s.values.some((v) => v !== null && Number.isFinite(v)));
  const count = labels.length;

  const { maxVal, yTicks } = useMemo(() => {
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
  }, [visibleSeries, yMaxHint]);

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
  const yFor = (v: number) =>
    padT + plotH - Math.max(0, Math.min(1, v / maxVal)) * plotH;

  const activeIdx = hoverIdx !== null && hoverIdx < count ? hoverIdx : count > 0 ? count - 1 : null;

  return (
    <div className="flex flex-col rounded-2xl border border-white/[0.065] bg-white/[0.025] p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]">
      <div className="flex items-start justify-between gap-2 mb-2.5">
        <div className="min-w-0">
          <div className="text-[12px] font-medium text-[#E6ECF8] truncate">{title}</div>
          <div className="text-[10.5px] text-[#7D879B] truncate">{subtitle}</div>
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
                <span className="text-[#8E98AE]">{s.label}</span>
                <span className="text-[#E6ECF8] font-medium">{formatted}</span>
              </div>
            );
          })}
        </div>
      </div>

      {count === 0 || visibleSeries.length === 0 ? (
        <div className="h-[148px] flex items-center justify-center text-[11px] text-[#6A7387] border border-dashed border-white/[0.06] rounded-xl">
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
                    stroke="#1D2332"
                    strokeWidth="1"
                  />
                  <text
                    x={padL - 6}
                    y={y + 3}
                    textAnchor="end"
                    className="fill-[#646E84] font-mono text-[9px]"
                  >
                    {tick >= 100 ? Math.round(tick) : tick % 1 === 0 ? tick : tick.toFixed(1)}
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
                  className="fill-[#646E84] font-mono text-[9px]"
                >
                  {labels[0]}
                </text>
                {count > 2 && (
                  <text
                    x={padL + plotW / 2}
                    y={H - 5}
                    textAnchor="middle"
                    className="fill-[#646E84] font-mono text-[9px]"
                  >
                    {labels[Math.floor(count / 2)]}
                  </text>
                )}
                {count > 1 && (
                  <text
                    x={W - padR}
                    y={H - 5}
                    textAnchor="end"
                    className="fill-[#646E84] font-mono text-[9px]"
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
                  pts.push({ x: xFor(i), y: yFor(v) });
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
                  stroke="#3B455E"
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
                      cy={yFor(v)}
                      r="3.2"
                      fill="#0A0C10"
                      stroke={s.color}
                      strokeWidth="1.8"
                    />
                  );
                })}
              </g>
            )}
          </svg>
          {onPointClick && hoverIdx !== null && (
            <div className="absolute right-2 top-1 text-[9.5px] font-mono text-[#7D879B] bg-[#0A0C10]/90 px-1.5 py-0.5 rounded border border-[#1C212E] pointer-events-none">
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
  onOpenScoreboard,
  onTriggerLoadUorLut,
}: OtelObservabilityViewProps) {
  const [samplingPaused, setSamplingPaused] = useState(false);
  const [hostSnapshot, setHostSnapshot] = useState<HostSystemMetricsSnapshot | null>(null);
  const [hostReachable, setHostReachable] = useState<boolean>(true);
  const [gpuProbe, setGpuProbe] = useState<BrowserGpuProbe | null>(null);
  const [history, setHistory] = useState<TelemetryTimePoint[]>([]);
  const [recentResources, setRecentResources] = useState<BrowserResourceEntry[]>([]);
  const [traceFilter, setTraceFilter] = useState('');
  const [sourceFilter, setSourceFilter] = useState<'all' | 'studio' | 'api'>('all');
  const [copiedOtlp, setCopiedOtlp] = useState(false);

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

  const filteredTraces = useMemo(() => {
    const q = traceFilter.trim().toLowerCase();
    return unifiedTraces.filter((item) => {
      if (sourceFilter !== 'all' && item.source !== sourceFilter) return false;
      if (!q) return true;
      return (
        item.trace.promptSummary.toLowerCase().includes(q) ||
        item.trace.traceId.toLowerCase().includes(q) ||
        item.model.toLowerCase().includes(q) ||
        (item.trace.backend ?? '').toLowerCase().includes(q)
      );
    });
  }, [unifiedTraces, traceFilter, sourceFilter]);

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
      return {
        isTrainedWeights: true,
        label: activeNativeUorl.filename,
        format: `UORL v${activeNativeUorl.version}`,
        backend: backendTag,
        arch: activeNativeUorl.archSummary,
        parityHex: hdr?.parityChecksumHex ?? null,
        trainSteps: hdr?.trainSteps ?? null,
        valBpb: hdr && hdr.valBpb > 0 ? hdr.valBpb : null,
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
    void navigator.clipboard.writeText(json).then(() => {
      setCopiedOtlp(true);
      window.setTimeout(() => setCopiedOtlp(false), 1800);
    });
  };

  const timeLabels = useMemo(() => history.map((h) => h.label), [history]);
  const llmLabels = useMemo(() => llmMetrics.map((m) => m.label), [llmMetrics]);
  const maxTraceDurationUs = useMemo(
    () => Math.max(1, ...filteredTraces.map((t) => t.trace.totalDurationUs)),
    [filteredTraces]
  );

  return (
    <div className="flex-1 min-h-0 flex flex-col bg-[#090B0F] text-[#E6ECF8] overflow-y-auto">
      <div className="w-full max-w-[1440px] mx-auto px-6 py-5 space-y-4">
        {/* Header Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3.5 border-b border-white/[0.055]">
          <div className="flex items-center gap-2.5 min-w-0">
            <Activity className="w-4 h-4 text-[#38BDF8] shrink-0" />
            <div className="min-w-0">
              <h1 className="text-base font-semibold tracking-tight text-white leading-tight">
                OpenTelemetry
              </h1>
              <div className="flex items-center gap-2 text-[11px] text-[#788296] mt-0.5 flex-wrap">
                <span className="inline-flex items-center gap-1.5 font-mono tabular-nums">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      samplingPaused
                        ? 'bg-[#646E84]'
                        : hostReachable
                          ? 'bg-[#34D399]'
                          : 'bg-[#F59E0B]'
                    }`}
                  />
                  {samplingPaused
                    ? 'Paused'
                    : hostReachable
                      ? 'Live 1.5s · Host + Browser'
                      : 'Live 1.5s · Browser'}
                </span>
                <span className="text-[#232A3A]">·</span>
                <span className="font-mono tabular-nums">
                  {history.length} samples · {unifiedTraces.length} traces
                </span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-1 flex-wrap">
            <button
              type="button"
              onClick={() => setSamplingPaused((p) => !p)}
              className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-[#A8B4CA] transition-all hover:bg-white/[0.07] hover:text-white active:scale-[0.98]"
            >
              {samplingPaused ? <Play className="w-3.5 h-3.5 text-[#34D399]" /> : <Pause className="w-3.5 h-3.5 text-[#FBBF24]" />}
              {samplingPaused ? 'Resume' : 'Pause'}
            </button>
            <button
              type="button"
              onClick={() => setHistory([])}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs text-[#8A94A8] hover:bg-[#141925] hover:text-white transition-colors"
              title="Clear rolling chart history"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Clear
            </button>
            <button
              type="button"
              onClick={handleCopyOtlp}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs text-[#A8B4CA] hover:bg-[#141925] hover:text-white transition-colors"
            >
              {copiedOtlp ? <Check className="w-3.5 h-3.5 text-[#34D399]" /> : <Copy className="w-3.5 h-3.5" />}
              {copiedOtlp ? 'Copied' : 'Copy OTLP'}
            </button>
            <button
              type="button"
              onClick={handleExportOtlp}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs text-[#A8B4CA] hover:bg-[#141925] hover:text-white transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              Export
            </button>
            <div className="h-3.5 w-px bg-[#1C212E] mx-1 hidden sm:block" />
            <button
              type="button"
              onClick={onOpenTraces}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md text-xs text-[#38BDF8] hover:bg-[#141925] transition-colors"
            >
              Traces
              <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={onOpenScoreboard}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md text-xs text-[#8A94A8] hover:text-white hover:bg-[#141925] transition-colors"
            >
              Scoreboard
              <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Active Model Verification & Live Geometric State Strip */}
        <div className="bg-white/[0.02] border border-white/[0.055] rounded-2xl px-4 py-3 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start gap-3 min-w-0">
            <span
              className={`mt-1.5 w-2 h-2 rounded-full shrink-0 ${
                engineVerification.isTrainedWeights ? 'bg-[#34D399]' : 'bg-[#F59E0B]'
              }`}
            />
            <div className="min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-[12.5px] font-semibold text-[#F1F5FD] truncate">
                  {engineVerification.label}
                </span>
                <span className="text-[11px] font-mono text-[#38BDF8]">
                  {engineVerification.format}
                </span>
                <span className="text-[#2B3345]">·</span>
                <span className="text-[11px] font-mono text-[#9AA4B8]">
                  {engineVerification.backend}
                </span>
              </div>
              <div className="flex items-center gap-2.5 text-[10.5px] font-mono tabular-nums text-[#7D879B] mt-1 flex-wrap">
                <span>{engineVerification.arch}</span>
                {engineVerification.parityHex && (
                  <>
                    <span className="text-[#2B3345]">·</span>
                    <span className="text-[#34D399]">
                      Parity {engineVerification.parityHex.slice(0, 10)}
                    </span>
                  </>
                )}
                {engineVerification.trainSteps !== null && engineVerification.trainSteps > 0 && (
                  <>
                    <span className="text-[#2B3345]">·</span>
                    <span>{engineVerification.trainSteps.toLocaleString()} steps</span>
                  </>
                )}
                {engineVerification.valBpb !== null && (
                  <>
                    <span className="text-[#2B3345]">·</span>
                    <span>val {engineVerification.valBpb.toFixed(3)} bpb</span>
                  </>
                )}
                {wasmArenaMb > 0 && (
                  <>
                    <span className="text-[#2B3345]">·</span>
                    <span>WASM Arena {wasmArenaMb.toFixed(1)} MiB</span>
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-4 flex-wrap text-[11px] font-mono tabular-nums">
            <div className="flex items-center gap-3 text-[#9AA4B8]">
              <span>
                S³ |q| <strong className="text-[#E6ECF8] font-medium">{s3Norm.toFixed(3)}</strong>
              </span>
              <span className="text-[#2B3345]">·</span>
              <span>
                Cl+(0,6) <strong className="text-[#E6ECF8] font-medium">f{manifold.cl06Frame}</strong>
              </span>
              <span className="text-[#2B3345]">·</span>
              <span>
                CSR <strong className="text-[#E6ECF8] font-medium">{activeCellCount}/256</strong>
              </span>
              <span className="text-[#2B3345]">·</span>
              <span className={preserve4DFiber ? 'text-[#38BDF8]' : 'text-[#F59E0B]'}>
                {preserve4DFiber ? '4D Kept-Fibre' : '2D Ablated'}
              </span>
            </div>
            {!engineVerification.isTrainedWeights && (
              <button
                type="button"
                onClick={onTriggerLoadUorLut}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-sans font-medium text-[#0A0C10] bg-[#38BDF8] hover:bg-[#56CBF9] transition-colors"
              >
                <Upload className="w-3 h-3" />
                Load .uor-lut
              </button>
            )}
          </div>
        </div>

        {/* 4-Column Live System KPI Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 bg-white/[0.02] border border-white/[0.055] rounded-2xl divide-y sm:divide-y-0 sm:divide-x divide-white/[0.05]">
          {/* CPU */}
          <div className="p-3.5">
            <div className="flex items-center justify-between text-[11px] text-[#7D879B]">
              <span className="inline-flex items-center gap-1.5 font-medium text-[#9AA4B8]">
                <Cpu className="w-3.5 h-3.5 text-[#38BDF8]" />
                CPU & Frame
              </span>
              <span className="font-mono tabular-nums">
                {hostSnapshot ? `${hostSnapshot.cpu.cores} cores` : `${gpuProbe?.hardwareConcurrency ?? '—'} threads`}
              </span>
            </div>
            <div className="mt-2 flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-[22px] font-semibold text-[#F1F5FD] leading-none">
                {hostSnapshot ? `${hostSnapshot.cpu.usagePct.toFixed(1)}%` : '—'}
              </span>
              <span className="text-[11px] text-[#7D879B]">
                {latestPoint ? `${latestPoint.browserFps} fps · ${latestPoint.frameLatencyMs.toFixed(1)} ms` : 'sampling'}
              </span>
            </div>
            <div className="mt-1.5 text-[10.5px] font-mono tabular-nums text-[#6E788E] truncate">
              {hostSnapshot
                ? `Load ${hostSnapshot.cpu.loadAvg1m.toFixed(2)} / ${hostSnapshot.cpu.loadAvg5m.toFixed(2)} / ${hostSnapshot.cpu.loadAvg15m.toFixed(2)}`
                : 'Host server metrics unavailable'}
            </div>
          </div>

          {/* GPU */}
          <div className="p-3.5">
            <div className="flex items-center justify-between text-[11px] text-[#7D879B]">
              <span className="inline-flex items-center gap-1.5 font-medium text-[#9AA4B8]">
                <Gauge className="w-3.5 h-3.5 text-[#F59E0B]" />
                GPU & Compute
              </span>
              <button
                type="button"
                onClick={onToggleGpuInferencePriority}
                className={`text-[10.5px] font-mono transition-colors ${
                  gpuInferencePriority ? 'text-[#34D399]' : 'text-[#7D879B] hover:text-[#C8D1E3]'
                }`}
                title="Toggle GPU Inference Priority (pauses background 3D motion during generation)"
              >
                {gpuInferencePriority ? 'Priority On' : 'Priority Off'}
              </button>
            </div>
            <div className="mt-2 flex items-baseline gap-2 font-mono tabular-nums">
              {hostSnapshot?.gpu.available ? (
                <>
                  <span className="text-[22px] font-semibold text-[#F1F5FD] leading-none">
                    {hostSnapshot.gpu.utilPct !== null ? `${hostSnapshot.gpu.utilPct}%` : 'Active'}
                  </span>
                  <span className="text-[11px] text-[#7D879B]">
                    {hostSnapshot.gpu.memUsedMb !== null && hostSnapshot.gpu.memTotalMb !== null
                      ? `${Math.round(hostSnapshot.gpu.memUsedMb)} / ${Math.round(hostSnapshot.gpu.memTotalMb)} MiB`
                      : ''}
                    {hostSnapshot.gpu.tempC !== null ? ` · ${hostSnapshot.gpu.tempC}°C` : ''}
                  </span>
                </>
              ) : (
                <>
                  <span className="text-[17px] font-semibold text-[#F1F5FD] leading-none">
                    {gpuProbe?.webgpuSupported ? 'WebGPU' : gpuProbe?.webglRenderer ? 'WebGL2' : 'CPU Only'}
                  </span>
                  <span className="text-[11px] text-[#7D879B]">
                    {hostSnapshot ? 'No host nvidia-smi' : 'Browser probe'}
                  </span>
                </>
              )}
            </div>
            <div className="mt-1.5 text-[10.5px] font-mono text-[#6E788E] truncate">
              {hostSnapshot?.gpu.name ||
                gpuProbe?.webgpuAdapterName ||
                gpuProbe?.webglRenderer ||
                'Detecting graphics adapter…'}
            </div>
          </div>

          {/* Memory */}
          <div className="p-3.5">
            <div className="flex items-center justify-between text-[11px] text-[#7D879B]">
              <span className="inline-flex items-center gap-1.5 font-medium text-[#9AA4B8]">
                <HardDrive className="w-3.5 h-3.5 text-[#34D399]" />
                Memory & Arena
              </span>
              <span className="font-mono tabular-nums">
                {wasmArenaMb > 0 ? `WASM ${wasmArenaMb.toFixed(1)} MiB` : 'No WASM model'}
              </span>
            </div>
            <div className="mt-2 flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-[22px] font-semibold text-[#F1F5FD] leading-none">
                {hostSnapshot ? `${hostSnapshot.memory.usedPct.toFixed(1)}%` : latestPoint?.browserHeapMb !== null && latestPoint?.browserHeapMb !== undefined ? `${latestPoint.browserHeapMb} MiB` : '—'}
              </span>
              <span className="text-[11px] text-[#7D879B]">
                {hostSnapshot
                  ? `${formatBytesShort(hostSnapshot.memory.usedBytes)} / ${formatBytesShort(hostSnapshot.memory.totalBytes)}`
                  : 'JS Heap'}
              </span>
            </div>
            <div className="mt-1.5 text-[10.5px] font-mono tabular-nums text-[#6E788E] truncate">
              {latestPoint?.browserHeapMb !== null && latestPoint?.browserHeapMb !== undefined
                ? `JS Heap ${latestPoint.browserHeapMb.toFixed(1)} MiB`
                : 'JS Heap private in browser'}
              {hostSnapshot ? ` · Node RSS ${formatBytesShort(hostSnapshot.memory.processRssBytes)}` : ''}
            </div>
          </div>

          {/* Network & LLM */}
          <div className="p-3.5">
            <div className="flex items-center justify-between text-[11px] text-[#7D879B]">
              <span className="inline-flex items-center gap-1.5 font-medium text-[#9AA4B8]">
                <Network className="w-3.5 h-3.5 text-[#4F8BFF]" />
                Network & LLM
              </span>
              <span className="font-mono tabular-nums">
                {hostSnapshot ? `${hostSnapshot.network.httpRequestsTotal} API req` : `${recentResources.length} res`}
              </span>
            </div>
            <div className="mt-2 flex items-baseline gap-2 font-mono tabular-nums">
              <span className="text-[22px] font-semibold text-[#F1F5FD] leading-none">
                {latestLlm ? `${latestLlm.tokensPerSec.toFixed(1)}` : '—'}
              </span>
              <span className="text-[11px] text-[#7D879B]">
                {latestLlm ? `tok/s · ${latestLlm.meanConfidencePct.toFixed(0)}% conf` : 'No LLM turns yet'}
              </span>
            </div>
            <div className="mt-1.5 text-[10.5px] font-mono tabular-nums text-[#6E788E] truncate">
              {hostSnapshot?.network.procNetAvailable
                ? `Rx ${formatRateKbps(hostSnapshot.network.rxBytesPerSec / 1024)} · Tx ${formatRateKbps(hostSnapshot.network.txBytesPerSec / 1024)}`
                : `Browser Net ${formatRateKbps(latestPoint?.browserNetKbps ?? 0)}`}
              {avgLlmTokSec !== null ? ` · Avg ${avgLlmTokSec.toFixed(1)} tok/s` : ''}
            </div>
          </div>
        </div>

        {/* 2x2 Real-Time OpenTelemetry Charts */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
          <TimeSeriesChart
            title="CPU Utilization & Main-Thread Frame Latency"
            subtitle="Host OS CPU tick delta (%) and browser render frame duration (ms)"
            labels={timeLabels}
            yMaxHint={100}
            series={[
              {
                id: 'host-cpu',
                label: 'Host CPU',
                color: '#38BDF8',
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
            title="Memory, WASM Arena & GPU Utilization"
            subtitle="Host RAM %, active browser JS heap / WASM arena, and host GPU % when available"
            labels={timeLabels}
            yMaxHint={100}
            series={[
              {
                id: 'host-mem',
                label: 'Host RAM',
                color: '#34D399',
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
                id: 'wasm-mb',
                label: 'WASM',
                color: '#4F8BFF',
                unit: ' MiB',
                values: history.map((h) => (h.wasmArenaMb > 0 ? h.wasmArenaMb : null)),
                formatValue: (v) => `${v.toFixed(1)} MiB`,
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
                color: '#38BDF8',
                unit: ' KiB/s',
                values: history.map((h) => h.hostNetRxKbps),
                formatValue: (v) => formatRateKbps(v),
              },
              {
                id: 'host-tx',
                label: 'Host Tx',
                color: '#34D399',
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

          <TimeSeriesChart
            title="LLM Inference Throughput & Confidence Over Time"
            subtitle="Recorded generation turns from Studio & API · click any point to inspect its 4D trace"
            labels={llmLabels}
            emptyMessage="Send a prompt in Agent Chat or hit /api/v1/chat/completions to chart real LLM inference metrics."
            onPointClick={(idx) => {
              const pt = llmMetrics[idx];
              if (pt) onInspectTrace(pt.traceId);
            }}
            series={[
              {
                id: 'llm-toks',
                label: 'Speed',
                color: '#38BDF8',
                unit: ' tok/s',
                values: llmMetrics.map((m) => m.tokensPerSec),
                formatValue: (v) => `${v.toFixed(1)} tok/s`,
              },
              {
                id: 'llm-conf',
                label: 'Conf',
                color: '#34D399',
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
        </div>

        {/* Bottom 12-Column Detail Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5">
          {/* Connected OTel Traces Table (8 cols) */}
          <div className="lg:col-span-8 bg-white/[0.02] border border-white/[0.055] rounded-2xl flex flex-col min-h-[280px]">
            <div className="px-4 py-3 border-b border-white/[0.05] flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-[12px] font-medium text-[#E6ECF8]">
                  Recorded Inference Traces
                </div>
                <div className="text-[10.5px] text-[#7D879B]">
                  Linked directly to the 4D Hopf token & span inspector
                </div>
              </div>
              <div className="flex items-center gap-2">
                <div className="flex items-center text-[11px] bg-white/[0.03] border border-white/[0.06] rounded-lg p-0.5">
                  {(['all', 'studio', 'api'] as const).map((src) => (
                    <button
                      key={src}
                      type="button"
                      onClick={() => setSourceFilter(src)}
                      className={`px-2 py-0.5 rounded-md text-[10.5px] capitalize transition-colors ${
                        sourceFilter === src
                          ? 'bg-white/[0.1] text-[#F1F5FD]'
                          : 'text-[#7D879B] hover:text-[#C8D1E3]'
                      }`}
                    >
                      {src}
                    </button>
                  ))}
                </div>
                <div className="relative">
                  <Search className="w-3 h-3 text-[#646E84] absolute left-2 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    type="text"
                    value={traceFilter}
                    onChange={(e) => setTraceFilter(e.target.value)}
                    placeholder="Filter trace or model…"
                    className="w-40 pl-6 pr-2 py-1 text-[11px] bg-white/[0.03] border border-white/[0.06] rounded-lg text-[#E6ECF8] placeholder-[#586278] focus:outline-none focus:border-white/[0.18]"
                  />
                </div>
              </div>
            </div>

            {filteredTraces.length === 0 ? (
              <div className="flex-1 flex flex-col items-center justify-center p-6 text-center text-[11.5px] text-[#6E788E]">
                <p>No matching OpenTelemetry traces yet.</p>
                <p className="text-[10.5px] text-[#555F75] mt-1">
                  Run a prompt in Agent Chat to record spans, token probabilities, and 4D Hopf coordinates.
                </p>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-[#1A1F2C] text-[10px] font-mono uppercase tracking-wider text-[#6E788E]">
                      <th className="py-2 pl-3.5 pr-2 font-medium">Prompt / Trace</th>
                      <th className="py-2 px-2 font-medium">Model & Backend</th>
                      <th className="py-2 px-2 font-medium text-right">Tokens</th>
                      <th className="py-2 px-2 font-medium text-right">Speed</th>
                      <th className="py-2 px-2 font-medium text-right">Duration</th>
                      <th className="py-2 pl-2 pr-3.5 font-medium text-right">Inspect</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#161B26] text-[11.5px]">
                    {filteredTraces.slice(0, 14).map((item) => {
                      const t = item.trace;
                      const genCount =
                        (t.tokens ?? []).filter((tok) => tok.phase !== 'ingest').length ||
                        (t.tokens?.length ?? 0);
                      const durMs = Math.max(0.05, t.totalDurationUs / 1000);
                      const tokSec = genCount > 0 ? (genCount * 1000) / durMs : 0;
                      const barPct = Math.max(
                        4,
                        Math.round((t.totalDurationUs / maxTraceDurationUs) * 100)
                      );
                      return (
                        <tr
                          key={t.traceId}
                          onClick={() => onInspectTrace(t.traceId)}
                          className="hover:bg-[#141925] cursor-pointer transition-colors group"
                        >
                          <td className="py-2 pl-3.5 pr-2 max-w-[260px]">
                            <div className="text-[#E6ECF8] truncate font-medium">
                              {t.promptSummary || 'Inference turn'}
                            </div>
                            <div className="text-[10px] font-mono tabular-nums text-[#646E84] flex items-center gap-1.5 mt-0.5">
                              <span>{t.traceId.slice(0, 12)}</span>
                              <span>·</span>
                              <span>{t.spans.length} spans</span>
                              <span>·</span>
                              <span className="uppercase">{item.source}</span>
                            </div>
                          </td>
                          <td className="py-2 px-2 max-w-[180px]">
                            <div className="text-[#C8D1E3] truncate text-[11px]">{item.model}</div>
                            <div className="text-[10px] font-mono text-[#6E788E] truncate">
                              {t.backend ?? 'Local Integer'}
                            </div>
                          </td>
                          <td className="py-2 px-2 text-right font-mono tabular-nums text-[#C8D1E3]">
                            {genCount}
                          </td>
                          <td className="py-2 px-2 text-right font-mono tabular-nums text-[#38BDF8]">
                            {tokSec > 0 ? `${tokSec.toFixed(1)}/s` : '—'}
                          </td>
                          <td className="py-2 px-2 text-right font-mono tabular-nums">
                            <div className="text-[#C8D1E3]">{durMs.toFixed(1)} ms</div>
                            <div className="w-16 h-1 bg-[#1A2030] rounded-full overflow-hidden ml-auto mt-1">
                              <div
                                className="h-full bg-[#4F8BFF] rounded-full"
                                style={{ width: `${barPct}%` }}
                              />
                            </div>
                          </td>
                          <td className="py-2 pl-2 pr-3.5 text-right">
                            <span className="inline-flex items-center gap-1 text-[11px] text-[#7D879B] group-hover:text-[#38BDF8] transition-colors">
                              4D Trace
                              <ArrowUpRight className="w-3 h-3" />
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Hardware Inventory & Browser Network Activity (4 cols) */}
          <div className="lg:col-span-4 space-y-3.5">
            {/* Hardware Inventory */}
            <div className="bg-white/[0.02] border border-white/[0.055] rounded-2xl p-4">
              <div className="text-[12px] font-medium text-[#E6ECF8] mb-2.5">
                Host & Browser Hardware
              </div>
              <dl className="space-y-1.5 text-[11px]">
                {[
                  {
                    k: 'Host OS / Arch',
                    v: hostSnapshot ? `${hostSnapshot.platform} · ${hostSnapshot.arch}` : 'Unavailable',
                  },
                  {
                    k: 'Host CPU',
                    v: hostSnapshot ? hostSnapshot.cpu.model : 'Unavailable',
                  },
                  {
                    k: 'Host GPU (NVML)',
                    v: hostSnapshot?.gpu.available
                      ? `${hostSnapshot.gpu.name}${hostSnapshot.gpu.powerW !== null ? ` (${hostSnapshot.gpu.powerW.toFixed(0)}W)` : ''}`
                      : 'Not detected',
                  },
                  {
                    k: 'Browser WebGPU',
                    v: gpuProbe?.webgpuSupported
                      ? gpuProbe.webgpuAdapterName || 'Available'
                      : 'Unavailable',
                  },
                  {
                    k: 'WebGL Renderer',
                    v: gpuProbe?.webglRenderer || 'Unavailable',
                  },
                  {
                    k: 'Host Uptime',
                    v: hostSnapshot ? formatUptime(hostSnapshot.uptimeSec) : '—',
                  },
                  {
                    k: 'API Traffic',
                    v: hostSnapshot
                      ? `${hostSnapshot.network.httpRequestsTotal} req · ${hostSnapshot.network.httpErrorsTotal} err · ${hostSnapshot.network.httpAvgLatencyMs} ms avg`
                      : '—',
                  },
                ].map((row) => (
                  <div
                    key={row.k}
                    className="flex items-baseline justify-between gap-3 py-1 border-b border-white/[0.045] last:border-b-0"
                  >
                    <dt className="text-[#7D879B] shrink-0">{row.k}</dt>
                    <dd className="text-[#D4DCEB] font-mono tabular-nums text-right truncate">
                      {row.v}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>

            {/* Live Browser Network Requests */}
            <div className="bg-white/[0.02] border border-white/[0.055] rounded-2xl p-4">
              <div className="flex items-center justify-between mb-2">
                <div className="text-[12px] font-medium text-[#E6ECF8]">
                  Recent Browser Network
                </div>
                <span className="text-[10px] font-mono tabular-nums text-[#6E788E]">
                  {recentResources.length} entries
                </span>
              </div>
              {recentResources.length === 0 ? (
                <div className="text-[11px] text-[#646E84] py-4 text-center">
                  No browser network transfers captured yet.
                </div>
              ) : (
                <div className="space-y-1 max-h-[168px] overflow-y-auto pr-1">
                  {recentResources.slice(0, 10).map((r, i) => (
                    <div
                      key={`${r.name}-${r.timestampMs}-${i}`}
                      className="flex items-center justify-between gap-2 text-[10.5px] font-mono tabular-nums py-1 border-b border-[#161B26] last:border-b-0"
                    >
                      <span className="text-[#C8D1E3] truncate" title={r.name}>
                        {r.name}
                      </span>
                      <span className="text-[#7D879B] shrink-0">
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
