import { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  Code2,
  Copy,
  Eye,
  Globe,
  Minus,
  Monitor,
  Plus,
  RefreshCw,
  Smartphone,
  Sparkles,
  Tablet,
  Workflow,
  X,
} from 'lucide-react';
import { WorkspaceFile } from '../engine/d11Runtime';
import { extractMermaidCodeFromMarkdown } from '../engine/markdownBlocks';

export { extractMermaidCodeFromMarkdown };

interface ParsedNode {
  readonly id: string;
  label: string;
  shape: 'rect' | 'round' | 'diamond' | 'circle';
}

interface ParsedEdge {
  readonly from: string;
  readonly to: string;
  readonly label: string;
  readonly dashed: boolean;
}

type MermaidDiagramParsed =
  | {
      readonly kind: 'graph';
      readonly direction: 'TD' | 'LR';
      readonly nodes: readonly ParsedNode[];
      readonly edges: readonly ParsedEdge[];
    }
  | {
      readonly kind: 'sequence';
      readonly participants: readonly string[];
      readonly messages: ReadonlyArray<{
        readonly from: string;
        readonly to: string;
        readonly text: string;
        readonly dashed: boolean;
      }>;
    };

function parseNodeToken(raw: string): ParsedNode {
  let s = raw.trim();
  // Normalize numbered or labeled prefix typos like `1: [phi*H4]` -> `n1[phi*H4]`
  const prefixColon = /^(\d+|[A-Za-z0-9_.*+-]+)\s*:\s*([\[({].*)$/.exec(s);
  if (prefixColon) {
    s = `${prefixColon[1]}${prefixColon[2]}`;
  }
  const diamond = s.match(/^([A-Za-z0-9_.*+-]+)\s*\{\s*(.+?)\s*\}$/);
  if (diamond) return { id: diamond[1], label: diamond[2].replace(/^["']|["']$/g, ''), shape: 'diamond' };
  const circle = s.match(/^([A-Za-z0-9_.*+-]+)\s*\(\(\s*(.+?)\s*\)\)$/);
  if (circle) return { id: circle[1], label: circle[2].replace(/^["']|["']$/g, ''), shape: 'circle' };
  const round = s.match(/^([A-Za-z0-9_.*+-]+)\s*\(\s*(.+?)\s*\)$/);
  if (round) return { id: round[1], label: round[2].replace(/^["']|["']$/g, ''), shape: 'round' };
  const rect = s.match(/^([A-Za-z0-9_.*+-]+)\s*\[\s*(.+?)\s*\]$/);
  if (rect) return { id: rect[1], label: rect[2].replace(/^["']|["']$/g, ''), shape: 'rect' };
  const stripped = s.replace(/^[\[\]()]+|[\[\]()]+$/g, '').trim();
  const cleanId = (stripped.split(/[\s[{(-]/)[0] || s).replace(/^[\[\]()]+|[\[\]()]+$/g, '');
  const cleanLabel = (stripped || cleanId).replace(/:$/, '');
  return { id: cleanId || s, label: cleanLabel || cleanId || s, shape: 'rect' };
}

function parseMermaid(rawCode: string): MermaidDiagramParsed | null {
  const lines = rawCode
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('%%'));
  if (lines.length === 0) return null;

  const header = lines[0].toLowerCase();
  if (header.startsWith('sequencediagram')) {
    const participants: string[] = [];
    const ensureParticipant = (p: string) => {
      const clean = p.trim();
      if (clean && !participants.includes(clean)) participants.push(clean);
    };
    const messages: Array<{ from: string; to: string; text: string; dashed: boolean }> = [];
    for (let i = 1; i < lines.length; i++) {
      const line = lines[i];
      const partDecl = line.match(/^participant\s+([A-Za-z0-9_.-]+)(?:\s+as\s+(.+))?$/i);
      if (partDecl) {
        ensureParticipant(partDecl[1]);
        continue;
      }
      const msgMatch = line.match(
        /^([A-Za-z0-9_.-]+)\s*(--?>>?|--?>)\s*([A-Za-z0-9_.-]+)\s*:\s*(.*)$/
      );
      if (msgMatch) {
        const [, from, arrow, to, text] = msgMatch;
        ensureParticipant(from);
        ensureParticipant(to);
        messages.push({
          from,
          to,
          text: text.trim(),
          dashed: arrow.startsWith('--'),
        });
      }
    }
    if (messages.length === 0) return null;
    return { kind: 'sequence', participants, messages };
  }

  const isState = header.startsWith('statediagram');
  const isGraph = header.startsWith('flowchart') || header.startsWith('graph') || isState;
  if (!isGraph) return null;

  const direction: 'TD' | 'LR' = /\bLR\b|\bRL\b/i.test(lines[0]) ? 'LR' : 'TD';
  const nodeMap = new Map<string, ParsedNode>();
  const edges: ParsedEdge[] = [];

  const upsertNode = (n: ParsedNode) => {
    const prev = nodeMap.get(n.id);
    if (!prev) {
      nodeMap.set(n.id, n);
    } else if (n.label !== n.id && prev.label === prev.id) {
      nodeMap.set(n.id, n);
    }
  };

  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    if (
      line.startsWith('subgraph') ||
      line === 'end' ||
      line.startsWith('classDef') ||
      line.startsWith('style ')
    ) {
      continue;
    }
    const cleanLine = line.replace(/;\s*$/, '').trim();
    if (!cleanLine) continue;
    // Edge formats (including chained edges & ->> fallback): A -->|label| B --> C  OR  E8 ->> H4 : +
    const arrowTokenRe = /\s*(--?>>?|-.->|==>|--\s+[^-]+\s+-->)(?:\s*\|([^|]+)\|)?\s*/g;
    const arrowMatches = Array.from(cleanLine.matchAll(arrowTokenRe));
    if (arrowMatches.length > 0) {
      for (let k = 0; k < arrowMatches.length; k++) {
        const am = arrowMatches[k];
        const leftStart = k === 0 ? 0 : (arrowMatches[k - 1].index ?? 0) + arrowMatches[k - 1][0].length;
        const leftRaw = cleanLine.slice(leftStart, am.index).trim();
        const rightStart = (am.index ?? 0) + am[0].length;
        const rightEnd = k + 1 < arrowMatches.length ? (arrowMatches[k + 1].index ?? cleanLine.length) : cleanLine.length;
        let rightRaw = cleanLine.slice(rightStart, rightEnd).trim();
        let colonLabel = '';
        if (k === arrowMatches.length - 1) {
          const colonMatch = /^(.+?)\s*:\s*([^\]\)}]+)$/.exec(rightRaw);
          if (colonMatch) {
            rightRaw = colonMatch[1].trim();
            colonLabel = colonMatch[2].trim();
          }
        }
        if (!leftRaw || !rightRaw) continue;
        const left = parseNodeToken(leftRaw);
        const right = parseNodeToken(rightRaw);
        upsertNode(left);
        upsertNode(right);
        let label = (am[2] || colonLabel || '').trim();
        if (!label && am[1].startsWith('-- ') && am[1].endsWith(' -->')) {
          label = am[1].slice(3, -4).trim();
        }
        edges.push({
          from: left.id,
          to: right.id,
          label,
          dashed: am[1].includes('.'),
        });
      }
    } else {
      const solo = parseNodeToken(cleanLine);
      if (solo.id && solo.label !== solo.id) {
        upsertNode(solo);
      }
    }
  }

  if (edges.length === 0 && nodeMap.size === 0) return null;
  return {
    kind: 'graph',
    direction,
    nodes: Array.from(nodeMap.values()),
    edges,
  };
}

export function MermaidDiagramCard({
  code,
  hideZoom = false,
}: {
  code: string;
  hideZoom?: boolean;
}) {
  const [showSource, setShowSource] = useState(false);
  const [zoomPct, setZoomPct] = useState(100);
  const [copiedSvg, setCopiedSvg] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const rawUid = useId().replace(/[^a-zA-Z0-9_-]/g, '');
  const svgUid = `mmd-${rawUid || 'diag'}`;
  const parsed = useMemo(() => parseMermaid(code), [code]);

  if (!parsed || showSource) {
    return (
      <div className="overflow-hidden rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)]">
        <div className="flex items-center justify-between border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] px-3 py-1.5 text-[11px] text-[var(--studio-text-secondary)]">
          <span className="flex items-center gap-1.5 font-mono text-[var(--studio-accent-text)]">
            <Workflow className="h-3.5 w-3.5 text-[var(--studio-accent)]" />
            <span>mermaid</span>
          </span>
          {parsed && (
            <button
              type="button"
              onClick={() => setShowSource(false)}
              className="flex items-center gap-1 rounded px-2 py-0.5 text-[10.5px] text-[var(--studio-accent-text)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
            >
              <Eye className="h-3 w-3" />
              <span>Diagram</span>
            </button>
          )}
        </div>
        <pre className="studio-code-well overflow-x-auto px-3.5 py-2.5 font-mono text-[12px] leading-relaxed text-[#E2E8F5]">
          <code>{code}</code>
        </pre>
      </div>
    );
  }

  const renderToolbarControls = () => (
    <div className="flex items-center gap-1">
      {!hideZoom && (
        <div className="inline-flex items-center rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-0.5">
          <button
            type="button"
            onClick={() => setZoomPct((z) => Math.max(75, z - 25))}
            aria-label="Zoom out Mermaid diagram"
            title="Zoom out"
            className="rounded p-1 text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)] cursor-pointer"
          >
            <Minus className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => setZoomPct(100)}
            title="Reset zoom (100%)"
            className="px-1.5 font-mono text-[10px] tabular-nums text-[var(--studio-text-primary)] hover:opacity-80 cursor-pointer"
          >
            {zoomPct}%
          </button>
          <button
            type="button"
            onClick={() => setZoomPct((z) => Math.min(200, z + 25))}
            aria-label="Zoom in Mermaid diagram"
            title="Zoom in"
            className="rounded p-1 text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)] cursor-pointer"
          >
            <Plus className="h-3 w-3" />
          </button>
        </div>
      )}
      <button
        type="button"
        onClick={() => {
          const xml = svgRef.current?.outerHTML;
          if (!xml) return;
          navigator.clipboard?.writeText(xml).catch(() => {});
          setCopiedSvg(true);
          window.setTimeout(() => setCopiedSvg(false), 1500);
        }}
        className="flex items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
      >
        {copiedSvg ? (
          <Check className="h-3 w-3 text-[var(--studio-success)]" />
        ) : (
          <Copy className="h-3 w-3" />
        )}
        <span>{copiedSvg ? 'Copied' : 'SVG'}</span>
      </button>
      <button
        type="button"
        onClick={() => setShowSource(true)}
        className="flex items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
      >
        <Code2 className="h-3 w-3" />
        <span>Source</span>
      </button>
    </div>
  );

  if (parsed.kind === 'sequence') {
    const colW = 140;
    const padX = 72;
    const width = Math.max(360, parsed.participants.length * colW + padX);
    const height = Math.max(180, 96 + parsed.messages.length * 46);
    const xOf = (id: string) => {
      const idx = Math.max(0, parsed.participants.indexOf(id));
      return padX * 0.5 + colW * (idx + 0.5);
    };

    return (
      <div className="studio-glass-card overflow-hidden rounded-xl border border-[var(--studio-border)]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] px-3 py-1.5 text-[11px]">
          <span className="flex items-center gap-1.5 font-mono text-[var(--studio-accent-text)]">
            <Workflow className="h-3.5 w-3.5 text-[var(--studio-accent)]" />
            <span>Mermaid Sequence</span>
          </span>
          {renderToolbarControls()}
        </div>
        <div className="studio-code-well overflow-x-auto p-3.5">
          <svg
            ref={svgRef}
            xmlns="http://www.w3.org/2000/svg"
            viewBox={`0 0 ${width} ${height}`}
            style={{ width: `${Math.round(width * (zoomPct / 100))}px` }}
            className="mx-auto h-auto max-w-none"
            role="img"
            aria-label="Mermaid sequence diagram"
          >
            <defs>
              <marker
                id={`${svgUid}-seq-arrow`}
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#7DD3FC" />
              </marker>
            </defs>
            {parsed.participants.map((p) => {
              const x = xOf(p);
              return (
                <g key={p}>
                  <line
                    x1={x}
                    y1={42}
                    x2={x}
                    y2={height - 16}
                    stroke="#28354D"
                    strokeDasharray="4 4"
                    strokeWidth="1.2"
                  />
                  <rect
                    x={x - 52}
                    y={12}
                    width={104}
                    height={28}
                    rx={8}
                    fill="#111827"
                    stroke="#38BDF8"
                    strokeOpacity="0.45"
                  />
                  <text
                    x={x}
                    y={30}
                    textAnchor="middle"
                    fill="#E5ECF8"
                    fontSize="11"
                    fontFamily="ui-monospace, monospace"
                  >
                    {p.slice(0, 14)}
                  </text>
                </g>
              );
            })}
            {parsed.messages.map((msg, idx) => {
              const y = 72 + idx * 44;
              const x1 = xOf(msg.from);
              const x2 = xOf(msg.to);
              const same = x1 === x2;
              return (
                <g key={idx}>
                  {same ? (
                    <path
                      d={`M ${x1} ${y} C ${x1 + 38} ${y}, ${x1 + 38} ${y + 18}, ${x1 + 2} ${y + 18}`}
                      fill="none"
                      stroke="#7DD3FC"
                      strokeWidth="1.5"
                      markerEnd={`url(#${svgUid}-seq-arrow)`}
                    />
                  ) : (
                    <line
                      x1={x1}
                      y1={y}
                      x2={x2}
                      y2={y}
                      stroke="#7DD3FC"
                      strokeDasharray={msg.dashed ? '5 4' : undefined}
                      strokeWidth="1.5"
                      markerEnd={`url(#${svgUid}-seq-arrow)`}
                    />
                  )}
                  <text
                    x={(x1 + x2) / 2 + (same ? 22 : 0)}
                    y={y - 6}
                    textAnchor="middle"
                    fill="#C9D5EA"
                    fontSize="10.5"
                    fontFamily="ui-sans-serif, system-ui, sans-serif"
                  >
                    {msg.text.slice(0, 32)}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>
    );
  }

  // Layered layout for flowcharts & state diagrams
  const layerMap = new Map<string, number>();
  for (const n of parsed.nodes) layerMap.set(n.id, 0);
  for (let pass = 0; pass < parsed.nodes.length; pass++) {
    for (const e of parsed.edges) {
      if (e.from === e.to) continue;
      const fromL = layerMap.get(e.from) ?? 0;
      const toL = layerMap.get(e.to) ?? 0;
      if (toL <= fromL) layerMap.set(e.to, Math.min(parsed.nodes.length, fromL + 1));
    }
  }

  const levels = new Map<number, ParsedNode[]>();
  for (const n of parsed.nodes) {
    const lv = layerMap.get(n.id) ?? 0;
    const arr = levels.get(lv) ?? [];
    arr.push(n);
    levels.set(lv, arr);
  }

  const maxLevel = Math.max(0, ...Array.from(levels.keys()));
  const maxLabelLen = parsed.nodes.reduce((m, n) => Math.max(m, n.label.length), 14);
  const nodeW = Math.max(150, Math.min(248, Math.round(maxLabelLen * 6.4 + 28)));
  const nodeH = 40;
  const gapX = 34;
  const gapY = 52;
  const coords = new Map<string, { x: number; y: number }>();

  let maxCols = 1;
  for (const arr of levels.values()) maxCols = Math.max(maxCols, arr.length);

  if (parsed.direction === 'LR') {
    const totalH = Math.max(120, maxCols * (nodeH + 28) + 28);
    for (let lv = 0; lv <= maxLevel; lv++) {
      const arr = levels.get(lv) ?? [];
      const colStart = (totalH - arr.length * (nodeH + 24) + 24) / 2;
      arr.forEach((n, idx) => {
        coords.set(n.id, {
          x: 24 + lv * (nodeW + gapX) + nodeW / 2,
          y: colStart + idx * (nodeH + 24) + nodeH / 2,
        });
      });
    }
  } else {
    const totalW = Math.max(320, maxCols * (nodeW + 24) + 32);
    for (let lv = 0; lv <= maxLevel; lv++) {
      const arr = levels.get(lv) ?? [];
      const rowW = arr.length * nodeW + Math.max(0, arr.length - 1) * 24;
      const rowStart = (totalW - rowW) / 2;
      arr.forEach((n, idx) => {
        coords.set(n.id, {
          x: rowStart + idx * (nodeW + 24) + nodeW / 2,
          y: 22 + lv * (nodeH + gapY) + nodeH / 2,
        });
      });
    }
  }

  const svgWidth =
    parsed.direction === 'LR'
      ? Math.max(360, (maxLevel + 1) * (nodeW + gapX) + 24)
      : Math.max(320, maxCols * (nodeW + 24) + 32);
  const svgHeight =
    parsed.direction === 'LR'
      ? Math.max(140, maxCols * (nodeH + 28) + 28)
      : Math.max(140, (maxLevel + 1) * (nodeH + gapY) + 12);

  return (
    <div className="studio-glass-card overflow-hidden rounded-xl border border-[var(--studio-border)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] px-3 py-1.5 text-[11px]">
        <span className="flex items-center gap-1.5 font-mono text-[var(--studio-accent-text)]">
          <Workflow className="h-3.5 w-3.5 text-[var(--studio-accent)]" />
          <span>Mermaid Diagram</span>
        </span>
        {renderToolbarControls()}
      </div>
      <div className="studio-code-well overflow-x-auto p-3.5">
        <svg
          ref={svgRef}
          xmlns="http://www.w3.org/2000/svg"
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          style={{
            width: zoomPct === 100 ? '100%' : `${Math.round(svgWidth * (zoomPct / 100))}px`,
          }}
          className="mx-auto h-auto max-w-none"
          role="img"
          aria-label="Mermaid flowchart diagram"
        >
          <defs>
            <linearGradient id={`${svgUid}-node-fill`} x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor="#162033" />
              <stop offset="100%" stopColor="#0C111C" />
            </linearGradient>
            <linearGradient id={`${svgUid}-diamond-fill`} x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor="#102724" />
              <stop offset="100%" stopColor="#091514" />
            </linearGradient>
            <filter id={`${svgUid}-shadow`} x="-10%" y="-15%" width="120%" height="140%">
              <feDropShadow dx="0" dy="3" stdDeviation="3.5" floodColor="#020408" floodOpacity="0.65" />
            </filter>
            <marker
              id={`${svgUid}-arrow`}
              viewBox="0 0 10 10"
              refX="8.5"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#7DD3FC" />
            </marker>
          </defs>
          {parsed.edges.map((edge, idx) => {
            const p1 = coords.get(edge.from);
            const p2 = coords.get(edge.to);
            if (!p1 || !p2) return null;
            const x1 = parsed.direction === 'LR' ? p1.x + nodeW / 2 : p1.x;
            const y1 = parsed.direction === 'LR' ? p1.y : p1.y + nodeH / 2;
            const x2 = parsed.direction === 'LR' ? p2.x - nodeW / 2 : p2.x;
            const y2 = parsed.direction === 'LR' ? p2.y : p2.y - nodeH / 2;
            const mx = (x1 + x2) / 2;
            const my = (y1 + y2) / 2;
            const curveD =
              parsed.direction === 'LR'
                ? `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`
                : `M ${x1} ${y1} C ${x1} ${my}, ${x2} ${my}, ${x2} ${y2}`;
            return (
              <g key={idx}>
                <path
                  d={curveD}
                  fill="none"
                  stroke="#5F92D9"
                  strokeOpacity="0.82"
                  strokeWidth="1.6"
                  strokeDasharray={edge.dashed ? '4 4' : undefined}
                  markerEnd={`url(#${svgUid}-arrow)`}
                />
                {edge.label && (
                  <g>
                    <rect
                      x={mx - Math.min(48, edge.label.length * 3.4 + 7)}
                      y={my - 9}
                      width={Math.min(96, edge.label.length * 6.8 + 14)}
                      height={18}
                      rx={9}
                      fill="#0C1220"
                      stroke="#38BDF8"
                      strokeOpacity="0.24"
                      strokeWidth="0.9"
                    />
                    <text
                      x={mx}
                      y={my + 3.2}
                      textAnchor="middle"
                      fill="#BAE6FD"
                      fontSize="9.5"
                      fontFamily="var(--font-mono), ui-monospace, monospace"
                    >
                      {edge.label.slice(0, 16)}
                    </text>
                  </g>
                )}
              </g>
            );
          })}
          {parsed.nodes.map((node) => {
            const pos = coords.get(node.id);
            if (!pos) return null;
            const rx = node.shape === 'round' || node.shape === 'circle' ? 20 : 10;
            const isDiamond = node.shape === 'diamond';
            return (
              <g key={node.id} filter={`url(#${svgUid}-shadow)`}>
                <rect
                  x={pos.x - nodeW / 2}
                  y={pos.y - nodeH / 2}
                  width={nodeW}
                  height={nodeH}
                  rx={rx}
                  fill={`url(#${svgUid}-${isDiamond ? 'diamond' : 'node'}-fill)`}
                  stroke={isDiamond ? '#34D399' : '#38BDF8'}
                  strokeOpacity="0.34"
                  strokeWidth="1.15"
                />
                <text
                  x={pos.x}
                  y={pos.y + 4}
                  textAnchor="middle"
                  fill="#EDF2FB"
                  fontSize="11.2"
                  fontWeight="500"
                  fontFamily="var(--font-sans), system-ui, sans-serif"
                >
                  {node.label.length > 36 ? `${node.label.slice(0, 34)}…` : node.label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

type PreviewViewport = 'desktop' | 'tablet' | 'mobile';

function injectPreviewConsoleShim(html: string, previewId: string): string {
  const shim = `<script>(function(){try{var id=${JSON.stringify(previewId)};var post=function(msg){try{window.parent.postMessage({source:'uor-preview-console',previewId:id,level:'error',message:String(msg).slice(0,400)},'*');}catch(_){}};var origErr=console.error;console.error=function(){try{var s=Array.prototype.map.call(arguments,function(a){return typeof a==='string'?a:JSON.stringify(a);}).join(' ');post(s);}catch(_){}return origErr.apply(console,arguments);};window.addEventListener('error',function(e){post((e.message||'Script error')+(e.lineno?' (L'+e.lineno+')':''));});window.addEventListener('unhandledrejection',function(e){var r=e&&e.reason;post('Unhandled rejection: '+(r&&r.message?r.message:String(r)));});}catch(_){}})();</script>`;
  if (/<head\b[^>]*>/i.test(html)) {
    return html.replace(/<head\b[^>]*>/i, (m) => `${m}${shim}`);
  }
  if (/<body\b[^>]*>/i.test(html)) {
    return html.replace(/<body\b[^>]*>/i, (m) => `${shim}${m}`);
  }
  return `${shim}${html}`;
}

function buildSandboxedDocument(rawCode: string, isSvg: boolean, previewId?: string): string {
  if (isSvg || /^\s*(?:<\?xml[\s\S]{0,400}?)?(?:<!doctype\s+svg[\s\S]{0,400}?)?<svg\b/i.test(rawCode)) {
    return `<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;height:100%;background:#090B10;color:#E6E8EC;display:flex;align-items:center;justify-content:center;font-family:system-ui,sans-serif;}svg{max-width:100%;max-height:100%;width:auto;height:auto;border-radius:8px;}</style></head><body>${rawCode}</body></html>`;
  }
  const baseDoc =
    /<html[\s>]/i.test(rawCode) || /<!doctype/i.test(rawCode)
      ? rawCode
      : `<!doctype html><html><head><meta charset="utf-8"><style>body{margin:0;padding:16px;background:#090B10;color:#E6E8EC;font-family:system-ui,-apple-system,sans-serif;}</style></head><body>${rawCode}</body></html>`;
  return previewId ? injectPreviewConsoleShim(baseDoc, previewId) : baseDoc;
}

export function HtmlSandboxPreviewCard({
  code,
  title = 'HTML Preview',
  heightClass = 'h-64',
  onFixPreviewError,
}: {
  code: string;
  title?: string;
  heightClass?: string;
  onFixPreviewError?: (payload: { title: string; errors: readonly string[] }) => void;
}) {
  const previewId = useId();
  const [showSource, setShowSource] = useState(false);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [viewport, setViewport] = useState<PreviewViewport>('desktop');
  const [consoleErrors, setConsoleErrors] = useState<string[]>([]);
  const isSvg = title.toLowerCase().includes('svg');
  const srcDoc = useMemo(
    () => buildSandboxedDocument(code, isSvg, previewId),
    [code, isSvg, previewId]
  );

  useEffect(() => {
    setConsoleErrors([]);
  }, [code, reloadNonce]);

  useEffect(() => {
    const onMessage = (ev: MessageEvent) => {
      const data = ev.data as {
        source?: string;
        previewId?: string;
        level?: string;
        message?: string;
      } | null;
      if (
        !data ||
        data.source !== 'uor-preview-console' ||
        data.previewId !== previewId ||
        typeof data.message !== 'string'
      ) {
        return;
      }
      const msg = data.message.trim();
      if (!msg) return;
      setConsoleErrors((prev) => (prev.includes(msg) ? prev : [...prev.slice(-11), msg]));
    };
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, [previewId]);

  const viewportWidthClass =
    viewport === 'mobile'
      ? 'mx-auto w-[390px] max-w-full border-x border-white/[0.1] shadow-[0_0_32px_rgba(0,0,0,0.45)]'
      : viewport === 'tablet'
        ? 'mx-auto w-[768px] max-w-full border-x border-white/[0.1] shadow-[0_0_32px_rgba(0,0,0,0.45)]'
        : 'w-full';

  return (
    <div className="studio-glass-card overflow-hidden rounded-xl border border-[var(--studio-border)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] px-3 py-1.5 text-[11px] text-[var(--studio-text-secondary)]">
        <span className="flex min-w-0 items-center gap-1.5 font-mono text-[var(--studio-success)]">
          <Globe className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate">{title}</span>
        </span>
        <div className="flex items-center gap-1">
          {!showSource && (
            <div
              role="group"
              aria-label="Preview viewport width"
              className="mr-1 flex items-center rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-0.5"
            >
              <button
                type="button"
                data-testid="preview-viewport-desktop"
                aria-pressed={viewport === 'desktop'}
                onClick={() => setViewport('desktop')}
                title="Desktop viewport (100%)"
                className={`rounded p-0.5 transition-colors cursor-pointer ${
                  viewport === 'desktop'
                    ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                    : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                <Monitor className="h-3 w-3" />
              </button>
              <button
                type="button"
                data-testid="preview-viewport-tablet"
                aria-pressed={viewport === 'tablet'}
                onClick={() => setViewport('tablet')}
                title="Tablet viewport (768px)"
                className={`rounded p-0.5 transition-colors cursor-pointer ${
                  viewport === 'tablet'
                    ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                    : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                <Tablet className="h-3 w-3" />
              </button>
              <button
                type="button"
                data-testid="preview-viewport-mobile"
                aria-pressed={viewport === 'mobile'}
                onClick={() => setViewport('mobile')}
                title="Mobile viewport (390px)"
                className={`rounded p-0.5 transition-colors cursor-pointer ${
                  viewport === 'mobile'
                    ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                    : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                <Smartphone className="h-3 w-3" />
              </button>
            </div>
          )}
          {!showSource && (
            <button
              type="button"
              onClick={() => setReloadNonce((n) => n + 1)}
              title="Reload preview"
              className="rounded p-1 text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
            >
              <RefreshCw className="h-3 w-3" />
            </button>
          )}
          <button
            type="button"
            onClick={() => setShowSource((v) => !v)}
            className="flex items-center gap-1 rounded px-2 py-0.5 text-[10.5px] text-[var(--studio-text-secondary)] hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
          >
            {showSource ? <Eye className="h-3 w-3" /> : <Code2 className="h-3 w-3" />}
            <span>{showSource ? 'Preview' : 'Code'}</span>
          </button>
        </div>
      </div>
      {consoleErrors.length > 0 && !showSource && (
        <div
          data-testid="preview-console-errors"
          className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] px-3 py-1.5 text-[11px] text-[var(--studio-danger)]"
        >
          <span className="flex min-w-0 flex-1 items-center gap-1.5 truncate font-mono">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span className="truncate">
              {consoleErrors.length} runtime error{consoleErrors.length === 1 ? '' : 's'}:{' '}
              {consoleErrors[consoleErrors.length - 1]}
            </span>
          </span>
          <div className="flex shrink-0 items-center gap-1.5">
            {onFixPreviewError && (
              <button
                type="button"
                data-testid="preview-fix-error-btn"
                onClick={() => onFixPreviewError({ title, errors: consoleErrors })}
                className="flex items-center gap-1 rounded-md border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--studio-accent-text)] hover:brightness-110 cursor-pointer"
              >
                <Sparkles className="h-3 w-3" />
                <span>Fix with Agent</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => setConsoleErrors([])}
              aria-label="Clear preview console errors"
              className="rounded p-0.5 hover:bg-[var(--studio-bg-hover)] cursor-pointer"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        </div>
      )}
      {showSource ? (
        <pre className="studio-code-well max-h-64 overflow-auto px-3.5 py-2.5 font-mono text-[12px] leading-relaxed text-[#E2E8F5]">
          <code>{code}</code>
        </pre>
      ) : (
        <div className="studio-code-well w-full overflow-x-auto">
          <iframe
            key={reloadNonce}
            title={title}
            sandbox="allow-scripts"
            srcDoc={srcDoc}
            className={`block border-0 bg-[#090B10] ${viewportWidthClass} ${heightClass}`}
          />
        </div>
      )}
    </div>
  );
}

function inlineRelativeWorkspaceAssets(html: string, files: readonly WorkspaceFile[]): string {
  const byPath = new Map<string, string>();
  for (const f of files) {
    byPath.set(f.path.replace(/^\.?\//, ''), f.content);
  }
  let out = html.replace(
    /<link\b[^>]*rel=["']stylesheet["'][^>]*href=["']([^"']+)["'][^>]*>/gi,
    (tag, href: string) => {
      const clean = href.replace(/^\.?\//, '');
      const css = byPath.get(clean);
      return css !== undefined ? `<style>\n${css}\n</style>` : tag;
    }
  );
  out = out.replace(
    /<script\b[^>]*src=["']([^"']+)["'][^>]*>\s*<\/script>/gi,
    (tag, src: string) => {
      const clean = src.replace(/^\.?\//, '');
      const js = byPath.get(clean);
      return js !== undefined ? `<script>\n${js}\n</script>` : tag;
    }
  );
  return out;
}

export function WorkspacePreviewPane({
  files,
  onFixPreviewError,
}: {
  files: readonly WorkspaceFile[];
  onFixPreviewError?: (payload: { title: string; errors: readonly string[] }) => void;
}) {
  const previewId = useId();
  const previewableFiles = useMemo(
    () => files.filter((f) => /\.(html?|svg)$/i.test(f.path)),
    [files]
  );
  const [selectedPath, setSelectedPath] = useState<string>('');
  const [reloadNonce, setReloadNonce] = useState(0);
  const [viewport, setViewport] = useState<PreviewViewport>('desktop');
  const [consoleErrors, setConsoleErrors] = useState<string[]>([]);

  const active =
    previewableFiles.find((f) => f.path === selectedPath) ?? previewableFiles[0] ?? null;

  const srcDoc = useMemo(() => {
    if (!active) return '';
    if (/\.svg$/i.test(active.path)) {
      return buildSandboxedDocument(active.content, true, previewId);
    }
    const inlined = inlineRelativeWorkspaceAssets(active.content, files);
    return buildSandboxedDocument(inlined, false, previewId);
  }, [active, files, previewId]);

  useEffect(() => {
    setConsoleErrors([]);
  }, [active?.path, active?.content, reloadNonce]);

  useEffect(() => {
    const onMessage = (ev: MessageEvent) => {
      const data = ev.data as {
        source?: string;
        previewId?: string;
        message?: string;
      } | null;
      if (
        !data ||
        data.source !== 'uor-preview-console' ||
        data.previewId !== previewId ||
        typeof data.message !== 'string'
      ) {
        return;
      }
      const msg = data.message.trim();
      if (!msg) return;
      setConsoleErrors((prev) => (prev.includes(msg) ? prev : [...prev.slice(-11), msg]));
    };
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, [previewId]);

  if (!active) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-2.5 p-6 text-center">
        <Globe className="h-5 w-5 text-[var(--studio-text-muted)]" />
        <div className="text-xs font-medium text-[var(--studio-text-primary)]">
          No HTML or SVG previews yet
        </div>
        <p className="max-w-[240px] text-[11px] leading-relaxed text-[var(--studio-text-muted)]">
          Any <span className="font-mono text-[var(--studio-accent-text)]">.html</span> or{' '}
          <span className="font-mono text-[var(--studio-accent-text)]">.svg</span> file created by
          the Agent or Linux VM in your workspace renders safely right here.
        </p>
      </div>
    );
  }

  const viewportWidthClass =
    viewport === 'mobile'
      ? 'mx-auto w-[390px] max-w-full border-x border-white/[0.1]'
      : viewport === 'tablet'
        ? 'mx-auto w-[768px] max-w-full border-x border-white/[0.1]'
        : 'w-full';

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] px-3 py-1.5">
        <select
          aria-label="Preview workspace file"
          value={active.path}
          onChange={(e) => setSelectedPath(e.target.value)}
          className="min-w-0 flex-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2 py-1 font-mono text-[11px] text-[var(--studio-text-primary)] focus:border-[var(--studio-accent-border)] focus:outline-none"
        >
          {previewableFiles.map((f) => (
            <option key={f.path} value={f.path}>
              {f.path}
            </option>
          ))}
        </select>
        <div className="flex shrink-0 items-center gap-0.5 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-0.5">
          <button
            type="button"
            onClick={() => setViewport('desktop')}
            title="Desktop viewport"
            className={`rounded p-0.5 cursor-pointer ${
              viewport === 'desktop'
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            <Monitor className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => setViewport('tablet')}
            title="Tablet viewport (768px)"
            className={`rounded p-0.5 cursor-pointer ${
              viewport === 'tablet'
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            <Tablet className="h-3 w-3" />
          </button>
          <button
            type="button"
            onClick={() => setViewport('mobile')}
            title="Mobile viewport (390px)"
            className={`rounded p-0.5 cursor-pointer ${
              viewport === 'mobile'
                ? 'bg-[var(--studio-bg-active)] text-[var(--studio-text-primary)]'
                : 'text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)]'
            }`}
          >
            <Smartphone className="h-3 w-3" />
          </button>
        </div>
        <button
          type="button"
          onClick={() => setReloadNonce((n) => n + 1)}
          title="Refresh workspace preview"
          className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] text-[var(--studio-text-secondary)] hover:text-[var(--studio-text-primary)] cursor-pointer"
        >
          <RefreshCw className="h-3 w-3" />
        </button>
      </div>
      {consoleErrors.length > 0 && (
        <div
          data-testid="workspace-preview-console-errors"
          className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--studio-danger-border)] bg-[var(--studio-danger-soft)] px-3 py-1.5 text-[11px] text-[var(--studio-danger)]"
        >
          <span className="flex min-w-0 flex-1 items-center gap-1.5 truncate font-mono">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span className="truncate">{consoleErrors[consoleErrors.length - 1]}</span>
          </span>
          {onFixPreviewError && (
            <button
              type="button"
              onClick={() => onFixPreviewError({ title: active.path, errors: consoleErrors })}
              className="flex shrink-0 items-center gap-1 rounded-md border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--studio-accent-text)] hover:brightness-110 cursor-pointer"
            >
              <Sparkles className="h-3 w-3" />
              <span>Fix</span>
            </button>
          )}
        </div>
      )}
      <div className="studio-code-well min-h-0 flex-1 overflow-auto">
        <iframe
          key={`${active.path}-${reloadNonce}`}
          title={`Workspace preview: ${active.path}`}
          sandbox="allow-scripts"
          srcDoc={srcDoc}
          className={`block h-full min-h-[280px] border-0 bg-[#090B10] ${viewportWidthClass}`}
        />
      </div>
    </div>
  );
}
