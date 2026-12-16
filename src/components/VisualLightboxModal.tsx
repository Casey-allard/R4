import { useEffect, useState } from 'react';
import { Check, Copy, Download, RotateCcw, X, ZoomIn, ZoomOut } from 'lucide-react';
import type { ChatInlineVisual } from './CursorChatPanel';
import { HtmlSandboxPreviewCard, MermaidDiagramCard } from './ArtifactVisualRenderer';

interface VisualLightboxModalProps {
  readonly visual: ChatInlineVisual | null;
  readonly onClose: () => void;
}

export function VisualLightboxModal({ visual, onClose }: VisualLightboxModalProps) {
  const [zoom, setZoom] = useState(1);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setZoom(1);
    setCopied(false);
  }, [visual?.name, visual?.content]);

  useEffect(() => {
    if (!visual) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === '+' || e.key === '=') {
        setZoom((z) => Math.min(2.5, Number((z + 0.2).toFixed(2))));
      } else if (e.key === '-') {
        setZoom((z) => Math.max(0.5, Number((z - 0.2).toFixed(2))));
      } else if (e.key === '0') {
        setZoom(1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [visual, onClose]);

  if (!visual) return null;

  const handleDownload = () => {
    const mime =
      visual.kind === 'svg'
        ? 'image/svg+xml'
        : visual.kind === 'mermaid'
          ? 'text/plain'
          : 'text/html';
    const blob = new Blob([visual.content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download =
      visual.kind === 'mermaid' && !visual.name.endsWith('.mmd')
        ? `${visual.name.replace(/\.[^.]+$/, '')}.mmd`
        : visual.name;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Expanded preview: ${visual.title}`}
      data-testid="visual-lightbox-modal"
      onClick={onClose}
      className="studio-fade-in fixed inset-0 z-50 flex items-center justify-center bg-[#04060A]/86 p-3 backdrop-blur-2xl backdrop-saturate-150 sm:p-6"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="studio-modal-in flex max-h-[92vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-white/[0.11] bg-[#0A0D15]/92 shadow-[inset_0_1px_0_rgba(255,255,255,0.09),0_28px_80px_rgba(0,0,0,0.72)]"
      >
        {/* Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] bg-white/[0.025] px-4 py-2.5 text-xs">
          <div className="min-w-0 truncate">
            <span className="font-semibold text-white">{visual.title}</span>
            <span className="ml-2 font-mono text-[11px] text-[#7D879C]">{visual.name}</span>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            <div className="flex items-center rounded-lg border border-white/[0.08] bg-white/[0.03] p-0.5">
              <button
                type="button"
                aria-label="Zoom out"
                title="Zoom Out (-)"
                onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.2).toFixed(2))))}
                className="rounded-md p-1 text-[#9DA8BD] transition-colors hover:bg-white/[0.08] hover:text-white active:scale-95"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <span className="min-w-[44px] text-center font-mono text-[11px] tabular-nums text-[#DCE3F2]">
                {Math.round(zoom * 100)}%
              </span>
              <button
                type="button"
                aria-label="Zoom in"
                title="Zoom In (+)"
                data-testid="lightbox-zoom-in-btn"
                onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.2).toFixed(2))))}
                className="rounded-md p-1 text-[#9DA8BD] transition-colors hover:bg-white/[0.08] hover:text-white active:scale-95"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                aria-label="Reset zoom"
                title="Reset Zoom (0)"
                onClick={() => setZoom(1)}
                className="rounded-md p-1 text-[#9DA8BD] transition-colors hover:bg-white/[0.08] hover:text-white active:scale-95"
              >
                <RotateCcw className="h-3 w-3" />
              </button>
            </div>

            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(visual.content).catch(() => {});
                setCopied(true);
                setTimeout(() => setCopied(false), 1400);
              }}
              className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-white/[0.03] px-2.5 py-1 text-[11px] text-[#D0D8E8] transition-colors hover:bg-white/[0.08] hover:text-white active:scale-95"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-[#34D399]" /> : <Copy className="h-3.5 w-3.5" />}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>

            <button
              type="button"
              onClick={handleDownload}
              className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-white/[0.03] px-2.5 py-1 text-[11px] text-[#D0D8E8] transition-colors hover:bg-white/[0.08] hover:text-white active:scale-95"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Download</span>
            </button>

            <button
              type="button"
              aria-label="Close preview"
              data-testid="lightbox-close-btn"
              onClick={onClose}
              className="ml-1 flex h-7 w-7 items-center justify-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#9DA8BD] transition-colors hover:bg-white/[0.1] hover:text-white active:scale-95"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Zoomable Canvas */}
        <div className="min-h-0 flex-1 overflow-auto p-4 sm:p-6">
          <div
            className="mx-auto origin-top transition-transform duration-150 ease-out"
            style={{ transform: `scale(${zoom})` }}
          >
            {visual.kind === 'mermaid' ? (
              <MermaidDiagramCard code={visual.content} />
            ) : (
              <HtmlSandboxPreviewCard
                code={visual.content}
                title={visual.name}
                heightClass="h-[72vh]"
              />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
