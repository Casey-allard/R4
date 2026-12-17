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
      className="studio-fade-in fixed inset-0 z-[55] flex items-center justify-center bg-[var(--studio-scrim)] p-3 backdrop-blur-xl backdrop-saturate-150 sm:p-6"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="studio-modal-in studio-glass-modal flex max-h-[92vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-[var(--studio-border)]"
      >
        {/* Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] px-4 py-2.5 text-xs">
          <div className="min-w-0 truncate">
            <span className="font-semibold text-[var(--studio-text-primary)]">{visual.title}</span>
            <span className="ml-2 font-mono text-[11px] text-[var(--studio-text-muted)]">
              {visual.name}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            <div className="flex items-center rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-0.5">
              <button
                type="button"
                aria-label="Zoom out"
                title="Zoom Out (-)"
                onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.2).toFixed(2))))}
                className="rounded-md p-1 text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] active:scale-95 cursor-pointer"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <span className="min-w-[44px] text-center font-mono text-[11px] tabular-nums text-[var(--studio-text-primary)]">
                {Math.round(zoom * 100)}%
              </span>
              <button
                type="button"
                aria-label="Zoom in"
                title="Zoom In (+)"
                data-testid="lightbox-zoom-in-btn"
                onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.2).toFixed(2))))}
                className="rounded-md p-1 text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] active:scale-95 cursor-pointer"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                aria-label="Reset zoom"
                title="Reset Zoom (0)"
                onClick={() => setZoom(1)}
                className="rounded-md p-1 text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] active:scale-95 cursor-pointer"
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
              className="flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-[11px] text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] active:scale-95 cursor-pointer"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-[var(--studio-success)]" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>

            <button
              type="button"
              onClick={handleDownload}
              className="flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-[11px] text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] active:scale-95 cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Download</span>
            </button>

            <button
              type="button"
              aria-label="Close preview"
              data-testid="lightbox-close-btn"
              onClick={onClose}
              className="ml-1 flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] text-[var(--studio-text-secondary)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] active:scale-95 cursor-pointer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Zoomable Canvas */}
        <div className="min-h-0 flex-1 overflow-auto p-4 sm:p-6">
          <div
            className="origin-top-left transition-transform duration-150 ease-out"
            style={{
              transform: `scale(${zoom})`,
              width: zoom < 1 ? `${Math.round(100 / zoom)}%` : '100%',
            }}
          >
            {visual.kind === 'mermaid' ? (
              <MermaidDiagramCard code={visual.content} hideZoom />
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
