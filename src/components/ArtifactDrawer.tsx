import { useEffect, useRef, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  Eye,
  FileCode2,
  FileText,
  MessageSquarePlus,
  Pencil,
  Play,
  RotateCcw,
  Save,
  Trash2,
  X,
} from 'lucide-react';
import { AgentArtifact } from '../engine/agentToolHarness';
import { parseMarkdownBlocks } from '../engine/markdownBlocks';
import { HtmlSandboxPreviewCard, MermaidDiagramCard } from './ArtifactVisualRenderer';
import { DisplayMathBlock, InlineMarkdownWithMath } from './MathMarkdown';

interface ArtifactDrawerProps {
  artifact: AgentArtifact | null;
  onClose: () => void;
  onSaveToWorkspace: (artifact: AgentArtifact) => void;
  onUpdateArtifact?: (id: string, nextContent: string) => void;
  onApproveAndExecute?: (artifact: AgentArtifact, comments: readonly string[]) => void;
  onRequestRevision?: (artifact: AgentArtifact, comments: readonly string[]) => void;
  embedded?: boolean;
}

const ARTIFACT_INLINE_CODE_CLASS =
  'rounded border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-1.5 py-0.5 font-mono text-[12px] text-[var(--studio-accent-text)]';

function renderInlineMarkdown(text: string) {
  return <InlineMarkdownWithMath text={text} codeClassName={ARTIFACT_INLINE_CODE_CLASS} />;
}

export function ArtifactDrawer({
  artifact,
  onClose,
  onSaveToWorkspace,
  onUpdateArtifact,
  onApproveAndExecute,
  onRequestRevision,
  embedded = false,
}: ArtifactDrawerProps) {
  const [copied, setCopied] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const [justSaved, setJustSaved] = useState(false);
  const [comments, setComments] = useState<string[]>([]);
  const [commentDraft, setCommentDraft] = useState('');
  const [showCommentBox, setShowCommentBox] = useState(false);
  const commentInputRef = useRef<HTMLInputElement | null>(null);

  const annotateBlock = (excerpt: string) => {
    const clean = excerpt.replace(/\s+/g, ' ').trim().slice(0, 42);
    const prefix = clean ? `[${clean}]: ` : '';
    setShowCommentBox(true);
    setCommentDraft((prev) => (prev.trim() ? prev : prefix));
    window.requestAnimationFrame(() => {
      commentInputRef.current?.focus();
    });
  };

  useEffect(() => {
    if (!artifact) return;
    setDraft(artifact.content);
    setIsEditing(false);
    setJustSaved(false);
    setComments([]);
    setCommentDraft('');
    setShowCommentBox(false);
  }, [artifact?.id, artifact?.content]);

  useEffect(() => {
    if (!artifact || embedded) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [artifact, embedded, onClose]);

  if (!artifact) return null;

  const activeContent = isEditing ? draft : artifact.content;
  const trimmedArtifact = activeContent.trimStart();
  const isRawSvgArtifact =
    artifact.name.toLowerCase().endsWith('.svg') ||
    /^(?:<\?xml[\s\S]{0,400}?)?(?:<!doctype\s+svg[\s\S]{0,400}?)?<svg\b/i.test(trimmedArtifact);
  const isRawHtmlArtifact =
    !isRawSvgArtifact &&
    (artifact.name.toLowerCase().endsWith('.html') ||
      /^<!doctype\s+html\b|^<html\b/i.test(trimmedArtifact));
  const blocks = parseMarkdownBlocks(activeContent);
  const isDirty = isEditing && draft !== artifact.content;
  const effectiveArtifact = isDirty ? { ...artifact, content: draft } : artifact;

  const handleSaveEdit = () => {
    if (!onUpdateArtifact) return;
    onUpdateArtifact(artifact.id, draft);
    setJustSaved(true);
    setIsEditing(false);
    window.setTimeout(() => setJustSaved(false), 1600);
  };

  const handleAddComment = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const cleaned = commentDraft.trim();
    if (!cleaned) return;
    setComments((prev) => [...prev, cleaned]);
    setCommentDraft('');
  };

  const pendingComments = commentDraft.trim()
    ? [...comments, commentDraft.trim()]
    : comments;

  const drawerBody = (
      <div
        className={
          embedded
            ? 'flex min-h-0 w-full flex-1 flex-col overflow-hidden bg-transparent'
            : 'studio-drawer-in studio-glass-modal flex h-full w-full max-w-2xl flex-col border-l border-[var(--studio-border)]'
        }
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className={
            embedded
              ? 'flex flex-col gap-2 border-b border-[var(--studio-border-hairline)] px-3 py-2.5'
              : 'flex items-center justify-between gap-3 border-b border-[var(--studio-border-hairline)] px-4 py-3'
          }
        >
          <div className="flex min-w-0 items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-2">
              <FileText className="h-4 w-4 shrink-0 text-[var(--studio-success)]" />
              <div className="min-w-0">
                <div className="truncate font-mono text-xs font-semibold text-[var(--studio-text-primary)]">
                  {artifact.name}
                </div>
                <div className="truncate text-[11px] text-[var(--studio-text-muted)]">
                  {artifact.title} · Updated {artifact.updatedAt}
                </div>
              </div>
            </div>
            {embedded && (
              <button
                type="button"
                onClick={onClose}
                aria-label="Close artifact viewer"
                className="shrink-0 rounded-lg p-1 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          <div
            className={
              embedded
                ? 'flex flex-wrap items-center gap-1'
                : 'flex shrink-0 items-center gap-1.5'
            }
          >
            {onUpdateArtifact && (
              <button
                type="button"
                data-testid="artifact-edit-toggle"
                onClick={() => setIsEditing((v) => !v)}
                className={`flex items-center gap-1 rounded-lg border font-medium whitespace-nowrap transition-all active:scale-[0.98] cursor-pointer ${
                  embedded ? 'px-2 py-1 text-[11px]' : 'gap-1.5 px-2.5 py-1.5 text-xs'
                } ${
                  isEditing
                    ? 'border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] text-[var(--studio-accent-text)]'
                    : 'border-[var(--studio-border)] bg-[var(--studio-bg-card)] text-[var(--studio-text-secondary)] hover:border-[var(--studio-border-strong)] hover:text-[var(--studio-text-primary)]'
                }`}
              >
                {isEditing ? (
                  <>
                    <Eye className={embedded ? 'h-3 w-3' : 'h-3.5 w-3.5'} />
                    <span>Preview</span>
                  </>
                ) : (
                  <>
                    <Pencil className={embedded ? 'h-3 w-3' : 'h-3.5 w-3.5'} />
                    <span>{justSaved ? 'Saved' : 'Edit'}</span>
                  </>
                )}
              </button>
            )}
            {isDirty && (
              <button
                type="button"
                onClick={handleSaveEdit}
                data-testid="artifact-save-btn"
                className={`flex items-center gap-1 rounded-lg bg-[var(--studio-success)] font-medium text-[#04120B] whitespace-nowrap transition-all hover:brightness-110 active:scale-[0.98] cursor-pointer ${
                  embedded ? 'px-2 py-1 text-[11px]' : 'gap-1.5 px-2.5 py-1.5 text-xs'
                }`}
              >
                <Save className={embedded ? 'h-3 w-3' : 'h-3.5 w-3.5'} />
                <span>Save</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(activeContent).catch(() => {});
                setCopied(true);
                setTimeout(() => setCopied(false), 1500);
              }}
              className={`flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] font-medium text-[var(--studio-text-secondary)] whitespace-nowrap transition-all hover:border-[var(--studio-border-strong)] hover:text-[var(--studio-text-primary)] active:scale-[0.98] cursor-pointer ${
                embedded ? 'px-2 py-1 text-[11px]' : 'gap-1.5 px-2.5 py-1.5 text-xs'
              }`}
            >
              {copied ? (
                <Check
                  className={`${embedded ? 'h-3 w-3' : 'h-3.5 w-3.5'} text-[var(--studio-success)]`}
                />
              ) : (
                <Copy className={embedded ? 'h-3 w-3' : 'h-3.5 w-3.5'} />
              )}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
            <button
              type="button"
              data-testid="artifact-download-btn"
              onClick={() => {
                const lower = effectiveArtifact.name.toLowerCase();
                const hasKnownExt = /\.(md|svg|html?|json|txt|py|ts|tsx|rs)$/i.test(lower);
                const fileName = hasKnownExt
                  ? effectiveArtifact.name
                  : isRawSvgArtifact
                    ? `${effectiveArtifact.name}.svg`
                    : isRawHtmlArtifact
                      ? `${effectiveArtifact.name}.html`
                      : `${effectiveArtifact.name}.md`;
                const mime = fileName.toLowerCase().endsWith('.svg')
                  ? 'image/svg+xml;charset=utf-8'
                  : /\.html?$/i.test(fileName)
                    ? 'text/html;charset=utf-8'
                    : fileName.toLowerCase().endsWith('.json')
                      ? 'application/json;charset=utf-8'
                      : 'text/markdown;charset=utf-8';
                const blob = new Blob([activeContent], { type: mime });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = fileName;
                document.body.appendChild(a);
                a.click();
                a.remove();
                URL.revokeObjectURL(url);
              }}
              className={`flex items-center gap-1 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] font-medium text-[var(--studio-text-secondary)] whitespace-nowrap transition-all hover:border-[var(--studio-border-strong)] hover:text-[var(--studio-text-primary)] active:scale-[0.98] cursor-pointer ${
                embedded ? 'px-2 py-1 text-[11px]' : 'gap-1.5 px-2.5 py-1.5 text-xs'
              }`}
            >
              <Download className={embedded ? 'h-3 w-3' : 'h-3.5 w-3.5'} />
              <span>Download</span>
            </button>
            <button
              type="button"
              onClick={() => onSaveToWorkspace(effectiveArtifact)}
              className={`flex items-center gap-1 rounded-lg border border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] font-medium text-[var(--studio-accent-text)] whitespace-nowrap transition-all hover:brightness-110 active:scale-[0.98] cursor-pointer ${
                embedded ? 'px-2 py-1 text-[11px]' : 'gap-1.5 px-2.5 py-1.5 text-xs'
              }`}
            >
              <FileCode2 className={embedded ? 'h-3 w-3' : 'h-3.5 w-3.5'} />
              <span>Open in Files</span>
            </button>
            {!embedded && (
              <button
                type="button"
                onClick={onClose}
                aria-label="Close artifact viewer"
                className="rounded-lg p-1.5 text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>

        <div className={`min-h-0 flex-1 overflow-y-auto ${embedded ? 'px-3.5 py-3.5' : 'px-6 py-5'}`}>
          {isEditing ? (
            <textarea
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              aria-label="Edit artifact markdown"
              data-testid="artifact-editor-textarea"
              className="h-full min-h-[420px] w-full resize-none rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-4 font-mono text-[12.5px] leading-relaxed text-[var(--studio-text-primary)] focus:border-[var(--studio-accent-border)] focus:outline-none"
            />
          ) : isRawSvgArtifact || isRawHtmlArtifact ? (
            <HtmlSandboxPreviewCard
              code={activeContent}
              title={artifact.name}
              heightClass="h-[440px]"
            />
          ) : (
            <div className="space-y-2.5 text-sm leading-relaxed text-[var(--studio-text-secondary)]">
              {blocks.map((block, bIdx) => {
                if (block.kind === 'math') {
                  return <DisplayMathBlock key={`m-${bIdx}`} tex={block.tex} />;
                }
                if (block.kind === 'code') {
                  const lang = block.lang.trim().toLowerCase();
                  if (lang === 'mermaid') {
                    return <MermaidDiagramCard key={`c-${bIdx}`} code={block.code} />;
                  }
                  if (lang === 'html' || lang === 'svg') {
                    return (
                      <HtmlSandboxPreviewCard
                        key={`c-${bIdx}`}
                        code={block.code}
                        title={lang.toUpperCase()}
                      />
                    );
                  }
                  return (
                    <pre
                      key={`c-${bIdx}`}
                      className="studio-code-well overflow-x-auto rounded-lg border border-[var(--studio-border)] px-3.5 py-2.5 font-mono text-[12px] leading-relaxed text-[#E2E8F5]"
                    >
                      <code>{block.code}</code>
                    </pre>
                  );
                }
                const blockLines = block.text.split('\n');
                return (
                  <div key={`t-${bIdx}`} className="space-y-2">
                    {blockLines.map((line, i) => {
                      if (!line.trim()) return <div key={i} className="h-1.5" />;
                      const commentBtn = (onApproveAndExecute || onRequestRevision) && (
                        <button
                          type="button"
                          onClick={() => annotateBlock(line.replace(/^#+\s*/, ''))}
                          title="Comment on this line"
                          aria-label="Comment on this section"
                          className="mt-0.5 shrink-0 rounded p-1 text-[var(--studio-text-muted)] opacity-0 transition-opacity hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-accent-text)] group-hover/line:opacity-100 focus-visible:opacity-100 cursor-pointer"
                        >
                          <MessageSquarePlus className="h-3 w-3" />
                        </button>
                      );
                      if (line.startsWith('# ')) {
                        return (
                          <div key={i} className="group/line flex items-start justify-between gap-2">
                            <h1 className="text-lg font-semibold tracking-tight text-[var(--studio-text-primary)]">
                              {renderInlineMarkdown(line.slice(2))}
                            </h1>
                            {commentBtn}
                          </div>
                        );
                      }
                      if (line.startsWith('## ')) {
                        return (
                          <div key={i} className="group/line flex items-start justify-between gap-2 pt-2">
                            <h2 className="text-sm font-semibold text-[var(--studio-text-primary)]">
                              {renderInlineMarkdown(line.slice(3))}
                            </h2>
                            {commentBtn}
                          </div>
                        );
                      }
                      if (line.startsWith('### ')) {
                        return (
                          <div key={i} className="group/line flex items-start justify-between gap-2 pt-1">
                            <h3 className="text-xs font-semibold text-[var(--studio-accent-text)]">
                              {renderInlineMarkdown(line.slice(4))}
                            </h3>
                            {commentBtn}
                          </div>
                        );
                      }
                      if (/^[-*]\s+\[[ xX]\]\s+/.test(line.trim())) {
                        const checked = /^[-*]\s+\[[xX]\]/.test(line.trim());
                        const label = line.trim().replace(/^[-*]\s+\[[ xX]\]\s+/, '');
                        return (
                          <div key={i} className="group/line flex items-start justify-between gap-2 pl-2 text-[13.5px]">
                            <div className="flex items-start gap-2">
                              <span
                                className={`mt-1 inline-flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded border text-[10px] ${
                                  checked
                                    ? 'border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] text-[var(--studio-success)]'
                                    : 'border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] text-transparent'
                                }`}
                              >
                                ✓
                              </span>
                              <span
                                className={
                                  checked
                                    ? 'text-[var(--studio-text-muted)] line-through'
                                    : 'text-[var(--studio-text-primary)]'
                                }
                              >
                                {renderInlineMarkdown(label)}
                              </span>
                            </div>
                            {commentBtn}
                          </div>
                        );
                      }
                      if (/^[-*]\s+/.test(line.trim())) {
                        return (
                          <div key={i} className="group/line flex items-start justify-between gap-2 pl-2 text-[13.5px] text-[var(--studio-text-secondary)]">
                            <div className="flex gap-2">
                              <span className="text-[var(--studio-text-muted)]">•</span>
                              <span className="min-w-0 break-words">
                                {renderInlineMarkdown(line.trim().replace(/^[-*]\s+/, ''))}
                              </span>
                            </div>
                            {commentBtn}
                          </div>
                        );
                      }
                      return (
                        <div key={i} className="group/line flex items-start justify-between gap-2">
                          <p className="min-w-0 flex-1 text-[13.5px] text-[var(--studio-text-secondary)]">
                            {renderInlineMarkdown(line)}
                          </p>
                          {commentBtn}
                        </div>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          )}

          {/* Review Annotations Section */}
          {(showCommentBox || comments.length > 0) && (
            <div
              data-testid="artifact-review-comments"
              className="mt-6 space-y-2.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] p-3.5"
            >
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[var(--studio-text-primary)]">
                  Review Notes ({comments.length})
                </span>
                <span className="text-[11px] text-[var(--studio-text-muted)]">
                  Sent to Agent with Revision or Proceed
                </span>
              </div>

              {comments.length > 0 && (
                <div className="space-y-1.5">
                  {comments.map((c, idx) => (
                    <div
                      key={`${idx}-${c.slice(0, 12)}`}
                      className="flex items-start justify-between gap-2 rounded border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-card)] px-2.5 py-1.5 text-xs text-[var(--studio-text-primary)]"
                    >
                      <span className="min-w-0 break-words">{c}</span>
                      <button
                        type="button"
                        onClick={() => setComments((prev) => prev.filter((_, i) => i !== idx))}
                        aria-label="Remove review comment"
                        className="shrink-0 text-[var(--studio-text-muted)] hover:text-[var(--studio-danger)] cursor-pointer"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  ))}
                  {onRequestRevision && (
                    <div className="flex justify-end pt-1">
                      <button
                        type="button"
                        data-testid="artifact-submit-comments-btn"
                        onClick={() => {
                          if (isDirty && onUpdateArtifact) {
                            onUpdateArtifact(artifact.id, draft);
                          }
                          onRequestRevision(effectiveArtifact, pendingComments);
                          setComments([]);
                          setCommentDraft('');
                          setShowCommentBox(false);
                        }}
                        className="inline-flex items-center gap-1.5 rounded-md bg-[var(--studio-accent)] px-2.5 py-1 text-[11px] font-semibold text-[var(--studio-text-on-accent)] hover:brightness-110 cursor-pointer"
                      >
                        <span>Submit Review Comments to Agent</span>
                      </button>
                    </div>
                  )}
                </div>
              )}

              <form onSubmit={handleAddComment} className="flex items-center gap-2">
                <input
                  ref={commentInputRef}
                  type="text"
                  value={commentDraft}
                  onChange={(e) => setCommentDraft(e.target.value)}
                  placeholder="Add an inline review note (e.g. 'Keep Q1.30 integer path intact')…"
                  aria-label="Add artifact review note"
                  data-testid="artifact-comment-input"
                  className="min-w-0 flex-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1.5 text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:border-[var(--studio-accent-border)] focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={!commentDraft.trim()}
                  data-testid="artifact-add-comment-btn"
                  className="rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1.5 text-xs font-medium text-[var(--studio-text-primary)] transition-colors hover:border-[var(--studio-accent-border)] disabled:opacity-40 cursor-pointer"
                >
                  Add
                </button>
              </form>
            </div>
          )}
        </div>

        {/* Antigravity Plan -> Annotate -> Approve & Proceed Footer */}
        {(onApproveAndExecute || onRequestRevision) && (
          <div
            className={`flex flex-wrap items-center justify-between gap-1.5 border-t border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] ${
              embedded ? 'px-3 py-2.5' : 'px-5 py-3 gap-2'
            }`}
          >
            <button
              type="button"
              data-testid="artifact-toggle-comment-btn"
              onClick={() => setShowCommentBox((v) => !v)}
              className={`flex items-center gap-1.5 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] font-medium text-[var(--studio-text-secondary)] whitespace-nowrap transition-colors hover:border-[var(--studio-border-strong)] hover:text-[var(--studio-text-primary)] cursor-pointer ${
                embedded ? 'px-2 py-1 text-[11px]' : 'px-2.5 py-1.5 text-xs'
              }`}
            >
              <MessageSquarePlus className="h-3.5 w-3.5 text-[var(--studio-accent-text)]" />
              <span>
                {comments.length > 0 ? `Notes (${comments.length})` : embedded ? 'Note' : 'Add Review Note'}
              </span>
            </button>

            <div className="flex flex-wrap items-center gap-1.5">
              {onRequestRevision && (
                <button
                  type="button"
                  data-testid="artifact-request-revision-btn"
                  onClick={() => {
                    if (isDirty && onUpdateArtifact) {
                      onUpdateArtifact(artifact.id, draft);
                    }
                    onRequestRevision(effectiveArtifact, pendingComments);
                    setComments([]);
                    setCommentDraft('');
                    setShowCommentBox(false);
                  }}
                  className={`flex items-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg-card)] font-medium text-[var(--studio-text-secondary)] whitespace-nowrap transition-colors hover:border-[var(--studio-warning-border)] hover:text-[var(--studio-text-primary)] cursor-pointer ${
                    embedded ? 'px-2 py-1 text-[11px]' : 'gap-1.5 px-3 py-1.5 text-xs'
                  }`}
                >
                  <RotateCcw className="h-3.5 w-3.5 text-[var(--studio-warning)]" />
                  <span>{embedded ? 'Revise' : 'Request Revision'}</span>
                </button>
              )}
              {onApproveAndExecute && (
                <button
                  type="button"
                  data-testid="artifact-approve-proceed-btn"
                  onClick={() => {
                    if (isDirty && onUpdateArtifact) {
                      onUpdateArtifact(artifact.id, draft);
                    }
                    onApproveAndExecute(effectiveArtifact, pendingComments);
                    setComments([]);
                    setCommentDraft('');
                    setShowCommentBox(false);
                  }}
                  className={`flex items-center gap-1 rounded-lg bg-[var(--studio-accent)] font-semibold text-[var(--studio-text-on-accent)] whitespace-nowrap transition-all hover:brightness-110 cursor-pointer ${
                    embedded ? 'px-2.5 py-1 text-[11px]' : 'gap-1.5 px-3.5 py-1.5 text-xs'
                  }`}
                >
                  <Play className="h-3.5 w-3.5" />
                  <span>Approve &amp; Proceed</span>
                </button>
              )}
            </div>
          </div>
        )}
      </div>
  );

  if (embedded) {
    return drawerBody;
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Artifact ${artifact.name}`}
      className="fixed inset-0 z-50 flex justify-end bg-[var(--studio-scrim)] backdrop-blur-sm"
      onClick={onClose}
    >
      {drawerBody}
    </div>
  );
}

