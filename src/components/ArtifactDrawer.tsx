import { ReactNode, useEffect, useState } from 'react';
import { Check, Copy, Eye, FileCode2, FileText, Pencil, Save, X } from 'lucide-react';
import { AgentArtifact } from '../engine/agentToolHarness';

interface ArtifactDrawerProps {
  artifact: AgentArtifact | null;
  onClose: () => void;
  onSaveToWorkspace: (artifact: AgentArtifact) => void;
  onUpdateArtifact?: (id: string, nextContent: string) => void;
}

function renderInlineMarkdown(text: string): ReactNode[] {
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code
          key={idx}
          className="rounded border border-[#242B3A] bg-[#141925] px-1.5 py-0.5 font-mono text-[12px] text-[#9BC0FF]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold text-white">
          {part.slice(2, -2)}
        </strong>
      );
    }
    return part;
  });
}

export function ArtifactDrawer({
  artifact,
  onClose,
  onSaveToWorkspace,
  onUpdateArtifact,
}: ArtifactDrawerProps) {
  const [copied, setCopied] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const [justSaved, setJustSaved] = useState(false);

  useEffect(() => {
    if (!artifact) return;
    setDraft(artifact.content);
    setIsEditing(false);
    setJustSaved(false);
  }, [artifact?.id, artifact?.content]);

  useEffect(() => {
    if (!artifact) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [artifact, onClose]);

  if (!artifact) return null;

  const activeContent = isEditing ? draft : artifact.content;
  const lines = activeContent.split('\n');
  const isDirty = isEditing && draft !== artifact.content;

  const handleSaveEdit = () => {
    if (!onUpdateArtifact) return;
    onUpdateArtifact(artifact.id, draft);
    setJustSaved(true);
    setIsEditing(false);
    window.setTimeout(() => setJustSaved(false), 1600);
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Artifact ${artifact.name}`}
      className="fixed inset-0 z-50 flex items-center justify-end bg-black/60 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="flex h-full w-full max-w-2xl flex-col border-l border-[#222735] bg-[#0D1017] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-3 border-b border-[#1C202B] px-5 py-3.5">
          <div className="flex min-w-0 items-center gap-2.5">
            <FileText className="h-4 w-4 shrink-0 text-[#4ADE80]" />
            <div className="min-w-0">
              <div className="truncate font-mono text-xs font-semibold text-white">
                {artifact.name}
              </div>
              <div className="truncate text-[11px] text-[#848B9B]">
                {artifact.title} · Updated {artifact.updatedAt}
              </div>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {onUpdateArtifact && (
              <button
                type="button"
                data-testid="artifact-edit-toggle"
                onClick={() => setIsEditing((v) => !v)}
                className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  isEditing
                    ? 'border-[#4F8BFF]/50 bg-[#4F8BFF]/15 text-[#9BC0FF]'
                    : 'border-[#242936] bg-[#141822] text-[#CFD5E2] hover:border-[#3A4766] hover:text-white'
                }`}
              >
                {isEditing ? (
                  <>
                    <Eye className="h-3.5 w-3.5" />
                    <span>Preview</span>
                  </>
                ) : (
                  <>
                    <Pencil className="h-3.5 w-3.5" />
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
                className="flex items-center gap-1.5 rounded-md bg-emerald-500 px-2.5 py-1.5 text-xs font-medium text-[#08110B] whitespace-nowrap transition-colors hover:bg-emerald-400 cursor-pointer"
              >
                <Save className="h-3.5 w-3.5" />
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
              className="flex items-center gap-1.5 rounded-md border border-[#242936] bg-[#141822] px-2.5 py-1.5 text-xs font-medium text-[#CFD5E2] whitespace-nowrap transition-colors hover:border-[#3A4766] hover:text-white cursor-pointer"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-[#4ADE80]" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
            <button
              type="button"
              onClick={() =>
                onSaveToWorkspace(
                  isDirty ? { ...artifact, content: draft } : artifact
                )
              }
              className="flex items-center gap-1.5 rounded-md bg-[#4F8BFF] px-3 py-1.5 text-xs font-medium text-white whitespace-nowrap transition-colors hover:bg-[#3B7AF5] cursor-pointer"
            >
              <FileCode2 className="h-3.5 w-3.5" />
              <span>Open in Files</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close artifact viewer"
              className="rounded-md p-1.5 text-[#8B92A0] transition-colors hover:bg-[#191E2A] hover:text-white cursor-pointer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">
          {isEditing ? (
            <textarea
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              aria-label="Edit artifact markdown"
              data-testid="artifact-editor-textarea"
              className="h-full min-h-[420px] w-full resize-none rounded-lg border border-[#262C3B] bg-[#0A0C12] p-4 font-mono text-[12.5px] leading-relaxed text-[#E5E9F2] focus:border-[#4F8BFF] focus:outline-none"
            />
          ) : (
            <div className="space-y-2.5 text-sm leading-relaxed text-[#D8DEE9]">
              {lines.map((line, i) => {
                if (!line.trim()) return <div key={i} className="h-1.5" />;
                if (line.startsWith('# ')) {
                  return (
                    <h1 key={i} className="text-lg font-semibold tracking-tight text-white">
                      {renderInlineMarkdown(line.slice(2))}
                    </h1>
                  );
                }
                if (line.startsWith('## ')) {
                  return (
                    <h2 key={i} className="pt-2 text-sm font-semibold text-white">
                      {renderInlineMarkdown(line.slice(3))}
                    </h2>
                  );
                }
                if (line.startsWith('### ')) {
                  return (
                    <h3 key={i} className="pt-1 text-xs font-semibold text-[#93B8FF]">
                      {renderInlineMarkdown(line.slice(4))}
                    </h3>
                  );
                }
                if (/^[-*]\s+/.test(line.trim())) {
                  return (
                    <div key={i} className="flex gap-2 pl-2 text-[13.5px] text-[#CFD5E2]">
                      <span className="text-[#6E7789]">•</span>
                      <span className="min-w-0 break-words">
                        {renderInlineMarkdown(line.trim().replace(/^[-*]\s+/, ''))}
                      </span>
                    </div>
                  );
                }
                return (
                  <p key={i} className="text-[13.5px] text-[#CFD5E2]">
                    {renderInlineMarkdown(line)}
                  </p>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
