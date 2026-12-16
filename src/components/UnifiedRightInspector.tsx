import { useMemo, useState, type CSSProperties } from 'react';
import {
  Check,
  ChevronDown,
  ChevronRight,
  Compass,
  FileCode2,
  FileDiff,
  FileText,
  RotateCcw,
  X,
} from 'lucide-react';
import { AgentArtifact } from '../engine/agentToolHarness';
import { WorkspaceFile } from '../engine/d11Runtime';
import { computeDiffHunks } from '../engine/diffAndCheckpoints';
import { ArtifactDrawer } from './ArtifactDrawer';
import { WorkspacePreviewPane } from './ArtifactVisualRenderer';

export type RightInspectorTab = 'hopf' | 'artifact' | 'diff';

interface UnifiedRightInspectorProps {
  activeTab: RightInspectorTab;
  onChangeTab: (tab: RightInspectorTab) => void;
  widthPx: number;
  hopfContent: React.ReactNode;
  artifacts: readonly AgentArtifact[];
  activeArtifact: AgentArtifact | null;
  onSelectArtifact: (id: string | null) => void;
  onSaveArtifactToWorkspace: (artifact: AgentArtifact) => void;
  onUpdateArtifact: (id: string, nextContent: string) => void;
  onApproveArtifact: (artifact: AgentArtifact, comments: readonly string[]) => void;
  onRequestArtifactRevision: (artifact: AgentArtifact, comments: readonly string[]) => void;
  modifiedPaths: readonly string[];
  files: readonly WorkspaceFile[];
  fileSnapshots: Record<string, string[]>;
  onOpenDiffInEditor: (path: string) => void;
  onAcceptFile: (path: string) => void;
  onRevertFile: (path: string) => void;
  onAcceptAllFiles: () => void;
  onRevertAllFiles: () => void;
  onFixPreviewError?: (payload: { title: string; errors: readonly string[] }) => void;
  onClosePanel?: () => void;
}

export function UnifiedRightInspector({
  activeTab,
  onChangeTab,
  widthPx,
  hopfContent,
  artifacts,
  activeArtifact,
  onSelectArtifact,
  onSaveArtifactToWorkspace,
  onUpdateArtifact,
  onApproveArtifact,
  onRequestArtifactRevision,
  modifiedPaths,
  files,
  fileSnapshots,
  onOpenDiffInEditor,
  onAcceptFile,
  onRevertFile,
  onAcceptAllFiles,
  onRevertAllFiles,
  onFixPreviewError,
  onClosePanel,
}: UnifiedRightInspectorProps) {
  const [expandedDiffPath, setExpandedDiffPath] = useState<string | null>(null);
  const [artifactSubTab, setArtifactSubTab] = useState<'artifacts' | 'preview'>('artifacts');
  const hasPreviewableFiles = useMemo(
    () => files.some((f) => /\.(html?|svg)$/i.test(f.path)),
    [files]
  );

  const diffItems = useMemo(() => {
    return modifiedPaths.map((path) => {
      const file = files.find((f) => f.path === path);
      const prev = fileSnapshots[path]?.at(-1) ?? '';
      const current = file?.content ?? '';
      const hunkResult = computeDiffHunks(prev, current, 2);
      return {
        path,
        added: hunkResult.totalAdded,
        removed: hunkResult.totalRemoved,
        hunks: hunkResult.hunks,
      };
    });
  }, [modifiedPaths, files, fileSnapshots]);

  const effectiveArtifact = activeArtifact ?? artifacts[0] ?? null;

  return (
    <aside
      aria-label="Unified Right Inspector"
      style={{ '--inspector-w': `${widthPx}px` } as CSSProperties}
      className="flex h-full w-full shrink-0 flex-col overflow-hidden border-l border-white/[0.06] bg-[#090B0F]/95 backdrop-blur-2xl lg:w-[var(--inspector-w)] lg:bg-[#090B0F]/84"
    >
      {/* Crisp Unified 3-Tab Inspector Bar */}
      <div className="flex h-10 shrink-0 items-center justify-between gap-1.5 border-b border-white/[0.06] px-2.5">
        <div
          role="tablist"
          aria-label="Inspector tabs"
          className="flex min-w-0 flex-1 items-center gap-0.5 rounded-lg bg-white/[0.03] p-0.5 text-[11px] font-medium ring-1 ring-inset ring-white/[0.05]"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'hopf'}
            onClick={() => onChangeTab('hopf')}
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-1 transition-all ${
              activeTab === 'hopf'
                ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                : 'text-[#828B9E] hover:bg-white/[0.04] hover:text-[#DDE4F2]'
            }`}
          >
            <Compass className="h-3 w-3 shrink-0 text-[#38BDF8]" />
            <span>Hopf</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'artifact'}
            onClick={() => onChangeTab('artifact')}
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-1 transition-all ${
              activeTab === 'artifact'
                ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                : 'text-[#828B9E] hover:bg-white/[0.04] hover:text-[#DDE4F2]'
            }`}
          >
            <FileText className="h-3 w-3 shrink-0 text-[#34D399]" />
            <span>Artifact</span>
            {artifacts.length > 0 && (
              <span className="font-mono text-[9.5px] tabular-nums text-[#6EE7B7]">
                {artifacts.length}
              </span>
            )}
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'diff'}
            onClick={() => onChangeTab('diff')}
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-1 transition-all ${
              activeTab === 'diff'
                ? 'bg-white/[0.09] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                : 'text-[#828B9E] hover:bg-white/[0.04] hover:text-[#DDE4F2]'
            }`}
          >
            <FileDiff className="h-3 w-3 shrink-0 text-[#FBBF24]" />
            <span>Diff</span>
            {modifiedPaths.length > 0 && (
              <span className="font-mono text-[9.5px] tabular-nums text-[#FCD34D]">
                {modifiedPaths.length}
              </span>
            )}
          </button>
        </div>

        {onClosePanel && (
          <button
            type="button"
            onClick={onClosePanel}
            aria-label="Close right inspector panel"
            title="Close inspector"
            className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-[#707A8F] transition-colors hover:bg-white/[0.07] hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
      </div>

      {/* Tab Body */}
      <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
        {activeTab === 'hopf' && (
          <div className="flex min-h-0 flex-1 flex-col overflow-hidden">{hopfContent}</div>
        )}

        {activeTab === 'artifact' && (
          <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
            <div className="flex shrink-0 items-center justify-between gap-2 border-b border-white/[0.05] bg-white/[0.015] px-2.5 py-1.5">
              <div className="inline-flex items-center gap-0.5 rounded-lg bg-white/[0.03] p-0.5 text-[10.5px]">
                <button
                  type="button"
                  onClick={() => setArtifactSubTab('artifacts')}
                  className={`rounded-md px-2.5 py-0.5 font-medium transition-colors ${
                    artifactSubTab === 'artifacts'
                      ? 'bg-white/[0.1] text-white'
                      : 'text-[#828B9E] hover:text-white'
                  }`}
                >
                  Docs{artifacts.length > 0 ? ` (${artifacts.length})` : ''}
                </button>
                <button
                  type="button"
                  onClick={() => setArtifactSubTab('preview')}
                  className={`flex items-center gap-1 rounded-md px-2.5 py-0.5 font-medium transition-colors ${
                    artifactSubTab === 'preview'
                      ? 'bg-white/[0.1] text-white'
                      : 'text-[#828B9E] hover:text-white'
                  }`}
                >
                  <span>Live Preview</span>
                  {hasPreviewableFiles && (
                    <span className="h-1.5 w-1.5 rounded-full bg-[#34D399]" />
                  )}
                </button>
              </div>
            </div>

            {artifactSubTab === 'preview' ? (
              <WorkspacePreviewPane files={files} onFixPreviewError={onFixPreviewError} />
            ) : (
              <>
                {artifacts.length > 1 && (
                  <div className="flex shrink-0 flex-wrap items-center gap-1 border-b border-white/[0.05] bg-white/[0.02] px-2.5 py-1.5">
                    {artifacts.map((art) => {
                      const selected = effectiveArtifact?.id === art.id;
                      return (
                        <button
                          key={art.id}
                          type="button"
                          onClick={() => onSelectArtifact(art.id)}
                          title={art.name}
                          className={`max-w-[140px] truncate rounded-md px-2 py-0.5 font-mono text-[10.5px] transition-colors ${
                            selected
                              ? 'bg-white/[0.1] text-white'
                              : 'text-[#7F899E] hover:bg-white/[0.05] hover:text-white'
                          }`}
                        >
                          {art.name}
                        </button>
                      );
                    })}
                  </div>
                )}

                {effectiveArtifact ? (
                  <ArtifactDrawer
                    embedded
                    artifact={effectiveArtifact}
                    onClose={() => {
                      onSelectArtifact(null);
                      onChangeTab('hopf');
                    }}
                    onSaveToWorkspace={onSaveArtifactToWorkspace}
                    onUpdateArtifact={onUpdateArtifact}
                    onApproveAndExecute={onApproveArtifact}
                    onRequestRevision={onRequestArtifactRevision}
                  />
                ) : (
                  <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
                    <div className="w-full max-w-[248px] rounded-2xl border border-white/[0.07] bg-white/[0.025] p-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]">
                      <FileText className="mx-auto h-5 w-5 text-[#34D399]/80" />
                      <div className="mt-2.5 text-xs font-medium text-white">No artifacts yet</div>
                      <p className="mt-1 text-[11px] leading-relaxed text-[#7E899F]">
                        Plans, diagrams, and interactive plots saved by the Agent appear here for review.
                      </p>
                      <button
                        type="button"
                        onClick={() => onChangeTab('hopf')}
                        className="mt-3 w-full rounded-xl border border-white/[0.08] bg-white/[0.04] px-3 py-1.5 text-[11px] font-medium text-[#CFD8EA] transition-colors hover:border-white/[0.15] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                      >
                        View Live 4D Hopf Manifold
                      </button>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {activeTab === 'diff' && (
          <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
            {diffItems.length === 0 ? (
              <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
                <div className="w-full max-w-[248px] rounded-2xl border border-white/[0.07] bg-white/[0.025] p-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]">
                  <FileDiff className="mx-auto h-5 w-5 text-[#FBBF24]/75" />
                  <div className="mt-2.5 text-xs font-medium text-white">Working tree clean</div>
                  <p className="mt-1 text-[11px] leading-relaxed text-[#7E899F]">
                    Pending edits appear here with per-hunk review, accept, or one-click revert.
                  </p>
                </div>
              </div>
            ) : (
              <>
                <div className="flex shrink-0 items-center justify-between gap-2 border-b border-white/[0.05] px-3 py-2 text-[11px]">
                  <span className="font-medium text-[#D5DCEB]">
                    {diffItems.length} pending {diffItems.length === 1 ? 'change' : 'changes'}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={onAcceptAllFiles}
                      className="flex items-center gap-1 rounded-md bg-[#34D399]/14 px-2 py-0.5 text-[10.5px] font-medium text-[#6EE7B7] ring-1 ring-inset ring-[#34D399]/25 transition-colors hover:bg-[#34D399]/24 hover:text-white"
                    >
                      <Check className="h-3 w-3" />
                      <span>Accept All</span>
                    </button>
                    <button
                      type="button"
                      onClick={onRevertAllFiles}
                      className="flex items-center gap-1 rounded-md border border-white/[0.08] bg-white/[0.03] px-2 py-0.5 text-[10.5px] text-[#FCA5A5] transition-colors hover:bg-rose-500/15 hover:text-white"
                    >
                      <RotateCcw className="h-3 w-3" />
                      <span>Revert</span>
                    </button>
                  </div>
                </div>

                <div className="min-h-0 flex-1 divide-y divide-white/[0.05] overflow-y-auto">
                  {diffItems.map((item) => {
                    const isOpen = expandedDiffPath === item.path;
                    return (
                      <div key={item.path} className="text-xs">
                        <div className="flex items-center justify-between gap-2 px-3 py-2 hover:bg-white/[0.03]">
                          <button
                            type="button"
                            onClick={() => setExpandedDiffPath(isOpen ? null : item.path)}
                            className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
                          >
                            {isOpen ? (
                              <ChevronDown className="h-3 w-3 shrink-0 text-[#667085]" />
                            ) : (
                              <ChevronRight className="h-3 w-3 shrink-0 text-[#667085]" />
                            )}
                            <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[#7AA8FF]" />
                            <span className="truncate font-mono text-[11px] text-[#E2E8F5]">
                              {item.path}
                            </span>
                          </button>
                          <span className="flex shrink-0 items-center gap-1.5 font-mono text-[10px] tabular-nums">
                            {item.added > 0 && (
                              <span className="text-[#4ADE80]">+{item.added}</span>
                            )}
                            {item.removed > 0 && (
                              <span className="text-[#F87171]">−{item.removed}</span>
                            )}
                          </span>
                        </div>

                        <div className="flex items-center justify-end gap-1.5 px-3 pb-2 text-[10.5px]">
                          <button
                            type="button"
                            onClick={() => onOpenDiffInEditor(item.path)}
                            className="rounded border border-white/[0.08] bg-white/[0.04] px-2 py-0.5 text-[#93B8FF] transition-colors hover:text-white"
                          >
                            Open Split Diff
                          </button>
                          <button
                            type="button"
                            onClick={() => onAcceptFile(item.path)}
                            className="rounded border border-[#34D399]/25 bg-[#34D399]/10 px-2 py-0.5 text-[#6EE7B7] transition-colors hover:bg-[#34D399]/20 hover:text-white"
                          >
                            Accept
                          </button>
                          <button
                            type="button"
                            onClick={() => onRevertFile(item.path)}
                            className="rounded border border-white/[0.08] bg-white/[0.03] px-2 py-0.5 text-[#FCA5A5] transition-colors hover:bg-rose-500/15 hover:text-white"
                          >
                            Revert
                          </button>
                        </div>

                        {isOpen && item.hunks.length > 0 && (
                          <div className="max-h-48 overflow-auto border-t border-white/[0.04] bg-[#06080E]/80 p-2 font-mono text-[10.5px] leading-relaxed">
                            {item.hunks.slice(0, 3).map((hunk) => (
                              <div key={hunk.id} className="mb-2 last:mb-0">
                                {hunk.lines.slice(0, 12).map((ln, idx) => (
                                  <div
                                    key={`${hunk.id}-${idx}`}
                                    className={`px-1.5 py-0.5 whitespace-pre ${
                                      ln.kind === 'added'
                                        ? 'bg-[#11261C]/80 text-[#86EFAC]'
                                        : ln.kind === 'removed'
                                          ? 'bg-[#261419]/80 text-[#FCA5A5]'
                                          : 'text-[#8B95A8]'
                                    }`}
                                  >
                                    {ln.kind === 'added' ? '+' : ln.kind === 'removed' ? '-' : ' '}{' '}
                                    {ln.text}
                                  </div>
                                ))}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
