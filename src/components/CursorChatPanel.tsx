import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowUp,
  AtSign,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  FileCode2,
  GitCompare,
  Globe,
  Loader2,
  MessageSquarePlus,
  SlidersHorizontal,
  Square,
  Terminal,
  WifiOff,
  Wrench,
  X,
} from 'lucide-react';
import {
  ChatMode,
  D11StepReport,
  LiveTokenEvent,
  ProposedCodeEdit,
  StudioToolCallLog,
  WorkspaceFile,
} from '../engine/d11Runtime';
import { ConvertedModelStatus } from '../engine/convertedModelClient';
import { ConversionProgressEvent } from '../engine/safetensorsConverter';

export interface LiveStreamMetrics {
  readonly ttftMs?: number;
  readonly elapsedMs: number;
  readonly streamedTokens: number;
  readonly streamTokPerSec: number;
  readonly d11IngestTokPerSec: number;
  readonly d11ComputeUs: number;
  readonly modelName?: string;
}

export interface ChatMessage {
  readonly id: string;
  readonly role: 'user' | 'assistant';
  readonly content: string;
  readonly mode: ChatMode;
  readonly engineLabel?: string;
  readonly attachedPaths?: readonly string[];
  readonly proposedEdit?: ProposedCodeEdit;
  readonly stepReport?: D11StepReport;
  readonly toolCalls?: readonly StudioToolCallLog[];
  readonly activeToolName?: string;
  readonly thoughtText?: string;
  readonly liveTokens?: readonly LiveTokenEvent[];
  readonly streamStats?: LiveStreamMetrics;
  readonly isStreaming?: boolean;
  readonly streamPhase?: 'thinking' | 'tool' | 'streaming' | 'done';
  readonly distilledTokens?: number;
  readonly isError?: boolean;
  readonly timestamp: string;
}

interface CursorChatPanelProps {
  messages: readonly ChatMessage[];
  mode: ChatMode;
  onModeChange: (mode: ChatMode) => void;
  files: readonly WorkspaceFile[];
  activeFilePath: string;
  attachedPaths: readonly string[];
  onToggleAttachFile: (path: string) => void;
  allowOnlineTools: boolean;
  onToggleOnlineTools: () => void;
  isGenerating: boolean;
  onStopGenerating: () => void;
  onSendMessage: (text: string) => void;
  onNewChat: () => void;
  onApplyProposedEdit: (edit: ProposedCodeEdit) => void;
  onInspectTrace: () => void;
  onOpenModels: () => void;
  convertedStatus: ConvertedModelStatus;
  convertProgress: ConversionProgressEvent | null;
  isConvertingModel: boolean;
  useSparsemax: boolean;
  onToggleSparsemax: () => void;
  useSpeculativeD11: boolean;
  onToggleSpeculativeD11: () => void;
  onAbortConvert: () => void;
}

const STARTER_PROMPTS = [
  'Run uname -a and list files in the Linux workspace.',
  'Read src/engine/hopf_s3_q30.ts and summarize the 4D Hopf math.',
  'Inspect workspace files and check for any issues.',
];

function SimpleMarkdown({ text }: { text: string }) {
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const blocks = text.split(/```/);

  return (
    <div className="space-y-2.5 text-[13.5px] leading-relaxed text-[#DDE1EA]">
      {blocks.map((block, idx) => {
        if (idx % 2 === 1) {
          const firstNewline = block.indexOf('\n');
          const lang = firstNewline >= 0 ? block.slice(0, firstNewline).trim() : '';
          const code = firstNewline >= 0 ? block.slice(firstNewline + 1) : block;
          return (
            <div
              key={idx}
              className="overflow-hidden rounded-lg border border-[#232834] bg-[#0B0D12]"
            >
              <div className="flex items-center justify-between border-b border-[#1E222D] px-3 py-1.5 text-[11px] text-[#8B92A0]">
                <span className="font-mono">{lang || 'code'}</span>
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard?.writeText(code).catch(() => {});
                    setCopiedIdx(idx);
                    setTimeout(() => setCopiedIdx(null), 1500);
                  }}
                  className="flex items-center gap-1 transition-colors hover:text-white"
                >
                  {copiedIdx === idx ? (
                    <Check className="h-3 w-3 text-[#4ADE80]" />
                  ) : (
                    <Copy className="h-3 w-3" />
                  )}
                  <span>{copiedIdx === idx ? 'Copied' : 'Copy'}</span>
                </button>
              </div>
              <pre className="overflow-x-auto p-3 font-mono text-xs leading-5 text-[#E2E6EE]">
                <code>{code.trimEnd()}</code>
              </pre>
            </div>
          );
        }

        const lines = block.split('\n');
        const elements: React.ReactNode[] = [];
        let i = 0;

        const renderInline = (line: string) => {
          const parts = line.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*)/g);
          return parts.map((p, k) => {
            if (p.startsWith('`') && p.endsWith('`')) {
              return (
                <code
                  key={k}
                  className="rounded bg-[#1B1F29] px-1.5 py-0.5 font-mono text-[12px] text-[#93B8FF]"
                >
                  {p.slice(1, -1)}
                </code>
              );
            }
            if (p.startsWith('**') && p.endsWith('**')) {
              return (
                <strong key={k} className="font-semibold text-white">
                  {p.slice(2, -2)}
                </strong>
              );
            }
            if (p.startsWith('*') && p.endsWith('*') && p.length > 2) {
              return (
                <em key={k} className="italic text-[#B4BCCB]">
                  {p.slice(1, -1)}
                </em>
              );
            }
            return <span key={k}>{p}</span>;
          });
        };

        while (i < lines.length) {
          const line = lines[i];
          if (!line.trim()) {
            i++;
            continue;
          }

          if (line.startsWith('### ')) {
            elements.push(
              <h4 key={i} className="pt-1 text-sm font-semibold text-white">
                {renderInline(line.slice(4))}
              </h4>
            );
            i++;
            continue;
          }

          if (line.trim().startsWith('> ')) {
            elements.push(
              <p key={i} className="rounded bg-[#141821] px-3 py-2 text-xs text-[#9BA2B0]">
                {renderInline(line.trim().slice(2))}
              </p>
            );
            i++;
            continue;
          }

          if (line.trim().startsWith('|') && i + 1 < lines.length && lines[i + 1].includes('---')) {
            const headerCells = line
              .split('|')
              .map((c) => c.trim())
              .filter(Boolean);
            i += 2;
            const rows: string[][] = [];
            while (i < lines.length && lines[i].trim().startsWith('|')) {
              rows.push(
                lines[i]
                  .split('|')
                  .map((c) => c.trim())
                  .filter(Boolean)
              );
              i++;
            }
            elements.push(
              <div key={`tbl-${i}`} className="overflow-x-auto rounded-md border border-[#222632]">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#222632] bg-[#14171F] text-[#9BA2B0]">
                      {headerCells.map((h, hi) => (
                        <th key={hi} className="px-2.5 py-1.5 font-medium">
                          {renderInline(h)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r, ri) => (
                      <tr key={ri} className="border-b border-[#1C202B] last:border-b-0">
                        {r.map((cell, ci) => (
                          <td
                            key={ci}
                            className={`px-2.5 py-1.5 ${ci > 0 ? 'font-mono tabular-nums' : ''}`}
                          >
                            {renderInline(cell)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
            continue;
          }

          if (line.trim().startsWith('- ') || /^\d+\.\s/.test(line.trim())) {
            const listItems: string[] = [];
            while (
              i < lines.length &&
              (lines[i].trim().startsWith('- ') || /^\d+\.\s/.test(lines[i].trim()))
            ) {
              listItems.push(lines[i].trim().replace(/^(- |\d+\.\s)/, ''));
              i++;
            }
            elements.push(
              <ul key={`ul-${i}`} className="list-disc space-y-1.5 pl-4 marker:text-[#5A6272]">
                {listItems.map((item, li) => (
                  <li key={li}>{renderInline(item)}</li>
                ))}
              </ul>
            );
            continue;
          }

          elements.push(<p key={i}>{renderInline(line)}</p>);
          i++;
        }

        return <div key={idx} className="space-y-2">{elements}</div>;
      })}
    </div>
  );
}

export function CursorChatPanel({
  messages,
  mode,
  onModeChange,
  files,
  activeFilePath,
  attachedPaths,
  onToggleAttachFile,
  allowOnlineTools,
  onToggleOnlineTools,
  isGenerating,
  onStopGenerating,
  onSendMessage,
  onNewChat,
  onApplyProposedEdit,
  onInspectTrace,
  onOpenModels,
  convertedStatus,
  convertProgress,
  isConvertingModel,
  useSparsemax,
  onToggleSparsemax,
  useSpeculativeD11,
  onToggleSpeculativeD11,
  onAbortConvert,
}: CursorChatPanelProps) {
  const [input, setInput] = useState('');
  const [showContextPicker, setShowContextPicker] = useState(false);
  const [showModelPopover, setShowModelPopover] = useState(false);
  const [expandedToolKey, setExpandedToolKey] = useState<string | null>(null);
  const [toggledThoughtIds, setToggledThoughtIds] = useState<Record<string, boolean>>({});
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const lastMsg = messages[messages.length - 1];
  const scrollTrigger = `${messages.length}:${lastMsg?.content.length ?? 0}:${lastMsg?.thoughtText?.length ?? 0}:${lastMsg?.toolCalls?.length ?? 0}`;

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [scrollTrigger, isGenerating]);

  const handleSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isGenerating) return;
    onSendMessage(trimmed);
    setInput('');
    setShowContextPicker(false);
    setShowModelPopover(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const activeModelShort = convertedStatus.loaded && convertedStatus.config
    ? convertedStatus.config.modelId.split('/').pop() ?? convertedStatus.config.modelId
    : '4D Hopf Local';

  const activeBackendShort =
    convertedStatus.loaded && convertedStatus.backend
      ? convertedStatus.backend === 'webgpu-popcnt'
        ? 'WebGPU'
        : 'WASM SIMD128'
      : 'D11 Integer';

  return (
    <aside
      aria-label="Agent Workspace Chat"
      className="flex h-full w-full shrink-0 flex-col border-l border-[#1E222C] bg-[#0F1116]/90 backdrop-blur-md lg:w-[430px]"
    >
      {/* Minimalist Antigravity Agent Header */}
      <div className="flex h-11 shrink-0 items-center justify-between border-b border-[#1E222C] px-4">
        <div
          className="flex items-center gap-0.5 rounded-md bg-[#161922] p-0.5"
          role="group"
          aria-label="Agent mode"
        >
          {(['agent', 'ask'] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => onModeChange(m)}
              className={`rounded px-2.5 py-1 text-xs font-medium capitalize whitespace-nowrap transition-colors ${
                mode === m || (m === 'agent' && mode === 'edit')
                  ? 'bg-[#242A38] text-white'
                  : 'text-[#8B92A0] hover:text-[#D2D7E0]'
              }`}
            >
              {m}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={onNewChat}
          aria-label="Start new conversation"
          className="flex items-center gap-1.5 rounded-md px-2 py-1 text-xs font-medium whitespace-nowrap text-[#8B92A0] transition-colors hover:bg-[#1B1F2A] hover:text-white"
        >
          <MessageSquarePlus className="h-3.5 w-3.5" />
          <span>New</span>
        </button>
      </div>

      {/* Transient slim progress line ONLY while actively downloading/converting */}
      {isConvertingModel && (
        <div className="shrink-0 border-b border-[#1E2432] bg-[#121621] px-4 py-2">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="flex min-w-0 items-center gap-2 text-[#93B8FF]">
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
              <span className="truncate">{convertProgress?.message ?? 'Loading model…'}</span>
            </span>
            <div className="flex shrink-0 items-center gap-2">
              <span className="font-mono text-[11px] tabular-nums text-white">
                {convertProgress?.percent ?? 0}%
              </span>
              <button
                type="button"
                onClick={onAbortConvert}
                aria-label="Cancel model download"
                className="rounded p-0.5 text-[#8B92A0] hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
          <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-[#1C2230]">
            <div
              className="h-full bg-[#4F8BFF] transition-all duration-200"
              style={{ width: `${Math.max(4, convertProgress?.percent ?? 5)}%` }}
            />
          </div>
        </div>
      )}

      {/* Clean Conversation Stream */}
      <div ref={scrollRef} className="min-h-0 flex-1 space-y-5 overflow-y-auto px-4 py-5">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col justify-between py-4">
            <div className="space-y-4">
              <div className="space-y-1.5">
                <h1 className="text-base font-semibold tracking-tight text-white">
                  What shall we build?
                </h1>
                <p className="text-xs leading-relaxed text-[#8B92A0]">
                  {convertedStatus.loaded && convertedStatus.config
                    ? `${activeModelShort} active on ${activeBackendShort} with Linux shell access and live 4D Hopf token tracing.`
                    : 'Running on built-in 4D Hopf Local Agent with Linux shell access. Load Qwen2.5-1.5B or upload Gemma-4 E4B anytime in Models.'}
                </p>
              </div>

              {!convertedStatus.loaded && (
                <button
                  type="button"
                  onClick={onOpenModels}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-[#7AA8FF] transition-colors hover:text-white"
                >
                  <span>Load Qwen2.5-1.5B or upload Gemma-4 E4B</span>
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              )}

              <div className="space-y-1.5 pt-2">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => onSendMessage(prompt)}
                    className="block w-full rounded-lg border border-[#1E222E] bg-[#141720]/70 px-3.5 py-2.5 text-left text-xs text-[#CFD4DF] transition-colors hover:border-[#34405A] hover:bg-[#191E2A] hover:text-white"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>

            <div className="text-[11px] text-[#666F80]">
              Every generated token traces live along the 4D Hopf fibration on the left.
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div key={msg.id} className="space-y-2.5">
              {msg.role === 'user' ? (
                <div className="rounded-lg border border-[#242936] bg-[#161A23] px-3.5 py-2.5">
                  <p className="text-[13.5px] leading-relaxed text-white">{msg.content}</p>
                  {msg.attachedPaths && msg.attachedPaths.length > 0 && (
                    <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-[#7AA8FF]">
                      {msg.attachedPaths.map((p) => (
                        <span key={p}>@{p.split('/').pop()}</span>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <div className="space-y-2.5">
                  {/* Quiet Collapsible 4D Hopf Trace Bar */}
                  {(msg.isStreaming ||
                    (msg.thoughtText && msg.thoughtText.length > 0) ||
                    (msg.liveTokens && msg.liveTokens.length > 0)) && (() => {
                    const isOpen = Boolean(toggledThoughtIds[msg.id]);
                    const stats = msg.streamStats;
                    const recentTape = (msg.liveTokens ?? []).slice(-12);
                    const speedLabel = stats
                      ? msg.engineLabel === 'converted-uor-r4'
                        ? `${stats.streamTokPerSec.toFixed(1)} tok/s`
                        : `${stats.d11IngestTokPerSec.toLocaleString()} tok/s`
                      : '';

                    return (
                      <div
                        data-testid="live-thinking-panel"
                        className="overflow-hidden rounded-md border border-[#1E222C] bg-[#0C0E13]"
                      >
                        <button
                          type="button"
                          onClick={() =>
                            setToggledThoughtIds((prev) => ({ ...prev, [msg.id]: !isOpen }))
                          }
                          aria-expanded={isOpen}
                          className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-[11px] transition-colors hover:bg-[#141822]"
                        >
                          <span className="flex min-w-0 items-center gap-1.5">
                            {isOpen ? (
                              <ChevronDown className="h-3 w-3 shrink-0 text-[#6D7483]" />
                            ) : (
                              <ChevronRight className="h-3 w-3 shrink-0 text-[#6D7483]" />
                            )}
                            {msg.isStreaming && (
                              <Loader2 className="h-3 w-3 shrink-0 animate-spin text-[#4F8BFF]" />
                            )}
                            <span className="truncate text-[#8B92A0]">
                              {msg.isStreaming
                                ? msg.streamPhase === 'tool'
                                  ? `Running ${msg.activeToolName ?? 'tool'}…`
                                  : msg.streamPhase === 'thinking'
                                    ? 'Thinking…'
                                    : 'Tracing on 4D Hopf…'
                                : `Traced ${stats?.streamedTokens ?? recentTape.length} tokens on S³`}
                            </span>
                          </span>
                          {speedLabel && (
                            <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-[#7A8499]">
                              {speedLabel}
                            </span>
                          )}
                        </button>

                        {isOpen && (
                          <div className="space-y-2 border-t border-[#1A1E27] p-2.5">
                            <div className="flex items-center justify-between font-mono text-[10.5px] text-[#8B92A0]">
                              <span>
                                {msg.stepReport
                                  ? `${msg.stepReport.trace.rootKappa} · shell ${msg.stepReport.lastHopfFrame.radialShell} · f${msg.stepReport.cl06Frame}`
                                  : `${activeModelShort} · ${activeBackendShort}`}
                              </span>
                              <button
                                type="button"
                                onClick={onInspectTrace}
                                className="flex items-center gap-1 text-[#7AA8FF] hover:underline"
                              >
                                <Activity className="h-3 w-3" />
                                <span>Inspect UOR Trace</span>
                              </button>
                            </div>

                            {msg.thoughtText && msg.thoughtText.trim().length > 0 && (
                              <div className="max-h-24 overflow-y-auto whitespace-pre-wrap font-mono text-[10.5px] leading-relaxed text-[#7E889B]">
                                {msg.thoughtText}
                              </div>
                            )}

                            {recentTape.length > 0 && (
                              <div
                                data-testid="live-token-tape"
                                className="flex flex-wrap gap-1.5 font-mono text-[10px] text-[#9BA2B0]"
                              >
                                {recentTape.map((ev, idx) => (
                                  <span key={`${ev.tokenId}-${idx}`}>
                                    <span className="text-[#DDE1EA]">{ev.piece}</span>
                                    <span className="text-[#636C7E]">(f{ev.cl06Frame})</span>
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })()}

                  {/* Antigravity Tool Execution Rows (Linux Shell / Workspace Files) */}
                  {msg.toolCalls && msg.toolCalls.length > 0 && (
                    <div className="space-y-1.5">
                      {msg.toolCalls.map((tc, tIdx) => {
                        const tKey = `${msg.id}-t-${tIdx}`;
                        const isOpen = expandedToolKey === tKey;
                        const argPreview =
                          tc.name === 'linux_exec'
                            ? String(tc.args.command ?? '')
                            : tc.name === 'workspace_read' || tc.name === 'workspace_write'
                              ? String(tc.args.path ?? '')
                              : JSON.stringify(tc.args).slice(0, 60);
                        const actionTitle =
                          tc.name === 'linux_exec'
                            ? 'Ran command'
                            : tc.name === 'workspace_read'
                              ? 'Read file'
                              : tc.name === 'workspace_write'
                                ? 'Prepared edit'
                                : tc.name;

                        return (
                          <div
                            key={tKey}
                            className="overflow-hidden rounded-md border border-[#222632] bg-[#12151C]"
                          >
                            <button
                              type="button"
                              onClick={() => setExpandedToolKey(isOpen ? null : tKey)}
                              aria-expanded={isOpen}
                              className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-xs transition-colors hover:bg-[#171B24]"
                            >
                              <span className="flex min-w-0 items-center gap-2">
                                {isOpen ? (
                                  <ChevronDown className="h-3 w-3 shrink-0 text-[#6D7483]" />
                                ) : (
                                  <ChevronRight className="h-3 w-3 shrink-0 text-[#6D7483]" />
                                )}
                                {tc.name === 'linux_exec' ? (
                                  <Terminal className="h-3.5 w-3.5 shrink-0 text-[#4ADE80]" />
                                ) : (
                                  <Wrench className="h-3.5 w-3.5 shrink-0 text-[#7AA8FF]" />
                                )}
                                <span className="shrink-0 whitespace-nowrap font-medium text-[#E2E6EE]">
                                  {actionTitle}
                                </span>
                                <span className="truncate font-mono text-[11px] text-[#8B92A0]">
                                  {argPreview}
                                </span>
                              </span>
                              <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-[#6D7483]">
                                {tc.ok ? `${tc.durationMs}ms` : 'ERR'}
                              </span>
                            </button>
                            {isOpen && (
                              <pre className="max-h-40 overflow-auto border-t border-[#1E222D] bg-[#0B0D12] p-2.5 font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-[#C5CBD6]">
                                {tc.output}
                              </pre>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {msg.isError ? (
                    <div className="rounded-md border border-[#5B262C] bg-[#211215] p-3 text-xs text-[#FCA5A5]">
                      {msg.content}
                    </div>
                  ) : msg.content ? (
                    <div>
                      <SimpleMarkdown text={msg.content} />
                      {msg.isStreaming && (
                        <span
                          aria-hidden="true"
                          className="ml-0.5 inline-block h-3.5 w-1.5 animate-pulse bg-[#4F8BFF] align-middle"
                        />
                      )}
                    </div>
                  ) : null}

                  {/* Diff Apply Action */}
                  {msg.proposedEdit && (
                    <div className="flex items-center justify-between gap-2 rounded-md border border-[#24382A] bg-[#121D16] px-3 py-2">
                      <div className="flex min-w-0 items-center gap-2 text-xs">
                        <GitCompare className="h-3.5 w-3.5 shrink-0 text-[#4ADE80]" />
                        <span className="truncate font-mono text-white">
                          {msg.proposedEdit.filePath}
                        </span>
                        <span className="font-mono text-[11px] tabular-nums text-[#4ADE80]">
                          +{msg.proposedEdit.addedLines}
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => onApplyProposedEdit(msg.proposedEdit!)}
                        className="shrink-0 rounded bg-[#4F8BFF] px-2.5 py-1 text-xs font-medium whitespace-nowrap text-white transition-colors hover:bg-[#3B7AF5]"
                      >
                        Review Diff
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          ))
        )}
      </div>

      {/* Floating Antigravity Composer */}
      <div className="shrink-0 border-t border-[#1E222C] bg-[#0E1015] p-3">
        {/* Attached Context Files (only visible when attaching or files attached) */}
        <div className="relative mb-2 flex flex-wrap items-center gap-2 text-[11px]">
          <button
            type="button"
            onClick={() => {
              setShowContextPicker((v) => !v);
              setShowModelPopover(false);
            }}
            aria-expanded={showContextPicker}
            className="flex items-center gap-1 text-[#8B92A0] transition-colors hover:text-white"
          >
            <AtSign className="h-3 w-3 text-[#7AA8FF]" />
            <span>Add context</span>
          </button>

          {attachedPaths.map((p) => {
            const name = p.split('/').pop() ?? p;
            return (
              <span
                key={p}
                className="inline-flex items-center gap-1 font-mono text-[#93B8FF]"
              >
                <span>@{name}</span>
                <button
                  type="button"
                  onClick={() => onToggleAttachFile(p)}
                  aria-label={`Remove ${name} context`}
                  className="text-[#7A8499] hover:text-white"
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            );
          })}

          {showContextPicker && (
            <div className="absolute bottom-7 left-0 z-30 w-64 rounded-lg border border-[#2A3040] bg-[#151821] p-1.5 shadow-2xl">
              <div className="px-2 py-1 text-[11px] font-medium text-[#8B92A0]">
                Attach workspace file
              </div>
              {files.map((f) => {
                const isAttached = attachedPaths.includes(f.path);
                return (
                  <button
                    key={f.path}
                    type="button"
                    onClick={() => {
                      onToggleAttachFile(f.path);
                      setShowContextPicker(false);
                    }}
                    className="flex w-full items-center justify-between rounded px-2 py-1.5 text-left font-mono text-xs text-[#D2D7E0] hover:bg-[#202634]"
                  >
                    <span className="flex min-w-0 items-center gap-1.5 truncate">
                      <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[#5C9CE6]" />
                      <span className="truncate">{f.path}</span>
                    </span>
                    {isAttached && <Check className="h-3.5 w-3.5 shrink-0 text-[#4ADE80]" />}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <form
          onSubmit={handleSubmit}
          className="relative rounded-lg border border-[#262B38] bg-[#13161E] transition-colors focus-within:border-[#4F8BFF]"
        >
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            rows={2}
            placeholder="Ask anything, run Linux commands, or edit workspace files…"
            aria-label="Prompt input for UOR-R4 Agent"
            className="w-full resize-none bg-transparent px-3.5 pt-2.5 pb-1 text-[13.5px] text-white placeholder-[#636C7E] focus:outline-none"
          />

          {/* Bottom Composer Controls */}
          <div className="flex items-center justify-between gap-2 px-3 pb-2.5 pt-1">
            <div className="flex min-w-0 items-center gap-3 text-[11px]">
              {/* Single Clean Active Model Picker */}
              <button
                type="button"
                onClick={() => {
                  setShowModelPopover((v) => !v);
                  setShowContextPicker(false);
                }}
                aria-expanded={showModelPopover}
                className="flex min-w-0 items-center gap-1 font-mono text-[11px] text-[#C5CBD6] transition-colors hover:text-white"
              >
                <span className="max-w-[160px] truncate">{activeModelShort}</span>
                <ChevronDown className="h-3 w-3 shrink-0 text-[#7A8499]" />
              </button>

              <button
                type="button"
                onClick={onToggleOnlineTools}
                aria-label="Toggle optional online Web and GitHub tools"
                title={
                  allowOnlineTools
                    ? 'Web & GitHub tools enabled'
                    : 'Offline Mode: zero outbound network calls'
                }
                className={`flex items-center gap-1 font-mono text-[11px] whitespace-nowrap transition-colors ${
                  allowOnlineTools
                    ? 'text-[#4ADE80] hover:text-[#86EFAC]'
                    : 'text-[#7A8499] hover:text-white'
                }`}
              >
                {allowOnlineTools ? (
                  <Globe className="h-3 w-3" />
                ) : (
                  <WifiOff className="h-3 w-3" />
                )}
                <span>{allowOnlineTools ? 'Web' : 'Offline'}</span>
              </button>
            </div>

            {isGenerating ? (
              <button
                type="button"
                onClick={onStopGenerating}
                aria-label="Stop generation"
                className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#3B1D24] text-[#FCA5A5] transition-colors hover:bg-[#52242F]"
              >
                <Square className="h-3 w-3 fill-current" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                aria-label="Send message to UOR-R4 Agent"
                className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#4F8BFF] text-white transition-colors hover:bg-[#3B7AF5] disabled:bg-[#222733] disabled:text-[#5E6778]"
              >
                <ArrowUp className="h-4 w-4" />
              </button>
            )}
          </div>

          {/* Model & Serving Popover */}
          {showModelPopover && (
            <div className="absolute bottom-11 left-2 z-30 w-64 space-y-2 rounded-lg border border-[#2A3040] bg-[#151821] p-2.5 shadow-2xl">
              <div className="space-y-0.5 border-b border-[#222632] pb-2">
                <div className="font-mono text-xs font-medium text-white">{activeModelShort}</div>
                <div className="font-mono text-[10.5px] text-[#7A8499]">
                  {activeBackendShort} · 0 MatMul · {activeFilePath.split('/').pop()}
                </div>
              </div>

              <div className="space-y-1">
                <button
                  type="button"
                  onClick={onToggleSpeculativeD11}
                  aria-pressed={useSpeculativeD11}
                  className="flex w-full items-center justify-between rounded px-2 py-1.5 text-xs text-[#C5CBD6] transition-colors hover:bg-[#1E2432] hover:text-white"
                >
                  <span>D11 Speculative Verify</span>
                  <span className={`font-mono text-[11px] ${useSpeculativeD11 ? 'text-[#4ADE80]' : 'text-[#7A8499]'}`}>
                    {useSpeculativeD11 ? 'On' : 'Off'}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={onToggleSparsemax}
                  aria-pressed={useSparsemax}
                  className="flex w-full items-center justify-between rounded px-2 py-1.5 text-xs text-[#C5CBD6] transition-colors hover:bg-[#1E2432] hover:text-white"
                >
                  <span>Tsallis-16 (0 Softmax)</span>
                  <span className={`font-mono text-[11px] ${useSparsemax ? 'text-[#4ADE80]' : 'text-[#F59E0B]'}`}>
                    {useSparsemax ? 'On' : 'A/B'}
                  </span>
                </button>
              </div>

              <button
                type="button"
                onClick={() => {
                  setShowModelPopover(false);
                  onOpenModels();
                }}
                className="flex w-full items-center justify-center gap-1.5 rounded-md border border-[#2A3244] bg-[#1B202C] px-2.5 py-1.5 text-xs font-medium text-[#93B8FF] transition-colors hover:border-[#4F8BFF] hover:text-white"
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
                <span>Manage / Upload Models</span>
              </button>
            </div>
          )}
        </form>
      </div>
    </aside>
  );
}
