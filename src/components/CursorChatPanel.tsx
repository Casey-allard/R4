import { memo, useDeferredValue, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowDown,
  ArrowUp,
  AtSign,
  Bookmark,
  BookOpen,
  Check,
  CheckCircle2,
  History,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Circle,
  Columns2,
  Copy,
  Download,
  ExternalLink,
  FileCheck2,
  FileCode2,
  FileText,
  FolderInput,
  GitBranch,
  GitMerge,
  GitPullRequest,
  Globe,
  ListPlus,
  Loader2,
  Maximize2,
  Mic,
  MicOff,
  Orbit,
  Paperclip,
  Pencil,
  Play,
  RotateCcw,
  Search,
  SendHorizontal,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  Upload,
  WifiOff,
  Workflow,
  Wrench,
  X,
} from 'lucide-react';
import {
  AntigravityTaskBoundaryCard,
  AntigravityTurnReviewCard,
} from './AntigravityTurnCards';
import { ChangedFilesReviewBar } from './ChangedFilesReviewBar';
import { ComposerContextMeter } from './ComposerContextMeter';
import { HopfBrandMark, HopfPulseGlyph } from './StudioGraphics';
import { AgentArtifact, AgentTaskStep, DynamicAgentToolName } from '../engine/agentToolHarness';
import {
  ChatMode,
  D11StepReport,
  LiveManifoldSnapshot,
  LiveTokenEvent,
  ProposedCodeEdit,
  StudioToolCallLog,
  WorkspaceFile,
} from '../engine/d11Runtime';
import type { ActiveGitHubPrState } from './GitHubPrDrawer';
import { ConvertedModelStatus } from '../engine/convertedModelClient';
import { ConversionProgressEvent } from '../engine/safetensorsConverter';

import {
  applyMentionSelection,
  buildAvailableChatModels,
  ChatModelTarget,
  EndpointProfile,
  extractMentionQuery,
  parseSlashCommand,
  SLASH_COMMANDS,
  SlashCommandName,
  THINKING_BUDGET_PRESETS,
  ThinkingBudgetSetting,
} from '../engine/chatRuntimeLogic';
import { PromptSnippet } from '../engine/promptSnippets';
import { TurnCheckpoint } from '../engine/diffAndCheckpoints';
import {
  DiscoveredProjectRule,
  DiscoveredSlashWorkflow,
} from '../engine/projectRulesAndWorkflows';
import { cleanReasoningPreviewLine, extractMermaidCodeFromMarkdown, parseMarkdownBlocks } from '../engine/markdownBlocks';
import { PREBUILT_UOR_R4_MODELS } from '../engine/uorBinaryExport';
import { DisplayMathBlock, InlineMarkdownWithMath } from './MathMarkdown';
import { HtmlSandboxPreviewCard, MermaidDiagramCard } from './ArtifactVisualRenderer';
import { VisualLightboxModal } from './VisualLightboxModal';
import { InteractiveDecisionCard } from './InteractiveDecisionCard';
import {
  extractInteractiveQuestions,
  stripAskQuestionBlocks,
} from '../engine/interactiveAgentCards';

export interface ChatImageAttachment {
  readonly id: string;
  readonly name: string;
  readonly mimeType: string;
  readonly dataUrl: string;
  readonly sizeBytes: number;
}

export interface ChatInlineVisual {
  readonly name: string;
  readonly title: string;
  readonly kind: 'svg' | 'html' | 'mermaid';
  readonly content: string;
}

function extractQuickChoicePills(markdown: string): string[] {
  if (!markdown || markdown.length < 24) return [];
  const trimmed = markdown.trim();
  const tail = trimmed.split('\n').slice(-8);
  const tailJoined = tail.join(' ');
  const hasPrompt =
    /\?\s*$/.test(trimmed) ||
    /\b(how do you want|which option|choose|proceed|reply with|pick one)\b/i.test(tailJoined);
  if (!hasPrompt) return [];
  const choices: string[] = [];
  for (const ln of tail) {
    const m = /^\s*(?:\d+[.)]|[-*])\s+\*{0,2}([^*\n]{4,64}?)\*{0,2}(?:\s*[:—-]|$)/.exec(ln);
    if (m) {
      const label = m[1].trim();
      if (label && !/^https?:/i.test(label) && choices.length < 4) {
        choices.push(label);
      }
    }
  }
  return choices.length >= 2 ? choices : [];
}

export type ExtraContextKind = 'terminal' | 'diff' | 'trace' | 'artifact';

export type HarnessTarget = ChatModelTarget;

export interface BrowserEndpointState {
  baseUrl: string;
  models: string[];
  discovered: boolean;
  error?: string;
}

export interface LiveStreamMetrics {
  readonly ttftMs?: number;
  readonly elapsedMs: number;
  readonly streamedTokens: number;
  readonly streamTokPerSec: number;
  readonly d11IngestTokPerSec: number;
  readonly d11ComputeUs: number;
  readonly modelName?: string;
}

export type ToolApprovalDecision = 'allow' | 'allow-session' | 'reject';

export interface PendingToolApproval {
  readonly id: string;
  readonly name: DynamicAgentToolName;
  readonly summary: string;
  readonly args: Record<string, unknown>;
  readonly argsPreview?: string;
}

export interface ChatMessage {
  readonly id: string;
  readonly role: 'user' | 'assistant';
  readonly content: string;
  /** Exact formatted user prompt sent to the model so follow-up turns preserve byte-identical KV prefixes. */
  readonly modelPrompt?: string;
  /** Exact untrimmed assistant text emitted by the local model on non-tool turns for 100% KV prefix reuse. */
  readonly modelRawReply?: string;
  readonly mode: ChatMode;
  readonly engineLabel?: string;
  readonly attachedPaths?: readonly string[];
  readonly attachedImages?: readonly ChatImageAttachment[];
  readonly proposedEdit?: ProposedCodeEdit;
  readonly stepReport?: D11StepReport;
  readonly toolCalls?: readonly StudioToolCallLog[];
  readonly taskSteps?: readonly AgentTaskStep[];
  readonly artifactNames?: readonly string[];
  readonly inlineVisuals?: readonly ChatInlineVisual[];
  readonly activeToolName?: string;
  /** Engine telemetry / trace summary lines. */
  readonly thoughtText?: string;
  /** Cleanly separated model reasoning text (<think> / thought channel). */
  readonly modelReasoning?: string;
  /** Live prefill progress counters while computing KV prefix. */
  readonly prefillProgress?: {
    readonly done: number;
    readonly total: number;
    readonly cached: number;
  };
  /** Number of prompt tokens reused from KV cache on this turn. */
  readonly kvCachedTokens?: number;
  readonly liveTokens?: readonly LiveTokenEvent[];
  readonly streamStats?: LiveStreamMetrics;
  readonly isStreaming?: boolean;
  readonly streamPhase?: 'thinking' | 'tool' | 'streaming' | 'done';
  readonly distilledTokens?: number;
  readonly isError?: boolean;
  readonly timestamp: string;
}

interface CursorChatPanelProps {
  variant?: 'center' | 'sidebar';
  messages: readonly ChatMessage[];
  files: readonly WorkspaceFile[];
  activeFilePath: string;
  attachedPaths: readonly string[];
  onToggleAttachFile: (path: string) => void;
  allowOnlineTools: boolean;
  onToggleOnlineTools: () => void;
  isGenerating: boolean;
  onStopGenerating: () => void;
  onSendMessage: (text: string, attachedImages?: readonly ChatImageAttachment[]) => void;
  onEditMessage: (messageId: string, newText: string) => void;
  onRegenerateMessage: (messageId: string) => void;
  onExecuteSlashCommand: (name: SlashCommandName, args: string) => void;
  onApplyProposedEdit: (edit: ProposedCodeEdit) => void;
  onInspectTrace: () => void;
  onOpenModels: () => void;
  onQuickLoadCheckpoint?: () => void;
  convertedStatus: ConvertedModelStatus;
  convertProgress: ConversionProgressEvent | null;
  isConvertingModel: boolean;
  onAbortConvert: () => void;
  harnessTarget: HarnessTarget;
  onChangeHarnessTarget: (target: HarnessTarget) => void;
  nativeUorlModel?: {
    readonly filename: string;
    readonly version: number;
    readonly backend: string;
  } | null;
  endpointProfiles: readonly EndpointProfile[];
  pendingApproval: PendingToolApproval | null;
  onResolveApproval: (decision: ToolApprovalDecision) => void;
  onOpenArtifactByName: (name: string) => void;
  onOpenFile: (path: string) => void;
  onOpenFileAtLine?: (path: string, line?: number) => void;
  onUploadFilesFromChat?: () => void;
  onDropFilesToChat?: (files: FileList) => void;
  onOpenLocalFolder?: () => void;
  localImportNotice?: string | null;
  onClearLocalImportNotice?: () => void;
  chatMode: ChatMode;
  onChangeChatMode: (mode: ChatMode) => void;
  projectWorkflows?: readonly DiscoveredSlashWorkflow[];
  projectRules?: readonly DiscoveredProjectRule[];
  projectRulesEnabled?: boolean;
  onToggleProjectRules?: () => void;
  checkpointsByMessageId?: Record<string, TurnCheckpoint>;
  onRewindToCheckpoint?: (checkpoint: TurnCheckpoint) => void;
  onExecuteWorkflow?: (workflow: DiscoveredSlashWorkflow, args: string) => void;
  onOpenDiffForFile?: (path: string) => void;
  onRunCommandInTerminal?: (command: string) => void;
  onRunPythonCode?: (code: string) => void;
  onToggleTaskStep?: (messageId: string, stepIndex: number) => void;
  onRunTaskStep?: (stepTitle: string) => void;
  onExecuteTaskPlan?: (steps: readonly AgentTaskStep[]) => void;
  modifiedPaths?: readonly string[];
  onAcceptFile?: (path: string) => void;
  onRevertFile?: (path: string) => void;
  onAcceptAllFiles?: () => void;
  onRevertAllFiles?: () => void;
  maxContextTokens?: number;
  queuedMessages?: readonly string[];
  onQueueMessage?: (text: string) => void;
  onRemoveQueuedMessage?: (index: number) => void;
  onSendQueuedNow?: (index: number) => void;
  onForkFromMessage?: (messageId: string) => void;
  onApplyCodeBlock?: (code: string, lang: string) => void;
  onPreviewCodeBlockDiff?: (code: string, lang: string) => void;
  onApproveArtifactByName?: (name: string) => void;
  snippets?: readonly PromptSnippet[];
  onAddSnippet?: (title: string, prompt: string) => void;
  onDeleteSnippet?: (id: string) => void;
  openSnippetsNonce?: number;
  preserve4DFiber?: boolean;
  onToggle4DFiber?: () => void;
  thinkingBudget?: ThinkingBudgetSetting;
  onChangeThinkingBudget?: (next: ThinkingBudgetSetting) => void;
  toolPolicy?: 'auto' | 'review';
  onChangeToolPolicy?: (next: 'auto' | 'review') => void;
  extraContextChips?: readonly ExtraContextKind[];
  onToggleExtraContext?: (kind: ExtraContextKind) => void;
  hasTerminalOutput?: boolean;
  hasLatestTrace?: boolean;
  artifactCount?: number;
  artifacts?: readonly AgentArtifact[];
  onQuickLoadPresetModel?: (url: string, label: string) => void;
  onImportModelUrl?: (url: string) => void;
  onRestoreOfflineModel?: () => void;
  isRestoringOfflineModel?: boolean;
  /** Optional external prompt injection request (e.g. snippet inserted from Command Palette). */
  pendingComposerInsert?: { readonly text: string; readonly nonce: number } | null;
  manifold?: LiveManifoldSnapshot;
  activeStreamPhase?: 'thinking' | 'tool' | 'streaming' | 'done';
  activeToolName?: string;
  activePlanSteps?: readonly AgentTaskStep[];
  activePlanMessageId?: string | null;
  onOpenTelemetry?: () => void;
  onOpenPrDrawer?: (mode?: 'create' | 'review') => void;
  activeGitHubPr?: ActiveGitHubPrState | null;
}

const STARTER_CARDS = [
  {
    id: 'hopf-python',
    title: '4D Hopf Python Plot',
    prompt: 'Run Python to plot a 4D Hopf fibration projection and summarize the fiber twist.',
    badgeClass: 'bg-[#38BDF8]/12 text-[#7DD3FC] ring-[#38BDF8]/25',
    kind: 'orbit' as const,
  },
  {
    id: 'alpine-vm',
    title: 'Linux 6.18 VM',
    prompt: 'Boot the Linux VM, run uname -a, and inspect the workspace files.',
    badgeClass: 'bg-[#34D399]/12 text-[#6EE7B7] ring-[#34D399]/25',
    kind: 'terminal' as const,
  },
  {
    id: 'e8-mermaid',
    title: 'E8 Mermaid Architecture',
    prompt: 'Explain E8 = H4 + phi*H4 with a live Mermaid architecture diagram artifact.',
    badgeClass: 'bg-[#A78BFA]/12 text-[#C4B5FD] ring-[#A78BFA]/25',
    kind: 'mermaid' as const,
  },
  {
    id: 'hopf-audit',
    title: 'Hopf Q30 Code Audit',
    prompt: 'Read src/engine/hopf_s3_q30.ts and plan an optimization checklist.',
    badgeClass: 'bg-[#FBBF24]/12 text-[#FDE68A] ring-[#FBBF24]/25',
    kind: 'code' as const,
  },
];

const STARTER_PROMPTS = STARTER_CARDS.map((c) => c.prompt);

const CODE_LANG_LABELS: Record<string, string> = {
  ts: 'TypeScript',
  tsx: 'TSX',
  typescript: 'TypeScript',
  js: 'JavaScript',
  jsx: 'JSX',
  javascript: 'JavaScript',
  rs: 'Rust',
  rust: 'Rust',
  sh: 'Bash',
  bash: 'Bash',
  shell: 'Shell',
  json: 'JSON',
  py: 'Python',
  python: 'Python',
  md: 'Markdown',
  markdown: 'Markdown',
  css: 'CSS',
  html: 'HTML',
};

const CODE_TOKEN_REGEX =
  /(\/\/.*$|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b(?:import|export|from|const|let|var|function|return|async|await|type|interface|readonly|class|extends|implements|new|if|else|for|while|switch|case|break|continue|try|catch|throw|typeof|keyof|as|in|of|true|false|null|undefined|pub|fn|struct|impl|enum|match|mut|use|mod)\b|\b(?:string|number|boolean|void|unknown|never|Record|Array|Promise|Int32Array|Uint16Array|Float32Array|BigInt|Map|Set)\b|\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?\b)/g;

const KEYWORD_SET = new Set([
  'import', 'export', 'from', 'const', 'let', 'var', 'function', 'return', 'async', 'await',
  'type', 'interface', 'readonly', 'class', 'extends', 'implements', 'new', 'if', 'else',
  'for', 'while', 'switch', 'case', 'break', 'continue', 'try', 'catch', 'throw', 'typeof',
  'keyof', 'as', 'in', 'of', 'true', 'false', 'null', 'undefined', 'pub', 'fn', 'struct',
  'impl', 'enum', 'match', 'mut', 'use', 'mod',
]);

const TYPE_SET = new Set([
  'string', 'number', 'boolean', 'void', 'unknown', 'never', 'Record', 'Array', 'Promise',
  'Int32Array', 'Uint16Array', 'Float32Array', 'BigInt', 'Map', 'Set',
]);

function highlightCodeLine(line: string): React.ReactNode[] {
  if (!line) return [' '];
  const out: React.ReactNode[] = [];
  let lastIndex = 0;
  CODE_TOKEN_REGEX.lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = CODE_TOKEN_REGEX.exec(line)) !== null) {
    if (match.index > lastIndex) {
      out.push(line.slice(lastIndex, match.index));
    }
    const token = match[0];
    let cls = 'text-[#E2E6EE]';
    if (token.startsWith('//') || token.startsWith('/*')) {
      cls = 'text-[#6A7387] italic';
    } else if (token.startsWith('"') || token.startsWith("'") || token.startsWith('`')) {
      cls = 'text-[#86EFAC]';
    } else if (KEYWORD_SET.has(token)) {
      cls = 'text-[#93B8FF]';
    } else if (TYPE_SET.has(token)) {
      cls = 'text-[#67E8F9]';
    } else if (/^(0x|\d)/.test(token)) {
      cls = 'text-[#FCD34D]';
    }
    out.push(
      <span key={key++} className={cls}>
        {token}
      </span>
    );
    lastIndex = match.index + token.length;
  }

  if (lastIndex < line.length) {
    out.push(line.slice(lastIndex));
  }
  return out;
}

const SHELL_CODE_LANGS = new Set(['bash', 'sh', 'shell', 'zsh', 'console']);
const PYTHON_CODE_LANGS = new Set(['py', 'python', 'python3']);

function stripMarkdownToPlainText(markdown: string): string {
  return markdown
    .replace(/```[a-zA-Z0-9_-]*\n?([\s\S]*?)```/g, (_, code: string) => code.trimEnd())
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/\*\*(.*?)\*\*/g, '$1')
    .replace(/__(.*?)__/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/^\s*>\s?/gm, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

const SimpleMarkdown = memo(function SimpleMarkdown({
  text,
  compact = false,
  onRunCommand,
  onRunPython,
  onApplyCode,
  onPreviewCodeDiff,
  activeFileName,
  workspacePaths,
  onOpenFileAtLine,
}: {
  text: string;
  compact?: boolean;
  onRunCommand?: (command: string) => void;
  onRunPython?: (code: string) => void;
  onApplyCode?: (code: string, lang: string) => void;
  onPreviewCodeDiff?: (code: string, lang: string) => void;
  activeFileName?: string;
  workspacePaths?: readonly string[];
  onOpenFileAtLine?: (path: string, line?: number) => void;
}) {
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [appliedIdx, setAppliedIdx] = useState<number | null>(null);
  const blocks = parseMarkdownBlocks(text);

  return (
    <div
      className={
        compact
          ? 'space-y-1.5 text-[12px] leading-relaxed text-[#A1A1AA]'
          : 'space-y-2.5 text-[14px] leading-[1.65] text-[#F4F4F6]'
      }
    >
      {blocks.map((block, idx) => {
        if (block.kind === 'math') {
          return <DisplayMathBlock key={idx} tex={block.tex} compact={compact} />;
        }

        if (block.kind === 'code') {
          const rawLang = block.lang;
          const code = block.code;
          const codeLines = code.split('\n');
          const displayLang = CODE_LANG_LABELS[rawLang] ?? (rawLang || 'Code');
          const lowerLang = rawLang.toLowerCase();
          if (lowerLang === 'mermaid' && !compact && code.trim().length > 0) {
            return (
              <div key={idx} data-testid="inline-mermaid-block">
                <MermaidDiagramCard code={code} />
              </div>
            );
          }
          const isShell = SHELL_CODE_LANGS.has(lowerLang);
          const isPythonBlock = PYTHON_CODE_LANGS.has(lowerLang);
          const canRunInTerminal = Boolean(
            onRunCommand && isShell && code.trim().length > 0
          );
          const canRunInPython = Boolean(
            onRunPython && isPythonBlock && code.trim().length > 0
          );
          const canApplyToFile = Boolean(
            onApplyCode && !isShell && code.trim().length > 0
          );

          if (compact) {
            return (
              <pre
                key={idx}
                className="overflow-x-auto rounded-lg border border-white/[0.06] bg-[#06080D]/84 px-2.5 py-2 font-mono text-[11px] leading-[1.55] text-[#D6DCE8] backdrop-blur-sm"
              >
                <code>{code}</code>
              </pre>
            );
          }

          return (
            <div
              key={idx}
              data-testid="code-window"
              className="overflow-hidden rounded-xl border border-white/[0.06] bg-[#07090F]/86 backdrop-blur-md"
            >
              <div className="flex items-center justify-between border-b border-white/[0.05] bg-white/[0.025] px-3 py-1.5 text-[11px] text-[#8B92A0]">
                <div className="flex items-center gap-2">
                  <FileCode2 className="h-3.5 w-3.5 text-[#7AA8FF]" />
                  <span className="font-mono font-medium text-[#D6DCE8]">{displayLang}</span>
                  <span className="font-mono text-[10px] tabular-nums text-[#636C7E]">
                    {codeLines.length} {codeLines.length === 1 ? 'line' : 'lines'}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  {canRunInTerminal && onRunCommand && (
                    <button
                      type="button"
                      data-testid="code-run-terminal-btn"
                      onClick={() => onRunCommand(code.trim())}
                      title="Run in Mini-Linux Terminal"
                      className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[#6EE7B7] transition-colors hover:bg-[#142820] hover:text-white"
                    >
                      <Play className="h-3 w-3" />
                      <span>Run</span>
                    </button>
                  )}
                  {canRunInPython && onRunPython && (
                    <button
                      type="button"
                      data-testid="code-run-python-btn"
                      onClick={() => onRunPython(code.trim())}
                      title="Run Python 3.12 in Pyodide & capture plots"
                      className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[#6EE7B7] transition-colors hover:bg-[#142820] hover:text-white"
                    >
                      <Play className="h-3 w-3" />
                      <span>Run</span>
                    </button>
                  )}
                  {canApplyToFile && onPreviewCodeDiff && (
                    <button
                      type="button"
                      data-testid="code-review-diff-btn"
                      onClick={() => onPreviewCodeDiff(code, rawLang)}
                      title={
                        activeFileName
                          ? `Preview diff against ${activeFileName} in Editor`
                          : 'Preview diff in Editor before committing'
                      }
                      className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[#7DD3FC] transition-colors hover:bg-[#152238] hover:text-white"
                    >
                      <Columns2 className="h-3 w-3" />
                      <span>Diff</span>
                    </button>
                  )}
                  {canApplyToFile && onApplyCode && (
                    <button
                      type="button"
                      data-testid="code-apply-file-btn"
                      onClick={() => {
                        onApplyCode(code, rawLang);
                        setAppliedIdx(idx);
                        setTimeout(() => setAppliedIdx(null), 1600);
                      }}
                      title={
                        activeFileName
                          ? `Apply code to ${activeFileName}`
                          : 'Apply code to active file'
                      }
                      className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[#93B8FF] transition-colors hover:bg-[#152238] hover:text-white"
                    >
                      {appliedIdx === idx ? (
                        <Check className="h-3 w-3 text-[#4ADE80]" />
                      ) : (
                        <FileCheck2 className="h-3 w-3" />
                      )}
                      <span>{appliedIdx === idx ? 'Applied' : 'Apply'}</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(code).catch(() => {});
                      setCopiedIdx(idx);
                      setTimeout(() => setCopiedIdx(null), 1500);
                    }}
                    className="flex items-center gap-1 rounded px-1.5 py-0.5 transition-colors hover:bg-[#191F2D] hover:text-white"
                  >
                    {copiedIdx === idx ? (
                      <Check className="h-3 w-3 text-[#4ADE80]" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    <span>{copiedIdx === idx ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
              </div>
              <div className="overflow-x-auto py-2.5 font-mono text-[12px] leading-[1.6]">
                {codeLines.map((line, lineIdx) => (
                  <div
                    key={lineIdx}
                    className="flex px-3 hover:bg-[#121622]/60"
                  >
                    <span className="mr-4 w-6 shrink-0 select-none text-right text-[10.5px] tabular-nums text-[#4E5668]">
                      {lineIdx + 1}
                    </span>
                    <span className="whitespace-pre text-[#E2E6EE]">
                      {highlightCodeLine(line)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          );
        }

        const lines = block.text.split('\n');
        const elements: React.ReactNode[] = [];
        let i = 0;

        const renderInline = (line: string) => (
          <InlineMarkdownWithMath
            text={line}
            workspacePaths={workspacePaths}
            onOpenFileAtLine={onOpenFileAtLine}
          />
        );

        while (i < lines.length) {
          const line = lines[i];
          const trimmedLine = line.trim();
          if (!trimmedLine) {
            i++;
            continue;
          }

          if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(trimmedLine)) {
            elements.push(<hr key={i} className="my-2 border-white/[0.07]" />);
            i++;
            continue;
          }

          if (trimmedLine.startsWith('# ')) {
            elements.push(
              <h2
                key={i}
                className={
                  compact
                    ? 'pt-1 text-[13px] font-semibold text-[#EDF1F8]'
                    : 'pt-1.5 text-[16px] font-semibold tracking-tight text-white'
                }
              >
                {renderInline(trimmedLine.slice(2))}
              </h2>
            );
            i++;
            continue;
          }

          if (trimmedLine.startsWith('## ')) {
            elements.push(
              <h3
                key={i}
                className={
                  compact
                    ? 'pt-0.5 text-[12.5px] font-semibold text-[#E5EAF4]'
                    : 'pt-1.5 text-[15px] font-semibold text-white'
                }
              >
                {renderInline(trimmedLine.slice(3))}
              </h3>
            );
            i++;
            continue;
          }

          if (trimmedLine.startsWith('### ') || trimmedLine.startsWith('#### ')) {
            const headingText = trimmedLine.replace(/^#{3,4}\s+/, '');
            elements.push(
              <h4
                key={i}
                className={
                  compact
                    ? 'pt-0.5 text-[12px] font-semibold text-[#DCE3F0]'
                    : 'pt-1 text-sm font-semibold text-[#F0F4FA]'
                }
              >
                {renderInline(headingText)}
              </h4>
            );
            i++;
            continue;
          }

          if (trimmedLine.startsWith('> ')) {
            const quoteLines: string[] = [];
            while (i < lines.length && lines[i].trim().startsWith('> ')) {
              quoteLines.push(lines[i].trim().slice(2));
              i++;
            }
            elements.push(
              <blockquote
                key={`bq-${i}`}
                className="rounded-lg bg-[#07090D]/72 px-3.5 py-2 text-[13px] italic text-[#B8C2D6] ring-1 ring-inset ring-white/[0.04] backdrop-blur-sm"
              >
                {quoteLines.map((ql, qi) => (
                  <p key={qi}>{renderInline(ql)}</p>
                ))}
              </blockquote>
            );
            continue;
          }

          if (trimmedLine.startsWith('|') && i + 1 < lines.length && lines[i + 1].includes('---')) {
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
              <div key={`tbl-${i}`} className="overflow-x-auto rounded-xl border border-white/[0.06] bg-[#07090D]/75 backdrop-blur-sm">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-white/[0.06] bg-white/[0.025] text-[#A2ACC0]">
                      {headerCells.map((h, hi) => (
                        <th key={hi} className="px-2.5 py-1.5 font-medium">
                          {renderInline(h)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r, ri) => (
                      <tr key={ri} className="border-b border-white/[0.04] last:border-b-0">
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

          if (/^\d+\.\s/.test(trimmedLine)) {
            const orderedItems: string[] = [];
            while (i < lines.length && /^\d+\.\s/.test(lines[i].trim())) {
              orderedItems.push(lines[i].trim().replace(/^\d+\.\s+/, ''));
              i++;
            }
            elements.push(
              <ol
                key={`ol-${i}`}
                className="list-decimal space-y-1.5 pl-5 marker:font-mono marker:text-[12px] marker:text-[#6B7487]"
              >
                {orderedItems.map((item, li) => (
                  <li key={li}>{renderInline(item)}</li>
                ))}
              </ol>
            );
            continue;
          }

          if (/^[-*]\s/.test(trimmedLine)) {
            const listItems: string[] = [];
            while (i < lines.length && /^[-*]\s/.test(lines[i].trim())) {
              listItems.push(lines[i].trim().replace(/^[-*]\s+/, ''));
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

        return (
          <div key={idx} className="space-y-2">
            {elements}
          </div>
        );
      })}
    </div>
  );
});

function DeferredMarkdownMessage({
  text,
  isStreaming,
  onRunCommand,
  onRunPython,
  onApplyCode,
  onPreviewCodeDiff,
  activeFileName,
  workspacePaths,
  onOpenFileAtLine,
}: {
  text: string;
  isStreaming: boolean;
  onRunCommand?: (command: string) => void;
  onRunPython?: (code: string) => void;
  onApplyCode?: (code: string, lang: string) => void;
  onPreviewCodeDiff?: (code: string, lang: string) => void;
  activeFileName?: string;
  workspacePaths?: readonly string[];
  onOpenFileAtLine?: (path: string, line?: number) => void;
}) {
  const deferredText = useDeferredValue(text);
  const renderedText = isStreaming ? deferredText : text;

  return (
    <div>
      <SimpleMarkdown
        text={renderedText}
        onRunCommand={onRunCommand}
        onRunPython={onRunPython}
        onApplyCode={onApplyCode}
        onPreviewCodeDiff={onPreviewCodeDiff}
        activeFileName={activeFileName}
        workspacePaths={workspacePaths}
        onOpenFileAtLine={onOpenFileAtLine}
      />
      {isStreaming && (
        <span
          aria-hidden="true"
          className="ml-1 inline-block h-3.5 w-1.5 animate-pulse rounded-xs bg-[#7AA8FF] align-middle"
        />
      )}
    </div>
  );
}

export function CursorChatPanel({
  variant = 'center',
  messages,
  files,
  activeFilePath,
  attachedPaths,
  onToggleAttachFile,
  allowOnlineTools,
  onToggleOnlineTools,
  isGenerating,
  onStopGenerating,
  onSendMessage,
  onEditMessage,
  onRegenerateMessage,
  onExecuteSlashCommand,
  onApplyProposedEdit,
  onInspectTrace,
  onOpenModels,
  onQuickLoadCheckpoint,
  convertedStatus,
  convertProgress,
  isConvertingModel,
  onAbortConvert,
  harnessTarget,
  onChangeHarnessTarget,
  nativeUorlModel,
  endpointProfiles,
  pendingApproval,
  onResolveApproval,
  onOpenArtifactByName,
  onOpenFile,
  onOpenFileAtLine,
  onUploadFilesFromChat,
  onDropFilesToChat,
  onOpenLocalFolder,
  localImportNotice,
  onClearLocalImportNotice,
  chatMode,
  onChangeChatMode,
  projectWorkflows = [],
  projectRules = [],
  projectRulesEnabled = true,
  onToggleProjectRules,
  checkpointsByMessageId = {},
  onRewindToCheckpoint,
  onExecuteWorkflow,
  onOpenDiffForFile,
  onRunCommandInTerminal,
  onRunPythonCode,
  onToggleTaskStep,
  onRunTaskStep,
  onExecuteTaskPlan,
  modifiedPaths = [],
  onAcceptFile,
  onRevertFile,
  onAcceptAllFiles,
  onRevertAllFiles,
  maxContextTokens = 4096,
  queuedMessages = [],
  onQueueMessage,
  onRemoveQueuedMessage,
  onSendQueuedNow,
  onForkFromMessage,
  onApplyCodeBlock,
  onPreviewCodeBlockDiff,
  onApproveArtifactByName,
  snippets = [],
  onAddSnippet,
  onDeleteSnippet,
  openSnippetsNonce = 0,
  preserve4DFiber: _preserve4DFiber = true,
  onToggle4DFiber: _onToggle4DFiber,
  thinkingBudget = 'auto',
  onChangeThinkingBudget,
  toolPolicy = 'auto',
  onChangeToolPolicy,
  extraContextChips = [],
  onToggleExtraContext,
  hasTerminalOutput = false,
  hasLatestTrace = false,
  artifactCount = 0,
  artifacts = [],
  onQuickLoadPresetModel,
  onImportModelUrl,
  onRestoreOfflineModel,
  isRestoringOfflineModel = false,
  pendingComposerInsert = null,
  manifold,
  activeStreamPhase = 'done',
  activeToolName,
  activePlanSteps = [],
  activePlanMessageId = null,
  onOpenTelemetry,
  onOpenPrDrawer,
  activeGitHubPr = null,
}: CursorChatPanelProps) {
  const [input, setInput] = useState('');
  const [cursorPos, setCursorPos] = useState(0);
  const [isDraggingFiles, setIsDraggingFiles] = useState(false);
  const [showContextPicker, setShowContextPicker] = useState(false);
  const [showModelPopover, setShowModelPopover] = useState(false);
  const [showRulesPopover, setShowRulesPopover] = useState(false);
  const [showSnippetsPopover, setShowSnippetsPopover] = useState(false);
  const [showQuickControlsPopover, setShowQuickControlsPopover] = useState(false);
  const [snippetTitleDraft, setSnippetTitleDraft] = useState('');
  const [toggledThoughtIds, setToggledThoughtIds] = useState<Record<string, boolean>>({});
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);
  const [copiedPlainMsgId, setCopiedPlainMsgId] = useState<string | null>(null);
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState('');
  const [popupIndex, setPopupIndex] = useState(0);
  const [dismissedAutocomplete, setDismissedAutocomplete] = useState(false);
  const [isAtBottom, setIsAtBottom] = useState(true);
  const [lightboxVisual, setLightboxVisual] = useState<ChatInlineVisual | null>(null);
  const [pendingImages, setPendingImages] = useState<ChatImageAttachment[]>([]);
  const [isVoiceListening, setIsVoiceListening] = useState(false);
  const speechRecRef = useRef<{ stop: () => void } | null>(null);
  const [historyCursor, setHistoryCursor] = useState<number>(-1);
  const [approvalDetailsOpen, setApprovalDetailsOpen] = useState(false);
  const [modelUrlDraft, setModelUrlDraft] = useState('');
  const [showFocusChecklist, setShowFocusChecklist] = useState(false);

  const speechApiSupported =
    typeof window !== 'undefined' &&
    Boolean(
      (window as unknown as { SpeechRecognition?: unknown; webkitSpeechRecognition?: unknown })
        .SpeechRecognition ||
        (window as unknown as { SpeechRecognition?: unknown; webkitSpeechRecognition?: unknown })
          .webkitSpeechRecognition
    );

  const ingestImageFiles = (fileList: FileList | readonly File[]) => {
    const imgs = Array.from(fileList).filter(
      (f) => f.type.startsWith('image/') && f.size <= 5 * 1024 * 1024
    );
    if (imgs.length === 0) return false;
    imgs.slice(0, 4).forEach((file) => {
      const reader = new FileReader();
      reader.onload = () => {
        const dataUrl = typeof reader.result === 'string' ? reader.result : '';
        if (!dataUrl) return;
        setPendingImages((prev) =>
          [
            ...prev,
            {
              id: `img-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              name: file.name || 'screenshot.png',
              mimeType: file.type || 'image/png',
              dataUrl,
              sizeBytes: file.size,
            },
          ].slice(-4)
        );
      };
      reader.readAsDataURL(file);
    });
    return true;
  };

  useEffect(() => {
    return () => {
      try {
        speechRecRef.current?.stop();
      } catch {
        // ignore cleanup error
      }
    };
  }, []);

  const toggleVoiceDictation = () => {
    if (isVoiceListening) {
      try {
        speechRecRef.current?.stop();
      } catch {
        // ignore
      }
      speechRecRef.current = null;
      setIsVoiceListening(false);
      return;
    }
    const win = window as unknown as {
      SpeechRecognition?: new () => {
        continuous: boolean;
        interimResults: boolean;
        lang: string;
        onresult: ((ev: { results: ArrayLike<{ 0?: { transcript?: string } }> }) => void) | null;
        onerror: (() => void) | null;
        onend: (() => void) | null;
        start: () => void;
        stop: () => void;
      };
      webkitSpeechRecognition?: new () => {
        continuous: boolean;
        interimResults: boolean;
        lang: string;
        onresult: ((ev: { results: ArrayLike<{ 0?: { transcript?: string } }> }) => void) | null;
        onerror: (() => void) | null;
        onend: (() => void) | null;
        start: () => void;
        stop: () => void;
      };
    };
    const Rec = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (!Rec) return;
    try {
      const rec = new Rec();
      rec.continuous = false;
      rec.interimResults = false;
      rec.lang = navigator.language || 'en-US';
      rec.onresult = (ev) => {
        const parts: string[] = [];
        for (let i = 0; i < ev.results.length; i++) {
          const t = ev.results[i]?.[0]?.transcript?.trim();
          if (t) parts.push(t);
        }
        const spoken = parts.join(' ').trim();
        if (spoken) {
          setInput((prev) => (prev.trim() ? `${prev.trimEnd()} ${spoken}` : spoken));
        }
      };
      rec.onerror = () => {
        speechRecRef.current = null;
        setIsVoiceListening(false);
      };
      rec.onend = () => {
        speechRecRef.current = null;
        setIsVoiceListening(false);
      };
      speechRecRef.current = rec;
      setIsVoiceListening(true);
      rec.start();
    } catch {
      speechRecRef.current = null;
      setIsVoiceListening(false);
    }
  };
  const [extraHistory, setExtraHistory] = useState<string[]>([]);
  const draftBeforeHistoryRef = useRef<string>('');
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const composerContainerRef = useRef<HTMLDivElement | null>(null);

  // Open Saved Snippets popover when triggered via `/snippet` slash command
  useEffect(() => {
    if (openSnippetsNonce > 0) {
      setShowSnippetsPopover(true);
      setShowContextPicker(false);
      setShowModelPopover(false);
      setShowRulesPopover(false);
      setShowQuickControlsPopover(false);
    }
  }, [openSnippetsNonce]);

  // Inject prompt text from external triggers (e.g. Command Palette snippets)
  useEffect(() => {
    if (!pendingComposerInsert || pendingComposerInsert.nonce <= 0) return;
    setInput(pendingComposerInsert.text);
    setCursorPos(pendingComposerInsert.text.length);
    window.setTimeout(() => textareaRef.current?.focus(), 25);
  }, [pendingComposerInsert]);

  // Dismiss open composer popovers on outside click or Escape key
  useEffect(() => {
    if (
      !showContextPicker &&
      !showModelPopover &&
      !showRulesPopover &&
      !showSnippetsPopover &&
      !showQuickControlsPopover
    ) {
      return;
    }
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (composerContainerRef.current && target && !composerContainerRef.current.contains(target)) {
        setShowContextPicker(false);
        setShowModelPopover(false);
        setShowRulesPopover(false);
        setShowSnippetsPopover(false);
        setShowQuickControlsPopover(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setShowContextPicker(false);
        setShowModelPopover(false);
        setShowRulesPopover(false);
        setShowSnippetsPopover(false);
        setShowQuickControlsPopover(false);
      }
    };
    document.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [
    showContextPicker,
    showModelPopover,
    showRulesPopover,
    showSnippetsPopover,
    showQuickControlsPopover,
  ]);

  const promptHistory = useMemo(() => {
    const combined: string[] = [];
    for (const m of messages) {
      if (m.role === 'user' && m.content.trim()) {
        combined.push(m.content.trim());
      }
    }
    for (const h of extraHistory) {
      if (h && combined[combined.length - 1] !== h) {
        combined.push(h);
      }
    }
    return combined;
  }, [messages, extraHistory]);

  const lastMsg = messages[messages.length - 1];
  const scrollTrigger = `${messages.length}:${lastMsg?.content.length ?? 0}:${lastMsg?.thoughtText?.length ?? 0}:${lastMsg?.toolCalls?.length ?? 0}`;

  useEffect(() => {
    const el = scrollRef.current;
    if (el && isAtBottom) {
      el.scrollTop = el.scrollHeight;
    }
  }, [scrollTrigger, isGenerating, isAtBottom]);

  // Auto-grow composer textarea cleanly from slim 1-line 40px up to 180px
  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = 'auto';
    ta.style.height = `${Math.min(180, Math.max(40, ta.scrollHeight))}px`;
  }, [input]);

  const handleScrollStream = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setIsAtBottom(distanceFromBottom < 64);
  };

  const scrollToLatest = () => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    setIsAtBottom(true);
  };

  // Active inline `/` slash command + discovered project workflow suggestions
  type UnifiedSlashOption =
    | { kind: 'builtin'; command: string; usage: string; description: string; builtin: (typeof SLASH_COMMANDS)[number] }
    | { kind: 'workflow'; command: string; usage: string; description: string; workflow: DiscoveredSlashWorkflow };

  const slashMatches = useMemo<UnifiedSlashOption[]>(() => {
    if (dismissedAutocomplete) return [];
    const trimmed = input.trimStart();
    if (!trimmed.startsWith('/') || trimmed.includes(' ') || trimmed.includes('\n')) return [];
    const q = trimmed.slice(1).toLowerCase();
    const builtins: UnifiedSlashOption[] = SLASH_COMMANDS.filter((c) => c.name.startsWith(q)).map(
      (c) => ({
        kind: 'builtin',
        command: c.command,
        usage: c.usage,
        description: c.description,
        builtin: c,
      })
    );
    const workflows: UnifiedSlashOption[] = projectWorkflows
      .filter((wf) => wf.slug.startsWith(q) || wf.title.toLowerCase().includes(q))
      .map((wf) => ({
        kind: 'workflow',
        command: wf.command,
        usage: `${wf.command} [args]`,
        description: `${wf.description} · workflow`,
        workflow: wf,
      }));
    return [...workflows, ...builtins].slice(0, 9);
  }, [input, dismissedAutocomplete, projectWorkflows]);

  // Active inline `@file` mention suggestions
  const activeMention = useMemo(
    () => (dismissedAutocomplete || slashMatches.length > 0 ? null : extractMentionQuery(input, cursorPos)),
    [input, cursorPos, dismissedAutocomplete, slashMatches.length]
  );

  interface MentionOption {
    readonly kind: 'file' | 'active' | 'modified' | ExtraContextKind;
    readonly id: string;
    readonly label: string;
    readonly detail?: string;
    readonly path?: string;
    readonly attached?: boolean;
  }

  const mentionMatches = useMemo<MentionOption[]>(() => {
    if (!activeMention) return [];
    const q = activeMention.query.toLowerCase();
    const specials: MentionOption[] = [];
    if (activeFilePath && (!q || 'active'.includes(q) || activeFilePath.toLowerCase().includes(q))) {
      specials.push({
        kind: 'active',
        id: '__active__',
        label: '@active',
        detail: activeFilePath,
        path: activeFilePath,
        attached: attachedPaths.includes(activeFilePath),
      });
    }
    if (modifiedPaths.length > 0 && (!q || 'modified'.includes(q) || 'diff'.includes(q))) {
      specials.push({
        kind: 'modified',
        id: '__modified__',
        label: '@modified',
        detail: `Attach all ${modifiedPaths.length} modified file${modifiedPaths.length === 1 ? '' : 's'}`,
      });
    }
    if (onToggleExtraContext) {
      if (!q || 'terminal'.includes(q) || 'shell'.includes(q)) {
        specials.push({
          kind: 'terminal',
          id: '__terminal__',
          label: '@terminal',
          detail: hasTerminalOutput ? 'Latest Linux/Pyodide output' : 'Current shell state',
          attached: extraContextChips.includes('terminal'),
        });
      }
      if (!q || 'diff'.includes(q) || 'changes'.includes(q)) {
        specials.push({
          kind: 'diff',
          id: '__diff__',
          label: '@diff',
          detail:
            modifiedPaths.length > 0
              ? `${modifiedPaths.length} pending file diff${modifiedPaths.length === 1 ? '' : 's'}`
              : 'Working tree clean',
          attached: extraContextChips.includes('diff'),
        });
      }
      if (!q || 'trace'.includes(q) || 'hopf'.includes(q)) {
        specials.push({
          kind: 'trace',
          id: '__trace__',
          label: '@trace',
          detail: hasLatestTrace ? 'Latest 4D Hopf token trace' : 'Active manifold snapshot',
          attached: extraContextChips.includes('trace'),
        });
      }
      if (artifactCount > 0 && (!q || 'artifact'.includes(q) || 'plan'.includes(q))) {
        specials.push({
          kind: 'artifact',
          id: '__artifact__',
          label: '@artifact',
          detail: `Active artifact (${artifactCount} total)`,
          attached: extraContextChips.includes('artifact'),
        });
      }
    }
    const fileOpts: MentionOption[] = files
      .filter((f) => {
        const short = (f.path.split('/').pop() ?? f.path).toLowerCase();
        return !q || short.includes(q) || f.path.toLowerCase().includes(q);
      })
      .slice(0, 6)
      .map((f) => ({
        kind: 'file',
        id: f.path,
        label: f.path,
        detail: modifiedPaths.includes(f.path)
          ? 'modified'
          : f.path === activeFilePath
            ? 'active'
            : undefined,
        path: f.path,
        attached: attachedPaths.includes(f.path),
      }));
    return [...specials, ...fileOpts].slice(0, 8);
  }, [
    activeMention,
    activeFilePath,
    attachedPaths,
    files,
    modifiedPaths,
    onToggleExtraContext,
    hasTerminalOutput,
    hasLatestTrace,
    artifactCount,
    extraContextChips,
  ]);

  useEffect(() => {
    setPopupIndex(0);
  }, [slashMatches.length, mentionMatches.length, activeMention?.query, input]);

  const selectSlashCommand = (opt: UnifiedSlashOption) => {
    if (opt.kind === 'workflow') {
      setInput('');
      setDismissedAutocomplete(false);
      onExecuteWorkflow?.(opt.workflow, '');
      return;
    }
    const cmd = opt.builtin;
    if (!cmd.takesArg) {
      setInput('');
      setDismissedAutocomplete(false);
      onExecuteSlashCommand(cmd.name, '');
      return;
    }
    const next = `${cmd.command} `;
    setInput(next);
    setCursorPos(next.length);
    setDismissedAutocomplete(true);
    requestAnimationFrame(() => {
      textareaRef.current?.focus();
      textareaRef.current?.setSelectionRange(next.length, next.length);
    });
  };

  const selectMentionOption = (opt: MentionOption) => {
    if (!activeMention) return;
    if (
      opt.kind === 'terminal' ||
      opt.kind === 'diff' ||
      opt.kind === 'trace' ||
      opt.kind === 'artifact'
    ) {
      if (onToggleExtraContext && !extraContextChips.includes(opt.kind)) {
        onToggleExtraContext(opt.kind);
      }
      const { nextText, nextCursor } = applyMentionSelection(input, activeMention, opt.kind);
      setInput(nextText);
      setCursorPos(nextCursor);
      setDismissedAutocomplete(false);
      requestAnimationFrame(() => {
        textareaRef.current?.focus();
        textareaRef.current?.setSelectionRange(nextCursor, nextCursor);
      });
      return;
    }
    if (opt.kind === 'modified') {
      for (const p of modifiedPaths) {
        if (!attachedPaths.includes(p)) {
          onToggleAttachFile(p);
        }
      }
      const { nextText, nextCursor } = applyMentionSelection(input, activeMention, 'modified');
      setInput(nextText);
      setCursorPos(nextCursor);
      setDismissedAutocomplete(false);
      requestAnimationFrame(() => {
        textareaRef.current?.focus();
        textareaRef.current?.setSelectionRange(nextCursor, nextCursor);
      });
      return;
    }
    const filePath = opt.path ?? opt.id;
    if (!attachedPaths.includes(filePath)) {
      onToggleAttachFile(filePath);
    }
    const { nextText, nextCursor } = applyMentionSelection(input, activeMention, filePath);
    setInput(nextText);
    setCursorPos(nextCursor);
    setDismissedAutocomplete(false);
    requestAnimationFrame(() => {
      textareaRef.current?.focus();
      textareaRef.current?.setSelectionRange(nextCursor, nextCursor);
    });
  };

  const handleSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed && pendingImages.length === 0) return;

    const outgoingText = trimmed || 'Inspect the attached screenshot(s).';
    const imagesToSend = pendingImages.length > 0 ? [...pendingImages] : undefined;

    if (isVoiceListening) {
      try {
        speechRecRef.current?.stop();
      } catch {
        // ignore
      }
      speechRecRef.current = null;
      setIsVoiceListening(false);
    }

    // If the Agent is actively streaming, queue normal follow-ups cleanly instead of blocking input
    if (isGenerating) {
      if (!outgoingText.startsWith('/') && onQueueMessage) {
        onQueueMessage(outgoingText);
        setExtraHistory((prev) =>
          prev[prev.length - 1] === outgoingText ? prev : [...prev.slice(-39), outgoingText]
        );
        setHistoryCursor(-1);
        draftBeforeHistoryRef.current = '';
        setInput('');
        setPendingImages([]);
        setShowContextPicker(false);
        setShowModelPopover(false);
        setShowRulesPopover(false);
        setShowSnippetsPopover(false);
        setShowQuickControlsPopover(false);
        setDismissedAutocomplete(false);
      }
      return;
    }

    // Check auto-discovered project slash workflows first (e.g., `/review src/foo.ts`)
    if (outgoingText.startsWith('/') && onExecuteWorkflow) {
      const spaceIdx = outgoingText.indexOf(' ');
      const cmdToken = (spaceIdx === -1 ? outgoingText : outgoingText.slice(0, spaceIdx)).toLowerCase();
      const wfArgs = spaceIdx === -1 ? '' : outgoingText.slice(spaceIdx + 1).trim();
      const matchedWf = projectWorkflows.find((wf) => wf.command.toLowerCase() === cmdToken);
      if (matchedWf) {
        setExtraHistory((prev) =>
          prev[prev.length - 1] === outgoingText ? prev : [...prev.slice(-39), outgoingText]
        );
        setHistoryCursor(-1);
        draftBeforeHistoryRef.current = '';
        setInput('');
        setPendingImages([]);
        setShowContextPicker(false);
        setShowModelPopover(false);
        setShowRulesPopover(false);
        setShowSnippetsPopover(false);
        setShowQuickControlsPopover(false);
        setDismissedAutocomplete(false);
        onExecuteWorkflow(matchedWf, wfArgs);
        return;
      }
    }

    const parsedSlash = parseSlashCommand(outgoingText);
    if (parsedSlash) {
      setExtraHistory((prev) =>
        prev[prev.length - 1] === outgoingText ? prev : [...prev.slice(-39), outgoingText]
      );
      setHistoryCursor(-1);
      draftBeforeHistoryRef.current = '';
      setInput('');
      setPendingImages([]);
      setShowContextPicker(false);
      setShowModelPopover(false);
      setShowRulesPopover(false);
      setShowSnippetsPopover(false);
      setShowQuickControlsPopover(false);
      setDismissedAutocomplete(false);
      onExecuteSlashCommand(parsedSlash.name, parsedSlash.args);
      return;
    }
    setExtraHistory((prev) =>
      prev[prev.length - 1] === outgoingText ? prev : [...prev.slice(-39), outgoingText]
    );
    setHistoryCursor(-1);
    draftBeforeHistoryRef.current = '';
    setIsAtBottom(true);
    onSendMessage(outgoingText, imagesToSend);
    setInput('');
    setPendingImages([]);
    setShowContextPicker(false);
    setShowModelPopover(false);
    setShowRulesPopover(false);
    setShowSnippetsPopover(false);
    setShowQuickControlsPopover(false);
    setDismissedAutocomplete(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Handle keyboard navigation when inline / slash or @file popup is visible
    if (slashMatches.length > 0) {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        setPopupIndex((i) => (i + 1) % slashMatches.length);
        return;
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault();
        setPopupIndex((i) => (i - 1 + slashMatches.length) % slashMatches.length);
        return;
      }
      if (e.key === 'Tab' || (e.key === 'Enter' && !e.shiftKey)) {
        e.preventDefault();
        const chosen = slashMatches[Math.min(popupIndex, slashMatches.length - 1)];
        if (chosen) selectSlashCommand(chosen);
        return;
      }
      if (e.key === 'Escape') {
        e.preventDefault();
        setDismissedAutocomplete(true);
        return;
      }
    }

    if (mentionMatches.length > 0) {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        setPopupIndex((i) => (i + 1) % mentionMatches.length);
        return;
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault();
        setPopupIndex((i) => (i - 1 + mentionMatches.length) % mentionMatches.length);
        return;
      }
      if (e.key === 'Tab' || (e.key === 'Enter' && !e.shiftKey)) {
        e.preventDefault();
        const chosen = mentionMatches[Math.min(popupIndex, mentionMatches.length - 1)];
        if (chosen) selectMentionOption(chosen);
        return;
      }
      if (e.key === 'Escape') {
        e.preventDefault();
        setDismissedAutocomplete(true);
        return;
      }
    }

    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
      return;
    }

    const ta = e.currentTarget;
    const caret = ta.selectionStart ?? 0;
    const hasSelection = ta.selectionStart !== ta.selectionEnd;

    // Up arrow cycles backward through previous commands when on the first line
    if (e.key === 'ArrowUp' && !hasSelection && promptHistory.length > 0) {
      const beforeCaret = input.slice(0, caret);
      if (!beforeCaret.includes('\n')) {
        e.preventDefault();
        if (historyCursor === -1) {
          draftBeforeHistoryRef.current = input;
          const nextIdx = promptHistory.length - 1;
          setHistoryCursor(nextIdx);
          setInput(promptHistory[nextIdx]);
        } else if (historyCursor > 0) {
          const nextIdx = historyCursor - 1;
          setHistoryCursor(nextIdx);
          setInput(promptHistory[nextIdx]);
        }
      }
      return;
    }

    // Down arrow steps forward through command history when on the last line
    if (e.key === 'ArrowDown' && !hasSelection && historyCursor !== -1) {
      const afterCaret = input.slice(caret);
      if (!afterCaret.includes('\n')) {
        e.preventDefault();
        if (historyCursor < promptHistory.length - 1) {
          const nextIdx = historyCursor + 1;
          setHistoryCursor(nextIdx);
          setInput(promptHistory[nextIdx]);
        } else {
          setHistoryCursor(-1);
          setInput(draftBeforeHistoryRef.current);
        }
      }
    }
  };

  const availableModels = useMemo(
    () =>
      buildAvailableChatModels({
        convertedLoaded: Boolean(convertedStatus.loaded && convertedStatus.config),
        convertedModelId: convertedStatus.config?.modelId ?? null,
        convertedBackend: convertedStatus.backend ?? null,
        nativeUorlModel: nativeUorlModel ?? null,
        endpointProfiles,
      }),
    [convertedStatus, nativeUorlModel, endpointProfiles]
  );

  const localModels = availableModels.filter((m) => m.group === 'local');
  const endpointModels = availableModels.filter((m) => m.group === 'endpoint');

  const activeTargetLabel = useMemo(() => {
    if (harnessTarget.kind === 'browser-endpoint') return harnessTarget.model;
    if (harnessTarget.kind === 'native-uorl') return harnessTarget.modelName;
    if (harnessTarget.kind === 'converted-local' && convertedStatus.loaded && convertedStatus.config) {
      return convertedStatus.config.modelId.split('/').pop() ?? convertedStatus.config.modelId;
    }
    return '4D Hopf Local';
  }, [harnessTarget, convertedStatus]);

  const isCenter = variant === 'center';
  const isEmpty = messages.length === 0;

  return (
    <div
      className={
        isCenter
          ? 'relative z-10 flex min-h-0 flex-1 flex-col overflow-hidden'
          : 'relative z-10 flex min-h-0 flex-1 flex-col overflow-hidden bg-[#0D0D10]'
      }
    >
      {/* Transient slim progress line ONLY while actively downloading/converting a local model */}
      {isConvertingModel && (
        <div className="shrink-0 border-b border-white/[0.06] bg-[#09090B] px-4 py-2">
          <div className="mx-auto flex max-w-[680px] items-center justify-between gap-2 text-xs">
            <span className="flex min-w-0 items-center gap-2 text-[#E4E4E7]">
              <HopfPulseGlyph size={14} />
              <span className="truncate">{convertProgress?.message ?? 'Loading model…'}</span>
            </span>
            <div className="flex shrink-0 items-center gap-2">
              <span className="font-mono text-[11px] tabular-nums text-[#A1A1AA]">
                {convertProgress?.percent ?? 0}%
              </span>
              <button
                type="button"
                onClick={onAbortConvert}
                aria-label="Cancel model download"
                className="rounded p-0.5 text-[#71717A] hover:text-white cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
          <div className="mx-auto mt-1.5 h-1 max-w-[680px] overflow-hidden rounded-full bg-white/[0.07]">
            <div
              className="h-full bg-[#38BDF8] transition-all duration-200"
              style={{ width: `${Math.max(4, convertProgress?.percent ?? 5)}%` }}
            />
          </div>
        </div>
      )}

      {/* Conversation Stream or Centered Antigravity Hero Header */}
      <div
        ref={scrollRef}
        onScroll={handleScrollStream}
        className={
          isCenter && isEmpty
            ? 'flex min-h-0 flex-[0.88] flex-col justify-end px-5 pb-5 md:px-8'
            : `relative min-h-0 flex-1 overflow-y-auto ${
                isCenter ? 'px-5 py-6 md:px-8' : 'px-3.5 py-4'
              }`
        }
      >
        <div
          className={
            isCenter
              ? `mx-auto flex w-full max-w-[680px] flex-col ${
                  isEmpty ? 'items-center text-center' : 'min-h-full space-y-6'
                }`
              : 'space-y-5'
          }
        >
          {isEmpty ? (
            isCenter ? (
              <div data-testid="hero-empty-header" className="studio-fade-in flex flex-col items-center space-y-2.5">
                <div className="studio-glass-card flex h-12 w-12 items-center justify-center rounded-2xl border border-[#38BDF8]/30 shadow-[0_0_28px_rgba(56,189,248,0.22)]">
                  <HopfBrandMark size={25} className="text-[#7DD3FC]" />
                </div>
                <h1 className="bg-gradient-to-b from-white via-[#F1F5FF] to-[#93C5FD] bg-clip-text text-[25px] font-semibold tracking-[-0.025em] text-transparent">
                  What shall we build?
                </h1>
                {(() => {
                  const qwenPreset = PREBUILT_UOR_R4_MODELS.find(
                    (m) => m.id === 'caseyallard-qwen25-15b-uor-r4'
                  );
                  const showRestoring =
                    harnessTarget.kind === 'hopf-local' &&
                    !convertedStatus.loaded &&
                    isRestoringOfflineModel;
                  const showResume =
                    harnessTarget.kind === 'hopf-local' &&
                    !convertedStatus.loaded &&
                    !isRestoringOfflineModel &&
                    convertedStatus.savedOffline &&
                    Boolean(onRestoreOfflineModel);
                  const showQuickQwen =
                    harnessTarget.kind === 'hopf-local' &&
                    !convertedStatus.loaded &&
                    !isRestoringOfflineModel &&
                    !convertedStatus.savedOffline &&
                    Boolean(onQuickLoadPresetModel) &&
                    Boolean(qwenPreset);
                  return (
                    <div className="flex flex-wrap items-center justify-center gap-2 text-[12px] text-[#71717A]">
                      <span>{activeTargetLabel}</span>
                      {showRestoring && (
                        <>
                          <span>·</span>
                          <span
                            data-testid="hero-restoring-offline-pill"
                            className="inline-flex items-center gap-1.5 text-[#A1A1AA]"
                          >
                            <HopfPulseGlyph size={12} />
                            <span>Resuming cached model…</span>
                          </span>
                        </>
                      )}
                      {showResume && onRestoreOfflineModel && (
                        <>
                          <span>·</span>
                          <button
                            type="button"
                            data-testid="hero-resume-cached-model-btn"
                            onClick={onRestoreOfflineModel}
                            disabled={isConvertingModel}
                            className="font-medium text-[#38BDF8] transition-colors hover:text-white disabled:opacity-50 cursor-pointer"
                          >
                            Resume Cached Model →
                          </button>
                        </>
                      )}
                      {showQuickQwen && onQuickLoadPresetModel && qwenPreset && (
                        <>
                          <span>·</span>
                          <button
                            type="button"
                            data-testid="hero-quick-load-qwen-btn"
                            onClick={() => onQuickLoadPresetModel(qwenPreset.url, qwenPreset.label)}
                            disabled={isConvertingModel}
                            className="font-medium text-[#38BDF8] transition-colors hover:text-white disabled:opacity-50 cursor-pointer"
                          >
                            Load Qwen2.5-1.5B ({qwenPreset.sizeLabel}) →
                          </button>
                        </>
                      )}
                    </div>
                  );
                })()}
              </div>
            ) : (
              <div className="space-y-4 py-2">
                <div className="space-y-1">
                  <h1 className="text-[18px] font-semibold tracking-tight text-[#F4F4F6]">
                    What shall we build?
                  </h1>
                  <div className="flex flex-wrap items-center gap-2 text-[12px] text-[#71717A]">
                    <span>{activeTargetLabel}</span>
                    {harnessTarget.kind === 'hopf-local' && (
                      <>
                        <span>·</span>
                        <button
                          type="button"
                          data-testid="empty-load-model-btn"
                          onClick={onOpenModels}
                          className="font-medium text-[#38BDF8] transition-colors hover:text-white cursor-pointer"
                        >
                          Load model →
                        </button>
                      </>
                    )}
                  </div>
                </div>

                <div className="flex flex-col gap-1.5">
                  {STARTER_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => onSendMessage(prompt)}
                      className="rounded-lg border border-white/[0.07] bg-[#131317] px-3 py-2 text-left text-[12px] text-[#A1A1AA] transition-colors hover:border-white/[0.16] hover:text-[#F4F4F6] cursor-pointer"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            )
          ) : (
            messages.map((msg, msgIdx) => (
              <div
                key={msg.id}
                className="space-y-2.5"
              >
                {msg.role === 'user' ? (
                  <div className="studio-glass-card group relative ml-auto w-fit max-w-[92%] rounded-2xl border border-white/[0.12] px-4 py-2.5 transition-colors hover:border-[#38BDF8]/30 sm:max-w-[82%]">
                    {editingMsgId === msg.id ? (
                      <div className="space-y-2.5">
                        <textarea
                          value={editDraft}
                          onChange={(e) => setEditDraft(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Escape') {
                              setEditingMsgId(null);
                            } else if (e.key === 'Enter' && !e.shiftKey) {
                              e.preventDefault();
                              const trimmed = editDraft.trim();
                              if (trimmed && !isGenerating) {
                                setEditingMsgId(null);
                                onEditMessage(msg.id, trimmed);
                              }
                            }
                          }}
                          rows={2}
                          autoFocus
                          aria-label="Edit prompt"
                          className="w-full resize-none rounded-xl border border-white/[0.12] bg-[#080A10]/65 px-3 py-2 text-[13.5px] leading-relaxed text-white backdrop-blur-md focus:border-[#4F8BFF]/60 focus:outline-none"
                        />
                        <div className="flex items-center justify-end gap-2 text-xs">
                          <button
                            type="button"
                            onClick={() => setEditingMsgId(null)}
                            className="rounded-lg border border-white/[0.08] bg-white/[0.04] px-2.5 py-1 text-[#B4BAC6] transition-colors hover:bg-white/[0.08] hover:text-white"
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            disabled={!editDraft.trim() || isGenerating}
                            onClick={() => {
                              const trimmed = editDraft.trim();
                              if (!trimmed || isGenerating) return;
                              setEditingMsgId(null);
                              onEditMessage(msg.id, trimmed);
                            }}
                            className="rounded-md bg-[#4F8BFF] px-3 py-1 font-medium text-white transition-colors hover:bg-[#3B7AF5] disabled:opacity-45"
                          >
                            Save &amp; Run
                          </button>
                        </div>
                      </div>
                    ) : (
                      <>
                        <p className="whitespace-pre-wrap text-[14px] leading-relaxed text-white">
                          {msg.content}
                        </p>
                        {!isGenerating && (
                          <div className="absolute -top-3 right-2 flex items-center gap-0.5 rounded-md border border-white/[0.09] bg-[#131317] px-1 py-0.5 opacity-0 shadow-md transition-all group-hover:opacity-100 focus-within:opacity-100">
                              {checkpointsByMessageId[msg.id] && onRewindToCheckpoint && (
                                <button
                                  type="button"
                                  data-testid="rewind-checkpoint-btn"
                                  onClick={() => onRewindToCheckpoint(checkpointsByMessageId[msg.id])}
                                  title="Rewind conversation & restore workspace files to before this turn"
                                  aria-label="Rewind to checkpoint before this turn"
                                  className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[#F59E0B] transition-colors hover:bg-[#241C11] hover:text-[#FCD34D] cursor-pointer"
                                >
                                  <History className="h-3 w-3" />
                                  <span>Rewind</span>
                                </button>
                              )}
                              {onForkFromMessage && (
                                <button
                                  type="button"
                                  data-testid="fork-user-message-btn"
                                  onClick={() => onForkFromMessage(msg.id)}
                                  title="Fork thread into a new chat"
                                  aria-label="Fork thread from this turn"
                                  className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[#A1A1AA] transition-colors hover:bg-white/[0.08] hover:text-white cursor-pointer"
                                >
                                  <GitBranch className="h-3 w-3" />
                                  <span>Fork</span>
                                </button>
                              )}
                              <button
                                type="button"
                                data-testid="edit-user-message-btn"
                                onClick={() => {
                                  setEditingMsgId(msg.id);
                                  setEditDraft(msg.content);
                                }}
                                title="Edit prompt and re-run"
                                aria-label="Edit prompt and re-run"
                                className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[#A1A1AA] transition-colors hover:bg-white/[0.08] hover:text-white cursor-pointer"
                              >
                                <Pencil className="h-3 w-3" />
                                <span>Edit</span>
                              </button>
                          </div>
                        )}
                        {msg.attachedPaths && msg.attachedPaths.length > 0 && (
                          <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-[#7AA8FF]">
                            {msg.attachedPaths.map((p) => (
                              <span key={p}>@{p.split('/').pop()}</span>
                            ))}
                          </div>
                        )}
                        {msg.attachedImages && msg.attachedImages.length > 0 && (
                          <div
                            data-testid="message-image-attachments"
                            className="mt-2 flex flex-wrap items-center gap-2"
                          >
                            {msg.attachedImages.map((img) => (
                              <div
                                key={img.id}
                                className="group/img relative overflow-hidden rounded-xl border border-white/[0.12] bg-[#080B12] p-1"
                              >
                                <img
                                  src={img.dataUrl}
                                  alt={img.name}
                                  className="h-14 w-20 rounded-lg object-cover"
                                />
                                <div className="mt-0.5 max-w-[80px] truncate px-0.5 font-mono text-[9.5px] text-[#9BA5B8]">
                                  {img.name}
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </>
                    )}
                  </div>
                ) : (
                  <div className="space-y-2.5">
                    {/* Quiet Collapsible Reasoning & 4D Hopf Trace Bar */}
                    {(msg.isStreaming ||
                      (msg.thoughtText && msg.thoughtText.length > 0) ||
                      (msg.modelReasoning && msg.modelReasoning.length > 0) ||
                      (msg.liveTokens && msg.liveTokens.length > 0)) &&
                      (() => {
                        const isOpen = Boolean(toggledThoughtIds[msg.id]);
                        const stats = msg.streamStats;
                        const recentTape = (msg.liveTokens ?? []).slice(-12);
                        const hasModelReasoning = Boolean(
                          msg.modelReasoning && msg.modelReasoning.trim().length > 0
                        );
                        const prefill = msg.prefillProgress;
                        const isActivelyPrefilling =
                          Boolean(msg.isStreaming) &&
                          msg.streamPhase === 'thinking' &&
                          !hasModelReasoning &&
                          Boolean(prefill && prefill.total > 0 && prefill.done < prefill.total);
                        const speedLabel = stats
                          ? msg.engineLabel === 'converted-uor-r4'
                            ? stats.streamTokPerSec > 0
                              ? `${stats.streamTokPerSec.toFixed(1)} tok/s`
                              : ''
                            : stats.d11IngestTokPerSec > 0
                              ? `${stats.d11IngestTokPerSec.toLocaleString()} tok/s`
                              : `${stats.elapsedMs} ms`
                          : '';
                        const cacheTag =
                          !msg.isStreaming && msg.kvCachedTokens && msg.kvCachedTokens > 0
                            ? `${msg.kvCachedTokens} cached`
                            : '';

                        const tokenCount = stats?.streamedTokens ?? recentTape.length;
                        const secStr =
                          stats?.elapsedMs && stats.elapsedMs >= 200
                            ? `${(stats.elapsedMs / 1000).toFixed(1)}s`
                            : '';

                        const headerLabel = msg.isStreaming
                          ? msg.streamPhase === 'tool'
                            ? `Running ${msg.activeToolName ?? 'tool'}…`
                            : isActivelyPrefilling && prefill
                              ? `Prefilling tokens… ${prefill.done}/${prefill.total}`
                              : hasModelReasoning || msg.streamPhase === 'thinking'
                                ? 'Thinking…'
                                : 'Writing…'
                          : hasModelReasoning
                            ? secStr
                              ? `Thought for ${secStr}`
                              : 'Thought'
                            : tokenCount > 0
                              ? `${tokenCount} tokens`
                              : 'Ready';

                        const latestReasoningLine = hasModelReasoning
                          ? cleanReasoningPreviewLine(msg.modelReasoning!)
                          : '';

                        return (
                          <div data-testid="live-thinking-panel" className="text-[11px]">
                            <button
                              type="button"
                              onClick={() =>
                                setToggledThoughtIds((prev) => ({ ...prev, [msg.id]: !isOpen }))
                              }
                              aria-expanded={isOpen}
                              className="flex w-full items-center justify-between gap-2 py-0.5 text-left transition-colors hover:text-white cursor-pointer"
                            >
                              <span className="flex min-w-0 items-center gap-1.5">
                                {msg.isStreaming ? (
                                  <HopfPulseGlyph size={13} />
                                ) : isOpen ? (
                                  <ChevronDown className="h-3 w-3 shrink-0 text-[#71717A]" />
                                ) : (
                                  <ChevronRight className="h-3 w-3 shrink-0 text-[#71717A]" />
                                )}
                                <span className="truncate font-medium text-[#A1A1AA]">
                                  {headerLabel}
                                </span>
                              </span>
                              {(cacheTag || speedLabel) && (
                                <span className="flex shrink-0 items-center gap-1.5 font-mono text-[10px] tabular-nums text-[#697387]">
                                  {speedLabel && <span>{speedLabel}</span>}
                                  {speedLabel && cacheTag && <span className="text-[#454E60]">·</span>}
                                  {cacheTag && <span className="text-[#5E9C76]">{cacheTag}</span>}
                                </span>
                              )}
                            </button>

                            {!isOpen &&
                              msg.isStreaming &&
                              msg.streamPhase === 'thinking' &&
                              latestReasoningLine && (
                                <div className="mt-1 truncate border-l border-white/[0.08] pl-2.5 text-[11px] italic text-[#7D879B]">
                                  {latestReasoningLine}
                                </div>
                              )}

                            {isOpen && (
                              <div className="mt-1.5 ml-1.5 space-y-2 border-l border-white/[0.08] pl-3 py-0.5">
                                {hasModelReasoning && (
                                  <div
                                    data-testid="reasoning-markdown"
                                    className="max-h-52 overflow-y-auto"
                                  >
                                    <SimpleMarkdown text={msg.modelReasoning!} compact />
                                  </div>
                                )}

                                <div className="flex items-center justify-between gap-2 font-mono text-[10px] text-[#7D879B]">
                                  <span className="truncate">
                                    {msg.stepReport
                                      ? `${msg.stepReport.trace.rootKappa} · shell ${msg.stepReport.lastHopfFrame.radialShell} · f${msg.stepReport.cl06Frame}`
                                      : activeTargetLabel}
                                  </span>
                                  <button
                                    type="button"
                                    onClick={onInspectTrace}
                                    className="flex shrink-0 items-center gap-1 text-[#7AA8FF] hover:underline whitespace-nowrap"
                                  >
                                    <Activity className="h-3 w-3" />
                                    <span>Inspect Trace</span>
                                  </button>
                                </div>

                                {msg.thoughtText && msg.thoughtText.trim().length > 0 && (
                                  <div className="max-h-24 overflow-y-auto whitespace-pre-wrap font-mono text-[10px] leading-relaxed text-[#727D93]">
                                    {msg.thoughtText}
                                  </div>
                                )}
                              </div>
                            )}
                          </div>
                        );
                      })()}

                    {/* Antigravity Grouped Task Boundary & Action Timeline */}
                    <AntigravityTaskBoundaryCard
                      messageId={msg.id}
                      taskSteps={msg.taskSteps}
                      toolCalls={msg.toolCalls}
                      isStreaming={msg.isStreaming}
                      activeToolName={msg.activeToolName}
                      onOpenFile={onOpenFile}
                      onOpenDiffForFile={onOpenDiffForFile}
                      onRunCommandInTerminal={onRunCommandInTerminal}
                      onOpenArtifactByName={onOpenArtifactByName}
                      onToggleTaskStep={onToggleTaskStep}
                      onRunTaskStep={onRunTaskStep}
                      onExecuteTaskPlan={onExecuteTaskPlan}
                    />

                    {/* Antigravity Per-Turn Diff & Inline Visual Outputs (deduplicated) */}
                    {(() => {
                      const prevUserMsg =
                        msgIdx > 0 && messages[msgIdx - 1]?.role === 'user'
                          ? messages[msgIdx - 1]
                          : null;
                      const turnCheckpoint = prevUserMsg
                        ? checkpointsByMessageId[prevUserMsg.id]
                        : undefined;
                      const directVisuals = msg.inlineVisuals ?? [];
                      const seenVisualNames = new Set(directVisuals.map((v) => v.name));
                      const rehydrated: ChatInlineVisual[] = [...directVisuals];
                      if (msg.artifactNames && msg.artifactNames.length > 0 && artifacts.length > 0) {
                        for (const artName of msg.artifactNames) {
                          if (seenVisualNames.has(artName)) continue;
                          const matchedArt = artifacts.find((a) => a.name === artName);
                          if (!matchedArt) continue;
                          const trimmed = matchedArt.content.trimStart();
                          const isSvgArt =
                            matchedArt.name.toLowerCase().endsWith('.svg') ||
                            /^(?:<\?xml[\s\S]{0,400}?)?(?:<!doctype\s+svg[\s\S]{0,400}?)?<svg\b/i.test(
                              trimmed
                            );
                          const isHtmlArt =
                            !isSvgArt &&
                            (matchedArt.name.toLowerCase().endsWith('.html') ||
                              /^<!doctype\s+html\b|^<html\b/i.test(trimmed));
                          const mermaidCode =
                            !isSvgArt && !isHtmlArt
                              ? extractMermaidCodeFromMarkdown(matchedArt.content)
                              : null;
                          if (isSvgArt || isHtmlArt) {
                            seenVisualNames.add(matchedArt.name);
                            rehydrated.push({
                              name: matchedArt.name,
                              title: matchedArt.title,
                              kind: isHtmlArt ? 'html' : 'svg',
                              content: matchedArt.content,
                            });
                          } else if (mermaidCode) {
                            seenVisualNames.add(matchedArt.name);
                            rehydrated.push({
                              name: matchedArt.name,
                              title: matchedArt.title,
                              kind: 'mermaid',
                              content: mermaidCode,
                            });
                          }
                        }
                      }
                      const inlineVisualNames = new Set(rehydrated.map((v) => v.name));
                      const nonVisualArtifactNames = (msg.artifactNames ?? []).filter(
                        (n) => !inlineVisualNames.has(n)
                      );
                      return (
                        <>
                          <AntigravityTurnReviewCard
                            toolCalls={msg.toolCalls}
                            artifactNames={nonVisualArtifactNames}
                            modifiedPaths={modifiedPaths}
                            checkpointForTurn={turnCheckpoint}
                            isGenerating={isGenerating}
                            onOpenArtifactByName={onOpenArtifactByName}
                            onOpenFile={onOpenFile}
                            onOpenDiffForFile={onOpenDiffForFile}
                            onAcceptAllFiles={onAcceptAllFiles}
                            onRewindToCheckpoint={onRewindToCheckpoint}
                          />
                          {rehydrated.length > 0 && (
                            <div className="space-y-2.5">
                              {rehydrated.map((vis) => (
                                <div
                                  key={vis.name}
                                  data-testid="inline-visual-card"
                                  className="overflow-hidden rounded-2xl border border-white/[0.09] bg-[#0A0E17]/88 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),0_16px_44px_rgba(0,0,0,0.48)] backdrop-blur-xl"
                                >
                                  <div className="flex items-center justify-between gap-2 border-b border-white/[0.06] bg-white/[0.03] px-3.5 py-2 text-[11px]">
                                    <div className="min-w-0 truncate">
                                      <span className="font-medium text-[#ECF1FA]">{vis.title}</span>
                                      <span className="ml-2 font-mono text-[10px] text-[#7F899E]">
                                        {vis.name}
                                      </span>
                                    </div>
                                    <div className="flex shrink-0 items-center gap-1.5">
                                      <button
                                        type="button"
                                        data-testid="inline-visual-expand-btn"
                                        onClick={() => setLightboxVisual(vis)}
                                        title={`Expand ${vis.title} full screen`}
                                        className="flex items-center gap-1 rounded-md border border-white/[0.08] bg-white/[0.03] px-2 py-0.5 text-[10.5px] text-[#CFD5E2] transition-colors hover:bg-white/[0.08] hover:text-white active:scale-95"
                                      >
                                        <Maximize2 className="h-3 w-3" />
                                        <span>Expand</span>
                                      </button>
                                      <button
                                        type="button"
                                        onClick={() => {
                                          const mime =
                                            vis.kind === 'svg'
                                              ? 'image/svg+xml'
                                              : vis.kind === 'mermaid'
                                                ? 'text/plain'
                                                : 'text/html';
                                          const blob = new Blob([vis.content], { type: mime });
                                          const url = URL.createObjectURL(blob);
                                          const a = document.createElement('a');
                                          a.href = url;
                                          a.download =
                                            vis.kind === 'mermaid' && !vis.name.endsWith('.mmd')
                                              ? `${vis.name.replace(/\.[^.]+$/, '')}.mmd`
                                              : vis.name;
                                          a.click();
                                          URL.revokeObjectURL(url);
                                        }}
                                        title={`Download ${vis.name}`}
                                        className="flex items-center gap-1 rounded-md border border-white/[0.08] bg-white/[0.03] px-2 py-0.5 text-[10.5px] text-[#CFD5E2] transition-colors hover:bg-white/[0.08] hover:text-white"
                                      >
                                        <Download className="h-3 w-3" />
                                        <span>Download</span>
                                      </button>
                                      {onOpenArtifactByName && (
                                        <button
                                          type="button"
                                          data-testid="inline-visual-inspect-btn"
                                          onClick={() => onOpenArtifactByName(vis.name)}
                                          title="Open in Artifact Inspector"
                                          className="flex items-center gap-1 rounded-md border border-[#38BDF8]/30 bg-[#38BDF8]/12 px-2 py-0.5 text-[10.5px] text-[#7DD3FC] transition-colors hover:bg-[#38BDF8]/22 hover:text-white"
                                        >
                                          <ExternalLink className="h-3 w-3" />
                                          <span>Inspect</span>
                                        </button>
                                      )}
                                    </div>
                                  </div>
                                  <div className="p-2.5">
                                    {vis.kind === 'mermaid' ? (
                                      <MermaidDiagramCard code={vis.content} />
                                    ) : (
                                      <HtmlSandboxPreviewCard
                                        code={vis.content}
                                        title={vis.name}
                                        heightClass="h-80"
                                      />
                                    )}
                                  </div>
                                </div>
                              ))}
                            </div>
                          )}
                        </>
                      );
                    })()}

                    {msg.isError ? (
                      <div className="rounded-xl border border-rose-400/20 bg-rose-950/25 p-3 text-xs text-[#FCA5A5] backdrop-blur-sm">
                        {msg.content}
                      </div>
                    ) : msg.content ? (
                      (() => {
                        const questionBlock = !msg.isStreaming
                          ? extractInteractiveQuestions(msg.content)
                          : null;
                        const cleanProse = questionBlock
                          ? stripAskQuestionBlocks(msg.content)
                          : msg.content;
                        const planArtifactName = !msg.isStreaming
                          ? msg.artifactNames?.find((n) => /plan/i.test(n))
                          : undefined;
                        return (
                          <>
                            {cleanProse && (
                              <DeferredMarkdownMessage
                                text={cleanProse}
                                isStreaming={Boolean(msg.isStreaming)}
                                onRunCommand={onRunCommandInTerminal}
                                onRunPython={onRunPythonCode}
                                onApplyCode={onApplyCodeBlock}
                                onPreviewCodeDiff={onPreviewCodeBlockDiff}
                                activeFileName={activeFilePath.split('/').pop() ?? activeFilePath}
                                workspacePaths={files.map((f) => f.path)}
                                onOpenFileAtLine={onOpenFileAtLine}
                              />
                            )}
                            {questionBlock && (
                              <InteractiveDecisionCard
                                block={questionBlock}
                                disabled={isGenerating}
                                onSubmitAnswer={(ans) => onSendMessage(ans)}
                              />
                            )}
                            {!questionBlock &&
                              !msg.isStreaming &&
                              msgIdx === messages.length - 1 &&
                              (() => {
                                const quickPills = extractQuickChoicePills(cleanProse);
                                if (quickPills.length === 0) return null;
                                return (
                                  <div
                                    data-testid="quick-choice-pills"
                                    className="mt-2.5 flex flex-wrap items-center gap-1.5"
                                  >
                                    {quickPills.map((opt) => (
                                      <button
                                        key={opt}
                                        type="button"
                                        disabled={isGenerating}
                                        onClick={() => onSendMessage(opt)}
                                        className="studio-glass-card inline-flex items-center gap-1 rounded-full border border-[#38BDF8]/25 px-3 py-1 text-[11.5px] font-medium text-[#CBE4FF] transition-all hover:border-[#38BDF8]/55 hover:text-white cursor-pointer"
                                      >
                                        <Sparkles className="h-3 w-3 text-[#38BDF8]" />
                                        <span>{opt}</span>
                                      </button>
                                    ))}
                                  </div>
                                );
                              })()}
                            {(planArtifactName ||
                              (!msg.isStreaming &&
                                msg.mode === 'plan' &&
                                msgIdx === messages.length - 1)) && (
                              <div
                                data-testid="plan-proceed-card"
                                className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/25 bg-emerald-500/[0.08] px-3 py-2 text-xs"
                              >
                                <span className="flex items-center gap-1.5 font-medium text-[#A7F3D0]">
                                  <ShieldCheck className="h-3.5 w-3.5 text-[#34D399]" />
                                  <span>
                                    {planArtifactName
                                      ? `Plan ready (${planArtifactName})`
                                      : 'Implementation plan drafted'}
                                  </span>
                                </span>
                                <div className="flex items-center gap-1.5">
                                  {planArtifactName && (
                                    <button
                                      type="button"
                                      onClick={() => onOpenArtifactByName(planArtifactName)}
                                      className="rounded-lg border border-white/[0.12] bg-white/[0.05] px-2.5 py-1 text-[11px] text-[#DCE4F4] hover:bg-white/[0.1] hover:text-white cursor-pointer"
                                    >
                                      Inspect Plan
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    data-testid="plan-proceed-btn"
                                    disabled={isGenerating}
                                    onClick={() => {
                                      if (planArtifactName && onApproveArtifactByName) {
                                        onApproveArtifactByName(planArtifactName);
                                      } else {
                                        onChangeChatMode('agent');
                                        onSendMessage(
                                          'Approved. Proceed to implement this plan cleanly in the workspace.'
                                        );
                                      }
                                    }}
                                    className="inline-flex items-center gap-1 rounded-lg bg-[#34D399] px-2.5 py-1 text-[11px] font-semibold text-[#06130C] hover:bg-[#6EE7B7] disabled:opacity-45 cursor-pointer"
                                  >
                                    <Play className="h-3 w-3" />
                                    <span>Proceed</span>
                                  </button>
                                </div>
                              </div>
                            )}
                          </>
                        );
                      })()
                    ) : null}

                    {/* Quiet Message Footer Actions */}
                    {!msg.isStreaming && (msg.content || msg.isError) && (
                      <div className="flex items-center justify-between pt-1 text-[11px] text-[#6B7384]">
                        <span className="font-mono text-[10.5px] tabular-nums">
                          {msg.timestamp}
                        </span>
                        <div className="flex items-center gap-1">
                          {!isGenerating && onForkFromMessage && (
                            <button
                              type="button"
                              data-testid="fork-assistant-message-btn"
                              onClick={() => onForkFromMessage(msg.id)}
                              title="Fork thread into a new chat"
                              className="flex items-center gap-1 rounded px-1.5 py-0.5 transition-colors hover:bg-[#161B26] hover:text-[#38BDF8]"
                            >
                              <GitBranch className="h-3 w-3" />
                              <span>Fork</span>
                            </button>
                          )}
                          {!isGenerating && (
                            <button
                              type="button"
                              data-testid="regenerate-message-btn"
                              onClick={() => onRegenerateMessage(msg.id)}
                              title="Regenerate response"
                              className="flex items-center gap-1 rounded px-1.5 py-0.5 transition-colors hover:bg-[#161B26] hover:text-white"
                            >
                              <RotateCcw className="h-3 w-3" />
                              <span>Regenerate</span>
                            </button>
                          )}
                          {msg.content && !msg.isError && (
                            <>
                              <button
                                type="button"
                                data-testid="copy-plain-message-btn"
                                onClick={() => {
                                  navigator.clipboard
                                    ?.writeText(stripMarkdownToPlainText(msg.content))
                                    .catch(() => {});
                                  setCopiedPlainMsgId(msg.id);
                                  setTimeout(() => setCopiedPlainMsgId(null), 1500);
                                }}
                                title="Copy entire reply as clean plain text"
                                className="flex items-center gap-1 rounded px-1.5 py-0.5 transition-colors hover:bg-[#161B26] hover:text-white"
                              >
                                {copiedPlainMsgId === msg.id ? (
                                  <Check className="h-3 w-3 text-[#4ADE80]" />
                                ) : (
                                  <FileText className="h-3 w-3" />
                                )}
                                <span>{copiedPlainMsgId === msg.id ? 'Copied Plain' : 'Plain'}</span>
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  navigator.clipboard?.writeText(msg.content).catch(() => {});
                                  setCopiedMsgId(msg.id);
                                  setTimeout(() => setCopiedMsgId(null), 1500);
                                }}
                                title="Copy raw Markdown"
                                className="flex items-center gap-1 rounded px-1.5 py-0.5 transition-colors hover:bg-[#161B26] hover:text-white"
                              >
                                {copiedMsgId === msg.id ? (
                                  <Check className="h-3 w-3 text-[#4ADE80]" />
                                ) : (
                                  <Copy className="h-3 w-3" />
                                )}
                                <span>{copiedMsgId === msg.id ? 'Copied' : 'Copy'}</span>
                              </button>
                            </>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))
          )}
        </div>
      </div>

      {/* Antigravity Floating Composer (centered hero on empty center stage, docked at bottom otherwise) */}
      <div
        className={
          isCenter && isEmpty
            ? 'flex-[1.12] px-5 pt-1 pb-6 md:px-8'
            : `shrink-0 ${
                isCenter ? 'px-5 pb-5 pt-2 md:px-8' : 'border-t border-white/[0.08] bg-[#060B1A]/75 backdrop-blur-xl p-3'
              }`
        }
      >
        <div
          ref={composerContainerRef}
          className={isCenter ? 'mx-auto w-full max-w-[680px]' : 'w-full'}
        >
          {/* Pending Antigravity Tool Approval Prompt (Review Mode) */}
          {pendingApproval && (
            <div
              data-testid="tool-approval-banner"
              className="mb-2.5 overflow-hidden rounded-2xl border border-[#4F8BFF]/25 bg-[#0C1220]/82 text-xs shadow-[0_12px_40px_rgba(0,0,0,0.45)] backdrop-blur-2xl"
            >
              <div className="flex flex-wrap items-center justify-between gap-2.5 px-3.5 py-2.5">
                <div className="flex min-w-0 flex-1 items-center gap-2.5">
                  <ShieldCheck className="h-4 w-4 shrink-0 text-[#7AA8FF]" />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2 font-medium text-white">
                      <span>
                        Allow tool{' '}
                        <span className="font-mono text-[#93B8FF]">{pendingApproval.name}</span>?
                      </span>
                      {pendingApproval.argsPreview && (
                        <button
                          type="button"
                          onClick={() => setApprovalDetailsOpen((v) => !v)}
                          className="rounded px-1.5 py-0.5 text-[10px] font-normal text-[#7DD3FC] hover:bg-white/[0.06] cursor-pointer"
                        >
                          {approvalDetailsOpen ? 'Hide details' : 'Details'}
                        </button>
                      )}
                    </div>
                    <div className="truncate font-mono text-[11px] text-[#9BA5B8]">
                      {pendingApproval.summary}
                    </div>
                  </div>
                </div>
                <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    data-testid="approval-reject-btn"
                    onClick={() => {
                      setApprovalDetailsOpen(false);
                      onResolveApproval('reject');
                    }}
                    className="rounded-lg border border-white/[0.08] bg-white/[0.04] px-2.5 py-1 text-xs font-medium text-[#C5CBD6] transition-colors hover:bg-white/[0.08] hover:text-white cursor-pointer"
                  >
                    Skip
                  </button>
                  <button
                    type="button"
                    data-testid="approval-allow-once-btn"
                    onClick={() => {
                      setApprovalDetailsOpen(false);
                      onResolveApproval('allow');
                    }}
                    className="rounded-lg border border-[#4F8BFF]/40 bg-[#4F8BFF]/20 px-2.5 py-1 text-xs font-medium text-[#B8D4FF] transition-colors hover:bg-[#4F8BFF]/35 hover:text-white cursor-pointer"
                  >
                    Allow once
                  </button>
                  <button
                    type="button"
                    data-testid="approval-allow-session-btn"
                    onClick={() => {
                      setApprovalDetailsOpen(false);
                      onResolveApproval('allow-session');
                    }}
                    className="rounded-lg bg-[#4F8BFF] px-3 py-1 text-xs font-medium text-white transition-colors hover:bg-[#3B7AF5] cursor-pointer"
                  >
                    Allow for this chat
                  </button>
                </div>
              </div>
              {approvalDetailsOpen && pendingApproval.argsPreview && (
                <pre className="max-h-36 overflow-auto border-t border-white/[0.06] bg-[#07090F]/85 px-3.5 py-2 font-mono text-[10.5px] leading-relaxed text-[#CBD5E1]">
                  {pendingApproval.argsPreview}
                </pre>
              )}
            </div>
          )}

          {/* Floating Jump-to-Latest Button when scrolled up */}
          {!isAtBottom && messages.length > 0 && (
            <div className="mb-2 flex justify-center">
              <button
                type="button"
                onClick={scrollToLatest}
                className="flex items-center gap-1.5 rounded-full border border-white/[0.09] bg-[#0B0E16]/65 px-3 py-1 text-[11px] font-medium text-[#D6DCE9] shadow-lg backdrop-blur-xl transition-colors hover:border-white/[0.18] hover:bg-[#0B0E16]/85 hover:text-white"
              >
                <ArrowDown className="h-3 w-3 text-[#7AA8FF]" />
                <span>Jump to latest</span>
              </button>
            </div>
          )}

          {/* Local Import / File Upload Notice */}
          {localImportNotice && (
            <div
              data-testid="chat-import-notice"
              className="mb-1.5 flex items-center justify-between gap-2 rounded-xl border border-white/[0.07] bg-white/[0.035] px-3 py-1.5 text-[11px] text-[#B8C7E2] backdrop-blur-md"
            >
              <span className="truncate">{localImportNotice}</span>
              {onClearLocalImportNotice && (
                <button
                  type="button"
                  onClick={onClearLocalImportNotice}
                  aria-label="Dismiss import notice"
                  className="shrink-0 text-[#7A8499] hover:text-white"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          )}

          {/* Attached File & Runtime Context Chips */}
          {(attachedPaths.length > 0 || extraContextChips.length > 0) && (
            <div className="mb-1.5 flex flex-wrap items-center gap-2 text-xs">
              {attachedPaths.map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => onToggleAttachFile(p)}
                  title="Remove file context"
                  className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-white/[0.04] px-2 py-0.5 font-mono text-[11px] text-[#8AB4FF] backdrop-blur-md transition-colors hover:border-[#38BDF8]/40 hover:bg-white/[0.07] hover:text-white"
                >
                  <span>@{p.split('/').pop()}</span>
                  <X className="h-3 w-3" />
                </button>
              ))}
              {extraContextChips.map((kind) => (
                <button
                  key={kind}
                  type="button"
                  onClick={() => onToggleExtraContext?.(kind)}
                  title={`Remove @${kind} context`}
                  className="flex items-center gap-1 rounded-lg border border-[#34D399]/25 bg-[#34D399]/10 px-2 py-0.5 font-mono text-[11px] text-[#6EE7B7] backdrop-blur-md transition-colors hover:border-[#34D399]/50 hover:text-white"
                >
                  <span>@{kind}</span>
                  <X className="h-3 w-3" />
                </button>
              ))}
            </div>
          )}

          {/* File Context Picker */}
          {showContextPicker && (
            <div className="studio-popover-in studio-glass-modal mb-2 overflow-hidden rounded-2xl border border-white/[0.12]">
              <div className="flex flex-wrap items-center gap-1.5 border-b border-white/[0.08] bg-white/[0.02] px-2.5 py-2 text-[11px]">
                <span className="mr-1 font-mono text-[10px] uppercase tracking-wider text-[#7D92BA]">
                  Live
                </span>
                <button
                  type="button"
                  onClick={() => {
                    onToggleExtraContext?.('diff');
                    setShowContextPicker(false);
                  }}
                  className={`rounded-md border px-2 py-0.5 font-mono transition-colors cursor-pointer ${
                    extraContextChips.includes('diff')
                      ? 'border-[#FBBF24]/50 bg-[#FBBF24]/15 text-[#FDE68A]'
                      : 'border-white/[0.1] bg-white/[0.04] text-[#C5D3EE] hover:text-white'
                  }`}
                >
                  @diff{modifiedPaths.length > 0 ? ` (${modifiedPaths.length})` : ''}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onToggleExtraContext?.('terminal');
                    setShowContextPicker(false);
                  }}
                  className={`rounded-md border px-2 py-0.5 font-mono transition-colors cursor-pointer ${
                    extraContextChips.includes('terminal')
                      ? 'border-[#34D399]/50 bg-[#34D399]/15 text-[#A7F3D0]'
                      : 'border-white/[0.1] bg-white/[0.04] text-[#C5D3EE] hover:text-white'
                  }`}
                >
                  @terminal
                </button>
                {onOpenPrDrawer && (
                  <button
                    type="button"
                    onClick={() => {
                      setShowContextPicker(false);
                      onOpenPrDrawer(activeGitHubPr ? 'review' : 'create');
                    }}
                    className={`rounded-md border px-2 py-0.5 font-mono transition-colors cursor-pointer ${
                      activeGitHubPr?.state === 'merged'
                        ? 'studio-pr-merged'
                        : activeGitHubPr?.state === 'open'
                          ? 'studio-pr-open'
                          : 'border-white/[0.1] bg-white/[0.04] text-[#C5D3EE] hover:text-white'
                    }`}
                  >
                    @pr{activeGitHubPr ? ` #${activeGitHubPr.number}` : ''}
                  </button>
                )}
              </div>
              <div className="max-h-40 overflow-y-auto p-1.5">
                {files.map((f) => {
                  const selected = attachedPaths.includes(f.path);
                  return (
                    <button
                      key={f.path}
                      type="button"
                      onClick={() => onToggleAttachFile(f.path)}
                      className={`flex w-full items-center justify-between rounded-lg px-2 py-1.5 text-left font-mono text-[11px] transition-colors ${
                        selected
                          ? 'bg-white/[0.09] text-white'
                          : 'text-[#B4BAC6] hover:bg-white/[0.05] hover:text-white'
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-1.5 truncate">
                        <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[#6B8FD4]" />
                        <span className="truncate">{f.path}</span>
                      </span>
                      {f.path === activeFilePath && (
                        <span className="ml-2 shrink-0 text-[10px] text-[#7AA8FF]">active</span>
                      )}
                    </button>
                  );
                })}
              </div>
              {(onUploadFilesFromChat || onOpenLocalFolder) && (
                <div className="flex items-center gap-1.5 border-t border-white/[0.06] bg-white/[0.02] p-1.5 text-[11px]">
                  {onUploadFilesFromChat && (
                    <button
                      type="button"
                      onClick={() => {
                        setShowContextPicker(false);
                        onUploadFilesFromChat();
                      }}
                      className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-white/[0.04] px-2 py-1 text-[#A9C2F5] transition-colors hover:bg-white/[0.09] hover:text-white cursor-pointer"
                    >
                      <Upload className="h-3 w-3" />
                      <span>Upload PC Files</span>
                    </button>
                  )}
                  {onOpenLocalFolder && (
                    <button
                      type="button"
                      onClick={() => {
                        setShowContextPicker(false);
                        onOpenLocalFolder();
                      }}
                      className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-white/[0.04] px-2 py-1 text-[#A9C2F5] transition-colors hover:bg-white/[0.09] hover:text-white cursor-pointer"
                    >
                      <FolderInput className="h-3 w-3" />
                      <span>Attach PC Folder</span>
                    </button>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Inline `/` Slash Command Menu */}
          {slashMatches.length > 0 && (
            <div
              data-testid="slash-command-menu"
              className="studio-popover-in mb-2 overflow-hidden rounded-2xl border border-white/[0.09] bg-[#0B0E15]/86 p-1.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),0_20px_56px_rgba(0,0,0,0.62)] backdrop-blur-2xl"
            >
              <div className="px-2 pb-1 pt-0.5 text-[10.5px] font-medium text-[#7A8499]">
                Slash Commands · Tab or Enter
              </div>
              {slashMatches.map((cmd, idx) => (
                <button
                  key={cmd.command}
                  type="button"
                  onMouseDown={(e) => {
                    e.preventDefault();
                    selectSlashCommand(cmd);
                  }}
                  className={`flex w-full items-center justify-between gap-3 rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors ${
                    idx === popupIndex
                      ? 'bg-white/[0.09] text-white'
                      : 'text-[#C5CBD6] hover:bg-white/[0.05] hover:text-white'
                  }`}
                >
                  <span className="font-mono font-medium text-[#93B8FF]">{cmd.usage}</span>
                  <span className="truncate text-[11px] text-[#848D9F]">{cmd.description}</span>
                </button>
              ))}
            </div>
          )}

          {/* Inline `@` Smart Context Autocomplete Menu */}
          {mentionMatches.length > 0 && (
            <div
              data-testid="mention-file-menu"
              className="studio-popover-in mb-2 overflow-hidden rounded-2xl border border-white/[0.09] bg-[#0B0E15]/88 p-1.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.07),0_20px_56px_rgba(0,0,0,0.62)] backdrop-blur-2xl"
            >
              <div className="px-2 pb-1 pt-0.5 text-[10.5px] font-medium text-[#7A8499]">
                Attach Context (@file, @active, @terminal, @diff, @trace, @artifact) · Tab or Enter
              </div>
              {mentionMatches.map((opt, idx) => (
                <button
                  key={opt.id}
                  type="button"
                  onMouseDown={(e) => {
                    e.preventDefault();
                    selectMentionOption(opt);
                  }}
                  className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left font-mono text-[11.5px] transition-colors ${
                    idx === popupIndex
                      ? 'bg-white/[0.09] text-white'
                      : 'text-[#C5CBD6] hover:bg-white/[0.05] hover:text-white'
                  }`}
                >
                  <span className="flex min-w-0 items-center gap-2 truncate">
                    {opt.kind === 'terminal' ? (
                      <Terminal className="h-3.5 w-3.5 shrink-0 text-[#34D399]" />
                    ) : opt.kind === 'trace' ? (
                      <Activity className="h-3.5 w-3.5 shrink-0 text-[#38BDF8]" />
                    ) : opt.kind === 'artifact' ? (
                      <FileText className="h-3.5 w-3.5 shrink-0 text-[#6EE7B7]" />
                    ) : (
                      <FileCode2
                        className={`h-3.5 w-3.5 shrink-0 ${
                          opt.kind === 'modified' || opt.kind === 'diff'
                            ? 'text-[#FBBF24]'
                            : opt.kind === 'active'
                              ? 'text-[#38BDF8]'
                              : 'text-[#6B8FD4]'
                        }`}
                      />
                    )}
                    <span className="truncate">{opt.label}</span>
                  </span>
                  <span className="flex shrink-0 items-center gap-2 text-[10px]">
                    {opt.detail && (
                      <span
                        className={
                          opt.detail === 'modified'
                            ? 'text-[#FBBF24]'
                            : opt.detail === 'active'
                              ? 'text-[#38BDF8]'
                              : 'max-w-[160px] truncate text-[#7A8499]'
                        }
                      >
                        {opt.detail}
                      </span>
                    )}
                    {opt.attached && <span className="text-[#4ADE80]">attached</span>}
                  </span>
                </button>
              ))}
            </div>
          )}

          {/* Available Models Switcher Popover (Setup lives strictly in Settings) */}
          {showModelPopover && (
            <div
              data-testid="chat-model-menu"
              className="studio-popover-in mb-2 w-full max-w-[350px] overflow-hidden rounded-[12px] border border-white/[0.09] bg-[#131317] text-xs shadow-[0_20px_56px_rgba(0,0,0,0.62)]"
            >
              <div className="max-h-72 space-y-2.5 overflow-y-auto p-2">
                <div className="space-y-1">
                  <div className="px-2 pt-0.5 text-[11px] font-medium text-[#71717A]">
                    In-Browser Models
                  </div>
                  {localModels.map((opt) => {
                    const isActive = opt.target.kind === harnessTarget.kind;
                    const displaySubtitle =
                      opt.target.kind === 'hopf-local'
                        ? 'Instant local heuristic agent (no weights needed)'
                        : opt.subtitle;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => {
                          onChangeHarnessTarget(opt.target);
                          setShowModelPopover(false);
                        }}
                        className={`flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-1.5 text-left transition-colors cursor-pointer ${
                          isActive
                            ? 'bg-white/[0.09] text-[#F4F4F6]'
                            : 'text-[#A1A1AA] hover:bg-white/[0.05] hover:text-[#F4F4F6]'
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="truncate font-medium text-[#F4F4F6]">{opt.label}</div>
                          <div className="truncate text-[11px] text-[#71717A]">{displaySubtitle}</div>
                        </div>
                        {isActive && <Check className="h-3.5 w-3.5 shrink-0 text-[#34D399]" />}
                      </button>
                    );
                  })}

                  {!convertedStatus.loaded &&
                    (() => {
                      const qwenPreset = PREBUILT_UOR_R4_MODELS.find(
                        (m) => m.id === 'caseyallard-qwen25-15b-uor-r4'
                      );
                      if (convertedStatus.savedOffline && onRestoreOfflineModel) {
                        return (
                          <button
                            type="button"
                            onClick={() => {
                              setShowModelPopover(false);
                              onRestoreOfflineModel();
                            }}
                            disabled={isConvertingModel}
                            className="flex w-full items-center justify-between gap-2 rounded-md bg-[#38BDF8]/10 px-2.5 py-1.5 text-left text-[#E4E4E7] transition-colors hover:bg-[#38BDF8]/18 hover:text-white cursor-pointer"
                          >
                            <div className="min-w-0">
                              <div className="truncate font-medium text-[#7DD3FC]">
                                Resume Cached WebGPU Model
                              </div>
                              <div className="text-[11px] text-[#71717A]">
                                Restore offline weights instantly
                              </div>
                            </div>
                            <Download className="h-3.5 w-3.5 shrink-0 text-[#38BDF8]" />
                          </button>
                        );
                      }
                      if (qwenPreset && onQuickLoadPresetModel) {
                        return (
                          <button
                            type="button"
                            onClick={() => {
                              setShowModelPopover(false);
                              onQuickLoadPresetModel(qwenPreset.url, qwenPreset.label);
                            }}
                            disabled={isConvertingModel}
                            className="flex w-full items-center justify-between gap-2 rounded-md bg-white/[0.04] px-2.5 py-1.5 text-left text-[#E4E4E7] transition-colors hover:bg-white/[0.08] hover:text-white cursor-pointer"
                          >
                            <div className="min-w-0">
                              <div className="truncate font-medium text-[#F4F4F6]">
                                Load {qwenPreset.label}
                              </div>
                              <div className="text-[11px] text-[#71717A]">
                                {qwenPreset.sizeLabel} · WebGPU / WASM in browser
                              </div>
                            </div>
                            <Download className="h-3.5 w-3.5 shrink-0 text-[#38BDF8]" />
                          </button>
                        );
                      }
                      return null;
                    })()}
                </div>

                {endpointModels.length > 0 && (
                  <div className="space-y-1 border-t border-white/[0.06] pt-2">
                    <div className="px-2 text-[10.5px] font-medium text-[#7A8499]">
                      Endpoint Models
                    </div>
                    {endpointModels.map((opt) => {
                      const isActive =
                        harnessTarget.kind === 'browser-endpoint' &&
                        opt.target.kind === 'browser-endpoint' &&
                        harnessTarget.model === opt.target.model &&
                        (!harnessTarget.endpointId ||
                          harnessTarget.endpointId === opt.target.endpointId);
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => {
                            onChangeHarnessTarget(opt.target);
                            setShowModelPopover(false);
                          }}
                          className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left transition-colors ${
                            isActive
                              ? 'bg-white/[0.09] text-white'
                              : 'text-[#C5CBD6] hover:bg-white/[0.05] hover:text-white'
                          }`}
                        >
                          <div className="min-w-0">
                            <div className="truncate font-mono text-[11.5px]">{opt.label}</div>
                            <div className="truncate font-mono text-[10px] text-[#7A8499]">
                              {opt.subtitle}
                            </div>
                          </div>
                          {isActive && <Check className="h-3.5 w-3.5 shrink-0 text-[#4ADE80]" />}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="space-y-1 border-t border-white/[0.06] bg-white/[0.02] p-1.5">
                {onImportModelUrl && (
                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      const clean = modelUrlDraft.trim();
                      if (!clean) return;
                      setShowModelPopover(false);
                      onImportModelUrl(clean);
                      setModelUrlDraft('');
                    }}
                    className="flex items-center gap-1 px-1 pb-1"
                  >
                    <input
                      type="url"
                      data-testid="model-menu-url-input"
                      value={modelUrlDraft}
                      onChange={(e) => setModelUrlDraft(e.target.value)}
                      placeholder="Paste HF / .uor-r4 checkpoint URL…"
                      aria-label="HuggingFace or .uor-r4 URL"
                      className="min-w-0 flex-1 rounded-lg border border-white/[0.08] bg-[#07090F] px-2 py-1 font-mono text-[10.5px] text-white placeholder-[#5C667A] focus:border-[#38BDF8]/50 focus:outline-none"
                    />
                    <button
                      type="submit"
                      data-testid="model-menu-url-load-btn"
                      disabled={!modelUrlDraft.trim()}
                      className="shrink-0 rounded-lg bg-[#38BDF8]/18 px-2 py-1 text-[10.5px] font-medium text-[#7DD3FC] hover:bg-[#38BDF8]/30 hover:text-white disabled:opacity-40 cursor-pointer"
                    >
                      Load
                    </button>
                  </form>
                )}
                {onQuickLoadCheckpoint && (
                  <button
                    type="button"
                    data-testid="quick-load-checkpoint-btn"
                    onClick={() => {
                      setShowModelPopover(false);
                      onQuickLoadCheckpoint();
                    }}
                    className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-[11.5px] font-medium text-[#6EE7B7] transition-colors hover:bg-[#34D399]/10 hover:text-white"
                  >
                    <span className="flex items-center gap-1.5">
                      <Upload className="h-3.5 w-3.5" />
                      <span>Load .uor-lut checkpoint…</span>
                    </span>
                    <ChevronRight className="h-3.5 w-3.5 text-[#34D399]/60" />
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setShowModelPopover(false);
                    onOpenModels();
                  }}
                  className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-[11.5px] font-medium text-[#93B8FF] transition-colors hover:bg-white/[0.06] hover:text-white"
                >
                  <span className="flex items-center gap-1.5">
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                    <span>Manage models in Settings…</span>
                  </span>
                  <ChevronRight className="h-3.5 w-3.5 text-[#6D778B]" />
                </button>
              </div>
            </div>
          )}

          {/* Project Rules Inspector Popover */}
          {showRulesPopover && projectRules.length > 0 && (
            <div
              data-testid="project-rules-popover"
              className="studio-popover-in mb-2 w-full max-w-[380px] overflow-hidden rounded-2xl border border-white/[0.09] bg-[#0B0E15]/86 text-xs shadow-[inset_0_1px_0_rgba(255,255,255,0.07),0_20px_56px_rgba(0,0,0,0.62)] backdrop-blur-2xl"
            >
              <div className="flex items-center justify-between gap-2 border-b border-white/[0.06] px-3 py-2">
                <div className="min-w-0">
                  <div className="text-[11.5px] font-medium text-white">Workspace Project Rules</div>
                  <div className="text-[10.5px] text-[#7A8499]">
                    Auto-loaded on coding turns · skipped during casual chat
                  </div>
                </div>
                {onToggleProjectRules && (
                  <button
                    type="button"
                    onClick={onToggleProjectRules}
                    aria-pressed={projectRulesEnabled}
                    className={`shrink-0 rounded-md border px-2 py-0.5 font-mono text-[10px] transition-colors ${
                      projectRulesEnabled
                        ? 'border-[#38BDF8]/30 bg-[#38BDF8]/10 text-[#93B8FF] hover:bg-[#38BDF8]/20'
                        : 'border-white/[0.08] bg-white/[0.04] text-[#7A8499] hover:text-white'
                    }`}
                  >
                    {projectRulesEnabled ? 'Active' : 'Off'}
                  </button>
                )}
              </div>
              <div className="max-h-52 divide-y divide-white/[0.05] overflow-y-auto p-1.5">
                {projectRules.map((rule) => (
                  <div
                    key={rule.id}
                    className="flex items-start justify-between gap-2 rounded-lg px-2 py-2 hover:bg-white/[0.04]"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-mono text-[11px] text-[#DCE4F5]">
                        {rule.path}
                      </div>
                      <div className="mt-0.5 line-clamp-2 text-[10.5px] leading-snug text-[#848B9B]">
                        {rule.content.replace(/^#+\s*/gm, '').trim().slice(0, 140)}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setShowRulesPopover(false);
                        onOpenFile(rule.path);
                      }}
                      className="shrink-0 rounded-md border border-white/[0.08] px-2 py-0.5 text-[10.5px] text-[#93B8FF] transition-colors hover:border-[#4F8BFF]/50 hover:text-white"
                    >
                      Open
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Saved Prompt Snippets Popover */}
          {showSnippetsPopover && (
            <div
              data-testid="prompt-snippets-popover"
              className="studio-popover-in mb-2 w-full max-w-[420px] overflow-hidden rounded-2xl border border-white/[0.09] bg-[#0B0E15]/88 text-xs shadow-[inset_0_1px_0_rgba(255,255,255,0.07),0_20px_56px_rgba(0,0,0,0.62)] backdrop-blur-2xl"
            >
              <div className="flex items-center justify-between gap-2 border-b border-white/[0.06] px-3 py-2">
                <div className="flex items-center gap-1.5">
                  <Bookmark className="h-3.5 w-3.5 text-[#38BDF8]" />
                  <span className="text-[11.5px] font-medium text-white">Prompt Snippets</span>
                </div>
                <span className="font-mono text-[10px] text-[#7A8499]">/snippet</span>
              </div>

              <div className="max-h-56 divide-y divide-white/[0.05] overflow-y-auto p-1.5">
                {snippets.length === 0 ? (
                  <div className="px-2.5 py-4 text-center text-[11px] text-[#7A8499]">
                    No saved snippets yet. Type a prompt below to save one.
                  </div>
                ) : (
                  snippets.map((snip) => (
                    <div
                      key={snip.id}
                      className="flex items-start justify-between gap-2 rounded-lg px-2 py-2 hover:bg-white/[0.04]"
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setInput(snip.prompt);
                          setCursorPos(snip.prompt.length);
                          setShowSnippetsPopover(false);
                          requestAnimationFrame(() => textareaRef.current?.focus());
                        }}
                        className="min-w-0 flex-1 text-left"
                      >
                        <div className="truncate text-[11.5px] font-medium text-[#E5ECF9]">
                          {snip.title}
                        </div>
                        <div className="mt-0.5 line-clamp-2 text-[10.5px] leading-snug text-[#848EA4]">
                          {snip.prompt}
                        </div>
                      </button>
                      <div className="flex shrink-0 items-center gap-1 pt-0.5">
                        <button
                          type="button"
                          onClick={() => {
                            setShowSnippetsPopover(false);
                            if (isGenerating && onQueueMessage) {
                              onQueueMessage(snip.prompt);
                            } else {
                              onSendMessage(snip.prompt);
                            }
                          }}
                          title={isGenerating ? 'Queue snippet' : 'Run snippet now'}
                          aria-label={`Run ${snip.title}`}
                          className="flex h-6 w-6 items-center justify-center rounded-md border border-white/[0.08] bg-white/[0.04] text-[#6EE7B7] transition-colors hover:bg-[#34D399]/18 hover:text-white"
                        >
                          <Play className="h-3 w-3" />
                        </button>
                        {onDeleteSnippet && (
                          <button
                            type="button"
                            onClick={() => onDeleteSnippet(snip.id)}
                            title="Delete snippet"
                            aria-label={`Delete ${snip.title}`}
                            className="flex h-6 w-6 items-center justify-center rounded-md text-[#6E778C] transition-colors hover:bg-rose-500/15 hover:text-rose-300"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                    </div>
                  ))
                )}
              </div>

              {onAddSnippet && (
                <div className="border-t border-white/[0.06] bg-white/[0.02] p-2">
                  <div className="flex items-center gap-1.5">
                    <input
                      type="text"
                      value={snippetTitleDraft}
                      onChange={(e) => setSnippetTitleDraft(e.target.value)}
                      placeholder={
                        input.trim()
                          ? 'Snippet title for current draft…'
                          : 'Type a prompt in composer first…'
                      }
                      className="min-w-0 flex-1 rounded-lg border border-white/[0.08] bg-[#080A10]/70 px-2.5 py-1 text-[11px] text-white placeholder-[#6A748A] focus:border-[#38BDF8]/50 focus:outline-none"
                    />
                    <button
                      type="button"
                      disabled={!input.trim()}
                      onClick={() => {
                        const promptText = input.trim();
                        if (!promptText) return;
                        onAddSnippet(snippetTitleDraft.trim() || promptText.slice(0, 32), promptText);
                        setSnippetTitleDraft('');
                      }}
                      className="shrink-0 rounded-lg bg-[#38BDF8]/18 px-2.5 py-1 text-[11px] font-medium text-[#7DD3FC] ring-1 ring-inset ring-[#38BDF8]/30 transition-colors hover:bg-[#38BDF8]/28 hover:text-white disabled:opacity-40"
                    >
                      Save Draft
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Inline Runtime Quick-Controls Popover */}
          {showQuickControlsPopover && (
            <div
              data-testid="quick-controls-popover"
              className="studio-popover-in ml-auto mb-2 w-full max-w-[340px] overflow-hidden rounded-[12px] border border-white/[0.09] bg-[#131317] p-3 text-xs shadow-[0_20px_56px_rgba(0,0,0,0.62)]"
            >
              <div className="space-y-3">
                {/* Thinking Budget */}
                {onChangeThinkingBudget && (
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[11.5px] font-medium text-[#E4E4E7]">Thinking Budget</span>
                      <span className="font-mono text-[10.5px] text-[#71717A]">
                        {String(thinkingBudget)}
                      </span>
                    </div>
                    <div className="grid grid-cols-5 gap-1">
                      {THINKING_BUDGET_PRESETS.map((preset) => {
                        const active = thinkingBudget === preset.value;
                        return (
                          <button
                            key={String(preset.value)}
                            type="button"
                            onClick={() => onChangeThinkingBudget(preset.value)}
                            className={`rounded-md px-1.5 py-1 text-center text-[11px] font-medium transition-colors cursor-pointer ${
                              active
                                ? 'bg-white/[0.12] text-white'
                                : 'bg-white/[0.03] text-[#71717A] hover:bg-white/[0.07] hover:text-white'
                            }`}
                          >
                            {preset.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Tool Approval & Online Tools */}
                <div className="grid grid-cols-2 gap-2 border-t border-white/[0.06] pt-2.5">
                  {onChangeToolPolicy && (
                    <button
                      type="button"
                      onClick={() =>
                        onChangeToolPolicy(toolPolicy === 'auto' ? 'review' : 'auto')
                      }
                      className={`flex items-center justify-between rounded-md border px-2.5 py-1.5 text-[11.5px] transition-colors cursor-pointer ${
                        toolPolicy === 'review'
                          ? 'border-[#F59E0B]/35 bg-[#F59E0B]/12 text-[#FCD34D]'
                          : 'border-white/[0.08] bg-white/[0.03] text-[#D4D4D8] hover:bg-white/[0.06]'
                      }`}
                    >
                      <span>Tools</span>
                      <span className="font-mono text-[10.5px]">
                        {toolPolicy === 'review' ? 'Review' : 'Auto'}
                      </span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={onToggleOnlineTools}
                    className={`flex items-center justify-between rounded-md border px-2.5 py-1.5 text-[11.5px] transition-colors cursor-pointer ${
                      allowOnlineTools
                        ? 'border-[#34D399]/30 bg-[#34D399]/10 text-[#6EE7B7]'
                        : 'border-white/[0.08] bg-white/[0.03] text-[#A1A1AA] hover:bg-white/[0.06]'
                    }`}
                  >
                    <span>Web</span>
                    <span className="font-mono text-[10.5px]">
                      {allowOnlineTools ? 'Online' : 'Offline'}
                    </span>
                  </button>
                </div>

                {/* Consolidated Snippets, Rules & Context/KV Actions (moved from footer) */}
                <div className="flex flex-wrap items-center justify-between gap-1.5 border-t border-white/[0.06] pt-2.5 text-[11px]">
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      data-testid="chat-snippets-btn"
                      onClick={() => {
                        setShowQuickControlsPopover(false);
                        setShowSnippetsPopover(true);
                      }}
                      className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-white/[0.03] px-2 py-1 text-[#C8D1E2] hover:bg-white/[0.07] hover:text-white cursor-pointer"
                    >
                      <Bookmark className="h-3 w-3 text-[#7DD3FC]" />
                      <span>Snippets</span>
                    </button>
                    {projectRules.length > 0 && (
                      <button
                        type="button"
                        data-testid="active-project-rules-badge"
                        onClick={() => {
                          setShowQuickControlsPopover(false);
                          setShowRulesPopover(true);
                        }}
                        className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-white/[0.03] px-2 py-1 text-[#C8D1E2] hover:bg-white/[0.07] hover:text-white cursor-pointer"
                      >
                        <BookOpen className="h-3 w-3 text-[#34D399]" />
                        <span>Rules ({projectRules.length})</span>
                      </button>
                    )}
                  </div>
                  {messages.length >= 2 && (
                    <button
                      type="button"
                      onClick={() => {
                        setShowQuickControlsPopover(false);
                        onExecuteSlashCommand('compact', '');
                      }}
                      className="rounded-lg border border-white/[0.08] bg-white/[0.03] px-2 py-1 font-mono text-[10px] text-[#9BB0D4] hover:bg-white/[0.07] hover:text-white cursor-pointer"
                    >
                      Compact ({messages.length})
                    </button>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* Queued Follow-Up Messages Strip (while streaming) */}
          {queuedMessages.length > 0 && (
            <div
              data-testid="queued-messages-strip"
              className="mb-2 space-y-1 rounded-xl border border-[#38BDF8]/20 bg-[#0A101B]/72 px-2.5 py-2 backdrop-blur-xl"
            >
              <div className="flex items-center justify-between px-1 text-[10.5px] font-medium text-[#7DD3FC]">
                <span className="flex items-center gap-1.5">
                  <ListPlus className="h-3 w-3" />
                  <span>
                    Queued follow-ups ({queuedMessages.length}) · auto-sends when turn finishes
                  </span>
                </span>
              </div>
              {queuedMessages.map((qText, idx) => (
                <div
                  key={`${idx}-${qText.slice(0, 16)}`}
                  className="flex items-center justify-between gap-2 rounded-lg bg-white/[0.04] px-2.5 py-1.5 text-[11.5px]"
                >
                  <span className="min-w-0 flex-1 truncate text-[#DCE5F5]">
                    <span className="mr-1.5 font-mono text-[10px] text-[#6B768C]">#{idx + 1}</span>
                    {qText}
                  </span>
                  <div className="flex shrink-0 items-center gap-1">
                    {onSendQueuedNow && (
                      <button
                        type="button"
                        onClick={() => onSendQueuedNow(idx)}
                        title="Interrupt current stream & send now"
                        className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[10.5px] text-[#7DD3FC] transition-colors hover:bg-[#38BDF8]/18 hover:text-white"
                      >
                        <SendHorizontal className="h-3 w-3" />
                        <span>Now</span>
                      </button>
                    )}
                    {onRemoveQueuedMessage && (
                      <button
                        type="button"
                        onClick={() => onRemoveQueuedMessage(idx)}
                        aria-label="Remove queued message"
                        className="rounded p-0.5 text-[#7A8499] transition-colors hover:bg-white/[0.08] hover:text-white"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Antigravity Sticky Multi-File Review Bar */}
          {modifiedPaths.length > 0 && onOpenDiffForFile && onAcceptAllFiles && onRevertAllFiles && (
            <ChangedFilesReviewBar
              modifiedPaths={modifiedPaths}
              onReviewFile={onOpenDiffForFile}
              onAcceptFile={onAcceptFile}
              onRevertFile={onRevertFile}
              onAcceptAll={onAcceptAllFiles}
              onRevertAll={onRevertAllFiles}
              onOpenPrDrawer={onOpenPrDrawer ? () => onOpenPrDrawer('create') : undefined}
            />
          )}

          {/* Composer Input Card (supports drag-and-drop local files & screenshot paste) */}
          {/* Antigravity Live Focus Strip + Token/Hopf Telemetry Ribbon */}
          {(isGenerating || messages.length > 0 || activePlanSteps.length > 0) && (() => {
            const doneCount = activePlanSteps.filter((s) => s.status === 'done').length;
            const inProgStep = activePlanSteps.find((s) => s.status === 'in_progress');
            const focusLabel = isGenerating
              ? activeStreamPhase === 'tool' && activeToolName
                ? `Running ${activeToolName}…`
                : activeStreamPhase === 'thinking'
                  ? 'Tracing S³ · thinking…'
                  : inProgStep
                    ? inProgStep.title
                    : 'Streaming tokens on S³…'
              : activePlanSteps.length > 0
                ? `${doneCount}/${activePlanSteps.length} plan steps`
                : 'Ready on S³';
            const lastMetrics = [...messages].reverse().find((m) => m.streamStats)?.streamStats;
            const phaseDeg = manifold ? Math.round((manifold.fiberPhaseRad * 180) / Math.PI) : 0;
            const clFrame = manifold?.cl06Frame ?? 0;
            const tokSec = lastMetrics?.streamTokPerSec;

            return (
              <div className="mb-1.5 space-y-1">
                {showFocusChecklist && activePlanSteps.length > 0 && (
                  <div className="studio-popover-in studio-glass-card rounded-xl border border-white/[0.11] p-2.5 text-[11.5px]">
                    <div className="mb-1.5 flex items-center justify-between text-[10.5px] font-medium uppercase tracking-wider text-[#8FA3C8]">
                      <span>Active Plan Checklist</span>
                      <span>
                        {doneCount}/{activePlanSteps.length}
                      </span>
                    </div>
                    <div className="space-y-1">
                      {activePlanSteps.map((st, idx) => (
                        <button
                          key={`focus-step-${idx}-${st.title}`}
                          type="button"
                          onClick={() =>
                            activePlanMessageId && onToggleTaskStep?.(activePlanMessageId, idx)
                          }
                          className="flex w-full items-center gap-2 rounded-lg px-2 py-1 text-left transition-colors hover:bg-white/[0.05] cursor-pointer"
                        >
                          {st.status === 'done' ? (
                            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#34D399]" />
                          ) : st.status === 'in_progress' ? (
                            <HopfPulseGlyph size={14} />
                          ) : (
                            <Circle className="h-3.5 w-3.5 shrink-0 text-[#6E80A3]" />
                          )}
                          <span
                            className={
                              st.status === 'done'
                                ? 'truncate text-[#8FA3C8] line-through'
                                : 'truncate text-[#E6EEFF]'
                            }
                          >
                            {st.title}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <div
                  data-testid="live-focus-telemetry-strip"
                  className="studio-glass-card flex items-center justify-between gap-2 rounded-xl border border-white/[0.1] px-3 py-1.5 text-[11px]"
                >
                  <button
                    type="button"
                    onClick={() => activePlanSteps.length > 0 && setShowFocusChecklist((v) => !v)}
                    aria-expanded={activePlanSteps.length > 0 ? showFocusChecklist : undefined}
                    className={`flex min-w-0 items-center gap-2 text-left ${
                      activePlanSteps.length > 0 ? 'cursor-pointer hover:text-white' : 'cursor-default'
                    }`}
                  >
                    <HopfPulseGlyph size={13} className="shrink-0" />
                    <span className="truncate font-medium text-[#D8E5FF]">{focusLabel}</span>
                    {activePlanSteps.length > 0 &&
                      (showFocusChecklist ? (
                        <ChevronDown className="h-3 w-3 shrink-0 text-[#7D92BA]" />
                      ) : (
                        <ChevronUp className="h-3 w-3 shrink-0 text-[#7D92BA]" />
                      ))}
                  </button>

                  <div className="flex shrink-0 items-center gap-2">
                    {activeGitHubPr && onOpenPrDrawer && (
                      <button
                        type="button"
                        onClick={() => onOpenPrDrawer('review')}
                        className={`hidden items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] sm:inline-flex cursor-pointer ${
                          activeGitHubPr.state === 'merged'
                            ? 'studio-pr-merged'
                            : activeGitHubPr.state === 'open'
                              ? 'studio-pr-open'
                              : 'border-white/15 bg-white/5 text-[#A9B8D6]'
                        }`}
                      >
                        {activeGitHubPr.state === 'merged' ? (
                          <GitMerge className="h-2.5 w-2.5" />
                        ) : (
                          <GitPullRequest className="h-2.5 w-2.5" />
                        )}
                        <span>#{activeGitHubPr.number}</span>
                      </button>
                    )}

                    {onOpenTelemetry && (
                      <button
                        type="button"
                        onClick={onOpenTelemetry}
                        title="Open Live Telemetry & Hopf Token Traces"
                        className="inline-flex items-center gap-1.5 rounded-md border border-white/[0.08] bg-white/[0.04] px-2 py-0.5 font-mono text-[10px] tabular-nums text-[#9CC2FF] transition-colors hover:border-[#38BDF8]/40 hover:text-white cursor-pointer"
                      >
                        <svg width="18" height="10" viewBox="0 0 18 10" aria-hidden="true">
                          <polyline
                            fill="none"
                            stroke="#38BDF8"
                            strokeWidth="1.4"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            points="1,7 4,4 7,6 10,2 13,5 17,3"
                          />
                        </svg>
                        <span>
                          {typeof tokSec === 'number' && Number.isFinite(tokSec) && tokSec > 0
                            ? `${tokSec >= 100 ? Math.round(tokSec) : tokSec.toFixed(1)} t/s · `
                            : ''}
                          S¹ {phaseDeg}° · f{clFrame}
                        </span>
                      </button>
                    )}
                  </div>
                </div>
              </div>
            );
          })()}

          <form
            onSubmit={handleSubmit}
            onDragOver={(e) => {
              const hasFiles = e.dataTransfer?.types?.includes('Files');
              if (!onDropFilesToChat && !hasFiles) return;
              e.preventDefault();
              setIsDraggingFiles(true);
            }}
            onDragLeave={() => setIsDraggingFiles(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDraggingFiles(false);
              if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                const allFiles = Array.from(e.dataTransfer.files);
                const imageFiles = allFiles.filter((f) => f.type.startsWith('image/'));
                const nonImageFiles = allFiles.filter((f) => !f.type.startsWith('image/'));
                if (imageFiles.length > 0) {
                  ingestImageFiles(imageFiles);
                }
                if (nonImageFiles.length > 0 && onDropFilesToChat) {
                  onDropFilesToChat(e.dataTransfer.files);
                }
              }
            }}
            className={`studio-glass-card rounded-2xl border transition-colors focus-within:border-[#38BDF8]/40 ${
              isDraggingFiles ? 'border-[#38BDF8]/70 ring-1 ring-[#38BDF8]/30' : 'border-white/[0.12]'
            }`}
          >
            {pendingImages.length > 0 && (
              <div
                data-testid="composer-image-chips"
                className="flex flex-wrap items-center gap-2 border-b border-white/[0.06] px-3.5 pt-2.5 pb-2"
              >
                {pendingImages.map((img) => (
                  <div
                    key={img.id}
                    className="relative flex items-center gap-2 rounded-xl border border-white/[0.1] bg-white/[0.04] py-1 pr-2 pl-1"
                  >
                    <img
                      src={img.dataUrl}
                      alt={img.name}
                      className="h-7 w-7 rounded-lg object-cover"
                    />
                    <span className="max-w-[110px] truncate font-mono text-[10.5px] text-[#E4E4E7]">
                      {img.name}
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        setPendingImages((prev) => prev.filter((item) => item.id !== img.id))
                      }
                      aria-label={`Remove ${img.name}`}
                      className="rounded p-0.5 text-[#71717A] hover:bg-white/[0.08] hover:text-white cursor-pointer"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}
            <textarea
              ref={textareaRef}
              value={input}
              onChange={(e) => {
                setInput(e.target.value);
                setCursorPos(e.target.selectionStart ?? e.target.value.length);
                setDismissedAutocomplete(false);
                if (historyCursor !== -1) setHistoryCursor(-1);
              }}
              onPaste={(e) => {
                const items = Array.from(e.clipboardData?.items ?? []);
                const pastedImages: File[] = [];
                for (const item of items) {
                  if (item.kind === 'file' && item.type.startsWith('image/')) {
                    const f = item.getAsFile();
                    if (f) pastedImages.push(f);
                  }
                }
                if (pastedImages.length > 0) {
                  ingestImageFiles(pastedImages);
                }
              }}
              onClick={(e) => setCursorPos(e.currentTarget.selectionStart ?? input.length)}
              onKeyUp={(e) => setCursorPos(e.currentTarget.selectionStart ?? input.length)}
              onKeyDown={handleKeyDown}
              rows={1}
              placeholder={
                isDraggingFiles
                  ? 'Drop files, screenshots, or .uor-lut checkpoint…'
                  : isGenerating
                    ? 'Type next follow-up and press Enter to queue…'
                    : chatMode === 'plan'
                      ? 'Plan mode (read-only): describe a feature to plan…'
                      : chatMode === 'ask'
                        ? 'Ask a question…'
                        : 'Ask anything, @file for context, / for commands…'
              }
              aria-label="Agent chat prompt"
              className="w-full resize-none bg-transparent px-4 pt-3 pb-1.5 text-[13.5px] leading-relaxed text-[#F4F4F6] placeholder-[#71717A] focus:outline-none"
            />
            <div className="flex items-center justify-between gap-1 px-2.5 pb-2 pt-0.5 sm:gap-1.5">
              <div className="flex min-w-0 flex-1 items-center gap-1">
                {/* Unified Agent / Plan / Ask Switch */}
                <div
                  role="group"
                  aria-label="Chat mode"
                  className="flex shrink-0 items-center rounded-md bg-white/[0.04] p-0.5 text-[11px]"
                >
                  <button
                    type="button"
                    data-testid="chat-mode-agent-btn"
                    aria-pressed={chatMode !== 'ask' && chatMode !== 'plan'}
                    onClick={() => onChangeChatMode('agent')}
                    title="Agent mode — workspace, shell, and MCP tools execute directly"
                    className={`rounded px-1.5 py-0.5 font-medium transition-colors cursor-pointer sm:px-2 ${
                      chatMode !== 'ask' && chatMode !== 'plan'
                        ? 'bg-white/[0.12] text-[#F4F4F6]'
                        : 'text-[#71717A] hover:text-[#F4F4F6]'
                    }`}
                  >
                    Agent
                  </button>
                  <button
                    type="button"
                    data-testid="chat-mode-plan-btn"
                    aria-pressed={chatMode === 'plan'}
                    onClick={() => onChangeChatMode('plan')}
                    title="Plan mode — read-only exploration into an interactive Artifact before executing"
                    className={`rounded px-1.5 py-0.5 font-medium transition-colors cursor-pointer sm:px-2 ${
                      chatMode === 'plan'
                        ? 'bg-white/[0.12] text-[#F4F4F6]'
                        : 'text-[#71717A] hover:text-[#F4F4F6]'
                    }`}
                  >
                    Plan
                  </button>
                  <button
                    type="button"
                    data-testid="chat-mode-ask-btn"
                    aria-pressed={chatMode === 'ask'}
                    onClick={() => onChangeChatMode('ask')}
                    title="Ask mode — direct chat without tool calls"
                    className={`rounded px-1.5 py-0.5 font-medium transition-colors cursor-pointer sm:px-2 ${
                      chatMode === 'ask'
                        ? 'bg-white/[0.12] text-[#F4F4F6]'
                        : 'text-[#71717A] hover:text-[#F4F4F6]'
                    }`}
                  >
                    Ask
                  </button>
                </div>

                {/* Model Selector */}
                {(() => {
                  const statusDotClass = convertedStatus.loaded
                    ? 'bg-[#34D399]'
                    : harnessTarget.kind === 'native-uorl'
                      ? 'bg-[#38BDF8]'
                      : convertedStatus.savedOffline || isRestoringOfflineModel
                        ? 'bg-[#F59E0B]'
                        : 'bg-[#71717A]';
                  return (
                    <button
                      type="button"
                      data-testid="composer-model-selector-btn"
                      onClick={() => {
                        setShowModelPopover((v) => !v);
                        setShowContextPicker(false);
                        setShowRulesPopover(false);
                        setShowSnippetsPopover(false);
                        setShowQuickControlsPopover(false);
                      }}
                      aria-expanded={showModelPopover}
                      className="flex min-w-0 items-center gap-1.5 rounded-md px-2 py-1 text-[11.5px] font-medium text-[#A1A1AA] transition-colors hover:bg-white/[0.06] hover:text-[#F4F4F6] cursor-pointer"
                    >
                      <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${statusDotClass}`} />
                      <span className="max-w-[132px] truncate sm:max-w-[180px]">{activeTargetLabel}</span>
                      <ChevronDown className="h-3 w-3 shrink-0 text-[#71717A]" />
                    </button>
                  );
                })()}

                {/* Quiet inline safety/network badges when non-default */}
                {toolPolicy === 'review' && (
                  <button
                    type="button"
                    onClick={() => setShowQuickControlsPopover(true)}
                    title="Tool approval required (click to adjust)"
                    className="hidden items-center gap-1 rounded bg-[#F59E0B]/12 px-1.5 py-0.5 text-[10px] font-medium text-[#FCD34D] sm:inline-flex cursor-pointer"
                  >
                    Review
                  </button>
                )}
                {!allowOnlineTools && (
                  <button
                    type="button"
                    onClick={() => setShowQuickControlsPopover(true)}
                    title="Online search offline (click to enable)"
                    className="hidden items-center gap-1 rounded bg-white/[0.05] px-1.5 py-0.5 text-[10px] font-medium text-[#71717A] hover:text-[#F4F4F6] sm:inline-flex cursor-pointer"
                  >
                    Offline
                  </button>
                )}

                {/* Minimal Context & File Attachments */}
                <button
                  type="button"
                  onClick={() => {
                    setShowContextPicker((v) => !v);
                    setShowModelPopover(false);
                    setShowRulesPopover(false);
                    setShowSnippetsPopover(false);
                    setShowQuickControlsPopover(false);
                  }}
                  title="Attach workspace files or local folder (@)"
                  aria-label="Attach workspace context"
                  className={`flex h-6 shrink-0 items-center gap-0.5 rounded-md px-1.5 text-[11px] transition-colors cursor-pointer ${
                    showContextPicker || attachedPaths.length > 0
                      ? 'bg-white/[0.1] text-[#F4F4F6]'
                      : 'text-[#71717A] hover:bg-white/[0.06] hover:text-[#F4F4F6]'
                  }`}
                >
                  <AtSign strokeWidth={1.65} className="h-3.5 w-3.5" />
                  {attachedPaths.length > 0 && (
                    <span className="font-mono text-[10px] tabular-nums">{attachedPaths.length}</span>
                  )}
                </button>

                {onUploadFilesFromChat && (
                  <button
                    type="button"
                    onClick={onUploadFilesFromChat}
                    data-testid="chat-upload-file-btn"
                    title="Attach files from your PC"
                    aria-label="Add files from PC"
                    className="hidden h-6 w-6 shrink-0 items-center justify-center rounded-md text-[#71717A] transition-colors hover:bg-white/[0.06] hover:text-[#F4F4F6] sm:flex cursor-pointer"
                  >
                    <Paperclip strokeWidth={1.65} className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>

              <div className="flex shrink-0 items-center gap-1">
                <div className="hidden sm:flex">
                  <ComposerContextMeter
                  estimatedTokens={Math.round(
                    messages.reduce((sum, m) => sum + Math.ceil((m.content?.length ?? 0) / 3.8) + 8, 0) +
                      attachedPaths.reduce((sum, p) => {
                        const f = files.find((item) => item.path === p);
                        return sum + (f ? Math.ceil(f.content.length / 4) : 0);
                      }, 0)
                  )}
                  maxContextTokens={maxContextTokens}
                  cachedKvTokens={
                    [...messages].reverse().find((m) => m.role === 'assistant')?.kvCachedTokens ?? 0
                  }
                  messageCount={messages.length}
                  isGenerating={isGenerating}
                  onCompact={() => onExecuteSlashCommand('compact', '')}
                />
                </div>

                {speechApiSupported && (
                  <button
                    type="button"
                    data-testid="composer-voice-btn"
                    onClick={toggleVoiceDictation}
                    aria-pressed={isVoiceListening}
                    aria-label={isVoiceListening ? 'Stop voice dictation' : 'Voice-to-prompt dictation'}
                    title={isVoiceListening ? 'Stop voice dictation' : 'Dictate prompt with microphone'}
                    className={`flex h-6 w-6 items-center justify-center rounded-md transition-colors cursor-pointer ${
                      isVoiceListening
                        ? 'animate-pulse bg-rose-500/20 text-rose-300'
                        : 'text-[#71717A] hover:bg-white/[0.06] hover:text-[#F4F4F6]'
                    }`}
                  >
                    {isVoiceListening ? (
                      <MicOff strokeWidth={1.65} className="h-3.5 w-3.5" />
                    ) : (
                      <Mic strokeWidth={1.65} className="h-3.5 w-3.5" />
                    )}
                  </button>
                )}

                <button
                  type="button"
                  data-testid="chat-quick-controls-btn"
                  aria-expanded={showQuickControlsPopover}
                  aria-label="Runtime quick controls"
                  title="Options (Web, Snippets, Rules, Thinking Budget)"
                  onClick={() => {
                    setShowQuickControlsPopover((v) => !v);
                    setShowModelPopover(false);
                    setShowContextPicker(false);
                    setShowRulesPopover(false);
                    setShowSnippetsPopover(false);
                  }}
                  className={`flex h-6 w-6 items-center justify-center rounded-md transition-colors cursor-pointer ${
                    showQuickControlsPopover
                      ? 'bg-white/[0.1] text-[#F4F4F6]'
                      : 'text-[#71717A] hover:bg-white/[0.06] hover:text-[#F4F4F6]'
                  }`}
                >
                  <SlidersHorizontal strokeWidth={1.65} className="h-3.5 w-3.5" />
                </button>

                {isGenerating ? (
                  <>
                    {input.trim() && onQueueMessage && (
                      <button
                        type="submit"
                        data-testid="queue-message-btn"
                        aria-label="Queue follow-up message"
                        title="Queue message (sends automatically when streaming finishes)"
                        className="flex h-7 items-center gap-1 rounded-full bg-white/[0.1] px-2.5 text-[11px] font-medium text-[#F4F4F6] transition-colors hover:bg-white/[0.16] cursor-pointer"
                      >
                        <ListPlus className="h-3.5 w-3.5" />
                        <span>Queue</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={onStopGenerating}
                      aria-label="Stop generation"
                      className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-rose-500/20 text-rose-300 transition-colors hover:bg-rose-500/30 cursor-pointer"
                    >
                      <Square className="h-3 w-3 fill-current" />
                    </button>
                  </>
                ) : (
                  <button
                    type="submit"
                    disabled={!input.trim() && pendingImages.length === 0}
                    aria-label="Send message"
                    className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-gradient-to-tr from-[#38BDF8] to-[#818CF8] text-[#040814] shadow-[0_0_16px_rgba(56,189,248,0.34)] transition-all hover:brightness-110 active:scale-95 disabled:bg-none disabled:bg-white/[0.08] disabled:text-[#6E80A3] disabled:shadow-none cursor-pointer"
                  >
                    <ArrowUp className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </div>
          </form>

          {/* 4 Sleek Horizontal Starter Prompt Pills below the centered Hero Composer */}
          {isCenter &&
            isEmpty &&
            !showContextPicker &&
            !showModelPopover &&
            !showRulesPopover &&
            !showSnippetsPopover &&
            !showQuickControlsPopover &&
            slashMatches.length === 0 &&
            mentionMatches.length === 0 && (
              <div
                data-testid="hero-starter-grid"
                className="studio-fade-in mt-3.5 flex flex-wrap items-center justify-center gap-2"
              >
                {STARTER_CARDS.map((card) => (
                  <button
                    key={card.id}
                    type="button"
                    onClick={() => onSendMessage(card.prompt)}
                    title={card.prompt}
                    className="studio-glass-card inline-flex items-center gap-1.5 rounded-full border border-white/[0.11] px-3 py-1.5 text-[12px] font-medium text-[#C5D3EE] transition-all hover:border-[#38BDF8]/45 hover:text-white cursor-pointer"
                  >
                    {card.kind === 'orbit' ? (
                      <Orbit strokeWidth={1.65} className="h-3.5 w-3.5 text-[#38BDF8]" />
                    ) : card.kind === 'terminal' ? (
                      <Terminal strokeWidth={1.65} className="h-3.5 w-3.5 text-[#34D399]" />
                    ) : card.kind === 'mermaid' ? (
                      <Workflow strokeWidth={1.65} className="h-3.5 w-3.5 text-[#C084FC]" />
                    ) : (
                      <FileCode2 strokeWidth={1.65} className="h-3.5 w-3.5 text-[#FBBF24]" />
                    )}
                    <span>{card.title}</span>
                  </button>
                ))}
              </div>
            )}
        </div>
      </div>
      <VisualLightboxModal
        visual={lightboxVisual}
        onClose={() => setLightboxVisual(null)}
      />
    </div>
  );
}
