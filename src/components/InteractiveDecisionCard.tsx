import { useCallback, useEffect, useState } from 'react';
import { Check, CheckCircle2, ChevronLeft, ChevronRight, MessageSquare, SendHorizontal, Sparkles } from 'lucide-react';
import {
  formatInteractiveAnswersPrompt,
  InteractiveQuestionBlock,
} from '../engine/interactiveAgentCards';

interface InteractiveDecisionCardProps {
  readonly block: InteractiveQuestionBlock;
  readonly disabled?: boolean;
  readonly onSubmitAnswer: (formattedPrompt: string) => void;
}

export function InteractiveDecisionCard({
  block,
  disabled = false,
  onSubmitAnswer,
}: InteractiveDecisionCardProps) {
  const [selections, setSelections] = useState<Record<number, string[]>>({});
  const [customInputs, setCustomInputs] = useState<Record<number, string>>({});
  const [otherActive, setOtherActive] = useState<Record<number, boolean>>({});
  const [activeTab, setActiveTab] = useState(0);
  const [submittedSummary, setSubmittedSummary] = useState<string | null>(null);

  const totalQuestions = block.questions.length;
  const clampedTab = Math.min(activeTab, Math.max(0, totalQuestions - 1));

  const toggleOption = useCallback((qIdx: number, option: string, isMulti: boolean) => {
    if (disabled || submittedSummary) return;
    if (!isMulti) {
      setOtherActive((o) => ({ ...o, [qIdx]: false }));
      setCustomInputs((c) => {
        if (!(qIdx in c)) return c;
        const next = { ...c };
        delete next[qIdx];
        return next;
      });
    }
    setSelections((prev) => {
      const current = prev[qIdx] ?? [];
      if (isMulti) {
        const exists = current.includes(option);
        return {
          ...prev,
          [qIdx]: exists ? current.filter((item) => item !== option) : [...current, option],
        };
      }
      return { ...prev, [qIdx]: [option] };
    });
  }, [disabled, submittedSummary]);

  const hasAnyAnswer = block.questions.some((_, idx) => {
    const picked = selections[idx]?.length ?? 0;
    const custom = (customInputs[idx] ?? '').trim().length > 0;
    return picked > 0 || custom;
  });

  const submitCurrent = useCallback(() => {
    if (disabled || submittedSummary) return;
    const prompt = formatInteractiveAnswersPrompt(block.questions, selections, customInputs);
    if (!prompt) return;
    setSubmittedSummary(prompt);
    onSubmitAnswer(prompt);
  }, [block.questions, customInputs, disabled, onSubmitAnswer, selections, submittedSummary]);

  useEffect(() => {
    if (disabled || submittedSummary) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const activeTag = (document.activeElement?.tagName || '').toLowerCase();
      if (activeTag === 'input' || activeTag === 'textarea' || activeTag === 'select') return;
      const num = Number(e.key);
      const curQ = block.questions[clampedTab];
      if (curQ && Number.isInteger(num) && num >= 1 && num <= curQ.options.length) {
        e.preventDefault();
        toggleOption(clampedTab, curQ.options[num - 1], Boolean(curQ.isMultiSelect));
      } else if (e.key === 'Enter' && !e.shiftKey && hasAnyAnswer && !e.metaKey && !e.ctrlKey) {
        e.preventDefault();
        submitCurrent();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [block.questions, clampedTab, disabled, hasAnyAnswer, submitCurrent, submittedSummary, toggleOption]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    submitCurrent();
  };

  if (submittedSummary) {
    return (
      <div
        data-testid="interactive-decision-card"
        className="mt-2.5 flex items-center justify-between gap-2 rounded-xl border border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] px-3 py-2 text-xs text-[var(--studio-success)]"
      >
        <span className="flex min-w-0 items-center gap-2">
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate font-medium">Answered: {submittedSummary}</span>
        </span>
      </div>
    );
  }

  return (
    <form
      onSubmit={handleSubmit}
      data-testid="interactive-decision-card"
      className="studio-glass-card mt-3 space-y-3 rounded-2xl border border-[var(--studio-accent-border)] p-3.5"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wide text-[var(--studio-accent-text)]">
          <Sparkles className="h-3.5 w-3.5" />
          <span>Choose an option to continue</span>
        </span>
        <div className="flex items-center gap-2">
          <span className="hidden font-mono text-[10px] text-[var(--studio-text-muted)] sm:inline">
            Keys 1–{block.questions[clampedTab]?.options.length ?? 4} · Enter
          </span>
          {totalQuestions > 1 && (
            <div className="flex items-center gap-1 rounded-lg border border-[var(--studio-border-hairline)] bg-[var(--studio-bg-recessed)] px-1 py-0.5 text-[10px] font-mono">
              <button
                type="button"
                onClick={() => setActiveTab((t) => Math.max(0, t - 1))}
                disabled={clampedTab === 0}
                aria-label="Previous question"
                className="p-0.5 text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)] disabled:opacity-35 cursor-pointer"
              >
                <ChevronLeft className="h-3 w-3" />
              </button>
              <span className="px-1 text-[var(--studio-text-secondary)]">
                {clampedTab + 1}/{totalQuestions}
              </span>
              <button
                type="button"
                onClick={() => setActiveTab((t) => Math.min(totalQuestions - 1, t + 1))}
                disabled={clampedTab >= totalQuestions - 1}
                aria-label="Next question"
                className="p-0.5 text-[var(--studio-text-muted)] hover:text-[var(--studio-text-primary)] disabled:opacity-35 cursor-pointer"
              >
                <ChevronRight className="h-3 w-3" />
              </button>
            </div>
          )}
        </div>
      </div>

      {block.questions.map((q, qIdx) => {
        if (totalQuestions > 1 && qIdx !== clampedTab) return null;
        const picked = selections[qIdx] ?? [];
        const isMulti = Boolean(q.isMultiSelect);
        return (
          <div key={qIdx} className="space-y-2">
            <div className="text-[12.5px] font-medium text-[var(--studio-text-primary)]">
              {q.question}
            </div>
            <div className="space-y-1.5">
              {q.options.map((opt, optIdx) => {
                const isRec = /^\(Recommended\)\s*/i.test(opt);
                const cleanLabel = opt.replace(/^\(Recommended\)\s*/i, '').trim();
                const selected = picked.includes(opt);
                return (
                  <button
                    key={optIdx}
                    type="button"
                    disabled={disabled}
                    data-testid={`decision-option-${qIdx}-${optIdx}`}
                    onClick={() => toggleOption(qIdx, opt, isMulti)}
                    className={`flex w-full items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left text-xs transition-all cursor-pointer disabled:opacity-50 ${
                      selected
                        ? 'border-[var(--studio-accent-border)] bg-[var(--studio-accent-soft)] text-[var(--studio-text-primary)]'
                        : 'border-[var(--studio-border-hairline)] bg-[var(--studio-bg-hover)] text-[var(--studio-text-secondary)] hover:border-[var(--studio-border)] hover:text-[var(--studio-text-primary)]'
                    }`}
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      <span
                        className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-md border font-mono text-[10px] ${
                          selected
                            ? 'border-[var(--studio-accent)] bg-[var(--studio-accent)] text-[var(--studio-text-on-accent)]'
                            : 'border-[var(--studio-border)] text-[var(--studio-text-muted)]'
                        }`}
                      >
                        {selected ? <Check className="h-3 w-3" /> : optIdx + 1}
                      </span>
                      <span className="min-w-0 break-words">{cleanLabel}</span>
                    </span>
                    {isRec && (
                      <span className="shrink-0 rounded-full border border-[var(--studio-success-border)] bg-[var(--studio-success-soft)] px-2 py-0.5 text-[10px] font-medium text-[var(--studio-success)]">
                        Recommended
                      </span>
                    )}
                  </button>
                );
              })}

              {/* Other custom response option */}
              <div className="pt-0.5">
                {otherActive[qIdx] ? (
                  <div className="flex items-center gap-2 rounded-xl border border-[var(--studio-border)] bg-[var(--studio-bg-recessed)] px-2.5 py-1.5">
                    <MessageSquare className="h-3.5 w-3.5 shrink-0 text-[var(--studio-accent-text)]" />
                    <input
                      type="text"
                      value={customInputs[qIdx] ?? ''}
                      onChange={(e) =>
                        setCustomInputs((prev) => ({ ...prev, [qIdx]: e.target.value }))
                      }
                      placeholder="Type custom answer…"
                      aria-label={`Custom answer for question ${qIdx + 1}`}
                      autoFocus
                      className="min-w-0 flex-1 bg-transparent text-xs text-[var(--studio-text-primary)] placeholder:text-[var(--studio-text-muted)] focus:outline-none"
                    />
                  </div>
                ) : (
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => {
                      if (!isMulti) {
                        setSelections((prev) => ({ ...prev, [qIdx]: [] }));
                      }
                      setOtherActive((prev) => ({ ...prev, [qIdx]: true }));
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-[11px] text-[var(--studio-text-muted)] transition-colors hover:bg-[var(--studio-bg-hover)] hover:text-[var(--studio-text-primary)] cursor-pointer"
                  >
                    <MessageSquare className="h-3 w-3" />
                    <span>Other…</span>
                  </button>
                )}
              </div>
            </div>
          </div>
        );
      })}

      <div className="flex items-center justify-end border-t border-[var(--studio-border-hairline)] pt-2.5">
        <button
          type="submit"
          disabled={disabled || !hasAnyAnswer}
          data-testid="decision-submit-btn"
          className="inline-flex items-center gap-1.5 rounded-xl bg-[var(--studio-accent)] px-3 py-1.5 text-xs font-semibold text-[var(--studio-text-on-accent)] transition-all hover:brightness-110 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
        >
          <SendHorizontal className="h-3.5 w-3.5" />
          <span>Submit Answer</span>
        </button>
      </div>
    </form>
  );
}
