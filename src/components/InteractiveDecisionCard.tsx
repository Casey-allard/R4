import { useState } from 'react';
import { Check, CheckCircle2, MessageSquare, SendHorizontal, Sparkles } from 'lucide-react';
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
  const [submittedSummary, setSubmittedSummary] = useState<string | null>(null);

  const toggleOption = (qIdx: number, option: string, isMulti: boolean) => {
    if (disabled || submittedSummary) return;
    setSelections((prev) => {
      const current = prev[qIdx] ?? [];
      if (isMulti) {
        const exists = current.includes(option);
        return {
          ...prev,
          [qIdx]: exists ? current.filter((item) => item !== option) : [...current, option],
        };
      }
      setOtherActive((o) => ({ ...o, [qIdx]: false }));
      return { ...prev, [qIdx]: [option] };
    });
  };

  const hasAnyAnswer = block.questions.some((_, idx) => {
    const picked = selections[idx]?.length ?? 0;
    const custom = (customInputs[idx] ?? '').trim().length > 0;
    return picked > 0 || custom;
  });

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (disabled || submittedSummary) return;
    const prompt = formatInteractiveAnswersPrompt(block.questions, selections, customInputs);
    if (!prompt) return;
    setSubmittedSummary(prompt);
    onSubmitAnswer(prompt);
  };

  if (submittedSummary) {
    return (
      <div
        data-testid="interactive-decision-card"
        className="mt-2.5 flex items-center justify-between gap-2 rounded-xl border border-emerald-500/25 bg-emerald-500/[0.08] px-3 py-2 text-xs text-[#A7F3D0]"
      >
        <span className="flex min-w-0 items-center gap-2">
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#34D399]" />
          <span className="truncate font-medium">Answered: {submittedSummary}</span>
        </span>
      </div>
    );
  }

  return (
    <form
      onSubmit={handleSubmit}
      data-testid="interactive-decision-card"
      className="mt-3 space-y-3 rounded-2xl border border-[#38BDF8]/25 bg-[#0A0F1A]/82 p-3.5 shadow-[inset_0_1px_0_rgba(255,255,255,0.06),0_10px_30px_rgba(0,0,0,0.38)] backdrop-blur-xl"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wide text-[#7DD3FC]">
          <Sparkles className="h-3.5 w-3.5" />
          <span>Choose an option to continue</span>
        </span>
        <span className="font-mono text-[10px] text-[#7A8499]">
          {block.questions.length} {block.questions.length === 1 ? 'decision' : 'decisions'}
        </span>
      </div>

      {block.questions.map((q, qIdx) => {
        const picked = selections[qIdx] ?? [];
        const isMulti = Boolean(q.isMultiSelect);
        return (
          <div key={qIdx} className="space-y-2">
            <div className="text-[12.5px] font-medium text-[#EEF3FC]">{q.question}</div>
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
                        ? 'border-[#38BDF8]/65 bg-[#38BDF8]/16 text-white shadow-[0_0_0_1px_rgba(56,189,248,0.2)]'
                        : 'border-white/[0.08] bg-white/[0.03] text-[#CBD5E1] hover:border-white/[0.18] hover:bg-white/[0.07] hover:text-white'
                    }`}
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      <span
                        className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-md border font-mono text-[10px] ${
                          selected
                            ? 'border-[#38BDF8] bg-[#38BDF8] text-[#090B0F]'
                            : 'border-white/[0.16] text-[#8E98AC]'
                        }`}
                      >
                        {selected ? <Check className="h-3 w-3" /> : optIdx + 1}
                      </span>
                      <span className="min-w-0 break-words">{cleanLabel}</span>
                    </span>
                    {isRec && (
                      <span className="shrink-0 rounded-full border border-emerald-400/35 bg-emerald-400/12 px-2 py-0.5 text-[10px] font-medium text-[#6EE7B7]">
                        Recommended
                      </span>
                    )}
                  </button>
                );
              })}

              {/* Other custom response option */}
              <div className="pt-0.5">
                {otherActive[qIdx] ? (
                  <div className="flex items-center gap-2 rounded-xl border border-white/[0.12] bg-[#070A12] px-2.5 py-1.5">
                    <MessageSquare className="h-3.5 w-3.5 shrink-0 text-[#7DD3FC]" />
                    <input
                      type="text"
                      value={customInputs[qIdx] ?? ''}
                      onChange={(e) =>
                        setCustomInputs((prev) => ({ ...prev, [qIdx]: e.target.value }))
                      }
                      placeholder="Type custom answer…"
                      aria-label={`Custom answer for question ${qIdx + 1}`}
                      autoFocus
                      className="min-w-0 flex-1 bg-transparent text-xs text-white placeholder-[#687387] focus:outline-none"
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
                    className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1 text-[11px] text-[#8B95AA] transition-colors hover:bg-white/[0.05] hover:text-white cursor-pointer"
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

      <div className="flex items-center justify-end border-t border-white/[0.06] pt-2.5">
        <button
          type="submit"
          disabled={disabled || !hasAnyAnswer}
          data-testid="decision-submit-btn"
          className="inline-flex items-center gap-1.5 rounded-xl bg-[#38BDF8] px-3 py-1.5 text-xs font-semibold text-[#090B0F] transition-all hover:bg-[#7DD3FC] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
        >
          <SendHorizontal className="h-3.5 w-3.5" />
          <span>Submit Answer</span>
        </button>
      </div>
    </form>
  );
}
