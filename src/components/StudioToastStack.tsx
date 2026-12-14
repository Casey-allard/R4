import { AlertTriangle, CheckCircle2, Info, X, XCircle } from 'lucide-react';

export type StudioToastTone = 'info' | 'success' | 'warning' | 'error';

export interface StudioToastItem {
  readonly id: string;
  readonly message: string;
  readonly detail?: string;
  readonly tone: StudioToastTone;
}

interface StudioToastStackProps {
  toasts: readonly StudioToastItem[];
  onDismiss: (id: string) => void;
}

export function StudioToastStack({ toasts, onDismiss }: StudioToastStackProps) {
  if (toasts.length === 0) return null;

  return (
    <div
      aria-live="polite"
      aria-label="Studio notifications"
      className="pointer-events-none fixed right-4 bottom-4 z-[60] flex max-w-sm flex-col gap-2"
    >
      {toasts.map((toast) => {
        const Icon =
          toast.tone === 'success'
            ? CheckCircle2
            : toast.tone === 'warning'
              ? AlertTriangle
              : toast.tone === 'error'
                ? XCircle
                : Info;
        const iconColor =
          toast.tone === 'success'
            ? 'text-[#34D399]'
            : toast.tone === 'warning'
              ? 'text-[#FBBF24]'
              : toast.tone === 'error'
                ? 'text-[#F87171]'
                : 'text-[#38BDF8]';

        return (
          <div
            key={toast.id}
            role="status"
            className="studio-popover-in pointer-events-auto flex items-start gap-2.5 rounded-2xl border border-white/[0.09] bg-[#0B0E15]/88 px-3.5 py-2.5 text-xs text-[#E6ECF8] shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_16px_48px_rgba(0,0,0,0.62)] backdrop-blur-2xl"
          >
            <Icon className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${iconColor}`} />
            <div className="min-w-0 flex-1">
              <div className="font-medium leading-snug text-white">{toast.message}</div>
              {toast.detail && (
                <div className="mt-0.5 truncate font-mono text-[10.5px] text-[#8E98AE]">
                  {toast.detail}
                </div>
              )}
            </div>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
              aria-label="Dismiss notification"
              className="rounded-md p-0.5 text-[#758096] transition-colors hover:bg-white/[0.08] hover:text-white"
            >
              <X className="h-3 w-3" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
