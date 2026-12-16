import { useEffect } from 'react';
import { Keyboard, X } from 'lucide-react';

interface KeyboardShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

const SHORTCUT_GROUPS: ReadonlyArray<{
  readonly title: string;
  readonly items: ReadonlyArray<{ readonly keys: readonly string[]; readonly label: string }>;
}> = [
  {
    title: 'Navigation & Command',
    items: [
      { keys: ['⌘', 'K'], label: 'Open Command Palette' },
      { keys: ['⌘', 'P'], label: 'Quick Open Workspace File' },
      { keys: ['⌘', '⇧', 'F'], label: 'Search Across All Workspace Files' },
      { keys: ['⌘', ','], label: 'Open Studio Settings' },
      { keys: ['⌘', '\\'], label: 'Toggle Dual-Pane Split (Agent + Editor)' },
      { keys: ['⌘', '⇧', 'Z'], label: 'Toggle Zen / Focus Mode' },
      { keys: ['Ctrl', '`'], label: 'Toggle Integrated Linux Terminal' },
      { keys: ['⌘', '⇧', '/'], label: 'Show Keyboard Shortcuts' },
    ],
  },
  {
    title: 'Agent Composer',
    items: [
      { keys: ['Enter'], label: 'Send Prompt (or Queue Follow-up While Streaming)' },
      { keys: ['⇧', 'Enter'], label: 'Insert Newline' },
      { keys: ['↑', '↓'], label: 'Cycle Previous Prompt History' },
      { keys: ['/'], label: 'Run Built-in Command or Project Workflow' },
      { keys: ['@'], label: 'Attach Workspace File Context' },
      { keys: ['Esc'], label: 'Dismiss Open Popovers or Menus' },
    ],
  },
  {
    title: 'Code Editor & Layout',
    items: [
      { keys: ['⌘', 'I'], label: 'Inline Edit / Ask Agent About Selection' },
      { keys: ['⌘', 'F'], label: 'Find in Active File' },
      { keys: ['⌘', 'H'], label: 'Find & Replace in Active File' },
      { keys: ['⌃', 'G'], label: 'Go to Line Number' },
      { keys: ['⌘', '⇧', 'O'], label: 'Jump to Symbol in File Outline' },
      { keys: ['⌘', '/'], label: 'Toggle Line Comment (in Editor)' },
      { keys: ['⌥', '↑ / ↓'], label: 'Move Active Line or Selection Up / Down' },
      { keys: ['⇧', '⌥', '↓'], label: 'Duplicate Active Line or Selection' },
      { keys: ['Tab'], label: 'Indent Selection or Insert 2 Spaces' },
      { keys: ['⇧', 'Tab'], label: 'Outdent Selected Lines' },
      { keys: ['⌘', 'S'], label: 'Confirm Workspace Sync Snapshot' },
      { keys: ['Drag Edge'], label: 'Resize Left Rail, Explorer, or 4D Hopf Panel' },
      { keys: ['Dbl-Click Edge'], label: 'Reset Split Pane to Default Width' },
    ],
  },
];

export function KeyboardShortcutsModal({ open, onClose }: KeyboardShortcutsModalProps) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Keyboard Shortcuts"
      className="studio-fade-in fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-md"
      onClick={onClose}
    >
      <div
        className="studio-modal-in w-full max-w-xl overflow-hidden rounded-2xl border border-white/[0.09] bg-[#0B0E15]/90 shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_28px_84px_rgba(0,0,0,0.7)] backdrop-blur-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-white/[0.06] px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Keyboard className="h-4 w-4 text-[#38BDF8]" />
            <h2 className="text-xs font-semibold tracking-tight text-white">Keyboard Shortcuts</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close keyboard shortcuts"
            className="rounded-lg p-1 text-[#7E8799] transition-colors hover:bg-white/[0.07] hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="max-h-[72vh] space-y-5 overflow-y-auto p-5">
          {SHORTCUT_GROUPS.map((group) => (
            <section key={group.title} className="space-y-2">
              <h3 className="text-[11px] font-medium text-[#7C869B]">{group.title}</h3>
              <div className="divide-y divide-white/[0.05] rounded-xl border border-white/[0.06] bg-white/[0.02]">
                {group.items.map((item) => (
                  <div
                    key={item.label}
                    className="flex items-center justify-between gap-3 px-3.5 py-2 text-xs"
                  >
                    <span className="text-[#D4DCEB]">{item.label}</span>
                    <div className="flex shrink-0 items-center gap-1">
                      {item.keys.map((k) => (
                        <kbd
                          key={k}
                          className="rounded-md border border-white/[0.09] bg-white/[0.05] px-1.5 py-0.5 font-mono text-[10.5px] text-[#C5D0E6] shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                        >
                          {k}
                        </kbd>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          ))}
        </div>
      </div>
    </div>
  );
}
