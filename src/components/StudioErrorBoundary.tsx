import React from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface StudioErrorBoundaryProps {
  paneName: string;
  children: React.ReactNode;
  compact?: boolean;
}

interface StudioErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class StudioErrorBoundary extends React.Component<
  StudioErrorBoundaryProps,
  StudioErrorBoundaryState
> {
  constructor(props: StudioErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: '' };
  }

  static getDerivedStateFromError(error: Error): StudioErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || 'Unexpected rendering error.',
    };
  }

  componentDidCatch(error: Error) {
    console.error(`[UOR-R4 Studio] ${this.props.paneName} boundary caught error:`, error);
  }

  private handleReset = () => {
    this.setState({ hasError: false, errorMessage: '' });
  };

  render() {
    if (!this.state.hasError) {
      return this.props.children;
    }

    if (this.props.compact) {
      return (
        <div className="flex h-full min-h-[120px] w-full flex-col items-center justify-center gap-2.5 bg-[var(--studio-bg-stage)] p-4 text-center">
          <AlertTriangle className="h-4 w-4 text-[var(--studio-warning)]" />
          <div className="text-xs font-medium text-[var(--studio-text-primary)]">
            {this.props.paneName} paused
          </div>
          <p className="max-w-xs truncate font-mono text-[10.5px] text-[var(--studio-text-muted)]">
            {this.state.errorMessage}
          </p>
          <button
            type="button"
            onClick={this.handleReset}
            className="flex items-center gap-1.5 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-bg-card)] px-2.5 py-1 text-[11px] font-medium text-[var(--studio-text-primary)] transition-all hover:border-[var(--studio-border-strong)] hover:bg-[var(--studio-bg-hover)] active:scale-[0.98] cursor-pointer"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reload pane</span>
          </button>
        </div>
      );
    }

    return (
      <div className="flex h-full min-h-[240px] w-full flex-1 items-center justify-center bg-[var(--studio-bg-stage)] p-6">
        <div className="studio-modal-in studio-glass-modal w-full max-w-md rounded-2xl border border-[var(--studio-border)] p-6 text-center">
          <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--studio-warning-border)] bg-[var(--studio-warning-soft)] text-[var(--studio-warning)]">
            <AlertTriangle className="h-5 w-5" />
          </div>
          <h2 className="text-sm font-semibold tracking-tight text-[var(--studio-text-primary)]">
            {this.props.paneName} encountered an error
          </h2>
          <p className="mt-1.5 break-words font-mono text-[11.5px] leading-relaxed text-[var(--studio-text-muted)]">
            {this.state.errorMessage}
          </p>
          <div className="mt-4 flex justify-center">
            <button
              type="button"
              onClick={this.handleReset}
              className="flex items-center gap-1.5 rounded-lg bg-[var(--studio-cta-bg)] px-3.5 py-1.5 text-xs font-medium text-[var(--studio-cta-fg)] transition-all hover:opacity-90 active:scale-[0.98] cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>Recover {this.props.paneName}</span>
            </button>
          </div>
        </div>
      </div>
    );
  }
}
