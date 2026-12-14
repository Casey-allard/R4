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
        <div className="flex h-full min-h-[120px] w-full flex-col items-center justify-center gap-2.5 bg-[#090B0F]/80 p-4 text-center backdrop-blur-xl">
          <AlertTriangle className="h-4 w-4 text-[#FBBF24]" />
          <div className="text-xs font-medium text-white">{this.props.paneName} paused</div>
          <p className="max-w-xs truncate font-mono text-[10.5px] text-[#8E98AE]">
            {this.state.errorMessage}
          </p>
          <button
            type="button"
            onClick={this.handleReset}
            className="flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-white/[0.06] px-2.5 py-1 text-[11px] font-medium text-white transition-all hover:border-white/[0.18] hover:bg-white/[0.1] active:scale-[0.98]"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reload pane</span>
          </button>
        </div>
      );
    }

    return (
      <div className="flex h-full min-h-[240px] w-full flex-1 items-center justify-center bg-[#090B0F] p-6">
        <div className="studio-modal-in w-full max-w-md rounded-2xl border border-white/[0.09] bg-[#0B0E15]/88 p-6 text-center shadow-[inset_0_1px_0_rgba(255,255,255,0.07),0_24px_64px_rgba(0,0,0,0.6)] backdrop-blur-2xl">
          <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-xl border border-[#FBBF24]/25 bg-[#FBBF24]/10 text-[#FBBF24]">
            <AlertTriangle className="h-5 w-5" />
          </div>
          <h2 className="text-sm font-semibold tracking-tight text-white">
            {this.props.paneName} encountered an error
          </h2>
          <p className="mt-1.5 break-words font-mono text-[11.5px] leading-relaxed text-[#8E98AE]">
            {this.state.errorMessage}
          </p>
          <div className="mt-4 flex justify-center">
            <button
              type="button"
              onClick={this.handleReset}
              className="flex items-center gap-1.5 rounded-lg bg-[#EDF2FC] px-3.5 py-1.5 text-xs font-medium text-[#090B0F] transition-all hover:bg-white active:scale-[0.98]"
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
