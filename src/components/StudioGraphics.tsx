import React from 'react';

interface HopfBrandMarkProps {
  size?: number;
  className?: string;
}

/**
 * Geometric Villarceau / Hopf double-linked torus mark representing S³ → S² × S¹.
 */
export function HopfBrandMark({ size = 18, className = '' }: HopfBrandMarkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <circle
        cx="12"
        cy="12"
        r="9"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeOpacity="0.32"
      />
      <ellipse
        cx="12"
        cy="12"
        rx="8.6"
        ry="4.2"
        transform="rotate(-28 12 12)"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeOpacity="0.88"
      />
      <ellipse
        cx="12"
        cy="12"
        rx="8.6"
        ry="4.2"
        transform="rotate(28 12 12)"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeOpacity="0.48"
      />
      <circle cx="15.8" cy="9.9" r="1.65" fill="var(--studio-accent, #38BDF8)" />
    </svg>
  );
}

interface HopfPulseGlyphProps {
  size?: number;
  className?: string;
}

/**
 * Calm orbiting S¹ fiber indicator used during active thinking and streaming states.
 */
export function HopfPulseGlyph({ size = 14, className = '' }: HopfPulseGlyphProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      aria-hidden="true"
      className={`animate-spin [animation-duration:1.8s] ${className}`}
    >
      <circle
        cx="8"
        cy="8"
        r="5.75"
        stroke="currentColor"
        strokeWidth="1.3"
        strokeOpacity="0.22"
      />
      <path
        d="M8 2.25A5.75 5.75 0 0 1 13.75 8"
        stroke="var(--studio-accent, #38BDF8)"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
      <circle cx="8" cy="2.25" r="1.2" fill="var(--studio-accent, #38BDF8)" />
    </svg>
  );
}

interface MinimalEmptyGlyphProps {
  kind: 'artifacts' | 'editor' | 'tasks' | 'git';
  className?: string;
}

/**
 * Unboxed hairline geometric illustration for empty workspace panes.
 */
export function MinimalEmptyGlyph({ kind, className = '' }: MinimalEmptyGlyphProps) {
  return (
    <svg
      width="34"
      height="34"
      viewBox="0 0 36 36"
      fill="none"
      aria-hidden="true"
      className={`text-[#A1A1AA] ${className}`}
    >
      {kind === 'artifacts' && (
        <>
          <rect
            x="7"
            y="5"
            width="16"
            height="22"
            rx="3"
            stroke="currentColor"
            strokeWidth="1.2"
            strokeOpacity="0.34"
          />
          <rect
            x="13"
            y="9"
            width="16"
            height="22"
            rx="3"
            fill="var(--studio-bg-stage, #0D0D10)"
            stroke="currentColor"
            strokeWidth="1.2"
            strokeOpacity="0.52"
          />
          <path
            d="M17 15h8M17 19h8M17 23h5"
            stroke="currentColor"
            strokeWidth="1.2"
            strokeLinecap="round"
            strokeOpacity="0.45"
          />
        </>
      )}
      {kind === 'editor' && (
        <>
          <rect
            x="5"
            y="7"
            width="26"
            height="22"
            rx="3.5"
            stroke="currentColor"
            strokeWidth="1.2"
            strokeOpacity="0.36"
          />
          <path
            d="M5 13h26M14 19l-3 3 3 3M22 19l3 3-3 3M19 18l-2 8"
            stroke="currentColor"
            strokeWidth="1.2"
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeOpacity="0.48"
          />
        </>
      )}
      {kind === 'tasks' && (
        <>
          <circle
            cx="18"
            cy="18"
            r="12"
            stroke="currentColor"
            strokeWidth="1.2"
            strokeOpacity="0.28"
          />
          <path
            d="M13 18l3.5 3.5L23.5 14"
            stroke="var(--studio-accent, #38BDF8)"
            strokeWidth="1.4"
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeOpacity="0.72"
          />
        </>
      )}
      {kind === 'git' && (
        <>
          <circle cx="12" cy="10" r="2.75" stroke="currentColor" strokeWidth="1.2" strokeOpacity="0.48" />
          <circle cx="12" cy="26" r="2.75" stroke="currentColor" strokeWidth="1.2" strokeOpacity="0.48" />
          <circle cx="24" cy="18" r="2.75" stroke="var(--studio-accent, #38BDF8)" strokeWidth="1.2" strokeOpacity="0.68" />
          <path
            d="M12 12.75v10.5M14.5 11.5c3.5 1 6.5 2 8.2 4.2"
            stroke="currentColor"
            strokeWidth="1.2"
            strokeLinecap="round"
            strokeOpacity="0.38"
          />
        </>
      )}
    </svg>
  );
}
