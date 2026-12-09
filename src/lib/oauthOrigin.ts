/**
 * Strict same-origin validation for OAuth popup `postMessage` events.
 */
export function isTrustedOAuthOrigin(origin: string): boolean {
  return origin === window.location.origin;
}
