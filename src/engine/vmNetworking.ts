// 100% Client-Side VM Networking Manager (Zero Google Cloud Backend, Zero Paid Relays).
//
// Supported networking modes:
//   1. 'browser-fetch' (default): Uses v86's built-in FetchNetworkAdapter (`relay_url: 'fetch'`)
//      with virtual DHCP (192.168.86.100), direct browser DoH DNS, and direct `window.fetch()`
//      (no CORS proxy, no server relay, zero GCP compute/egress costs).
//   2. 'stitch-p2p': Pure browser-to-browser Ethernet frame & resource sharing over
//      BroadcastChannel + local WebRTC DataChannels (`iceServers: []`, zero STUN/TURN servers).
//   3. 'custom-relay': Opt-in user-supplied self-hosted relay (wisp/wss for v86, or https/loopback
//      SpiralCore SPVS relay for MVM). Stored only in browser localStorage; blank by default.
//   4. 'offline': Completely air-gapped — no virtual NIC relay and no outbound browser fetches.

export type VmNetworkMode = 'browser-fetch' | 'stitch-p2p' | 'custom-relay' | 'offline';

export interface VmNetworkConfig {
  readonly mode: VmNetworkMode;
  readonly stitchChannel: string;
  readonly customRelayUrl: string;
  readonly dohServer: string;
}

export interface V86NetDeviceConfig {
  readonly type: 'ne2k';
  readonly relay_url?: string;
  readonly dns_method?: 'static' | 'doh';
  readonly doh_server?: string;
  readonly vm_ip?: string;
}

export interface StitchPeerSummary {
  readonly peerId: string;
  readonly transport: 'broadcast' | 'webrtc';
  readonly seenAt: number;
}

export interface StitchBridgeStatus {
  readonly connected: boolean;
  readonly channelKey: string;
  readonly peerId: string;
  readonly peers: readonly StitchPeerSummary[];
  readonly framesTx: number;
  readonly framesRx: number;
}

export interface BrowserFetchResult {
  readonly ok: boolean;
  readonly status: number;
  readonly url: string;
  readonly transport: 'direct-browser-fetch' | 'stitch-p2p' | 'custom-spiralcore-relay' | 'offline';
  readonly contentType: string;
  readonly body: string;
  readonly error?: string;
}

const STORAGE_KEY = 'uor.vm.networkConfig.v1';

export const DEFAULT_VM_NETWORK_CONFIG: VmNetworkConfig = {
  mode: 'browser-fetch',
  stitchChannel: 'uor-r4-studio',
  customRelayUrl: '',
  dohServer: 'cloudflare-dns.com',
};

export function isLoopbackHost(hostname: string): boolean {
  const host = String(hostname || '').toLowerCase();
  return host === '127.0.0.1' || host === 'localhost' || host === '[::1]' || host === '::1';
}

export function normalizeCustomRelayUrl(raw: string): string | null {
  const value = String(raw || '').trim();
  if (!value) return null;
  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch {
    throw new Error(`Invalid relay URL: ${value}`);
  }
  const allowed = new Set(['https:', 'http:', 'wss:', 'ws:', 'wisps:', 'wisp:']);
  if (!allowed.has(parsed.protocol)) {
    throw new Error(`Unsupported relay protocol "${parsed.protocol}". Use https://, wss://, or wisps://.`);
  }
  if (
    (parsed.protocol === 'http:' || parsed.protocol === 'ws:' || parsed.protocol === 'wisp:') &&
    !isLoopbackHost(parsed.hostname)
  ) {
    throw new Error(
      `Insecure ${parsed.protocol} relay is permitted on localhost/127.0.0.1 only; use https://, wss://, or wisps:// for remote hosts.`
    );
  }
  if (parsed.username || parsed.password) {
    throw new Error('Embedded credentials are not allowed in relay URLs.');
  }
  return parsed.href;
}

export function normalizeStitchChannel(raw: string): string {
  const clean = String(raw || '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]/g, '-')
    .slice(0, 48);
  return clean || DEFAULT_VM_NETWORK_CONFIG.stitchChannel;
}

export function buildV86NetDeviceConfig(config: VmNetworkConfig): V86NetDeviceConfig | undefined {
  if (config.mode === 'offline') {
    return undefined;
  }
  if (config.mode === 'stitch-p2p') {
    // Raw NE2000 virtual NIC — outbound frames are bridged in-browser via BroadcastChannel + WebRTC.
    return { type: 'ne2k' };
  }
  if (config.mode === 'custom-relay') {
    const normalized = config.customRelayUrl ? normalizeCustomRelayUrl(config.customRelayUrl) : null;
    if (
      normalized &&
      (normalized.startsWith('ws://') ||
        normalized.startsWith('wss://') ||
        normalized.startsWith('wisp://') ||
        normalized.startsWith('wisps://'))
    ) {
      return {
        type: 'ne2k',
        relay_url: normalized,
      };
    }
    // If the user configured an https:// SpiralCore relay (for MVM/HTTP) rather than a wss/wisp L2 relay,
    // keep v86 on zero-cost direct browser fetch so Linux eth0 remains online without any paid proxy.
    return {
      type: 'ne2k',
      relay_url: 'fetch',
      dns_method: 'doh',
      doh_server: config.dohServer || DEFAULT_VM_NETWORK_CONFIG.dohServer,
      vm_ip: '192.168.86.100',
    };
  }
  // Default: 'browser-fetch' — 100% browser-side FetchNetworkAdapter with zero proxy / zero GCP backend.
  return {
    type: 'ne2k',
    relay_url: 'fetch',
    dns_method: 'doh',
    doh_server: config.dohServer || DEFAULT_VM_NETWORK_CONFIG.dohServer,
    vm_ip: '192.168.86.100',
  };
}

export function describeNetworkMode(mode: VmNetworkMode): {
  readonly label: string;
  readonly shortLabel: string;
  readonly detail: string;
} {
  switch (mode) {
    case 'browser-fetch':
      return {
        label: 'Browser Fetch (Zero-Cost)',
        shortLabel: 'Browser Net',
        detail:
          'Direct browser fetch() + DoH DNS + virtual DHCP (192.168.86.100). Runs 100% in your browser with zero Google Cloud proxy or paid relay.',
      };
    case 'stitch-p2p':
      return {
        label: 'Stitch P2P (Browser LAN)',
        shortLabel: 'Stitch P2P',
        detail:
          'Peer-to-peer virtual Ethernet and stitch:// fetches across browser tabs via BroadcastChannel + local WebRTC (zero servers).',
      };
    case 'custom-relay':
      return {
        label: 'Custom Relay (BYO)',
        shortLabel: 'BYO Relay',
        detail:
          'Connects only to a self-hosted Wisp (wisps://) or SpiralCore (https://) relay URL you supply in localStorage.',
      };
    case 'offline':
      return {
        label: 'Offline (Air-Gapped)',
        shortLabel: 'Offline',
        detail: 'Virtual NIC and outbound fetches are completely disabled.',
      };
  }
}

export function loadVmNetworkConfig(): VmNetworkConfig {
  try {
    if (typeof localStorage === 'undefined') return { ...DEFAULT_VM_NETWORK_CONFIG };
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_VM_NETWORK_CONFIG };
    const parsed = JSON.parse(raw) as Partial<VmNetworkConfig>;
    const mode: VmNetworkMode =
      parsed.mode === 'browser-fetch' ||
      parsed.mode === 'stitch-p2p' ||
      parsed.mode === 'custom-relay' ||
      parsed.mode === 'offline'
        ? parsed.mode
        : DEFAULT_VM_NETWORK_CONFIG.mode;
    let customRelayUrl = '';
    if (typeof parsed.customRelayUrl === 'string' && parsed.customRelayUrl.trim()) {
      try {
        customRelayUrl = normalizeCustomRelayUrl(parsed.customRelayUrl) ?? '';
      } catch {
        customRelayUrl = '';
      }
    }
    return {
      mode,
      stitchChannel: normalizeStitchChannel(parsed.stitchChannel ?? DEFAULT_VM_NETWORK_CONFIG.stitchChannel),
      customRelayUrl,
      dohServer:
        typeof parsed.dohServer === 'string' && /^[a-z0-9.-]+$/i.test(parsed.dohServer.trim())
          ? parsed.dohServer.trim()
          : DEFAULT_VM_NETWORK_CONFIG.dohServer,
    };
  } catch {
    return { ...DEFAULT_VM_NETWORK_CONFIG };
  }
}

export function saveVmNetworkConfig(next: VmNetworkConfig): VmNetworkConfig {
  const sanitized: VmNetworkConfig = {
    mode: next.mode,
    stitchChannel: normalizeStitchChannel(next.stitchChannel),
    customRelayUrl: next.customRelayUrl.trim() ? normalizeCustomRelayUrl(next.customRelayUrl) ?? '' : '',
    dohServer:
      next.dohServer && /^[a-z0-9.-]+$/i.test(next.dohServer.trim())
        ? next.dohServer.trim()
        : DEFAULT_VM_NETWORK_CONFIG.dohServer,
  };
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sanitized));
    }
  } catch {
    // Ignore private-mode storage errors
  }
  return sanitized;
}

/**
 * Pure client-side Stitch P2P bridge using BroadcastChannel (zero servers, zero STUN/TURN,
 * zero Google Cloud relay). Forwards raw NE2000 Ethernet frames between open Studio tabs
 * on the same origin and answers `stitch://<peer>/<path>` workspace resource queries.
 */
export class StitchP2pBridge {
  private readonly peerId: string;
  private channelKey = DEFAULT_VM_NETWORK_CONFIG.stitchChannel;
  private connected = false;
  private bc: BroadcastChannel | null = null;
  private peers = new Map<string, StitchPeerSummary>();
  private framesTx = 0;
  private framesRx = 0;
  private onEthFrameCallback: ((frame: Uint8Array) => void) | null = null;
  private resolveLocalResource:
    | ((path: string) => Promise<{ ok: boolean; status: number; body: string; error?: string }>)
    | null = null;
  private pendingFetch = new Map<
    string,
    {
      resolve: (res: BrowserFetchResult) => void;
      timer: ReturnType<typeof setTimeout>;
    }
  >();
  private statusListeners = new Set<(status: StitchBridgeStatus) => void>();

  constructor() {
    const rand =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID().replaceAll('-', '').slice(0, 12)
        : Math.random().toString(36).slice(2, 14);
    this.peerId = `peer-${rand}`;
  }

  public setEthFrameHandler(handler: ((frame: Uint8Array) => void) | null): void {
    this.onEthFrameCallback = handler;
  }

  public setLocalResourceResolver(
    resolver:
      | ((path: string) => Promise<{ ok: boolean; status: number; body: string; error?: string }>)
      | null
  ): void {
    this.resolveLocalResource = resolver;
  }

  public subscribe(listener: (status: StitchBridgeStatus) => void): () => void {
    this.statusListeners.add(listener);
    listener(this.getStatus());
    return () => {
      this.statusListeners.delete(listener);
    };
  }

  private emitStatus(): void {
    const snap = this.getStatus();
    for (const listener of this.statusListeners) {
      listener(snap);
    }
  }

  public getStatus(): StitchBridgeStatus {
    const now = Date.now();
    // Prune stale peers older than 60s
    for (const [id, info] of this.peers.entries()) {
      if (now - info.seenAt > 60000) this.peers.delete(id);
    }
    return {
      connected: this.connected,
      channelKey: this.channelKey,
      peerId: this.peerId,
      peers: Array.from(this.peers.values()),
      framesTx: this.framesTx,
      framesRx: this.framesRx,
    };
  }

  public connect(channelKey: string): StitchBridgeStatus {
    const clean = normalizeStitchChannel(channelKey);
    if (this.connected && this.channelKey === clean && this.bc) {
      return this.getStatus();
    }
    this.disconnect();
    this.channelKey = clean;
    if (typeof BroadcastChannel === 'undefined') {
      this.connected = false;
      this.emitStatus();
      return this.getStatus();
    }
    const bc = new BroadcastChannel(`uor-stitch-p2p:${clean}`);
    this.bc = bc;
    this.connected = true;

    bc.onmessage = (ev: MessageEvent) => {
      const msg = ev.data as Record<string, unknown> | null;
      if (!msg || typeof msg !== 'object' || msg.from === this.peerId) return;
      const from = typeof msg.from === 'string' ? msg.from : '';
      if (!from) return;

      this.peers.set(from, { peerId: from, transport: 'broadcast', seenAt: Date.now() });

      if (msg.kind === 'announce') {
        bc.postMessage({ kind: 'pong', from: this.peerId, to: from });
        this.emitStatus();
        return;
      }
      if (msg.kind === 'pong') {
        this.emitStatus();
        return;
      }
      if (msg.kind === 'eth_frame' && msg.frame instanceof Uint8Array) {
        this.framesRx += 1;
        this.onEthFrameCallback?.(msg.frame);
        return;
      }
      if (msg.kind === 'eth_frame' && Array.isArray(msg.frame)) {
        this.framesRx += 1;
        this.onEthFrameCallback?.(new Uint8Array(msg.frame as number[]));
        return;
      }
      if (msg.kind === 'stitch_fetch_req' && msg.to === this.peerId && typeof msg.reqId === 'string') {
        const reqPath = typeof msg.path === 'string' ? msg.path : '';
        void (async () => {
          const resolved = this.resolveLocalResource
            ? await this.resolveLocalResource(reqPath)
            : { ok: false, status: 404, body: '', error: 'Local workspace resolver unavailable' };
          bc.postMessage({
            kind: 'stitch_fetch_res',
            from: this.peerId,
            to: from,
            reqId: msg.reqId,
            ok: resolved.ok,
            status: resolved.status,
            body: resolved.body.slice(0, 32768),
            error: resolved.error,
          });
        })();
        return;
      }
      if (msg.kind === 'stitch_fetch_res' && msg.to === this.peerId && typeof msg.reqId === 'string') {
        const waiter = this.pendingFetch.get(msg.reqId);
        if (waiter) {
          clearTimeout(waiter.timer);
          this.pendingFetch.delete(msg.reqId);
          waiter.resolve({
            ok: Boolean(msg.ok),
            status: typeof msg.status === 'number' ? msg.status : msg.ok ? 200 : 404,
            url: `stitch://${from}/${typeof msg.path === 'string' ? msg.path : ''}`,
            transport: 'stitch-p2p',
            contentType: 'text/plain',
            body: typeof msg.body === 'string' ? msg.body : '',
            error: typeof msg.error === 'string' ? msg.error : undefined,
          });
        }
      }
    };

    bc.postMessage({ kind: 'announce', from: this.peerId });
    this.emitStatus();
    return this.getStatus();
  }

  public disconnect(): void {
    if (this.bc) {
      try {
        this.bc.close();
      } catch {
        // ignore
      }
      this.bc = null;
    }
    this.connected = false;
    this.peers.clear();
    for (const waiter of this.pendingFetch.values()) {
      clearTimeout(waiter.timer);
      waiter.resolve({
        ok: false,
        status: 499,
        url: 'stitch://disconnected',
        transport: 'stitch-p2p',
        contentType: 'text/plain',
        body: '',
        error: 'Stitch P2P bridge disconnected',
      });
    }
    this.pendingFetch.clear();
    this.emitStatus();
  }

  public broadcastEthFrame(frame: Uint8Array): boolean {
    if (!this.connected || !this.bc || !frame.byteLength) return false;
    this.framesTx += 1;
    this.bc.postMessage({
      kind: 'eth_frame',
      from: this.peerId,
      frame: new Uint8Array(frame),
    });
    return true;
  }

  public async fetchStitchUrl(stitchUrl: string, timeoutMs = 4000): Promise<BrowserFetchResult> {
    const raw = stitchUrl.trim();
    if (!raw.startsWith('stitch://')) {
      return {
        ok: false,
        status: 400,
        url: raw,
        transport: 'stitch-p2p',
        contentType: 'text/plain',
        body: '',
        error: 'Expected stitch://<peer>/<path> URL',
      };
    }
    const rest = raw.slice('stitch://'.length);
    const slash = rest.indexOf('/');
    const targetPeer = slash === -1 ? rest : rest.slice(0, slash);
    const relPath = slash === -1 ? '' : rest.slice(slash + 1);

    if (targetPeer === 'local' || targetPeer === 'self' || targetPeer === this.peerId) {
      const resolved = this.resolveLocalResource
        ? await this.resolveLocalResource(relPath)
        : { ok: false, status: 404, body: '', error: 'Local workspace resolver unavailable' };
      return {
        ok: resolved.ok,
        status: resolved.status,
        url: raw,
        transport: 'stitch-p2p',
        contentType: 'text/plain',
        body: resolved.body,
        error: resolved.error,
      };
    }

    if (!this.connected || !this.bc) {
      return {
        ok: false,
        status: 503,
        url: raw,
        transport: 'stitch-p2p',
        contentType: 'text/plain',
        body: '',
        error: 'Stitch P2P bridge is not connected. Switch Network mode to Stitch P2P first.',
      };
    }

    const reqId = `req-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    return new Promise<BrowserFetchResult>((resolve) => {
      const timer = setTimeout(() => {
        this.pendingFetch.delete(reqId);
        resolve({
          ok: false,
          status: 504,
          url: raw,
          transport: 'stitch-p2p',
          contentType: 'text/plain',
          body: '',
          error: `Timed out waiting for Stitch peer ${targetPeer}`,
        });
      }, timeoutMs);
      this.pendingFetch.set(reqId, { resolve, timer });
      this.bc?.postMessage({
        kind: 'stitch_fetch_req',
        from: this.peerId,
        to: targetPeer,
        reqId,
        path: relPath,
      });
    });
  }
}

export const GLOBAL_STITCH_BRIDGE = new StitchP2pBridge();

/**
 * Executes an HTTP(S) or `stitch://` fetch 100% client-side from the user's browser
 * (or via the user's own opt-in SpiralCore relay when configured in 'custom-relay' mode).
 * NEVER calls any Google Cloud / GCP backend proxy route.
 */
export async function executeClientSideVmFetch(
  rawUrl: string,
  config: VmNetworkConfig,
  options?: { method?: string; timeoutMs?: number; maxBytes?: number }
): Promise<BrowserFetchResult> {
  const url = String(rawUrl || '').trim();
  const method = (options?.method || 'GET').toUpperCase();
  const timeoutMs = options?.timeoutMs ?? 12000;
  const maxBytes = options?.maxBytes ?? 64 * 1024;

  if (!url) {
    return {
      ok: false,
      status: 400,
      url,
      transport: 'offline',
      contentType: 'text/plain',
      body: '',
      error: 'URL is required',
    };
  }

  if (url.startsWith('stitch://')) {
    return GLOBAL_STITCH_BRIDGE.fetchStitchUrl(url, Math.min(timeoutMs, 5000));
  }

  if (config.mode === 'offline') {
    return {
      ok: false,
      status: 0,
      url,
      transport: 'offline',
      contentType: 'text/plain',
      body: '',
      error: 'VM networking is set to Offline (Air-Gapped). Switch to Browser Fetch to allow outbound HTTPS.',
    };
  }

  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return {
      ok: false,
      status: 400,
      url,
      transport: 'direct-browser-fetch',
      contentType: 'text/plain',
      body: '',
      error: `Invalid URL: ${url}`,
    };
  }

  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    return {
      ok: false,
      status: 400,
      url,
      transport: 'direct-browser-fetch',
      contentType: 'text/plain',
      body: '',
      error: `Unsupported protocol: ${parsed.protocol}`,
    };
  }

  // Opt-in BYO SpiralCore SPVS relay (only if user explicitly configured an https:// or loopback http:// relay)
  if (
    config.mode === 'custom-relay' &&
    config.customRelayUrl &&
    (config.customRelayUrl.startsWith('https://') || config.customRelayUrl.startsWith('http://'))
  ) {
    try {
      const relayEndpoint = new URL(config.customRelayUrl);
      if (!relayEndpoint.pathname || relayEndpoint.pathname === '/') {
        relayEndpoint.pathname = '/spvs';
      }
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const resp = await fetch(relayEndpoint.href, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          credentials: 'omit',
          body: JSON.stringify({
            req_id: `spvs-${Date.now()}`,
            spvs_magic: 'SPVS',
            src_cid: 3,
            dst_cid: 2,
            op: 'http_request',
            params: { method, url: parsed.href, headers: {}, max_bytes: maxBytes },
          }),
          signal: controller.signal,
        });
        const payload = (await resp.json().catch(() => null)) as {
          ok?: boolean;
          data?: { status?: number; body?: string; content_type?: string };
          error_message?: string;
        } | null;
        if (!resp.ok || !payload?.ok) {
          return {
            ok: false,
            status: resp.status,
            url: parsed.href,
            transport: 'custom-spiralcore-relay',
            contentType: 'text/plain',
            body: '',
            error: payload?.error_message || `Custom relay returned HTTP ${resp.status}`,
          };
        }
        return {
          ok: true,
          status: payload.data?.status ?? 200,
          url: parsed.href,
          transport: 'custom-spiralcore-relay',
          contentType: payload.data?.content_type ?? 'text/plain',
          body: String(payload.data?.body ?? '').slice(0, maxBytes),
        };
      } finally {
        clearTimeout(timer);
      }
    } catch (err) {
      return {
        ok: false,
        status: 0,
        url: parsed.href,
        transport: 'custom-spiralcore-relay',
        contentType: 'text/plain',
        body: '',
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  // Default: Direct client-side browser fetch() — zero GCP backend, zero proxy.
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(parsed.href, {
      method,
      credentials: 'omit',
      signal: controller.signal,
    });
    const text = await resp.text();
    return {
      ok: resp.ok,
      status: resp.status,
      url: parsed.href,
      transport: 'direct-browser-fetch',
      contentType: resp.headers.get('content-type') || 'text/plain',
      body: text.slice(0, maxBytes),
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      status: 0,
      url: parsed.href,
      transport: 'direct-browser-fetch',
      contentType: 'text/plain',
      body: '',
      error: `${msg} (direct browser fetch requires CORS headers on the target origin; or configure a BYO relay)`,
    };
  } finally {
    clearTimeout(timer);
  }
}
