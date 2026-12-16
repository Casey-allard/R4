/**
 * Browser-downloadable copy of scripts/studio-api-bridge.mjs (zero dependencies).
 */
export const STUDIO_API_BRIDGE_SOURCE = `#!/usr/bin/env node
/**
 * UOR-R4 Studio Local Loopback OpenAI Bridge (zero dependencies)
 *
 * Exposes a real OpenAI-compatible HTTP server on http://127.0.0.1:11435/v1
 * backed by your open UOR-R4 Studio browser tab over ws://127.0.0.1:11435/bridge.
 *
 * Usage:
 *   node studio-api-bridge.mjs [--port=11435]
 */

import http from 'node:http';
import crypto from 'node:crypto';

const PORT = (() => {
  const arg = process.argv.find((a) => a.startsWith('--port='));
  if (arg) return Number(arg.split('=')[1]) || 11435;
  return Number(process.env.PORT) || 11435;
})();

const HOST = '127.0.0.1';
const WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';

let activeWsSocket = null;
const pendingRequests = new Map();

function encodeWsFrame(opcode, payloadBuf) {
  const len = payloadBuf.length;
  let header;
  if (len < 126) {
    header = Buffer.alloc(2);
    header[0] = 0x80 | opcode;
    header[1] = len;
  } else if (len < 65536) {
    header = Buffer.alloc(4);
    header[0] = 0x80 | opcode;
    header[1] = 126;
    header.writeUInt16BE(len, 2);
  } else {
    header = Buffer.alloc(10);
    header[0] = 0x80 | opcode;
    header[1] = 127;
    header.writeBigUInt64BE(BigInt(len), 2);
  }
  return Buffer.concat([header, payloadBuf]);
}

function sendWsJson(socket, obj) {
  if (!socket || socket.destroyed) return false;
  const payload = Buffer.from(JSON.stringify(obj), 'utf8');
  socket.write(encodeWsFrame(0x1, payload));
  return true;
}

function parseWsFrames(buffer) {
  const frames = [];
  let offset = 0;
  while (offset + 2 <= buffer.length) {
    const b0 = buffer[offset];
    const b1 = buffer[offset + 1];
    const opcode = b0 & 0x0f;
    const masked = (b1 & 0x80) !== 0;
    let payloadLen = b1 & 0x7f;
    let pos = offset + 2;

    if (payloadLen === 126) {
      if (pos + 2 > buffer.length) break;
      payloadLen = buffer.readUInt16BE(pos);
      pos += 2;
    } else if (payloadLen === 127) {
      if (pos + 8 > buffer.length) break;
      const bigLen = buffer.readBigUInt64BE(pos);
      payloadLen = Number(bigLen);
      pos += 8;
    }

    const maskLen = masked ? 4 : 0;
    if (pos + maskLen + payloadLen > buffer.length) break;

    let payload = buffer.subarray(pos + maskLen, pos + maskLen + payloadLen);
    if (masked) {
      const mask = buffer.subarray(pos, pos + 4);
      const unmasked = Buffer.allocUnsafe(payloadLen);
      for (let i = 0; i < payloadLen; i++) {
        unmasked[i] = payload[i] ^ mask[i % 4];
      }
      payload = unmasked;
    }

    frames.push({ fin: (b0 & 0x80) !== 0, opcode, payload });
    offset = pos + maskLen + payloadLen;
  }
  return { frames, remaining: buffer.subarray(offset) };
}

function handleWsMessage(text) {
  let msg;
  try {
    msg = JSON.parse(text);
  } catch {
    return;
  }
  const reqState = pendingRequests.get(msg.id);
  if (!reqState) return;
  const { res } = reqState;
  if (res.writableEnded) {
    pendingRequests.delete(msg.id);
    return;
  }

  if (msg.kind === 'response') {
    pendingRequests.delete(msg.id);
    const status = Number(msg.status) || 200;
    const headers = {
      'Content-Type': 'application/json',
      'Access-Control-Allow-Origin': '*',
      ...(msg.headers || {}),
    };
    res.writeHead(status, headers);
    res.end(typeof msg.body === 'string' ? msg.body : JSON.stringify(msg.body ?? {}));
    return;
  }

  if (msg.kind === 'stream_start') {
    const status = Number(msg.status) || 200;
    res.writeHead(status, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'Access-Control-Allow-Origin': '*',
      ...(msg.headers || {}),
    });
    return;
  }

  if (msg.kind === 'stream_chunk') {
    res.write(String(msg.data ?? ''));
    return;
  }

  if (msg.kind === 'stream_end') {
    pendingRequests.delete(msg.id);
    res.end();
  }
}

const server = http.createServer((req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');

  if (req.method === 'OPTIONS') {
    res.writeHead(204);
    res.end();
    return;
  }

  const reqUrl = new URL(req.url || '/', \`http://\${HOST}:\${PORT}\`);
  const normalizedPath = reqUrl.pathname.replace(/^\\/api(?=\\/v1\\/)/, '');

  if (req.method === 'GET' && (normalizedPath === '/health' || normalizedPath === '/')) {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(
      JSON.stringify({
        ok: true,
        service: 'uor-r4-studio-bridge',
        bridgeConnected: Boolean(activeWsSocket && !activeWsSocket.destroyed),
        port: PORT,
      }),
    );
    return;
  }

  if (!normalizedPath.startsWith('/v1/')) {
    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: { message: \`Unknown route \${reqUrl.pathname}\` } }));
    return;
  }

  if (!activeWsSocket || activeWsSocket.destroyed) {
    res.writeHead(503, { 'Content-Type': 'application/json' });
    res.end(
      JSON.stringify({
        error: {
          message:
            'UOR-R4 Studio browser tab is not connected to ws://127.0.0.1:' +
            PORT +
            '/bridge. Open Settings -> API Harness -> Local Loopback Bridge and click Connect.',
          type: 'service_unavailable',
        },
      }),
    );
    return;
  }

  const chunks = [];
  req.on('data', (chunk) => chunks.push(chunk));
  req.on('end', () => {
    const rawBody = Buffer.concat(chunks).toString('utf8');
    let parsedBody = undefined;
    if (rawBody.trim()) {
      try {
        parsedBody = JSON.parse(rawBody);
      } catch {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'Invalid JSON request body' } }));
        return;
      }
    }

    const reqId = crypto.randomUUID();
    pendingRequests.set(reqId, { res, createdAt: Date.now() });

    const ok = sendWsJson(activeWsSocket, {
      id: reqId,
      kind: 'request',
      method: req.method || 'GET',
      path: normalizedPath,
      body: parsedBody,
    });

    if (!ok) {
      pendingRequests.delete(reqId);
      res.writeHead(502, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'Failed to forward request to browser tab.' } }));
    }
  });
});

server.on('upgrade', (req, socket) => {
  const reqUrl = new URL(req.url || '/', \`http://\${HOST}:\${PORT}\`);
  if (reqUrl.pathname !== '/bridge') {
    socket.destroy();
    return;
  }
  const key = req.headers['sec-websocket-key'];
  if (!key) {
    socket.destroy();
    return;
  }
  const accept = crypto
    .createHash('sha1')
    .update(String(key) + WS_GUID)
    .digest('base64');

  socket.write(
    [
      'HTTP/1.1 101 Switching Protocols',
      'Upgrade: websocket',
      'Connection: Upgrade',
      \`Sec-WebSocket-Accept: \${accept}\`,
      '\\r\\n',
    ].join('\\r\\n'),
  );

  if (activeWsSocket && activeWsSocket !== socket && !activeWsSocket.destroyed) {
    activeWsSocket.destroy();
  }
  activeWsSocket = socket;
  let rxBuffer = Buffer.alloc(0);
  let textFragments = [];

  socket.on('data', (chunk) => {
    rxBuffer = Buffer.concat([rxBuffer, chunk]);
    const { frames, remaining } = parseWsFrames(rxBuffer);
    rxBuffer = remaining;
    for (const f of frames) {
      if (f.opcode === 0x8) {
        socket.write(encodeWsFrame(0x8, Buffer.alloc(0)));
        socket.end();
        return;
      }
      if (f.opcode === 0x9) {
        socket.write(encodeWsFrame(0xa, f.payload));
        continue;
      }
      if (f.opcode === 0x1 || f.opcode === 0x0) {
        textFragments.push(f.payload);
        if (f.fin) {
          const full = Buffer.concat(textFragments).toString('utf8');
          textFragments = [];
          handleWsMessage(full);
        }
      }
    }
  });

  const cleanup = () => {
    if (activeWsSocket === socket) {
      activeWsSocket = null;
    }
    for (const [id, item] of pendingRequests.entries()) {
      if (!item.res.writableEnded) {
        item.res.writeHead(502, { 'Content-Type': 'application/json' });
        item.res.end(JSON.stringify({ error: { message: 'Studio browser tab disconnected.' } }));
      }
      pendingRequests.delete(id);
    }
  };
  socket.on('close', cleanup);
  socket.on('error', cleanup);
});

server.listen(PORT, HOST, () => {
  console.log(\`[uor-r4-bridge] OpenAI HTTP gateway ready at http://\${HOST}:\${PORT}/v1\`);
  console.log(\`[uor-r4-bridge] Waiting for Studio browser tab on ws://\${HOST}:\${PORT}/bridge\`);
});
`;
