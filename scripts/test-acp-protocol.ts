import assert from "node:assert/strict";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import {
  ACP_AUTH_SENTINEL,
  AcpRpcConnection,
  AcpRpcError,
  buildAgyChildEnv,
  buildCatalogFromAcpModels,
  convertPiMcpServersToAcp,
  discoverAcpModels,
  formatAcpModelsList,
  formatAgyUsageOutput,
  isAcpApiKey,
  isValidAcpMode,
  parseAgyModelsOutput,
  resolveAntigravityTransport,
} from "../src/acp/index.js";

// 1. JSON-RPC 2.0 NDJSON framing: split chunks, notifications, server requests, errors, timeouts, abort
{
  const serverToClient = new PassThrough();
  const clientToServer = new PassThrough();
  const malformed: string[] = [];
  const rpc = new AcpRpcConnection(serverToClient, clientToServer, {
    onMalformedLine: (line) => malformed.push(line),
  });

  const written: Array<Record<string, unknown>> = [];
  let outBuf = "";
  clientToServer.on("data", (chunk: Buffer | string) => {
    outBuf += chunk.toString();
    const lines = outBuf.split("\n");
    outBuf = lines.pop() ?? "";
    for (const line of lines) {
      if (line.trim()) written.push(JSON.parse(line) as Record<string, unknown>);
    }
  });

  // Outgoing request answered across split chunks
  const initPromise = rpc.request<{ protocolVersion: number }>("initialize", { protocolVersion: 1 });
  await new Promise((r) => setImmediate(r));
  assert.equal(written.length, 1);
  assert.equal(written[0].method, "initialize");
  const reqId = written[0].id as number;

  serverToClient.write(`not-json-noise\n{"jsonrpc":"2.0","id":${reqId},"res`);
  serverToClient.write(`ult":{"protocolVersion":1}}\n`);
  const initRes = await initPromise;
  assert.equal(initRes.protocolVersion, 1);
  assert.deepEqual(malformed, ["not-json-noise"]);

  // RPC error response
  const errPromise = rpc.request("session/bad");
  await new Promise((r) => setImmediate(r));
  const errId = written[written.length - 1].id as number;
  serverToClient.write(
    JSON.stringify({ jsonrpc: "2.0", id: errId, error: { code: -32602, message: "Bad params" } }) +
      "\n",
  );
  await assert.rejects(
    errPromise,
    (err: unknown) => err instanceof AcpRpcError && err.code === -32602 && /Bad params/.test(err.message),
  );

  // Incoming notifications
  const notifs: unknown[] = [];
  const unsub = rpc.onNotification("session/update", (p) => notifs.push(p));
  serverToClient.write(
    JSON.stringify({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "s1" } }) + "\n",
  );
  await new Promise((r) => setImmediate(r));
  assert.equal(notifs.length, 1);
  unsub();

  // Incoming server-to-client request (handled + unhandled)
  rpc.onRequest("session/request_permission", async () => ({
    outcome: { outcome: "selected", optionId: "allow_once" },
  }));
  const beforeCount = written.length;
  serverToClient.write(
    JSON.stringify({
      jsonrpc: "2.0",
      id: "srv-1",
      method: "session/request_permission",
      params: { sessionId: "s1" },
    }) + "\n",
  );
  serverToClient.write(
    JSON.stringify({
      jsonrpc: "2.0",
      id: "srv-2",
      method: "unknown/method",
      params: {},
    }) + "\n",
  );
  await new Promise((r) => setTimeout(r, 20));
  const replies = written.slice(beforeCount);
  const reply1 = replies.find((r) => r.id === "srv-1");
  const reply2 = replies.find((r) => r.id === "srv-2");
  assert.deepEqual(reply1?.result, { outcome: { outcome: "selected", optionId: "allow_once" } });
  assert.equal((reply2?.error as { code?: number })?.code, -32601);

  // AbortSignal cancellation
  const ac = new AbortController();
  const abortedPromise = rpc.request("session/prompt", {}, { signal: ac.signal });
  ac.abort();
  await assert.rejects(abortedPromise, /aborted/i);

  // Timeout
  await assert.rejects(rpc.request("session/slow", {}, { timeoutMs: 25 }), /timed out/i);

  // Multi-byte UTF-8 sequence split across chunk boundaries must decode cleanly
  const utf8In = new PassThrough();
  const utf8Out = new PassThrough();
  const utf8Rpc = new AcpRpcConnection(utf8In, utf8Out);
  const decodedTexts: string[] = [];
  utf8Rpc.onNotification("session/update", (p) => {
    decodedTexts.push(String((p as { text?: string }).text ?? ""));
  });
  const utf8Payload = Buffer.from(
    JSON.stringify({ jsonrpc: "2.0", method: "session/update", params: { text: "你好世界🚀" } }) +
      "\n",
    "utf8",
  );
  const splitIdx = utf8Payload.indexOf(0xe4);
  assert.ok(splitIdx > 0, "expected UTF-8 lead byte for 你");
  utf8In.write(utf8Payload.subarray(0, splitIdx + 1));
  utf8In.write(utf8Payload.subarray(splitIdx + 1));
  assert.deepEqual(decodedTexts, ["你好世界🚀"]);

  // Multiple NDJSON frames in one chunk + trailing partial line
  const multiIn = new PassThrough();
  const multiOut = new PassThrough();
  const multiRpc = new AcpRpcConnection(multiIn, multiOut);
  const multiTexts: string[] = [];
  multiRpc.onNotification("session/update", (p) => {
    multiTexts.push(String((p as { text?: string }).text ?? ""));
  });
  multiIn.write(
    `${JSON.stringify({ jsonrpc: "2.0", method: "session/update", params: { text: "a" } })}\r\n` +
      `${JSON.stringify({ jsonrpc: "2.0", method: "session/update", params: { text: "b" } })}\n` +
      `{"jsonrpc":"2.0","method":"session/update","params":{"text":"c`,
  );
  multiIn.write(`"}}\n`);
  assert.deepEqual(multiTexts, ["a", "b", "c"]);
  multiRpc.close();
  utf8Rpc.close();

  // Close rejects in-flight requests
  const inflight = rpc.request("session/pending");
  rpc.close(new Error("boom"));
  await assert.rejects(inflight, /boom/);
}

// 2. Parsing `agy models` and building grouped Pi catalog
{
  const sampleModels = [
    "Fetching available models...",
    "gemini-4-neon-high\tGemini 4 Neon (High)",
    "gemini-4-neon-low\tGemini 4 Neon (Low)",
    "gemini-4-neon-xhigh\tGemini 4 Neon (XHigh)",
    "claude-sonnet-5-5-medium\tClaude Sonnet 5.5 (Medium)",
    "claude-sonnet-5-5-high\tClaude Sonnet 5.5 (High)",
  ].join("\n");

  const parsed = parseAgyModelsOutput(sampleModels);
  assert.equal(parsed.length, 5);
  const catalog = buildCatalogFromAcpModels(parsed);
  const ids = catalog.models.map((m) => m.id).sort();
  assert.deepEqual(ids, ["claude-sonnet-5-5", "gemini-4-neon"]);
  assert.equal(catalog.routing["gemini-4-neon"]?.routing?.xhigh, "gemini-4-neon-xhigh");

  const formatted = formatAcpModelsList(parsed);
  assert.match(formatted, /antigravity\/gemini-4-neon/);
  assert.match(formatted, /antigravity\/claude-sonnet-5-5/);
}

// 3. Formatting `agy usage`
{
  const sampleUsage = [
    "Gemini Models\tWeekly Limit Remaining\t99%\t2099-12-17T08:35:33Z",
    "Gemini Models\tFive Hour Limit Remaining\t50%\t",
    "Claude and GPT models\tWeekly Limit Remaining\t100%\t",
  ].join("\n");
  const formatted = formatAgyUsageOutput(sampleUsage);
  assert.match(formatted, /Antigravity Usage \(via agy CLI\)/);
  assert.match(formatted, /Gemini Models/);
  assert.match(formatted, /99%/);
  assert.match(formatted, /\[##########----------\] 50%/);
}

// 4. Transport & MCP server conversion helpers
{
  assert.equal(isAcpApiKey(ACP_AUTH_SENTINEL), true);
  assert.equal(isAcpApiKey('{"token":"x","projectId":"p"}'), false);
  assert.equal(isValidAcpMode("accept-edits"), true);
  assert.equal(isValidAcpMode("invalid-mode"), false);

  const saved = process.env.ANTIGRAVITY_TRANSPORT;
  try {
    process.env.ANTIGRAVITY_TRANSPORT = "acp";
    assert.equal(resolveAntigravityTransport(), "acp");
    // Strictly ACP-only: even if an old env var requests direct mode, transport remains ACP.
    process.env.ANTIGRAVITY_TRANSPORT = "direct";
    assert.equal(resolveAntigravityTransport(), "acp");
  } finally {
    if (saved === undefined) delete process.env.ANTIGRAVITY_TRANSPORT;
    else process.env.ANTIGRAVITY_TRANSPORT = saved;
  }

  const converted = convertPiMcpServersToAcp([
    {
      name: "local-mcp",
      config: { command: "node", args: ["server.js"], env: { FOO: "bar" } },
      source: "extension",
    } as never,
    {
      name: "remote-mcp",
      config: { url: "https://mcp.example.com/sse", headers: { "X-Key": "secret" } },
      source: "extension",
    } as never,
  ]);
  assert.equal(converted.length, 2);
  assert.deepEqual(converted[0], {
    name: "local-mcp",
    command: "node",
    args: ["server.js"],
    env: [{ name: "FOO", value: "bar" }],
  });
  assert.deepEqual(converted[1], {
    type: "http",
    name: "remote-mcp",
    url: "https://mcp.example.com/sse",
    headers: [{ name: "X-Key", value: "secret" }],
  });
}

// 5. `discoverAcpModels` preserves multi-byte UTF-8 characters split across stdout chunks
if (process.platform !== "win32") {
  const dir = mkdtempSync(join(tmpdir(), "acp-utf8-models-"));
  const fakeAgy = join(dir, "fake-agy");
  writeFileSync(
    fakeAgy,
    `#!${process.execPath}
const line = Buffer.from("gemini-4-neon-high\\tGemini 4 Neon 测试🚀 (High)\\n", "utf8");
const split = line.indexOf(0xe6) + 1;
process.stdout.write(line.subarray(0, split));
setTimeout(() => {
  process.stdout.write(line.subarray(split));
  process.exit(0);
}, 10);
`,
    "utf8",
  );
  chmodSync(fakeAgy, 0o755);
  try {
    const discovered = await discoverAcpModels({ binary: fakeAgy, cwd: dir });
    assert.equal(discovered.rawModels.length, 1);
    assert.equal(discovered.rawModels[0]?.name, "Gemini 4 Neon 测试🚀 (High)");
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

// 6. `buildAgyChildEnv` strips OMP bash-job tracking env vars from default child env
{
  const saved: Record<string, string | undefined> = {
    OMP_BASH_SESSION: process.env.OMP_BASH_SESSION,
    PI_TOOL_CALL_ID: process.env.PI_TOOL_CALL_ID,
    PI_TOUCH_ID: process.env.PI_TOUCH_ID,
    PI_TOUCH_SOCK: process.env.PI_TOUCH_SOCK,
    PI_TOUCH_SYNC: process.env.PI_TOUCH_SYNC,
    TEST_KEEP_ENV: process.env.TEST_KEEP_ENV,
  };
  try {
    process.env.OMP_BASH_SESSION = "sess-123@9999";
    process.env.PI_TOOL_CALL_ID = "call_1";
    process.env.PI_TOUCH_ID = "touch_1";
    process.env.PI_TOUCH_SOCK = "/tmp/touch.sock";
    process.env.PI_TOUCH_SYNC = "0";
    process.env.TEST_KEEP_ENV = "keep-me";

    const sanitized = buildAgyChildEnv();
    assert.equal(sanitized.OMP_BASH_SESSION, undefined);
    assert.equal(sanitized.PI_TOOL_CALL_ID, undefined);
    assert.equal(sanitized.PI_TOUCH_ID, undefined);
    assert.equal(sanitized.PI_TOUCH_SOCK, undefined);
    assert.equal(sanitized.PI_TOUCH_SYNC, undefined);
    assert.equal(sanitized.TEST_KEEP_ENV, "keep-me");

    const explicit = { OMP_BASH_SESSION: "explicit-override", CUSTOM: "1" };
    assert.equal(buildAgyChildEnv(explicit), explicit);
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

console.log("acp protocol & catalog tests: passed");
