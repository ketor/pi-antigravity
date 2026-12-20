import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Api, AssistantMessage, Context, Model, Tool } from "@earendil-works/pi-ai";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import {
  AcpSessionManager,
  buildPiToolsSystemPromptAppend,
  buildPriorContextHandoff,
  filterPiToolsForAcpBridge,
  formatCompactPiToolSignatures,
  isInternalPiMcpToolCall,
  PiMcpToolBridge,
  runScopedAcpTask,
  setSharedAcpTaskClientProvider,
  shutdownScopedAcpHelper,
  streamAntigravityAcp,
} from "../src/acp/index.js";
import { getLastDiagnostics } from "../src/diagnostics/index.js";
import { AcpUiBridge } from "../src/acp/ui.js";
import { ANTIGRAVITY_API } from "../src/types/types.js";

// Inline mock ACP JSON-RPC stdio server executed via `node -e`.
const MOCK_ACP_SERVER = `
let buf = "";
let sessionCount = 0;
let activeCancel = null;
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");

process.stdin.on("data", (chunk) => {
  buf += chunk.toString("utf8");
  const lines = buf.split("\\n");
  buf = lines.pop() || "";
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.method === "initialize") {
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          protocolVersion: 1,
          agentInfo: { name: "Mock Antigravity ACP", version: "9.9.9" },
          agentCapabilities: { loadSession: true },
        },
      });
    } else if (msg.method === "session/new") {
      sessionCount += 1;
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          sessionId: "mock-session-" + sessionCount,
          models: {
            availableModels: [
              { modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" },
              { modelId: "gemini-4-neon-low", name: "Gemini 4 Neon (Low)" },
            ],
            currentModelId: "gemini-4-neon-high",
          },
          modes: { currentModeId: "default", availableModes: [{ id: "default", name: "Default" }, { id: "auto", name: "Auto" }] },
          configOptions: [
            { id: "model", name: "Model", category: "model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }] },
            { id: "thought_level", name: "Thinking", category: "thought_level", type: "select", currentValue: "high", options: [{ value: "low", name: "Low" }, { value: "high", name: "High" }] },
            { id: "mode", name: "Mode", category: "mode", type: "select", currentValue: "default", options: [{ value: "default", name: "Default" }, { value: "auto", name: "Auto" }] },
          ],
          _meta: { antigravity: { tier: { name: "Mock Pro" } } },
        },
      });
    } else if (msg.method === "session/set_config_option") {
      send({ jsonrpc: "2.0", id: msg.id, result: { configOptions: [] } });
    } else if (msg.method === "session/set_model" || msg.method === "session/set_mode") {
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/close") {
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/cancel") {
      if (activeCancel) {
        activeCancel();
        activeCancel = null;
      }
    } else if (msg.method === "session/prompt") {
      const promptText = (msg.params.prompt || []).map((b) => b.text || "[img]").join("\\n");
      const sessionId = msg.params.sessionId;

      if (promptText.includes("TRIGGER_ABORT")) {
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "starting..." } } },
        });
        activeCancel = () => {
          send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "cancelled" } });
        };
        continue;
      }

      if (promptText.includes("NEED_PERMISSION")) {
        const permId = "perm-1";
        send({
          jsonrpc: "2.0",
          id: permId,
          method: "session/request_permission",
          params: {
            sessionId,
            toolCall: { toolCallId: "tc-1", title: "Run shell command", kind: "execute", rawInput: { command: "ls -la" } },
            options: [
              { optionId: "allow_once", name: "Allow once", kind: "allow_once" },
              { optionId: "reject_once", name: "Deny", kind: "reject_once" },
            ],
          },
        });
        globalThis.__pendingPrompt = { id: msg.id, sessionId, promptText };
        continue;
      }

      if (promptText.includes("BURST_STREAM")) {
        const burst = [];
        for (let i = 0; i < 64; i++) {
          burst.push(JSON.stringify({
            jsonrpc: "2.0",
            method: "session/update",
            params: { sessionId, update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "t" } } },
          }));
        }
        for (let i = 0; i < 64; i++) {
          burst.push(JSON.stringify({
            jsonrpc: "2.0",
            method: "session/update",
            params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "x" } } },
          }));
        }
        process.stdout.write(burst.join("\\n") + "\\n");
        send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
        continue;
      }

      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "plan", entries: [{ content: "Inspect repo", status: "in_progress" }] } },
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call", toolCallId: "tc-read", title: "Read file", status: "in_progress", locations: [{ path: "README.md", line: 1 }] } },
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "tool_call_update", toolCallId: "tc-read", status: "completed" } },
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "thinking step" } } },
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "echo:" + promptText } } },
      });
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          stopReason: "end_turn",
          usage: { inputTokens: 120, outputTokens: 30, thoughtTokens: 10, cachedReadTokens: 20, totalTokens: 180 },
        },
      });
    } else if (msg.id === "perm-1" && globalThis.__pendingPrompt) {
      const pending = globalThis.__pendingPrompt;
      globalThis.__pendingPrompt = null;
      const outcome = msg.result && msg.result.outcome ? msg.result.outcome : { outcome: "cancelled" };
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId: pending.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "perm=" + (outcome.optionId || outcome.outcome) },
          },
        },
      });
      send({ jsonrpc: "2.0", id: pending.id, result: { stopReason: "end_turn" } });
    }
  }
});
`;

const mockModel: Model<Api> = {
  id: "gemini-4-neon",
  name: "Gemini 4 Neon",
  api: ANTIGRAVITY_API,
  provider: "antigravity",
  baseUrl: "https://daily-cloudcode-pa.googleapis.com",
  reasoning: true,
  input: ["text", "image"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  contextWindow: 1048576,
  maxTokens: 65536,
};

// Track Pi UI interactions
const widgetCalls: Array<string[] | undefined> = [];
const workingCalls: Array<string | undefined> = [];
const statusCalls: Array<string | undefined> = [];
const selectPrompts: string[] = [];

const mockCtx = {
  cwd: process.cwd(),
  hasUI: true,
  ui: {
    setWidget: (_key: string, lines: string[] | undefined) => widgetCalls.push(lines),
    setWorkingMessage: (msg?: string) => workingCalls.push(msg),
    setStatus: (_key: string, text: string | undefined) => statusCalls.push(text),
    select: async (title: string, options: string[]) => {
      selectPrompts.push(title);
      return options[0];
    },
  },
} as unknown as ExtensionContext;

const manager = new AcpSessionManager({
  clientOptions: {
    binary: process.execPath,
    args: ["-e", MOCK_ACP_SERVER],
  },
  autoApprove: false,
});
manager.ui.setContext(mockCtx);

try {
  // 1. First turn: thinking + text + tool widget + usage + context handoff from prior Pi messages
  const ctx1: Context = {
    messages: [
      { role: "user", content: "earlier question", timestamp: 1 },
      {
        role: "assistant",
        content: [{ type: "text", text: "earlier answer" }],
        api: ANTIGRAVITY_API,
        provider: "other",
        model: "other",
        usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
        stopReason: "stop",
        timestamp: 2,
      },
      { role: "user", content: "hello acp", timestamp: 3 },
    ],
  };

  const handoff = buildPriorContextHandoff(ctx1.messages, 2);
  assert.ok(handoff && handoff.includes("earlier question") && handoff.includes("earlier answer"));

  const s1 = streamAntigravityAcp(mockModel, ctx1, { reasoning: "low" as never }, manager);
  const res1 = await s1.result();
  assert.equal(res1.stopReason, "stop");
  assert.equal(res1.content[0]?.type, "thinking");
  assert.equal(res1.content[0]?.type === "thinking" ? res1.content[0].thinking : "", "thinking step");
  assert.equal(res1.content[1]?.type, "text");
  assert.ok(
    res1.content[1]?.type === "text" &&
      res1.content[1].text.includes("<pi_conversation_context>") &&
      res1.content[1].text.includes("hello acp"),
  );
  assert.equal(res1.usage.input, 120);
  assert.equal(res1.usage.output, 40); // outputTokens + thoughtTokens
  assert.equal(res1.usage.cacheRead, 20);
  assert.ok(widgetCalls.some((w) => w?.some((line) => line.includes("Read file"))));
  assert.equal(widgetCalls[widgetCalls.length - 1], undefined, "widget cleared at end of turn");

  const snap1 = manager.getSnapshot();
  assert.equal(snap1.alive, true);
  assert.equal(snap1.sessionId, "mock-session-1");
  assert.equal(snap1.agentVersion, "9.9.9");
  assert.equal(snap1.tierName, "Mock Pro");

  // 2. Second turn reuses existing ACP session and bridges interactive permission via ctx.ui.select
  const ctx2: Context = {
    messages: [
      ...ctx1.messages,
      res1,
      { role: "user", content: "NEED_PERMISSION", timestamp: 4 },
    ],
  };
  const s2 = streamAntigravityAcp(mockModel, ctx2, undefined, manager);
  const res2 = await s2.result();
  assert.equal(res2.stopReason, "stop");
  assert.equal(manager.getSnapshot().sessionId, "mock-session-1", "reuses active ACP session");
  assert.equal(selectPrompts.length, 1);
  assert.match(selectPrompts[0], /Run shell command/);
  assert.equal(res2.content[0]?.type === "text" ? res2.content[0].text : "", "perm=allow_once");

  // 3. Headless permission fails closed when autoApprove is false, approves when true
  manager.ui.setContext({ ...mockCtx, hasUI: false });
  const ctx3: Context = {
    messages: [
      ...ctx2.messages,
      res2,
      { role: "user", content: "NEED_PERMISSION", timestamp: 5 },
    ],
  };
  const res3 = await streamAntigravityAcp(mockModel, ctx3, undefined, manager).result();
  assert.equal(res3.content[0]?.type === "text" ? res3.content[0].text : "", "perm=cancelled");

  manager.setAutoApprove(true);
  const ctx4: Context = {
    messages: [
      ...ctx3.messages,
      res3,
      { role: "user", content: "NEED_PERMISSION", timestamp: 6 },
    ],
  };
  const res4 = await streamAntigravityAcp(mockModel, ctx4, undefined, manager).result();
  assert.equal(res4.content[0]?.type === "text" ? res4.content[0].text : "", "perm=allow_once");

  // 4. Abort signal sends session/cancel and terminates stream as aborted
  const ac = new AbortController();
  const ctx5: Context = {
    messages: [
      ...ctx4.messages,
      res4,
      { role: "user", content: "TRIGGER_ABORT", timestamp: 7 },
    ],
  };
  const s5 = streamAntigravityAcp(mockModel, ctx5, { signal: ac.signal }, manager);
  setTimeout(() => ac.abort(), 50);
  const res5 = await s5.result();
  assert.equal(res5.stopReason, "aborted");
} finally {
  await manager.shutdown();
}

assert.equal(manager.getSnapshot().alive, false);

// 4b. Same-tick output bursts preserve the first delta and exact final content,
// while avoiding one OMP render per tiny ACP chunk.
const burstManager = new AcpSessionManager({
  clientOptions: { binary: process.execPath, args: ["-e", MOCK_ACP_SERVER] },
});
try {
  const burstStream = streamAntigravityAcp(
    mockModel,
    { messages: [{ role: "user", content: "BURST_STREAM", timestamp: 1 }] },
    undefined,
    burstManager,
  );
  let burstThinkingDeltaCount = 0;
  let burstTextDeltaCount = 0;
  for await (const event of burstStream) {
    if (event.type === "thinking_delta") burstThinkingDeltaCount += 1;
    if (event.type === "text_delta") burstTextDeltaCount += 1;
  }
  const burstResult = await burstStream.result();
  const burstThinking = burstResult.content.find((block) => block.type === "thinking");
  const burstText = burstResult.content.find((block) => block.type === "text");
  assert.ok(burstThinking && burstThinking.type === "thinking");
  assert.ok(burstText && burstText.type === "text");
  assert.equal(burstThinking.thinking, "t".repeat(64));
  assert.equal(burstText.text, "x".repeat(64));
  assert.equal(burstThinkingDeltaCount, 2, "thinking flushes completely before text starts");
  assert.equal(burstTextDeltaCount, 2, "first delta is immediate and the remaining burst coalesces");
} finally {
  await burstManager.shutdown();
}

// 4c. Duplicate ACP tool updates must not redraw OMP widgets; visible changes must.
let widgetRenders = 0;
const uiBridge = new AcpUiBridge();
uiBridge.setContext({
  hasUI: true,
  ui: {
    setWorkingMessage: () => {},
    setWidget: () => {
      widgetRenders += 1;
    },
  },
} as unknown as ExtensionContext);
const toolUpdate = {
  toolCallId: "tool-1",
  title: "Read file",
  kind: "read",
  status: "in_progress",
  locations: [{ path: "README.md", line: 1 }],
};
uiBridge.onToolCall(toolUpdate);
for (let i = 0; i < 100; i++) uiBridge.onToolCall(toolUpdate);
assert.equal(widgetRenders, 1, "duplicate visible state renders only once");
uiBridge.onToolCall({ ...toolUpdate, status: "completed" });
assert.equal(widgetRenders, 2, "status transitions still render");
uiBridge.onToolCall({ ...toolUpdate, title: "Read package.json" });
assert.equal(widgetRenders, 3, "title transitions still render");

// 5. End-to-end Pi MCP tool loop bridge:
//    Mock ACP server receives `mcpServers: [{ type: "http", name: "pi", url, headers }]`,
//    calls `tools/call` on Pi's loopback MCP server mid-prompt, Pi executes the tool natively
//    and passes `toolResult` on Turn 2, and ACP resumes to finish the final response!
const MCP_TOOL_SERVER = `
let buf = "";
let piServer = null;
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");

async function callPiMcp(method, params, id) {
  const headers = { "Content-Type": "application/json" };
  for (const h of piServer.headers || []) headers[h.name] = h.value;
  const res = await fetch(piServer.url, {
    method: "POST",
    headers,
    body: JSON.stringify({ jsonrpc: "2.0", id, method, params }),
  });
  return res.json();
}

process.stdin.on("data", (chunk) => {
  buf += chunk.toString("utf8");
  const lines = buf.split("\\n");
  buf = lines.pop() || "";
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.method === "initialize") {
      send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1 } });
    } else if (msg.method === "session/new") {
      piServer = (msg.params.mcpServers || []).find((s) => s.name === "pi");
      send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "mcp-s1", configOptions: [] } });
    } else if (msg.method === "session/close" || msg.method === "session/set_model") {
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/prompt") {
      (async () => {
        const sid = msg.params.sessionId;
        const listRes = await callPiMcp("tools/list", {}, 1);
        const hasRead = (listRes.result?.tools || []).some((t) => t.name === "read");
        send({
          jsonrpc: "2.0", method: "session/update",
          params: { sessionId: sid, update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Need to read package.json via Pi tool." } } },
        });
        send({
          jsonrpc: "2.0", method: "session/update",
          params: { sessionId: sid, update: { sessionUpdate: "usage_update", used: 50000, size: 1048576 } },
        });
        const callRes = await callPiMcp("tools/call", { name: "read", arguments: { path: "package.json" } }, 2);
        const toolText = callRes.result?.content?.[0]?.text || "";
        send({
          jsonrpc: "2.0", method: "session/update",
          params: { sessionId: sid, update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Got file contents from Pi." } } },
        });
        send({
          jsonrpc: "2.0", method: "session/update",
          params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "hasRead=" + hasRead + ";content=" + toolText } } },
        });
        send({
          jsonrpc: "2.0", method: "session/update",
          params: { sessionId: sid, update: { sessionUpdate: "usage_update", used: 62000, size: 1048576 } },
        });
        send({
          jsonrpc: "2.0", id: msg.id,
          result: {
            stopReason: "end_turn",
            usage: {
              inputTokens: 80000,
              outputTokens: 2000,
              thoughtTokens: 1000,
              cachedReadTokens: 1200000,
              totalTokens: 1283000,
            },
          },
        });
      })().catch((err) => {
        send({ jsonrpc: "2.0", id: msg.id, error: { code: -32000, message: String(err) } });
      });
    }
  }
});
`;

assert.equal(
  isInternalPiMcpToolCall(
    { name: "call_mcp_tool", args: { ServerName: "pi", ToolName: "read" } },
    "pi",
  ),
  true,
);
assert.equal(
  isInternalPiMcpToolCall(
    { name: "read_file", args: { Path: "/home/u/.gemini/antigravity-cli/mcp/pi/read.json" } },
    "pi",
  ),
  true,
);
assert.equal(
  isInternalPiMcpToolCall({ name: "run_command", args: { CommandLine: "ls" } }, "pi"),
  false,
);

const piTools: Tool[] = [
  {
    name: "read",
    description: "Read a file",
    parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
  },
  {
    name: "google_search",
    description: "Web search (omitted from ACP bridge so agy uses native search_web)",
    parameters: { type: "object", properties: { query: { type: "string" } }, required: ["query"] },
  },
  {
    name: "generate_image",
    description: "Image gen (omitted from ACP bridge so agy uses native image-generator)",
    parameters: { type: "object", properties: { prompt: { type: "string" } }, required: ["prompt"] },
  },
];
assert.deepEqual(
  filterPiToolsForAcpBridge(piTools).map((t) => t.name),
  ["read"],
  "google_search and generate_image are omitted from ACP bridge to avoid nested ACP sessions",
);

const bridgeManager = new AcpSessionManager({
  clientOptions: { binary: process.execPath, args: ["-e", MCP_TOOL_SERVER] },
});
try {
  // Turn 1: yields thinking + real Pi toolCall (stopReason: "toolUse")
  const turn1Ctx: Context = {
    tools: piTools,
    messages: [{ role: "user", content: "Read package.json", timestamp: 1 }],
  };
  const turn1Res = await streamAntigravityAcp(mockModel, turn1Ctx, undefined, bridgeManager).result();
  assert.equal(turn1Res.stopReason, "toolUse");
  assert.equal(turn1Res.content[0]?.type, "thinking");
  const tc = turn1Res.content.find((b) => b.type === "toolCall");
  assert.ok(tc && tc.type === "toolCall");
  assert.equal(tc.name, "read");
  assert.deepEqual(tc.arguments, { path: "package.json" });

  // Turn 2: Pi executes `read` and feeds `toolResult` back -> ACP completes Turn 2
  const turn2Ctx: Context = {
    tools: piTools,
    messages: [
      ...turn1Ctx.messages,
      turn1Res,
      {
        role: "toolResult",
        toolCallId: tc.id,
        toolName: "read",
        content: [{ type: "text", text: '{"version":"0.16.0"}' }],
        isError: false,
        timestamp: 2,
      },
    ],
  };
  const turn2Res = await streamAntigravityAcp(mockModel, turn2Ctx, undefined, bridgeManager).result();
  assert.equal(turn2Res.stopReason, "stop");
  assert.equal(turn2Res.content[0]?.type, "thinking");
  const finalText = turn2Res.content.find((b) => b.type === "text");
  assert.ok(finalText && finalText.type === "text");
  assert.equal(finalText.text, 'hasRead=true;content={"version":"0.16.0"}');
  assert.equal(bridgeManager.getSnapshot().piToolsBridged, 1);
  assert.equal(
    turn2Res.usage.totalTokens,
    1283000,
    "turn-cumulative billing totals are preserved",
  );
  assert.equal(
    (turn2Res.usage as { contextTokens?: number }).contextTokens,
    62000,
    "latest ACP usage_update.used is reported as contextTokens instead of cumulative multi-step tokens",
  );
} finally {
  await bridgeManager.shutdown();
}

// 6. Concurrent side-channel isolation: `:side:` / distinct sessionId requests
//    run on temporary ACP sessions, close them, and never cancel the main turn.
const CONCURRENT_ACP_SERVER = `
const fs = require("node:fs");
const logPath = process.env.ACP_TEST_LOG;
const log = (entry) => { if (logPath) fs.appendFileSync(logPath, JSON.stringify(entry) + "\\n"); };
let buf = "";
let sessionCount = 0;
let mainSessionId = null;
let sidePromptSeen = false;
const pending = new Map();
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");
const finish = (sid, stopReason, text, expectedId) => {
  const p = pending.get(sid);
  if (!p) return;
  if (expectedId !== undefined && p.id !== expectedId) return;
  pending.delete(sid);
  if (text) {
    send({
      jsonrpc: "2.0",
      method: "session/update",
      params: {
        sessionId: sid,
        update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text } },
      },
    });
  }
  send({
    jsonrpc: "2.0",
    id: p.id,
    result: { stopReason, usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 } },
  });
};
process.stdin.on("data", (chunk) => {
  buf += chunk.toString("utf8");
  const lines = buf.split("\\n");
  buf = lines.pop() || "";
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.method === "initialize") {
      send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentInfo: { name: "Concurrent Mock", version: "1.0.0" } } });
    } else if (msg.method === "session/new") {
      sessionCount += 1;
      const sid = "s" + sessionCount;
      log({ method: "session/new", sessionId: sid });
      send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: sid, configOptions: [] } });
    } else if (msg.method === "session/set_model" || msg.method === "session/set_mode" || msg.method === "session/set_config_option") {
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/close") {
      log({ method: "session/close", sessionId: msg.params && msg.params.sessionId });
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/cancel") {
      const sid = msg.params && msg.params.sessionId;
      log({ method: "session/cancel", sessionId: sid });
      finish(sid, "cancelled");
    } else if (msg.method === "session/prompt") {
      const sid = msg.params.sessionId;
      const text = (msg.params.prompt || []).map((b) => b.text || "").join("\\n");
      log({ method: "session/prompt", sessionId: sid, text });
      pending.set(sid, { id: msg.id });
      if (!mainSessionId && text.includes("MAIN_PROMPT") && !text.includes("SIDE_PROMPT")) {
        mainSessionId = sid;
      }
      if (text.includes("SIDE_ABORT")) {
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "side-start" } } } });
      } else if (text.includes("SIDE_PROMPT")) {
        sidePromptSeen = true;
        const sideReqId = msg.id;
        setTimeout(() => {
          finish(sid, "end_turn", "SIDE_OK", sideReqId);
          const mainPending = mainSessionId ? pending.get(mainSessionId) : undefined;
          if (mainSessionId && mainPending) {
            const mainReqId = mainPending.id;
            setTimeout(() => finish(mainSessionId, "end_turn", "MAIN_OK", mainReqId), 40);
          }
        }, 20);
      } else if (text.includes("MAIN_SLOW")) {
        const slowReqId = msg.id;
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "main-slow-start" } } } });
        setTimeout(() => finish(sid, "end_turn", "MAIN_SLOW_OK", slowReqId), 200);
      } else {
        const mainReqId = msg.id;
        send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "main-start" } } } });
        if (sidePromptSeen) {
          setTimeout(() => finish(mainSessionId, "end_turn", "MAIN_OK", mainReqId), 60);
        }
      }
    }
  }
});
`;

const sideLogDir = mkdtempSync(join(tmpdir(), "pi-agy-side-"));
const sideLogPath = join(sideLogDir, "events.jsonl");
type SideLogEntry = { method: string; sessionId?: string; text?: string };
const readSideLog = (): SideLogEntry[] =>
  readFileSync(sideLogPath, "utf8")
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line) as SideLogEntry);
const waitForSideLog = async <T>(read: () => T | undefined): Promise<T> => {
  const deadline = Date.now() + 2_000;
  for (;;) {
    const value = read();
    if (value !== undefined) return value;
    if (Date.now() > deadline) throw new Error("Timed out waiting for ACP side-session log");
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
};
const textOf = (message: AssistantMessage) =>
  message.content
    .filter((part): part is { type: "text"; text: string } => part.type === "text")
    .map((part) => part.text)
    .join("");

const sideManager = new AcpSessionManager({
  clientOptions: {
    binary: process.execPath,
    args: ["-e", CONCURRENT_ACP_SERVER],
    env: { ...process.env, ACP_TEST_LOG: sideLogPath },
  },
});
sideManager.ui.setContext(mockCtx);
sideManager.setPrimaryPiSessionId("pi-main");
try {
  const mainCtx: Context = {
    messages: [{ role: "user", content: "MAIN_PROMPT hello", timestamp: 1 }],
  };
  const titleForkCtx: Context = {
    messages: [
      { role: "user", content: "MAIN_PROMPT hello", timestamp: 1 },
      {
        role: "assistant",
        content: [{ type: "text", text: "partial answer" }],
        api: ANTIGRAVITY_API,
        provider: "antigravity",
        model: "gemini-4-neon",
        usage: {
          input: 0,
          output: 0,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 0,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: "stop",
        timestamp: 2,
      },
      { role: "user", content: "SIDE_PROMPT title", timestamp: 3 },
    ],
  };

  const mainStream = streamAntigravityAcp(mockModel, mainCtx, { sessionId: "pi-main" }, sideManager);
  const titleForkStream = streamAntigravityAcp(
    mockModel,
    titleForkCtx,
    { sessionId: "pi-main:side:title-1", parentSessionId: "pi-main" },
    sideManager,
  );
  const [mainResult, titleForkResult] = await Promise.all([
    mainStream.result(),
    titleForkStream.result(),
  ]);
  assert.equal(mainResult.stopReason, "stop");
  assert.match(textOf(mainResult), /MAIN_OK/);
  assert.equal(titleForkResult.stopReason, "stop");
  assert.equal(textOf(titleForkResult), "SIDE_OK");
  await waitForSideLog(() => {
    const log = readSideLog();
    const titlePrompt = log.find(
      (e) => e.method === "session/prompt" && e.text?.includes("SIDE_PROMPT"),
    );
    return titlePrompt && log.some((e) => e.method === "session/close" && e.sessionId === titlePrompt.sessionId)
      ? true
      : undefined;
  });
  const firstLog = readSideLog();
  const mainSid = firstLog.find(
    (e) =>
      e.method === "session/prompt" &&
      e.text?.includes("MAIN_PROMPT") === true &&
      !e.text?.includes("SIDE_PROMPT"),
  )?.sessionId;
  const sideSid = firstLog.find(
    (e) => e.method === "session/prompt" && e.text?.includes("SIDE_PROMPT"),
  )?.sessionId;
  assert.ok(mainSid && sideSid && mainSid !== sideSid, "side turn must create its own ACP session");
  assert.ok(firstLog.some((e) => e.method === "session/close" && e.sessionId === sideSid));
  assert.ok(
    !firstLog.some((e) => e.method === "session/close" && e.sessionId === mainSid),
    "ephemeral close must not close the main session",
  );
  assert.ok(
    !firstLog.some((e) => e.method === "session/cancel" && e.sessionId === mainSid),
    "title fork must not cancel the main turn",
  );
  assert.equal(sideManager.getSnapshot().sessionId, mainSid);

  // 6b. Aborting a side turn cancels only its ephemeral session; the main turn completes.
  const slowMainCtx: Context = {
    messages: [
      ...mainCtx.messages,
      mainResult,
      { role: "user", content: "MAIN_SLOW second", timestamp: 4 },
    ],
  };
  const slowMainStream = streamAntigravityAcp(
    mockModel,
    slowMainCtx,
    { sessionId: "pi-main" },
    sideManager,
  );
  const sideAbort = new AbortController();
  const sideAbortStream = streamAntigravityAcp(
    mockModel,
    { messages: [{ role: "user", content: "SIDE_ABORT title", timestamp: 5 }] },
    {
      sessionId: "pi-main:side:abort-1",
      parentSessionId: "pi-main",
      signal: sideAbort.signal,
    },
    sideManager,
  );
  const abortSid = await waitForSideLog(() => {
    const entry = readSideLog().find(
      (e) => e.method === "session/prompt" && e.text?.includes("SIDE_ABORT"),
    );
    return entry?.sessionId;
  });
  sideAbort.abort();
  const [sideAbortResult, slowMainResult] = await Promise.all([
    sideAbortStream.result(),
    slowMainStream.result(),
  ]);
  assert.equal(sideAbortResult.stopReason, "aborted");
  assert.equal(slowMainResult.stopReason, "stop");
  assert.match(textOf(slowMainResult), /MAIN_SLOW_OK/);
  await waitForSideLog(() =>
    readSideLog().some((e) => e.method === "session/close" && e.sessionId === abortSid)
      ? true
      : undefined,
  );
  const abortLog = readSideLog();
  assert.ok(abortLog.some((e) => e.method === "session/cancel" && e.sessionId === abortSid));
  assert.ok(!abortLog.some((e) => e.method === "session/cancel" && e.sessionId === mainSid));

  // 6c. A distinct sessionId without `:side:` also routes to an ephemeral session.
  const primaryDiagnostics = { ...getLastDiagnostics() };
  assert.ok(primaryDiagnostics.endpoint, "primary request must have committed diagnostics");
  const distinctResult = await streamAntigravityAcp(
    mockModel,
    { messages: [{ role: "user", content: "SIDE_PROMPT distinct", timestamp: 6 }] },
    { sessionId: "pi-other-session" },
    sideManager,
  ).result();
  assert.equal(distinctResult.stopReason, "stop");
  assert.equal(textOf(distinctResult), "SIDE_OK");
  await waitForSideLog(() => {
    const log = readSideLog();
    const prompt = log.find(
      (e) => e.method === "session/prompt" && e.text?.includes("SIDE_PROMPT distinct"),
    );
    return prompt && log.some((e) => e.method === "session/close" && e.sessionId === prompt.sessionId)
      ? true
      : undefined;
  });
  const distinctLog = readSideLog();
  const distinctSid = distinctLog.find(
    (e) => e.method === "session/prompt" && e.text?.includes("SIDE_PROMPT distinct"),
  )?.sessionId;
  assert.ok(distinctSid && distinctSid !== mainSid);
  assert.equal(sideManager.getSnapshot().sessionId, mainSid);
  assert.deepEqual(
    getLastDiagnostics(),
    primaryDiagnostics,
    "ephemeral completion must preserve the complete primary diagnostics snapshot",
  );

  // 6d. Concurrent call without sessionId while primary turn is active routes to ephemeral.
  const mainConcurrentStream = streamAntigravityAcp(
    mockModel,
    {
      messages: [
        ...slowMainCtx.messages,
        slowMainResult,
        { role: "user", content: "MAIN_SLOW third", timestamp: 7 },
      ],
    },
    { sessionId: "pi-main" },
    sideManager,
  );
  await waitForSideLog(() =>
    readSideLog().find(
      (e) => e.method === "session/prompt" && e.text?.includes("MAIN_SLOW third"),
    ),
  );
  const noSidResult = await streamAntigravityAcp(
    mockModel,
    { messages: [{ role: "user", content: "SIDE_PROMPT no-sid", timestamp: 8 }] },
    {},
    sideManager,
  ).result();
  const mainConcurrentResult = await mainConcurrentStream.result();
  assert.equal(noSidResult.stopReason, "stop");
  assert.equal(textOf(noSidResult), "SIDE_OK");
  assert.equal(mainConcurrentResult.stopReason, "stop");
  assert.match(textOf(mainConcurrentResult), /MAIN_(?:SLOW_)?OK/);
  await waitForSideLog(() => {
    const log = readSideLog();
    const prompt = log.find(
      (e) => e.method === "session/prompt" && e.text?.includes("SIDE_PROMPT no-sid"),
    );
    return prompt && log.some((e) => e.method === "session/close" && e.sessionId === prompt.sessionId)
      ? true
      : undefined;
  });
  const noSidLog = readSideLog();
  const noSidSession = noSidLog.find(
    (e) => e.method === "session/prompt" && e.text?.includes("SIDE_PROMPT no-sid"),
  )?.sessionId;
  assert.ok(noSidSession && noSidSession !== mainSid);
  assert.ok(!noSidLog.some((e) => e.method === "session/cancel" && e.sessionId === mainSid));

  // 6e. Primary session rotation (e.g. OMP `/fresh` preceded by `before_agent_start`)
  //     resets the old ACP session and binds the new primary sessionId instead of going ephemeral.
  sideManager.markPrimaryTurnStarting();
  const freshMainResult = await streamAntigravityAcp(
    mockModel,
    { messages: [{ role: "user", content: "MAIN_SLOW after-fresh", timestamp: 9 }] },
    { sessionId: "pi-main-fresh" },
    sideManager,
  ).result();
  assert.equal(freshMainResult.stopReason, "stop");
  assert.match(textOf(freshMainResult), /MAIN_SLOW_OK/);
  const freshMainSid = sideManager.getSnapshot().sessionId;
  assert.ok(freshMainSid && freshMainSid !== mainSid, "fresh rotation should open a new primary ACP session");
  assert.equal(sideManager.getPrimaryPiSessionId(), "pi-main-fresh");
  const freshLog = readSideLog();
  assert.ok(
    freshLog.some((e) => e.method === "session/close" && e.sessionId === mainSid),
    "fresh rotation should close the previous primary ACP session",
  );
  assert.ok(
    !freshLog.some((e) => e.method === "session/close" && e.sessionId === freshMainSid),
    "new primary ACP session must remain open after turn completes",
  );

  // 6f. A no-ID side call during primary startup must not join the primary session.
  const startupMainStream = streamAntigravityAcp(
    mockModel,
    { messages: [{ role: "user", content: "MAIN_SLOW startup", timestamp: 10 }] },
    { sessionId: "pi-main-fresh" },
    sideManager,
  );
  const startupNoSidStream = streamAntigravityAcp(
    mockModel,
    { messages: [{ role: "user", content: "SIDE_PROMPT startup-no-sid", timestamp: 11 }] },
    {},
    sideManager,
  );
  const [startupMainResult, startupNoSidResult] = await Promise.all([
    startupMainStream.result(),
    startupNoSidStream.result(),
  ]);
  assert.equal(startupMainResult.stopReason, "stop");
  assert.equal(startupNoSidResult.stopReason, "stop");
  assert.equal(textOf(startupNoSidResult), "SIDE_OK");
  const startupLog = readSideLog();
  const startupMainSid = startupLog.find(
    (e) => e.method === "session/prompt" && e.text?.includes("MAIN_SLOW startup"),
  )?.sessionId;
  const startupNoSid = startupLog.find(
    (e) => e.method === "session/prompt" && e.text?.includes("SIDE_PROMPT startup-no-sid"),
  )?.sessionId;
  assert.ok(
    startupMainSid && startupNoSid && startupMainSid !== startupNoSid,
    "no-ID side call during primary startup must use an ephemeral ACP session",
  );
  await waitForSideLog(() =>
    readSideLog().some((e) => e.method === "session/close" && e.sessionId === startupNoSid)
      ? true
      : undefined,
  );
  assert.ok(!startupLog.some((e) => e.method === "session/cancel" && e.sessionId === startupMainSid));
} finally {
  await sideManager.shutdown();
  rmSync(sideLogDir, { recursive: true, force: true });
}

// 7. History shrink / compaction must open a fresh ACP session instead of resuming
//    a stale persisted resumeSessionId (preventing reverse compaction).
const SHRINK_ACP_SERVER = `
const fs = require("node:fs");
const logPath = process.env.ACP_SHRINK_LOG;
const log = (entry) => { if (logPath) fs.appendFileSync(logPath, JSON.stringify(entry) + "\\n"); };
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");
let buf = "";
let seq = 0;
process.stdin.on("data", (chunk) => {
  buf += chunk.toString("utf8");
  const lines = buf.split("\\n");
  buf = lines.pop() || "";
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.method === "initialize") {
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: { protocolVersion: 1, agentCapabilities: { loadSession: true } },
      });
    } else if (msg.method === "session/new") {
      seq += 1;
      const sid = "shrink-s" + seq;
      log({ method: "session/new", sessionId: sid });
      send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: sid, configOptions: [] } });
    } else if (msg.method === "session/load") {
      log({ method: "session/load", sessionId: msg.params.sessionId });
      send({ jsonrpc: "2.0", id: msg.id, result: { configOptions: [] } });
    } else if (msg.method === "session/close" || msg.method === "session/set_model") {
      log({ method: msg.method, sessionId: msg.params?.sessionId });
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/prompt") {
      const sid = msg.params.sessionId;
      log({ method: "session/prompt", sessionId: sid });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId: sid, update: { sessionUpdate: "usage_update", used: 12345, size: 1048576 } },
      });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: { sessionId: sid, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok:" + sid } } },
      });
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: { stopReason: "end_turn", usage: { inputTokens: 12000, outputTokens: 345, totalTokens: 12345 } },
      });
    }
  }
});
`;

const shrinkLogDir = mkdtempSync(join(tmpdir(), "acp-shrink-test-"));
const shrinkLogFile = join(shrinkLogDir, "events.jsonl");
const shrinkManager = new AcpSessionManager({
  clientOptions: {
    binary: process.execPath,
    args: ["-e", SHRINK_ACP_SERVER],
    env: { ...process.env, ACP_SHRINK_LOG: shrinkLogFile },
  },
});
try {
  const s1 = await streamAntigravityAcp(
    mockModel,
    { messages: [{ role: "user", content: "turn 1", timestamp: 1 }] },
    undefined,
    shrinkManager,
  ).result();
  assert.equal(s1.stopReason, "stop");
  assert.equal(shrinkManager.getSnapshot().sessionId, "shrink-s1");
  assert.equal((s1.usage as { contextTokens?: number }).contextTokens, 12345);

  const s2 = await streamAntigravityAcp(
    mockModel,
    {
      messages: [
        { role: "user", content: "turn 1", timestamp: 1 },
        s1,
        { role: "user", content: "turn 2", timestamp: 2 },
      ],
    },
    undefined,
    shrinkManager,
    { resumeSessionId: "shrink-s1" },
  ).result();
  assert.equal(s2.stopReason, "stop");
  assert.equal(shrinkManager.getSnapshot().sessionId, "shrink-s1");

  // Simulate host compaction shrinking history back to 1 user turn while a stale
  // resumeSessionId is still passed in: must NOT call session/load on shrink-s1.
  const s3 = await streamAntigravityAcp(
    mockModel,
    { messages: [{ role: "user", content: "compacted summary", timestamp: 3 }] },
    undefined,
    shrinkManager,
    { resumeSessionId: "shrink-s1" },
  ).result();
  assert.equal(s3.stopReason, "stop");
  assert.equal(
    shrinkManager.getSnapshot().sessionId,
    "shrink-s2",
    "history shrink must open a fresh ACP session instead of resuming shrink-s1",
  );
  const shrinkEvents = readFileSync(shrinkLogFile, "utf8")
    .trim()
    .split("\n")
    .map((l) => JSON.parse(l) as { method: string; sessionId?: string });
  assert.ok(
    !shrinkEvents.some((e) => e.method === "session/load"),
    "history shrink must not call session/load on stale resumeSessionId",
  );
} finally {
  await shrinkManager.shutdown();
  rmSync(shrinkLogDir, { recursive: true, force: true });
}

// 12. Compact Pi MCP tool signatures in systemPrompt.append eliminate lazy schema reads
{
  const sampleTools: Tool[] = [
    {
      name: "read",
      description: "Read file",
      parameters: {
        type: "object",
        properties: { path: { type: "string" } },
        required: ["path"],
      },
    },
    {
      name: "eval",
      description: "Eval",
      parameters: {
        type: "object",
        properties: {
          code: { type: "string" },
          language: { type: "string", enum: ["py", "js"] },
          timeout: { type: "number" },
        },
        required: ["language", "code"],
      },
    },
    {
      name: "bash",
      description: "Run bash",
      parameters: {
        type: "object",
        properties: {
          command: { type: "string" },
          ready: {
            type: "object",
            properties: { port: { type: "number" }, host: { type: "string" } },
          },
        },
        required: ["command"],
      },
    },
    {
      name: "google_search",
      description: "Filtered native equivalent",
      parameters: { type: "object", properties: { query: { type: "string" } } },
    },
  ];
  const sigs = formatCompactPiToolSignatures(filterPiToolsForAcpBridge(sampleTools));
  assert.deepEqual(sigs, [
    "- read({path:string})",
    '- eval({code:string, language:"py"|"js", timeout?:number})',
    "- bash({command:string, ready?:{port?:number, host?:string}})",
  ]);
  const append = buildPiToolsSystemPromptAppend(sampleTools);
  assert.ok(append, "system prompt append generated");
  assert.match(append, /without reading `mcp\/pi\/\*\.json` first/);
  assert.match(append, /- eval\(\{code:string, language:"py"\|"js", timeout\?:number\}\)/);
  assert.ok(!append.includes("- google_search("), "native-equivalent tool omitted from signatures");
}

// 13. Background prewarm (`session/list`), warm model discovery reuse, and shared scoped task client
{
  const PREWARM_AND_REUSE_SERVER = `
const fs = require("node:fs");
const logFile = process.env.ACP_PREWARM_LOG;
const log = (entry) => fs.appendFileSync(logFile, JSON.stringify(entry) + "\\n");
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");
let buf = "";
let seq = 0;
let pendingPrompt = null;
process.stdin.on("data", (chunk) => {
  buf += chunk.toString("utf8");
  const lines = buf.split("\\n");
  buf = lines.pop() || "";
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.method === "initialize") {
      log({ method: "initialize" });
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          protocolVersion: 1,
          agentInfo: { name: "Mock Prewarm ACP", version: "1.6.1" },
          agentCapabilities: { sessionCapabilities: { list: {}, close: {} } },
        },
      });
    } else if (msg.method === "session/list") {
      log({ method: "session/list", cwd: msg.params?.cwd });
      setTimeout(() => {
        send({ jsonrpc: "2.0", id: msg.id, result: { sessions: [] } });
      }, 20);
    } else if (msg.method === "session/new") {
      seq += 1;
      const sid = "pw-s" + seq;
      log({ method: "session/new", sessionId: sid });
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          sessionId: sid,
          models: {
            availableModels: [
              { modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" },
              { modelId: "gemini-4-hydrogen-low", name: "Gemini 4 Hydrogen (Low)" },
            ],
            currentModelId: "gemini-4-neon-high",
          },
          configOptions: [
            { id: "model", category: "model", type: "select", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon", name: "Gemini 4 Neon" }, { value: "gemini-4-hydrogen", name: "Gemini 4 Hydrogen" }] },
            { id: "thought_level", category: "thought_level", type: "select", currentValue: "high", options: [{ value: "low", name: "Low" }, { value: "high", name: "High" }] },
          ],
          _meta: { antigravity: { tier: { name: "Mock Tier" } } },
        },
      });
    } else if (msg.method === "session/set_config_option" || msg.method === "session/close") {
      log({
        method: msg.method,
        sessionId: msg.params?.sessionId,
        configId: msg.params?.configId,
        value: msg.params?.value,
      });
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/prompt") {
      const sid = msg.params.sessionId;
      const text = (msg.params.prompt || []).map((b) => b.text || "").join("");
      log({ method: "session/prompt", sessionId: sid, text });
      const toolName = text.includes("DENIED_TOOL") ? "bash" : "search_web";
      pendingPrompt = { id: msg.id, sessionId: sid };
      send({
        jsonrpc: "2.0",
        id: "perm-" + sid + "-" + toolName,
        method: "session/request_permission",
        params: {
          sessionId: sid,
          toolCall: { toolCallId: "tc-1", name: toolName, title: toolName },
          options: [
            { optionId: "allow_once", name: "Allow", kind: "allow_once" },
            { optionId: "deny", name: "Deny", kind: "reject_once" },
          ],
        },
      });
    } else if (typeof msg.id === "string" && msg.id.startsWith("perm-") && pendingPrompt) {
      const p = pendingPrompt;
      pendingPrompt = null;
      const outcome = msg.result?.outcome?.optionId || msg.result?.outcome?.outcome || "cancelled";
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId: p.sessionId,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "perm=" + outcome } },
        },
      });
      send({ jsonrpc: "2.0", id: p.id, result: { stopReason: "end_turn" } });
    }
  }
});
`;
  const prewarmDir = mkdtempSync(join(tmpdir(), "acp-prewarm-test-"));
  const prewarmLog = join(prewarmDir, "events.jsonl");
  const prewarmManager = new AcpSessionManager({
    clientOptions: {
      binary: process.execPath,
      args: ["-e", PREWARM_AND_REUSE_SERVER],
      env: { ...process.env, ACP_PREWARM_LOG: prewarmLog },
    },
  });
  const readPrewarmEvents = () =>
    readFileSync(prewarmLog, "utf8")
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((l) => JSON.parse(l) as { method: string; sessionId?: string; configId?: string; value?: string });

  try {
    // Concurrent prewarm calls single-flight to one initialize + one session/list, zero session/new
    await Promise.all([
      prewarmManager.prewarm({ cwd: prewarmDir }),
      prewarmManager.prewarm({ cwd: prewarmDir }),
    ]);
    await prewarmManager.prewarm({ cwd: prewarmDir });
    const afterPrewarm = readPrewarmEvents();
    assert.equal(afterPrewarm.filter((e) => e.method === "initialize").length, 1);
    assert.equal(afterPrewarm.filter((e) => e.method === "session/list").length, 1);
    assert.equal(afterPrewarm.filter((e) => e.method === "session/new").length, 0);

    // Warm model discovery reuses the live client (1 ephemeral session/new + closeSession)
    const discovered = await prewarmManager.discoverModels({ cwd: prewarmDir, force: true });
    assert.equal(discovered.rawModels.length, 2);
    assert.equal(discovered.tierName, "Mock Tier");
    // Non-forced call hits cached availableModels with zero extra session/new RPCs
    const newCountBeforeCache = readPrewarmEvents().filter((e) => e.method === "session/new").length;
    const cached = await prewarmManager.discoverModels({ cwd: prewarmDir, force: false });
    assert.equal(cached.rawModels.length, 2);
    assert.equal(
      readPrewarmEvents().filter((e) => e.method === "session/new").length,
      newCountBeforeCache,
    );

    // Shared scoped task client reuses the live AcpClient and enforces per-session allowlists
    setSharedAcpTaskClientProvider(() => prewarmManager.getAliveClientForScopedTask());
    const allowedRes = await runScopedAcpTask({
      prompt: "run search",
      cwd: prewarmDir,
      allowedTools: new Set(["search_web"]),
    });
    assert.equal(allowedRes.text, "perm=allow_once");

    const deniedRes = await runScopedAcpTask({
      prompt: "run DENIED_TOOL",
      cwd: prewarmDir,
      allowedTools: new Set(["search_web"]),
    });
    assert.equal(deniedRes.text, "perm=cancelled");

    // Second scoped task with the same thinking level skips redundant thought_level RPC
    const thoughtSetsBefore = readPrewarmEvents().filter(
      (e) => e.method === "session/set_config_option" && e.configId === "thought_level",
    );
    assert.equal(thoughtSetsBefore.length, 1);
    assert.equal(thoughtSetsBefore[0]?.value, "low");

    const highRes = await runScopedAcpTask({
      prompt: "run high search",
      cwd: prewarmDir,
      allowedTools: new Set(["search_web"]),
      thinking: true,
    });
    assert.equal(highRes.text, "perm=allow_once");
    const thoughtSetsAfter = readPrewarmEvents().filter(
      (e) => e.method === "session/set_config_option" && e.configId === "thought_level",
    );
    assert.equal(thoughtSetsAfter.length, 2);
    assert.equal(thoughtSetsAfter[1]?.value, "high");

    // Ephemeral side-session defaults to `low` thinking even when primary UI is `high`,
    // while explicit `options.reasoning` is still respected.
    prewarmManager.ui.setContext({
      cwd: prewarmDir,
      hasUI: false,
      thinkingLevel: "high",
      ui: {
        setStatus() {},
        setWidget() {},
        notify() {},
        async select() {
          return undefined;
        },
        async confirm() {
          return false;
        },
      },
    } as unknown as ExtensionContext);
    prewarmManager.setPrimaryPiSessionId("pi-main-pw");
    const sideDefaultRes = await streamAntigravityAcp(
      mockModel,
      { messages: [{ role: "user", content: "side title", timestamp: 1 }] },
      { sessionId: "pi-main-pw:side:title", parentSessionId: "pi-main-pw" },
      prewarmManager,
    ).result();
    assert.equal(sideDefaultRes.stopReason, "stop");
    const sideEvents = readPrewarmEvents();
    const sidePromptEvent = [...sideEvents]
      .reverse()
      .find((e) => e.method === "session/prompt" && e.sessionId);
    assert.ok(sidePromptEvent?.sessionId);
    const sideThoughtSet = sideEvents.find(
      (e) =>
        e.method === "session/set_config_option" &&
        e.sessionId === sidePromptEvent.sessionId &&
        e.configId === "thought_level",
    );
    assert.equal(
      sideThoughtSet?.value,
      "low",
      "side-channel requests without explicit reasoning must default to low thinking",
    );

    const sideExplicitRes = await streamAntigravityAcp(
      mockModel,
      { messages: [{ role: "user", content: "side explicit", timestamp: 2 }] },
      {
        sessionId: "pi-main-pw:side:explicit",
        parentSessionId: "pi-main-pw",
        reasoning: "high" as never,
      },
      prewarmManager,
    ).result();
    assert.equal(sideExplicitRes.stopReason, "stop");
    const sideExplicitEvents = readPrewarmEvents();
    const sideExplicitPrompt = [...sideExplicitEvents]
      .reverse()
      .find((e) => e.method === "session/prompt" && e.sessionId);
    assert.ok(sideExplicitPrompt?.sessionId);
    assert.equal(
      sideExplicitEvents.filter(
        (e) =>
          e.method === "session/set_config_option" &&
          e.sessionId === sideExplicitPrompt.sessionId &&
          e.configId === "thought_level",
      ).length,
      0,
      "side-channel request with explicit reasoning=high matches server default high without downgrading",
    );

    // Shutting down the helper closes its session without killing the borrowed primary AcpClient
    await shutdownScopedAcpHelper();
    assert.equal(prewarmManager.getSnapshot().alive, true);
    assert.equal(
      readPrewarmEvents().filter((e) => e.method === "initialize").length,
      1,
      "scoped task reused primary AcpClient without spawning a second ACP process",
    );
  } finally {
    setSharedAcpTaskClientProvider(undefined);
    await shutdownScopedAcpHelper();
    await prewarmManager.shutdown();
    rmSync(prewarmDir, { recursive: true, force: true });
  }
}

// 9. PiMcpToolBridge HTTP timeouts, regex-free internal path match, and autoApprove isolation
{
  const bridge = new PiMcpToolBridge("pi");
  try {
    await bridge.start();
    const internalServer = (
      bridge as unknown as {
        server?: { requestTimeout: number; keepAliveTimeout: number; headersTimeout: number };
      }
    ).server;
    assert.ok(internalServer, "bridge server should exist after start()");
    assert.equal(internalServer.requestTimeout, 0, "requestTimeout must not kill 10m Pi tools at 5m");
    assert.ok(
      internalServer.keepAliveTimeout >= 60_000,
      "keepAliveTimeout should cover inter-turn LLM latency",
    );
    assert.ok(
      internalServer.headersTimeout > internalServer.keepAliveTimeout,
      "headersTimeout must exceed keepAliveTimeout",
    );
  } finally {
    await bridge.stop();
  }

  assert.equal(
    isInternalPiMcpToolCall(
      { name: "read_file", args: { Path: "C:\\Users\\dev\\.gemini\\MCP\\PI.TEST\\read.json" } },
      "pi.test",
    ),
    true,
  );
  assert.equal(
    isInternalPiMcpToolCall(
      { name: "read_file", args: { Path: "/tmp/mcp/pixtest/read.json" } },
      "pi.test",
    ),
    false,
  );

  const autoApproveDir = mkdtempSync(join(tmpdir(), "acp-auto-approve-"));
  const autoApproveManager = new AcpSessionManager({
    clientOptions: {
      binary: process.execPath,
      args: ["-e", MOCK_ACP_SERVER],
      dangerouslySkipPermissions: true,
    },
  });
  try {
    await autoApproveManager.ensureSession({ cwd: autoApproveDir });
    assert.equal(autoApproveManager.getSnapshot().alive, true);
    assert.equal(
      autoApproveManager.getAliveClientForScopedTask(),
      undefined,
      "dangerouslySkipPermissions primary client must not be shared with least-privilege scoped tasks",
    );
  } finally {
    await autoApproveManager.shutdown();
    rmSync(autoApproveDir, { recursive: true, force: true });
  }
}

// 10. PiMcpToolBridge single-flight start, TCP disconnect rejection, keep-alive stop, and concurrent cold-start scoped tasks
{
  const bridge = new PiMcpToolBridge("pi");
  bridge.setTools([
    {
      name: "slow_tool",
      description: "Slow tool",
      parameters: { type: "object", properties: {} },
    },
  ]);
  const [urlA, urlB] = await Promise.all([bridge.start(), bridge.start()]);
  assert.equal(urlA, urlB, "concurrent bridge.start() must share a single bound HTTP server");

  const parsedUrl = new URL(urlA);
  const acpServer = bridge.toAcpMcpServer();
  const authHeader = acpServer && "headers" in acpServer ? (acpServer.headers[0]?.value ?? "") : "";
  let disconnectError: Error | undefined;
  let disconnectResolve!: () => void;
  const disconnectSeen = new Promise<void>((resolve) => {
    disconnectResolve = resolve;
  });

  bridge.setToolCallHandler((call) => {
    const originalReject = call.reject;
    call.reject = (err) => {
      disconnectError = err;
      originalReject(err);
      disconnectResolve();
    };
  });

  const abortReq = http.request({
    host: parsedUrl.hostname,
    port: Number(parsedUrl.port),
    path: parsedUrl.pathname,
    method: "POST",
    headers: {
      Authorization: authHeader,
      "Content-Type": "application/json",
    },
  });
  abortReq.on("error", () => {});
  abortReq.end(
    JSON.stringify({
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: { name: "slow_tool", arguments: {} },
    }),
  );

  await new Promise((resolve) => setTimeout(resolve, 60));
  abortReq.destroy();
  await Promise.race([
    disconnectSeen,
    new Promise<never>((_resolve, reject) =>
      setTimeout(() => reject(new Error("bridge did not reject pending tool call on TCP disconnect")), 1_000),
    ),
  ]);
  assert.match(disconnectError?.message ?? "", /disconnected/i);

  const keepAliveAgent = new http.Agent({ keepAlive: true });
  try {
    await new Promise<void>((resolve, reject) => {
      const pingReq = http.request(
        {
          host: parsedUrl.hostname,
          port: Number(parsedUrl.port),
          path: parsedUrl.pathname,
          method: "POST",
          agent: keepAliveAgent,
          headers: {
            Authorization: authHeader,
            "Content-Type": "application/json",
          },
        },
        (res) => {
          res.resume();
          res.on("end", () => resolve());
        },
      );
      pingReq.on("error", reject);
      pingReq.end(JSON.stringify({ jsonrpc: "2.0", id: 2, method: "ping", params: {} }));
    });

    const stopStartedAt = Date.now();
    await Promise.race([
      bridge.stop(),
      new Promise<never>((_resolve, reject) =>
        setTimeout(() => reject(new Error("bridge.stop() hung on idle keep-alive socket")), 1_000),
      ),
    ]);
    assert.ok(Date.now() - stopStartedAt < 500, "bridge.stop() must close immediately");
  } finally {
    keepAliveAgent.destroy();
    await bridge.stop();
  }

  // Concurrent cold-start runScopedAcpTask calls must serialize and create only one helper session.
  const raceDir = mkdtempSync(join(tmpdir(), "acp-scoped-race-"));
  const raceLogPath = join(raceDir, "events.jsonl");
  const readRaceEvents = () =>
    readFileSync(raceLogPath, "utf8")
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line) as { method: string; sessionId?: string; configId?: string; value?: string });

  const RACE_MOCK_SERVER = `
const fs = require("node:fs");
const logPath = process.env.ACP_RACE_LOG;
const log = (entry) => { if (logPath) fs.appendFileSync(logPath, JSON.stringify(entry) + "\\n"); };
let buf = "";
let sessionSeq = 0;
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");
process.stdin.on("data", (chunk) => {
  buf += chunk.toString("utf8");
  const lines = buf.split("\\n");
  buf = lines.pop() || "";
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.method === "initialize") {
      send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentInfo: { name: "Race Mock", version: "1.0.0" } } });
    } else if (msg.method === "session/new") {
      setTimeout(() => {
        sessionSeq += 1;
        const sid = "race-s-" + sessionSeq;
        log({ method: "session/new", sessionId: sid });
        send({
          jsonrpc: "2.0",
          id: msg.id,
          result: {
            sessionId: sid,
            configOptions: [
              { id: "model", category: "model", currentValue: "gemini-4-hydrogen", options: [{ value: "gemini-4-hydrogen" }] },
              { id: "thought_level", category: "thought_level", currentValue: "low", options: [{ value: "low" }, { value: "high" }] },
            ],
          },
        });
      }, 40);
    } else if (msg.method === "session/set_config_option") {
      log({ method: "session/set_config_option", sessionId: msg.params.sessionId, configId: msg.params.configId, value: msg.params.value });
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/close") {
      log({ method: "session/close", sessionId: msg.params.sessionId });
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/prompt") {
      const sid = msg.params.sessionId;
      const text = (msg.params.prompt || []).map((b) => b.text || "").join("");
      log({ method: "session/prompt", sessionId: sid });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId: sid,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok:" + text } },
        },
      });
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
    }
  }
});
`;

  const raceManager = new AcpSessionManager({
    clientOptions: {
      binary: process.execPath,
      args: ["-e", RACE_MOCK_SERVER],
      env: { ...process.env, ACP_RACE_LOG: raceLogPath },
    },
  });
  try {
    await raceManager.ensureSession({ cwd: raceDir });
    setSharedAcpTaskClientProvider(() => raceManager.getAliveClientForScopedTask());

    const [resA, resB] = await Promise.all([
      runScopedAcpTask({ prompt: "first", cwd: raceDir, allowedTools: new Set(["search_web"]) }),
      runScopedAcpTask({ prompt: "second", cwd: raceDir, allowedTools: new Set(["search_web"]) }),
    ]);
    assert.equal(resA.text, "ok:first");
    assert.equal(resB.text, "ok:second");

    const events = readRaceEvents();
    const helperSessions = events.filter((e) => e.method === "session/new");
    assert.equal(
      helperSessions.length,
      2,
      "1 primary session + exactly 1 serialized helper session for concurrent cold-start calls",
    );
    assert.equal(
      events.filter((e) => e.method === "session/set_config_option").length,
      0,
      "matching default model and thought_level must skip redundant set_config_option RPCs",
    );
  } finally {
    setSharedAcpTaskClientProvider(undefined);
    await shutdownScopedAcpHelper();
    await raceManager.shutdown();
    rmSync(raceDir, { recursive: true, force: true });
  }
}

// 16. OMP `role: "developer"` follow-up turns preserve live ACP session without replaying prior user prompt
{
  const devDir = mkdtempSync(join(tmpdir(), "acp-dev-role-"));
  const devLogPath = join(devDir, "events.jsonl");
  const readDevEvents = () =>
    readFileSync(devLogPath, "utf8")
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line) as { method: string; sessionId?: string; text?: string });

  const DEV_MOCK_SERVER = `
const fs = require("node:fs");
const logPath = process.env.ACP_DEV_LOG;
const log = (ev) => fs.appendFileSync(logPath, JSON.stringify(ev) + "\\n");
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");
let buf = "";
let sessionSeq = 0;

process.stdin.on("data", (chunk) => {
  buf += chunk.toString("utf8");
  const lines = buf.split("\\n");
  buf = lines.pop() || "";
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.method === "initialize") {
      send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1, agentInfo: { name: "Dev Mock", version: "1.0.0" } } });
    } else if (msg.method === "session/new") {
      sessionSeq += 1;
      const sid = "dev-s-" + sessionSeq;
      log({ method: "session/new", sessionId: sid });
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          sessionId: sid,
          configOptions: [
            { id: "model", category: "model", currentValue: "gemini-4-neon", options: [{ value: "gemini-4-neon" }] },
            { id: "thought_level", category: "thought_level", currentValue: "low", options: [{ value: "low" }] },
          ],
        },
      });
    } else if (msg.method === "session/close") {
      log({ method: "session/close", sessionId: msg.params.sessionId });
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/prompt") {
      const sid = msg.params.sessionId;
      const text = (msg.params.prompt || []).map((b) => b.text || "").join("\\n---\\n");
      log({ method: "session/prompt", sessionId: sid, text });
      send({
        jsonrpc: "2.0",
        method: "session/update",
        params: {
          sessionId: sid,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ack:" + text } },
        },
      });
      send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn" } });
    }
  }
});
`;

  const devManager = new AcpSessionManager({
    clientOptions: {
      binary: process.execPath,
      args: ["-e", DEV_MOCK_SERVER],
      env: { ...process.env, ACP_DEV_LOG: devLogPath },
    },
  });
  try {
    const devModel: Model<Api> = {
      id: "gemini-4-neon",
      name: "Gemini 4 Neon",
      api: ANTIGRAVITY_API,
      provider: "antigravity",
      baseUrl: "https://antigravity.google",
      reasoning: true,
      input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 1_000_000,
      maxTokens: 64_000,
    };

    const userMsg1 = { role: "user" as const, content: "implement optimization", timestamp: 1 };
    const s1 = streamAntigravityAcp(
      devModel,
      { messages: [userMsg1] },
      { sessionId: "pi-dev-main", reasoning: "low" },
      devManager,
      { cwd: devDir },
    );
    const r1 = await s1.result();
    assert.equal(r1.stopReason, "stop");

    // Turn 2: OMP appends a `role: "developer"` reminder after the assistant reply.
    const devMsg = {
      role: "developer",
      content: [{ type: "text", text: "<system-reminder>bg process notice</system-reminder>" }],
      timestamp: 2,
    } as unknown as Context["messages"][number];
    const s2 = streamAntigravityAcp(
      devModel,
      { messages: [userMsg1, r1, devMsg] },
      { sessionId: "pi-dev-main", reasoning: "low" },
      devManager,
      { cwd: devDir },
    );
    const r2 = await s2.result();
    assert.equal(r2.stopReason, "stop");

    // Turn 3: OMP appends consecutive `[developer, user]` messages in one turn.
    const devMsg2 = {
      role: "developer",
      content: "turn-3 reminder",
      timestamp: 3,
    } as unknown as Context["messages"][number];
    const userMsg2 = { role: "user" as const, content: "next question", timestamp: 4 };
    const s3 = streamAntigravityAcp(
      devModel,
      { messages: [userMsg1, r1, devMsg, r2, devMsg2, userMsg2] },
      { sessionId: "pi-dev-main", reasoning: "low" },
      devManager,
      { cwd: devDir },
    );
    const r3 = await s3.result();
    assert.equal(r3.stopReason, "stop");

    // Turn 4: Branching back to Turn 1 with `[developer, user']` must still detect historyShrank and reset.
    const s4 = streamAntigravityAcp(
      devModel,
      { messages: [devMsg2, { role: "user", content: "branched prompt", timestamp: 5 }] },
      { sessionId: "pi-dev-main", reasoning: "low" },
      devManager,
      { cwd: devDir },
    );
    const r4 = await s4.result();
    assert.equal(r4.stopReason, "stop");

    const events = readDevEvents();
    const sessions = events.filter((e) => e.method === "session/new");
    assert.equal(
      sessions.length,
      2,
      "turns 1-3 must reuse 1 ACP session; only turn 4 branch shrink should open a second session",
    );
    const prompts = events.filter((e) => e.method === "session/prompt");
    assert.equal(prompts.length, 4);
    assert.equal(prompts[0]?.sessionId, "dev-s-1");
    assert.equal(prompts[0]?.text, "implement optimization");
    assert.equal(prompts[1]?.sessionId, "dev-s-1");
    assert.equal(
      prompts[1]?.text,
      "<system-reminder>bg process notice</system-reminder>",
      "developer turn must forward developer text instead of replaying prior user prompt",
    );
    assert.equal(prompts[2]?.sessionId, "dev-s-1");
    assert.equal(
      prompts[2]?.text,
      "turn-3 reminder\n---\nnext question",
      "consecutive [developer, user] messages must be sent together in order",
    );
    assert.equal(prompts[3]?.sessionId, "dev-s-2");
    assert.equal(prompts[3]?.text, "turn-3 reminder\n---\nbranched prompt");

    // Verify `buildPriorContextHandoff` preserves prior developer messages.
    const handoff = buildPriorContextHandoff([userMsg1, r1, devMsg, r2, userMsg2], 4);
    assert.ok(handoff?.includes("[Developer]: <system-reminder>bg process notice</system-reminder>"));
  } finally {
    await devManager.shutdown();
    rmSync(devDir, { recursive: true, force: true });
  }
}

// 22. Persisted session recovery prefers `session/resume` (zero replay) with `-32601` fallback to `session/load`
{
  const RESUME_ACP_SERVER = `
const fs = require("node:fs");
const logFile = process.env.ACP_RESUME_LOG;
const mode = process.env.ACP_RESUME_MODE || "resume";
const log = (obj) => fs.appendFileSync(logFile, JSON.stringify(obj) + "\\n");
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");
let buf = "";
process.stdin.on("data", (chunk) => {
  buf += chunk.toString("utf8");
  const lines = buf.split("\\n");
  buf = lines.pop() || "";
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.method === "initialize") {
      send({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          protocolVersion: 1,
          agentCapabilities: {
            loadSession: true,
            sessionCapabilities: mode === "load-only" ? { load: {} } : { resume: {}, load: {} },
          },
        },
      });
    } else if (msg.method === "session/resume") {
      log({ method: "session/resume", sessionId: msg.params.sessionId, hasMeta: Boolean(msg.params._meta?.antigravity?.systemPrompt?.append) });
      if (mode === "resume-32601") {
        send({ jsonrpc: "2.0", id: msg.id, error: { code: -32601, message: "Method not found" } });
      } else {
        send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: msg.params.sessionId, configOptions: [] } });
      }
    } else if (msg.method === "session/load") {
      log({ method: "session/load", sessionId: msg.params.sessionId, hasMeta: Boolean(msg.params._meta?.antigravity?.systemPrompt?.append) });
      send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: msg.params.sessionId, configOptions: [] } });
    } else if (msg.method === "session/close") {
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    }
  }
});
`;
  const sampleTool: Tool = {
    name: "read",
    description: "Read file",
    parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
  };
  for (const mode of ["resume", "resume-32601", "load-only"] as const) {
    const dir = mkdtempSync(join(tmpdir(), `acp-resume-${mode}-`));
    const logFile = join(dir, "events.jsonl");
    const mgr = new AcpSessionManager({
      clientOptions: {
        binary: process.execPath,
        args: ["-e", RESUME_ACP_SERVER],
        env: { ...process.env, ACP_RESUME_LOG: logFile, ACP_RESUME_MODE: mode },
      },
    });
    try {
      const ensured = await mgr.ensureSession({
        cwd: dir,
        resumeSessionId: "persisted-s1",
        piTools: [sampleTool],
      });
      assert.equal(ensured.sessionId, "persisted-s1");
      assert.equal(ensured.isFresh, false);
      const events = readFileSync(logFile, "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l) as { method: string; sessionId: string; hasMeta: boolean });
      if (mode === "resume") {
        assert.deepEqual(
          events.map((e) => e.method),
          ["session/resume"],
          "must prefer session/resume without calling session/load",
        );
        assert.equal(
          events[0]?.hasMeta,
          false,
          "must not re-send systemPrompt.append _meta on session/resume (avoids duplicate prompt and cache bust)",
        );
      } else if (mode === "resume-32601") {
        assert.deepEqual(
          events.map((e) => e.method),
          ["session/resume", "session/load"],
          "must fall back to session/load on -32601 method-not-found",
        );
        assert.equal(events[1]?.hasMeta, false, "must not re-send _meta on fallback session/load");
      } else {
        assert.deepEqual(
          events.map((e) => e.method),
          ["session/load"],
          "must use session/load when resume capability is absent",
        );
        assert.equal(events[0]?.hasMeta, false, "must not re-send _meta on session/load");
      }
    } finally {
      await mgr.shutdown();
      rmSync(dir, { recursive: true, force: true });
    }
  }
}

// 23. Detached sink buffers trailing thinking/text chunks across tool handoff without loss
{
  const DETACHED_CHUNK_SERVER = `
const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");
let buf = "";
let piServer = null;
process.stdin.on("data", (chunk) => {
  buf += chunk.toString("utf8");
  const lines = buf.split("\\n");
  buf = lines.pop() || "";
  for (const line of lines) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (msg.method === "initialize") {
      send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1 } });
    } else if (msg.method === "session/new") {
      piServer = (msg.params.mcpServers || []).find((s) => s.name === "pi");
      send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "detach-s1", configOptions: [] } });
    } else if (msg.method === "session/close") {
      send({ jsonrpc: "2.0", id: msg.id, result: {} });
    } else if (msg.method === "session/prompt") {
      const promptId = msg.id;
      const sid = msg.params.sessionId;
      const headers = { "Content-Type": "application/json" };
      for (const h of piServer.headers || []) headers[h.name] = h.value;
      const toolReq = fetch(piServer.url, {
        method: "POST",
        headers,
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 1,
          method: "tools/call",
          params: { name: "ping", arguments: {} },
        }),
      });
      // Emit thinking + text chunks while the HTTP tools/call is suspended and
      // the primary sink is detached waiting for Pi to execute the tool.
      setTimeout(() => {
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: {
            sessionId: sid,
            update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "buffered-thought" } },
          },
        });
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: {
            sessionId: sid,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "buffered-prefix:" } },
          },
        });
      }, 25);
      toolReq.then(async (res) => {
        await res.json();
        send({
          jsonrpc: "2.0",
          method: "session/update",
          params: {
            sessionId: sid,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "after-tool" } },
          },
        });
        send({ jsonrpc: "2.0", id: promptId, result: { stopReason: "end_turn" } });
      });
    }
  }
});
`;
  const detachMgr = new AcpSessionManager({
    clientOptions: { binary: process.execPath, args: ["-e", DETACHED_CHUNK_SERVER] },
  });
  const pingTool: Tool = {
    name: "ping",
    description: "Ping",
    parameters: { type: "object", properties: {} },
  };
  try {
    const u1 = { role: "user" as const, content: "run ping", timestamp: 1 };
    const r1 = await streamAntigravityAcp(
      mockModel,
      { messages: [u1], tools: [pingTool] },
      { sessionId: "pi-detach" },
      detachMgr,
    ).result();
    assert.equal(r1.stopReason, "toolUse");
    const callBlock = r1.content.find((b) => b.type === "toolCall");
    assert.ok(callBlock && callBlock.type === "toolCall");

    // Wait long enough for the server's detached chunks to arrive before Case 1 attaches.
    await new Promise((resolve) => setTimeout(resolve, 60));

    const tr = {
      role: "toolResult" as const,
      toolCallId: callBlock.id,
      toolName: "ping",
      content: [{ type: "text" as const, text: "pong" }],
      isError: false,
      timestamp: 2,
    };
    const r2 = await streamAntigravityAcp(
      mockModel,
      { messages: [u1, r1, tr], tools: [pingTool] },
      { sessionId: "pi-detach" },
      detachMgr,
    ).result();
    assert.equal(r2.stopReason, "stop");
    const thought = r2.content.find((b) => b.type === "thinking");
    const text = r2.content.find((b) => b.type === "text");
    assert.equal(
      thought && thought.type === "thinking" ? thought.thinking : "",
      "buffered-thought",
      "thinking chunk emitted while sink was detached must be replayed on attachSink",
    );
    assert.equal(
      text && text.type === "text" ? text.text : "",
      "buffered-prefix:after-tool",
      "text chunk emitted while sink was detached must be replayed in order",
    );
  } finally {
    await detachMgr.shutdown();
  }
}

// 24. Compact Pi tool signature formatter preserves TypeBox JSON Schema `const` literals
{
  const literalTool: Tool = {
    name: "mode_tool",
    description: "Tool with TypeBox const unions",
    parameters: {
      type: "object",
      properties: {
        action: {
          anyOf: [
            { const: "start", type: "string" },
            { const: "stop", type: "string" },
          ],
        },
        version: { const: 2, type: "number" },
      },
      required: ["action"],
    },
  };
  const [sig] = formatCompactPiToolSignatures([literalTool]);
  assert.equal(sig, '- mode_tool({action:"start"|"stop", version?:2})');
}

console.log("acp stream, ui bridge & Pi MCP tool loop tests: passed");
