import { randomBytes, timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { JsonObject, Tool } from "@earendil-works/pi-ai";
import { isRecord } from "../utils/util.js";
import type { AcpMcpServer } from "./protocol.js";

export type McpToolCallResult = {
  content: Array<
    { type: "text"; text: string } | { type: "image"; data: string; mimeType: string }
  >;
  isError?: boolean;
};

export type IncomingPiToolCall = {
  id: string;
  name: string;
  arguments: JsonObject;
  resolve: (result: McpToolCallResult) => void;
  reject: (error: Error) => void;
};

export type PiToolCallHandler = (call: IncomingPiToolCall) => void;

const MAX_BODY_BYTES = 2 * 1024 * 1024;
const DEFAULT_TOOL_CALL_TIMEOUT_MS = 10 * 60 * 1000;
const MCP_BRIDGE_KEEP_ALIVE_TIMEOUT_MS = 60_000;
const MCP_BRIDGE_HEADERS_TIMEOUT_MS = 65_000;

function safeTokenEquals(expected: string, actual: string): boolean {
  const a = Buffer.from(expected, "utf8");
  const b = Buffer.from(actual, "utf8");
  if (a.length !== b.length) return false;
  return timingSafeEqual(a, b);
}

function readJsonBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    req.on("data", (chunk: Buffer | string) => {
      const buf = typeof chunk === "string" ? Buffer.from(chunk, "utf8") : chunk;
      total += buf.byteLength;
      if (total > MAX_BODY_BYTES) {
        reject(new Error("MCP request body too large"));
        req.destroy();
        return;
      }
      chunks.push(buf);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

function toJsonSchema(parameters: unknown): Record<string, unknown> {
  if (isRecord(parameters)) {
    const schema: Record<string, unknown> = { ...parameters };
    if (!schema.type) schema.type = "object";
    if (!isRecord(schema.properties)) schema.properties = {};
    return schema;
  }
  return { type: "object", properties: {} };
}

/**
 * Local loopback-only HTTP MCP server that exposes Pi's active tools to `agy acp`.
 *
 * When `agy acp` invokes a Pi tool via `tools/call`, the HTTP response suspends
 * until Pi's own native `AgentLoop` executes the tool (rendering native Pi tool
 * boxes, running Pi hooks/permissions, and producing a real `toolResult`), which
 * then resolves the suspended MCP response back to `agy acp`.
 */
export class PiMcpToolBridge {
  private readonly serverName: string;
  private readonly token: string;
  private server?: Server;
  private port?: number;
  private startPromise?: Promise<string>;
  private tools: Tool[] = [];
  private callHandler?: PiToolCallHandler;
  private nextCallSeq = 1;
  private readonly pendingCalls = new Map<string, IncomingPiToolCall>();

  constructor(serverName = "pi") {
    this.serverName = serverName;
    this.token = randomBytes(24).toString("hex");
  }

  get name(): string {
    return this.serverName;
  }

  get isRunning(): boolean {
    return this.server !== undefined && this.port !== undefined;
  }

  get url(): string | undefined {
    return this.port !== undefined ? `http://127.0.0.1:${this.port}/mcp` : undefined;
  }

  get currentTools(): readonly Tool[] {
    return this.tools;
  }

  setTools(tools: readonly Tool[]): void {
    this.tools = [...tools];
  }

  setToolCallHandler(handler: PiToolCallHandler | undefined): void {
    this.callHandler = handler;
  }

  toAcpMcpServer(): AcpMcpServer | undefined {
    const url = this.url;
    if (!url) return undefined;
    return {
      type: "http",
      name: this.serverName,
      url,
      headers: [{ name: "Authorization", value: `Bearer ${this.token}` }],
    };
  }

  async start(): Promise<string> {
    if (this.server && this.port !== undefined) {
      return `http://127.0.0.1:${this.port}/mcp`;
    }
    if (this.startPromise) {
      return this.startPromise;
    }

    const startPromise = (async () => {
      const server = createServer((req, res) => {
        void this.handleHttpRequest(req, res);
      });
      // Long-running Pi tools (up to DEFAULT_TOOL_CALL_TIMEOUT_MS = 10 min) exceed
      // Node/Bun's default 5-minute requestTimeout, and default 5s keepAliveTimeout
      // drops loopback connections between LLM turns.
      server.requestTimeout = 0;
      server.keepAliveTimeout = MCP_BRIDGE_KEEP_ALIVE_TIMEOUT_MS;
      server.headersTimeout = MCP_BRIDGE_HEADERS_TIMEOUT_MS;

      await new Promise<void>((resolve, reject) => {
        server.once("error", reject);
        server.listen(0, "127.0.0.1", () => {
          server.off("error", reject);
          resolve();
        });
      });

      const address = server.address();
      if (!address || typeof address === "string") {
        server.close();
        throw new Error("Failed to bind loopback port for Pi MCP tool bridge");
      }

      this.server = server;
      this.port = address.port;
      return `http://127.0.0.1:${this.port}/mcp`;
    })().finally(() => {
      if (this.startPromise === startPromise) {
        this.startPromise = undefined;
      }
    });

    this.startPromise = startPromise;
    return startPromise;
  }

  /**
   * Reject all suspended `tools/call` HTTP requests (e.g. on abort or shutdown).
   */
  rejectAllPending(reason: Error): void {
    for (const [id, pending] of this.pendingCalls) {
      this.pendingCalls.delete(id);
      pending.reject(reason);
    }
  }

  async stop(): Promise<void> {
    if (this.startPromise) {
      await this.startPromise.catch(() => {});
    }
    this.rejectAllPending(new Error("Pi MCP tool bridge stopped"));
    const server = this.server;
    this.server = undefined;
    this.port = undefined;
    if (!server) return;
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
      server.closeIdleConnections?.();
      server.closeAllConnections?.();
    });
  }

  private async handleHttpRequest(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const authHeader = req.headers.authorization;
    const expected = `Bearer ${this.token}`;
    if (typeof authHeader !== "string" || !safeTokenEquals(expected, authHeader)) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "Unauthorized" }));
      return;
    }

    if (req.method === "GET") {
      // Streamable HTTP SSE channel is optional; 405 signals POST-only JSON-RPC.
      res.writeHead(405).end();
      return;
    }

    if (req.method === "DELETE") {
      res.writeHead(200).end();
      return;
    }

    if (req.method !== "POST") {
      res.writeHead(405).end();
      return;
    }

    let rawBody: string;
    try {
      rawBody = await readJsonBody(req);
    } catch (error) {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: error instanceof Error ? error.message : String(error) }));
      return;
    }

    let parsed: unknown;
    try {
      parsed = rawBody ? (JSON.parse(rawBody) as unknown) : {};
    } catch {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32700, message: "Parse error" },
        }),
      );
      return;
    }

    if (!isRecord(parsed)) {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32600, message: "Invalid request" },
        }),
      );
      return;
    }

    const id =
      typeof parsed.id === "number" || typeof parsed.id === "string" ? parsed.id : undefined;
    const method = typeof parsed.method === "string" ? parsed.method : "";
    const params = isRecord(parsed.params) ? parsed.params : {};

    // Notifications (no id) get 202 Accepted.
    if (id === undefined) {
      res.writeHead(202).end();
      return;
    }

    const sendResult = (result: unknown) => {
      if (res.writableEnded) return;
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ jsonrpc: "2.0", id, result }));
    };

    const sendError = (code: number, message: string) => {
      if (res.writableEnded) return;
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ jsonrpc: "2.0", id, error: { code, message } }));
    };

    if (method === "initialize") {
      const protocolVersion =
        typeof params.protocolVersion === "string" ? params.protocolVersion : "2025-03-26";
      sendResult({
        protocolVersion,
        capabilities: { tools: {} },
        serverInfo: { name: "pi-coding-agent-tools", version: "1.0.0" },
        instructions:
          'These are the user\'s native Pi Coding Agent tools. Always prefer calling these tools via call_mcp_tool(ServerName="pi") for file operations, shell commands, web search, URL reading, image generation, and custom extensions so Pi executes and renders them natively.',
      });
      return;
    }

    if (method === "ping" || method === "server/discover") {
      sendResult({});
      return;
    }

    if (method === "tools/list") {
      sendResult({
        tools: this.tools.map((tool) => ({
          name: tool.name,
          description: tool.description || `Pi tool: ${tool.name}`,
          inputSchema: toJsonSchema(tool.parameters),
        })),
      });
      return;
    }

    if (method === "tools/call") {
      const toolName = typeof params.name === "string" ? params.name : "";
      const args = (isRecord(params.arguments) ? params.arguments : {}) as JsonObject;
      if (!toolName) {
        sendError(-32602, "Missing tool name");
        return;
      }
      if (!this.callHandler) {
        sendResult({
          content: [{ type: "text", text: `Pi tool bridge is not active for "${toolName}".` }],
          isError: true,
        });
        return;
      }

      const callId = `pi_acp_call_${this.nextCallSeq++}`;
      try {
        const result = await new Promise<McpToolCallResult>((resolve, reject) => {
          const cleanup = () => {
            clearTimeout(timer);
            res.off("close", onResponseClose);
            this.pendingCalls.delete(callId);
          };

          const onResponseClose = () => {
            if (!res.writableEnded && this.pendingCalls.has(callId)) {
              entry.reject(new Error(`ACP client disconnected during Pi tool "${toolName}"`));
            }
          };

          const timer = setTimeout(() => {
            cleanup();
            reject(new Error(`Pi tool "${toolName}" timed out`));
          }, DEFAULT_TOOL_CALL_TIMEOUT_MS);

          const entry: IncomingPiToolCall = {
            id: callId,
            name: toolName,
            arguments: args,
            resolve: (val) => {
              cleanup();
              resolve(val);
            },
            reject: (err) => {
              cleanup();
              reject(err);
            },
          };

          if (res.destroyed && !res.writableEnded) {
            entry.reject(new Error(`ACP client disconnected during Pi tool "${toolName}"`));
            return;
          }

          res.once("close", onResponseClose);

          this.pendingCalls.set(callId, entry);
          this.callHandler?.(entry);
        });
        sendResult(result);
      } catch (error) {
        sendResult({
          content: [
            {
              type: "text",
              text: error instanceof Error ? error.message : String(error),
            },
          ],
          isError: true,
        });
      }
      return;
    }

    sendError(-32601, `Unsupported MCP method: ${method}`);
  }
}

/**
 * Pi tools that would otherwise spawn a redundant nested `agy acp` session when
 * `agy acp` is already the active model (since `agy` has `search_web` and
 * `image-generator` built in directly).
 */
export const ACP_NATIVE_EQUIVALENT_PI_TOOLS = new Set(["google_search", "generate_image"]);

/**
 * Filter Pi tools for the `pi` MCP bridge, omitting tools that `agy acp` already
 * handles natively so we avoid nested ACP sessions and extra token overhead.
 */
export function filterPiToolsForAcpBridge(tools: readonly Tool[]): Tool[] {
  return tools.filter((tool) => !ACP_NATIVE_EQUIVALENT_PI_TOOLS.has(tool.name));
}

const MAX_COMPACT_ENUM_VALUES = 8;
const MAX_COMPACT_SCHEMA_FIELDS = 16;

function formatCompactSchemaType(schema: unknown, depth: number): string {
  if (!isRecord(schema)) return "any";

  if (
    typeof schema.const === "string" ||
    typeof schema.const === "number" ||
    typeof schema.const === "boolean"
  ) {
    return JSON.stringify(schema.const);
  }

  if (Array.isArray(schema.enum) && schema.enum.length > 0) {
    const primitives = schema.enum.filter(
      (v): v is string | number | boolean =>
        typeof v === "string" || typeof v === "number" || typeof v === "boolean",
    );
    if (primitives.length === schema.enum.length && primitives.length <= MAX_COMPACT_ENUM_VALUES) {
      return primitives.map((v) => JSON.stringify(v)).join("|");
    }
  }

  const union = Array.isArray(schema.anyOf)
    ? schema.anyOf
    : Array.isArray(schema.oneOf)
      ? schema.oneOf
      : undefined;
  if (union && union.length > 0) {
    const parts = union.map((branch) => formatCompactSchemaType(branch, depth));
    return [...new Set(parts)].join("|");
  }

  if (Array.isArray(schema.type)) {
    const types = schema.type.filter((t): t is string => typeof t === "string");
    return types.length > 0 ? types.join("|") : "any";
  }

  if (schema.type === "array") {
    const itemType = schema.items ? formatCompactSchemaType(schema.items, depth) : "any";
    return itemType.includes("|") ? `(${itemType})[]` : `${itemType}[]`;
  }

  if (schema.type === "object" && isRecord(schema.properties) && depth < 1) {
    return formatCompactObjectParams(schema, depth + 1);
  }

  return typeof schema.type === "string" ? schema.type : "any";
}

function formatCompactObjectParams(schema: unknown, depth = 0): string {
  if (!isRecord(schema) || !isRecord(schema.properties)) return "{}";
  const req = new Set(
    Array.isArray(schema.required)
      ? schema.required.filter((k): k is string => typeof k === "string")
      : [],
  );
  const entries = Object.entries(schema.properties);
  const shown = entries.slice(0, MAX_COMPACT_SCHEMA_FIELDS).map(([key, prop]) => {
    const opt = req.has(key) ? "" : "?";
    return `${key}${opt}:${formatCompactSchemaType(prop, depth)}`;
  });
  if (entries.length > MAX_COMPACT_SCHEMA_FIELDS) {
    shown.push("...");
  }
  return `{${shown.join(", ")}}`;
}

/**
 * Format compact parameter signatures for Pi MCP tools so `agy acp` can invoke
 * lazy-loaded `pi` tools on the first turn without spending an extra LLM
 * round-trip reading `<appDataDir>/mcp/pi/*.json`.
 */
export function formatCompactPiToolSignatures(tools: readonly Tool[]): string[] {
  return tools.map((tool) => `- ${tool.name}(${formatCompactObjectParams(tool.parameters)})`);
}

/**
 * Build the `_meta.antigravity.systemPrompt.append` text that instructs `agy acp`
 * to execute coding/URL/custom tasks through Pi's native tools on the `pi`
 * MCP server, while using its built-in `search_web` and `image-generator` directly
 * to avoid nested ACP session token overhead.
 */
export function buildPiToolsSystemPromptAppend(tools: readonly Tool[]): string | undefined {
  const bridged = filterPiToolsForAcpBridge(tools);
  if (bridged.length === 0) return undefined;
  const names = bridged.map((t) => t.name);
  const signatures = formatCompactPiToolSignatures(bridged);
  return [
    "You are running inside Pi Coding Agent.",
    `Pi provides its native tools on the MCP server named "pi": ${names.join(", ")}.`,
    'ALWAYS prefer calling these Pi tools via `call_mcp_tool` with `ServerName: "pi"` instead of your built-in file or shell tools whenever a matching Pi tool is available (for example, use Pi `read`, `write`, `edit`, `bash`, `grep`, `find`, `ls`, `read_url_content`).',
    "Pi MCP tool parameter signatures (call directly via `call_mcp_tool` without reading `mcp/pi/*.json` first unless you need full JSON Schema details):",
    ...signatures,
    "For web search and image generation, use your own built-in `search_web` tool and `image-generator` subagent directly instead of spawning nested MCP calls.",
    "This ensures Pi executes coding tools natively with the user's extensions, hooks, diffs, and UI without extra session overhead.",
  ].join("\n");
}
