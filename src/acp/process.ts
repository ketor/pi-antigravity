import { spawn, type ChildProcess } from "node:child_process";
import { StringDecoder } from "node:string_decoder";
import { redactSecrets } from "../utils/security.js";
import { isRecord } from "../utils/util.js";
import {
  AcpRpcConnection,
  type AcpConfigOption,
  type AcpInitializeResult,
  type AcpPromptParams,
  type AcpPromptResult,
  type AcpRequestPermissionParams,
  type AcpRequestPermissionResult,
  type AcpSessionListParams,
  type AcpSessionListResult,
  type AcpSessionLoadParams,
  type AcpSessionLoadResult,
  type AcpSessionNewParams,
  type AcpSessionNewResult,
  type AcpSessionResumeParams,
  type AcpSessionResumeResult,
  type AcpSessionUpdateNotification,
} from "./protocol.js";
import { isAcpSandboxEnabled, resolveAcpAddDirs, resolveAgyBinary } from "./transport.js";

const DEFAULT_CLIENT_NAME = "pi-antigravity";
const DEFAULT_CLIENT_VERSION = "0.17.0";
const INITIALIZE_TIMEOUT_MS = 20_000;
const CONTROL_TIMEOUT_MS = 20_000;
const STOP_GRACE_MS = 3_000;
const MAX_STDERR_LINES = 40;

/**
 * Host bash-tool tracking variables injected by Oh My Pi when running shell
 * commands. Stripping them from default `agy` child environments prevents `agy`
 * (and any stdio MCP server daemons `agy` spawns) from being misattributed as
 * unregistered background jobs of an outer OMP session.
 */
const STRIPPED_HOST_JOB_ENV_VARS = [
  "OMP_BASH_SESSION",
  "PI_TOOL_CALL_ID",
  "PI_TOUCH_ID",
  "PI_TOUCH_SOCK",
  "PI_TOUCH_SYNC",
] as const;

export function buildAgyChildEnv(override?: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  if (override) return override;
  const env: NodeJS.ProcessEnv = { ...process.env };
  for (const key of STRIPPED_HOST_JOB_ENV_VARS) {
    delete env[key];
  }
  return env;
}

export type AcpClientOptions = {
  binary?: string;
  args?: string[];
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  sandbox?: boolean;
  dangerouslySkipPermissions?: boolean;
  addDirs?: string[];
  clientVersion?: string;
  onStderr?: (line: string) => void;
  onExit?: (info: { code: number | null; signal: NodeJS.Signals | null }) => void;
};

export type AcpPermissionHandler = (
  params: AcpRequestPermissionParams,
) => Promise<AcpRequestPermissionResult> | AcpRequestPermissionResult;

export type AcpSessionUpdateHandler = (notification: AcpSessionUpdateNotification) => void;

/**
 * Manages an `agy acp --stdio` child process and typed ACP JSON-RPC calls.
 */
export class AcpClient {
  private readonly options: AcpClientOptions;
  private child?: ChildProcess;
  private rpc?: AcpRpcConnection;
  private initResult?: AcpInitializeResult;
  private readonly stderrLines: string[] = [];
  private readonly updateListeners = new Set<AcpSessionUpdateHandler>();
  private permissionHandler?: AcpPermissionHandler;
  private startPromise?: Promise<AcpInitializeResult>;
  private resolvedBin?: string;

  constructor(options: AcpClientOptions = {}) {
    this.options = options;
  }

  get isAlive(): boolean {
    return (
      this.child !== undefined &&
      this.child.exitCode === null &&
      this.child.signalCode === null &&
      this.rpc !== undefined &&
      !this.rpc.isClosed
    );
  }

  get binaryPath(): string | undefined {
    return this.resolvedBin;
  }

  get agentInfo(): AcpInitializeResult["agentInfo"] {
    return this.initResult?.agentInfo;
  }

  get agentCapabilities(): AcpInitializeResult["agentCapabilities"] {
    return this.initResult?.agentCapabilities;
  }

  get supportsSessionList(): boolean {
    const caps = this.initResult?.agentCapabilities;
    return Boolean(caps?.sessionCapabilities?.list ?? caps?.session_capabilities?.list);
  }

  get supportsSessionResume(): boolean {
    const caps = this.initResult?.agentCapabilities;
    return Boolean(caps?.sessionCapabilities?.resume ?? caps?.session_capabilities?.resume);
  }

  get dangerouslySkipPermissions(): boolean {
    return Boolean(this.options.dangerouslySkipPermissions);
  }

  get stderrTail(): string {
    return this.stderrLines.join("\n");
  }

  setPermissionHandler(handler: AcpPermissionHandler | undefined): void {
    this.permissionHandler = handler;
  }

  onSessionUpdate(handler: AcpSessionUpdateHandler): () => void {
    this.updateListeners.add(handler);
    return () => {
      this.updateListeners.delete(handler);
    };
  }

  async start(signal?: AbortSignal): Promise<AcpInitializeResult> {
    if (this.isAlive && this.initResult) {
      return this.initResult;
    }
    if (this.startPromise) {
      return this.startPromise;
    }

    this.startPromise = this.spawnAndInitialize(signal).finally(() => {
      this.startPromise = undefined;
    });
    return this.startPromise;
  }

  async newSession(
    params: AcpSessionNewParams,
    signal?: AbortSignal,
  ): Promise<AcpSessionNewResult> {
    const rpc = this.requireRpc();
    return rpc.request<AcpSessionNewResult>("session/new", params, {
      signal,
      timeoutMs: CONTROL_TIMEOUT_MS,
    });
  }

  async loadSession(
    params: AcpSessionLoadParams,
    signal?: AbortSignal,
  ): Promise<AcpSessionLoadResult> {
    const rpc = this.requireRpc();
    return rpc.request<AcpSessionLoadResult>("session/load", params, {
      signal,
      timeoutMs: CONTROL_TIMEOUT_MS,
    });
  }

  async resumeSession(
    params: AcpSessionResumeParams,
    signal?: AbortSignal,
  ): Promise<AcpSessionResumeResult> {
    const rpc = this.requireRpc();
    return rpc.request<AcpSessionResumeResult>("session/resume", params, {
      signal,
      timeoutMs: CONTROL_TIMEOUT_MS,
    });
  }

  async listSessions(
    params: AcpSessionListParams = {},
    signal?: AbortSignal,
  ): Promise<AcpSessionListResult> {
    const rpc = this.requireRpc();
    return rpc.request<AcpSessionListResult>("session/list", params, {
      signal,
      timeoutMs: CONTROL_TIMEOUT_MS,
    });
  }

  async setConfigOption(
    sessionId: string,
    configId: string,
    value: string,
    signal?: AbortSignal,
  ): Promise<{ configOptions?: AcpConfigOption[] }> {
    const rpc = this.requireRpc();
    return rpc.request<{ configOptions?: AcpConfigOption[] }>(
      "session/set_config_option",
      { sessionId, configId, value },
      { signal, timeoutMs: CONTROL_TIMEOUT_MS },
    );
  }

  async setMode(sessionId: string, modeId: string, signal?: AbortSignal): Promise<void> {
    const rpc = this.requireRpc();
    await rpc.request(
      "session/set_mode",
      { sessionId, modeId },
      { signal, timeoutMs: CONTROL_TIMEOUT_MS },
    );
  }

  async setModel(sessionId: string, modelId: string, signal?: AbortSignal): Promise<void> {
    const rpc = this.requireRpc();
    await rpc.request(
      "session/set_model",
      { sessionId, modelId },
      { signal, timeoutMs: CONTROL_TIMEOUT_MS },
    );
  }

  async prompt(params: AcpPromptParams, signal?: AbortSignal): Promise<AcpPromptResult> {
    const rpc = this.requireRpc();
    return rpc.request<AcpPromptResult>("session/prompt", params, { signal });
  }

  cancel(sessionId: string): void {
    if (!this.rpc || this.rpc.isClosed) return;
    this.rpc.notify("session/cancel", { sessionId });
  }

  async closeSession(sessionId: string): Promise<void> {
    if (!this.rpc || this.rpc.isClosed) return;
    try {
      await this.rpc.request("session/close", { sessionId }, { timeoutMs: 3_000 });
    } catch {
      // Best-effort close; older or exiting servers may ignore or reject.
    }
  }

  async stop(): Promise<void> {
    const child = this.child;
    const rpc = this.rpc;
    this.child = undefined;
    this.rpc = undefined;
    this.initResult = undefined;

    rpc?.close(new Error("ACP client stopped"));

    if (!child || child.exitCode !== null || child.signalCode !== null) {
      return;
    }

    await new Promise<void>((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        clearTimeout(killTimer);
        child.off("exit", done);
        child.off("close", done);
        resolve();
      };
      child.once("exit", done);
      child.once("close", done);
      try {
        child.stdin?.end();
        child.kill("SIGTERM");
      } catch {
        done();
        return;
      }
      const killTimer = setTimeout(() => {
        try {
          child.kill("SIGKILL");
        } catch {
          // Already gone.
        }
        done();
      }, STOP_GRACE_MS);
    });
  }

  private requireRpc(): AcpRpcConnection {
    if (!this.rpc || !this.isAlive) {
      throw new Error("Antigravity ACP server is not running");
    }
    return this.rpc;
  }

  private async spawnAndInitialize(signal?: AbortSignal): Promise<AcpInitializeResult> {
    const binary = this.options.binary ?? resolveAgyBinary();
    if (!binary) {
      throw new Error(
        "Official `agy` CLI not found on PATH. Install Antigravity CLI (`agy`) and run `agy login`, or set ANTIGRAVITY_ACP_BIN.",
      );
    }
    this.resolvedBin = binary;

    const args = this.options.args ? [...this.options.args] : ["acp", "--stdio"];
    if (!this.options.args) {
      if (this.options.sandbox ?? isAcpSandboxEnabled()) {
        args.push("--sandbox");
      }
      if (this.options.dangerouslySkipPermissions) {
        args.push("--dangerously-skip-permissions");
      }
      for (const dir of this.options.addDirs ?? resolveAcpAddDirs()) {
        args.push("--add-dir", dir);
      }
    }

    const child = spawn(binary, args, {
      cwd: this.options.cwd || process.cwd(),
      env: buildAgyChildEnv(this.options.env),
      stdio: ["pipe", "pipe", "pipe"],
    });

    if (!child.stdin || !child.stdout || !child.stderr) {
      child.kill("SIGKILL");
      throw new Error("Failed to open stdio pipes for Antigravity ACP server");
    }

    this.child = child;
    this.stderrLines.length = 0;

    const stderrDecoder = new StringDecoder("utf8");
    let stderrBuf = "";
    const pushStderrLine = (rawLine: string) => {
      const line = redactSecrets(rawLine.replace(/\r$/, ""));
      if (line.trim()) {
        this.stderrLines.push(line);
        if (this.stderrLines.length > MAX_STDERR_LINES) {
          this.stderrLines.shift();
        }
        this.options.onStderr?.(line);
      }
    };
    child.stderr.on("data", (chunk: Buffer | string) => {
      stderrBuf += typeof chunk === "string" ? chunk : stderrDecoder.write(chunk);
      let start = 0;
      let nl = stderrBuf.indexOf("\n", start);
      while (nl !== -1) {
        pushStderrLine(stderrBuf.slice(start, nl));
        start = nl + 1;
        nl = stderrBuf.indexOf("\n", start);
      }
      if (start > 0) {
        stderrBuf = stderrBuf.slice(start);
      }
    });
    child.stderr.on("end", () => {
      const tail = stderrBuf + stderrDecoder.end();
      stderrBuf = "";
      if (tail) pushStderrLine(tail);
    });

    const rpc = new AcpRpcConnection(child.stdout, child.stdin, {
      onMalformedLine: (line) => {
        const sanitized = redactSecrets(line);
        this.stderrLines.push(`[stdout-non-json] ${sanitized}`);
        if (this.stderrLines.length > MAX_STDERR_LINES) {
          this.stderrLines.shift();
        }
      },
    });
    this.rpc = rpc;

    rpc.onNotification("session/update", (params) => {
      if (!isRecord(params) || typeof params.sessionId !== "string" || !isRecord(params.update)) {
        return;
      }
      const notification: AcpSessionUpdateNotification = {
        sessionId: params.sessionId,
        update: params.update as AcpSessionUpdateNotification["update"],
      };
      for (const listener of this.updateListeners) {
        listener(notification);
      }
    });

    rpc.onRequest("session/request_permission", async (params) => {
      if (!isRecord(params) || typeof params.sessionId !== "string") {
        return { outcome: { outcome: "cancelled" } } satisfies AcpRequestPermissionResult;
      }
      const typed = params as AcpRequestPermissionParams;
      if (!this.permissionHandler) {
        return { outcome: { outcome: "cancelled" } } satisfies AcpRequestPermissionResult;
      }
      return this.permissionHandler(typed);
    });

    const spawnErrorPromise = new Promise<never>((_resolve, reject) => {
      child.once("error", (err) => {
        rpc.close(err);
        reject(new Error(`Failed to start Antigravity ACP (${binary}): ${err.message}`));
      });
    });

    child.once("exit", (code, sig) => {
      const detail = this.stderrTail
        ? `: ${this.stderrTail.split("\n").slice(-3).join(" | ")}`
        : "";
      const exitError = new Error(
        `Antigravity ACP exited (code=${code ?? "null"}, signal=${sig ?? "null"})${detail}`,
      );
      if (this.child === child) {
        this.child = undefined;
        this.initResult = undefined;
      }
      rpc.close(exitError);
      this.options.onExit?.({ code, signal: sig });
    });

    try {
      const initResult = await Promise.race([
        rpc.request<AcpInitializeResult>(
          "initialize",
          {
            protocolVersion: 1,
            clientCapabilities: {
              fs: { readTextFile: false, writeTextFile: false },
              terminal: false,
            },
            clientInfo: {
              name: DEFAULT_CLIENT_NAME,
              version: this.options.clientVersion ?? DEFAULT_CLIENT_VERSION,
            },
          },
          { signal, timeoutMs: INITIALIZE_TIMEOUT_MS },
        ),
        spawnErrorPromise,
      ]);
      this.initResult = initResult;
      return initResult;
    } catch (error) {
      await this.stop();
      throw error;
    }
  }
}
