import type { Tool } from "@earendil-works/pi-ai";
import type { RegisteredMcpServer } from "@earendil-works/pi-coding-agent";
import { getAntigravityRequestModelId } from "../models/models.js";
import { isRecord } from "../utils/util.js";
import {
  buildCatalogFromAcpModels,
  discoverAcpModels,
  type AcpDiscoveredModels,
} from "./catalog.js";
import {
  PiMcpToolBridge,
  buildPiToolsSystemPromptAppend,
  filterPiToolsForAcpBridge,
  type IncomingPiToolCall,
} from "./mcp-bridge.js";
import { AcpClient, type AcpClientOptions, type AcpSessionUpdateHandler } from "./process.js";
import {
  AcpRpcError,
  type AcpConfigOption,
  type AcpMcpServer,
  type AcpModelInfo,
  type AcpRequestPermissionParams,
  type AcpRequestPermissionResult,
  type AcpSessionUpdateNotification,
} from "./protocol.js";
import {
  isAcpAutoApproveEnabled,
  isAgyAvailable,
  resolveAcpInitialMode,
  type AcpMode,
} from "./transport.js";
import { AcpUiBridge } from "./ui.js";

export type AcpAvailableCommand = {
  name: string;
  description?: string;
};

export type AcpSessionSnapshot = {
  alive: boolean;
  binaryPath?: string;
  agentVersion?: string;
  sessionId?: string;
  cwd?: string;
  mode: AcpMode;
  autoApprove: boolean;
  modelId?: string;
  thoughtLevel?: string;
  tierName?: string;
  availableModels: AcpModelInfo[];
  availableCommands: AcpAvailableCommand[];
  piToolsBridged: number;
};

export type EphemeralAcpSession = {
  client: AcpClient;
  sessionId: string;
  availableModels: AcpModelInfo[];
  configOptions: AcpConfigOption[];
};

/**
 * In-flight ACP `session/prompt` turn that may span multiple Pi `streamSimple`
 * invocations as `agy acp` calls Pi tools via the local `pi` MCP bridge.
 */
export type ActiveAcpTurnController = {
  sessionId: string;
  suspendedCalls: Map<string, IncomingPiToolCall>;
  cancel: (reason?: string) => void;
  attachSink: (sink: ActiveAcpTurnSink) => void;
  detachSink: () => void;
};

export type ActiveAcpTurnSink = {
  onThinking: (delta: string) => void;
  onText: (delta: string) => void;
  onToolBatch: (calls: IncomingPiToolCall[]) => void;
  onPromptDone: (result: {
    stopReason?: string;
    usage?: {
      inputTokens?: number;
      outputTokens?: number;
      cachedReadTokens?: number;
      cachedWriteTokens?: number;
      thoughtTokens?: number;
      totalTokens?: number;
    };
    contextTokens?: number;
  }) => void;
  onPromptError: (error: Error, aborted: boolean) => void;
};

/**
 * Convert Pi registered MCP servers to the ACP `mcpServers` schema supported by `agy acp`.
 */
export function convertPiMcpServersToAcp(
  servers: readonly RegisteredMcpServer[] | undefined,
): AcpMcpServer[] {
  if (!servers || servers.length === 0) return [];
  const result: AcpMcpServer[] = [];
  for (const server of servers) {
    const name = server.name;
    const cfg: unknown = server.config;
    if (!isRecord(cfg)) continue;
    if (typeof cfg.command === "string" && cfg.command.trim()) {
      const args = Array.isArray(cfg.args)
        ? cfg.args.filter((a): a is string => typeof a === "string")
        : [];
      const envObj = isRecord(cfg.env) ? cfg.env : {};
      const env = Object.entries(envObj)
        .filter((entry): entry is [string, string] => typeof entry[1] === "string")
        .map(([k, v]) => ({ name: k, value: v }));
      result.push({ name, command: cfg.command, args, env });
      continue;
    }
    if (typeof cfg.url === "string" && /^https?:\/\//i.test(cfg.url)) {
      const headerObj = isRecord(cfg.headers) ? cfg.headers : {};
      const headers = Object.entries(headerObj)
        .filter((entry): entry is [string, string] => typeof entry[1] === "string")
        .map(([k, v]) => ({ name: k, value: v }));
      result.push({ type: "http", name, url: cfg.url, headers });
    }
  }
  return result;
}

function mapThinkingLevelToAcp(
  level: string | undefined,
  availableValues: readonly string[],
): string | undefined {
  if (!level || availableValues.length === 0) return undefined;
  const normalized = level.toLowerCase();
  if (availableValues.includes(normalized)) return normalized;
  const fallbackOrder: Record<string, string[]> = {
    off: ["low", "minimal", "medium"],
    minimal: ["low", "medium"],
    low: ["low", "medium"],
    medium: ["medium", "low", "high"],
    high: ["high", "medium", "xhigh"],
    xhigh: ["xhigh", "high", "medium"],
    max: ["xhigh", "high", "medium"],
  };
  const candidates = fallbackOrder[normalized] ?? [];
  return candidates.find((c) => availableValues.includes(c));
}

function stripThinkingSuffix(modelId: string): string {
  return modelId.replace(/-(?:extra-low|extra-high|xhigh|thinking|minimal|medium|high|low)$/, "");
}

function extractTierName(meta: unknown): string | undefined {
  if (!isRecord(meta)) return undefined;
  const agy = meta.antigravity;
  if (!isRecord(agy)) return undefined;
  const tier = agy.tier;
  if (!isRecord(tier)) return undefined;
  return typeof tier.name === "string" ? tier.name : undefined;
}

function pickAllowPermission(params: AcpRequestPermissionParams): AcpRequestPermissionResult {
  const options = params.options ?? [];
  const allow =
    options.find((o) => o.kind === "allow_once") ??
    options.find((o) => o.kind === "allow_always") ??
    options.find((o) => /\ballow\b|\bapprove\b|\byes\b/i.test(o.name));
  return allow
    ? { outcome: { outcome: "selected", optionId: allow.optionId } }
    : { outcome: { outcome: "cancelled" } };
}

/**
 * Check if an ACP tool call is an internal Pi MCP bridge step:
 * 1) `call_mcp_tool` targeting our local `pi` MCP server (Pi itself handles permissions), or
 * 2) `read_file` reading `agy`'s generated schema JSON under `.../mcp/pi/...`.
 */
export function isInternalPiMcpToolCall(
  toolCall:
    | {
        name?: string;
        title?: string;
        args?: unknown;
        rawInput?: unknown;
        locations?: Array<{ path?: string }>;
      }
    | undefined,
  bridgeServerName: string,
): boolean {
  if (!toolCall) return false;
  const name = (toolCall.name || "").toLowerCase();
  const input = isRecord(toolCall.args)
    ? toolCall.args
    : isRecord(toolCall.rawInput)
      ? toolCall.rawInput
      : undefined;

  if (name === "call_mcp_tool") {
    const serverName =
      typeof input?.ServerName === "string"
        ? input.ServerName
        : typeof input?.serverName === "string"
          ? input.serverName
          : undefined;
    if (serverName === bridgeServerName) return true;
  }

  if (name === "read_file") {
    const filePath =
      typeof input?.Path === "string"
        ? input.Path
        : typeof input?.path === "string"
          ? input.path
          : toolCall.locations?.[0]?.path;
    if (
      filePath &&
      filePath.replace(/\\/g, "/").toLowerCase().includes(`/mcp/${bridgeServerName.toLowerCase()}/`)
    ) {
      return true;
    }
  }

  return false;
}

/**
 * Coordinates the persistent `agy acp` process, local Pi MCP tool bridge,
 * ACP session state, model/thinking/mode synchronization, and Pi UI callbacks.
 */
export class AcpSessionManager {
  readonly ui = new AcpUiBridge();
  readonly mcpBridge = new PiMcpToolBridge("pi");
  private readonly clientFactory: (options: AcpClientOptions) => AcpClient;
  private readonly hasCustomClientFactory: boolean;
  private readonly clientOptions: AcpClientOptions;
  private readonly enablePiToolsBridge: boolean;
  private client?: AcpClient;
  private clientStartPromise?: Promise<AcpClient>;
  private backendWarmed = false;
  private prewarmPromise?: Promise<void>;
  private primaryPiSessionId?: string;
  private primaryTurnStarting = false;
  private sessionId?: string;
  private sessionCwd?: string;
  private bridgedToolsSignature = "";
  private mode: AcpMode;
  private autoApprove: boolean;
  private availableModels: AcpModelInfo[] = [];
  private availableCommands: AcpAvailableCommand[] = [];
  private configOptions: AcpConfigOption[] = [];
  private currentModelId?: string;
  private currentThoughtLevel?: string;
  private tierName?: string;
  private syncedUserTurns = 0;
  private activeTurnAbortSignal?: AbortSignal;
  private activeTurn?: ActiveAcpTurnController;
  private primaryTurnPending = false;
  private readonly ephemeralSessionIds = new Set<string>();
  private readonly scopedSessionAllowedTools = new Map<string, ReadonlySet<string>>();
  private unsubscribeUpdates?: () => void;
  private readonly externalUpdateListeners = new Set<AcpSessionUpdateHandler>();
  private getMcpServersFn?: () => readonly RegisteredMcpServer[];
  private onSessionIdChanged?: (sessionId: string, cwd: string) => void;

  constructor(options?: {
    clientOptions?: AcpClientOptions;
    clientFactory?: (options: AcpClientOptions) => AcpClient;
    mode?: AcpMode;
    autoApprove?: boolean;
    enablePiToolsBridge?: boolean;
  }) {
    this.clientOptions = options?.clientOptions ?? {};
    this.hasCustomClientFactory = options?.clientFactory !== undefined;
    this.clientFactory = options?.clientFactory ?? ((opts) => new AcpClient(opts));
    this.mode = options?.mode ?? resolveAcpInitialMode();
    this.autoApprove = options?.autoApprove ?? isAcpAutoApproveEnabled();
    this.enablePiToolsBridge = options?.enablePiToolsBridge ?? true;
  }

  setMcpServersProvider(fn: () => readonly RegisteredMcpServer[]): void {
    this.getMcpServersFn = fn;
  }

  setSessionPersistenceCallback(cb: (sessionId: string, cwd: string) => void): void {
    this.onSessionIdChanged = cb;
  }

  setActiveTurnSignal(signal: AbortSignal | undefined): void {
    this.activeTurnAbortSignal = signal;
  }

  getPrimaryPiSessionId(): string | undefined {
    return this.primaryPiSessionId;
  }

  setPrimaryPiSessionId(sessionId: string | undefined): void {
    const trimmed = typeof sessionId === "string" ? sessionId.trim() : "";
    this.primaryPiSessionId = trimmed || undefined;
  }

  markPrimaryTurnStarting(): void {
    this.primaryTurnStarting = true;
  }

  isPrimaryTurnStarting(): boolean {
    return this.primaryTurnStarting;
  }

  consumePrimaryTurnStarting(): boolean {
    const pending = this.primaryTurnStarting;
    this.primaryTurnStarting = false;
    return pending;
  }

  getActiveTurn(): ActiveAcpTurnController | undefined {
    return this.activeTurn;
  }

  setActiveTurn(turn: ActiveAcpTurnController | undefined): void {
    this.activeTurn = turn;
    if (turn) this.primaryTurnPending = false;
  }

  reservePrimaryTurn(): void {
    this.primaryTurnPending = true;
  }

  releasePrimaryTurn(): void {
    this.primaryTurnPending = false;
  }

  isPrimaryTurnPending(): boolean {
    return this.primaryTurnPending;
  }

  hasPrimaryTurnInProgress(): boolean {
    return this.primaryTurnPending || this.activeTurn !== undefined;
  }

  cancelActiveTurn(reason?: string): void {
    const turn = this.activeTurn;
    this.activeTurn = undefined;
    if (turn) {
      turn.cancel(reason);
    }
    this.mcpBridge.rejectAllPending(new Error(reason || "Antigravity ACP turn cancelled"));
  }

  get isAutoApprove(): boolean {
    return this.autoApprove;
  }

  setAutoApprove(enabled: boolean): void {
    this.autoApprove = enabled;
    this.updateStatusBadge();
  }

  get currentMode(): AcpMode {
    return this.mode;
  }

  get syncedTurnCount(): number {
    return this.syncedUserTurns;
  }

  markTurnSynced(userTurnCount: number): void {
    this.syncedUserTurns = userTurnCount;
  }

  getSnapshot(): AcpSessionSnapshot {
    return {
      alive: this.client?.isAlive ?? false,
      binaryPath: this.client?.binaryPath,
      agentVersion: this.client?.agentInfo?.version,
      sessionId: this.sessionId,
      cwd: this.sessionCwd,
      mode: this.mode,
      autoApprove: this.autoApprove,
      modelId: this.currentModelId,
      thoughtLevel: this.currentThoughtLevel,
      tierName: this.tierName,
      availableModels: [...this.availableModels],
      availableCommands: [...this.availableCommands],
      piToolsBridged: this.mcpBridge.currentTools.length,
    };
  }

  onSessionUpdate(handler: AcpSessionUpdateHandler): () => void {
    this.externalUpdateListeners.add(handler);
    return () => {
      this.externalUpdateListeners.delete(handler);
    };
  }

  /**
   * Warm the persistent `agy acp` process and its internal language-server
   * backend in the background via `session/list`, avoiding the ~3.5s cold boot
   * on the first user prompt without creating empty conversation files.
   */
  async prewarm(options?: { cwd?: string; signal?: AbortSignal }): Promise<void> {
    if (this.backendWarmed && this.client?.isAlive) {
      return;
    }
    if (this.prewarmPromise) {
      return this.prewarmPromise;
    }
    if (!this.hasCustomClientFactory && !this.clientOptions.binary && !isAgyAvailable()) {
      return;
    }

    const cwd = options?.cwd || this.ui.context?.cwd || process.cwd();
    const run = (async () => {
      const client = await this.ensureClient(cwd, options?.signal);
      if (client.supportsSessionList) {
        await client.listSessions({ cwd }, options?.signal);
        this.backendWarmed = true;
      }
    })().finally(() => {
      if (this.prewarmPromise === run) {
        this.prewarmPromise = undefined;
      }
    });

    this.prewarmPromise = run;
    return run;
  }

  /**
   * Discover available models, reusing the live `agy acp` process when active
   * (or when `allowStart` is set for an Antigravity session) so refreshes avoid
   * spawning a separate ~6s `agy models` process and double-booting the backend.
   */
  async discoverModels(options?: {
    cwd?: string;
    signal?: AbortSignal;
    force?: boolean;
    allowStart?: boolean;
  }): Promise<AcpDiscoveredModels> {
    const cwd = options?.cwd || this.ui.context?.cwd || process.cwd();
    if (!options?.force && this.client?.isAlive && this.availableModels.length > 0) {
      return {
        catalog: buildCatalogFromAcpModels(this.availableModels),
        rawModels: [...this.availableModels],
        configOptions: this.configOptions.length > 0 ? [...this.configOptions] : undefined,
        agentVersion: this.client.agentInfo?.version,
        tierName: this.tierName,
      };
    }

    if (this.client?.isAlive || options?.allowStart) {
      try {
        const client = await this.ensureClient(cwd, options?.signal);
        const created = await client.newSession({ cwd, mcpServers: [] }, options?.signal);
        this.ephemeralSessionIds.add(created.sessionId);
        try {
          const rawModels = created.models?.availableModels ?? [];
          if (rawModels.length > 0) {
            this.backendWarmed = true;
            this.availableModels = rawModels;
            const tier = extractTierName(created._meta);
            if (tier) this.tierName = tier;
            if (!this.sessionId && created.configOptions) {
              this.ingestConfigOptions(created.configOptions);
            }
            return {
              catalog: buildCatalogFromAcpModels(rawModels),
              rawModels,
              configOptions: created.configOptions,
              agentVersion: client.agentInfo?.version,
              tierName: tier ?? this.tierName,
            };
          }
        } finally {
          this.ephemeralSessionIds.delete(created.sessionId);
          await client.closeSession(created.sessionId);
        }
      } catch {
        if (options?.signal?.aborted) {
          throw new Error("Antigravity model discovery aborted");
        }
        // Fall through to standalone `agy models` discovery.
      }
    }

    return discoverAcpModels({
      binary: this.clientOptions.binary,
      cwd,
      signal: options?.signal,
    });
  }

  /**
   * Expose the already-running `AcpClient` for least-privilege scoped tasks
   * (`/antigravity.search`, `/antigravity.image`) with per-session tool allowlists
   * so they avoid spawning a duplicate `agy acp` process.
   */
  getAliveClientForScopedTask():
    | {
        client: AcpClient;
        setAllowedTools: (sessionId: string, tools: ReadonlySet<string> | undefined) => void;
      }
    | undefined {
    // Only share the primary client when `agy acp` still enforces client-side
    // `session/request_permission` callbacks; otherwise scoped tasks must use
    // an isolated least-privilege client.
    if (!this.client?.isAlive || this.client.dangerouslySkipPermissions) return undefined;
    return {
      client: this.client,
      setAllowedTools: (sessionId, tools) => {
        if (tools) {
          this.scopedSessionAllowedTools.set(sessionId, tools);
        } else {
          this.scopedSessionAllowedTools.delete(sessionId);
        }
      },
    };
  }

  async ensureSession(options: {
    cwd?: string;
    resumeSessionId?: string;
    piTools?: readonly Tool[];
    signal?: AbortSignal;
  }): Promise<{ client: AcpClient; sessionId: string; isFresh: boolean }> {
    const cwd = options.cwd || this.ui.context?.cwd || process.cwd();
    const piTools = this.enablePiToolsBridge
      ? filterPiToolsForAcpBridge(options.piTools ?? [])
      : [];
    const toolsSignature = piTools
      .map((t) => t.name)
      .sort()
      .join(",");

    let client: AcpClient;
    if (piTools.length > 0) {
      this.mcpBridge.setTools(piTools);
      [, client] = await Promise.all([
        this.mcpBridge.start(),
        this.ensureClient(cwd, options.signal),
      ]);
    } else {
      client = await this.ensureClient(cwd, options.signal);
    }

    // If a session was opened before Pi tools were available and tools are now present,
    // start a fresh session so `agy acp` discovers the `pi` MCP server.
    if (
      this.sessionId &&
      this.sessionCwd === cwd &&
      (this.bridgedToolsSignature === toolsSignature || piTools.length === 0)
    ) {
      if (!options.resumeSessionId || options.resumeSessionId === this.sessionId) {
        return { client, sessionId: this.sessionId, isFresh: false };
      }
    }

    const mcpServers = convertPiMcpServersToAcp(this.getMcpServersFn?.());
    if (piTools.length > 0) {
      const piServer = this.mcpBridge.toAcpMcpServer();
      if (piServer) {
        mcpServers.unshift(piServer);
      }
    }

    // Try resuming an existing persisted ACP session when requested.
    // Prefer `session/resume` over `session/load` when supported to avoid
    // replaying multi-megabyte conversation histories that Pi already holds.
    // Do NOT pass `_meta.antigravity.systemPrompt.append` on resume/load: `agy`
    // appends it additively to the persisted system prompt, duplicating the Pi
    // tools instructions on every restart and invalidating the prompt cache.
    if (options.resumeSessionId) {
      try {
        const resumeParams = {
          sessionId: options.resumeSessionId,
          cwd,
          mcpServers,
        };
        let loaded;
        if (client.supportsSessionResume) {
          try {
            loaded = await client.resumeSession(resumeParams, options.signal);
          } catch (resumeErr) {
            if (resumeErr instanceof AcpRpcError && resumeErr.code === -32601) {
              loaded = await client.loadSession(resumeParams, options.signal);
            } else {
              throw resumeErr;
            }
          }
        } else {
          loaded = await client.loadSession(resumeParams, options.signal);
        }
        this.sessionId = loaded.sessionId || options.resumeSessionId;
        this.sessionCwd = cwd;
        this.backendWarmed = true;
        this.bridgedToolsSignature = toolsSignature;
        this.ingestSessionMeta(loaded.models?.availableModels, loaded.configOptions, loaded._meta);
        if (loaded.modes?.currentModeId) {
          this.absorbServerMode(loaded.modes.currentModeId);
        }
        await this.applyModeToSession(client, this.sessionId, this.mode, options.signal);
        this.updateStatusBadge();
        return { client, sessionId: this.sessionId, isFresh: false };
      } catch {
        // Fall through and create a fresh session.
      }
    }

    const systemAppend = buildPiToolsSystemPromptAppend(piTools);
    const created = await client.newSession(
      {
        cwd,
        mcpServers,
        ...(systemAppend
          ? { _meta: { antigravity: { systemPrompt: { append: systemAppend } } } }
          : {}),
      },
      options.signal,
    );
    this.sessionId = created.sessionId;
    this.sessionCwd = cwd;
    this.backendWarmed = true;
    this.bridgedToolsSignature = toolsSignature;
    this.syncedUserTurns = 0;
    this.ingestSessionMeta(created.models?.availableModels, created.configOptions, created._meta);
    await this.applyModeToSession(client, this.sessionId, this.mode, options.signal);
    this.onSessionIdChanged?.(this.sessionId, cwd);
    this.updateStatusBadge();
    return { client, sessionId: this.sessionId, isFresh: true };
  }

  /**
   * Open an isolated, short-lived ACP session on the shared `agy acp` process
   * without disturbing the primary session's active turn, metadata, or UI state.
   */
  async openEphemeralSession(options: {
    cwd?: string;
    signal?: AbortSignal;
  }): Promise<EphemeralAcpSession> {
    const cwd = options.cwd || this.ui.context?.cwd || process.cwd();
    // Shared process startup must not be torn down by a short-lived side-turn timeout.
    const client = await this.ensureClient(cwd);
    const created = await client.newSession({ cwd, mcpServers: [] }, options.signal);
    this.ephemeralSessionIds.add(created.sessionId);
    return {
      client,
      sessionId: created.sessionId,
      availableModels: created.models?.availableModels ?? [],
      configOptions: created.configOptions ?? [],
    };
  }

  /**
   * Apply model and thinking level selection to an isolated ephemeral ACP session
   * without mutating the primary session's tracked configuration.
   */
  async syncEphemeralModelAndThinking(
    session: EphemeralAcpSession,
    options: {
      modelId: string;
      thinkingLevel?: string;
      signal?: AbortSignal;
    },
  ): Promise<string> {
    if (!session.client.isAlive) {
      return options.modelId;
    }

    let configOptions = [...session.configOptions];
    const modelOption = configOptions.find((opt) => opt.id === "model" || opt.category === "model");
    const thoughtOption = configOptions.find(
      (opt) => opt.id === "thought_level" || opt.category === "thought_level",
    );

    const baseId = stripThinkingSuffix(options.modelId);
    const modelChoices = (modelOption?.options ?? []).map((o) => o.value);

    if (modelOption && modelChoices.length > 0) {
      let resolvedModel = modelOption.currentValue;
      const targetModelValue = modelChoices.includes(options.modelId)
        ? options.modelId
        : modelChoices.includes(baseId)
          ? baseId
          : undefined;

      if (targetModelValue && targetModelValue !== resolvedModel) {
        const res = await session.client.setConfigOption(
          session.sessionId,
          modelOption.id,
          targetModelValue,
          options.signal,
        );
        if (res.configOptions?.length) configOptions = res.configOptions;
        resolvedModel = targetModelValue;
      }

      const refreshedThought = configOptions.find(
        (opt) => opt.id === "thought_level" || opt.category === "thought_level",
      );
      const thoughtValues = (refreshedThought?.options ?? thoughtOption?.options ?? []).map(
        (o) => o.value,
      );
      const mappedThought = mapThinkingLevelToAcp(options.thinkingLevel, thoughtValues);
      let resolvedThought = refreshedThought?.currentValue ?? thoughtOption?.currentValue;
      if (refreshedThought && mappedThought && mappedThought !== resolvedThought) {
        await session.client.setConfigOption(
          session.sessionId,
          refreshedThought.id,
          mappedThought,
          options.signal,
        );
        resolvedThought = mappedThought;
      }

      return resolvedThought
        ? `${resolvedModel ?? targetModelValue ?? options.modelId} (${resolvedThought})`
        : (resolvedModel ?? targetModelValue ?? options.modelId);
    }

    let targetRuntime = options.modelId;
    if (options.thinkingLevel) {
      try {
        targetRuntime = getAntigravityRequestModelId(options.modelId, options.thinkingLevel);
      } catch {
        targetRuntime = options.modelId;
      }
    }
    const availableIds = new Set(session.availableModels.map((m) => m.modelId));
    if (availableIds.size > 0 && !availableIds.has(targetRuntime)) {
      const matched = session.availableModels.find(
        (m) => m.modelId === options.modelId || m.modelId.startsWith(`${baseId}-`),
      );
      if (matched) targetRuntime = matched.modelId;
    }

    try {
      await session.client.setModel(session.sessionId, targetRuntime, options.signal);
    } catch {
      // Ignore if the server already has the requested model or rejects unknown aliases.
    }
    return targetRuntime;
  }

  async closeEphemeralSession(session: { client: AcpClient; sessionId: string }): Promise<void> {
    this.ephemeralSessionIds.delete(session.sessionId);
    if (session.client.isAlive) {
      await session.client.closeSession(session.sessionId);
    }
  }

  async syncModelAndThinking(options: {
    modelId: string;
    thinkingLevel?: string;
    signal?: AbortSignal;
  }): Promise<string> {
    if (!this.client?.isAlive || !this.sessionId) {
      return options.modelId;
    }

    const modelOption = this.configOptions.find(
      (opt) => opt.id === "model" || opt.category === "model",
    );
    const thoughtOption = this.configOptions.find(
      (opt) => opt.id === "thought_level" || opt.category === "thought_level",
    );

    const baseId = stripThinkingSuffix(options.modelId);
    const modelChoices = (modelOption?.options ?? []).map((o) => o.value);

    // Prefer ACP's structured `model` + `thought_level` config options when available.
    if (modelOption && modelChoices.length > 0) {
      const targetModelValue = modelChoices.includes(options.modelId)
        ? options.modelId
        : modelChoices.includes(baseId)
          ? baseId
          : undefined;

      if (targetModelValue && targetModelValue !== this.currentModelId) {
        const res = await this.client.setConfigOption(
          this.sessionId,
          modelOption.id,
          targetModelValue,
          options.signal,
        );
        if (res.configOptions?.length) this.ingestConfigOptions(res.configOptions);
        this.currentModelId = targetModelValue;
      }

      const refreshedThought = this.configOptions.find(
        (opt) => opt.id === "thought_level" || opt.category === "thought_level",
      );
      const thoughtValues = (refreshedThought?.options ?? thoughtOption?.options ?? []).map(
        (o) => o.value,
      );
      const mappedThought = mapThinkingLevelToAcp(options.thinkingLevel, thoughtValues);
      if (refreshedThought && mappedThought && mappedThought !== this.currentThoughtLevel) {
        const res = await this.client.setConfigOption(
          this.sessionId,
          refreshedThought.id,
          mappedThought,
          options.signal,
        );
        if (res.configOptions?.length) this.ingestConfigOptions(res.configOptions);
        this.currentThoughtLevel = mappedThought;
      }

      return this.currentThoughtLevel
        ? `${this.currentModelId ?? targetModelValue ?? options.modelId} (${this.currentThoughtLevel})`
        : (this.currentModelId ?? targetModelValue ?? options.modelId);
    }

    // Fallback to `session/set_model` with the runtime variant ID.
    let targetRuntime = options.modelId;
    if (options.thinkingLevel) {
      try {
        targetRuntime = getAntigravityRequestModelId(options.modelId, options.thinkingLevel);
      } catch {
        targetRuntime = options.modelId;
      }
    }
    const availableIds = new Set(this.availableModels.map((m) => m.modelId));
    if (availableIds.size > 0 && !availableIds.has(targetRuntime)) {
      const matched = this.availableModels.find(
        (m) => m.modelId === options.modelId || m.modelId.startsWith(`${baseId}-`),
      );
      if (matched) targetRuntime = matched.modelId;
    }

    if (targetRuntime !== this.currentModelId) {
      try {
        await this.client.setModel(this.sessionId, targetRuntime, options.signal);
        this.currentModelId = targetRuntime;
      } catch {
        // Ignore if the server already has the requested model or rejects unknown aliases.
      }
    }
    return this.currentModelId ?? targetRuntime;
  }

  async setMode(mode: AcpMode, signal?: AbortSignal): Promise<void> {
    this.mode = mode;
    if (this.client?.isAlive && this.sessionId) {
      await this.applyModeToSession(this.client, this.sessionId, mode, signal);
    }
    this.updateStatusBadge();
  }

  async resetSession(): Promise<void> {
    this.cancelActiveTurn("Antigravity ACP session reset");
    const oldSessionId = this.sessionId;
    this.primaryPiSessionId = undefined;
    this.primaryTurnStarting = false;
    this.sessionId = undefined;
    this.sessionCwd = undefined;
    this.bridgedToolsSignature = "";
    this.syncedUserTurns = 0;
    this.currentModelId = undefined;
    this.currentThoughtLevel = undefined;
    if (oldSessionId && this.client?.isAlive) {
      await this.client.closeSession(oldSessionId);
    }
    this.updateStatusBadge();
  }

  async shutdown(): Promise<void> {
    this.cancelActiveTurn("Antigravity ACP shutdown");
    this.ui.clearTurn();
    this.ui.setStatus(undefined);
    const oldSessionId = this.sessionId;
    const openEphemeralIds = [...this.ephemeralSessionIds];
    this.ephemeralSessionIds.clear();
    this.scopedSessionAllowedTools.clear();
    this.backendWarmed = false;
    this.prewarmPromise = undefined;
    this.primaryPiSessionId = undefined;
    this.primaryTurnStarting = false;
    this.sessionId = undefined;
    this.sessionCwd = undefined;
    this.bridgedToolsSignature = "";
    this.syncedUserTurns = 0;
    this.currentModelId = undefined;
    this.currentThoughtLevel = undefined;
    this.unsubscribeUpdates?.();
    this.unsubscribeUpdates = undefined;
    const client = this.client;
    this.client = undefined;
    this.clientStartPromise = undefined;
    if (client) {
      if (client.isAlive) {
        const toClose = [...openEphemeralIds, ...(oldSessionId ? [oldSessionId] : [])];
        if (toClose.length > 0) {
          await Promise.all(toClose.map((id) => client.closeSession(id)));
        }
      }
      await Promise.all([client.stop(), this.mcpBridge.stop()]);
      return;
    }
    await this.mcpBridge.stop();
  }

  private async ensureClient(cwd: string, signal?: AbortSignal): Promise<AcpClient> {
    if (this.client?.isAlive) {
      return this.client;
    }
    if (this.clientStartPromise) {
      return this.clientStartPromise;
    }

    const startPromise = (async () => {
      this.unsubscribeUpdates?.();
      this.sessionId = undefined;
      this.syncedUserTurns = 0;

      const client = this.clientFactory({
        ...this.clientOptions,
        cwd,
        dangerouslySkipPermissions:
          this.clientOptions.dangerouslySkipPermissions ?? this.autoApprove,
        onExit: (info) => {
          if (this.client === client) {
            this.cancelActiveTurn("Antigravity ACP process exited");
            this.ephemeralSessionIds.clear();
            this.scopedSessionAllowedTools.clear();
            this.backendWarmed = false;
            this.prewarmPromise = undefined;
            this.sessionId = undefined;
            this.syncedUserTurns = 0;
            this.updateStatusBadge();
          }
          this.clientOptions.onExit?.(info);
        },
      });

      client.setPermissionHandler(async (params) => {
        const scopedAllowed = this.scopedSessionAllowedTools.get(params.sessionId);
        if (scopedAllowed) {
          const toolName = (
            params.toolCall?.name ||
            params.toolCall?.title ||
            params.toolCall?.kind ||
            ""
          )
            .trim()
            .toLowerCase();
          return scopedAllowed.has(toolName)
            ? pickAllowPermission(params)
            : { outcome: { outcome: "cancelled" } };
        }
        if (this.ephemeralSessionIds.has(params.sessionId)) {
          return { outcome: { outcome: "cancelled" } };
        }
        if (isInternalPiMcpToolCall(params.toolCall, this.mcpBridge.name)) {
          return pickAllowPermission(params);
        }
        return this.ui.requestPermission(params, {
          autoApprove: this.autoApprove,
          signal: this.activeTurnAbortSignal,
        });
      });

      this.unsubscribeUpdates = client.onSessionUpdate((notification) => {
        this.handleNotification(notification);
      });

      this.client = client;
      try {
        await client.start(signal);
      } catch (error) {
        if (this.client === client) {
          this.client = undefined;
        }
        throw error;
      }
      this.updateStatusBadge();
      return client;
    })().finally(() => {
      if (this.clientStartPromise === startPromise) {
        this.clientStartPromise = undefined;
      }
    });

    this.clientStartPromise = startPromise;
    return startPromise;
  }

  private handleNotification(notification: AcpSessionUpdateNotification): void {
    const update = notification.update;
    if (this.sessionId && notification.sessionId === this.sessionId) {
      if (update.sessionUpdate === "config_option_update" && Array.isArray(update.configOptions)) {
        this.ingestConfigOptions(update.configOptions as AcpConfigOption[]);
      } else if (
        update.sessionUpdate === "current_mode_update" &&
        typeof update.currentModeId === "string"
      ) {
        this.absorbServerMode(update.currentModeId);
        this.updateStatusBadge();
      } else if (
        update.sessionUpdate === "available_commands_update" &&
        Array.isArray(update.availableCommands)
      ) {
        this.availableCommands = update.availableCommands
          .filter((c): c is Record<string, unknown> => isRecord(c) && typeof c.name === "string")
          .map((c) => ({
            name: c.name as string,
            description: typeof c.description === "string" ? c.description : undefined,
          }));
      }
    }

    for (const listener of this.externalUpdateListeners) {
      listener(notification);
    }
  }

  private ingestSessionMeta(
    availableModels?: AcpModelInfo[],
    configOptions?: AcpConfigOption[],
    meta?: Record<string, unknown>,
  ): void {
    if (availableModels && availableModels.length > 0) {
      this.availableModels = availableModels;
    }
    if (configOptions) {
      this.ingestConfigOptions(configOptions);
    }
    const tier = extractTierName(meta);
    if (tier) this.tierName = tier;
  }

  private ingestConfigOptions(options: AcpConfigOption[]): void {
    this.configOptions = options;
    const modelOpt = options.find((o) => o.id === "model" || o.category === "model");
    if (modelOpt?.currentValue) this.currentModelId = modelOpt.currentValue;
    const thoughtOpt = options.find(
      (o) => o.id === "thought_level" || o.category === "thought_level",
    );
    if (thoughtOpt?.currentValue) this.currentThoughtLevel = thoughtOpt.currentValue;
    const modeOpt = options.find((o) => o.id === "mode" || o.category === "mode");
    if (modeOpt?.currentValue) this.absorbServerMode(modeOpt.currentValue);
  }

  private absorbServerMode(modeId: string): void {
    if (
      modeId === "default" ||
      modeId === "accept-edits" ||
      modeId === "auto" ||
      modeId === "plan"
    ) {
      this.mode = modeId;
    }
  }

  private async applyModeToSession(
    client: AcpClient,
    sessionId: string,
    mode: AcpMode,
    signal?: AbortSignal,
  ): Promise<void> {
    const modeOpt = this.configOptions.find((o) => o.id === "mode" || o.category === "mode");
    if (modeOpt && modeOpt.currentValue === mode) return;
    try {
      if (modeOpt) {
        const res = await client.setConfigOption(sessionId, modeOpt.id, mode, signal);
        if (res.configOptions?.length) this.ingestConfigOptions(res.configOptions);
      } else if (mode !== "default") {
        await client.setMode(sessionId, mode, signal);
      }
    } catch {
      // Best-effort; some servers/versions may not expose all modes.
    }
  }

  private updateStatusBadge(): void {
    if (!this.client?.isAlive) {
      this.ui.setStatus(undefined);
      return;
    }
    const suffix = this.autoApprove
      ? ":auto-approve"
      : this.mode !== "default"
        ? `:${this.mode}`
        : "";
    this.ui.setStatus(`agy-acp${suffix}`);
  }
}
