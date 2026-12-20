import {
  calculateCost,
  createAssistantMessageEventStream,
  type Api,
  type AssistantMessage,
  type AssistantMessageEventStream,
  type Context,
  type Message,
  type Model,
  type TextContent,
  type ThinkingContent,
  type Tool,
  type ToolCall,
  type ToolResultMessage,
} from "@earendil-works/pi-ai";
import * as piAi from "@earendil-works/pi-ai";
import {
  runWithDiagnostics,
  setLastEndpoint,
  setLastError,
  setLastLatencyMs,
  setLastResolvedRuntimeModel,
  setLastStatus,
} from "../diagnostics/diagnostics.js";
import { StopReason } from "../types/enums.js";
import type { AntigravityStreamOptions } from "../types/types.js";
import { redactSecrets } from "../utils/security.js";
import { cleanText } from "../utils/text.js";
import { isRecord, sanitizeText } from "../utils/util.js";
import type { IncomingPiToolCall, McpToolCallResult } from "./mcp-bridge.js";
import type { AcpPromptBlock, AcpPromptUsage, AcpSessionUpdate } from "./protocol.js";
import {
  isInternalPiMcpToolCall,
  type AcpSessionManager,
  type ActiveAcpTurnController,
  type ActiveAcpTurnSink,
  type EphemeralAcpSession,
} from "./session.js";

const MAX_HANDOFF_CHARS = 12_000;
const MAX_HANDOFF_MSG_CHARS = 1_500;
const PI_SIDE_SESSION_MARKER = ":side:";

function extractPiTools(context: Context): Tool[] {
  const getCurrentTools = (piAi as { getCurrentTools?: (messages: unknown) => Tool[] })
    .getCurrentTools;
  if (typeof getCurrentTools === "function") {
    try {
      const fromTranscript = getCurrentTools(context.messages);
      if (Array.isArray(fromTranscript) && fromTranscript.length > 0) {
        return fromTranscript;
      }
    } catch {
      // Fall back to context.tools
    }
  }
  return Array.isArray(context.tools) ? context.tools : [];
}

function extractMessageText(message: Message): string {
  if (typeof message.content === "string") return message.content;
  if (!Array.isArray(message.content)) return "";
  const parts: string[] = [];
  for (const block of message.content) {
    if (block.type === "text" && block.text) {
      parts.push(block.text);
    }
  }
  return parts.join("\n").trim();
}

function isPromptMessage(message: Message): boolean {
  // Oh My Pi appends `role: "developer"` follow-up/reminder turns (for example
  // background-process reminders) in addition to standard `user` messages.
  const role = (message as { role?: string }).role;
  return role === "user" || role === "developer";
}

function messageToPromptBlocks(message: Message): AcpPromptBlock[] {
  const blocks: AcpPromptBlock[] = [];
  if (typeof message.content === "string") {
    if (message.content.trim()) {
      blocks.push({ type: "text", text: sanitizeText(message.content) });
    }
    return blocks;
  }
  if (!Array.isArray(message.content)) return blocks;

  for (const item of message.content) {
    if (item.type === "text" && item.text) {
      blocks.push({ type: "text", text: sanitizeText(item.text) });
    } else if (item.type === "image") {
      if (item.data && item.mimeType) {
        blocks.push({ type: "image", data: item.data, mimeType: item.mimeType });
      }
    }
  }
  return blocks;
}

function messagesToPromptBlocks(messages: readonly Message[]): AcpPromptBlock[] {
  const blocks: AcpPromptBlock[] = [];
  for (const msg of messages) {
    blocks.push(...messageToPromptBlocks(msg));
  }
  return blocks;
}

function piToolResultToMcpResult(msg: ToolResultMessage): McpToolCallResult {
  const content: McpToolCallResult["content"] = [];
  for (const item of msg.content ?? []) {
    if (item.type === "text") {
      content.push({ type: "text", text: sanitizeText(item.text) });
    } else if (item.type === "image" && item.data && item.mimeType) {
      content.push({ type: "image", data: item.data, mimeType: item.mimeType });
    }
  }
  if (content.length === 0) {
    content.push({ type: "text", text: msg.isError ? "Tool execution failed." : "(no output)" });
  }
  return { content, isError: msg.isError };
}

function collectTrailingToolResults(messages: readonly Message[]): ToolResultMessage[] {
  const results: ToolResultMessage[] = [];
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i];
    if (msg.role === "toolResult") {
      results.unshift(msg);
      continue;
    }
    break;
  }
  return results;
}

/**
 * Count conversational prompt turns (contiguous runs of `user`/`developer`
 * messages separated by assistant/tool-result messages). Counting groups rather
 * than only `role === "user"` preserves the live ACP session when OMP injects a
 * `role: "developer"` turn, while still detecting branch/edit shrinkbacks.
 */
function countPromptTurns(messages: readonly Message[]): number {
  let turns = 0;
  let inPromptTurn = false;
  for (const msg of messages) {
    if (isPromptMessage(msg)) {
      if (!inPromptTurn) {
        turns++;
        inPromptTurn = true;
      }
    } else if (msg.role === "assistant" || msg.role === "toolResult") {
      inPromptTurn = false;
    }
  }
  return turns;
}

function collectTrailingPromptMessages(messages: readonly Message[]): {
  startIndex: number;
  promptMessages: Message[];
} {
  let lastPromptIndex = -1;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (isPromptMessage(messages[i])) {
      lastPromptIndex = i;
      break;
    }
  }
  if (lastPromptIndex < 0) {
    return { startIndex: -1, promptMessages: [] };
  }
  let startIndex = lastPromptIndex;
  while (startIndex > 0 && isPromptMessage(messages[startIndex - 1])) {
    startIndex--;
  }
  return {
    startIndex,
    promptMessages: messages.slice(startIndex, lastPromptIndex + 1),
  };
}

/**
 * Side-channel requests (title forks, `/btw`, predictions, subagents) carry a
 * distinct `sessionId` (Oh My Pi uses `<main>:side:<id>` + `parentSessionId`).
 * They must run on an isolated ephemeral ACP session so they never cancel or
 * mutate the primary turn.
 */
function isSideSessionCall(
  options: AntigravityStreamOptions | undefined,
  manager: AcpSessionManager,
): boolean {
  const sessionId = options?.sessionId;
  if (sessionId?.includes(PI_SIDE_SESSION_MARKER)) return true;
  if (options?.parentSessionId && options.parentSessionId !== sessionId) return true;
  const primarySessionId = manager.getPrimaryPiSessionId();
  const primaryPending = manager.isPrimaryTurnPending();
  if (!sessionId && (primaryPending || (primarySessionId && manager.getActiveTurn()))) return true;
  if (sessionId && !primarySessionId && primaryPending) return true;
  if (primarySessionId && sessionId && sessionId !== primarySessionId) {
    // Allow an idle primary turn whose host hook (`before_agent_start`) signaled
    // a fresh turn (e.g. OMP `/fresh` rotating `sessionId` in place).
    if (!manager.hasPrimaryTurnInProgress() && manager.isPrimaryTurnStarting()) {
      return false;
    }
    return true;
  }
  return false;
}

/**
 * Build a compact handoff preamble when a fresh ACP session inherits prior Pi
 * conversation turns (for example, after switching models mid-chat or branching).
 */
export function buildPriorContextHandoff(
  messages: readonly Message[],
  lastPromptStartIndex: number,
): string | undefined {
  const prior = messages
    .slice(0, lastPromptStartIndex)
    .filter((m) => isPromptMessage(m) || m.role === "assistant");
  if (prior.length === 0) return undefined;

  const lines: string[] = [];
  let budget = MAX_HANDOFF_CHARS;
  for (let i = prior.length - 1; i >= 0; i--) {
    const msg = prior[i];
    const text = extractMessageText(msg);
    if (!text) continue;
    const role = (msg as { role?: string }).role;
    const roleLabel = role === "user" ? "User" : role === "developer" ? "Developer" : "Assistant";
    const snippet = cleanText(text, MAX_HANDOFF_MSG_CHARS);
    const entry = `[${roleLabel}]: ${snippet}`;
    if (entry.length + 2 > budget && lines.length > 0) break;
    lines.unshift(entry);
    budget -= entry.length + 2;
  }

  if (lines.length === 0) return undefined;
  return [
    "<pi_conversation_context>",
    "The following prior conversation turns occurred in Pi before this Antigravity ACP session started:",
    ...lines,
    "</pi_conversation_context>",
  ].join("\n\n");
}

function mapStopReason(stopReason: string | undefined): AssistantMessage["stopReason"] {
  switch (stopReason) {
    case "max_tokens":
      return StopReason.Length;
    case "cancelled":
      return "aborted";
    default:
      return StopReason.Stop;
  }
}

type AcpAssistantUsage = AssistantMessage["usage"] & {
  contextTokens?: number;
};

function applyAcpUsage(
  output: AssistantMessage,
  model: Model<Api>,
  usage: AcpPromptUsage | undefined,
  contextTokens?: number,
): void {
  const validContextTokens =
    typeof contextTokens === "number" && Number.isFinite(contextTokens) && contextTokens >= 0
      ? contextTokens
      : undefined;
  if (!usage) {
    if (validContextTokens !== undefined) {
      const nextUsage: AcpAssistantUsage = {
        ...output.usage,
        contextTokens: validContextTokens,
      };
      output.usage = nextUsage;
    }
    return;
  }
  const input = usage.inputTokens ?? 0;
  const outputTokens = (usage.outputTokens ?? 0) + (usage.thoughtTokens ?? 0);
  const cacheRead = usage.cachedReadTokens ?? 0;
  const cacheWrite = usage.cachedWriteTokens ?? 0;
  const totalTokens = usage.totalTokens ?? input + outputTokens + cacheRead + cacheWrite;

  const nextUsage: AcpAssistantUsage = {
    input,
    output: outputTokens,
    cacheRead,
    cacheWrite,
    totalTokens,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    ...(validContextTokens !== undefined ? { contextTokens: validContextTokens } : {}),
  };
  output.usage = nextUsage;
  calculateCost(model, output.usage);
}

/**
 * Stream a turn through the official `agy acp` subprocess using Pi's
 * `AssistantMessageEventStream` interface, seamlessly bridging Pi tools over
 * the local loopback MCP server so Pi executes and renders tools natively.
 */
export function streamAntigravityAcp(
  model: Model<Api>,
  context: Context,
  options: AntigravityStreamOptions | undefined,
  manager: AcpSessionManager,
  extra?: { resumeSessionId?: string; cwd?: string },
): AssistantMessageEventStream {
  const stream = createAssistantMessageEventStream();
  const ephemeral = isSideSessionCall(options, manager);

  void runWithDiagnostics(
    async () => {
      const startedAt = Date.now();
      const output: AssistantMessage = {
        role: "assistant",
        content: [],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: {
          input: 0,
          output: 0,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 0,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: StopReason.Stop,
        timestamp: Date.now(),
      };

      let activeBlock:
        | { kind: "thinking"; index: number; block: ThinkingContent }
        | { kind: "text"; index: number; block: TextContent }
        | undefined;
      let streamFinished = false;

      let pendingDeltas: string[] = [];
      let deltaFlushQueued = false;

      // Keep the first delta immediate for TTFT, then coalesce bursts produced
      // in the same event-loop turn to avoid redundant OMP markdown renders.
      const flushPendingDelta = () => {
        deltaFlushQueued = false;
        if (!activeBlock || pendingDeltas.length === 0) {
          pendingDeltas = [];
          return;
        }
        const delta = pendingDeltas.length === 1 ? pendingDeltas[0] : pendingDeltas.join("");
        pendingDeltas = [];
        if (activeBlock.kind === "thinking") {
          activeBlock.block.thinking += delta;
          stream.push({
            type: "thinking_delta",
            contentIndex: activeBlock.index,
            delta,
            partial: output,
          });
        } else {
          activeBlock.block.text += delta;
          stream.push({
            type: "text_delta",
            contentIndex: activeBlock.index,
            delta,
            partial: output,
          });
        }
      };

      const queueDelta = (delta: string) => {
        pendingDeltas.push(delta);
        if (deltaFlushQueued) return;
        deltaFlushQueued = true;
        queueMicrotask(flushPendingDelta);
      };

      const closeActiveBlock = () => {
        if (!activeBlock) return;
        flushPendingDelta();
        if (activeBlock.kind === "thinking") {
          stream.push({
            type: "thinking_end",
            contentIndex: activeBlock.index,
            content: activeBlock.block.thinking,
            partial: output,
          });
        } else {
          stream.push({
            type: "text_end",
            contentIndex: activeBlock.index,
            content: activeBlock.block.text,
            partial: output,
          });
        }
        activeBlock = undefined;
      };

      const appendThinking = (delta: string) => {
        if (!delta || streamFinished) return;
        if (activeBlock && activeBlock.kind !== "thinking") {
          closeActiveBlock();
        }
        if (!activeBlock) {
          const block: ThinkingContent = { type: "thinking", thinking: delta };
          output.content.push(block);
          activeBlock = { kind: "thinking", index: output.content.length - 1, block };
          stream.push({ type: "thinking_start", contentIndex: activeBlock.index, partial: output });
          stream.push({
            type: "thinking_delta",
            contentIndex: activeBlock.index,
            delta,
            partial: output,
          });
          return;
        }
        queueDelta(delta);
      };

      const appendText = (delta: string) => {
        if (!delta || streamFinished) return;
        if (activeBlock && activeBlock.kind !== "text") {
          closeActiveBlock();
        }
        if (!activeBlock) {
          const block: TextContent = { type: "text", text: delta };
          output.content.push(block);
          activeBlock = { kind: "text", index: output.content.length - 1, block };
          stream.push({ type: "text_start", contentIndex: activeBlock.index, partial: output });
          stream.push({
            type: "text_delta",
            contentIndex: activeBlock.index,
            delta,
            partial: output,
          });
          return;
        }
        queueDelta(delta);
      };

      let onAbort: (() => void) | undefined;
      let resolveTurnWait: (() => void) | undefined;
      let ephemeralSession: EphemeralAcpSession | undefined;
      let ephemeralUnsubscribe: (() => void) | undefined;

      const finishWithToolCalls = (turn: ActiveAcpTurnController, calls: IncomingPiToolCall[]) => {
        if (streamFinished) return;
        streamFinished = true;
        closeActiveBlock();
        turn.detachSink();

        for (const call of calls) {
          const block: ToolCall = {
            type: "toolCall",
            id: call.id,
            name: call.name,
            arguments: call.arguments,
          };
          output.content.push(block);
          const contentIndex = output.content.length - 1;
          stream.push({ type: "toolcall_start", contentIndex, partial: output });
          stream.push({
            type: "toolcall_delta",
            contentIndex,
            delta: JSON.stringify(call.arguments),
            partial: output,
          });
          stream.push({ type: "toolcall_end", contentIndex, toolCall: block, partial: output });
        }

        output.stopReason = StopReason.ToolUse;
        setLastStatus(200);
        setLastLatencyMs(Date.now() - startedAt);
        setLastError(undefined);
        if (!ephemeral) manager.ui.clearTurn();
        stream.push({ type: "done", reason: "toolUse", message: output });
        stream.end();
        resolveTurnWait?.();
      };

      const finishWithDone = (
        result: { stopReason?: string; usage?: AcpPromptUsage; contextTokens?: number },
        userTurnCount: number,
      ) => {
        if (streamFinished) return;
        streamFinished = true;
        closeActiveBlock();
        applyAcpUsage(output, model, result.usage, result.contextTokens);
        output.stopReason = mapStopReason(result.stopReason);
        if (!ephemeral) {
          manager.markTurnSynced(userTurnCount);
          setLastStatus(200);
          setLastLatencyMs(Date.now() - startedAt);
          setLastError(undefined);
          manager.ui.clearTurn();
        }

        if (output.stopReason === "aborted") {
          stream.push({ type: "error", reason: "aborted", error: output });
        } else {
          stream.push({
            type: "done",
            reason: output.stopReason === StopReason.Length ? "length" : "stop",
            message: output,
          });
        }
        stream.end();
        resolveTurnWait?.();
      };

      const finishWithError = (error: Error, aborted: boolean) => {
        if (streamFinished) return;
        streamFinished = true;
        closeActiveBlock();
        const message = redactSecrets(error.message);
        output.stopReason = aborted ? "aborted" : StopReason.Error;
        output.errorMessage = message;
        if (!ephemeral) {
          manager.releasePrimaryTurn();
          setLastLatencyMs(Date.now() - startedAt);
          setLastError(message);
          manager.ui.clearTurn();
        }
        stream.push({
          type: "error",
          reason: aborted ? "aborted" : "error",
          error: output,
        });
        stream.end();
        resolveTurnWait?.();
      };

      try {
        const messages = context.messages ?? [];
        const promptTurnCount = countPromptTurns(messages);

        if (ephemeral) {
          if (options?.signal?.aborted) {
            finishWithError(new Error("Antigravity ACP request aborted"), true);
            return;
          }
          const { startIndex, promptMessages } = collectTrailingPromptMessages(messages);
          if (startIndex < 0) {
            throw new Error("Antigravity ACP requires a user or developer message to send.");
          }

          const session = await manager.openEphemeralSession({
            cwd: extra?.cwd,
            signal: options?.signal,
          });
          ephemeralSession = session;
          const sessionId = session.sessionId;

          await manager.syncEphemeralModelAndThinking(session, {
            modelId: model.id,
            // Side-channel requests (e.g. title generation) default to `low`
            // thinking when not explicitly requested so they don't inherit a
            // primary session's `high`/`xhigh` level and stall for ~10s.
            thinkingLevel: options?.disableReasoning ? "off" : (options?.reasoning ?? "low"),
            signal: options?.signal,
          });

          const promptBlocks = messagesToPromptBlocks(promptMessages);
          if (promptBlocks.length === 0) {
            promptBlocks.push({ type: "text", text: "" });
          }
          if (startIndex > 0) {
            const handoff = buildPriorContextHandoff(messages, startIndex);
            if (handoff) {
              promptBlocks.unshift({ type: "text", text: handoff });
            }
          }

          stream.push({ type: "start", partial: output });

          const waitPromise = new Promise<void>((resolve) => {
            resolveTurnWait = resolve;
          });

          let ephemeralContextTokens: number | undefined;
          ephemeralUnsubscribe = manager.onSessionUpdate((notification) => {
            if (notification.sessionId !== sessionId) return;
            const update: AcpSessionUpdate = notification.update;
            if (update.sessionUpdate === "agent_thought_chunk") {
              const text =
                isRecord(update.content) && typeof update.content.text === "string"
                  ? sanitizeText(update.content.text)
                  : "";
              appendThinking(text);
            } else if (update.sessionUpdate === "agent_message_chunk") {
              const text =
                isRecord(update.content) && typeof update.content.text === "string"
                  ? sanitizeText(update.content.text)
                  : "";
              appendText(text);
            } else if (
              update.sessionUpdate === "usage_update" &&
              typeof update.used === "number" &&
              Number.isFinite(update.used) &&
              update.used >= 0
            ) {
              ephemeralContextTokens = update.used;
            }
          });

          let promptSent = false;
          if (options?.signal) {
            onAbort = () => {
              if (promptSent && session.client.isAlive) {
                session.client.cancel(sessionId);
              }
              finishWithError(new Error("Antigravity ACP request aborted"), true);
            };
            if (options.signal.aborted) {
              onAbort();
              return;
            }
            options.signal.addEventListener("abort", onAbort, { once: true });
          }

          promptSent = true;
          void session.client
            .prompt({ sessionId, prompt: promptBlocks })
            .then((result) =>
              finishWithDone(
                ephemeralContextTokens !== undefined
                  ? { ...result, contextTokens: ephemeralContextTokens }
                  : result,
                promptTurnCount,
              ),
            )
            .catch((err: unknown) => {
              const error = err instanceof Error ? err : new Error(String(err));
              const aborted =
                Boolean(options?.signal?.aborted) || /\baborted\b/i.test(error.message);
              finishWithError(error, aborted);
            });

          await waitPromise;
          return;
        }

        // Reserve synchronously so no-ID side calls cannot enter the primary path
        // while session rotation or initialization is awaiting I/O.
        manager.reservePrimaryTurn();
        // Primary turn: keep the tracked Pi session id in sync (e.g. after /clear or /fresh).
        const rotationAllowed = manager.consumePrimaryTurnStarting();
        const previousPrimaryId = manager.getPrimaryPiSessionId();
        if (options?.sessionId) {
          if (
            rotationAllowed &&
            previousPrimaryId &&
            previousPrimaryId !== options.sessionId &&
            !manager.getActiveTurn()
          ) {
            await manager.resetSession();
          }
          manager.setPrimaryPiSessionId(options.sessionId);
        }

        const trailingToolResults = collectTrailingToolResults(messages);
        const existingTurn = manager.getActiveTurn();

        // Case 1: Resuming an active ACP prompt turn after Pi natively executed tool call(s).
        if (existingTurn && trailingToolResults.length > 0) {
          const matched: Array<{ pending: IncomingPiToolCall; msg: ToolResultMessage }> = [];
          for (const msg of trailingToolResults) {
            const pending = existingTurn.suspendedCalls.get(msg.toolCallId);
            if (pending) {
              matched.push({ pending, msg });
            }
          }

          if (matched.length > 0) {
            manager.releasePrimaryTurn();
            setLastEndpoint("acp://agy");
            manager.setActiveTurnSignal(options?.signal);
            manager.ui.beginTurn();
            stream.push({ type: "start", partial: output });

            const waitPromise = new Promise<void>((resolve) => {
              resolveTurnWait = resolve;
            });

            const sink: ActiveAcpTurnSink = {
              onThinking: appendThinking,
              onText: appendText,
              onToolBatch: (calls) => finishWithToolCalls(existingTurn, calls),
              onPromptDone: (result) => finishWithDone(result, promptTurnCount),
              onPromptError: (err, aborted) => finishWithError(err, aborted),
            };

            if (options?.signal) {
              onAbort = () => {
                manager.cancelActiveTurn("Antigravity ACP request aborted");
                finishWithError(new Error("Antigravity ACP request aborted"), true);
              };
              if (options.signal.aborted) {
                onAbort();
                return;
              }
              options.signal.addEventListener("abort", onAbort, { once: true });
            }

            // Attach sink BEFORE resolving suspended MCP calls so no output chunks are missed.
            existingTurn.attachSink(sink);

            for (const { pending, msg } of matched) {
              existingTurn.suspendedCalls.delete(msg.toolCallId);
              pending.resolve(piToolResultToMcpResult(msg));
            }

            await waitPromise;
            return;
          }
        }

        // Case 2: Fresh user turn (cancel any stale suspended turn first).
        if (existingTurn) {
          manager.cancelActiveTurn("Superseded by new user turn");
        }

        const { startIndex, promptMessages } = collectTrailingPromptMessages(messages);
        if (startIndex < 0) {
          throw new Error("Antigravity ACP requires a user or developer message to send.");
        }

        // If history shrank or branched relative to what ACP has seen, reset ACP session
        // and do not resume a stale persisted session id.
        const historyShrank =
          manager.syncedTurnCount > 0 && promptTurnCount <= manager.syncedTurnCount;
        if (historyShrank) {
          await manager.resetSession();
        }

        setLastEndpoint("acp://agy");
        manager.setActiveTurnSignal(options?.signal);
        manager.ui.beginTurn();

        const piTools = extractPiTools(context);
        const ensured = await manager.ensureSession({
          cwd: extra?.cwd,
          resumeSessionId: historyShrank ? undefined : extra?.resumeSessionId,
          piTools,
          signal: options?.signal,
        });
        const sessionId = ensured.sessionId;
        const client = ensured.client;

        const resolvedModel = await manager.syncModelAndThinking({
          modelId: model.id,
          thinkingLevel: options?.reasoning ?? manager.ui.context?.thinkingLevel,
          signal: options?.signal,
        });
        setLastResolvedRuntimeModel(resolvedModel);

        const promptBlocks = messagesToPromptBlocks(promptMessages);
        if (promptBlocks.length === 0) {
          promptBlocks.push({ type: "text", text: "" });
        }
        if (ensured.isFresh && startIndex > 0) {
          const handoff = buildPriorContextHandoff(messages, startIndex);
          if (handoff) {
            promptBlocks.unshift({ type: "text", text: handoff });
          }
        }

        stream.push({ type: "start", partial: output });

        // Build the multi-turn ACP controller that bridges Pi MCP tool calls cleanly.
        const suspendedCalls = new Map<string, IncomingPiToolCall>();
        let currentSink: ActiveAcpTurnSink | undefined;
        let bufferedChunks: Array<{ kind: "thinking" | "text"; text: string }> = [];
        let queuedCalls: IncomingPiToolCall[] = [];
        let batchQueued = false;
        let completedResult:
          { stopReason?: string; usage?: AcpPromptUsage; contextTokens?: number } | undefined;
        let latestContextTokens: number | undefined;
        let completedError: { error: Error; aborted: boolean } | undefined;
        let cancelled = false;
        let cleanedUp = false;

        const flushToolBatch = () => {
          batchQueued = false;
          if (cleanedUp || queuedCalls.length === 0 || !currentSink) return;
          const batch = queuedCalls;
          queuedCalls = [];
          currentSink.onToolBatch(batch);
        };

        const cleanupTurn = () => {
          if (cleanedUp) return;
          cleanedUp = true;
          batchQueued = false;
          unsubUpdates();
          manager.mcpBridge.setToolCallHandler(undefined);
          if (manager.getActiveTurn() === controller) {
            manager.setActiveTurn(undefined);
          }
        };

        const controller: ActiveAcpTurnController = {
          sessionId,
          suspendedCalls,
          cancel: (reason?: string) => {
            cancelled = true;
            const err = new Error(reason || "Antigravity ACP request aborted");
            for (const [id, pending] of suspendedCalls) {
              suspendedCalls.delete(id);
              pending.reject(err);
            }
            for (const pending of queuedCalls) {
              pending.reject(err);
            }
            queuedCalls = [];
            bufferedChunks = [];
            client.cancel(sessionId);
            cleanupTurn();
          },
          attachSink: (sink: ActiveAcpTurnSink) => {
            currentSink = sink;
            if (bufferedChunks.length > 0) {
              const chunks = bufferedChunks;
              bufferedChunks = [];
              for (const chunk of chunks) {
                if (chunk.kind === "thinking") {
                  sink.onThinking(chunk.text);
                } else {
                  sink.onText(chunk.text);
                }
              }
            }
            if (queuedCalls.length > 0) {
              flushToolBatch();
            } else if (completedResult) {
              const res = completedResult;
              completedResult = undefined;
              sink.onPromptDone(res);
            } else if (completedError) {
              const err = completedError;
              completedError = undefined;
              sink.onPromptError(err.error, err.aborted);
            }
          },
          detachSink: () => {
            currentSink = undefined;
          },
        };

        const unsubUpdates = manager.onSessionUpdate((notification) => {
          if (notification.sessionId !== sessionId) return;
          const update: AcpSessionUpdate = notification.update;
          switch (update.sessionUpdate) {
            case "agent_thought_chunk": {
              const text =
                isRecord(update.content) && typeof update.content.text === "string"
                  ? sanitizeText(update.content.text)
                  : "";
              if (text) {
                if (currentSink) currentSink.onThinking(text);
                else if (!cancelled) bufferedChunks.push({ kind: "thinking", text });
              }
              break;
            }
            case "agent_message_chunk": {
              const text =
                isRecord(update.content) && typeof update.content.text === "string"
                  ? sanitizeText(update.content.text)
                  : "";
              if (text) {
                if (currentSink) currentSink.onText(text);
                else if (!cancelled) bufferedChunks.push({ kind: "text", text });
              }
              break;
            }
            case "tool_call":
            case "tool_call_update": {
              const toolObj = update as {
                toolCallId?: string;
                name?: string;
                title?: string;
                kind?: string;
                status?: string;
                args?: unknown;
                rawInput?: unknown;
                locations?: Array<{ path?: string; line?: number }>;
              };
              // Hide internal Pi MCP schema reads & bridge calls so Pi's native tool UI is the single source of truth.
              if (isInternalPiMcpToolCall(toolObj, manager.mcpBridge.name)) {
                break;
              }
              if (typeof toolObj.toolCallId === "string") {
                manager.ui.onToolCall({
                  toolCallId: toolObj.toolCallId,
                  title: toolObj.title || toolObj.name,
                  kind: toolObj.kind,
                  status: toolObj.status,
                  locations: Array.isArray(toolObj.locations) ? toolObj.locations : undefined,
                });
              }
              break;
            }
            case "plan": {
              if (Array.isArray(update.entries)) {
                manager.ui.onPlan(update.entries);
              }
              break;
            }
            case "usage_update": {
              if (
                typeof update.used === "number" &&
                Number.isFinite(update.used) &&
                update.used >= 0
              ) {
                latestContextTokens = update.used;
              }
              break;
            }
            default:
              break;
          }
        });

        manager.mcpBridge.setToolCallHandler((call) => {
          if (cancelled) {
            call.reject(new Error("Antigravity ACP turn cancelled"));
            return;
          }
          suspendedCalls.set(call.id, call);
          queuedCalls.push(call);
          if (!batchQueued && currentSink) {
            batchQueued = true;
            queueMicrotask(flushToolBatch);
          }
        });

        manager.setActiveTurn(controller);

        const waitPromise = new Promise<void>((resolve) => {
          resolveTurnWait = resolve;
        });

        controller.attachSink({
          onThinking: appendThinking,
          onText: appendText,
          onToolBatch: (calls) => finishWithToolCalls(controller, calls),
          onPromptDone: (result) => finishWithDone(result, promptTurnCount),
          onPromptError: (err, aborted) => finishWithError(err, aborted),
        });

        if (options?.signal) {
          onAbort = () => {
            controller.cancel("Antigravity ACP request aborted");
            finishWithError(new Error("Antigravity ACP request aborted"), true);
          };
          if (options.signal.aborted) {
            onAbort();
            return;
          }
          options.signal.addEventListener("abort", onAbort, { once: true });
        }

        // Launch the ACP prompt in the background; it stays alive across Pi tool turns.
        void client
          .prompt({ sessionId, prompt: promptBlocks })
          .then((result) => {
            const doneResult =
              latestContextTokens !== undefined
                ? { ...result, contextTokens: latestContextTokens }
                : result;
            cleanupTurn();
            if (currentSink) {
              currentSink.onPromptDone(doneResult);
            } else {
              completedResult = doneResult;
            }
          })
          .catch((err: unknown) => {
            cleanupTurn();
            const error = err instanceof Error ? err : new Error(String(err));
            const aborted = cancelled || /\baborted\b/i.test(error.message);
            if (currentSink) {
              currentSink.onPromptError(error, aborted);
            } else {
              completedError = { error, aborted };
            }
          });

        await waitPromise;
      } catch (error) {
        const err = error instanceof Error ? error : new Error(String(error));
        const aborted = Boolean(options?.signal?.aborted) || /\baborted\b/i.test(err.message);
        finishWithError(err, aborted);
      } finally {
        if (options?.signal && onAbort) {
          options.signal.removeEventListener("abort", onAbort);
        }
        ephemeralUnsubscribe?.();
        if (!ephemeral) {
          manager.releasePrimaryTurn();
          manager.setActiveTurnSignal(undefined);
        }
        if (ephemeralSession) {
          await manager.closeEphemeralSession(ephemeralSession);
        }
      }
    },
    { commit: !ephemeral },
  );

  return stream;
}
