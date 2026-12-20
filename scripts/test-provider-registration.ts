import assert from "node:assert/strict";
import { ACP_AUTH_SENTINEL } from "../src/acp/index.js";
import registerImage from "../src/features/generate-image.js";
import registerSearch from "../src/features/google-search.js";
import registerFetch from "../src/features/read-url-content.js";
import register, { findPersistedAcpSessionId } from "../src/index.js";

type RegisteredConfig = {
  apiKey?: string;
  models?: unknown[];
  oauth?: { isSubscription?: boolean };
};

let registered: { id: string; config: RegisteredConfig } | undefined;
const commands: string[] = [];
const tools: string[] = [];
let onStart:
  | ((
      event: unknown,
      ctx: { hasUI: boolean; modelRegistry: { refresh: () => Promise<void> } },
    ) => Promise<void>)
  | undefined;
const eventHandlers = new Map<string, (...args: unknown[]) => unknown>();

const pi = new Proxy(
  {},
  {
    get(_target, prop) {
      if (prop === "on") {
        return (event: string, handler: (...args: unknown[]) => unknown) => {
          eventHandlers.set(event, handler);
          if (event === "session_start") onStart = handler as typeof onStart;
        };
      }
      if (prop === "registerProvider") {
        return (id: string, config: RegisteredConfig) => {
          registered = { id, config };
        };
      }
      if (prop === "registerCommand") {
        return (name: string) => {
          commands.push(name);
        };
      }
      if (prop === "registerTool") {
        return (tool: { name: string }) => {
          tools.push(tool.name);
        };
      }
      return () => undefined;
    },
  },
);
const api = pi as Parameters<typeof register>[0];
register(api);
registerSearch(api);
registerFetch(api);
registerImage(api);

assert.equal(registered?.id, "antigravity");
assert.ok(
  (registered?.config.models?.length ?? 0) > 0,
  "OMP keeps a static model catalog for offline cold starts",
);
assert.equal(
  registered?.config.apiKey,
  ACP_AUTH_SENTINEL,
  "Antigravity provider is strictly configured for ACP transport",
);
assert.equal(
  registered?.config.oauth?.isSubscription,
  true,
  "Antigravity OAuth is marked subscription-backed so Pi shows the (sub) marker",
);
assert.deepEqual(
  commands.sort(),
  [
    "antigravity.acp",
    "antigravity.credits",
    "antigravity.doctor",
    "antigravity.fetch",
    "antigravity.image",
    "antigravity.models",
    "antigravity.refresh",
    "antigravity.search",
    "antigravity.usage",
  ],
  "all ACP commands are registered",
);
assert.deepEqual(
  tools.sort(),
  ["generate_image", "google_search", "read_url_content"],
  "all ACP/ban-free model-facing tools are registered",
);

console.log("provider registration: strict ACP-only registration and tools passed");

// Interactive startup returns while discovery is pending; headless waits for it.
const offline = process.env.PI_OFFLINE;
delete process.env.PI_OFFLINE;
try {
  assert.ok(onStart, "session_start handler registered");
  for (const hasUI of [true, false]) {
    let release!: () => void;
    let finished = false;
    const pending = new Promise<void>((resolve) => {
      release = resolve;
    });
    const started = onStart({}, { hasUI, modelRegistry: { refresh: () => pending } }).then(() => {
      finished = true;
    });
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(finished, hasUI);
    release();
    await started;
  }
  await onStart(
    {},
    { hasUI: true, modelRegistry: { refresh: () => Promise.reject(new Error("offline")) } },
  );
  await new Promise((resolve) => setImmediate(resolve));
} finally {
  if (offline === undefined) delete process.env.PI_OFFLINE;
  else process.env.PI_OFFLINE = offline;
}
console.log(
  "provider registration: background interactive refresh and awaited headless refresh passed",
);

// Compaction & agent_end lifecycle hooks and persisted session lookup
const onBeforeCompact = eventHandlers.get("session_before_compact");
const onCompact = eventHandlers.get("session_compact");
const onAgentEnd = eventHandlers.get("agent_end");
assert.ok(onBeforeCompact, "session_before_compact handler registered");
assert.ok(onCompact, "session_compact handler registered");
assert.ok(onAgentEnd, "agent_end handler registered");
onAgentEnd({}, { model: { provider: "antigravity" } });

const agyCtx = { model: { provider: "antigravity" } };
const otherCtx = { model: { provider: "openai" } };
assert.deepEqual(
  onBeforeCompact({ reason: "threshold" }, agyCtx),
  { cancel: true },
  "threshold auto-compaction is vetoed for antigravity (agy auto-compacts natively)",
);
assert.deepEqual(
  onBeforeCompact({ reason: "overflow" }, agyCtx),
  { cancel: true },
  "overflow auto-compaction is vetoed for antigravity",
);
assert.equal(
  onBeforeCompact({ reason: "manual" }, agyCtx),
  undefined,
  "manual /compact is not vetoed",
);
assert.equal(
  onBeforeCompact({}, agyCtx),
  undefined,
  "hosts without reason metadata (e.g. OMP) are not blindly blocked from manual /compact",
);
assert.equal(
  onBeforeCompact({ reason: "threshold" }, otherCtx),
  undefined,
  "non-antigravity providers are unaffected by session_before_compact",
);

await onCompact({}, agyCtx);

// findPersistedAcpSessionId stops at compaction entries so restarts never resurrect stale ACP history.
type SessionLookupArg = Parameters<typeof findPersistedAcpSessionId>[0];
const makeLookupCtx = (entries: unknown[], cwd = "/ws"): SessionLookupArg =>
  ({
    cwd,
    sessionManager: {
      getBranch: () => entries,
      getEntries: () => entries,
    },
  }) as unknown as SessionLookupArg;

assert.equal(
  findPersistedAcpSessionId(
    makeLookupCtx([
      { type: "custom", customType: "antigravity-acp-session", data: { sessionId: "s-old", cwd: "/ws" } },
      { type: "compaction", summary: "compacted" },
    ]),
  ),
  undefined,
  "compaction entry invalidates earlier persisted ACP session ids",
);
assert.equal(
  findPersistedAcpSessionId(
    makeLookupCtx([
      { type: "custom", customType: "antigravity-acp-session", data: { sessionId: "s-old", cwd: "/ws" } },
      { type: "compaction", summary: "compacted" },
      { type: "custom", customType: "antigravity-acp-session", data: { sessionId: "s-new", cwd: "/ws" } },
    ]),
  ),
  "s-new",
  "ACP session recorded after compaction is still resumable",
);

console.log("provider registration: compaction hooks and session persistence boundary passed");
