import Schema from "@deepseek-ai/schemastery";
import { randomUUID } from "node:crypto";
import { mkdir, rename, unlink, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { attributionHeaders, LlmAdapter, LlmError, resolveRetryPolicy } from "@deepseek-ai/dsh-llm";
import { buildOpenAiPayload, defaultGenerationTokens, HousekeeperError, streamAndWait } from "./housekeeper-client.js";

const PROVIDER = "pyash-gpu-housekeeper";
const DEFAULT_MODEL = "qwen4";
const LLM_POOL_MODEL = "llm";
const DEFAULT_MANAGER_URL = process.env.PYA_GPU_HOUSEKEEPER_URL || "http://localhost:18886";

export const inject = ["llm", "attachments"];

export const Config = Schema.object({
  managerUrl: Schema.string().default(DEFAULT_MANAGER_URL),
  model: Schema.string().default(DEFAULT_MODEL),
  // Additional routable model names served under this provider: explicit
  // host pins such as `qwen4-swac`, which the Housekeeper places on that host.
  models: Schema.array(Schema.string()).default([]),
  contextWindow: Schema.number().default(262144),
  // Generic pool context must leave DSH's 65536-token compaction headroom in
  // addition to the default completion allowance; keep it aligned with qwen4.
  llmContextWindow: Schema.number().default(262144),
  // The glimmer runtime is launched at 512k; keep its advertised window
  // ahead of the shared qwen4 default so the dropdown can select it.
  glimmerContextWindow: Schema.number().default(524288),
  // Optional override for the completion allowance reserved by DSH.
  maxTokens: Schema.number(),
  vramRequiredMb: Schema.number().default(10000),
  requestTimeoutMs: Schema.number().default(3600000),
  // The generic `llm` pool offloads high/xhigh reasoning to a stronger
  // subscription model instead of queueing on local GPUs. Set
  // highEffortOffload to false to keep every `llm` call local.
  highEffortOffload: Schema.boolean().default(true),
  highEffortOffloadProvider: Schema.string().default("openai-codex"),
  highEffortOffloadModel: Schema.string().default("gpt-6-luna")
});

// Names the Housekeeper accepts as placement requests. `qwen4` preserves its
// model-family pool; `llm` is a capability-aware pool across managed chat APIs.
// `qwen4-<host>` pins one enrolled host, which the Housekeeper validates.
const GLIMMER_MODEL = "glimmer";
const MODEL_ID = /^llm$|^qwen4(-[a-z0-9][a-z0-9._-]*)?$|^glimmer$/;

export function routableModels(config) {
  const ids = [config.model, LLM_POOL_MODEL, ...(config.models || [])];
  return [...new Set(ids)].filter((id) => MODEL_ID.test(id));
}

function contextWindowForModel(config, model) {
  if (model === GLIMMER_MODEL) return config.glimmerContextWindow ?? 524288;
  if (model === LLM_POOL_MODEL) return config.llmContextWindow ?? 32768;
  return config.contextWindow;
}

function describeModel(id) {
  if (id === LLM_POOL_MODEL) {
    return {
      name: "llm (pool)",
      description: "Best expected latency across eligible Housekeeper-managed chat models; unsupported capabilities and context are filtered."
    };
  }
  if (id === GLIMMER_MODEL) {
    return {
      name: "glimmer",
      description: "Muse Glimmer 30B on mriczo via the Housekeeper glimmer runtime; queued like any other model."
    };
  }
  if (id === DEFAULT_MODEL) {
    return {
      name: "qwen4 (pool)",
      description: "Queued on whichever Qwen4 host is idle first, else the shortest queue."
    };
  }
  return {
    name: `${id} (pinned)`,
    description: `Placed on ${id.slice(DEFAULT_MODEL.length + 1)} only; the pool queue still applies to that host.`
  };
}

class GpuHousekeeperAdapter extends LlmAdapter {
  constructor(config, attachments, llm) {
    super();
    this.config = config;
    this.attachments = attachments;
    this.llm = llm;
  }

  providerInfo(provider) {
    return { id: provider, name: "Pyash GPU Housekeeper" };
  }

  providerRetryPolicy(provider) {
    return resolveRetryPolicy({
      mode: "normal",
      maxRetries: 0,
      retryableCodes: ["SERVER", "TIMEOUT", "TRANSPORT"]
    }, `llm: provider "${provider}" retryPolicy`);
  }

  async listModels(provider) {
    if (provider !== PROVIDER) return [];
    return routableModels(this.config).map((id) => ({
      provider,
      id,
      ...describeModel(id),
      inputModalities: ["text", "image"]
    }));
  }

  async resolveModel(provider, model, signal) {
    if (signal?.aborted) throw new LlmError("Model lookup was cancelled", "ABORTED");
    if (provider !== PROVIDER || !routableModels(this.config).includes(model)) {
      throw new LlmError(`Unsupported Housekeeper model route: ${provider}/${model}`, "UNKNOWN_MODEL");
    }
    const efforts = model === GLIMMER_MODEL
      ? [
          { id: "low", name: "Low" },
          { id: "medium", name: "Medium" },
          { id: "high", name: "High" },
          { id: "xhigh", name: "Extra high" }
        ]
      : model === LLM_POOL_MODEL
        ? [
            { id: "low", name: "Low" },
            { id: "high", name: "High" },
            { id: "xhigh", name: "Extra high" }
          ]
        : [
            { id: "off", name: "Off" },
            { id: "low", name: "Low" },
            { id: "high", name: "High" },
            { id: "xhigh", name: "Extra high" }
          ];
    const contextWindow = contextWindowForModel(this.config, model);
    return {
      provider,
      id: model,
      name: describeModel(model).name,
      description: model === LLM_POOL_MODEL
        ? "Capability-filtered text, tool-call, and image requests run through the best eligible Housekeeper-managed chat model."
        : "Text, image, and tool-call requests run as durable Housekeeper jobs.",
      inputModalities: ["text", "image"],
      context: { contextWindow },
      defaultMaxTokens: this.config.maxTokens ?? defaultGenerationTokens(contextWindow),
      // `llm` defaults to low so undecorated pool calls stay on local GPUs;
      // explicit high/xhigh requests offload via stream(). Other models
      // keep the xhigh default.
      reasoning: { efforts, defaultEffort: model === LLM_POOL_MODEL ? "low" : "xhigh" }
    };
  }

  async *stream(options) {
    if (options.provider !== PROVIDER || !routableModels(this.config).includes(options.model)) {
      throw new LlmError(`Unsupported Housekeeper model route: ${options.provider}/${options.model}`, "UNKNOWN_MODEL");
    }
    // Only Housekeeper sees fleet capacity and selects CommandCode effort.
    if (this.config.highEffortOffload && options.model === LLM_POOL_MODEL
        && (options.reasoningEffort === "high" || options.reasoningEffort === "xhigh")
        && typeof this.llm?.stream === "function") {
      yield* this.llm.stream({
        ...options,
        provider: this.config.highEffortOffloadProvider,
        model: this.config.highEffortOffloadModel
      });
      return;
    }
    const glimmer = options.model === GLIMMER_MODEL;
    if (glimmer && options.purpose === "timeline-report") {
      throw new LlmError("Timeline reports disabled on Glimmer to preserve interactive capacity", "INVALID_REQUEST");
    }
    const headers = {
      "content-type": "application/json",
      ...attributionHeaders()
    };
    try {
      const contextWindow = contextWindowForModel(this.config, options.model);
      const payload = await buildOpenAiPayload(options, {
        defaultMaxTokens: this.config.maxTokens,
        contextWindow,
        attachments: this.attachments
      });
      yield* streamAndWait({
        baseUrl: this.config.managerUrl,
        model: options.model,
        payload,
        contextWindow,
        sessionId: options.sessionId,
        priority: glimmer && options.purpose === undefined ? 100 : undefined,
        vramRequiredMb: this.config.vramRequiredMb,
        timeoutMs: this.config.requestTimeoutMs,
        headers,
        signal: options.signal
      });
    } catch (error) {
      if (error instanceof LlmError) throw error;
      if (error instanceof HousekeeperError) {
        const code = error.code === "ABORTED" ? "ABORTED"
          : error.code === "TIMEOUT" ? "TIMEOUT"
            : error.code === "TRANSPORT" ? "TRANSPORT"
              : error.code === "SERVER" ? "SERVER"
                : error.code === "EMPTY_RESPONSE" ? "EMPTY_RESPONSE"
                  : error.code === "UNSUPPORTED_CONTENT" ? "UNSUPPORTED_CONTENT"
                    : error.code === "INVALID_CONFIG" ? "INVALID_CONFIG"
                      : error.code === "INVALID_RESPONSE" ? "INVALID_RESPONSE"
                        : error.code === "INVALID_REQUEST" ? "INVALID_REQUEST"
                          : error.code === "RATE_LIMIT" ? "RATE_LIMIT"
                            : error.code === "AUTH" ? "AUTH"
                              : "UNKNOWN";
        throw new LlmError(error.message, code, {
          ...(error.status ? { status: error.status } : {}),
          ...(error.retryAfterMs ? { providerRetryAfterMs: error.retryAfterMs } : {}),
          cause: error
        });
      }
      if (options.signal?.aborted) throw new LlmError("Model request was cancelled", "ABORTED", { cause: error });
      throw new LlmError(`GPU Housekeeper model request failed: ${error?.message ?? error}`, "TRANSPORT", { cause: error });
    }
  }
}

export function providerTracker(publish) {
  const active = new Map();
  return async function* (options, next) {
    if (!["openai", "openai-codex", "commandcode"].includes(options.provider)) {
      yield* next();
      return;
    }
    const id = randomUUID().slice(0, 8);
    active.set(id, { id, provider: options.provider, model: options.model,
      effort: options.reasoningEffort, status: "running", started: Date.now() });
    publish([...active.values()]);
    try {
      yield* next();
    } finally {
      active.delete(id);
      publish([...active.values()]);
    }
  };
}

function observeProviders(ctx) {
  const dir = join(homedir(), ".cache", "pyash-housekeeper");
  const file = join(dir, `streams-${process.pid}.json`);
  let writes = Promise.resolve();
  let disposed = false;
  // Serialize snapshots without delaying inference or exposing request bodies.
  const publish = (jobs) => {
    if (disposed) return;
    writes = writes.then(async () => {
      await mkdir(dir, { recursive: true, mode: 0o700 });
      const temp = `${file}.${randomUUID()}`;
      await writeFile(temp, JSON.stringify(jobs), { mode: 0o600, flag: "wx" });
      await rename(temp, file);
    }).catch(() => {});
  };
  publish([]);
  ctx.on("dispose", () => {
    disposed = true;
    return writes.then(() => unlink(file)).catch(() => {});
  });
  ctx.on("llm/stream", providerTracker(publish));
}

export function apply(ctx, config) {
  if (ctx.on) observeProviders(ctx);
  const adapter = new GpuHousekeeperAdapter(config, ctx.get("attachments"), ctx.llm);
  ctx.effect(() => ctx.llm.registerAdapter([PROVIDER], adapter));
}
