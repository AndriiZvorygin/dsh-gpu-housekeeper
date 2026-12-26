import { randomUUID } from "node:crypto";

const TERMINAL_STATES = new Set(["success", "fail", "cancelled"]);

/** Housekeeper forwards the JSON body to Strata, which decodes `image_url` data URLs itself. */
const IMAGE_MAX_PER_REQUEST = 8;
const IMAGE_MAX_PIXELS = 1024 * 1024;
const IMAGE_MAX_ENCODED_BYTES = 2 * 1024 * 1024;

export class HousekeeperError extends Error {
  constructor(message, { status, code, retryAfterMs, body } = {}) {
    super(message);
    this.name = "HousekeeperError";
    this.status = status;
    this.code = code ?? "HOUSEKEEPER_ERROR";
    this.retryAfterMs = retryAfterMs;
    this.body = body;
  }
}

export function fileToDataUrl(bytes, mediaType) {
  return `data:${mediaType};base64,${Buffer.from(bytes).toString("base64")}`;
}

function scopeImages(messages) {
  const current = messages.findLastIndex(message => message.role === "user");
  if (current < 0) return messages;
  const prompt = textOf(messages[current].content);
  // Only an explicit request can bring back the last image-bearing turn.
  const reuse = /^(?:please\s+)?(?:use|reuse|inspect|review|check|look at|compare(?: (?:it|this))?(?: with| to)?)\s+(?:(?:the|my|that)\s+)?(?:previous|earlier|last|prior)\s+(?:image|screenshot|photo|picture)s?\b/i.test(prompt.trim());
  const prior = reuse ? messages.findLastIndex((message, i) => i < current && message.role === "user"
    && Array.isArray(message.content) && message.content.some(block => block?.type === "image")) : -1;
  return messages.map((message, i) => {
    if (i >= current || i === prior || !Array.isArray(message.content)
        || !message.content.some(block => block?.type === "image")) return message;
    return { ...message, content: message.content.map(block => block?.type === "image"
      ? { type: "text", text: "[Earlier image omitted; reattach if needed.]" } : block) };
  });
}

function imageBlocksOf(messages) {
  const blocks = [];
  for (const message of messages ?? []) {
    if (!Array.isArray(message.content)) continue;
    for (const block of message.content) if (block?.type === "image") blocks.push(block);
  }
  return blocks;
}

function imageTarget(attachment) {
  const sourcePixels = Math.max(1, (attachment.width || 1) * (attachment.height || 1));
  const scale = Math.min(1, Math.sqrt(IMAGE_MAX_PIXELS / sourcePixels));
  return {
    width: Math.max(1, Math.floor((attachment.width || 1) * scale)),
    height: Math.max(1, Math.floor((attachment.height || 1) * scale)),
    // DSH request-image-v7 splits the byte budget: imageTargetBytes is the soft
    // encoded-byte target the quality ladder aims at, maxImageBytes the hard
    // ceiling. Both apply per image, not to the whole request.
    maxImageBytes: IMAGE_MAX_ENCODED_BYTES,
    imageTargetBytes: IMAGE_MAX_ENCODED_BYTES
  };
}

/** Keep the newest images that fit the route and mark earlier images as omitted. */
async function prepareRequestImages(messages, attachments, signal) {
  const blocks = imageBlocksOf(messages);
  const retained = blocks.filter((block) => block.offloaded !== true);
  const omittedCount = Math.max(0, retained.length - IMAGE_MAX_PER_REQUEST);
  const omittedBlocks = new Map(
    retained.slice(0, omittedCount).map((block, index) => [block, index + 1])
  );
  const selected = retained.slice(omittedCount);
  const versions = new Map();
  await Promise.all(selected.map(async (block) => {
    const attachment = block.attachment;
    if (!attachment || typeof attachment !== "object") {
      throw new HousekeeperError("Image attachment metadata is missing from the DSH request", { code: "INVALID_REQUEST" });
    }
    const version = await attachments.readImageRequest(attachment, imageTarget(attachment), signal);
    if (version?.mediaType === "image/webp") {
      // The attachment service re-encodes alpha images to WebP, but
      // llama.cpp's vision loader (stb_image) cannot decode it and answers
      // with a cryptic "Failed to load image or audio file" 400. Fail fast
      // with an actionable message instead of dispatching a doomed request.
      throw new HousekeeperError(
        "This image was encoded as WebP, which local vision models cannot decode. Reattach it as PNG or JPEG.",
        { code: "UNSUPPORTED_CONTENT" }
      );
    }
    versions.set(attachment.attachmentId, version);
  }));
  return { versions, omittedBlocks, omittedCount, totalImages: retained.length };
}

function textOf(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((block) => block?.type === "text" || block?.type === "reasoning")
    .map((block) => String(block.text ?? ""))
    .filter(Boolean)
    .join("\n");
}

function toolArguments(raw) {
  try {
    const value = typeof raw === "string" ? JSON.parse(raw) : raw;
    if (!value || typeof value !== "object" || Array.isArray(value)) return null;
    return typeof raw === "string" ? raw : JSON.stringify(value);
  } catch {
    return null;
  }
}

function openAiMessage(message, images) {
  if (message.role === "tool") {
    return {
      role: "tool",
      tool_call_id: String(message.toolCallId),
      content: textOf(message.content)
    };
  }

  const role = message.role === "developer" ? "system" : message.role;
  const content = Array.isArray(message.content) ? message.content : [];
  const reasoning = content
    .filter((block) => block?.type === "reasoning")
    .map((block) => String(block.text ?? ""))
    .filter(Boolean)
    .join("\n");
  const omitted = [];
  const toolCalls = content.filter(block => block?.type === "tool-call").map(block => {
    const args = toolArguments(block.arguments);
    if (args === null) omitted.push(block.name);
    // Historical projection only. Keep result IDs paired, never execute a placeholder.
    return { id: String(block.id), type: "function", function: { name: block.name, arguments: args ?? "{}" } };
  });
  const text = content
    .filter((block) => block?.type === "text")
    .map((block) => String(block.text ?? ""))
    .concat(omitted.length ? [`[Historical arguments omitted: invalid JSON object for ${omitted.join(", ")}.]`] : [])
    .filter(Boolean)
    .join("\n");

  const unsupported = content.find((block) => block?.type === "file");
  if (unsupported) {
    throw new HousekeeperError(
      "DSH did not project file content to text before the Housekeeper adapter",
      { code: "UNSUPPORTED_CONTENT" }
    );
  }
  const imageBlocks = content.filter((block) => block?.type === "image");

  if (message.role === "developer" && !text && !reasoning) return null;
  if (!imageBlocks.length) {
    const result = { role, content: text || null };
    if (reasoning && role === "assistant") result.reasoning_content = reasoning;
    if (toolCalls.length && role === "assistant") result.tool_calls = toolCalls;
    return result;
  }

  if (!images) {
    throw new HousekeeperError(
      "DSH image content requires the durable attachment service before the Housekeeper adapter",
      { code: "UNSUPPORTED_CONTENT" }
    );
  }
  const parts = [];
  if (text) parts.push({ type: "text", text });
  for (const block of imageBlocks) {
    if (block.offloaded === true) {
      const attachment = block.attachment ?? {};
      parts.push({ type: "text", text: `[image omitted: ${attachment.mediaType ?? "image"} ${attachment.width ?? "?"}x${attachment.height ?? "?"}]` });
      continue;
    }
    const omittedImageNumber = images.omittedBlocks.get(block);
    if (omittedImageNumber) {
      parts.push({
        type: "text",
        text: `[image ${omittedImageNumber} of ${images.totalImages} omitted: only the ${IMAGE_MAX_PER_REQUEST} most recent images in this request were attached]`
      });
      continue;
    }
    const version = images.versions.get(block.attachment?.attachmentId);
    if (!version) {
      throw new HousekeeperError("Image attachment was not prepared for the Housekeeper submission", { code: "INVALID_REQUEST" });
    }
    parts.push({ type: "image_url", image_url: { url: fileToDataUrl(version.data, version.mediaType), detail: "auto" } });
  }
  const result = { role, content: parts };
  if (reasoning && role === "assistant") result.reasoning_content = reasoning;
  if (toolCalls.length && role === "assistant") result.tool_calls = toolCalls;
  return result;
}

// DSH reserves the full completion allowance even before a model switch.
// At 262144 tokens this leaves 131072 for history after 65536 headroom.
export function defaultGenerationTokens(contextWindow) {
  if (!Number.isFinite(contextWindow) || contextWindow <= 0) return undefined;
  return Math.max(1, Math.min(65536, Math.floor(contextWindow / 4)));
}

export async function buildOpenAiPayload(options, { defaultMaxTokens, contextWindow, attachments } = {}) {
  const messages = [];
  if (typeof options.system === "string" && options.system.length > 0
      && !options.messages?.some((message) => message.role === "system")) {
    messages.push({ role: "system", content: options.system });
  }
  const scoped = scopeImages(options.messages ?? []);
  const images = attachments
    ? await prepareRequestImages(scoped, attachments, options.signal)
    : undefined;
  for (const message of scoped) {
    const projected = openAiMessage(message, images);
    if (projected) messages.push(projected);
  }
  if (images?.omittedCount) {
    const instructionIndex = messages.findIndex((message) => message.role !== "system");
    const omittedWord = images.omittedCount === 1 ? "image is" : "images are";
    messages.splice(instructionIndex < 0 ? messages.length : instructionIndex, 0, {
      role: "system",
      content: `Image-input limit: the request contained ${images.totalImages} images, but this route can include at most ${IMAGE_MAX_PER_REQUEST}. Only the ${IMAGE_MAX_PER_REQUEST} most recent images were attached; ${images.omittedCount} earlier ${omittedWord} marked in the conversation. Do not infer or guess the contents of omitted images. If they are needed, tell the user they were not received and ask them to resend them in batches of at most ${IMAGE_MAX_PER_REQUEST}; otherwise answer using the images that were included.`
    });
  }

  const payload = {
    model: options.model,
    messages,
    stream: true
  };
  if (options.tools?.length) {
    payload.tools = options.tools.map((tool) => ({
      type: "function",
      function: {
        name: tool.name,
        description: tool.description,
        parameters: tool.parameters
      }
    }));
  }
  if (options.temperature !== undefined) payload.temperature = options.temperature;
  const effectiveMax = options.maxTokens ?? defaultMaxTokens ?? defaultGenerationTokens(contextWindow);
  if (effectiveMax !== undefined && effectiveMax > 0) {
    payload.max_tokens = effectiveMax;
  }
  if (options.stop?.length) payload.stop = options.stop;
  if (options.reasoningEffort !== undefined) {
    const effort = String(options.reasoningEffort);
    if (options.model === "glimmer") {
      payload.chat_template_kwargs = { reasoning_effort: effort };
    } else {
      payload.reasoning_effort = effort;
    }
  }
  return payload;
}

function abortSignal(signal, timeoutMs) {
  const timeout = AbortSignal.timeout(Math.max(1, timeoutMs));
  return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

function retryAfter(response, body) {
  const bodySeconds = Number(body?.retryAfterSeconds);
  if (Number.isFinite(bodySeconds) && bodySeconds > 0) return Math.ceil(bodySeconds * 1000);
  const header = response.headers?.get?.("retry-after");
  if (!header) return undefined;
  const seconds = Number(header);
  if (Number.isFinite(seconds) && seconds > 0) return Math.ceil(seconds * 1000);
  const dateMs = Date.parse(header) - Date.now();
  return dateMs > 0 ? dateMs : undefined;
}

async function requestJson(url, {
  method = "GET",
  body,
  headers,
  signal,
  timeoutMs = 30000,
  fetchImpl = globalThis.fetch
} = {}) {
  let response;
  try {
    response = await fetchImpl(url, {
      method,
      headers: {
        accept: "application/json",
        ...(body === undefined ? {} : { "content-type": "application/json" }),
        ...headers
      },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      signal: abortSignal(signal, timeoutMs)
    });
  } catch (error) {
    const timedOut = error?.name === "TimeoutError";
    const aborted = signal?.aborted;
    throw new HousekeeperError(
      aborted ? "Model request was cancelled"
        : timedOut ? "GPU Housekeeper request timed out"
          : `GPU Housekeeper request failed: ${error?.message ?? error}`,
      { code: aborted ? "ABORTED" : timedOut ? "TIMEOUT" : "TRANSPORT", body: error }
    );
  }

  const raw = await response.text();
  let value;
  try {
    value = raw ? JSON.parse(raw) : {};
  } catch {
    value = { error: raw || response.statusText || "invalid JSON response" };
  }
  if (!response.ok) {
    throw new HousekeeperError(
      String(value.error ?? value.message ?? response.statusText ?? `HTTP ${response.status}`),
      {
        status: response.status,
        code: response.status === 429 ? "RATE_LIMIT"
          : response.status === 408 ? "TIMEOUT"
            : response.status === 401 || response.status === 403 ? "AUTH"
              : response.status >= 500 ? "SERVER" : "INVALID_REQUEST",
        retryAfterMs: retryAfter(response, value),
        body: value
      }
    );
  }
  return value;
}

function finiteCount(value) {
  const number = Number(value);
  return Number.isFinite(number) && number >= 0 ? Math.trunc(number) : undefined;
}

function openAiUsage(usage) {
  if (!usage || typeof usage !== "object") return undefined;
  const promptTokens = finiteCount(usage.prompt_tokens ?? usage.input_tokens) ?? 0;
  const completionTokens = finiteCount(usage.completion_tokens ?? usage.output_tokens) ?? 0;
  const promptDetails = usage.prompt_tokens_details ?? usage.input_tokens_details ?? {};
  const cachedTokens = finiteCount(promptDetails.cached_tokens ?? usage.cache_read_input_tokens) ?? 0;
  const usageValue = {
    inputTokens: Math.max(0, promptTokens - cachedTokens),
    outputTokens: completionTokens
  };
  const totalTokens = finiteCount(usage.total_tokens);
  if (totalTokens !== undefined) usageValue.totalTokens = totalTokens;
  if (cachedTokens > 0) usageValue.cacheReadTokens = cachedTokens;
  const reasoningTokens = finiteCount(usage.completion_tokens_details?.reasoning_tokens);
  if (reasoningTokens !== undefined) usageValue.reasoningTokens = reasoningTokens;
  return { type: "usage", usage: usageValue };
}

function textFromDelta(value) {
  if (typeof value === "string") return value;
  if (!Array.isArray(value)) return "";
  return value.map((part) => typeof part?.text === "string" ? part.text : "").join("");
}

function createOpenAiStreamTranslator() {
  const blocks = new Map();
  let nextBlockIndex = 0;
  let streamedUsage;

  const ensureBlock = (key, blockType) => {
    let block = blocks.get(key);
    const chunks = [];
    if (!block) {
      block = { key, index: nextBlockIndex++, blockType, value: { text: "" } };
      blocks.set(key, block);
      chunks.push({ type: "block-start", index: block.index, blockType });
    }
    return { block, chunks };
  };

  const push = (chunk) => {
    if (!chunk || typeof chunk !== "object" || Array.isArray(chunk)) {
      throw new HousekeeperError("Strata returned a malformed stream chunk", { code: "INVALID_RESPONSE", body: chunk });
    }
    if (chunk.usage && typeof chunk.usage === "object") streamedUsage = chunk.usage;
    const choices = Array.isArray(chunk.choices) ? chunk.choices : [];
    const choice = choices.find((candidate) => candidate?.index === 0) ?? choices[0];
    const delta = choice?.delta;
    if (!delta || typeof delta !== "object") return [];

    const output = [];
    const appendText = (kind, text) => {
      if (!text) return;
      const { block, chunks } = ensureBlock(kind, kind);
      output.push(...chunks);
      block.value.text += text;
      output.push({
        type: kind === "text" ? "text-delta" : "reasoning-delta",
        index: block.index,
        text
      });
    };
    const content = textFromDelta(delta.content);
    appendText("text", content);
    appendText("reasoning", textFromDelta(delta.reasoning_content ?? delta.reasoning));
    if (!content && typeof delta.refusal === "string") appendText("text", delta.refusal);

    // Tool deltas can end mid-argument. Publish only validated calls from the
    // canonical response; text and reasoning still stream immediately.
    return output;
  };

  const reconcile = (response, resolvedModel) => {
    const canonical = chunksFromResponse(response);
    const finalBlocks = canonical.filter((chunk) => chunk.type === "block-end").map((chunk) => chunk.block);
    const canonicalUsage = canonical.find((chunk) => chunk.type === "usage");
    const canonicalFinish = canonical.find((chunk) => chunk.type === "finish");
    const output = [];
    const matched = new Set();
    let finalToolOrdinal = 0;
    for (const finalBlock of finalBlocks) {
      const key = finalBlock.type === "tool-call" ? `tool:${finalToolOrdinal++}` : finalBlock.type;
      const { block: partial, chunks } = ensureBlock(key, finalBlock.type);
      output.push(...chunks);
      if (matched.has(partial.key) || partial.blockType !== finalBlock.type) {
        throw new HousekeeperError("Strata stream chunks did not match the final response", { code: "INVALID_RESPONSE", body: response });
      }
      matched.add(partial.key);

      if (finalBlock.type === "text" || finalBlock.type === "reasoning") {
        const current = partial.value.text;
        if (finalBlock.text.startsWith(current)) {
          const suffix = finalBlock.text.slice(current.length);
          if (suffix) {
            output.push({
              type: finalBlock.type === "text" ? "text-delta" : "reasoning-delta",
              index: partial.index,
              text: suffix
            });
          }
        }
        // A Housekeeper reload re-executes the job from scratch, so the
        // regenerated text need not extend the prefix streamed before the
        // restart. The canonical final response wins; close the block with
        // it instead of failing the turn over text already delivered.
        partial.value = finalBlock;
      } else {
        output.push({
          type: "tool-call-delta", index: partial.index, id: finalBlock.id,
          name: finalBlock.name, argumentsDelta: finalBlock.arguments
        });
      }
      output.push({ type: "block-end", index: partial.index, block: finalBlock });
    }

    // A regenerated answer after a Housekeeper reload may drop a block
    // streamed before the restart (for example reasoning). Close such blocks
    // with the partial value rather than failing the turn.
    for (const block of blocks.values()) {
      if (!matched.has(block.key)) {
        output.push({
          type: "block-end",
          index: block.index,
          block: { type: block.blockType, text: block.value.text }
        });
      }
    }
    const usage = canonicalUsage ?? openAiUsage(streamedUsage);
    if (usage) output.push(usage);
    const finish = canonicalFinish ?? { type: "finish", reason: { kind: "stop" } };
    output.push(resolvedModel === undefined ? finish : { ...finish, resolvedModel });
    return output;
  };

  return { push, reconcile };
}

async function cancelAcceptedJob(base, remoteJobId, headers, fetchImpl) {
  try {
    await requestJson(`${base}/cancel`, {
      method: "POST",
      body: { remoteJobId },
      headers,
      timeoutMs: 3000,
      fetchImpl
    });
  } catch {
    // Preserve the original failure if best-effort remote cancellation fails.
  }
}

// The Housekeeper accepts each model route as a distinct envelope: qwen4 ids
// (pool or host pin) run as Strata jobs, `glimmer` as a Glimmer job, and `llm`
// as a logical request resolved to a capability-compatible chat model.
export function jobEnvelopeForModel(model) {
  const normalized = String(model ?? "").trim().toLowerCase();
  if (normalized === "llm") return { runtimeName: "llm", jobKind: "llm-chat" };
  if (normalized === "glimmer") return { runtimeName: "glimmer", jobKind: "glimmer-chat" };
  return { runtimeName: "strata", jobKind: "strata-chat" };
}

function firstHousekeeperText(...values) {
  for (const value of values) {
    const text = String(value ?? "").trim();
    if (text) return text;
  }
  return "";
}

export function canonicalHousekeeperModel({
  requestedModel,
  runtimeName,
  profileName,
  routeModel,
  resultModel
}) {
  const requested = firstHousekeeperText(requestedModel);
  const runtime = firstHousekeeperText(runtimeName).toLowerCase();
  const profile = firstHousekeeperText(profileName);
  const route = firstHousekeeperText(routeModel);
  const result = firstHousekeeperText(resultModel);
  const resolved = route || profile || result;
  const resolvedLower = resolved.toLowerCase();
  const requestedLower = requested.toLowerCase();
  const looksLikeGlimmer = requestedLower === "glimmer"
    || runtime === "glimmer"
    || resolvedLower === "glimmer"
    || resolvedLower.includes("glimmer");

  if (looksLikeGlimmer) return "glimmer";
  if (resolved && resolvedLower !== requestedLower) return resolved;
  return requested || resolved || "llm";
}

function llmPoolRequirements(payload, contextWindow) {
  const capabilities = ["text"];
  if (Array.isArray(payload?.tools) && payload.tools.length > 0) {
    capabilities.push("tools");
  }
  const hasImage = (Array.isArray(payload?.messages) ? payload.messages : []).some((message) =>
    Array.isArray(message?.content) && message.content.some((part) =>
      part?.type === "image_url" || (part?.image_url && typeof part.image_url.url === "string")
    )
  );
  if (hasImage) capabilities.push("image");
  const parsedContext = Number(contextWindow);
  return {
    capabilities,
    ...(Number.isSafeInteger(parsedContext) && parsedContext > 0 ? { contextLength: parsedContext } : {})
  };
}

function sleepAbortable(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new HousekeeperError("Model request was cancelled", { code: "ABORTED" }));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener?.("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new HousekeeperError("Model request was cancelled", { code: "ABORTED" }));
    };
    signal?.addEventListener?.("abort", onAbort, { once: true });
  });
}

// Poll the durable job, absorbing transient transport failures. The
// Housekeeper container can be recreated (begin.sh) while a job runs; the
// new instance restores the job from its durable record, so a failed poll
// must never cancel it. Retry with backoff until the deadline; only abort
// or the deadline ends the wait. Returns null when the deadline passes
// while waiting. The chunk cursor is kept across retries: the wait endpoint
// tolerates a stale cursor by waiting for the terminal result.
async function waitForJobStatus({
  base, remoteJobId, consumed, deadline, headers, signal, fetchImpl
}) {
  let backoffMs = 500;
  for (;;) {
    if (signal?.aborted) {
      throw new HousekeeperError("Model request was cancelled", { code: "ABORTED" });
    }
    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) return null;
    const waitMs = Math.min(20000, Math.max(0, remainingMs - 1000));
    try {
      return await requestJson(
        `${base}/job/${encodeURIComponent(remoteJobId)}/wait?timeoutMs=${waitMs}&after=${consumed}`,
        { headers, signal, timeoutMs: waitMs + 5000, fetchImpl }
      );
    } catch (error) {
      if (signal?.aborted) {
        throw new HousekeeperError("Model request was cancelled", { code: "ABORTED", body: error });
      }
      const retryable = error instanceof HousekeeperError
        && ["TRANSPORT", "TIMEOUT", "SERVER"].includes(error.code);
      if (!retryable) throw error;
      const sleepMs = Math.min(backoffMs, Math.max(0, deadline - Date.now()));
      backoffMs = Math.min(backoffMs * 2, 10000);
      if (sleepMs <= 0) return null;
      await sleepAbortable(sleepMs, signal);
    }
  }
}

export async function* streamAndWait({
  baseUrl,
  model,
  payload,
  contextWindow = 0,
  sessionId,
  priority,
  vramRequiredMb,
  timeoutMs = 3600000,
  headers,
  signal,
  fetchImpl = globalThis.fetch,
  handleId = `dsh-gpu-${randomUUID()}`
}) {
  const base = String(baseUrl ?? "").trim().replace(/\/+$/u, "");
  if (!/^https?:\/\//u.test(base)) {
    throw new HousekeeperError("managerUrl must be an http(s) URL", { code: "INVALID_CONFIG" });
  }

  const submitted = await requestJson(`${base}/submit`, {
    method: "POST",
    body: {
      handleId,
      runtimeName: jobEnvelopeForModel(model).runtimeName,
      profileName: model,
      ...(priority === undefined ? {} : { priority }),
      ...(sessionId ? { sessionAffinityKey: String(sessionId) } : {}),
      jobSpec: {
        kind: jobEnvelopeForModel(model).jobKind,
        payload: {
          ...payload,
          stream: true,
          // Ask the OpenAI-compatible backend to emit token usage on the final
          // stream/result chunk. Without this the Housekeeper job result carries
          // no `usage`, so DSH records `data.usage = null` and ccusage skips the
          // row. The facade endpoint already forces this; the /submit job path
          // only honours it when the payload carries it.
          stream_options: { ...(payload?.stream_options ?? {}), include_usage: true }
        },
        ...(String(model ?? "").trim().toLowerCase() === "llm"
          ? { poolRequirements: llmPoolRequirements(payload, contextWindow) }
          : {}),
        resourceRequest: { vramRequiredMb }
      }
    },
    headers,
    signal,
    timeoutMs: Math.min(timeoutMs, 30000),
    fetchImpl
  });
  if (submitted.accepted !== true || !submitted.remoteJobId) {
    throw new HousekeeperError(
      String(submitted.error ?? "GPU Housekeeper did not accept the model job"),
      { code: submitted.code ?? "SERVER", body: submitted }
    );
  }

  const remoteJobId = String(submitted.remoteJobId);
  const deadline = Date.now() + timeoutMs;
  const translator = createOpenAiStreamTranslator();
  let consumed = 0;
  let terminal = false;
  try {
    while (Date.now() < deadline) {
      const status = await waitForJobStatus({
        base, remoteJobId, consumed, deadline, headers, signal, fetchImpl
      });
      if (!status) break; // deadline passed while waiting
      const chunks = Array.isArray(status.chunks) ? status.chunks : [];
      for (const chunk of chunks) yield* translator.push(chunk);
      consumed += chunks.length;

      const state = String(status.status ?? "").toLowerCase();
      if (state === "success") {
        terminal = true;
        const requestedModel = String(model ?? "").trim();
        const hasHousekeeperModel = [
          status.route?.resolvedModel,
          status.profileName,
          status.result?.model
        ].some((value) => typeof value === "string" && value.trim().length > 0);
        const resolvedModel = hasHousekeeperModel
          ? canonicalHousekeeperModel({
            requestedModel,
            runtimeName: status.runtimeName,
            profileName: status.profileName,
            routeModel: status.route?.resolvedModel,
            resultModel: status.result?.model
          })
          : "";
        const effectiveResolvedModel = resolvedModel
          && resolvedModel.toLowerCase() !== requestedModel.toLowerCase()
          ? resolvedModel
          : undefined;
        yield* translator.reconcile(status.result, effectiveResolvedModel);
        return;
      }
      if (TERMINAL_STATES.has(state)) {
        terminal = true;
        throw new HousekeeperError(
          String(status.error?.message ?? status.error ?? status.message ?? `GPU Housekeeper job ${state}`),
          { code: "HOUSEKEEPER_JOB_FAILED", body: status }
        );
      }
    }
    throw new HousekeeperError("GPU Housekeeper job exceeded the configured request timeout", { code: "TIMEOUT" });
  } catch (error) {
    if (signal?.aborted) {
      throw new HousekeeperError("Model request was cancelled", { code: "ABORTED", body: error });
    }
    throw error;
  } finally {
    if (!terminal) await cancelAcceptedJob(base, remoteJobId, headers, fetchImpl);
  }
}

export function chunksFromResponse(response) {
  const choice = response?.choices?.[0];
  const message = choice?.message;
  if (!message || typeof message !== "object") {
    throw new HousekeeperError("Strata response did not contain a chat-completion message", { code: "INVALID_RESPONSE", body: response });
  }

  const chunks = [];
  let index = 0;
  const addBlock = (block) => {
    chunks.push({ type: "block-start", index, blockType: block.type });
    if (block.type === "text") chunks.push({ type: "text-delta", index, text: block.text });
    if (block.type === "reasoning") chunks.push({ type: "reasoning-delta", index, text: block.text });
    if (block.type === "tool-call") {
      chunks.push({
        type: "tool-call-delta",
        index,
        id: block.id,
        name: block.name,
        argumentsDelta: block.arguments
      });
    }
    chunks.push({ type: "block-end", index, block });
    index += 1;
  };

  const reasoning = String(message.reasoning_content ?? response.thinking ?? "");
  if (reasoning) addBlock({ type: "reasoning", text: reasoning });
  let text = "";
  if (typeof message.content === "string") text = message.content;
  else if (Array.isArray(message.content)) {
    text = message.content.map((part) => typeof part?.text === "string" ? part.text : "").join("");
  }
  if (!text && typeof message.refusal === "string") text = message.refusal;
  const calls = Array.isArray(message.tool_calls) ? message.tool_calls : [];
  const toolCalls = calls.map((call, i) => ({
    type: "tool-call",
    id: String(call?.id ?? `dsh-call-${i}`),
    name: String(call?.function?.name ?? ""),
    arguments: toolArguments(call?.function?.arguments)
  }));
  const invalid = toolCalls.some(call => !call.name || call.arguments === null);
  if (invalid) {
    text += `${text ? "\n" : ""}Housekeeper: invalid tool call. No calls from this response were dispatched.`;
  }
  if (text) addBlock({ type: "text", text });
  if (!invalid) toolCalls.forEach(addBlock);
  if (index === 0) {
    throw new HousekeeperError("Strata returned an empty assistant response", { code: "EMPTY_RESPONSE", body: response });
  }

  const usageChunk = openAiUsage(response.usage);
  if (usageChunk) chunks.push(usageChunk);

  const finishReason = String(choice.finish_reason ?? "stop").toLowerCase();
  const reason = !invalid && toolCalls.length
    ? { kind: "tool-calls" }
    : finishReason === "length"
      ? { kind: "max-tokens" }
      : { kind: "stop" };
  chunks.push({ type: "finish", reason });
  return chunks;
}
