import assert from "node:assert/strict";
import test from "node:test";
import { buildOpenAiPayload, chunksFromResponse, streamAndWait } from "../housekeeper-client.js";

test("project broken history safely without changing the session or valid siblings", async () => {
  const broken = '{"content":"' + "x".repeat(5718);
  const valid = '{ "command": "pwd" }';
  const messages = [
    { role: "assistant", content: [
      { type: "tool-call", name: "write", id: "a", arguments: broken },
      { type: "tool-call", name: "bash", id: "b", arguments: valid }
    ] },
    { role: "tool", toolCallId: "a", content: [{ type: "text", text: "parse failure" }] },
    { role: "user", content: [{ type: "text", text: "continue" }] }
  ];
  const result = await buildOpenAiPayload({ model: "qwen4", messages });
  const [a, b] = result.messages[0].tool_calls;
  assert.deepEqual(JSON.parse(a.function.arguments), {});
  assert.match(result.messages[0].content, /invalid JSON/);
  assert.equal(result.messages[1].tool_call_id, a.id);
  assert.equal(result.messages[2].content, "continue");
  assert.equal(b.function.arguments, valid);
  assert.equal(messages[0].content[0].arguments, broken);
});

test("never dispatch malformed generated arguments or substitute executable defaults", () => {
  for (const args of ['{"command":"secret"', '[]', 'null', '']) {
    const chunks = chunksFromResponse({ choices: [{ finish_reason: "tool_calls", message: {
      tool_calls: [{ id: "a", function: { name: "bash", arguments: args } }]
    } }] });
    assert.equal(chunks.at(-1).reason.kind, "stop");
    assert.ok(!chunks.some(c => c.type === "tool-call-delta"));
    assert.doesNotMatch(JSON.stringify(chunks), /secret/);
  }
});

test("maps DSH messages and tools to Strata chat format", async () => {
  const payload = await buildOpenAiPayload({
    model: "qwen4",
    system: "A system prompt",
    messages: [
      { role: "user", content: [{ type: "text", text: "Hello" }] },
      {
        role: "assistant",
        content: [{ type: "tool-call", id: "call-1", name: "read", arguments: "{\"path\":\"a\"}" }]
      },
      { role: "tool", toolCallId: "call-1", content: [{ type: "text", text: "contents" }] }
    ],
    tools: [{ name: "read", description: "Read a file", parameters: { type: "object" } }],
    temperature: 0.2,
    stop: ["END"],
    reasoningEffort: "high"
  }, { defaultMaxTokens: 4096 });

  assert.deepEqual(payload.messages, [
    { role: "system", content: "A system prompt" },
    { role: "user", content: "Hello" },
    {
      role: "assistant",
      content: null,
      tool_calls: [{
        id: "call-1",
        type: "function",
        function: { name: "read", arguments: "{\"path\":\"a\"}" }
      }]
    },
    { role: "tool", tool_call_id: "call-1", content: "contents" }
  ]);
  assert.equal(payload.max_tokens, 4096);
  assert.equal(payload.reasoning_effort, "high");
  assert.equal(payload.stream, true);
  assert.equal(payload.tools[0].function.name, "read");
});

test("routes Glimmer reasoning effort through its chat-template controls", async () => {
  const glimmer = await buildOpenAiPayload({
    model: "glimmer",
    messages: [],
    reasoningEffort: "xhigh"
  });
  assert.deepEqual(glimmer.chat_template_kwargs, { reasoning_effort: "xhigh" });
  assert.equal(glimmer.reasoning_effort, undefined);

  const qwen4 = await buildOpenAiPayload({
    model: "qwen4",
    messages: [],
    reasoningEffort: "xhigh"
  });
  assert.equal(qwen4.reasoning_effort, "xhigh");
  assert.equal(qwen4.chat_template_kwargs, undefined);
});

test("reserves at most a quarter of the context for generation by default", async () => {
  // With neither per-request nor configured maxTokens, the default leaves room
  // for prompt messages and compaction headroom: DSH compaction requires
  // messageBudget = contextWindow - maxTokens to exceed its headroomTokens.
  const defaulted = await buildOpenAiPayload(
    { model: "qwen4", messages: [] },
    { contextWindow: 262144 }
  );
  assert.equal(defaulted.max_tokens, 65536);
  const smaller = await buildOpenAiPayload({ model: "qwen4", messages: [] }, { contextWindow: 131072 });
  assert.equal(smaller.max_tokens, 32768);

  // A configured maxTokens is honored (it wins over the reserve default).
  const configured = await buildOpenAiPayload(
    { model: "qwen4", messages: [] },
    { defaultMaxTokens: 50000, contextWindow: 262144 }
  );
  assert.equal(configured.max_tokens, 50000);

  // An explicit per-request maxTokens can still lower it.
  const lowered = await buildOpenAiPayload(
    { model: "qwen4", messages: [], maxTokens: 1024 },
    { defaultMaxTokens: 50000, contextWindow: 262144 }
  );
  assert.equal(lowered.max_tokens, 1024);

  // Without a context window and without a configured default, no budget is
  // imposed and the configured-only default passes through.
  const configuredOnly = await buildOpenAiPayload(
    { model: "qwen4", messages: [] },
    { defaultMaxTokens: 4096 }
  );
  assert.equal(configuredOnly.max_tokens, 4096);
  const bare = await buildOpenAiPayload({ model: "qwen4", messages: [] }, {});
  assert.equal(bare.max_tokens, undefined);
});

test("reconstructs text, reasoning, tool calls, usage, and finish", () => {
  const chunks = chunksFromResponse({
    choices: [{
      finish_reason: "tool_calls",
      message: {
        reasoning_content: "Need a tool",
        content: "Reading now",
        tool_calls: [{ id: "call-2", function: { name: "read", arguments: "{}" } }]
      }
    }],
    usage: {
      prompt_tokens: 17,
      completion_tokens: 6,
      total_tokens: 23,
      prompt_tokens_details: { cached_tokens: 4 },
      completion_tokens_details: { reasoning_tokens: 2 }
    }
  });

  assert.deepEqual(chunks.filter((chunk) => chunk.type === "finish"), [
    { type: "finish", reason: { kind: "tool-calls" } }
  ]);
  assert.deepEqual(chunks.find((chunk) => chunk.type === "usage"), {
    type: "usage",
    usage: { inputTokens: 13, outputTokens: 6, totalTokens: 23, cacheReadTokens: 4, reasoningTokens: 2 }
  });
  assert.ok(chunks.some((chunk) => chunk.type === "tool-call-delta" && chunk.id === "call-2"));
  assert.ok(chunks.some((chunk) => chunk.type === "reasoning-delta" && chunk.text === "Need a tool"));
});

test("streams Strata deltas and reconciles a canonical result without terminal chunks", async () => {
  const calls = [];
  const received = [];
  const usage = {
    prompt_tokens: 17,
    completion_tokens: 6,
    total_tokens: 23,
    prompt_tokens_details: { cached_tokens: 4 },
    completion_tokens_details: { reasoning_tokens: 2 }
  };
  const firstChunks = [
    { choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] },
    { choices: [{ index: 0, delta: { content: "hel" }, finish_reason: null }] },
    { choices: [{ index: 0, delta: { reasoning_content: "Think" }, finish_reason: null }] },
    { choices: [{ index: 0, delta: { tool_calls: [{
      index: 0,
      id: "call-1",
      function: { name: "read", arguments: '{"path":' }
    }] }, finish_reason: null }] },
    { choices: [], usage }
  ];
  const fetchImpl = async (url, init) => {
    const parsed = new URL(String(url));
    calls.push({ url: parsed, init });
    if (parsed.pathname === "/submit") {
      const submitted = JSON.parse(init.body);
      assert.equal(submitted.runtimeName, "strata");
      assert.equal(submitted.profileName, "qwen4");
      assert.equal(submitted.sessionAffinityKey, "session-1");
      assert.equal(submitted.jobSpec.payload.stream, true);
      assert.deepEqual(submitted.jobSpec.resourceRequest, { vramRequiredMb: 20000 });
      return Response.json({ accepted: true, remoteJobId: "job 1" });
    }
    assert.equal(parsed.pathname, "/job/job%201/wait");
    const after = Number(parsed.searchParams.get("after"));
    if (after === 0) {
      assert.equal(parsed.searchParams.get("timeoutMs") !== null, true);
      return Response.json({ status: "running", chunks: firstChunks });
    }
    assert.equal(after, firstChunks.length);
    assert.ok(!received.some(chunk => chunk.type === "tool-call-delta"));
    assert.equal(received.filter((chunk) => chunk.type === "text-delta").map((chunk) => chunk.text).join(""), "hel");
    return Response.json({
      status: "success",
      result: {
        choices: [{
          finish_reason: "tool_calls",
          message: {
            reasoning_content: "Think it through",
            content: "hello",
            tool_calls: [{ id: "call-1", function: { name: "read", arguments: '{"path":"a"}' } }]
          }
        }],
        usage
      }
    });
  };

  for await (const chunk of streamAndWait({
    baseUrl: "http://housekeeper.test/",
    model: "qwen4",
    payload: { model: "qwen4", messages: [], stream: false },
    sessionId: "session-1",
    vramRequiredMb: 20000,
    timeoutMs: 60000,
    headers: { "user-agent": "dsh-test" },
    fetchImpl,
    handleId: "test-handle"
  })) received.push(chunk);

  assert.deepEqual(calls.map(({ url }) => url.searchParams.get("after")), [null, "0", String(firstChunks.length)]);
  assert.equal(calls[0].init.headers["user-agent"], "dsh-test");
  assert.equal(received.filter((chunk) => chunk.type === "text-delta").map((chunk) => chunk.text).join(""), "hello");
  assert.equal(received.filter((chunk) => chunk.type === "reasoning-delta").map((chunk) => chunk.text).join(""), "Think it through");
  assert.equal(received.filter((chunk) => chunk.type === "tool-call-delta").map((chunk) => chunk.argumentsDelta).join(""), '{"path":"a"}');
  assert.ok(received.some((chunk) => chunk.type === "block-end" && chunk.block.type === "tool-call" && chunk.block.name === "read"));
  assert.deepEqual(received.filter((chunk) => chunk.type === "usage"), [{
    type: "usage",
    usage: { inputTokens: 13, outputTokens: 6, totalTokens: 23, cacheReadTokens: 4, reasoningTokens: 2 }
  }]);
  assert.deepEqual(received.at(-1), { type: "finish", reason: { kind: "tool-calls" } });
});

test("uses terminal OpenAI chunks once before reconciling the assembled response", async () => {
  const received = [];
  let waitCount = 0;
  const fetchImpl = async (url, init) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      assert.equal(JSON.parse(init.body).jobSpec.payload.stream, true);
      return Response.json({ accepted: true, remoteJobId: "job-final-chunk" });
    }
    if (parsed.pathname.endsWith("/wait")) {
      waitCount += 1;
      if (waitCount === 1) {
        assert.equal(parsed.searchParams.get("after"), "0");
        return Response.json({ status: "running", chunks: [
          { choices: [{ index: 0, delta: { content: "hel" }, finish_reason: null }] }
        ] });
      }
      assert.equal(parsed.searchParams.get("after"), "1");
      return Response.json({ status: "success", chunks: [
        { choices: [{ index: 0, delta: { content: "lo" }, finish_reason: null }] }
      ], result: { choices: [{ finish_reason: "stop", message: { content: "hello" } }] } });
    }
    throw new Error(`unexpected request: ${parsed.pathname}`);
  };

  for await (const chunk of streamAndWait({
    baseUrl: "http://housekeeper.test",
    model: "qwen4",
    payload: { model: "qwen4", messages: [] },
    vramRequiredMb: 10000,
    timeoutMs: 60000,
    fetchImpl
  })) received.push(chunk);

  assert.equal(received.filter((chunk) => chunk.type === "text-delta").map((chunk) => chunk.text).join(""), "hello");
  assert.deepEqual(received.at(-1), { type: "finish", reason: { kind: "stop" } });
});

test("survives a Housekeeper reload during polling without cancelling the job", async () => {
  const received = [];
  let waitCalls = 0;
  const fetchImpl = async (url, init) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      return Response.json({ accepted: true, remoteJobId: "job-reload" });
    }
    assert.equal(parsed.pathname, "/job/job-reload/wait");
    waitCalls += 1;
    if (waitCalls === 1) {
      // First poll delivers a partial generation.
      return Response.json({ status: "running", chunks: [
        { choices: [{ index: 0, delta: { content: "hel" }, finish_reason: null }] }
      ] });
    }
    if (waitCalls === 2) {
      // Housekeeper container is being recreated: connection refused.
      throw new TypeError("fetch failed: connect ECONNREFUSED 127.0.0.1:18886");
    }
    if (waitCalls === 3) {
      // Still warming up: the poll times out.
      const error = new Error("The operation timed out");
      error.name = "TimeoutError";
      throw error;
    }
    // Restored instance: the job was re-executed from scratch and the
    // chunk window was reset, so only the terminal result is returned.
    return Response.json({
      status: "success",
      chunks: [],
      result: { choices: [{ finish_reason: "stop", message: { content: "hello" } }] }
    });
  };

  for await (const chunk of streamAndWait({
    baseUrl: "http://housekeeper.test",
    model: "qwen4",
    payload: { model: "qwen4", messages: [] },
    vramRequiredMb: 10000,
    timeoutMs: 60000,
    fetchImpl
  })) received.push(chunk);

  assert.equal(waitCalls, 4);
  // The job was never cancelled: the durable record survives the reload.
  assert.ok(!received.some((chunk) => chunk.type === "error"));
  assert.deepEqual(received.at(-1), { type: "finish", reason: { kind: "stop" } });
  // The block-end carries the authoritative final text, not the partial.
  const textEnd = received.filter((chunk) => chunk.type === "block-end" && chunk.block.type === "text");
  assert.equal(textEnd.length, 1);
  assert.equal(textEnd[0].block.text, "hello");
});

test("reconciles a regenerated answer whose text does not extend the streamed prefix", async () => {
  const received = [];
  let waitCalls = 0;
  const fetchImpl = async (url) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      return Response.json({ accepted: true, remoteJobId: "job-regenerated" });
    }
    assert.equal(parsed.pathname, "/job/job-regenerated/wait");
    waitCalls += 1;
    if (waitCalls === 1) {
      return Response.json({ status: "running", chunks: [
        { choices: [{ index: 0, delta: { content: "partial" }, finish_reason: null }] },
        { choices: [{ index: 0, delta: { reasoning_content: "thinking" }, finish_reason: null }] }
      ] });
    }
    // Regeneration after a reload produced different text and no reasoning.
    return Response.json({
      status: "success",
      chunks: [],
      result: { choices: [{ finish_reason: "stop", message: { content: "regenerated answer" } }] }
    });
  };

  for await (const chunk of streamAndWait({
    baseUrl: "http://housekeeper.test",
    model: "qwen4",
    payload: { model: "qwen4", messages: [] },
    vramRequiredMb: 10000,
    timeoutMs: 60000,
    fetchImpl
  })) received.push(chunk);

  assert.deepEqual(received.at(-1), { type: "finish", reason: { kind: "stop" } });
  const textEnd = received.filter((chunk) => chunk.type === "block-end" && chunk.block.type === "text");
  assert.equal(textEnd.length, 1);
  assert.equal(textEnd[0].block.text, "regenerated answer");
  // The streamed reasoning block is closed out instead of failing the turn.
  assert.ok(received.some((chunk) => chunk.type === "block-end" && chunk.block.type === "reasoning"));
});

test("projects DSH image blocks to OpenAI image_url data URLs with an offloaded placeholder", async () => {
  const attachments = {
    readImageRequest: async (ref, target, signal) => {
      assert.equal(ref.attachmentId, "sha256:9f0d");
      assert.ok(target.width <= 1024 * 1024);
      assert.equal(target.maxImageBytes, 2 * 1024 * 1024);
      assert.equal(target.imageTargetBytes, 2 * 1024 * 1024);
      assert.equal(target.maxBytes, undefined);
      return { data: Buffer.from("fake-bytes"), mediaType: "image/jpeg", bytes: 10, width: 100, height: 100 };
    }
  };
  const payload = await buildOpenAiPayload({
    model: "qwen4",
    messages: [
      {
        role: "user",
        content: [
          { type: "text", text: "What is in this picture?" },
          { type: "image", attachment: { attachmentId: "sha256:9f0d", mediaType: "image/jpeg", bytes: 10, width: 3000, height: 3000 }, offloaded: false },
          { type: "image", attachment: { attachmentId: "sha256:old", mediaType: "image/png", bytes: 8, width: 400, height: 400 }, offloaded: true }
        ]
      }
    ]
  }, { defaultMaxTokens: 4096, attachments });

  assert.deepEqual(payload.messages, [
    {
      role: "user",
      content: [
        { type: "text", text: "What is in this picture?" },
        { type: "image_url", image_url: { url: "data:image/jpeg;base64,ZmFrZS1ieXRlcw==", detail: "auto" } },
        { type: "text", text: "[image omitted: image/png 400x400]" }
      ]
    }
  ]);
});

test("passes WebP request versions through; the Housekeeper transcodes them to PNG", async () => {
  const attachments = {
    readImageRequest: async () => ({
      data: Buffer.from("fake-bytes"), mediaType: "image/webp", bytes: 10, width: 100, height: 100
    })
  };
  const payload = await buildOpenAiPayload({
    model: "glimmer",
    messages: [
      {
        role: "user",
        content: [
          { type: "text", text: "What is in this picture?" },
          { type: "image", attachment: { attachmentId: "sha256:webp", mediaType: "image/png", bytes: 10, width: 100, height: 100 }, offloaded: false }
        ]
      }
    ]
  }, { defaultMaxTokens: 4096, attachments });
  const imagePart = payload.messages[0].content.find((part) => part.type === "image_url");
  assert.equal(imagePart.image_url.url, "data:image/webp;base64,ZmFrZS1ieXRlcw==");
});

test("scope image reads to this user turn or explicitly requested prior images", async () => {
  const reads = [];
  const attachments = { async readImageRequest({ attachmentId }) {
    reads.push(attachmentId);
    return { data: Buffer.from(attachmentId), mediaType: "image/png" };
  } };
  const user = (text, ...ids) => ({ role: "user", content: [
    { type: "text", text }, ...ids.map(attachmentId => ({ type: "image", attachment: { attachmentId } }))
  ] });
  const history = [user("first", "a"), user("second", "b")];
  const project = (...rest) => buildOpenAiPayload({ model: "qwen4", messages: [...history, ...rest] }, { attachments });
  const plain = await project(user("fix the image loader"));
  assert.deepEqual(reads, []);
  assert.doesNotMatch(JSON.stringify(plain), /image_url/);
  assert.match(plain.messages[0].content, /first/);
  const reuse = await project(user("Compare with the previous screenshot", "c"));
  assert.deepEqual(reads, ["b", "c"]);
  assert.equal(reuse.messages[1].content[1].type, "image_url");
  reads.length = 0;
  await project(user("inspect", "a"), { role: "assistant", content: [] }, { role: "tool", toolCallId: "t", content: [] });
  assert.deepEqual(reads, ["a"]);
});

test("keeps the newest eight of fifteen images and tells the model what was omitted", async () => {
  const ids = Array.from({ length: 15 }, (_, index) => `sha256:image-${index + 1}`);
  const reads = [];
  const attachments = {
    readImageRequest: async (ref) => {
      reads.push(ref.attachmentId);
      return { data: Buffer.from(ref.attachmentId), mediaType: "image/jpeg" };
    }
  };
  const payload = await buildOpenAiPayload({
    model: "qwen4",
    messages: [{
      role: "user",
      content: [
        { type: "text", text: "Compare all of these images." },
        ...ids.map((attachmentId, index) => ({
          type: "image",
          attachment: { attachmentId, mediaType: "image/jpeg", width: 100, height: 100 },
          offloaded: false,
          index
        }))
      ]
    }]
  }, { attachments });

  assert.deepEqual([...reads].sort(), ids.slice(-8).sort());
  const userMessage = payload.messages.find((message) => message.role === "user");
  const images = userMessage.content.filter((part) => part.type === "image_url");
  const omissions = userMessage.content.filter((part) => part.type === "text" && part.text.includes("omitted"));
  assert.equal(images.length, 8);
  assert.equal(omissions.length, 7);
  assert.match(omissions[0].text, /image 1 of 15.*omitted/i);
  assert.ok(images.every((part, index) => part.image_url.url.includes(Buffer.from(ids[index + 7]).toString("base64"))));
  assert.ok(payload.messages.some((message) => message.role === "system"
    && /15 images/i.test(message.content)
    && /do not infer/i.test(message.content)
    && /resend.*at most 8/i.test(message.content)));
});

test("preserves streamed deltas and cancels the accepted job when DSH aborts", async () => {
  const controller = new AbortController();
  const paths = [];
  const received = [];
  let waitCount = 0;
  const fetchImpl = async (url) => {
    const parsed = new URL(String(url));
    paths.push(parsed.pathname);
    if (parsed.pathname === "/submit") return Response.json({ accepted: true, remoteJobId: "job-cancel" });
    if (parsed.pathname.endsWith("/wait")) {
      waitCount += 1;
      if (waitCount === 1) {
        return Response.json({ status: "running", chunks: [
          { choices: [{ index: 0, delta: { content: "partial" }, finish_reason: null }] }
        ] });
      }
      controller.abort();
      throw new DOMException("The operation was aborted", "AbortError");
    }
    if (parsed.pathname === "/cancel") return Response.json({ accepted: true });
    throw new Error(`unexpected request: ${parsed.pathname}`);
  };

  await assert.rejects(async () => {
    for await (const chunk of streamAndWait({
      baseUrl: "http://housekeeper.test",
      model: "qwen4",
      payload: { model: "qwen4", messages: [], stream: true },
      vramRequiredMb: 20000,
      signal: controller.signal,
      fetchImpl,
      handleId: "cancel-test"
    })) received.push(chunk);
  }, (error) => error.code === "ABORTED");
  assert.equal(received.filter((chunk) => chunk.type === "text-delta").map((chunk) => chunk.text).join(""), "partial");
  assert.deepEqual(paths, ["/submit", "/job/job-cancel/wait", "/job/job-cancel/wait", "/cancel"]);
});

test("submits glimmer jobs to the glimmer runtime with the glimmer-chat kind", async () => {
  const received = [];
  const fetchImpl = async (url, init) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      const submitted = JSON.parse(init.body);
      assert.equal(submitted.runtimeName, "glimmer");
      assert.equal(submitted.profileName, "glimmer");
      assert.equal(submitted.jobSpec.kind, "glimmer-chat");
      assert.equal(submitted.jobSpec.payload.stream, true);
      assert.deepEqual(submitted.jobSpec.resourceRequest, { vramRequiredMb: 22500 });
      return Response.json({ accepted: true, remoteJobId: "job-glimmer" });
    }
    assert.equal(parsed.pathname, "/job/job-glimmer/wait");
    return Response.json({
      status: "success",
      chunks: [],
      result: { choices: [{ finish_reason: "stop", message: { content: "hello" } }] }
    });
  };

  for await (const chunk of streamAndWait({
    baseUrl: "http://housekeeper.test",
    model: "glimmer",
    payload: { model: "glimmer", messages: [] },
    vramRequiredMb: 22500,
    timeoutMs: 60000,
    fetchImpl
  })) received.push(chunk);

  assert.equal(received.filter((chunk) => chunk.type === "text-delta").map((chunk) => chunk.text).join(""), "hello");
  assert.deepEqual(received.at(-1), { type: "finish", reason: { kind: "stop" } });
});

test("submits llm pool requirements for tools, images, and context", async () => {
  const fetchImpl = async (url, init) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      const submitted = JSON.parse(init.body);
      assert.equal(submitted.runtimeName, "llm");
      assert.equal(submitted.profileName, "llm");
      assert.equal(submitted.jobSpec.kind, "llm-chat");
      assert.deepEqual(submitted.jobSpec.poolRequirements, {
        capabilities: ["text", "tools", "image"],
        contextLength: 131072
      });
      assert.equal(submitted.jobSpec.payload.stream, true);
      return Response.json({ accepted: true, remoteJobId: "job-llm" });
    }
    assert.equal(parsed.pathname, "/job/job-llm/wait");
    return Response.json({
      status: "success",
      chunks: [],
      result: { choices: [{ finish_reason: "stop", message: { content: "compatible" } }] }
    });
  };

  for await (const _chunk of streamAndWait({
    baseUrl: "http://housekeeper.test",
    model: "llm",
    payload: {
      model: "llm",
      messages: [{ role: "user", content: [
        { type: "text", text: "What is shown?" },
        { type: "image_url", image_url: { url: "data:image/png;base64,AA==" } }
      ] }],
      tools: [{ type: "function", function: { name: "report", parameters: { type: "object" } } }]
    },
    contextWindow: 131072,
    vramRequiredMb: 10000,
    timeoutMs: 60000,
    fetchImpl
  })) {}
});

function captureSubmitPayload(model, payload, remoteJobId) {
  let captured;
  const fetchImpl = async (url, init) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      captured = JSON.parse(init.body).jobSpec.payload;
      return Response.json({ accepted: true, remoteJobId });
    }
    return Response.json({ status: "success", chunks: [], result: { choices: [{ finish_reason: "stop", message: { content: "ok" } }] } });
  };
  return { fetchImpl, getCaptured: () => captured };
}

async function runStreamAndWait(model, payload, fetchImpl) {
  const received = [];
  for await (const chunk of streamAndWait({
    baseUrl: "http://housekeeper.test",
    model,
    payload,
    vramRequiredMb: 10000,
    timeoutMs: 60000,
    fetchImpl
  })) received.push(chunk);
  return received;
}

test("requests stream_options.include_usage on every streaming submit", async () => {
  const cases = [
    { model: "qwen4", payload: { model: "qwen4", messages: [] } },
    { model: "glimmer", payload: { model: "glimmer", messages: [] } },
    { model: "qwen4", payload: { model: "qwen4", messages: [], stream_options: { include_usage: false, sentinel: 42 } } }
  ];
  for (const { model, payload } of cases) {
    const { fetchImpl, getCaptured } = captureSubmitPayload(model, payload, "job-usage");
    await runStreamAndWait(model, payload, fetchImpl);
    const sent = getCaptured();
    assert.equal(sent.stream, true, `${model}: stream must stay true`);
    assert.equal(sent.stream_options?.include_usage, true, `${model}: include_usage must be true`);
    if (payload.stream_options) {
      assert.equal(sent.stream_options.sentinel, 42, `${model}: existing stream_options must be preserved`);
    }
  }
});

test("does not mutate the caller payload when adding stream_options", async () => {
  const payload = { model: "qwen4", messages: [] };
  const { fetchImpl } = captureSubmitPayload("qwen4", payload, "job-usage");
  await runStreamAndWait("qwen4", payload, fetchImpl);
  assert.deepEqual(payload, { model: "qwen4", messages: [] });
  assert.equal(payload.stream_options, undefined);
});

test("emits exactly one usage event from the final result and preserves text", async () => {
  const fetchImpl = async (url, init) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      assert.equal(JSON.parse(init.body).jobSpec.payload.stream_options.include_usage, true);
      return Response.json({ accepted: true, remoteJobId: "job-usage-final" });
    }
    return Response.json({
      status: "success",
      chunks: [],
      result: {
        choices: [{ finish_reason: "stop", message: { content: "hello" } }],
        usage: { prompt_tokens: 154, completion_tokens: 209, total_tokens: 363 }
      }
    });
  };
  const received = await runStreamAndWait("glimmer", { model: "glimmer", messages: [] }, fetchImpl);
  const usage = received.filter((chunk) => chunk.type === "usage");
  assert.equal(usage.length, 1);
  assert.deepEqual(usage[0], { type: "usage", usage: { inputTokens: 154, outputTokens: 209, totalTokens: 363 } });
  assert.equal(received.filter((chunk) => chunk.type === "text-delta").map((chunk) => chunk.text).join(""), "hello");
  assert.deepEqual(received.at(-1), { type: "finish", reason: { kind: "stop" } });
});

test("emits usage from a trailing stream chunk when the result has none", async () => {
  let waitCount = 0;
  const fetchImpl = async (url, init) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      assert.equal(JSON.parse(init.body).jobSpec.payload.stream_options.include_usage, true);
      return Response.json({ accepted: true, remoteJobId: "job-usage-chunk" });
    }
    waitCount += 1;
    if (waitCount === 1) {
      return Response.json({ status: "running", chunks: [
        { choices: [{ index: 0, delta: { content: "hi" }, finish_reason: null }] },
        { choices: [], usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 } }
      ] });
    }
    return Response.json({ status: "success", chunks: [], result: { choices: [{ finish_reason: "stop", message: { content: "hi" } }] } });
  };
  const received = await runStreamAndWait("qwen4", { model: "qwen4", messages: [] }, fetchImpl);
  const usage = received.filter((chunk) => chunk.type === "usage");
  assert.equal(usage.length, 1);
  assert.deepEqual(usage[0], { type: "usage", usage: { inputTokens: 10, outputTokens: 2, totalTokens: 12 } });
});

test("prefers the canonical result usage over streamed usage without double counting", async () => {
  let waitCount = 0;
  const fetchImpl = async (url, init) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      assert.equal(JSON.parse(init.body).jobSpec.payload.stream_options.include_usage, true);
      return Response.json({ accepted: true, remoteJobId: "job-usage-both" });
    }
    waitCount += 1;
    if (waitCount === 1) {
      return Response.json({ status: "running", chunks: [
        { choices: [{ index: 0, delta: { content: "hi" }, finish_reason: null }] },
        { choices: [], usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 } }
      ] });
    }
    return Response.json({ status: "success", chunks: [], result: {
      choices: [{ finish_reason: "stop", message: { content: "hi" } }],
      usage: { prompt_tokens: 154, completion_tokens: 209, total_tokens: 363 }
    } });
  };
  const received = await runStreamAndWait("qwen4", { model: "qwen4", messages: [] }, fetchImpl);
  const usage = received.filter((chunk) => chunk.type === "usage");
  assert.equal(usage.length, 1);
  assert.deepEqual(usage[0], { type: "usage", usage: { inputTokens: 154, outputTokens: 209, totalTokens: 363 } });
});

test("fabricates no usage when neither stream nor result carries it", async () => {
  const fetchImpl = async (url, init) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      assert.equal(JSON.parse(init.body).jobSpec.payload.stream_options.include_usage, true);
      return Response.json({ accepted: true, remoteJobId: "job-usage-none" });
    }
    return Response.json({ status: "success", chunks: [], result: { choices: [{ finish_reason: "stop", message: { content: "hi" } }] } });
  };
  const received = await runStreamAndWait("qwen4", { model: "qwen4", messages: [] }, fetchImpl);
  assert.equal(received.filter((chunk) => chunk.type === "usage").length, 0);
  assert.deepEqual(received.at(-1), { type: "finish", reason: { kind: "stop" } });
});
