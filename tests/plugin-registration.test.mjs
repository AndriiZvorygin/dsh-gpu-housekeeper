import assert from "node:assert/strict";
import test from "node:test";
import { apply, Config, routableModels } from "../index.js";

test("Glimmer skips timeline GPU requests and prioritizes only interactive turns", async (t) => {
  let adapter;
  apply({ get: () => ({}), effect: fn => fn(), llm: {
    registerAdapter: (_, value) => { adapter = value; }
  } }, Config({ models: ["glimmer"] }));
  const requests = [];
  t.mock.method(globalThis, "fetch", async (_, init) => {
    requests.push(JSON.parse(init.body));
    return Response.json({ accepted: false, error: "test stop" });
  });
  const call = (model, purpose) => adapter.stream({ provider: "pyash-gpu-housekeeper", model, purpose,
    messages: [{ role: "user", content: [{ type: "text", text: "hello" }] }] }).next();
  await assert.rejects(call("glimmer", "timeline-report"), /Timeline reports disabled/);
  assert.equal(requests.length, 0);
  await assert.rejects(call("glimmer"), /test stop/);
  await assert.rejects(call("glimmer", "auxiliary"), /test stop/);
  await assert.rejects(call("qwen4", "timeline-report"), /test stop/);
  assert.deepEqual(requests.map(r => r.priority ?? 0), [100, 0, 0]);
});

test("registers the qwen4 pool alias with a 12 GiB-host-compatible admission default", async () => {
  let registration;
  let cleanup;
  const attachmentsService = {
    readImageRequest: async () => { throw new Error("not used in this registration test"); }
  };
  const ctx = {
    get(name) {
      return name === "attachments" ? attachmentsService : undefined;
    },
    llm: {
      registerAdapter(providers, adapter) {
        registration = { providers, adapter };
        return () => {};
      }
    },
    effect(effect) {
      cleanup = effect();
    }
  };
  const config = Config({
    managerUrl: "http://housekeeper.test",
  });
  assert.equal(config.model, "qwen4");
  assert.equal(config.contextWindow, 262144);
  assert.equal(config.llmContextWindow, 262144);
  assert.equal(config.contextWindow - config.llmContextWindow / 4 - 65536, 131072);
  // maxTokens is optional; when unset the generation budget defaults to the
  // context window (enforced in buildOpenAiPayload), not an arbitrary cap.
  assert.equal(config.maxTokens, undefined);
  assert.equal(config.vramRequiredMb, 10000);

  apply(ctx, config);
  assert.deepEqual(registration.providers, ["pyash-gpu-housekeeper"]);
  assert.equal(registration.adapter.providerInfo("pyash-gpu-housekeeper").name, "Pyash GPU Housekeeper");
  assert.deepEqual(await registration.adapter.listModels("pyash-gpu-housekeeper"), [
    {
      provider: "pyash-gpu-housekeeper",
      id: "qwen4",
      name: "qwen4 (pool)",
      description: "Queued on whichever Qwen4 host is idle first, else the shortest queue.",
      inputModalities: ["text", "image"]
    },
    {
      provider: "pyash-gpu-housekeeper",
      id: "llm",
      name: "llm (pool)",
      description: "Best expected latency across eligible Housekeeper-managed chat models; unsupported capabilities and context are filtered.",
      inputModalities: ["text", "image"]
    }
  ]);
  const model = await registration.adapter.resolveModel("pyash-gpu-housekeeper", "qwen4");
  assert.equal(model.context.contextWindow, 262144);
  // DSH checks the target budget before dispatching a model switch.
  const pressureBudget = model.context.contextWindow - model.defaultMaxTokens - 65536;
  assert.ok(35948 < pressureBudget);
  assert.equal(pressureBudget, 131072);
  assert.deepEqual(model.inputModalities, ["text", "image"]);
  assert.equal(model.reasoning.defaultEffort, "xhigh");
  assert.equal(registration.adapter.providerRetryPolicy("pyash-gpu-housekeeper").maxRetries, 0);
  cleanup();
});

test("serves the Qwen4 and generic pools plus host pins as selectable models", async () => {
  const config = Config({
    managerUrl: "http://housekeeper.test",
    models: ["qwen4-swac", "qwen4-mriczo", "qwen4-macstudio"]
  });
  assert.deepEqual(routableModels(config), ["qwen4", "llm", "qwen4-swac", "qwen4-mriczo", "qwen4-macstudio"]);

  let adapter;
  const ctx = {
    get: () => ({ readImageRequest: async () => { throw new Error("unused"); } }),
    llm: { registerAdapter: (_providers, a) => { adapter = a; return () => {}; } },
    effect: (effect) => effect()
  };
  apply(ctx, config);

  const models = await adapter.listModels("pyash-gpu-housekeeper");
  assert.deepEqual(models.map((m) => m.id), ["qwen4", "llm", "qwen4-swac", "qwen4-mriczo", "qwen4-macstudio"]);
  assert.equal(models.find((m) => m.id === "qwen4-swac").name, "qwen4-swac (pinned)");
  assert.match(models.find((m) => m.id === "qwen4-swac").description, /placed on swac only/i);

  // A pin reaches the Housekeeper under its own name, so placement stays explicit.
  const pinned = await adapter.resolveModel("pyash-gpu-housekeeper", "qwen4-swac");
  assert.equal(pinned.id, "qwen4-swac");
  assert.equal(pinned.name, "qwen4-swac (pinned)");
  assert.equal(pinned.reasoning.defaultEffort, "xhigh");
});

test("refuses model ids that are not the pool or a host pin", async () => {
  const config = Config({ managerUrl: "http://housekeeper.test", models: ["qwen4-swac"] });
  assert.deepEqual(routableModels(Config({
    managerUrl: "http://housekeeper.test",
    models: ["gpt-4", "qwen4", "qwen4-SWAC", "qwen4-swac", "qwen4-"]
  })), ["qwen4", "llm", "qwen4-swac"]);

  let adapter;
  const ctx = {
    get: () => ({ readImageRequest: async () => { throw new Error("unused"); } }),
    llm: { registerAdapter: (_providers, a) => { adapter = a; return () => {}; } },
    effect: (effect) => effect()
  };
  apply(ctx, config);
  await assert.rejects(
    adapter.resolveModel("pyash-gpu-housekeeper", "qwen4-unknown"),
    /Unsupported Housekeeper model route/
  );
});

test("serves glimmer as a selectable model routed to the glimmer runtime", async () => {
  const config = Config({
    managerUrl: "http://housekeeper.test",
    models: ["qwen4-swac", "qwen4-mriczo", "qwen4-macstudio", "glimmer"]
  });
  assert.deepEqual(routableModels(config), ["qwen4", "llm", "qwen4-swac", "qwen4-mriczo", "qwen4-macstudio", "glimmer"]);

  let adapter;
  const ctx = {
    get: () => ({ readImageRequest: async () => { throw new Error("unused"); } }),
    llm: { registerAdapter: (_providers, a) => { adapter = a; return () => {}; } },
    effect: (effect) => effect()
  };
  apply(ctx, config);

  const models = await adapter.listModels("pyash-gpu-housekeeper");
  assert.ok(models.some((m) => m.id === "glimmer"));
  assert.match(models.find((m) => m.id === "glimmer").description, /glimmer/i);

  const resolved = await adapter.resolveModel("pyash-gpu-housekeeper", "glimmer");
  assert.equal(resolved.id, "glimmer");
  assert.equal(resolved.reasoning.defaultEffort, "xhigh");
  assert.deepEqual(resolved.reasoning.efforts.map((effort) => effort.id), ["low", "medium", "high", "xhigh"]);
  // The glimmer runtime runs at 512k, not the qwen4 256k shared default.
  assert.equal(config.glimmerContextWindow, 524288);
  assert.equal(resolved.context.contextWindow, 524288);
  assert.equal(resolved.defaultMaxTokens, 65536);

  const customCtx = {
    get: () => ({ readImageRequest: async () => { throw new Error("unused"); } }),
    llm: { registerAdapter: (_providers, value) => { adapter = value; return () => {}; } },
    effect: (effect) => effect()
  };
  apply(customCtx, Config({ managerUrl: "http://housekeeper.test", models: ["glimmer"], glimmerContextWindow: 262144 }));
  const lowered = await adapter.resolveModel("pyash-gpu-housekeeper", "glimmer");
  assert.equal(lowered.context.contextWindow, 262144);
  assert.equal(lowered.defaultMaxTokens, 65536);
});

test("resolves llm as a capability-filtered generic chat pool", async () => {
  let adapter;
  const ctx = {
    get: () => ({ readImageRequest: async () => { throw new Error("unused"); } }),
    llm: { registerAdapter: (_providers, a) => { adapter = a; return () => {}; } },
    effect: (effect) => effect()
  };
  apply(ctx, Config({ managerUrl: "http://housekeeper.test" }));

  const resolved = await adapter.resolveModel("pyash-gpu-housekeeper", "llm");
  assert.equal(resolved.id, "llm");
  assert.equal(resolved.context.contextWindow, 262144);
  assert.equal(resolved.defaultMaxTokens, 65536);
  assert.equal(resolved.context.contextWindow - resolved.defaultMaxTokens - 65536, 131072);
  assert.deepEqual(resolved.inputModalities, ["text", "image"]);
  assert.match(resolved.description, /capabilit/i);

  const customCtx = {
    get: () => ({ readImageRequest: async () => { throw new Error("unused"); } }),
    llm: { registerAdapter: (_providers, a) => { adapter = a; return () => {}; } },
    effect: (effect) => effect()
  };
  apply(customCtx, Config({ managerUrl: "http://housekeeper.test", llmContextWindow: 131072 }));
  const larger = await adapter.resolveModel("pyash-gpu-housekeeper", "llm");
  assert.equal(larger.context.contextWindow, 131072);
  assert.equal(larger.defaultMaxTokens, 32768);
});

test("llm defaults to low; busy queue offloads high/xhigh to Luna and low to CommandCode", async () => {
  const delegated = [];
  const ctx = {
    get: () => ({ readImageRequest: async () => { throw new Error("unused"); } }),
    llm: {
      registerAdapter: (_providers, a) => { adapter = a; return () => {}; },
      async *stream(options) { delegated.push(options); yield { type: "token", text: "offloaded" }; }
    },
    effect: (effect) => effect()
  };
  let adapter;
  apply(ctx, Config({ managerUrl: "http://housekeeper.test" }));
  const resolved = await adapter.resolveModel("pyash-gpu-housekeeper", "llm");
  assert.equal(resolved.reasoning.defaultEffort, "low");
  const call = async (reasoningEffort) => {
    const chunks = [];
    for await (const chunk of adapter.stream({
      provider: "pyash-gpu-housekeeper", model: "llm", reasoningEffort,
      messages: [{ role: "user", content: "hello" }]
    })) chunks.push(chunk);
    return chunks;
  };
  const previousFetch = globalThis.fetch;
  // Busy entry queue: high/xhigh -> Luna, low/undecorated -> CommandCode free tier.
  globalThis.fetch = async (url) => {
    if (String(url).endsWith("/queue")) {
      return Response.json({ localQueuedCount: 1, localRunningCount: 2, acceptingJobs: true });
    }
    return Response.json({ accepted: false, error: "test stop" });
  };
  try {
    assert.deepEqual(await call("high"), [{ type: "token", text: "offloaded" }]);
    assert.deepEqual(await call("xhigh"), [{ type: "token", text: "offloaded" }]);
    assert.deepEqual(await call("low"), [{ type: "token", text: "offloaded" }]);
    assert.deepEqual(await call(undefined), [{ type: "token", text: "offloaded" }]);
    assert.deepEqual(delegated.map((o) => [o.provider, o.model]), [
      ["openai-codex", "gpt-6-luna"],
      ["openai-codex", "gpt-6-luna"],
      ["commandcode", "reflection/beam-contributor:free"],
      ["commandcode", "reflection/beam-contributor:free"]
    ]);
    // Idle queue: everything stays local and hits the Housekeeper submit path.
    globalThis.fetch = async (url) => {
      if (String(url).endsWith("/queue")) {
        return Response.json({ localQueuedCount: 0, localRunningCount: 0, acceptingJobs: true });
      }
      return Response.json({ accepted: false, error: "test stop" });
    };
    await assert.rejects(call("high"), /test stop/);
    await assert.rejects(call("low"), /test stop/);
    assert.equal(delegated.length, 4);
  } finally {
    globalThis.fetch = previousFetch;
  }
});

test("submits the configured generic pool context requirement", async () => {
  const previousFetch = globalThis.fetch;
  let submitted;
  globalThis.fetch = async (url, init) => {
    const parsed = new URL(String(url));
    if (parsed.pathname === "/submit") {
      submitted = JSON.parse(init.body);
      return Response.json({ accepted: true, remoteJobId: "job-generic-context" });
    }
    assert.equal(parsed.pathname, "/job/job-generic-context/wait");
    return Response.json({
      status: "success",
      chunks: [],
      result: { choices: [{ finish_reason: "stop", message: { content: "ok" } }] }
    });
  };
  try {
    let adapter;
    const ctx = {
      get: () => ({ readImageRequest: async () => { throw new Error("unused"); } }),
      llm: { registerAdapter: (_providers, value) => { adapter = value; return () => {}; } },
      effect: (effect) => effect()
    };
    apply(ctx, Config({ managerUrl: "http://housekeeper.test", llmContextWindow: 262144 }));
    for await (const _chunk of adapter.stream({
      provider: "pyash-gpu-housekeeper",
      model: "llm",
      messages: [{ role: "user", content: "hello" }],
      tools: [{ name: "report", description: "Report a value.", parameters: { type: "object", properties: {} } }]
    })) {}
  } finally {
    globalThis.fetch = previousFetch;
  }
  assert.equal(submitted.jobSpec.kind, "llm-chat");
  assert.deepEqual(submitted.jobSpec.poolRequirements, {
    capabilities: ["text", "tools"],
    contextLength: 262144
  });
  assert.equal(submitted.jobSpec.payload.max_tokens, 65536);
});
