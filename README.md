![dsh-gpu-housekeeper](icon.png)

# Pyash GPU Housekeeper for DSH

## What this plugin does

This Host plugin registers the `pyash-gpu-housekeeper` LLM provider, so DSH agents can send model requests through [GPU Housekeeper](https://github.com/AndriiZvorygin/gpu-housekeeper) instead of calling model runtimes directly.

Housekeeper is a host-side GPU resource manager: it records GPU duties, checks real device capacity, queues competing work, manages model residency, and routes jobs across machines. This plugin is the DSH-facing adapter: it routes requests to Housekeeper's OpenAI-compatible backend and converts the returned chunks into DSH stream chunks.

Three model routes are available:

- `qwen4` — the existing Qwen4-family pool; Housekeeper picks from the pool
- `glimmer` — routes to the glimmer runtime
- `llm` — capability-aware pool: eligible managed chat models are filtered by text/tool/image and context requirements; the highest-priority idle host wins, otherwise the least-loaded eligible route is selected

## Why you need it

- Your agents talk to models through the GPU Housekeeper queue/routing on the same hardware; no cloud account, no Kubernetes, no model runtime changes
- Usage from those routed jobs is now recorded (the `include_usage` fix is in `main`), so ccusage/DSH Stats see token counts
- Existing DSH model routes are left untouched; this is an opt-in provider

## Install

Requires a running [GPU Housekeeper](https://github.com/AndriiZvorygin/gpu-housekeeper) (port 18886 by default) and DSH `>=0.2.0 <0.3.0`. In DSH, open **Plugins → Add plugin** and install from the repository URL:

```
https://github.com/AndriiZvorygin/dsh-gpu-housekeeper
```

Installation leaves the profile's existing default model unchanged. Existing sessions keep their recorded model route.

## Defaults

- Housekeeper URL: `PYA_GPU_HOUSEKEEPER_URL`, otherwise `http://localhost:18886` (set `managerUrl` in the plugin config or the environment variable to point at a remote Housekeeper)
- Default model alias: `qwen4` (lets Housekeeper choose from the Qwen4 pool)
- Generic model alias: `llm` (eligible managed chat models ranked by expected completion latency)
- VRAM admission request: 10,000 MB, keeping the 12 GiB SWAC RTX 3060 eligible; each host applies its own Strata minimum
- Qwen4 context window: 262,144 tokens
- Generic `llm` context window: 262,144 tokens by default, preserving DSH's 65,536-token compaction headroom; increase or decrease `llmContextWindow` only when the intended pool members and DSH compaction settings support it
- Glimmer context window: 524,288 tokens by default (the runtime is launched at 512k); lower `glimmerContextWindow` if the runtime is ever launched with a smaller window
- Default output cap: one quarter of the selected model context (65,536 tokens at every default context window)

The plugin registers this model as a selectable DSH provider. Choose it from the model selector for agents that should use Housekeeper; installation leaves the profile's existing default unchanged. Existing sessions keep their recorded model route.

## Important behavior

Strata requests set `payload.stream=true`. The plugin long-polls `/job/<id>/wait?timeoutMs=...&after=<count>`; `after` counts OpenAI chunk objects consumed, and each optional `status.chunks` array is forwarded as soon as the wait returns. Text, reasoning, and tool-call deltas appear before job completion. The chunk buffer may be absent on the terminal response, so the plugin keeps only the consumed partial block state and reconciles it against the canonical `status.result`: matching prefixes are not replayed, only a missing suffix is emitted, and the final canonical blocks, finish reason, and usage are retained. Usage is emitted once before the DSH finish chunk. If Housekeeper returns no chunks, the final response remains compatible and is emitted at completion. The installed DSH Stats view calculates output tok/s from output usage divided by generation time; live deltas give its first-token timing a real interval instead of a one-shot completion burst.

The route advertises text and image input: image blocks are read through DSH's durable attachment service (scaled to at most 1024x1024 / 2 MiB encoded, at most 8 images per request) and sent as OpenAI `image_url` data URLs. For `llm`, the plugin declares text/tool/image and configured context requirements; Housekeeper excludes models without positive capability/context evidence before ranking candidates. When a prompt contains more than 8 retained images, the 8 most recent are sent, earlier image slots are marked as omitted, and the model is instructed not to infer their contents and to request smaller batches if needed; the turn is not rejected for image count alone. Already-offloaded image blocks stay as text placeholders. File blocks are still rejected. If a Housekeeper job is cancelled after acceptance or the DSH consumer stops the stream early, the plugin best-effort cancels the remote job.

Reasoning effort is optional per request and defaults to `xhigh`; the `llm` pool exposes only effort values supported across its Qwen4 and Glimmer routes. That is a DSH adapter default, independent of the Strata Web Chat shared defaults.

All requests use DSH's provider attribution headers. The plugin does not call Strata directly and does not bypass Housekeeper's routing, queueing, or VRAM admission.

## Configuration

Edit the `gpu-housekeeper-llm` plugin config if the Housekeeper URL, default model, VRAM request, Qwen4 context capacity, generic `llm` context capacity, output limit, or request timeout differs. `qwen4` remains the default route; select `llm` for capability-aware routing across eligible managed chat models. The profile's default remains unchanged until you select this provider as the default in DSH model settings.

```yaml
- id: gpu-housekeeper-llm
  name: 'dsh-gpu-housekeeper'
  config:
    managerUrl: http://localhost:18886
    model: qwen4
    models:
      - qwen4-swac
      - qwen4-mriczo
      - glimmer
    contextWindow: 262144
    llmContextWindow: 262144
    glimmerContextWindow: 524288
```

`models` lists additional routable aliases (`qwen4-<host>` pins placement to that host; `glimmer` routes to the glimmer runtime). To let subagents use the Housekeeper route, also allow it under `subagent-model-selection-settings`:

```yaml
      - provider: pyash-gpu-housekeeper
        model: qwen4
```

## Local setup and tests

When installing this workspace directory as a linked bundle, run `npm install --ignore-scripts --no-save --package-lock=false --no-audit --no-fund` once from this directory; DSH links local bundles but does not install their nested dependencies. The install command disables package scripts.

Run `node --test tests/*.test.mjs` from this package directory. These tests use fake DSH contexts and an in-memory fetch stub; they do not submit GPU work.
