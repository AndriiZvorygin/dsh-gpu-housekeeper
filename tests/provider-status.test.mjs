import test from "node:test";
import assert from "node:assert/strict";
import { providerTracker } from "../index.js";

test("track concurrent external calls without prompts and clear on cancellation or failure", async () => {
  let rows;
  const track = providerTracker((jobs) => { rows = structuredClone(jobs); });
  const run = (provider) => track({ provider, model: "model", messages: ["sensitive"], reasoningEffort: "high" }, async function* () { yield 1; throw Error("sensitive"); });
  const a = run("openai-codex"), b = run("commandcode");
  await a.next(); await b.next();
  assert.equal(rows.length, 2);
  assert.equal(rows[0].effort, "high");
  assert.equal(JSON.stringify(rows).includes("sensitive"), false);
  await a.return();
  assert.equal(rows.length, 1);
  await assert.rejects(b.next(), /sensitive/);
  assert.deepEqual(rows, []);
  await run("pyash-gpu-housekeeper").next();
  assert.deepEqual(rows, []);
});
