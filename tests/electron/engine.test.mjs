import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import test from "node:test";

import {
  createEngineService, engineStaleness, restartRefusal, shouldStopEngine, staleQuestion,
} from "../../electron-app/main/engine.mjs";
import { pickIntermediate, resolveBlendFile, resolveJobDir, resolveJobFile } from "../../electron-app/main/ipc.mjs";

// pid_max보다 큰 값이라 실제 프로세스 그룹에 신호가 가지 않는다.
const IMPOSSIBLE_PID = 99_999_999;

function fetchSequence(sequence) {
  let calls = 0;
  return async () => {
    const next = sequence[Math.min(calls++, sequence.length - 1)];
    if (next instanceof Error) throw next;
    return { ok: true, json: async () => next };
  };
}

function fakeChild() {
  const child = new EventEmitter();
  child.pid = IMPOSSIBLE_PID;
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.killed = false;
  child.kill = () => { child.killed = true; return true; };
  return child;
}

test("reuses an engine that already answers without spawning", async () => {
  let spawned = 0;
  const engine = createEngineService({
    python: "py", root: "/r", spawn: () => { spawned += 1; },
    fetchImpl: fetchSequence([{ ok: true, outputDir: "/o" }]),
  });
  const result = await engine.start();
  assert.equal(result.owned, false);
  assert.equal(result.health.outputDir, "/o");
  assert.equal(spawned, 0);
  assert.equal(engine.stop(), false);
});

test("spawns the engine and waits until health answers", async () => {
  const calls = [];
  const engine = createEngineService({
    python: "/venv/python", root: "/root", port: 5000, pollMs: 1,
    spawn: (command, args, options) => { calls.push({ command, args, options }); return fakeChild(); },
    fetchImpl: fetchSequence([new Error("down"), new Error("down"), { ok: true, outputDir: "/out" }]),
  });
  const result = await engine.start();
  assert.equal(result.owned, true);
  assert.equal(result.url, "http://127.0.0.1:5000");
  assert.equal(calls[0].command, "/venv/python");
  assert.deepEqual(calls[0].args, ["-m", "local_assets_engine", "serve", "--port", "5000"]);
  assert.equal(calls[0].options.cwd, "/root");
  assert.equal(calls[0].options.detached, true);
});

test("reports an engine that exits during startup", async () => {
  const child = fakeChild();
  const engine = createEngineService({
    python: "py", root: "/r", pollMs: 1,
    spawn: () => { setTimeout(() => child.emit("exit", 1, null), 5); return child; },
    fetchImpl: fetchSequence([new Error("down")]),
  });
  await assert.rejects(engine.start(), /멈췄습니다/);
});

test("gives up after the start timeout and stops the child it spawned", async () => {
  const child = fakeChild();
  const engine = createEngineService({
    python: "py", root: "/r", pollMs: 1, startTimeoutMs: 30,
    spawn: () => child, fetchImpl: fetchSequence([new Error("down")]),
  });
  await assert.rejects(engine.start(), /응답하지 않았습니다/);
  assert.equal(child.killed, true);
});

test("revealed files stay inside the job folder", () => {
  assert.equal(
    resolveJobFile("/out", "20260916-010203-abcd", "mesh/asset.glb"),
    "/out/jobs/20260916-010203-abcd/mesh/asset.glb",
  );
  assert.equal(resolveJobFile("/out", "20260916-010203-abcd", "../../secret"), null);
  assert.equal(resolveJobFile("/out", "../x", "a.png"), null);
  assert.equal(resolveJobFile(null, "20260916-010203-abcd", "a.png"), null);
});

test("only Blender scenes inside a job folder can be opened with the default app", () => {
  assert.equal(
    resolveBlendFile("/out", "20260916-010203-abcd", "previz/scene.blend"),
    "/out/jobs/20260916-010203-abcd/previz/scene.blend",
  );
  assert.equal(resolveBlendFile("/out", "20260916-010203-abcd", "previz/sequence.mp4"), null);
  assert.equal(resolveBlendFile("/out", "20260916-010203-abcd", "../../evil.blend"), null);
  assert.equal(resolveBlendFile("/out", "20260916-010203-abcd", "tool.app"), null);
});

test("only files the engine classified as intermediate go to the Trash", () => {
  const storage = { active: false, files: [
    { path: "mesh/surface/full.npz", bytes: 40, category: "intermediate" },
    { path: "mesh/asset.glb", bytes: 10, category: "results" },
  ] };
  assert.deepEqual(pickIntermediate(storage, ["mesh/surface/full.npz", "mesh/asset.glb", "../../x", "mesh/surface/full.npz"]),
    { paths: ["mesh/surface/full.npz"], bytes: 40 });
  assert.throws(() => pickIntermediate({ ...storage, active: true }, ["mesh/surface/full.npz"]), /진행 중/);
  assert.equal(resolveJobDir("/out", "20260916-010203-abcd"), "/out/jobs/20260916-010203-abcd");
  assert.equal(resolveJobDir("/out", "../20260916-010203-abcd"), null);
});

test("the engine stays up while a job is still generating", () => {
  assert.equal(shouldStopEngine({ owned: true, busyJob: null }), true);
  assert.equal(shouldStopEngine({ owned: true, busyJob: "20260916-143609-c4f7" }), false);
  assert.equal(shouldStopEngine({ owned: false, busyJob: null }), false);
});

function fakeEngine({ health = [], shutdown = { status: 200, body: { ok: true } } } = {}) {
  const calls = [];
  let healthCalls = 0;
  const fetchImpl = async (url, options = {}) => {
    calls.push(`${options.method || "GET"} ${new URL(url).pathname}`);
    if (url.endsWith("/api/shutdown")) {
      return { ok: shutdown.status < 400, status: shutdown.status, json: async () => shutdown.body };
    }
    const next = health[Math.min(healthCalls++, health.length - 1)];
    if (next instanceof Error) throw next;
    return { ok: true, status: 200, json: async () => next };
  };
  return { calls, fetchImpl };
}

const CURRENT = { fingerprint: "a".repeat(16), root: "/repo" };

test("an engine that started from the checkout's current code is not stale", async () => {
  const { fetchImpl } = fakeEngine({ health: [{ ok: true, busy: false, build: CURRENT }] });
  const engine = createEngineService({ python: "py", root: "/repo", fetchImpl, fingerprint: () => CURRENT.fingerprint });
  const result = await engine.start();
  assert.equal(result.owned, false);
  assert.equal(result.stale, null);
});

test("an older engine on the port is reported with both fingerprints", async () => {
  for (const build of [{ fingerprint: "b".repeat(16), root: "/other" }, undefined]) {
    const { fetchImpl } = fakeEngine({ health: [{ ok: true, busy: false, version: "0.1.0", build }] });
    const engine = createEngineService({ python: "py", root: "/repo", fetchImpl, fingerprint: () => CURRENT.fingerprint });
    const { stale } = await engine.start();
    assert.equal(stale.expected, CURRENT.fingerprint);
    assert.equal(stale.running, build?.fingerprint ?? null);
    assert.equal(stale.otherCheckout, Boolean(build));
    assert.match(staleQuestion(stale).detail, build ? /엔진 위치 \/other/ : /지문 없음/);
  }
  assert.equal(engineStaleness({ build: { fingerprint: "x", root: "/repo" } }, "y", "/repo").otherCheckout, false);
});

test("restart asks the engine to stop and spawns the current code once it is gone", async () => {
  const old = { ok: true, busy: false, build: { fingerprint: "b".repeat(16) } };
  const fresh = { ok: true, busy: false, build: CURRENT, outputDir: "/out" };
  const { calls, fetchImpl } = fakeEngine({ health: [old, new Error("down"), new Error("down"), fresh] });
  let spawned = 0;
  const engine = createEngineService({
    python: "py", root: "/repo", pollMs: 1, fetchImpl, fingerprint: () => CURRENT.fingerprint,
    spawn: () => { spawned += 1; return fakeChild(); },
  });
  const result = await engine.restart();
  assert.equal(result.restarted, true);
  assert.equal(result.owned, true);
  assert.equal(spawned, 1);
  assert.equal(calls[0], "POST /api/shutdown");
});

test("restart leaves an engine that refuses because work arrived, or cannot stop", async () => {
  for (const [status, reason] of [[409, "busy"], [405, "unsupported"], [503, "refused"]]) {
    const { calls, fetchImpl } = fakeEngine({
      health: [{ ok: true }], shutdown: { status, body: { detail: "진행 중인 작업이 있어 끄지 않습니다: 20261017-000000-abcd" } },
    });
    let spawned = 0;
    const engine = createEngineService({ python: "py", root: "/repo", fetchImpl, spawn: () => { spawned += 1; } });
    const result = await engine.restart();
    assert.deepEqual([result.restarted, result.reason, spawned], [false, reason, 0]);
    assert.deepEqual(calls, ["POST /api/shutdown"]);
    assert.ok(restartRefusal(result).message);
  }
});

test("restart gives up when the old engine does not go away", async () => {
  const { fetchImpl } = fakeEngine({ health: [{ ok: true }] });
  const engine = createEngineService({ python: "py", root: "/repo", fetchImpl, pollMs: 1, stopTimeoutMs: 20,
    spawn: () => assert.fail("must not spawn over a running engine") });
  await assert.rejects(engine.restart(), /멈추지 않았습니다/);
});
