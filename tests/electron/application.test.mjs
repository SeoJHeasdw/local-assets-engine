import assert from "node:assert/strict";
import test from "node:test";

import { createStudio } from "../../electron-app/main/application.mjs";

class FakeWindow {
  constructor() {
    this.loads = [];
    this.webContents = { setWindowOpenHandler() {}, on() {}, once() {} };
  }
  once() {}
  on() {}
  async loadFile(_file, options) { this.loads.push(options?.query?.message ? `error:${options.query.message}` : "startup"); }
  async loadURL(url) { this.loads.push(`studio:${url}`); }
}

const ENGINE_URL = "http://127.0.0.1:47831";
const STALE = { running: "b".repeat(16), expected: "a".repeat(16), root: "/repo", otherCheckout: false };

function harness({ busy, answers = [], restart = { restarted: true } }) {
  const engine = {
    healthBusy: busy,
    restarts: 0,
    async start() {
      return { url: ENGINE_URL, owned: false, stale: { ...STALE }, health: { ok: true, busy: this.healthBusy, outputDir: "/out" } };
    },
    async health() { return { ok: true, busy: this.healthBusy, currentJob: this.healthBusy ? "20261017-000000-abcd" : null }; },
    async restart() {
      this.restarts += 1;
      return restart.restarted
        ? { restarted: true, url: ENGINE_URL, owned: true, stale: null, health: { ok: true, busy: false, outputDir: "/out" } }
        : restart;
    },
    stop() { return false; },
  };
  const questions = [];
  const dialog = {
    async showMessageBox(_window, options) {
      questions.push(options.message);
      return { response: options.buttons ? answers.shift() ?? 1 : 0 };
    },
  };
  const windows = [];
  class BrowserWindow extends FakeWindow { constructor() { super(); windows.push(this); } }
  const studio = createStudio({ app: { quit() {} }, BrowserWindow, dialog, ipcMain: { handle() {} }, shell: {},
    engine, watchMs: 2 });
  return { studio, engine, questions, windows };
}

const settle = (ms = 30) => new Promise((resolve) => setTimeout(resolve, ms));

test("an idle stale engine is replaced only after the person agrees", async () => {
  const { studio, engine, questions, windows } = harness({ busy: false, answers: [0] });
  await studio.openWindow();
  studio.stop();
  assert.deepEqual(questions, ["떠 있는 엔진이 이 저장소의 지금 코드와 다릅니다."]);
  assert.equal(engine.restarts, 1);
  assert.deepEqual([studio.state.engineOwned, studio.state.engineStale], [true, null]);
  assert.equal(windows[0].loads.at(-1), `studio:${ENGINE_URL}/`);
});

test("keeping the stale engine asks once and leaves the warning for the environment view", async () => {
  const { studio, engine, questions } = harness({ busy: false, answers: [1] });
  await studio.openWindow();
  await settle();
  studio.stop();
  assert.equal(questions.length, 1);
  assert.equal(engine.restarts, 0);
  assert.equal(studio.state.engineStale.running, STALE.running);
});

test("a busy stale engine is not interrupted; the offer waits until it is idle", async () => {
  const { studio, engine, questions, windows } = harness({ busy: true, answers: [0] });
  await studio.openWindow();
  await settle();
  assert.deepEqual([questions.length, engine.restarts], [0, 0]);
  assert.equal(windows[0].loads.at(-1), `studio:${ENGINE_URL}/`);
  engine.healthBusy = false;
  await settle();
  studio.stop();
  assert.deepEqual([questions.length, engine.restarts], [1, 1]);
  assert.equal(windows[0].loads.at(-1), `studio:${ENGINE_URL}/`);
});

test("when work slips in before the engine stops, it stays up and the offer returns later", async () => {
  const { studio, engine, questions } = harness({ busy: false, answers: [0, 1],
    restart: { restarted: false, reason: "busy", detail: "진행 중인 작업이 있어 끄지 않습니다" } });
  await studio.openWindow();
  await settle();
  studio.stop();
  assert.equal(engine.restarts, 1);
  assert.deepEqual(questions, ["떠 있는 엔진이 이 저장소의 지금 코드와 다릅니다.",
    "그사이 작업이 들어와 엔진을 다시 시작하지 않았습니다.", "떠 있는 엔진이 이 저장소의 지금 코드와 다릅니다."]);
});
