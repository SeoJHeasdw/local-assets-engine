import { spawn as nativeSpawn } from "node:child_process";
import { codeFingerprint } from "./fingerprint.mjs";

export const DEFAULT_PORT = 47831;

// 떠 있는 엔진이 시작할 때 불러온 코드(`health.build`)가 이 저장소의 지금 파일과 다른지.
// `version`은 고정 값이라 레시피를 더하거나 고친 뒤의 엔진을 가려내지 못한다.
export function engineStaleness(health, expected, root) {
  const running = health?.build?.fingerprint || null;
  if (!expected || running === expected) return null;
  const engineRoot = health?.build?.root || null;
  return { running, expected, root: engineRoot, otherCheckout: Boolean(engineRoot && root && engineRoot !== root) };
}

export function staleQuestion(stale) {
  const where = stale.otherCheckout ? `\n엔진 위치 ${stale.root}` : "";
  return {
    type: "warning", buttons: ["다시 시작", "그대로 쓰기"], defaultId: 0, cancelId: 1,
    message: "떠 있는 엔진이 이 저장소의 지금 코드와 다릅니다.",
    detail: `엔진 ${stale.running || "지문 없음(이전 엔진)"} · 저장소 ${stale.expected}${where}\n\n`
      + "그대로 쓰면 새 레시피와 고친 코드가 반영되지 않습니다. 엔진은 진행·대기 중인 작업이 없을 때만 꺼지며, "
      + "그사이 작업이 들어오면 끄지 않습니다.",
  };
}

export function restartRefusal(result) {
  if (result.reason === "busy") {
    return { type: "info", message: "그사이 작업이 들어와 엔진을 다시 시작하지 않았습니다.",
      detail: "작업이 끝나면 다시 묻습니다." };
  }
  if (result.reason === "unsupported") {
    return { type: "warning", message: "이 엔진은 앱에서 끌 수 없습니다.",
      detail: "끄기 요청을 모르는 이전 엔진입니다. 엔진을 띄운 앱이나 터미널에서 끈 뒤 다시 시도하세요." };
  }
  return { type: "warning", message: "엔진을 다시 시작하지 못했습니다.", detail: result.detail || "" };
}

// 앱을 닫는다고 만들던 에셋까지 버릴 이유는 없다. 엔진은 앱과 별개 프로세스이고 다음
// 실행에서 다시 붙으므로, 작업이 도는 중이면 그대로 두고 비어 있을 때만 끈다.
export function shouldStopEngine({ owned, busyJob }) {
  return Boolean(owned) && !busyJob;
}

// 엔진은 앱보다 먼저 떠 있을 수 있다(javis나 CLI가 띄운 경우). 이미 응답하는 엔진은
// 그대로 쓰되 코드가 다르면 `stale`로 알리고, 이 앱이 직접 띄운 엔진만 앱과 함께 끈다.
export function createEngineService({
  python,
  root,
  port = DEFAULT_PORT,
  spawn = nativeSpawn,
  fetchImpl = globalThis.fetch,
  env = process.env,
  fingerprint = () => codeFingerprint(root),
  startTimeoutMs = 30_000,
  stopTimeoutMs = 20_000,
  pollMs = 250,
  log = () => {},
}) {
  const url = `http://127.0.0.1:${port}`;
  let child = null;
  let exit = null;

  async function health() {
    try {
      const response = await fetchImpl(`${url}/api/health`, { signal: AbortSignal.timeout(1500) });
      if (!response.ok) return null;
      const body = await response.json();
      return body?.ok === true ? body : null;
    } catch {
      return null;
    }
  }

  function staleness(existing) {
    try {
      return engineStaleness(existing, fingerprint(), root);
    } catch (error) {
      log(`저장소 코드 지문을 계산하지 못했습니다: ${error.message}\n`);
      return null;
    }
  }

  async function start() {
    const existing = await health();
    if (existing) return { url, owned: false, health: existing, stale: staleness(existing) };
    if (child) stop();
    exit = null;
    child = spawn(python, ["-m", "local_assets_engine", "serve", "--port", String(port)], {
      cwd: root,
      env: { ...env, PYTHONUNBUFFERED: "1" },
      detached: true,
      stdio: ["ignore", "pipe", "pipe"],
    });
    const current = child;
    current.stdout?.on("data", (chunk) => log(chunk.toString()));
    current.stderr?.on("data", (chunk) => log(chunk.toString()));
    current.once("error", (error) => { exit = { detail: error.message }; if (child === current) child = null; });
    current.once("exit", (code, signal) => { exit = { detail: `종료 ${signal || code}` }; if (child === current) child = null; });

    const deadline = Date.now() + startTimeoutMs;
    while (Date.now() < deadline) {
      if (exit) throw new Error(`엔진이 시작하자마자 멈췄습니다. (${exit.detail})`);
      const ready = await health();
      if (ready) return { url, owned: true, health: ready, stale: null };
      await new Promise((resolve) => setTimeout(resolve, pollMs));
    }
    stop();
    throw new Error(`엔진이 ${Math.round(startTimeoutMs / 1000)}초 안에 응답하지 않았습니다.`);
  }

  // 낡은 엔진을 새 코드로 바꾼다. 앱이 띄우지 않은 엔진도 바꿀 수 있도록 엔진에 끄기를 요청한다.
  // 엔진은 진행·대기 작업이 있으면 409로 거절하므로 작업을 끊지 않는다.
  async function restart() {
    let response = null;
    try {
      response = await fetchImpl(`${url}/api/shutdown`, { method: "POST", signal: AbortSignal.timeout(3000) });
    } catch (error) {
      if (await health()) return { restarted: false, reason: "unreachable", detail: error.message };
    }
    if (response && !response.ok) {
      const detail = await response.json().then((body) => body?.detail || "").catch(() => "");
      const reason = response.status === 409 ? "busy" : [404, 405].includes(response.status) ? "unsupported" : "refused";
      return { restarted: false, reason, detail };
    }
    const deadline = Date.now() + stopTimeoutMs;
    while (await health()) {
      if (Date.now() >= deadline) throw new Error(`엔진이 ${Math.round(stopTimeoutMs / 1000)}초 안에 멈추지 않았습니다.`);
      await new Promise((resolve) => setTimeout(resolve, pollMs));
    }
    return { restarted: true, ...(await start()) };
  }

  function stop() {
    const current = child;
    if (!current?.pid) return false;
    child = null;
    try {
      process.kill(-current.pid, "SIGTERM");
    } catch {
      try { current.kill("SIGTERM"); } catch { /* already gone */ }
    }
    return true;
  }

  return { url, start, stop, restart, health };
}
