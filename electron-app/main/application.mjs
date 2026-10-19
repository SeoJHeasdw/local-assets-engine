import { createEngineService, DEFAULT_PORT, restartRefusal, shouldStopEngine, staleQuestion } from "./engine.mjs";
import { createIpcService } from "./ipc.mjs";
import { ENGINE_PYTHON, ROOT } from "./paths.mjs";
import { createWindowService } from "./window.mjs";

// Electron 객체는 여기서만 들어온다. 서비스는 Node 테스트에서도 그대로 돌 수 있다.
export function createStudio({ app, BrowserWindow, dialog, ipcMain, shell, session = null, engine = null, watchMs = 5000 }) {
  const state = { mainWindow: null, engineUrl: null, engineOwned: false, outputDir: null, busyJob: null,
    engineBusy: false, engineStale: null };
  let healthTimer = null;
  const engineService = engine || createEngineService({
    python: ENGINE_PYTHON,
    root: ROOT,
    port: Number(process.env.LOCAL_ASSETS_PORT) || DEFAULT_PORT,
    log: (text) => process.stdout.write(`[engine] ${text}`),
  });
  const { createWindow, showStartup, showStudio } = createWindowService({ BrowserWindow, app, state, session });

  function adopt({ url, owned, health, stale = null }) {
    Object.assign(state, { engineUrl: url, engineOwned: owned, outputDir: health.outputDir,
      busyJob: health.currentJob || null, engineBusy: Boolean(health.busy), engineStale: stale });
  }

  // 떠 있던 엔진의 코드가 저장소와 다르면 다시 시작을 묻는다. 엔진이 한가할 때만 묻고, 바쁘면 작업이
  // 끝난 뒤 감시에서 묻는다. 한 엔진에 한 번만 묻는다. 화면을 시작 화면으로 바꿨으면 참을 돌려준다.
  async function offerRestart() {
    const stale = state.engineStale;
    if (!stale || stale.asked || state.engineBusy || !state.mainWindow || !dialog) return false;
    stale.asked = true;
    const { response } = await dialog.showMessageBox(state.mainWindow, staleQuestion(stale));
    if (response !== 0) return false;
    await showStartup();
    const result = await engineService.restart();
    if (result.restarted) {
      adopt(result);
    } else {
      if (result.reason === "busy") stale.asked = false;
      await dialog.showMessageBox(state.mainWindow, restartRefusal(result));
    }
    return true;
  }

  let connecting = null;
  function connect() {
    connecting ||= (async () => {
      await showStartup();
      try {
        adopt(await engineService.start());
        await offerRestart();
        watchEngine();
        await showStudio(state.engineUrl);
        return { ok: true };
      } catch (error) {
        await showStartup(error.message);
        return { ok: false, message: error.message };
      } finally {
        connecting = null;
      }
    })();
    return connecting;
  }

  // 종료 시점에는 비동기 검사를 할 수 없다. 진행 중인 작업을 미리 알아 둔다.
  function watchEngine() {
    clearInterval(healthTimer);
    healthTimer = setInterval(async () => {
      const health = await engineService.health();
      state.busyJob = health?.currentJob || null;
      state.engineBusy = Boolean(health?.busy);
      if (!health || connecting) return;
      try {
        if (await offerRestart()) await showStudio(state.engineUrl);
      } catch (error) {
        await showStartup(error.message);
      }
    }, watchMs);
    healthTimer.unref?.();
  }

  const { registerIpc } = createIpcService({ ipcMain, dialog, shell, state, reconnect: connect, app });

  function openWindow() {
    createWindow();
    return connect();
  }

  async function start() {
    registerIpc();
    await openWindow();
  }

  function stop() {
    clearInterval(healthTimer);
    if (shouldStopEngine({ owned: state.engineOwned, busyJob: state.busyJob })) engineService.stop();
    else if (state.busyJob) process.stdout.write(`[engine] 작업 ${state.busyJob} 이(가) 진행 중이라 엔진을 남겨 둡니다.\n`);
  }

  return { start, stop, openWindow, state };
}

export function startStudio(electron) {
  const studio = createStudio(electron);
  const { app, BrowserWindow } = electron;
  app.whenReady().then(async () => {
    await studio.start();
    app.on("activate", () => {
      if (BrowserWindow.getAllWindows().length === 0) studio.openWindow();
    });
  });
  app.on("before-quit", studio.stop);
  app.on("window-all-closed", () => {
    if (process.platform !== "darwin") app.quit();
  });
  return studio;
}
