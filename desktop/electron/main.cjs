"use strict";

const { spawn } = require("node:child_process");
const path = require("node:path");
const { app, BrowserWindow, dialog, ipcMain, shell } = require("electron");

const {
  findFreePort,
  resolveRepoRoot,
  buildBackendLaunchSpec,
  waitForBackendReady,
  terminateChildProcess,
} = require("./backendLauncher.cjs");

const ALLOWED_EXTERNAL_PROTOCOLS = new Set(["http:", "https:", "mailto:"]);
const STDERR_RING_LIMIT = 80;
const WINDOW_TITLE = "◈ myhns — SWE-Agent";

const isSmokeTest = process.env.MYHNS_SMOKE_TEST === "1";

let mainWindow = null;
let backendChild = null;
let backendExited = false;
let backendExitSummary = null;
const stderrRing = [];

function recordStderrChunk(chunk) {
  const text = Buffer.isBuffer(chunk) ? chunk.toString("utf8") : String(chunk);
  const lines = text.split(/\r?\n/);
  for (const line of lines) {
    if (line.trim().length === 0) {
      continue;
    }
    stderrRing.push(line);
    if (stderrRing.length > STDERR_RING_LIMIT) {
      stderrRing.shift();
    }
  }
}

function parseAllowedExternalUrl(rawUrl) {
  if (typeof rawUrl !== "string" || rawUrl.trim().length === 0) {
    return null;
  }
  try {
    const parsed = new URL(rawUrl.trim());
    if (!ALLOWED_EXTERNAL_PROTOCOLS.has(parsed.protocol)) {
      return null;
    }
    return parsed.toString();
  } catch {
    return null;
  }
}

function cleanupBackend() {
  if (!backendChild) {
    return;
  }
  const childToStop = backendChild;
  backendChild = null;
  terminateChildProcess(childToStop);
}

async function ensureBackendUrl() {
  const externalBackend = (process.env.MYHNS_BACKEND_URL || "").trim();
  if (externalBackend.length > 0) {
    const normalized = externalBackend.replace(/\/+$/, "");
    await waitForBackendReady(normalized, { timeoutMs: 15000, intervalMs: 150 });
    return normalized;
  }

  const host = "127.0.0.1";
  const port = await findFreePort(host);
  const repoRoot = resolveRepoRoot(__dirname);
  const workspaceDir = (process.env.MYHNS_WORKSPACE || "").trim() || repoRoot;
  const spec = buildBackendLaunchSpec({
    port,
    host,
    repoRoot,
    workspaceDir,
  });

  backendExited = false;
  backendExitSummary = null;
  stderrRing.length = 0;

  const child = spawn(spec.command, spec.args, {
    cwd: spec.cwd,
    env: spec.env,
    stdio: ["ignore", "pipe", "pipe"],
    windowsHide: true,
  });
  backendChild = child;

  if (child.stderr) {
    child.stderr.on("data", recordStderrChunk);
  }
  if (child.stdout && process.env.MYHNS_DEBUG_BACKEND === "1") {
    child.stdout.on("data", (chunk) => {
      process.stdout.write(chunk);
    });
  }

  child.once("error", (err) => {
    backendExited = true;
    backendExitSummary = `spawn error: ${err.message}`;
    recordStderrChunk(backendExitSummary);
  });

  child.once("exit", (code, signal) => {
    backendExited = true;
    backendExitSummary = `exit code=${String(code)} signal=${String(signal)}`;
  });

  const baseUrl = `http://${host}:${port}`;
  await waitForBackendReady(baseUrl, {
    timeoutMs: 15000,
    intervalMs: 150,
    isExited: () => backendExited,
  });
  return baseUrl;
}

function registerIpcHandlers() {
  ipcMain.handle("myhns:select-workspace", async () => {
    const owner = BrowserWindow.getFocusedWindow() || mainWindow;
    const options = {
      title: "Selecionar pasta do workspace",
      properties: ["openDirectory"],
    };
    const result = owner
      ? await dialog.showOpenDialog(owner, options)
      : await dialog.showOpenDialog(options);

    if (result.canceled || !Array.isArray(result.filePaths) || result.filePaths.length === 0) {
      return null;
    }
    return result.filePaths[0];
  });

  ipcMain.handle("myhns:open-external", async (_event, rawUrl) => {
    const safeUrl = parseAllowedExternalUrl(rawUrl);
    if (!safeUrl) {
      throw new Error(`Blocked external URL with disallowed protocol: ${String(rawUrl)}`);
    }
    await shell.openExternal(safeUrl);
  });
}

function attachSmokeTestProbe(win) {
  let completed = false;
  const safetyTimer = setTimeout(() => {
    if (completed) {
      return;
    }
    completed = true;
    process.stderr.write("ELECTRON_SMOKE_FAIL timed out waiting for page load\n");
    cleanupBackend();
    app.exit(1);
  }, 25000);

  const finishFailure = (reason) => {
    if (completed) {
      return;
    }
    completed = true;
    clearTimeout(safetyTimer);
    process.stderr.write(`ELECTRON_SMOKE_FAIL ${reason}\n`);
    cleanupBackend();
    app.exit(1);
  };

  win.webContents.once("did-fail-load", (_event, errorCode, errorDescription, validatedURL) => {
    finishFailure(`did-fail-load (${errorCode}): ${errorDescription} [${validatedURL}]`);
  });

  win.webContents.once("did-finish-load", async () => {
    if (completed) {
      return;
    }
    try {
      const summary = await win.webContents.executeJavaScript(
        `(() => new Promise((resolve) => {
          const deadline = Date.now() + 3000;
          const inspect = () => {
            const root = document.getElementById("root");
            const hasContent = Boolean(root && root.childElementCount > 0);
            if (hasContent || Date.now() >= deadline) {
              const bridge = window.myhnsDesktop;
              resolve({
                title: document.title,
                hasRoot: Boolean(root),
                rootChildCount: root ? root.childElementCount : 0,
                hasDesktopBridge: Boolean(bridge && bridge.isDesktop === true),
                platform: bridge ? bridge.platform : null,
                url: window.location.href,
              });
              return;
            }
            setTimeout(inspect, 50);
          };
          inspect();
        }))()`,
        true
      );

      if (!summary || !summary.hasRoot || typeof summary.title !== "string" || summary.title.length === 0) {
        finishFailure(`invalid DOM state: ${JSON.stringify(summary)}`);
        return;
      }

      completed = true;
      clearTimeout(safetyTimer);
      process.stdout.write(`ELECTRON_SMOKE_OK ${JSON.stringify(summary)}\n`);
      app.quit();
    } catch (err) {
      finishFailure(err instanceof Error ? err.message : String(err));
    }
  });
}

function createMainWindow(startUrl) {
  const win = new BrowserWindow({
    width: 1360,
    height: 860,
    minWidth: 900,
    minHeight: 620,
    backgroundColor: "#0F0D15",
    title: WINDOW_TITLE,
    autoHideMenuBar: true,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  win.webContents.setWindowOpenHandler(({ url }) => {
    const safeUrl = parseAllowedExternalUrl(url);
    if (safeUrl) {
      void shell.openExternal(safeUrl);
    }
    return { action: "deny" };
  });

  win.once("ready-to-show", () => {
    if (!isSmokeTest && !win.isDestroyed()) {
      win.show();
    }
  });

  win.on("closed", () => {
    if (mainWindow === win) {
      mainWindow = null;
    }
  });

  if (isSmokeTest) {
    attachSmokeTestProbe(win);
  }

  mainWindow = win;
  void win.loadURL(startUrl);
  return win;
}

function formatStartupFailure(err) {
  const baseMessage = err instanceof Error ? err.message : String(err);
  const details = [baseMessage];
  if (backendExitSummary) {
    details.push(`Status do processo: ${backendExitSummary}`);
  }
  if (stderrRing.length > 0) {
    details.push("", "Últimas linhas do backend (stderr):", ...stderrRing.slice(-20));
  }
  return details.join("\n");
}

const gotSingleInstanceLock = app.requestSingleInstanceLock();

if (!gotSingleInstanceLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (!mainWindow) {
      return;
    }
    if (mainWindow.isMinimized()) {
      mainWindow.restore();
    }
    mainWindow.show();
    mainWindow.focus();
  });

  app.on("before-quit", () => {
    cleanupBackend();
  });

  app.on("will-quit", () => {
    cleanupBackend();
  });

  app.on("window-all-closed", () => {
    cleanupBackend();
    if (process.platform !== "darwin" || isSmokeTest) {
      app.quit();
    }
  });

  for (const signal of ["SIGINT", "SIGTERM"]) {
    process.on(signal, () => {
      cleanupBackend();
      app.quit();
    });
  }

  app.whenReady().then(async () => {
    registerIpcHandlers();

    try {
      const backendUrl = await ensureBackendUrl();
      const explicitStartUrl = (process.env.MYHNS_START_URL || "").trim();
      const startUrl = explicitStartUrl.length > 0 ? explicitStartUrl : backendUrl;
      createMainWindow(startUrl);
    } catch (err) {
      const report = formatStartupFailure(err);
      cleanupBackend();
      if (isSmokeTest) {
        process.stderr.write(`ELECTRON_SMOKE_FAIL ${report}\n`);
        app.exit(1);
      } else {
        dialog.showErrorBox("myhns — Falha ao iniciar backend", report);
        app.quit();
      }
    }
  });
}
