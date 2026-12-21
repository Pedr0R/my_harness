"use strict";

const { spawn } = require("node:child_process");
const path = require("node:path");
const electronBinary = require("electron");

const {
  resolveRepoRoot,
  buildBackendLaunchSpec,
  waitForBackendReady,
  terminateChildProcess,
} = require("./backendLauncher.cjs");

function delay(ms) {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

async function waitForHttpServer(url, { timeoutMs = 20000, intervalMs = 150, isExited } = {}) {
  const deadline = Date.now() + Math.max(0, timeoutMs);
  const checkExited = typeof isExited === "function" ? isExited : () => false;
  let lastReason = "no response";

  while (true) {
    if (checkExited()) {
      throw new Error(`Process exited before ${url} became reachable`);
    }

    try {
      const response = await fetch(url, { method: "GET" });
      if (response.ok) {
        return;
      }
      lastReason = `HTTP ${response.status}`;
    } catch (err) {
      lastReason = err instanceof Error ? err.message : String(err);
    }

    if (checkExited()) {
      throw new Error(`Process exited before ${url} became reachable`);
    }

    const remaining = deadline - Date.now();
    if (remaining <= 0) {
      throw new Error(`Timed out after ${timeoutMs}ms waiting for ${url} (${lastReason})`);
    }
    await delay(Math.min(intervalMs, remaining));
  }
}

async function run() {
  const desktopDir = path.resolve(__dirname, "..");
  const repoRoot = resolveRepoRoot(__dirname);
  const workspaceDir = (process.env.MYHNS_WORKSPACE || "").trim() || repoRoot;

  const host = "127.0.0.1";
  const rawPort = process.env.MYHNS_DEV_PORT;
  const devPort = rawPort && rawPort.trim().length > 0 ? Number(rawPort) : 8000;
  const backendUrl = `http://${host}:${devPort}`;
  const viteUrl = (process.env.MYHNS_VITE_URL || "http://127.0.0.1:5173").replace(/\/+$/, "");

  const children = [];
  let shuttingDown = false;

  const shutdownAll = () => {
    if (shuttingDown) {
      return;
    }
    shuttingDown = true;
    for (let i = children.length - 1; i >= 0; i -= 1) {
      terminateChildProcess(children[i]);
    }
  };

  for (const signal of ["SIGINT", "SIGTERM"]) {
    process.on(signal, () => {
      shutdownAll();
      process.exit(0);
    });
  }

  let backendExited = false;
  let viteExited = false;

  try {
    const backendSpec = buildBackendLaunchSpec({
      port: devPort,
      host,
      repoRoot,
      workspaceDir,
    });
    const backendChild = spawn(backendSpec.command, backendSpec.args, {
      cwd: backendSpec.cwd,
      env: backendSpec.env,
      stdio: "inherit",
      windowsHide: false,
    });
    children.push(backendChild);
    backendChild.once("exit", () => {
      backendExited = true;
    });

    const npmCmd = process.platform === "win32" ? "npm.cmd" : "npm";
    const viteChild = spawn(npmCmd, ["run", "dev"], {
      cwd: desktopDir,
      env: process.env,
      stdio: "inherit",
      shell: process.platform === "win32",
    });
    children.push(viteChild);
    viteChild.once("exit", () => {
      viteExited = true;
    });

    await Promise.all([
      waitForBackendReady(backendUrl, {
        timeoutMs: 20000,
        intervalMs: 150,
        isExited: () => backendExited,
      }),
      waitForHttpServer(viteUrl, {
        timeoutMs: 20000,
        intervalMs: 150,
        isExited: () => viteExited,
      }),
    ]);

    const electronChild = spawn(electronBinary, ["."], {
      cwd: desktopDir,
      env: {
        ...process.env,
        MYHNS_BACKEND_URL: backendUrl,
        MYHNS_START_URL: viteUrl,
      },
      stdio: "inherit",
    });
    children.push(electronChild);

    const exitCode = await new Promise((resolve) => {
      electronChild.once("exit", (code) => {
        resolve(typeof code === "number" ? code : 0);
      });
      electronChild.once("error", () => {
        resolve(1);
      });
    });

    shutdownAll();
    process.exit(exitCode);
  } catch (err) {
    shutdownAll();
    process.stderr.write(`devRunner failed: ${err instanceof Error ? err.message : String(err)}\n`);
    process.exit(1);
  }
}

void run();
