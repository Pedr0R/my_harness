"use strict";

const { spawnSync } = require("node:child_process");
const net = require("node:net");
const path = require("node:path");

function findFreePort(host = "127.0.0.1") {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();

    server.once("error", (err) => {
      reject(err);
    });

    server.listen(0, host, () => {
      const address = server.address();
      if (!address || typeof address !== "object" || typeof address.port !== "number") {
        server.close(() => {
          reject(new Error(`Unable to determine allocated port on host ${host}`));
        });
        return;
      }

      const { port } = address;
      server.close((closeErr) => {
        if (closeErr) {
          reject(closeErr);
          return;
        }
        resolve(port);
      });
    });
  });
}

function resolveRepoRoot(electronDir) {
  const override = process.env.MYHNS_REPO_ROOT;
  if (typeof override === "string" && override.trim().length > 0) {
    return path.resolve(override.trim());
  }
  return path.resolve(electronDir, "..", "..");
}

function buildPythonPath(existingValue, repoRoot) {
  const entries = typeof existingValue === "string" && existingValue.length > 0
    ? existingValue.split(path.delimiter).filter(Boolean)
    : [];

  const normalizedTarget = path.normalize(repoRoot);
  const alreadyPresent = entries.some((entry) => path.normalize(entry) === normalizedTarget);
  if (alreadyPresent) {
    return entries.join(path.delimiter);
  }
  return [repoRoot, ...entries].join(path.delimiter);
}

function buildBackendLaunchSpec({
  port,
  host = "127.0.0.1",
  repoRoot,
  workspaceDir,
  pythonExecutable,
  baseEnv = process.env,
}) {
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new RangeError(`Invalid backend port: ${String(port)}`);
  }
  if (typeof repoRoot !== "string" || repoRoot.trim().length === 0) {
    throw new Error("repoRoot is required to build backend launch spec");
  }

  const resolvedRepoRoot = path.resolve(repoRoot);
  const resolvedWorkspace =
    typeof workspaceDir === "string" && workspaceDir.trim().length > 0
      ? path.resolve(workspaceDir)
      : resolvedRepoRoot;

  const envPython =
    typeof baseEnv.MYHNS_PYTHON === "string" && baseEnv.MYHNS_PYTHON.trim().length > 0
      ? baseEnv.MYHNS_PYTHON.trim()
      : "";
  const defaultPython = process.platform === "win32" ? "python" : "python3";
  const command =
    typeof pythonExecutable === "string" && pythonExecutable.trim().length > 0
      ? pythonExecutable.trim()
      : envPython || defaultPython;

  const env = {
    ...baseEnv,
    PYTHONUNBUFFERED: "1",
    PYTHONPATH: buildPythonPath(baseEnv.PYTHONPATH, resolvedRepoRoot),
  };

  return {
    command,
    args: [
      "-m",
      "web_ui",
      "--host",
      host,
      "--port",
      String(port),
      "--cwd",
      resolvedWorkspace,
    ],
    cwd: resolvedRepoRoot,
    env,
  };
}

function delay(ms) {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

async function waitForBackendReady(
  baseUrl,
  {
    timeoutMs = 15000,
    intervalMs = 150,
    fetchImpl = globalThis.fetch,
    isExited,
  } = {}
) {
  if (typeof baseUrl !== "string" || baseUrl.trim().length === 0) {
    throw new Error("baseUrl is required to poll backend readiness");
  }
  if (typeof fetchImpl !== "function") {
    throw new Error("fetchImpl must be a function");
  }

  const healthUrl = `${baseUrl.replace(/\/+$/, "")}/api/health`;
  const deadline = Date.now() + Math.max(0, timeoutMs);
  const checkExited = typeof isExited === "function" ? isExited : () => false;
  let lastReason = "no response received";

  while (true) {
    if (checkExited()) {
      throw new Error(`Backend process exited before ${healthUrl} became ready`);
    }

    try {
      const response = await fetchImpl(healthUrl, {
        method: "GET",
        headers: { Accept: "application/json" },
      });

      if (response && response.ok) {
        const payload = await response.json();
        if (payload && payload.ok === true) {
          return payload;
        }
        lastReason = "health endpoint returned ok !== true";
      } else if (response) {
        lastReason = `HTTP ${response.status}`;
      } else {
        lastReason = "empty response";
      }
    } catch (err) {
      lastReason = err instanceof Error ? err.message : String(err);
    }

    if (checkExited()) {
      throw new Error(`Backend process exited before ${healthUrl} became ready`);
    }

    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) {
      throw new Error(
        `Timed out after ${timeoutMs}ms waiting for backend at ${healthUrl} (${lastReason})`
      );
    }

    await delay(Math.min(Math.max(1, intervalMs), remainingMs));
  }
}

function terminateChildProcess(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null || child.killed) {
    return false;
  }

  if (process.platform === "win32" && typeof child.pid === "number" && child.pid > 0) {
    const result = spawnSync("taskkill", ["/pid", String(child.pid), "/t", "/f"], {
      stdio: "ignore",
      windowsHide: true,
    });
    if (!result.error && result.status === 0) {
      return true;
    }
  }

  if (typeof child.kill !== "function") {
    return false;
  }

  try {
    child.kill("SIGTERM");
    return true;
  } catch (err) {
    if (err && typeof err === "object" && "code" in err && err.code === "ESRCH") {
      return false;
    }
    throw err;
  }
}

module.exports = {
  findFreePort,
  resolveRepoRoot,
  buildBackendLaunchSpec,
  waitForBackendReady,
  terminateChildProcess,
};
