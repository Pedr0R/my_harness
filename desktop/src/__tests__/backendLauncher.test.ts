import { createRequire } from "node:module";
import * as net from "node:net";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

interface BackendLaunchSpec {
  command: string;
  args: string[];
  cwd: string;
  env: NodeJS.ProcessEnv;
}

interface WaitOptions {
  timeoutMs?: number;
  intervalMs?: number;
  fetchImpl?: (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; json: () => Promise<unknown> }>;
  isExited?: () => boolean;
}

interface BackendLauncherModule {
  findFreePort: (host?: string) => Promise<number>;
  resolveRepoRoot: (electronDir: string) => string;
  buildBackendLaunchSpec: (params: {
    port: number;
    host?: string;
    repoRoot: string;
    workspaceDir?: string;
    pythonExecutable?: string;
    baseEnv?: NodeJS.ProcessEnv;
  }) => BackendLaunchSpec;
  waitForBackendReady: (baseUrl: string, options?: WaitOptions) => Promise<{ ok: boolean; [key: string]: unknown }>;
  terminateChildProcess: (child: {
    pid?: number;
    exitCode: number | null;
    signalCode: string | null;
    killed: boolean;
    kill: (signal?: string) => boolean;
  } | null | undefined) => boolean;
}

const require = createRequire(import.meta.url);
const launcher = require("../../electron/backendLauncher.cjs") as BackendLauncherModule;

describe("backendLauncher", () => {
  const originalRepoRoot = process.env.MYHNS_REPO_ROOT;

  afterEach(() => {
    if (originalRepoRoot === undefined) {
      delete process.env.MYHNS_REPO_ROOT;
    } else {
      process.env.MYHNS_REPO_ROOT = originalRepoRoot;
    }
  });

  describe("findFreePort", () => {
    it("allocates a valid ephemeral port and releases it cleanly", async () => {
      const port = await launcher.findFreePort("127.0.0.1");
      expect(Number.isInteger(port)).toBe(true);
      expect(port).toBeGreaterThan(0);
      expect(port).toBeLessThanOrEqual(65535);

      await new Promise<void>((resolve, reject) => {
        const probe = net.createServer();
        probe.once("error", reject);
        probe.listen(port, "127.0.0.1", () => {
          probe.close((err) => (err ? reject(err) : resolve()));
        });
      });
    });
  });

  describe("resolveRepoRoot", () => {
    it("resolves two levels above the electron directory by default", () => {
      delete process.env.MYHNS_REPO_ROOT;
      const electronDir = path.resolve(os.tmpdir(), "workspace", "my_harness", "desktop", "electron");
      expect(launcher.resolveRepoRoot(electronDir)).toBe(path.resolve(electronDir, "..", ".."));
    });

    it("honors MYHNS_REPO_ROOT override when set", () => {
      const customRoot = path.resolve(os.tmpdir(), "custom", "repo");
      process.env.MYHNS_REPO_ROOT = customRoot;
      expect(launcher.resolveRepoRoot(path.resolve(os.tmpdir(), "ignored", "electron"))).toBe(customRoot);
    });
  });

  describe("buildBackendLaunchSpec", () => {
    it("constructs web_ui command, arguments, cwd, and PYTHONPATH", () => {
      const repoRoot = path.resolve(os.tmpdir(), "projects", "my_harness");
      const workspaceDir = path.resolve(os.tmpdir(), "projects", "target_repo");
      const spec = launcher.buildBackendLaunchSpec({
        port: 8765,
        host: "127.0.0.1",
        repoRoot,
        workspaceDir,
        pythonExecutable: "custom-python",
        baseEnv: { PATH: "/usr/bin" },
      });

      expect(spec.command).toBe("custom-python");
      expect(spec.args).toEqual([
        "-m",
        "web_ui",
        "--host",
        "127.0.0.1",
        "--port",
        "8765",
        "--cwd",
        workspaceDir,
      ]);
      expect(spec.cwd).toBe(repoRoot);
      expect(spec.env.PYTHONPATH).toBe(repoRoot);
      expect(spec.env.PYTHONUNBUFFERED).toBe("1");
    });

    it("falls back to MYHNS_PYTHON and prepends repoRoot without duplicating PYTHONPATH", () => {
      const repoRoot = path.resolve(os.tmpdir(), "projects", "my_harness");
      const existingLib = path.resolve(os.tmpdir(), "libs", "extra");

      const first = launcher.buildBackendLaunchSpec({
        port: 9001,
        repoRoot,
        baseEnv: {
          MYHNS_PYTHON: "/venv/bin/python",
          PYTHONPATH: existingLib,
        },
      });
      expect(first.command).toBe("/venv/bin/python");
      expect(first.env.PYTHONPATH).toBe(`${repoRoot}${path.delimiter}${existingLib}`);

      const second = launcher.buildBackendLaunchSpec({
        port: 9001,
        repoRoot,
        baseEnv: {
          PYTHONPATH: `${existingLib}${path.delimiter}${repoRoot}`,
        },
      });
      expect(second.env.PYTHONPATH).toBe(`${existingLib}${path.delimiter}${repoRoot}`);
    });

    it("rejects out-of-range ports", () => {
      const repoRoot = path.resolve(os.tmpdir(), "projects", "my_harness");
      expect(() => launcher.buildBackendLaunchSpec({ port: 0, repoRoot })).toThrow(RangeError);
      expect(() => launcher.buildBackendLaunchSpec({ port: 70000, repoRoot })).toThrow(RangeError);
    });
  });

  describe("waitForBackendReady", () => {
    it("succeeds after transient network and non-ready responses", async () => {
      let attempt = 0;
      const requestedUrls: string[] = [];

      const fetchImpl = vi.fn(async (url: string) => {
        requestedUrls.push(url);
        attempt += 1;
        if (attempt === 1) {
          throw new Error("ECONNREFUSED");
        }
        if (attempt === 2) {
          return { ok: false, status: 503, json: async () => ({ ok: false }) };
        }
        if (attempt === 3) {
          return { ok: true, status: 200, json: async () => ({ ok: false }) };
        }
        return { ok: true, status: 200, json: async () => ({ ok: true, phase: "idle" }) };
      });

      const payload = await launcher.waitForBackendReady("http://127.0.0.1:8123/", {
        timeoutMs: 2000,
        intervalMs: 5,
        fetchImpl,
      });

      expect(payload).toEqual({ ok: true, phase: "idle" });
      expect(fetchImpl).toHaveBeenCalledTimes(4);
      expect(requestedUrls.every((u) => u === "http://127.0.0.1:8123/api/health")).toBe(true);
    });

    it("aborts immediately when isExited becomes true", async () => {
      let exited = false;
      const fetchImpl = vi.fn(async () => {
        exited = true;
        throw new Error("ECONNREFUSED");
      });

      const start = Date.now();
      await expect(
        launcher.waitForBackendReady("http://127.0.0.1:8124", {
          timeoutMs: 5000,
          intervalMs: 200,
          fetchImpl,
          isExited: () => exited,
        })
      ).rejects.toThrow(/exited/i);

      expect(fetchImpl).toHaveBeenCalledTimes(1);
      expect(Date.now() - start).toBeLessThan(1000);
    });

    it("fails with a timeout error when health never becomes ready", async () => {
      const fetchImpl = vi.fn(async () => ({
        ok: false,
        status: 503,
        json: async () => ({ ok: false }),
      }));

      await expect(
        launcher.waitForBackendReady("http://127.0.0.1:8125", {
          timeoutMs: 40,
          intervalMs: 10,
          fetchImpl,
        })
      ).rejects.toThrow(/timed out/i);

      expect(fetchImpl.mock.calls.length).toBeGreaterThanOrEqual(2);
    });
  });

  describe("terminateChildProcess", () => {
    it("is idempotent for null or already-exited processes", () => {
      expect(launcher.terminateChildProcess(null)).toBe(false);
      expect(launcher.terminateChildProcess(undefined)).toBe(false);

      const kill = vi.fn(() => true);
      expect(
        launcher.terminateChildProcess({
          exitCode: 0,
          signalCode: null,
          killed: false,
          kill,
        })
      ).toBe(false);
      expect(kill).not.toHaveBeenCalled();

      expect(
        launcher.terminateChildProcess({
          exitCode: null,
          signalCode: null,
          killed: true,
          kill,
        })
      ).toBe(false);
      expect(kill).not.toHaveBeenCalled();
    });
  });
});
