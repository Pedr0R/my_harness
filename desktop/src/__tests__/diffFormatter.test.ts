import { describe, expect, it } from "vitest";
import {
  classifyDiffLines,
  formatCostLimitUsd,
  formatCostUsd,
  formatDurationMs,
  summarizeToolArgs,
} from "../services/diffFormatter";

describe("classifyDiffLines", () => {
  it("classifies meta, hunk, add, del, and context lines in unified diffs", () => {
    const diff = [
      "--- a/src/app.ts",
      "+++ b/src/app.ts",
      "@@ -1,3 +1,3 @@",
      " const a = 1;",
      "-const b = 2;",
      "+const b = 3;",
    ].join("\r\n");

    expect(classifyDiffLines(diff)).toEqual([
      { kind: "meta", text: "--- a/src/app.ts" },
      { kind: "meta", text: "+++ b/src/app.ts" },
      { kind: "hunk", text: "@@ -1,3 +1,3 @@" },
      { kind: "ctx", text: " const a = 1;" },
      { kind: "del", text: "-const b = 2;" },
      { kind: "add", text: "+const b = 3;" },
    ]);
  });

  it("returns an empty array for empty diff text", () => {
    expect(classifyDiffLines("")).toEqual([]);
  });
});

describe("summarizeToolArgs", () => {
  it("prioritizes bash cmd, path/pattern/query/task, apply_patch target, and falls back to key=value", () => {
    expect(summarizeToolArgs("bash", { cmd: "pytest  -q\n tests/" })).toBe("pytest -q tests/");
    expect(summarizeToolArgs("read_file", { path: "src/index.ts", start: 1 })).toBe("src/index.ts");
    expect(summarizeToolArgs("grep", { pattern: "parseHarnessState" })).toBe("parseHarnessState");
    expect(
      summarizeToolArgs("apply_patch", {
        patch: "--- a/foo.py\n+++ b/src/foo.py\n@@ -1 +1 @@\n-a\n+b",
      }),
    ).toBe("src/foo.py");
    expect(summarizeToolArgs("apply_patch", { patch: "raw patch body" })).toBe("14 chars");
    expect(summarizeToolArgs("custom_tool", { count: 3, dryRun: true })).toBe("count=3, dryRun=true");
    expect(summarizeToolArgs("empty_tool", {})).toBe("");
  });
});

describe("formatCostUsd & formatCostLimitUsd", () => {
  it("formats currency values with expected precision and handles non-finite inputs", () => {
    expect(formatCostUsd(0.004)).toBe("$0.0040");
    expect(formatCostUsd(1.25)).toBe("$1.2500");
    expect(formatCostUsd(Number.NaN)).toBe("$0.0000");

    expect(formatCostLimitUsd(2.5)).toBe("$2.50");
    expect(formatCostLimitUsd(1)).toBe("$1.00");
    expect(formatCostLimitUsd(0.25)).toBe("$0.2500");
    expect(formatCostLimitUsd(Number.POSITIVE_INFINITY)).toBe("$0.00");
  });
});

describe("formatDurationMs", () => {
  it("returns null for null, negative, or non-finite values", () => {
    expect(formatDurationMs(null)).toBeNull();
    expect(formatDurationMs(-5)).toBeNull();
    expect(formatDurationMs(Number.NaN)).toBeNull();
    expect(formatDurationMs(Number.POSITIVE_INFINITY)).toBeNull();
  });

  it("formats sub-100ms in ms and >= 100ms in tenths of a second", () => {
    expect(formatDurationMs(0)).toBe("0ms");
    expect(formatDurationMs(42.4)).toBe("42ms");
    expect(formatDurationMs(99)).toBe("99ms");
    expect(formatDurationMs(100)).toBe("0.1s");
    expect(formatDurationMs(600)).toBe("0.6s");
    expect(formatDurationMs(1420)).toBe("1.4s");
  });
});
