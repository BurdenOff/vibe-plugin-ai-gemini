/**
 * BOFF-36239 review: Stop in the app (cancelRequest), a deleted session and a
 * stopped plugin end the Gemini CLI process, and the CLI trusts only a folder
 * the user chose.
 */
import { afterAll, describe, expect, it, mock } from "bun:test";
import {
  chmodSync,
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

mock.module("@google/genai", () => {
  class MockGoogleGenAI {
    constructor(_opts: { apiKey: string }) {
      // no-op stub
    }
  }
  return { GoogleGenAI: MockGoogleGenAI };
});

const { createPlugin } = await import("../index.js");

interface TestProvider {
  setMode(m: "cli"): void;
  createSession(c: Record<string, unknown>): Promise<{ id: string }>;
  sendPrompt(id: string, p: string): Promise<{ content: string }>;
  streamPrompt(
    id: string,
    p: string,
    context?: unknown[],
    onChunk?: (c: { type: string; content: string }) => void,
  ): Promise<{ content: string }>;
  cancelRequest(id: string): Promise<void>;
  destroySession(id: string): Promise<void>;
  getUsageStats(id: string): Promise<{ requestCount: number }>;
}

const dir = mkdtempSync(join(tmpdir(), "gemini-36239-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

function alive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function waitFor(check: () => boolean, ms = 5000): Promise<void> {
  const end = Date.now() + ms;
  while (!check()) {
    if (Date.now() > end) throw new Error("timed out");
    await Bun.sleep(20);
  }
}

/** Run `body` with a fake `gemini` on PATH and a CLI-mode provider. */
async function withFakeCli<T>(
  script: string,
  body: (p: TestProvider) => Promise<T>,
): Promise<T> {
  const bin = join(dir, "gemini");
  writeFileSync(bin, `#!/bin/sh\n${script}\n`);
  chmodSync(bin, 0o755);
  const savedPath = process.env.PATH;
  const savedKeys = [process.env.GEMINI_API_KEY, process.env.GOOGLE_API_KEY];
  process.env.PATH = `${dir}:${savedPath}`;
  delete process.env.GEMINI_API_KEY;
  delete process.env.GOOGLE_API_KEY;
  try {
    const provider = createPlugin({ name: "t", dataDir: dir }).providers!
      .ai! as unknown as TestProvider;
    provider.setMode("cli");
    return await body(provider);
  } finally {
    process.env.PATH = savedPath;
    if (savedKeys[0] !== undefined) process.env.GEMINI_API_KEY = savedKeys[0];
    if (savedKeys[1] !== undefined) process.env.GOOGLE_API_KEY = savedKeys[1];
  }
}

describe("Stop ends the Gemini CLI (BOFF-36239 review)", () => {
  const pidFile = join(dir, "cli.pid");
  const slow = `echo $$ > '${pidFile}'; exec sleep 30`;

  async function runningPid(): Promise<number> {
    await waitFor(() => existsSync(pidFile));
    const pid = Number(readFileSync(pidFile, "utf8").trim());
    rmSync(pidFile, { force: true });
    return pid;
  }

  it("cancelRequest stops a one-shot prompt and its process", async () => {
    await withFakeCli(slow, async (p) => {
      const s = await p.createSession({
        name: "t",
        agentType: "gemini",
        workingDirectory: dir,
      });
      const reply = p.sendPrompt(s.id, "hi");
      const pid = await runningPid();
      expect(alive(pid)).toBe(true);
      await p.cancelRequest(s.id);
      await expect(reply).rejects.toThrow("Request cancelled");
      await waitFor(() => !alive(pid));
      // A stopped turn is not counted as a finished request.
      expect((await p.getUsageStats(s.id)).requestCount).toBe(0);
    });
  });

  it("cancelRequest stops a streamed prompt and its process", async () => {
    await withFakeCli(slow, async (p) => {
      const s = await p.createSession({
        name: "t",
        agentType: "gemini",
        workingDirectory: dir,
      });
      const chunks: string[] = [];
      const reply = p.streamPrompt(s.id, "hi", undefined, (c) =>
        chunks.push(c.type),
      );
      const pid = await runningPid();
      await p.cancelRequest(s.id);
      await expect(reply).rejects.toThrow("Request cancelled");
      await waitFor(() => !alive(pid));
      expect(chunks).not.toContain("done");
    });
  });

  it("deleting the session stops its running process", async () => {
    await withFakeCli(slow, async (p) => {
      const s = await p.createSession({
        name: "t",
        agentType: "gemini",
        workingDirectory: dir,
      });
      const reply = p.sendPrompt(s.id, "hi");
      const pid = await runningPid();
      await p.destroySession(s.id);
      await expect(reply).rejects.toThrow("Request cancelled");
      await waitFor(() => !alive(pid));
    });
  });
});

describe("folder trust (BOFF-36239 review)", () => {
  const argsFile = join(dir, "trust-args.txt");
  const record = `printf '%s\\n' "$@" > '${argsFile}'; echo answer`;

  it("does not trust a folder the user did not choose", async () => {
    await withFakeCli(record, async (p) => {
      const s = await p.createSession({ name: "t", agentType: "gemini" });
      expect((await p.sendPrompt(s.id, "hi")).content).toBe("answer");
      expect(readFileSync(argsFile, "utf8")).not.toContain("--skip-trust");
    });
  });

  it("trusts the folder the user chose", async () => {
    await withFakeCli(record, async (p) => {
      const s = await p.createSession({
        name: "t",
        agentType: "gemini",
        workingDirectory: dir,
      });
      await p.sendPrompt(s.id, "hi");
      expect(readFileSync(argsFile, "utf8")).toContain("--skip-trust");
    });
  });

  it("names the next step when the CLI refuses an untrusted folder", async () => {
    await withFakeCli(
      "echo 'FatalUntrustedWorkspaceError: folder is not trusted' >&2; exit 55",
      async (p) => {
        const s = await p.createSession({ name: "t", agentType: "gemini" });
        await expect(p.sendPrompt(s.id, "hi")).rejects.toThrow(
          "Choose a working folder",
        );
      },
    );
  });
});
