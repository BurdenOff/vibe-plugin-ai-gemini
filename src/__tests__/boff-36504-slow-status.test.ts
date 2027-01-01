/**
 * BOFF-36504: on a busy machine `gemini --version` took 28 to 34 s. The
 * provider used to give up and report "the Gemini CLI is not usable", and
 * without an API key the provider stayed not ready. A status check that only
 * ran out of time must say so (the state is not known yet), keep a version
 * the binary already answered, and never lead to a reinstall.
 */
import { describe, expect, it, mock } from "bun:test";
import type { RunResult, VendorCliEnv } from "../vendor-cli.js";

mock.module("@google/genai", () => {
  class MockGoogleGenAI {
    constructor(_opts: { apiKey: string }) {
      // no-op stub
    }
  }
  return { GoogleGenAI: MockGoogleGenAI };
});

const {
  createPrereqsRoutes,
  geminiCliReadiness,
  geminiCliRunnable,
  StatusCheckTimeoutError,
} = await import("../index.js");
const {
  clearVersionCache,
  commandVersion,
  commandVersionCheck,
  FAILED_VERSION_TTL_MS,
  VERSION_RETRY_TIMEOUT_MS,
} = await import("../vendor-cli.js");

const TIMED_OUT: RunResult = {
  exitCode: null,
  stdout: "",
  stderr: "",
  timedOut: true,
};

/** `gemini` at /bin/gemini answers with the queued results, in order. */
function slowHost(answers: RunResult[], env?: Record<string, string>) {
  const timeouts: (number | undefined)[] = [];
  const host: VendorCliEnv = {
    platform: "linux",
    env: env ?? { PATH: "/bin", GEMINI_API_KEY: "test-key" },
    home: "/home/u",
    exists: (p) => p === "/bin/gemini" || p === "/bin/node",
    execPath: "/opt/agent/bun",
    mtimeMs: (p) => (p === "/bin/gemini" ? 1000 : null),
    readHead: () => null,
    readText: () => null,
    realPath: (p) => p,
    run: (cmd, opts) => {
      if (cmd[0] === "/bin/node")
        return { exitCode: 0, stdout: "v22.11.0", stderr: "" };
      timeouts.push(opts?.timeoutMs);
      return answers.shift() ?? TIMED_OUT;
    },
  };
  return { host, timeouts };
}

async function call(
  app: { handle: (r: Request) => Promise<Response> },
  path: string,
  post = false,
) {
  const res = await app.handle(
    new Request(
      `http://localhost${path}`,
      post ? { method: "POST" } : undefined,
    ),
  );
  return (await res.json()) as {
    satisfied?: boolean;
    checking?: boolean;
    missing?: unknown[];
    ok?: boolean;
    errors?: Array<{ message: string }>;
  };
}

describe("BOFF-36504: a slow `gemini --version` is not a broken CLI", () => {
  it("reports a timeout as still being checked, not as failed", async () => {
    clearVersionCache();
    const { host, timeouts } = slowHost([TIMED_OUT, TIMED_OUT]);
    const r = await geminiCliRunnable(host);
    expect(r.checking).toBe(true);
    expect(r.installed).toBe(true);
    expect(r.message).toContain("did not answer");
    expect(r.message).not.toContain("failed");
    expect(r.nextStep).toBeUndefined();
    // First try plus one longer try, not shorter than the tracker's 20 s.
    expect(timeouts).toEqual([8000, VERSION_RETRY_TIMEOUT_MS]);
    expect(VERSION_RETRY_TIMEOUT_MS).toBeGreaterThan(34_000);
  });

  it("keeps the checking flag through the sign-in check", async () => {
    clearVersionCache();
    const { host } = slowHost([TIMED_OUT, TIMED_OUT], { PATH: "/bin" });
    const r = await geminiCliReadiness(host);
    expect(r.checking).toBe(true);
    expect(r.message).not.toContain("not signed in");
  });

  it("still reports a CLI that answered with an error as failed", async () => {
    clearVersionCache();
    const { host } = slowHost([
      { exitCode: 1, stdout: "", stderr: "ReferenceError" },
    ]);
    const r = await geminiCliRunnable(host);
    expect(r.checking).toBeUndefined();
    expect(r.ready).toBe(false);
    expect(r.message).toContain("failed");
  });

  it("answers from the version a binary gave before, without a new run", async () => {
    clearVersionCache();
    const { host, timeouts } = slowHost([
      { exitCode: 0, stdout: "0.60.0\n", stderr: "" },
    ]);
    expect((await geminiCliRunnable(host)).ready).toBe(true);
    // Every later run would time out; the answered version stays.
    const again = await geminiCliRunnable(host);
    expect(again.ready).toBe(true);
    expect(again.version).toBe("0.60.0");
    expect(timeouts).toEqual([8000]);
  });

  it("does not remember a timeout: the next check asks again and can succeed", async () => {
    clearVersionCache();
    const { host, timeouts } = slowHost([
      TIMED_OUT,
      TIMED_OUT,
      { exitCode: 0, stdout: "0.60.0\n", stderr: "" },
    ]);
    const launch = ["/bin/gemini"];
    expect((await commandVersionCheck(launch, host)).state).toBe("timeout");
    expect(await commandVersionCheck(launch, host)).toEqual({
      state: "ok",
      version: "0.60.0",
    });
    expect(timeouts).toHaveLength(3);
  });

  it("still remembers a real failure for a short time", async () => {
    clearVersionCache();
    const { host, timeouts } = slowHost([
      { exitCode: 2, stdout: "", stderr: "boom" },
    ]);
    const launch = ["/bin/gemini"];
    expect((await commandVersionCheck(launch, host)).state).toBe("failed");
    expect(await commandVersion(launch, host)).toBeNull();
    expect(timeouts).toHaveLength(1);
    expect(FAILED_VERSION_TTL_MS).toBeGreaterThan(0);
  });

  it("shares one run between callers that ask at the same time", async () => {
    clearVersionCache();
    const { host, timeouts } = slowHost([TIMED_OUT, TIMED_OUT]);
    const launch = ["/bin/gemini"];
    const [a, b] = await Promise.all([
      commandVersionCheck(launch, host),
      commandVersionCheck(launch, host),
    ]);
    expect(a.state).toBe("timeout");
    expect(b.state).toBe("timeout");
    expect(timeouts).toHaveLength(2);
  });

  it("gives the status tracker the STATUS_CHECK_TIMEOUT code", () => {
    const err = new StatusCheckTimeoutError("slow");
    expect(err.code).toBe("STATUS_CHECK_TIMEOUT");
    expect(err).toBeInstanceOf(Error);
  });
});

describe("BOFF-36504: prerequisites while the CLI is still being checked", () => {
  it("lists nothing as missing and installs nothing", async () => {
    let installs = 0;
    const app = createPrereqsRoutes(
      () => {
        installs += 1;
        return { ok: true, message: "installed", manual: "" };
      },
      () => ({
        installed: true,
        ready: false,
        checking: true,
        message: "Gemini CLI did not answer in time.",
      }),
    );
    const status = await call(app, "/prereqs/status");
    expect(status.satisfied).toBe(false);
    expect(status.checking).toBe(true);
    expect(status.missing).toEqual([]);
    const install = await call(app, "/prereqs/install", true);
    expect(install.ok).toBe(false);
    expect(install.errors?.[0]?.message).toContain("Nothing was installed");
    expect(installs).toBe(0);
  });
});
