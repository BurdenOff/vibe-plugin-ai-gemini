/**
 * BOFF-33913: the Gemini CLI provider runs headless (prompt on stdin since
 * BOFF-36239), checks the
 * Node.js version the CLI needs, and turns CLI failures into errors with a
 * next step instead of returning them as the model's answer.
 */
import { afterAll, describe, expect, it, mock } from "bun:test";
import {
  chmodSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { HostServices } from "@vibecontrols/plugin-sdk";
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
  createPlugin,
  createPrereqsRoutes,
  geminiCliArgs,
  geminiFailureMessage,
  geminiCliReadiness,
  geminiCliRunnable,
  geminiSignInSource,
  installGeminiCli,
} = await import("../index.js");

/** A fake host: `gemini` at /bin/gemini when present, node at `node`. */
function host(opts: {
  gemini?: string | null;
  node?: string | null;
  installOk?: boolean;
  calls?: string[][];
  platform?: NodeJS.Platform;
  nodeScript?: boolean;
  /** Environment; the default carries GEMINI_API_KEY (signed in). */
  env?: Record<string, string>;
  /** Files by path, for the sign-in checks. */
  files?: Record<string, string>;
}): VendorCliEnv {
  const script =
    "/home/u/.bun/install/global/node_modules/@google/gemini-cli/bundle/gemini.js";
  return {
    platform: opts.platform ?? "linux",
    realPath: (p: string) =>
      opts.nodeScript && p === "/bin/gemini" ? script : p,
    readHead: (p: string) =>
      opts.nodeScript && p === script ? "#!/usr/bin/env node\n" : null,
    env: opts.env ?? { PATH: "/bin", GEMINI_API_KEY: "test-key" },
    home: "/home/u",
    readText: (p: string) => opts.files?.[p] ?? null,
    exists: (p: string) =>
      opts.files?.[p] !== undefined ||
      (p === "/bin/gemini" && opts.gemini !== undefined) ||
      (p === "/bin/node" && Boolean(opts.node)),
    execPath: "/opt/agent/bun",
    run: (cmd: string[]): RunResult => {
      opts.calls?.push(cmd);
      if (cmd[0] === "/bin/node")
        return opts.node
          ? { exitCode: 0, stdout: opts.node, stderr: "" }
          : { exitCode: null, stdout: "", stderr: "ENOENT" };
      if (cmd[0] === "/bin/gemini" || cmd[1] === script)
        return opts.gemini
          ? { exitCode: 0, stdout: opts.gemini, stderr: "" }
          : {
              exitCode: 1,
              stdout: "",
              stderr: "ReferenceError: File is not defined",
            };
      return opts.installOk === false
        ? { exitCode: 1, stdout: "", stderr: "npm ERR! network" }
        : { exitCode: 0, stdout: "", stderr: "" };
    },
  };
}

describe("geminiCliArgs", () => {
  it("runs one headless prompt without the prompt in the arguments", () => {
    expect(geminiCliArgs("gemini-2.5-pro", "plan", true)).toEqual([
      "--skip-trust",
      "--model",
      "gemini-2.5-pro",
      "--approval-mode",
      "plan",
    ]);
    expect(geminiCliArgs("default", undefined, true)).not.toContain("--model");
  });

  it("trusts only a folder the user chose", () => {
    expect(geminiCliArgs("default", "acceptEdits", true)).toContain(
      "--skip-trust",
    );
    expect(geminiCliArgs("default", "acceptEdits", false)).not.toContain(
      "--skip-trust",
    );
  });

  it("has no prompt flag at all: the prompt goes on stdin (BOFF-36239)", () => {
    const args = geminiCliArgs("gemini-2.5-flash", "acceptEdits", true);
    expect(args.some((a) => a === "-p" || a.startsWith("--prompt"))).toBe(
      false,
    );
  });
});

describe("geminiFailureMessage", () => {
  const failed = (stderr: string) => ({
    exitCode: 1,
    stdout: "",
    stderr,
    timedOut: false,
  });

  it("names a refused API key before the stack trace, with the next step", () => {
    const msg = geminiFailureMessage(
      failed(
        '_ApiError: {"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}\n    at a (x.js:1)\n    at b (x.js:2)\n    at c (x.js:3)\n    at d (x.js:4)\n    at e (x.js:5)\n    at f (x.js:6)',
      ),
    );
    expect(msg.split("\n")[0]).toBe(
      "Google refused the Gemini API key (API key not valid).",
    );
    // Only the cause and the next step: no stack frames (BOFF-36491).
    expect(msg).not.toContain("x.js");
    expect(msg).toContain("Next step:");
    expect(msg).toContain("GEMINI_API_KEY");
  });

  it("leaves other failures as they were", () => {
    const msg = geminiFailureMessage(
      failed("Not enough arguments following: p"),
    );
    expect(msg.startsWith("Google Gemini exited with code 1.")).toBe(true);
  });
});

describe("geminiCliReadiness", () => {
  it("is ready when the CLI answers --version", async () => {
    expect(
      await geminiCliReadiness(host({ gemini: "0.74.1", node: "v22.1.0" })),
    ).toMatchObject({
      installed: true,
      ready: true,
      version: "0.74.1",
    });
  });

  it("names Node.js 20 when the CLI cannot run on an old Node", async () => {
    const r = await geminiCliReadiness(
      host({ gemini: null, node: "v18.19.0" }),
    );
    expect(r).toMatchObject({ installed: true, ready: false });
    expect(r.message).toContain("Node.js 18");
    expect(r.nextStep).toContain("Node.js 20");
  });

  it("points to vibe ai install when missing", async () => {
    const r = await geminiCliReadiness(host({ node: "v22.0.0" }));
    expect(r.installed).toBe(false);
    expect(r.nextStep).toContain("vibe ai install gemini");
    expect(
      (await geminiCliReadiness(host({ node: "v18.0.0", platform: "win32" })))
        .nextStep,
    ).toContain("Node.js 20");
    expect(
      (await geminiCliReadiness(host({ node: "v18.0.0" }))).nextStep,
    ).toContain("vibe ai install gemini");
  });

  it("runs the CLI on the agent's Bun where Node.js is missing or old", async () => {
    for (const node of [null, "v18.19.1"]) {
      const calls: string[][] = [];
      const r = await geminiCliReadiness(
        host({ gemini: "0.74.1", node, nodeScript: true, calls }),
      );
      expect(r).toMatchObject({ installed: true, ready: true });
      expect(r.message).toBe(
        "Google Gemini CLI 0.74.1 (runs on the agent's Bun: Node.js 20 or newer was not found)",
      );
      expect(calls.some((c) => c[0] === "/opt/agent/bun")).toBe(true);
    }
    const onNode = await geminiCliReadiness(
      host({ gemini: "0.74.1", node: "v22.1.0", nodeScript: true }),
    );
    expect(onNode.message).toBe("Google Gemini CLI 0.74.1");
    const broken = await geminiCliReadiness(
      host({ gemini: null, nodeScript: true }),
    );
    expect(broken.message).toContain("also on the agent's Bun");
  });
});

describe("gemini sign-in readiness", () => {
  const signedOut = (extra: Parameters<typeof host>[0] = {}) =>
    host({
      gemini: "0.74.1",
      node: "v22.1.0",
      env: { PATH: "/bin" },
      ...extra,
    });

  it("is not ready without any sign-in, and says how to sign in", async () => {
    const r = await geminiCliReadiness(signedOut());
    expect(r).toMatchObject({
      installed: true,
      ready: false,
      version: "0.74.1",
    });
    expect(r.message).toBe(
      "Google Gemini CLI 0.74.1 is installed but not signed in.",
    );
    expect(r.nextStep).toContain("GEMINI_API_KEY");
  });

  it("counts a key from the agent config as a sign-in", async () => {
    expect(
      await geminiCliReadiness(signedOut(), { signedIn: true }),
    ).toMatchObject({ ready: true });
  });

  it("finds the sign-ins the Gemini CLI itself uses", () => {
    const at = (extra: Parameters<typeof host>[0]) =>
      geminiSignInSource(signedOut(extra));
    expect(at({})).toBeNull();
    expect(at({ env: { GOOGLE_API_KEY: "k" } })).toBe("GOOGLE_API_KEY");
    expect(at({ env: { GOOGLE_GENAI_USE_VERTEXAI: "true" } })).toBe(
      "GOOGLE_GENAI_USE_VERTEXAI",
    );
    expect(at({ env: { GOOGLE_GENAI_USE_GCA: "false" } })).toBeNull();
    expect(at({ files: { "/home/u/.gemini/oauth_creds.json": "{}" } })).toBe(
      "/home/u/.gemini/oauth_creds.json",
    );
    expect(
      at({
        files: { "/home/u/.gemini/.env": "# c\nexport GEMINI_API_KEY=abc\n" },
      }),
    ).toBe("/home/u/.gemini/.env");
    expect(at({ files: { "/home/u/.env": "GEMINI_API_KEY=\n" } })).toBeNull();
    expect(
      at({
        env: { GEMINI_CLI_HOME: "/data/g" },
        files: { "/data/g/.gemini/oauth_creds.json": "{}" },
      }),
    ).toBe("/data/g/.gemini/oauth_creds.json");
    expect(
      at({
        files: {
          "/home/u/.gemini/settings.json":
            '{"security":{"auth":{"selectedType":"compute-default-credentials"}}}',
        },
      }),
    ).toBe("/home/u/.gemini/settings.json");
    // A Google sign-in chosen but never finished, or a broken file, is no sign-in.
    expect(
      at({
        files: {
          "/home/u/.gemini/settings.json":
            '{"security":{"auth":{"selectedType":"oauth-personal"}}}',
        },
      }),
    ).toBeNull();
    expect(
      at({ files: { "/home/u/.gemini/settings.json": "{not json" } }),
    ).toBeNull();
    expect(
      at({
        files: {
          "/home/u/.gemini/settings.json": '{"selectedAuthType":"cloud-shell"}',
        },
      }),
    ).toBe("/home/u/.gemini/settings.json");
  });

  it("counts an API key entered in the CLI's own dialog", async () => {
    const at = (extra: Parameters<typeof host>[0]) =>
      geminiSignInSource(signedOut(extra));
    const apiKeySettings =
      '{"security":{"auth":{"selectedType":"gemini-api-key"}}}';
    // Saved to the system keychain: only the auth type in settings shows it.
    expect(
      at({ files: { "/home/u/.gemini/settings.json": apiKeySettings } }),
    ).toBe("/home/u/.gemini/settings.json");
    // Saved to the encrypted fallback file when there is no keychain.
    expect(
      at({ files: { "/home/u/.gemini/gemini-credentials.json": "x" } }),
    ).toBe("/home/u/.gemini/gemini-credentials.json");
    expect(
      at({
        env: { GEMINI_CLI_HOME: "/data/g" },
        files: { "/data/g/.gemini/gemini-credentials.json": "x" },
      }),
    ).toBe("/data/g/.gemini/gemini-credentials.json");
    // The readiness check then reports the CLI as ready.
    expect(
      await geminiCliReadiness(
        signedOut({
          files: { "/home/u/.gemini/settings.json": apiKeySettings },
        }),
      ),
    ).toMatchObject({ ready: true, version: "0.74.1" });
  });

  it("counts a Google sign-in kept in the keychain", () => {
    const files = {
      "/home/u/.gemini/settings.json":
        '{"security":{"auth":{"selectedType":"oauth-personal"}}}',
    };
    expect(
      geminiSignInSource(
        signedOut({
          env: { GEMINI_FORCE_ENCRYPTED_FILE_STORAGE: "true" },
          files,
        }),
      ),
    ).toBe("/home/u/.gemini/settings.json");
    expect(geminiSignInSource(signedOut({ files }))).toBeNull();
  });

  it("counts the gateway sign-in and compute credentials", async () => {
    const at = (extra: Parameters<typeof host>[0]) =>
      geminiSignInSource(signedOut(extra));
    expect(
      at({ env: { GOOGLE_GEMINI_BASE_URL: "https://llm.example.com" } }),
    ).toBe("GOOGLE_GEMINI_BASE_URL");
    expect(at({ env: { GOOGLE_GEMINI_BASE_URL: "  " } })).toBeNull();
    expect(
      at({
        files: {
          "/home/u/.gemini/.env":
            "GOOGLE_GEMINI_BASE_URL=https://llm.example.com\n",
        },
      }),
    ).toBe("/home/u/.gemini/.env");
    expect(at({ env: { GEMINI_CLI_USE_COMPUTE_ADC: "true" } })).toBe(
      "GEMINI_CLI_USE_COMPUTE_ADC",
    );
    // The CLI switches these flags on only for the exact value "true".
    expect(at({ env: { GOOGLE_GENAI_USE_VERTEXAI: "1" } })).toBeNull();
    expect(
      await geminiCliReadiness(
        signedOut({
          env: {
            PATH: "/bin",
            GOOGLE_GEMINI_BASE_URL: "https://llm.example.com",
          },
        }),
      ),
    ).toMatchObject({ ready: true });
  });
});

describe("installGeminiCli", () => {
  it("refuses on Node 18 with the cause where Node.js would run it", async () => {
    const calls: string[][] = [];
    const r = await installGeminiCli(
      host({ node: "v18.19.0", calls, platform: "win32" }),
    );
    expect(r.ok).toBe(false);
    expect(r.message).toContain("File is not defined");
    expect(calls.some((c) => c.includes("@google/gemini-cli"))).toBe(false);
  });

  it("installs on Node 18 on Linux, where it runs on the agent's Bun", async () => {
    const calls: string[][] = [];
    expect((await installGeminiCli(host({ node: "v18.19.0", calls }))).ok).toBe(
      true,
    );
    expect(calls.some((c) => c.includes("@google/gemini-cli"))).toBe(true);
  });

  it("installs the npm package on a current Node", async () => {
    const calls: string[][] = [];
    expect((await installGeminiCli(host({ node: "v22.0.0", calls }))).ok).toBe(
      true,
    );
    expect(calls.some((c) => c.includes("@google/gemini-cli"))).toBe(true);
  });
});

interface PrereqBody {
  ok: boolean;
  satisfied: boolean;
  missing: { description: string }[];
  errors: { message: string }[];
}

async function call(
  app: { handle(r: Request): Response | Promise<Response> },
  path: string,
  post = false,
): Promise<PrereqBody> {
  const res = await app.handle(
    new Request(
      `http://localhost${path}`,
      post ? { method: "POST" } : undefined,
    ),
  );
  return (await res.json()) as PrereqBody;
}

describe("prereq routes", () => {
  it("reports status and checks the CLI after install", async () => {
    const missing = {
      installed: false,
      ready: false,
      message: "gone",
      nextStep: "do x",
    };
    let after = missing;
    const app = createPrereqsRoutes(
      () => ({
        ok: true,
        message: "npm install -g @google/gemini-cli",
        manual: "",
      }),
      () => after,
    );
    const status = await call(app, "/prereqs/status");
    expect(status.satisfied).toBe(false);
    expect(status.missing[0]?.description).toContain("do x");
    const stillBroken = await call(app, "/prereqs/install", true);
    expect(stillBroken.ok).toBe(false);
    expect(stillBroken.errors[0]?.message).toContain("gone");
    after = { installed: true, ready: true, message: "ok", nextStep: "" };
    const ok = await call(app, "/prereqs/install", true);
    expect(ok.ok).toBe(true);
  });

  it("treats an installed CLI that is not signed in as satisfied and does not reinstall it", async () => {
    const calls: string[][] = [];
    const signedOut = host({
      gemini: "0.74.1",
      node: "v22.11.0",
      env: { PATH: "/bin" },
      calls,
    });
    // The picker and health check still say "not signed in" ...
    const readiness = await geminiCliReadiness(signedOut);
    expect(readiness.ready).toBe(false);
    expect(readiness.message).toContain("not signed in");
    // ... but signing in is not an install prerequisite.
    const runnable = await geminiCliRunnable(signedOut);
    expect(runnable.ready).toBe(true);
    expect(runnable.version).toBe("0.74.1");

    let installs = 0;
    const app = createPrereqsRoutes(
      () => {
        installs += 1;
        return installGeminiCli(signedOut);
      },
      () => geminiCliRunnable(signedOut),
    );
    const status = await call(app, "/prereqs/status");
    expect(status.satisfied).toBe(true);
    expect(status.missing).toEqual([]);
    const r = await call(app, "/prereqs/install", true);
    expect(r.ok).toBe(true);
    expect(installs).toBe(0);
    expect(calls.some((c) => c.includes("add") || c.includes("install"))).toBe(
      false,
    );
  });

  it("still reports a CLI that is missing as an npm prerequisite", async () => {
    const missingHost = host({ gemini: undefined, node: "v22.11.0" });
    const r = await geminiCliRunnable(missingHost);
    expect(r.installed).toBe(false);
    expect(r.ready).toBe(false);
    const app = createPrereqsRoutes(
      () => ({ ok: false, message: "npm failed", manual: "" }),
      () => geminiCliRunnable(missingHost),
    );
    const status = await call(app, "/prereqs/status");
    expect(status.satisfied).toBe(false);
  });

  it("returns install failures with a manual step", async () => {
    const app = createPrereqsRoutes(
      () => ({ ok: false, message: "npm failed", manual: "" }),
      () => ({ installed: false, ready: false, message: "gone" }),
    );
    const r = await call(app, "/prereqs/install", true);
    expect(r.ok).toBe(false);
    expect(JSON.stringify(r.errors)).toContain("npm failed");
  });
});

describe("CLI failures", () => {
  const dir = mkdtempSync(join(tmpdir(), "gemini-33913-"));
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  async function send(
    script: string,
    prompt = "hi",
  ): Promise<{ content: string }> {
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
        .ai! as unknown as {
        setMode(m: "cli"): void;
        createSession(c: Record<string, unknown>): Promise<{ id: string }>;
        sendPrompt(id: string, p: string): Promise<{ content: string }>;
      };
      provider.setMode("cli");
      const s = await provider.createSession({
        name: "t",
        agentType: "gemini",
        workingDirectory: dir,
      });
      return await provider.sendPrompt(s.id, prompt);
    } finally {
      process.env.PATH = savedPath;
      if (savedKeys[0] !== undefined) process.env.GEMINI_API_KEY = savedKeys[0];
      if (savedKeys[1] !== undefined) process.env.GOOGLE_API_KEY = savedKeys[1];
    }
  }

  it("returns the answer of a headless run", async () => {
    const r = await send('[ "$1" = "--skip-trust" ] && echo answer');
    expect(r.content).toBe("answer");
  });

  it("passes the prompt on stdin, never in the argument list (BOFF-36239)", async () => {
    const argsFile = join(dir, "args.txt");
    const stdinFile = join(dir, "stdin.txt");
    const r = await send(
      `printf '%s\\n' "$@" > '${argsFile}'; cat > '${stdinFile}'; echo answer`,
      "--- Context ---\nsecret-prompt-36239",
    );
    expect(r.content).toBe("answer");
    const args = readFileSync(argsFile, "utf8");
    expect(args).not.toContain("secret-prompt-36239");
    expect(args).not.toContain("--prompt");
    expect(readFileSync(stdinFile, "utf8")).toContain(
      "--- Context ---\nsecret-prompt-36239",
    );
  });

  it("raises the Node.js crash with the fix", async () => {
    await expect(
      send("echo 'ReferenceError: File is not defined' >&2; exit 1"),
    ).rejects.toThrow("Node.js 20");
  });

  it("raises a missing sign-in as an error", async () => {
    await expect(
      send(
        "echo 'Please set an Auth method in settings.json or GEMINI_API_KEY'; exit 41",
      ),
    ).rejects.toThrow("GEMINI_API_KEY");
  });
});

describe("CLI-mode health check", () => {
  const dir = mkdtempSync(join(tmpdir(), "gemini-33913-health-"));
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  type HealthProvider = {
    setMode(m: "cli"): void;
    setHostServices(hs: HostServices): void;
    healthCheck(): Promise<{ ok: boolean; message?: string }>;
  };

  /**
   * Runs healthCheck in CLI mode against a `gemini` on PATH that answers
   * `--version`, with no key in the environment and an empty HOME (so no
   * sign-in of the CLI's own), and `configKey` as the key saved in the agent
   * config bag.
   */
  async function health(
    configKey: string | undefined,
  ): Promise<{ ok: boolean; message?: string }> {
    const bin = join(dir, "gemini");
    writeFileSync(bin, "#!/bin/sh\necho 0.74.1\n");
    chmodSync(bin, 0o755);
    const saved = {
      PATH: process.env.PATH,
      HOME: process.env.HOME,
      GEMINI_API_KEY: process.env.GEMINI_API_KEY,
      GOOGLE_API_KEY: process.env.GOOGLE_API_KEY,
    };
    process.env.PATH = `${dir}:${saved.PATH}`;
    process.env.HOME = dir;
    delete process.env.GEMINI_API_KEY;
    delete process.env.GOOGLE_API_KEY;
    try {
      const provider = createPlugin({ name: "t", dataDir: dir }).providers!
        .ai! as unknown as HealthProvider;
      // The plugin shares one provider instance: start each run cold.
      const internal = provider as unknown as Record<string, unknown>;
      internal["cachedApiKey"] = undefined;
      internal["adapter"] = null;
      internal["currentMode"] = null;
      provider.setHostServices({
        logger: {
          debug: () => {},
          info: () => {},
          warn: () => {},
          error: () => {},
        },
        getConfig: (key: string) =>
          Promise.resolve(key === "GEMINI_API_KEY" ? configKey : undefined),
      });
      provider.setMode("cli");
      return await provider.healthCheck();
    } finally {
      for (const [k, v] of Object.entries(saved)) {
        if (v === undefined) delete process.env[k];
        else process.env[k] = v;
      }
    }
  }

  it("counts a key saved in the agent config, which the CLI is given", async () => {
    const r = await health("cfg-gemini-key");
    expect(r.ok).toBe(true);
    expect(r.message ?? "").not.toContain("not signed in");
  });

  it("reports not signed in when there is no key and no CLI sign-in", async () => {
    const r = await health(undefined);
    expect(r.ok).toBe(false);
    expect(r.message).toContain("not signed in");
  });
});
