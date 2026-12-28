/**
 * BOFF-36491: a refused Gemini key shows the cause and the next step only,
 * never the CLI's stack trace with the agent's user name and install paths.
 *
 * BOFF-36512: gemini-cli reads piped stdin for only one second; on a busy
 * machine it misses the prompt and exits 42 with "No input provided via
 * stdin". The plugin starts such a run again (it ended before any model call
 * or tool run), names the busy machine instead of the API key when it keeps
 * happening, and hands the CLI exactly one key variable.
 *
 * The process tests run a fake `gemini` on PATH through the real plugin.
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

const {
  createPlugin,
  geminiFailureMessage,
  missedStdinPrompt,
  STDIN_ATTEMPTS,
  withGeminiKey,
} = await import("../index.js");
const { readableTail } = await import("../vendor-cli.js");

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
}

const dir = mkdtempSync(join(tmpdir(), "gemini-36512-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const counter = join(dir, "starts");
const stdinFile = join(dir, "stdin.txt");
const argsFile = join(dir, "args.txt");

/** What gemini-cli 0.74 prints when its one-second stdin window passed. */
const MISSED =
  "echo 'No input provided via stdin. Input can be provided by piping data into gemini or using the --prompt option.' >&2; exit 42";

/**
 * A fake CLI that misses the prompt on its first `misses` starts (it exits
 * before reading stdin, as gemini-cli does after its timer fired) and then
 * answers with what it read.
 */
function flakyStdin(misses: number): string {
  return [
    `n=$(cat '${counter}' 2>/dev/null || echo 0); n=$((n+1)); echo $n > '${counter}'`,
    `printf '%s\\n' "$@" > '${argsFile}'`,
    `if [ $n -le ${misses} ]; then ${MISSED}; fi`,
    `cat > '${stdinFile}'; printf 'answer to: '; cat '${stdinFile}'`,
  ].join("\n");
}

function starts(): number {
  return existsSync(counter) ? Number(readFileSync(counter, "utf8").trim()) : 0;
}

async function withFakeCli<T>(
  script: string,
  env: Record<string, string | undefined>,
  body: (p: TestProvider) => Promise<T>,
): Promise<T> {
  rmSync(counter, { force: true });
  rmSync(stdinFile, { force: true });
  const bin = join(dir, "gemini");
  writeFileSync(bin, `#!/bin/sh\n${script}\n`);
  chmodSync(bin, 0o755);
  const keys = ["PATH", "GEMINI_API_KEY", "GOOGLE_API_KEY"] as const;
  const saved = Object.fromEntries(keys.map((k) => [k, process.env[k]]));
  process.env.PATH = `${dir}:${saved.PATH}`;
  delete process.env.GEMINI_API_KEY;
  delete process.env.GOOGLE_API_KEY;
  for (const [k, v] of Object.entries(env)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  try {
    const provider = createPlugin({ name: "t", dataDir: dir }).providers!
      .ai! as unknown as TestProvider;
    provider.setMode("cli");
    return await body(provider);
  } finally {
    for (const k of keys) {
      if (saved[k] === undefined) delete process.env[k];
      else process.env[k] = saved[k];
    }
  }
}

async function session(p: TestProvider): Promise<string> {
  return (
    await p.createSession({
      name: "t",
      agentType: "gemini",
      workingDirectory: dir,
    })
  ).id;
}

describe("a prompt the CLI missed on stdin is sent again (BOFF-36512)", () => {
  it("sendPrompt answers after the CLI missed the prompt twice", async () => {
    await withFakeCli(flakyStdin(2), {}, async (p) => {
      const reply = await p.sendPrompt(await session(p), "secret-36512 hello");
      expect(reply.content).toBe("answer to: secret-36512 hello");
      expect(starts()).toBe(3);
      // Still never in the argument list (BOFF-36239).
      expect(readFileSync(argsFile, "utf8")).not.toContain("secret-36512");
      expect(readFileSync(argsFile, "utf8")).not.toContain("--prompt");
    });
  });

  it("streamPrompt answers after a missed start and streams only the answer", async () => {
    await withFakeCli(flakyStdin(1), {}, async (p) => {
      const chunks: Array<{ type: string; content: string }> = [];
      const reply = await p.streamPrompt(
        await session(p),
        "stream hello",
        undefined,
        (c) => chunks.push(c),
      );
      expect(reply.content).toBe("answer to: stream hello");
      expect(starts()).toBe(2);
      const text = chunks
        .filter((c) => c.type === "text")
        .map((c) => c.content)
        .join("");
      expect(text).toBe("answer to: stream hello");
      expect(chunks.at(-1)?.type).toBe("done");
    });
  });

  it("streamPrompt does not wait for a background child that keeps stderr open", async () => {
    const script =
      "cat >/dev/null; printf 'done'; (sleep 20 >/dev/null) & exit 0";
    await withFakeCli(script, {}, async (p) => {
      const started = Date.now();
      const reply = await p.streamPrompt(await session(p), "hi");
      expect(reply.content).toBe("done");
      expect(Date.now() - started).toBeLessThan(8_000);
    });
  }, 15_000);

  it(`gives up after ${STDIN_ATTEMPTS} starts and names the busy machine, not the key`, async () => {
    await withFakeCli(MISSED, { GEMINI_API_KEY: "k-36512" }, async (p) => {
      const error = await p
        .sendPrompt(await session(p), "hi")
        .then(() => null)
        .catch((e: unknown) => (e instanceof Error ? e.message : String(e)));
      expect(error).toContain("did not read the message");
      expect(error).toContain("too busy");
      expect(error).not.toContain("aistudio.google.com");
      expect(error).not.toContain("k-36512");
    });
  });

  it("does not start a CLI again that failed for another reason", async () => {
    const script = `n=$(cat '${counter}' 2>/dev/null || echo 0); echo $((n+1)) > '${counter}'; echo 'Error: quota exceeded' >&2; exit 1`;
    await withFakeCli(script, {}, async (p) => {
      await expect(p.sendPrompt(await session(p), "hi")).rejects.toThrow(
        "quota exceeded",
      );
      expect(starts()).toBe(1);
    });
  });
});

describe("one key variable and a narrow key hint (BOFF-36512)", () => {
  const seen = join(dir, "keys.txt");
  // Records which variables are set, never their values.
  const recordKeys = `echo "gemini=\${GEMINI_API_KEY:+set} google=\${GOOGLE_API_KEY:+set}" > '${seen}'; cat >/dev/null; echo ok`;

  it("hands the CLI only GEMINI_API_KEY, also when the key came from GOOGLE_API_KEY", async () => {
    await withFakeCli(recordKeys, { GOOGLE_API_KEY: "k-google" }, async (p) => {
      await p.sendPrompt(await session(p), "hi");
      expect(readFileSync(seen, "utf8").trim()).toBe("gemini=set google=");
    });
  });

  it("uses only GOOGLE_API_KEY for Vertex AI", () => {
    const env = withGeminiKey(
      { GOOGLE_GENAI_USE_VERTEXAI: "true", GEMINI_API_KEY: "old" },
      "k",
    );
    expect(env.GOOGLE_API_KEY).toBe("k");
    expect(env.GEMINI_API_KEY).toBeUndefined();
  });

  it("the terminal launch (`vibe ai run gemini`) also sets one key variable", async () => {
    const key = ["launch", "36512"].join("_");
    await withFakeCli("true", { GOOGLE_API_KEY: key }, async () => {
      const plugin = createPlugin({ name: "t", dataDir: dir }).providers!
        .ai! as unknown as {
        getCliLaunchSpec(): { env?: Record<string, string> } | null;
      };
      expect(Object.keys(plugin.getCliLaunchSpec()?.env ?? {})).toEqual([
        "GEMINI_API_KEY",
      ]);
    });
  });

  it("does not blame the key for the 'both keys are set' notice", async () => {
    const script = [
      "echo 'Both GOOGLE_API_KEY and GEMINI_API_KEY are set. Using GOOGLE_API_KEY.' >&2",
      "echo 'Error executing tool read_file: Path not in workspace: /srv/lanes/repo-1' >&2",
      "exit 1",
    ].join("; ");
    await withFakeCli(script, {}, async (p) => {
      const error = await p
        .sendPrompt(await session(p), "hi")
        .then(() => null)
        .catch((e: unknown) => (e instanceof Error ? e.message : String(e)));
      expect(error).toContain("Path not in workspace");
      expect(error).not.toContain("Next step:");
    });
  });

  it("still names the key for a real refusal", () => {
    const msg = geminiFailureMessage({
      exitCode: 41,
      stdout: "",
      stderr:
        "When using Gemini API, you must specify the GEMINI_API_KEY environment variable.",
      timedOut: false,
    });
    expect(msg).toContain("Next step: Give the agent GEMINI_API_KEY");
  });

  it("does not take a 403 inside a stack position for a refusal", () => {
    const msg = geminiFailureMessage({
      exitCode: 1,
      stdout: "",
      stderr:
        "TypeError: x is undefined\n    at run (file:///opt/g/bundle.js:403:12)",
      timedOut: false,
    });
    expect(msg).not.toContain("Next step:");
  });
});

/** A made-up wrong key (built at run time, so no scanner takes it for a secret). */
const WRONG_KEY = ["wrong", "key", "36491"].join("_");

/** The wrong-key output of gemini-cli 0.74.1 seen in production (shortened). */
const WRONG_KEY_OUTPUT = [
  "Error when talking to Gemini API Full report available at: /tmp/gemini-client-error-Turn.run-sendMessageStream-2026-12-28T12-31-07-512Z.json",
  '[API Error: {"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT","details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"API_KEY_INVALID"}]}}]',
  "An unexpected critical error occurred:[object Object]",
  "    at async GeminiChat.makeApiCallAndProcessStream (file:///home/agentuser/.bun/install/global/node_modules/@google/gemini-cli/bundle/chunk-5QW2JQ7A.js:353811:24)",
  "    at async GeminiChat.streamWithRetries (file:///home/agentuser/.bun/install/global/node_modules/@google/gemini-cli/bundle/chunk-5QW2JQ7A.js:353926:28)",
  "    at async Turn.run (file:///home/agentuser/.bun/install/global/node_modules/@google/gemini-cli/bundle/chunk-5QW2JQ7A.js:354310:9)",
  "  status: 400,",
  "}",
].join("\n");

describe("a refused Gemini key reads cleanly (BOFF-36491)", () => {
  it("shows the cause and the next step only, through the real CLI path", async () => {
    const out = join(dir, "wrong-key.txt");
    writeFileSync(out, WRONG_KEY_OUTPUT);
    await withFakeCli(
      `cat >/dev/null; cat '${out}' >&2; exit 1`,
      { GEMINI_API_KEY: WRONG_KEY },
      async (p) => {
        const error = await p
          .sendPrompt(await session(p), "hi")
          .then(() => null)
          .catch((e: unknown) => (e instanceof Error ? e.message : String(e)));
        expect(error).toBe(
          "Google refused the Gemini API key (API key not valid).\nNext step: Give the agent GEMINI_API_KEY (from https://aistudio.google.com/apikey), or run `gemini` once in a terminal and sign in with Google or enter a Gemini API key.",
        );
        expect(error).not.toContain("agentuser");
        expect(error).not.toContain(WRONG_KEY);
      },
    );
  });

  it("never shows the key, also when the CLI prints it", async () => {
    const key = ["k", "36491", "printed", "value"].join("-");
    // A Google-style key, built at run time so no scanner takes it for one.
    const googleLike = `AIza${"Q".repeat(35)}`;
    const script = [
      "cat >/dev/null",
      'echo "Error: request https://example.invalid/v1?key=$GEMINI_API_KEY failed" >&2',
      `echo 'config apiKey: ${googleLike}' >&2`,
      "exit 1",
    ].join("; ");
    await withFakeCli(script, { GEMINI_API_KEY: key }, async (p) => {
      const error = await p
        .sendPrompt(await session(p), "hi")
        .then(() => null)
        .catch((e: unknown) => (e instanceof Error ? e.message : String(e)));
      expect(error).toContain("?key=[key] failed");
      expect(error).not.toContain(key);
      expect(error).not.toContain(googleLike);
    });
  });

  it("keeps readable lines of other failures without stack frames or home folders", () => {
    const tail = readableTail(
      [
        "Error: config file broken at /home/alice/.gemini/settings.json",
        "    at load (file:///home/alice/.bun/x.js:1:2)",
        "    at node:internal/main:3:4",
        "}",
        "C:\\Users\\bob\\AppData\\gemini failed",
      ].join("\n"),
    );
    expect(tail).toBe(
      "Error: config file broken at ~/.gemini/settings.json\n~\\AppData\\gemini failed",
    );
  });

  it("missedStdinPrompt needs both the exit code and the message", () => {
    const text = "No input provided via stdin.";
    expect(missedStdinPrompt({ exitCode: 42, stdout: "", stderr: text })).toBe(
      true,
    );
    expect(missedStdinPrompt({ exitCode: 1, stdout: "", stderr: text })).toBe(
      false,
    );
    expect(missedStdinPrompt({ exitCode: 42, stdout: "", stderr: "x" })).toBe(
      false,
    );
  });
});
