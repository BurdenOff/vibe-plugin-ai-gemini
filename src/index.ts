/**
 * vibe-plugin-gemini
 *
 * Google Gemini AI agent provider for VibeControls Agent.
 * Dual-mode: SDK (@google/genai) or CLI (`gemini` binary).
 * Auto-detects mode based on available resources.
 */

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Elysia } from "elysia";
import {
  cliFailureMessage,
  bunBinary,
  cliLaunch,
  commandVersionCheck,
  hostEnv,
  installNpmCli,
  KILL_GRACE_MS,
  nodeMajor,
  prereqInstallResult,
  resolveCli,
  runCliPrompt,
  shortVersion,
  type CliErrorHint,
  type CliPromptResult,
  type InstallOutcome,
  type VendorCliEnv,
  withoutSecrets,
} from "./vendor-cli.js";
import type {
  HostServices,
  VibePlugin,
  ProfileContext,
} from "@vibecontrols/plugin-sdk";
import {
  BoundLogger,
  ProviderRegistry,
  TelemetryEmitter,
  createLifecycleHooks,
} from "@vibecontrols/plugin-sdk";

// ── AI Provider Contract Types ──────────────────────────────────────────
// (provider-specific contract — kept inline; not part of the SDK surface)

type ProviderMode = "sdk" | "cli";

interface AIModelInfo {
  id: string;
  name: string;
  provider: string;
  contextWindow: number;
  maxOutputTokens: number;
  supportsVision: boolean;
  supportsStreaming: boolean;
  inputPricePerMToken: number;
  outputPricePerMToken: number;
}

interface AIProviderCapabilities {
  streaming: boolean;
  vision: boolean;
  fileAttachments: boolean;
  toolUse: boolean;
  mcpSupport: boolean;
  voiceMode: boolean;
  cancelSupport: boolean;
  modelListing: boolean;
  supportedPermissionModes?: PermissionMode[];
}

interface AIFileAttachment {
  filename: string;
  mimeType: string;
  content: Buffer | string;
  size: number;
}

type AISessionStatus =
  "active" | "idle" | "processing" | "error" | "terminated";
type AILogType =
  "input" | "output" | "thinking" | "event" | "error" | "metadata";

export type PermissionMode = "plan" | "acceptEdits" | "fullAuto";

export const CLI_SUPPORTED_PERMISSION_MODES: readonly PermissionMode[] = [
  "plan",
  "acceptEdits",
  "fullAuto",
];

interface AISessionConfig {
  name: string;
  agentType: string;
  model?: string;
  maxTokens?: number;
  temperature?: number;
  systemPrompt?: string;
  workingDirectory?: string;
  /** Autonomy level for CLI mode; ignored by the SDK adapter. */
  permissionMode?: PermissionMode;
  providerConfig?: Record<string, unknown>;
}

interface AISession {
  id: string;
  name: string;
  status: AISessionStatus;
  agentType: string;
  provider: string;
  config: AISessionConfig;
  stats: AIUsageStats;
  createdAt: string;
  updatedAt: string;
}

interface AIContext {
  id: string;
  type: string;
  content: string;
  metadata?: Record<string, unknown>;
}

interface AIResponse {
  content: string;
  model: string;
  inputTokens: number;
  outputTokens: number;
  thinkingSteps?: string[];
  durationMs: number;
  metadata?: Record<string, unknown>;
}

interface AIStreamChunk {
  type: "text" | "thinking" | "error" | "done";
  content: string;
  tokensUsed?: number;
}

interface AILog {
  id: string;
  sessionId: string;
  type: AILogType;
  content: string;
  tokenCount?: number;
  model?: string;
  durationMs?: number;
  agentMetadata?: Record<string, unknown>;
  createdAt: string;
}

interface AILogFilter {
  types?: AILogType[];
  startDate?: string;
  endDate?: string;
  search?: string;
  limit?: number;
  offset?: number;
}

interface AIUsageStats {
  inputTokens: number;
  outputTokens: number;
  requestCount: number;
  estimatedCostUsd: number;
  modelBreakdown?: Record<
    string,
    { inputTokens: number; outputTokens: number; requestCount: number }
  >;
}

interface AIAgentProvider {
  readonly name: string;
  createSession(config: AISessionConfig): Promise<AISession>;
  sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse>;
  streamPrompt?(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
    onChunk?: (chunk: AIStreamChunk) => void,
  ): Promise<AIResponse>;
  getSessionLogs(sessionId: string, filter?: AILogFilter): Promise<AILog[]>;
  getUsageStats(sessionId: string): Promise<AIUsageStats>;
  configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void>;
  destroySession(sessionId: string): Promise<void>;
  listSessions(): Promise<AISession[]>;
  getSessionStatus(sessionId: string): Promise<AISessionStatus>;
  healthCheck(): Promise<{ ok: boolean; message?: string }>;
  listModels?(): Promise<AIModelInfo[]>;
  cancelRequest?(sessionId: string): Promise<void>;
  getCapabilities?(): AIProviderCapabilities;
  attachFiles?(sessionId: string, files: AIFileAttachment[]): Promise<void>;
  getMode?(): ProviderMode;
  setMode?(mode: ProviderMode): void;
  getSupportedPermissionModes?(mode?: ProviderMode): PermissionMode[];
  getCliLaunchSpec(): {
    binary: string;
    baseArgs?: string[];
    env?: Record<string, string>;
  } | null;
  sdkOneShot(opts: {
    prompt: string;
    model?: string;
    maxTokens?: number;
    extras?: Record<string, unknown>;
  }): Promise<{ text: string; usage?: unknown }>;
}

interface LogIngester {
  append(input: {
    sessionId: string;
    type: AILogType;
    content: string;
    tokenCount?: number;
    model?: string;
    durationMs?: number;
    agentMetadata?: Record<string, unknown>;
  }): unknown;
}

// ── Adapter Interface ───────────────────────────────────────────────────

interface ProviderAdapter {
  /**
   * `signal` is the session's request: aborting it (Stop in the app, a
   * deleted session) ends the request or the CLI process.
   */
  sendPrompt(
    prompt: string,
    model: string,
    config: AISessionConfig,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    inputTokens: number;
    outputTokens: number;
    metadata?: Record<string, unknown>;
  }>;
  streamPrompt(
    prompt: string,
    model: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    inputTokens: number;
    outputTokens: number;
    metadata?: Record<string, unknown>;
  }>;
  healthCheck(): Promise<{ ok: boolean; message?: string }>;
  listModels?(): Promise<AIModelInfo[]>;
  cancel?(abortController: AbortController): void;
}

// ── Constants ───────────────────────────────────────────────────────────

const PROVIDER_NAME = "gemini";
const CLI_COMMAND = "gemini";
/**
 * Resolve CLI binary path with platform-correct extension.
 * On Windows, Bun.spawn calls CreateProcess directly (no PATHEXT), so a bare
 * name won't find `name.exe`/`name.cmd`. Bun.which searches PATH like the shell.
 */
function platformExeName(base: string): string {
  return process.platform === "win32" ? `${base}.exe` : base;
}

/**
 * The Gemini CLI needs Node.js 20+; on Node 18 it crashes with "File is not
 * defined". Where Node.js is missing or older, its script runs on the
 * agent's Bun instead (Linux and macOS; Bun's shim does it on Windows when
 * Node.js is missing).
 */
const MIN_NODE: [number, number] = [20, 0];
const MIN_NODE_MAJOR = MIN_NODE[0];

/**
 * Resolved on every use, not once at load: a CLI installed by
 * `/prereqs/install` (often into `~/.bun/bin`, which may not be on the
 * agent's PATH) is found without a restart (BOFF-33913).
 */
async function cliCommand(): Promise<string[]> {
  const launch = await cliLaunch(CLI_COMMAND, hostEnv(), { minNode: MIN_NODE });
  return launch?.argv ?? [platformExeName(CLI_COMMAND)];
}

/**
 * True when an old Node.js would run the CLI: on Windows (Bun's shim prefers
 * Node.js when there is one) or where the agent's Bun cannot be found.
 */
function oldNodeBlocks(node: number | null, host: VendorCliEnv): boolean {
  if (node === null || node >= MIN_NODE_MAJOR) return false;
  return host.platform === "win32" || bunBinary(host) === null;
}

const DISPLAY_NAME = "Google Gemini";
const DEFAULT_MODEL = "gemini-helium";
const API_PREFIX = `/api/ai-${PROVIDER_NAME}`;
const SUPPORTED_MODES: ProviderMode[] = ["sdk", "cli"];
const CLI_NPM_PACKAGE = "@google/gemini-cli";
const CLI_TIMEOUT_MS = 300_000;
const INSTALL_HINT =
  "npm install -g @google/gemini-cli   (needs Node.js 20 or newer; or: bun add -g @google/gemini-cli)";
const NODE_STEP =
  "The Gemini CLI needs Node.js 20 or newer: install it from https://nodejs.org (or with nvm), then run `vibe ai install gemini` again.";

const SIGN_IN_STEP =
  "Give the agent GEMINI_API_KEY (from https://aistudio.google.com/apikey), or run `gemini` once in a terminal and sign in with Google or enter a Gemini API key.";

/** Known CLI failure causes and what to do (BOFF-33913). */
/** What to do when the CLI refuses a folder nobody trusted. */
export const UNTRUSTED_FOLDER_STEP =
  "Gemini only runs in a folder it trusts. Choose a working folder for this session, and VibeControls trusts that folder for you.";

/** Longest wait for the rest of stderr after a streamed CLI run exited. */
const STDERR_DRAIN_MS = 1_000;

/** The error of a request that was stopped (Stop in the app, a deleted session). */
const REQUEST_CANCELLED = "Request cancelled";

/**
 * What gemini-cli prints when it read no prompt. It waits only one second
 * for piped stdin (`readStdin`, `pipedInputShouldBeAvailableInMs`); a timer
 * started when it begins to read ends the read with empty input. libuv runs
 * due timers before it polls for input, so when the CLI's own start-up holds
 * the event loop for a second on a busy machine, the prompt the plugin wrote
 * is ignored although it already waits in the pipe (BOFF-36512). The CLI
 * then exits with code 42 (FATAL_INPUT_ERROR) before it contacts Google or
 * runs any tool.
 */
const STDIN_MISSED = /No input provided via stdin/i;
const FATAL_INPUT_ERROR = 42;

/**
 * How often one turn starts the CLI when it missed the prompt on stdin. A
 * start that missed it ended before any model call or tool run, so a new
 * start repeats nothing. (Only a SessionStart hook the user configured for
 * the Gemini CLI runs again.)
 */
export const STDIN_ATTEMPTS = 3;

/** True when a run ended because the CLI did not read its prompt in time. */
export function missedStdinPrompt(result: {
  exitCode: number | null;
  stdout: string;
  stderr: string;
}): boolean {
  return (
    result.exitCode === FATAL_INPUT_ERROR &&
    STDIN_MISSED.test(`${result.stderr}\n${result.stdout}`)
  );
}

const BUSY_HOST_STEP = `The agent's machine was too busy for the Gemini CLI to read the message in time (${STDIN_ATTEMPTS} tries). Send the message again; if this keeps happening, reduce the load on that machine.`;

/**
 * Output of a refused or missing sign-in. Only real key and sign-in errors
 * count: the CLI's notice "Both GOOGLE_API_KEY and GEMINI_API_KEY are set"
 * names the variable on every run and is no key error (BOFF-36512). A bare
 * 401 or 403 counts only as a word of its own, not inside a path or a
 * `file.js:403:12` position of a stack frame.
 */
const KEY_ERROR =
  /API key not valid|API_KEY_INVALID|API key expired|API_KEY_EXPIRED|PERMISSION_DENIED|UNAUTHENTICATED|must specify the GEMINI_API_KEY|auth(entication)? method|login with google|not authenticated|(?<![\w.:/-])40[13](?![\w.:/-])/i;

const CLI_ERROR_HINTS: CliErrorHint[] = [
  { match: STDIN_MISSED, nextStep: BUSY_HOST_STEP },
  {
    match: /FatalUntrustedWorkspaceError|untrusted (workspace|folder)/i,
    nextStep: UNTRUSTED_FOLDER_STEP,
  },
  {
    match:
      /File is not defined|Unsupported engine|requires node|SyntaxError: Unexpected token|env: '?node'?: No such file|node: not found/i,
    nextStep: NODE_STEP,
  },
  { match: KEY_ERROR, nextStep: SIGN_IN_STEP },
  {
    match: /could not be started|not found in \$PATH|ENOENT/i,
    nextStep:
      "Install it with `vibe ai install gemini` (or Plugins > Gemini > Prerequisites).",
  },
];

/**
 * The error text for a failed Gemini CLI run. A refused API key comes deep
 * inside a Node.js stack trace whose frames carry the agent's local user
 * name and install paths, so for a refused key the message is only the
 * cause and the next step (BOFF-33913, BOFF-36491). Other failures keep the
 * CLI's last lines, without stack frames and with the home folder shortened
 * to `~` (see `cliFailureMessage`).
 */
export function geminiFailureMessage(
  result: {
    exitCode: number | null;
    stdout: string;
    stderr: string;
    timedOut: boolean;
  },
  timeoutMs?: number,
  secrets: Array<string | undefined> = [],
): string {
  return withoutSecrets(failureText(result, timeoutMs), secrets);
}

function failureText(
  result: {
    exitCode: number | null;
    stdout: string;
    stderr: string;
    timedOut: boolean;
  },
  timeoutMs?: number,
): string {
  if (!result.timedOut) {
    const output = `${result.stderr}\n${result.stdout}`;
    const keyStep = `Next step: ${SIGN_IN_STEP}`;
    if (/API key not valid|API_KEY_INVALID/i.test(output)) {
      return `Google refused the Gemini API key (API key not valid).\n${keyStep}`;
    }
    if (/PERMISSION_DENIED|API key expired|API_KEY_EXPIRED/i.test(output)) {
      return `Google refused the Gemini API key (expired or not allowed for the Gemini API).\n${keyStep}`;
    }
    if (missedStdinPrompt(result)) {
      return `${DISPLAY_NAME} did not read the message.\nNext step: ${BUSY_HOST_STEP}`;
    }
  }
  return cliFailureMessage(DISPLAY_NAME, result, CLI_ERROR_HINTS, timeoutMs);
}

/**
 * Fallback model list, used when the Gemini API cannot be asked (CLI sign-in
 * with Google and no API key, or the request fails). Model codes, limits and
 * prices are taken from Google's model and pricing pages
 * (https://aistudio.google.com/docs/models, /docs/pricing), checked
 * 2026-12-27. Gemini 2.5 Flash and 2.5 Pro are deprecated there (requests are
 * routed to newer models) and Gemini 2.0 Flash is shut down, so they are gone.
 * Image, speech and live models are left out: a chat session cannot use them.
 */
const KNOWN_MODELS: AIModelInfo[] = [
  {
    id: "gemini-helium",
    name: "Gemini Helium",
    provider: PROVIDER_NAME,
    contextWindow: 1_048_576,
    maxOutputTokens: 65_536,
    supportsVision: true,
    supportsStreaming: true,
    inputPricePerMToken: 1.5,
    outputPricePerMToken: 7.5,
  },
  {
    id: "gemini-4-carbon",
    name: "Gemini Carbon",
    provider: PROVIDER_NAME,
    contextWindow: 1_048_576,
    maxOutputTokens: 65_536,
    supportsVision: true,
    supportsStreaming: true,
    inputPricePerMToken: 4.0,
    outputPricePerMToken: 20.0,
  },
  {
    id: "gemini-4-neon",
    name: "Gemini Neon",
    provider: PROVIDER_NAME,
    contextWindow: 1_048_576,
    maxOutputTokens: 65_536,
    supportsVision: true,
    supportsStreaming: true,
    inputPricePerMToken: 3.0,
    outputPricePerMToken: 15.0,
  },
  {
    id: "gemini-3.8-flash",
    name: "Gemini 3.8 Flash",
    provider: PROVIDER_NAME,
    contextWindow: 1_048_576,
    maxOutputTokens: 65_536,
    supportsVision: true,
    supportsStreaming: true,
    inputPricePerMToken: 0.75,
    outputPricePerMToken: 3.75,
  },
  {
    id: "gemini-3.5-flash-lite",
    name: "Gemini 3.5 Flash-Lite",
    provider: PROVIDER_NAME,
    contextWindow: 1_048_576,
    maxOutputTokens: 65_536,
    supportsVision: true,
    supportsStreaming: true,
    inputPricePerMToken: 0.3,
    outputPricePerMToken: 2.5,
  },
];

/**
 * Standard text prices (USD per million input and output tokens) of models
 * the API serves, from the same pricing page. The models.list API does not
 * report prices, so this fills them in for cost estimates.
 */
const GEMINI_PRICES: Record<string, [number, number]> = Object.fromEntries(
  KNOWN_MODELS.map((m) => [
    m.id,
    [m.inputPricePerMToken, m.outputPricePerMToken] as [number, number],
  ]),
);

/** Price of a model code ("models/" prefix allowed). */
export function geminiModelPrice(id: string): [number, number] | undefined {
  return GEMINI_PRICES[id.replace(/^models\//, "")];
}

/** One entry of the Gemini API model list (models.list). */
export interface GeminiModelEntry {
  name?: string;
  displayName?: string;
  inputTokenLimit?: number;
  outputTokenLimit?: number;
  supportedActions?: string[];
}

/**
 * Model codes a text chat cannot use: image, speech, live/audio,
 * transcription and embedding models, and other media models (Gemini Omni
 * makes video, Genie makes worlds).
 */
const NON_CHAT_MODEL =
  /(image|tts|live|audio|transcribe|embedding|embed|aqa|imagen|veo|lyria|banana|omni|genie|robotics|computer-use)/i;

/** How long a model list from the Gemini API is reused. */
const MODEL_LIST_TTL_MS = 10 * 60_000;
/** The model list request gives up after this long and the fallback is used. */
const MODEL_LIST_TIMEOUT_MS = 10_000;

/** Turn Gemini API model entries into the provider's model list. */
export function geminiModelsFromApi(
  entries: GeminiModelEntry[],
): AIModelInfo[] {
  const known = new Map(KNOWN_MODELS.map((m) => [m.id, m]));
  const seen = new Set<string>();
  const out: AIModelInfo[] = [];
  for (const e of entries) {
    const id = (e?.name ?? "").replace(/^models\//, "");
    if (!id.startsWith("gemini-") || NON_CHAT_MODEL.test(id)) continue;
    if (e.supportedActions && !e.supportedActions.includes("generateContent")) {
      continue;
    }
    if (seen.has(id)) continue;
    seen.add(id);
    const k = known.get(id);
    const price = geminiModelPrice(id);
    out.push({
      id,
      name: e.displayName?.trim() || k?.name || id,
      provider: PROVIDER_NAME,
      contextWindow: e.inputTokenLimit ?? k?.contextWindow ?? 1_048_576,
      maxOutputTokens: e.outputTokenLimit ?? k?.maxOutputTokens ?? 65_536,
      supportsVision: true,
      supportsStreaming: true,
      inputPricePerMToken: price?.[0] ?? 0,
      outputPricePerMToken: price?.[1] ?? 0,
    });
  }
  return out;
}

/** The part of the @google/genai client the model list uses. */
interface GeminiModelLister {
  models: {
    list(params?: {
      config?: { pageSize?: number; abortSignal?: AbortSignal };
    }): Promise<AsyncIterable<GeminiModelEntry>>;
  };
}

/**
 * The chat models this API key can use, from the Gemini API (models.list).
 * Throws when the list cannot be read; the caller falls back.
 */
export async function fetchGeminiModels(
  apiKey: string,
  makeClient?: (apiKey: string) => GeminiModelLister,
): Promise<AIModelInfo[]> {
  let client: GeminiModelLister;
  if (makeClient) {
    client = makeClient(apiKey);
  } else {
    const mod = await import("@google/genai");
    // The SDK's Models.list returns a Pager of Model, which matches this shape.
    client = new mod.GoogleGenAI({ apiKey }) as unknown as GeminiModelLister;
  }
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), MODEL_LIST_TIMEOUT_MS);
  try {
    const entries: GeminiModelEntry[] = [];
    const pager = await client.models.list({
      config: { pageSize: 100, abortSignal: abort.signal },
    });
    for await (const entry of pager) {
      entries.push(entry);
      if (entries.length >= 500 || abort.signal.aborted) break;
    }
    if (abort.signal.aborted) throw new Error("Gemini model list timed out");
    const models = geminiModelsFromApi(entries);
    if (models.length === 0)
      throw new Error("Gemini API listed no chat models");
    return models;
  } finally {
    clearTimeout(timer);
  }
}

// ── SDK Adapter ─────────────────────────────────────────────────────────

class GeminiSdkAdapter implements ProviderAdapter {
  private client: unknown = null;
  private readonly resolveApiKey: () => Promise<string | undefined>;

  /**
   * Takes an async resolver rather than a static key so the adapter always
   * reads the freshest credential — env var OR the agent config bag the
   * frontend writes to (PUT /api/config/GEMINI_API_KEY). Resolving lazily at
   * first use (not at construction) means a key saved after the session was
   * created still takes effect without recreating the adapter.
   */
  constructor(resolveApiKey: () => Promise<string | undefined>) {
    this.resolveApiKey = resolveApiKey;
  }

  private async getClient(): Promise<{
    models: {
      generateContent(opts: {
        model: string;
        contents: string;
        config?: {
          maxOutputTokens?: number;
          temperature?: number;
          abortSignal?: AbortSignal;
        };
      }): Promise<{
        text?: string;
        usageMetadata?: {
          promptTokenCount?: number;
          candidatesTokenCount?: number;
        };
      }>;
      generateContentStream(opts: {
        model: string;
        contents: string;
        config?: {
          maxOutputTokens?: number;
          temperature?: number;
          abortSignal?: AbortSignal;
        };
      }): Promise<AsyncIterable<{ text?: string }>>;
    };
  }> {
    if (this.client) {
      return this.client as ReturnType<typeof this.getClient> extends Promise<
        infer T
      >
        ? T
        : never;
    }

    const apiKey = (await this.resolveApiKey())?.trim();
    if (!apiKey) {
      throw new Error(
        "GOOGLE_API_KEY or GEMINI_API_KEY is required for SDK mode. Set it " +
          "in the AI provider credentials (it is stored in the agent config) " +
          "or export it in the agent environment.",
      );
    }

    let GoogleGenAI: new (opts: { apiKey: string }) => unknown;
    try {
      const mod = await import("@google/genai");
      GoogleGenAI = mod.GoogleGenAI;
    } catch {
      throw new Error(
        "Failed to load @google/genai SDK. Install it with: bun add @google/genai",
      );
    }
    this.client = new GoogleGenAI({ apiKey });
    return this.client as ReturnType<typeof this.getClient> extends Promise<
      infer T
    >
      ? T
      : never;
  }

  async sendPrompt(
    prompt: string,
    model: string,
    config: AISessionConfig,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    inputTokens: number;
    outputTokens: number;
    metadata?: Record<string, unknown>;
  }> {
    const ai = await this.getClient();

    const sdkConfig: {
      maxOutputTokens?: number;
      temperature?: number;
      abortSignal?: AbortSignal;
    } = signal ? { abortSignal: signal } : {};
    if (config.maxTokens) sdkConfig.maxOutputTokens = config.maxTokens;
    if (config.temperature !== undefined)
      sdkConfig.temperature = config.temperature;

    const response = await ai.models.generateContent({
      model,
      contents: prompt,
      config: sdkConfig,
    });

    const content = response.text ?? "";
    const inputTokens =
      response.usageMetadata?.promptTokenCount ?? Math.ceil(prompt.length / 4);
    const outputTokens =
      response.usageMetadata?.candidatesTokenCount ??
      Math.ceil(content.length / 4);

    return {
      content,
      inputTokens,
      outputTokens,
      metadata: { mode: "sdk", provider: PROVIDER_NAME },
    };
  }

  async streamPrompt(
    prompt: string,
    model: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    inputTokens: number;
    outputTokens: number;
    metadata?: Record<string, unknown>;
  }> {
    const ai = await this.getClient();

    const sdkConfig: {
      maxOutputTokens?: number;
      temperature?: number;
      abortSignal?: AbortSignal;
    } = signal ? { abortSignal: signal } : {};
    if (config.maxTokens) sdkConfig.maxOutputTokens = config.maxTokens;
    if (config.temperature !== undefined)
      sdkConfig.temperature = config.temperature;

    // The SDK resolves the stream only after the HTTP response arrives:
    // `generateContentStream` returns Promise<AsyncGenerator>, so it must be
    // awaited before iterating.
    const stream = await ai.models.generateContentStream({
      model,
      contents: prompt,
      config: sdkConfig,
    });

    let fullContent = "";
    for await (const chunk of stream) {
      if (signal?.aborted) break;
      const text = chunk.text ?? "";
      if (text) {
        fullContent += text;
        onChunk({ type: "text", content: text });
      }
    }
    if (signal?.aborted) throw new Error(REQUEST_CANCELLED);

    onChunk({ type: "done", content: "" });

    const inputTokens = Math.ceil(prompt.length / 4);
    const outputTokens = Math.ceil(fullContent.length / 4);

    return {
      content: fullContent,
      inputTokens,
      outputTokens,
      metadata: { mode: "sdk", provider: PROVIDER_NAME },
    };
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    try {
      await this.getClient();
      return {
        ok: true,
        message: `${DISPLAY_NAME} SDK initialized (mode: sdk)`,
      };
    } catch (err) {
      return {
        ok: false,
        message: err instanceof Error ? err.message : "SDK init failed",
      };
    }
  }

  async listModels(): Promise<AIModelInfo[]> {
    return [...KNOWN_MODELS];
  }

  cancel(_abortController: AbortController): void {
    _abortController.abort();
  }
}

/**
 * The CLI's environment with exactly one key variable (BOFF-36512). With
 * both GEMINI_API_KEY and GOOGLE_API_KEY set the CLI prints a notice on
 * every run and uses GOOGLE_API_KEY, which may be another key the agent's
 * environment happens to carry. The Gemini API reads GEMINI_API_KEY; Vertex
 * AI (GOOGLE_GENAI_USE_VERTEXAI=true) reads GOOGLE_API_KEY, so there the key
 * goes into that one instead.
 */
export function withGeminiKey(
  base: Record<string, string>,
  apiKey: string,
): Record<string, string> {
  const env = { ...base };
  if (/^(true|1)$/i.test(env["GOOGLE_GENAI_USE_VERTEXAI"] ?? "")) {
    env["GOOGLE_API_KEY"] = apiKey;
    delete env["GEMINI_API_KEY"];
  } else {
    env["GEMINI_API_KEY"] = apiKey;
    delete env["GOOGLE_API_KEY"];
  }
  return env;
}

// ── CLI Adapter ─────────────────────────────────────────────────────────

class GeminiCliAdapter implements ProviderAdapter {
  private readonly resolveApiKey: () => Promise<string | undefined>;

  constructor(resolveApiKey: () => Promise<string | undefined>) {
    this.resolveApiKey = resolveApiKey;
  }

  /**
   * Build the spawn environment, layering the resolved API key on top of the
   * agent's own env. The Gemini CLI authenticates from GEMINI_API_KEY /
   * GOOGLE_API_KEY, so injecting the key the user saved in the agent config
   * makes CLI mode work without a separate `gemini` login on the sandbox.
   */
  private async spawnEnv(): Promise<Record<string, string>> {
    const env: Record<string, string> = {
      ...(process.env as Record<string, string>),
    };
    const apiKey = (await this.resolveApiKey())?.trim();
    if (apiKey) return withGeminiKey(env, apiKey);
    return env;
  }

  async sendPrompt(
    prompt: string,
    model: string,
    config: AISessionConfig,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    inputTokens: number;
    outputTokens: number;
    metadata?: Record<string, unknown>;
  }> {
    const args = this.buildArgs(config, model);
    const timeoutMs =
      (config.providerConfig?.timeoutMs as number) || CLI_TIMEOUT_MS;
    const command = [...(await cliCommand()), ...args];
    const env = await this.spawnEnv();
    let result: CliPromptResult | undefined;
    // A start that missed the prompt on stdin ended before any model call or
    // tool run, so it is started again (BOFF-36512).
    for (let attempt = 1; attempt <= STDIN_ATTEMPTS; attempt++) {
      result = await runCliPrompt(command, {
        cwd: config.workingDirectory || process.cwd(),
        env,
        timeoutMs,
        // The prompt goes on stdin, never into the argument list (BOFF-36239).
        input: prompt,
        ...(signal ? { signal } : {}),
      });
      if (signal?.aborted) throw new Error(REQUEST_CANCELLED);
      if (!missedStdinPrompt(result)) break;
    }
    if (!result) throw new Error(`${DISPLAY_NAME} could not be run.`);
    const { stdout, stderr, exitCode } = result;

    // A non-zero exit is an error even with output (sign-in prompts and
    // Node.js crashes used to come back as the answer).
    if (exitCode !== 0 || result.timedOut) {
      throw new Error(
        geminiFailureMessage(result, timeoutMs, [
          env["GEMINI_API_KEY"],
          env["GOOGLE_API_KEY"],
        ]),
      );
    }

    const content = stdout.trim() || stderr.trim();
    const inputTokens = Math.ceil(prompt.length / 4);
    const outputTokens = Math.ceil(content.length / 4);

    return {
      content,
      inputTokens,
      outputTokens,
      metadata: { mode: "cli", exitCode, provider: PROVIDER_NAME },
    };
  }

  async streamPrompt(
    prompt: string,
    model: string,
    config: AISessionConfig,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<{
    content: string;
    inputTokens: number;
    outputTokens: number;
    metadata?: Record<string, unknown>;
  }> {
    const command = [...(await cliCommand()), ...this.buildArgs(config, model)];
    const env = await this.spawnEnv();
    const timeoutMs =
      (config.providerConfig?.timeoutMs as number) || CLI_TIMEOUT_MS;
    const start = () =>
      this.streamOnce(command, env, prompt, config, timeoutMs, onChunk, signal);
    let run = await start();
    // A start that missed the prompt on stdin streamed nothing and ended
    // before any model call or tool run: start it again (BOFF-36512).
    for (
      let attempt = 1;
      !signal?.aborted &&
      attempt < STDIN_ATTEMPTS &&
      !run.stdout &&
      missedStdinPrompt(run);
      attempt++
    ) {
      run = await start();
    }
    if (signal?.aborted) throw new Error(REQUEST_CANCELLED);
    if (run.exitCode !== 0 || run.timedOut) {
      throw new Error(
        geminiFailureMessage(run, timeoutMs, [
          env["GEMINI_API_KEY"],
          env["GOOGLE_API_KEY"],
        ]),
      );
    }
    const fullContent = run.stdout;
    onChunk({ type: "done", content: "" });

    const inputTokens = Math.ceil(prompt.length / 4);
    const outputTokens = Math.ceil(fullContent.length / 4);

    return {
      content: fullContent,
      inputTokens,
      outputTokens,
      metadata: { mode: "cli", provider: PROVIDER_NAME },
    };
  }

  /** One start of the CLI for a streamed turn; text goes to `onChunk`. */
  private async streamOnce(
    command: string[],
    env: Record<string, string>,
    prompt: string,
    config: AISessionConfig,
    timeoutMs: number,
    onChunk: (chunk: AIStreamChunk) => void,
    signal?: AbortSignal,
  ): Promise<CliPromptResult> {
    const proc = Bun.spawn(command, {
      // Only the prompt and then end-of-input: an inherited stdin could keep
      // the CLI waiting, and a prompt in the argument list is readable by
      // every local user in the process list (BOFF-36239).
      stdin: new TextEncoder().encode(prompt),
      stdout: "pipe",
      stderr: "pipe",
      cwd: config.workingDirectory || process.cwd(),
      env,
    });

    // Stop in the app, a deleted session or a stopped plugin ends the CLI,
    // so no process keeps running (and possibly editing) for nobody. A run
    // past its time limit is stopped the same way.
    let timedOut = false;
    let killTimer: ReturnType<typeof setTimeout> | undefined;
    const stop = (): void => {
      proc.kill("SIGTERM");
      // A CLI that ignores SIGTERM is killed after the grace period.
      killTimer ??= setTimeout(() => proc.kill("SIGKILL"), KILL_GRACE_MS);
    };
    const timer = setTimeout(() => {
      timedOut = true;
      stop();
    }, timeoutMs);
    if (signal?.aborted) stop();
    else signal?.addEventListener("abort", stop, { once: true });

    let stdout = "";
    const stderr = new Response(proc.stderr).text();
    const reader = proc.stdout.getReader();
    const decoder = new TextDecoder();
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const text = decoder.decode(value, { stream: true });
        if (!text) continue;
        stdout += text;
        onChunk({ type: "text", content: text });
      }
      const rest = decoder.decode();
      if (rest) {
        stdout += rest;
        onChunk({ type: "text", content: rest });
      }
    } finally {
      reader.releaseLock();
    }

    const exitCode = await proc.exited;
    clearTimeout(timer);
    signal?.removeEventListener("abort", stop);
    if (killTimer) clearTimeout(killTimer);
    // A background child of the CLI (or of a shell wrapper) can keep stderr
    // open after the CLI exited; the turn does not wait for it longer than
    // the grace period, as runCliPrompt does.
    void stderr.catch(() => undefined);
    const stderrText = await Promise.race([
      stderr,
      Bun.sleep(STDERR_DRAIN_MS).then(() => ""),
    ]);
    return {
      exitCode,
      stdout,
      stderr: stderrText,
      timedOut: timedOut && exitCode !== 0,
    };
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    // spawnEnv() hands a key from the agent config bag to the CLI as
    // GEMINI_API_KEY / GOOGLE_API_KEY, so it is a sign-in for CLI mode too.
    const apiKey = (await this.resolveApiKey().catch(() => undefined))?.trim();
    const r = await geminiCliReadiness(hostEnv(), {
      signedIn: Boolean(apiKey),
    });
    if (r.checking) throw new StatusCheckTimeoutError(r.message);
    return { ok: r.ready, message: r.message };
  }

  async listModels(): Promise<AIModelInfo[]> {
    return [...KNOWN_MODELS];
  }

  private buildArgs(config: AISessionConfig, model: string): string[] {
    return geminiCliArgs(
      model,
      config.permissionMode,
      Boolean(config.workingDirectory?.trim()),
    );
  }
}

/**
 * Headless Gemini CLI arguments. The prompt is not among them: it goes on
 * stdin (BOFF-36239). A prompt in the argument list, as `--prompt=<text>`
 * before, is readable by every local user in the process list (`ps`,
 * `/proc/<pid>/cmdline`) while the CLI runs, and from the second message on
 * it holds the whole conversation context.
 *
 * With stdin not a terminal the CLI runs one prompt and exits (it reads all
 * of stdin as the prompt, up to 8 MB), so no `--prompt` flag is needed; a
 * separate `-p <text>` value that starts with dashes, as the context does,
 * also used to stop the CLI with "Not enough arguments following: p"
 * (BOFF-33913), which stdin avoids as well.
 *
 * `--skip-trust` trusts the run's folder for this run, so the folder-trust
 * check cannot stop an unattended run. It is passed only when the user chose
 * the session's working folder (`folderChosen`). Without a chosen folder the
 * CLI runs in the agent's own directory, which nobody picked, and that folder
 * is not trusted on the user's behalf: its `.gemini/settings.json`, `.env`,
 * MCP servers and hooks stay off, or the CLI refuses the run when folder
 * trust is on (see UNTRUSTED_FOLDER_STEP).
 *
 * Limitation: in the CLI's own sandbox mode (GEMINI_SANDBOX or the `sandbox`
 * setting, which this plugin never turns on) the CLI itself hands stdin to
 * the sandbox process as a `--prompt` argument.
 */
export function geminiCliArgs(
  model: string,
  mode: PermissionMode | undefined,
  folderChosen: boolean,
): string[] {
  return [
    ...(folderChosen ? ["--skip-trust"] : []),
    ...(model && model !== "default" ? ["--model", model] : []),
    ...permissionFlags(mode),
  ];
}

/**
 * Validate a permissionMode value for Gemini CLI (BOFF-25846).
 */
export function assertValidPermissionMode(
  mode: PermissionMode | undefined,
): void {
  if (mode === undefined) return;
  if (!(CLI_SUPPORTED_PERMISSION_MODES as readonly string[]).includes(mode)) {
    throw new Error(
      `Gemini does not support permissionMode '${String(mode)}'. Supported CLI modes: ${CLI_SUPPORTED_PERMISSION_MODES.join(", ")}.`,
    );
  }
}

/**
 * Map the provider-agnostic permission mode to Gemini CLI `--approval-mode`
 * flags (`gemini --help`: plan | auto_edit | yolo | default).
 *
 * - `plan` → `--approval-mode plan` (read-only mode; never silently downgraded)
 * - `acceptEdits` / `undefined` → `--approval-mode auto_edit`
 * - `fullAuto` → `--approval-mode yolo`
 * - Unknown non-undefined values throw instead of silently degrading.
 */
export function permissionFlags(mode: PermissionMode | undefined): string[] {
  assertValidPermissionMode(mode);
  switch (mode) {
    case "plan":
      return ["--approval-mode", "plan"];
    case "fullAuto":
      return ["--approval-mode", "yolo"];
    case "acceptEdits":
    case undefined:
      return ["--approval-mode", "auto_edit"];
  }
}

// ── Managed Session ─────────────────────────────────────────────────────

interface ManagedSession {
  id: string;
  config: AISessionConfig;
  status: AISessionStatus;
  stats: AIUsageStats;
  files: AIFileAttachment[];
  abortController: AbortController | null;
  createdAt: string;
  updatedAt: string;
}

// ── Provider Implementation ─────────────────────────────────────────────

class GeminiProvider implements AIAgentProvider {
  readonly name = PROVIDER_NAME;
  private sessions = new Map<string, ManagedSession>();
  private logIngester: LogIngester | null = null;
  private hostServices: HostServices | null = null;
  private logger: BoundLogger | null = null;
  private adapter: ProviderAdapter | null = null;
  private currentMode: ProviderMode | null = null;
  private cachedApiKey: string | undefined;
  private modelCache: {
    at: number;
    key: string;
    models: AIModelInfo[];
  } | null = null;

  setHostServices(hs: HostServices) {
    this.hostServices = hs;
    this.logger = new BoundLogger(hs.logger, `${PROVIDER_NAME}-provider`);
    const registry = new ProviderRegistry(hs);
    this.logIngester =
      registry.getProvider<LogIngester>("ai", "log-ingester") ?? null;

    // Warm the cache so autoDetectMode()/getCliLaunchSpec() (both sync) can
    // see a key the user stored in the agent config bag, not just env vars.
    void Promise.all([
      Promise.resolve(hs.getConfig?.("GEMINI_API_KEY")),
      Promise.resolve(hs.getConfig?.("GOOGLE_API_KEY")),
    ])
      .then(([gemini, google]) => {
        const key = gemini?.trim() || google?.trim();
        if (key) this.cachedApiKey = key;
      })
      .catch(() => {});
  }

  dispose(): void {
    // A stopped or reloaded plugin ends every running request, so no CLI
    // process outlives it.
    for (const session of this.sessions.values()) {
      session.abortController?.abort();
    }
    this.sessions.clear();
    this.cachedApiKey = undefined;
    this.modelCache = null;
    this.adapter = null;
    this.currentMode = null;
    this.hostServices = null;
    this.logIngester = null;
    this.logger = null;
  }

  /**
   * Resolve the Gemini API key from, in order: the process env (operator
   * override always wins), the warmed cache, then the agent config bag the
   * frontend writes to. Mirrors the resolution every other provider uses so
   * SDK + CLI mode work with a key saved purely through the UI.
   */
  private async resolveApiKey(): Promise<string | undefined> {
    const envKey =
      process.env["GOOGLE_API_KEY"]?.trim() ||
      process.env["GEMINI_API_KEY"]?.trim();
    if (envKey) return envKey;

    if (this.cachedApiKey) return this.cachedApiKey;

    if (this.hostServices?.getConfig) {
      try {
        const gemini = (
          await this.hostServices.getConfig("GEMINI_API_KEY")
        )?.trim();
        if (gemini) {
          this.cachedApiKey = gemini;
          return gemini;
        }
        const google = (
          await this.hostServices.getConfig("GOOGLE_API_KEY")
        )?.trim();
        if (google) {
          this.cachedApiKey = google;
          return google;
        }
      } catch {
        return undefined;
      }
    }
    return undefined;
  }

  getSupportedModes(): ProviderMode[] {
    return [...SUPPORTED_MODES];
  }

  getSupportedPermissionModes(mode?: ProviderMode): PermissionMode[] {
    const targetMode = mode ?? this.getMode();
    return targetMode === "cli" ? [...CLI_SUPPORTED_PERMISSION_MODES] : [];
  }

  getDisplayName(): string {
    return DISPLAY_NAME;
  }

  /**
   * Readiness for the provider picker (BOFF-33913): an API key makes the SDK
   * mode usable without the CLI; otherwise the Gemini CLI has to run.
   */
  async getReadiness(): Promise<{
    installed: boolean;
    ready: boolean;
    version?: string;
    message: string;
    nextStep?: string;
  }> {
    const apiKey = await this.resolveApiKey().catch(() => undefined);
    // A key from the agent config bag is handed to the CLI too (spawnEnv),
    // so it counts as a sign-in for the CLI as well.
    const cli = await geminiCliReadiness(hostEnv(), {
      signedIn: Boolean(apiKey),
    });
    if (apiKey && cli.checking) {
      return {
        installed: true,
        ready: true,
        message: `${DISPLAY_NAME} API (SDK mode); the Gemini CLI is still being checked: ${cli.message}`,
      };
    }
    if (apiKey && !cli.ready) {
      return {
        installed: true,
        ready: true,
        message: `${DISPLAY_NAME} API (SDK mode); the Gemini CLI is not usable: ${cli.message}`,
      };
    }
    if (cli.checking) throw new StatusCheckTimeoutError(cli.message);
    return cli;
  }

  getPrereqApiPrefix(): string {
    return API_PREFIX;
  }

  getMode(): ProviderMode {
    if (!this.currentMode) {
      this.autoDetectMode();
    }
    return this.currentMode!;
  }

  setMode(mode: ProviderMode): void {
    if (!SUPPORTED_MODES.includes(mode)) {
      throw new Error(`${DISPLAY_NAME} does not support ${mode} mode`);
    }
    this.currentMode = mode;
    this.adapter = null;
    this.log("info", `Mode set to: ${mode}`);
  }

  getCapabilities(): AIProviderCapabilities {
    return {
      streaming: true,
      vision: true,
      fileAttachments: true,
      toolUse: true,
      mcpSupport: false,
      voiceMode: false,
      cancelSupport: true,
      modelListing: true,
      supportedPermissionModes: this.getSupportedPermissionModes(),
    };
  }

  /**
   * With an API key, the chat models that key can use, from the Gemini API
   * (reused for ten minutes per key). Otherwise, or when that request fails,
   * the short fallback list checked against Google's docs.
   */
  async listModels(): Promise<AIModelInfo[]> {
    const now = Date.now();
    const apiKey = (await this.resolveApiKey().catch(() => undefined))?.trim();
    if (apiKey) {
      const cached = this.modelCache;
      if (
        cached &&
        cached.key === apiKey &&
        now - cached.at < MODEL_LIST_TTL_MS
      ) {
        return [...cached.models];
      }
      try {
        const models = await fetchGeminiModels(apiKey);
        this.modelCache = { at: now, key: apiKey, models };
        return [...models];
      } catch (err) {
        this.log(
          "info",
          // Never log a key, even if an error message were to echo one.
          `Model list from the Gemini API failed, using the built-in list: ${(err instanceof Error ? err.message : String(err)).replace(/AIza[0-9A-Za-z_-]{20,}/g, "[key]")}`,
        );
      }
    }
    return [...KNOWN_MODELS];
  }

  async cancelRequest(sessionId: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);
    if (session.abortController) {
      session.abortController.abort();
      session.abortController = null;
      session.status = "active";
      session.updatedAt = new Date().toISOString();
      this.log("info", `Request cancelled for session ${sessionId}`);
    }
  }

  async attachFiles(
    sessionId: string,
    files: AIFileAttachment[],
  ): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);
    session.files.push(...files);
    session.updatedAt = new Date().toISOString();
    this.log(
      "debug",
      `Attached ${files.length} file(s) to session ${sessionId}`,
    );
  }

  async createSession(config: AISessionConfig): Promise<AISession> {
    assertValidPermissionMode(config.permissionMode);
    const id =
      (config.providerConfig?.["sessionId"] as string) || crypto.randomUUID();
    const now = new Date().toISOString();

    // If session already exists, return it
    const existing = this.sessions.get(id);
    if (existing) {
      existing.status = "active";
      existing.updatedAt = now;
      return {
        id,
        name: existing.config.name,
        status: "active",
        agentType: existing.config.agentType,
        provider: PROVIDER_NAME,
        config: existing.config,
        stats: existing.stats,
        createdAt: existing.createdAt,
        updatedAt: now,
      };
    }

    const session: ManagedSession = {
      id,
      config,
      status: "active",
      stats: {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      },
      files: [],
      abortController: null,
      createdAt: now,
      updatedAt: now,
    };

    this.sessions.set(id, session);
    this.log(
      "info",
      `Session created: ${id} (${config.name}) [${this.getMode()}]`,
    );

    return {
      id,
      name: config.name,
      status: "active",
      agentType: config.agentType,
      provider: PROVIDER_NAME,
      config,
      stats: session.stats,
      createdAt: now,
      updatedAt: now,
    };
  }

  async sendPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
  ): Promise<AIResponse> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);
    if (session.status === "terminated")
      throw new Error("Session is terminated");

    session.status = "processing";
    // cancelRequest and destroySession abort this, which ends the request or
    // the CLI process (the controller used to be made for streams only, and
    // the adapters never saw it).
    const abortController = new AbortController();
    session.abortController = abortController;
    session.updatedAt = new Date().toISOString();
    const startTime = Date.now();

    const fullPrompt = this.buildFullPrompt(prompt, context, session);
    const model = session.config.model || DEFAULT_MODEL;
    const adapter = this.getAdapter();

    this.logIngester?.append({ sessionId, type: "input", content: prompt });

    try {
      const result = await adapter.sendPrompt(
        fullPrompt,
        model,
        session.config,
        abortController.signal,
      );
      if (abortController.signal.aborted) throw new Error(REQUEST_CANCELLED);
      const durationMs = Date.now() - startTime;

      this.updateStats(session, result.inputTokens, result.outputTokens, model);
      session.status = "active";
      if (session.abortController === abortController)
        session.abortController = null;
      session.updatedAt = new Date().toISOString();

      this.logIngester?.append({
        sessionId,
        type: "output",
        content: result.content,
        tokenCount: result.outputTokens,
        model,
        durationMs,
      });

      return {
        content: result.content,
        model,
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        durationMs,
        metadata: result.metadata,
      };
    } catch (err) {
      if (session.abortController === abortController)
        session.abortController = null;
      throw this.failRequest(session, sessionId, err, abortController.signal);
    }
  }

  /**
   * Mark a failed request on the session and log it. A stopped request is
   * "Request cancelled" (the SDK's own abort error says less), and a session
   * that was ended meanwhile stays terminated.
   */
  private failRequest(
    session: ManagedSession,
    sessionId: string,
    err: unknown,
    signal: AbortSignal,
  ): Error {
    const error = signal.aborted
      ? new Error(REQUEST_CANCELLED)
      : err instanceof Error
        ? err
        : new Error("Unknown error");
    if (session.status !== "terminated")
      session.status = signal.aborted ? "active" : "error";
    session.updatedAt = new Date().toISOString();
    this.logIngester?.append({
      sessionId,
      type: "error",
      content: error.message,
    });
    return error;
  }

  async streamPrompt(
    sessionId: string,
    prompt: string,
    context?: AIContext[],
    onChunk?: (chunk: AIStreamChunk) => void,
  ): Promise<AIResponse> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);
    if (session.status === "terminated")
      throw new Error("Session is terminated");

    session.status = "processing";
    const abortController = new AbortController();
    session.abortController = abortController;
    session.updatedAt = new Date().toISOString();
    const startTime = Date.now();

    const fullPrompt = this.buildFullPrompt(prompt, context, session);
    const model = session.config.model || DEFAULT_MODEL;
    const adapter = this.getAdapter();

    this.logIngester?.append({ sessionId, type: "input", content: prompt });

    try {
      const result = await adapter.streamPrompt(
        fullPrompt,
        model,
        session.config,
        onChunk ?? (() => {}),
        abortController.signal,
      );
      if (abortController.signal.aborted) throw new Error(REQUEST_CANCELLED);
      const durationMs = Date.now() - startTime;

      this.updateStats(session, result.inputTokens, result.outputTokens, model);
      session.status = "active";
      if (session.abortController === abortController)
        session.abortController = null;
      session.updatedAt = new Date().toISOString();

      this.logIngester?.append({
        sessionId,
        type: "output",
        content: result.content,
        tokenCount: result.outputTokens,
        model,
        durationMs,
      });

      return {
        content: result.content,
        model,
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        durationMs,
        metadata: result.metadata,
      };
    } catch (err) {
      if (session.abortController === abortController)
        session.abortController = null;
      throw this.failRequest(session, sessionId, err, abortController.signal);
    }
  }

  async getSessionLogs(
    _sessionId: string,
    _filter?: AILogFilter,
  ): Promise<AILog[]> {
    return [];
  }

  async getUsageStats(sessionId: string): Promise<AIUsageStats> {
    const session = this.sessions.get(sessionId);
    return (
      session?.stats ?? {
        inputTokens: 0,
        outputTokens: 0,
        requestCount: 0,
        estimatedCostUsd: 0,
      }
    );
  }

  async configureSession(
    sessionId: string,
    config: Partial<AISessionConfig>,
  ): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (!session) throw new Error(`Session ${sessionId} not found`);
    assertValidPermissionMode(config.permissionMode);
    Object.assign(session.config, config);
    session.updatedAt = new Date().toISOString();
  }

  async destroySession(sessionId: string): Promise<void> {
    const session = this.sessions.get(sessionId);
    if (session) {
      if (session.abortController) session.abortController.abort();
      session.status = "terminated";
      session.updatedAt = new Date().toISOString();
      this.log("info", `Session terminated: ${sessionId}`);
    }
  }

  async listSessions(): Promise<AISession[]> {
    return Array.from(this.sessions.values()).map((s) => ({
      id: s.id,
      name: s.config.name,
      status: s.status,
      agentType: s.config.agentType,
      provider: PROVIDER_NAME,
      config: s.config,
      stats: s.stats,
      createdAt: s.createdAt,
      updatedAt: s.updatedAt,
    }));
  }

  async getSessionStatus(sessionId: string): Promise<AISessionStatus> {
    return this.sessions.get(sessionId)?.status ?? "terminated";
  }

  async healthCheck(): Promise<{ ok: boolean; message?: string }> {
    const adapter = this.getAdapter();
    return adapter.healthCheck();
  }

  // ── `vibe ai run` / `vibe ai sdk` integration ────────────────────────

  getCliLaunchSpec(): {
    binary: string;
    baseArgs?: string[];
    env?: Record<string, string>;
  } | null {
    const env: Record<string, string> = {};
    const apiKey =
      process.env["GOOGLE_API_KEY"]?.trim() ||
      process.env["GEMINI_API_KEY"]?.trim() ||
      this.cachedApiKey;
    // One key variable only, as for the chat runs (BOFF-36512).
    if (apiKey) {
      const keyVar = /^(true|1)$/i.test(
        process.env["GOOGLE_GENAI_USE_VERTEXAI"] ?? "",
      )
        ? "GOOGLE_API_KEY"
        : "GEMINI_API_KEY";
      env[keyVar] = apiKey;
    }
    return { binary: CLI_COMMAND, env };
  }

  async sdkOneShot(opts: {
    prompt: string;
    model?: string;
    maxTokens?: number;
    extras?: Record<string, unknown>;
  }): Promise<{ text: string; usage?: unknown }> {
    const adapter = new GeminiSdkAdapter(() => this.resolveApiKey());
    const model = opts.model ?? DEFAULT_MODEL;
    const config: AISessionConfig = {
      name: "vibe-ai-sdk",
      agentType: PROVIDER_NAME,
      model,
      maxTokens: opts.maxTokens,
      providerConfig: opts.extras,
    };
    const result = await adapter.sendPrompt(opts.prompt, model, config);
    return {
      text: result.content,
      usage: {
        inputTokens: result.inputTokens,
        outputTokens: result.outputTokens,
        model,
      },
    };
  }

  // ── Private Helpers ─────────────────────────────────────────────────

  private getAdapter(): ProviderAdapter {
    if (this.adapter) return this.adapter;

    const mode = this.getMode();
    // The adapters resolve the key lazily (env → cache → config bag), so we
    // no longer throw here for a missing key — that check moved into the SDK
    // adapter, which can read the config bag the FE writes to.
    this.adapter =
      mode === "sdk"
        ? new GeminiSdkAdapter(() => this.resolveApiKey())
        : new GeminiCliAdapter(() => this.resolveApiKey());

    return this.adapter;
  }

  private autoDetectMode(): void {
    const apiKey =
      process.env["GOOGLE_API_KEY"]?.trim() ||
      process.env["GEMINI_API_KEY"]?.trim() ||
      this.cachedApiKey;
    if (apiKey) {
      this.currentMode = "sdk";
      this.log("info", "Auto-detected SDK mode (API key found)");
      return;
    }

    try {
      // Cross-platform binary discovery via Bun.which (handles PATHEXT on Windows).
      if (resolveCli(CLI_COMMAND)) {
        this.currentMode = "cli";
        this.log("info", "Auto-detected CLI mode (gemini binary found)");
        return;
      }
    } catch {
      // binary not found
    }

    this.currentMode = "cli";
    this.log(
      "info",
      "No API key or CLI binary found, defaulting to CLI mode (will error on use)",
    );
  }

  private buildFullPrompt(
    prompt: string,
    context: AIContext[] | undefined,
    session: ManagedSession,
  ): string {
    const parts: string[] = [];

    if (session.config.systemPrompt) {
      parts.push(`System: ${session.config.systemPrompt}\n`);
    }

    if (context && context.length > 0) {
      const contextStr = context
        .map((c) => `--- Context (${c.type}): ---\n${c.content}`)
        .join("\n\n");
      parts.push(contextStr);
    }

    if (session.files.length > 0) {
      const fileContext = session.files
        .map((f) => {
          const text =
            typeof f.content === "string"
              ? f.content
              : f.content.toString("utf-8");
          return `--- File: ${f.filename} (${f.mimeType}) ---\n${text}`;
        })
        .join("\n\n");
      parts.push(fileContext);
    }

    parts.push(prompt);
    return parts.join("\n\n");
  }

  private updateStats(
    session: ManagedSession,
    inputTokens: number,
    outputTokens: number,
    model: string,
  ): void {
    session.stats.inputTokens += inputTokens;
    session.stats.outputTokens += outputTokens;
    session.stats.requestCount += 1;

    const price = geminiModelPrice(model);
    if (price) {
      session.stats.estimatedCostUsd +=
        (inputTokens / 1_000_000) * price[0] +
        (outputTokens / 1_000_000) * price[1];
    }

    if (!session.stats.modelBreakdown) session.stats.modelBreakdown = {};
    const breakdown = session.stats.modelBreakdown[model] ?? {
      inputTokens: 0,
      outputTokens: 0,
      requestCount: 0,
    };
    breakdown.inputTokens += inputTokens;
    breakdown.outputTokens += outputTokens;
    breakdown.requestCount += 1;
    session.stats.modelBreakdown[model] = breakdown;
  }

  private log(level: "info" | "error" | "debug", msg: string) {
    this.logger?.[level](msg);
  }
}

// ── Plugin Export ────────────────────────────────────────────────────────

/**
 * State of the Gemini CLI for the provider picker and `vibe ai list`
 * (BOFF-33913): installed, runnable, and the Node.js it needs.
 */
export interface GeminiCliReadiness {
  installed: boolean;
  ready: boolean;
  version?: string;
  message: string;
  nextStep?: string;
  /**
   * True when `gemini --version` ran out of time (BOFF-36504): the state is
   * not known yet, and `ready: false` must not be shown as "not usable".
   */
  checking?: boolean;
}

/**
 * Error of a status check that ran out of time. vibe-plugin-ai's status
 * tracker keeps the provider's last known state for it, or shows the
 * provider as still being checked, instead of "not installed" or "not
 * usable" (BOFF-36504).
 */
export class StatusCheckTimeoutError extends Error {
  readonly code = "STATUS_CHECK_TIMEOUT";
  constructor(message: string) {
    super(message);
    this.name = "StatusCheckTimeoutError";
  }
}

/**
 * Full readiness for the provider picker, `vibe ai list` and the health
 * check: the CLI is installed and runnable (see geminiCliRunnable) and has a
 * sign-in. `opts.signedIn` says a key from the agent config is handed to it.
 */
export async function geminiCliReadiness(
  host: VendorCliEnv = hostEnv(),
  opts: { signedIn?: boolean } = {},
): Promise<GeminiCliReadiness> {
  const runnable = await geminiCliRunnable(host);
  if (!runnable.ready) return runnable;
  if (!opts.signedIn && !geminiSignInSource(host)) {
    return {
      installed: true,
      ready: false,
      version: runnable.version,
      message: `${DISPLAY_NAME} CLI ${shortVersion(runnable.version ?? "")} is installed but not signed in.`,
      nextStep: SIGN_IN_STEP,
    };
  }
  return runnable;
}

/**
 * Install prerequisite state for `/prereqs/status` and `/prereqs/install`:
 * the CLI is present and answers `--version` on a supported Node.js or on the
 * agent's Bun. Signing in is not an install step, so it is left out here;
 * otherwise every prereq run would reinstall a CLI that is only signed out.
 */
export async function geminiCliRunnable(
  host: VendorCliEnv = hostEnv(),
): Promise<GeminiCliReadiness> {
  const bin = resolveCli(CLI_COMMAND, host);
  const node = await nodeMajor(host);
  if (!bin) {
    return {
      installed: false,
      ready: false,
      message: `${DISPLAY_NAME} CLI not found on PATH or in ~/.bun/bin.`,
      nextStep: oldNodeBlocks(node, host)
        ? NODE_STEP
        : `Run \`vibe ai install gemini\` (or Plugins > Gemini > Prerequisites). By hand: ${INSTALL_HINT}`,
    };
  }
  const launch = (await cliLaunch(CLI_COMMAND, host, {
    minNode: MIN_NODE,
  })) ?? {
    argv: [bin],
    viaBun: false,
  };
  const check = await commandVersionCheck(launch.argv, host);
  if (check.state === "timeout") {
    // Installed, but too slow to answer on a busy machine. That says nothing
    // about whether it works, so it is not reported as broken (BOFF-36504).
    return {
      installed: true,
      ready: false,
      checking: true,
      message: `${DISPLAY_NAME} CLI is installed at ${bin} but did not answer \`gemini --version\` in time; the agent's machine is busy. Checking again.`,
    };
  }
  const version = check.state === "ok" ? check.version : null;
  if (!version) {
    return {
      installed: true,
      ready: false,
      message: launch.viaBun
        ? `${DISPLAY_NAME} CLI is installed at ${bin} but \`gemini --version\` failed (also on the agent's Bun).`
        : node !== null && node < MIN_NODE_MAJOR
          ? `${DISPLAY_NAME} CLI is installed but cannot run on Node.js ${node}.`
          : `${DISPLAY_NAME} CLI is installed at ${bin} but \`gemini --version\` failed.`,
      nextStep: NODE_STEP,
    };
  }
  return {
    installed: true,
    ready: true,
    version,
    message: `${DISPLAY_NAME} CLI ${shortVersion(version)}${launch.viaBun ? ` (runs on the agent's Bun: Node.js ${MIN_NODE_MAJOR} or newer was not found)` : ""}`,
  };
}

/**
 * Environment variables the Gemini CLI signs in with (non-interactive).
 * `GOOGLE_GEMINI_BASE_URL` is the gateway sign-in: the CLI's
 * `getAuthTypeFromEnv` picks the "gateway" auth type when it is set.
 */
const SIGN_IN_ENV_KEYS = [
  "GEMINI_API_KEY",
  "GOOGLE_API_KEY",
  "GOOGLE_GEMINI_BASE_URL",
];
/** Flags the CLI reads as switched on only when they equal "true". */
const SIGN_IN_ENV_FLAGS = [
  "GOOGLE_GENAI_USE_VERTEXAI",
  "GOOGLE_GENAI_USE_GCA",
  "CLOUD_SHELL",
  "GEMINI_CLI_USE_COMPUTE_ADC",
];
/** Auth types in settings.json that need no stored token or key. */
const SELF_CONTAINED_AUTH_TYPES = new Set([
  "cloud-shell",
  "compute-default-credentials",
]);
/**
 * Auth type the CLI writes after a key is entered in its own "Use Gemini
 * API key" dialog. The key itself goes to the system keychain (which this
 * plugin cannot read), or to `gemini-credentials.json` when there is no
 * keychain, and headless runs load it from there.
 */
const STORED_KEY_AUTH_TYPE = "gemini-api-key";
/** Auth type of a Google sign-in. */
const GOOGLE_SIGN_IN_AUTH_TYPE = "oauth-personal";
/**
 * The encrypted file the CLI keeps keychain entries in (API key or Google
 * sign-in) when the machine has no system keychain.
 */
const KEYCHAIN_FALLBACK_FILE = "gemini-credentials.json";
/** Makes the CLI keep a Google sign-in in the keychain, not oauth_creds.json. */
const ENCRYPTED_STORAGE_FLAG = "GEMINI_FORCE_ENCRYPTED_FILE_STORAGE";

function envFileHasKey(text: string | null): boolean {
  if (!text) return false;
  return text
    .split(/\r?\n/)
    .some((line) =>
      /^\s*(?:export\s+)?(?:GEMINI_API_KEY|GOOGLE_API_KEY|GOOGLE_GEMINI_BASE_URL)\s*=\s*["']?[^\s"'#]/.test(
        line,
      ),
    );
}

function settingsAuthType(text: string | null): string | null {
  if (!text) return null;
  try {
    const parsed: unknown = JSON.parse(text);
    if (!parsed || typeof parsed !== "object") return null;
    const settings = parsed as {
      selectedAuthType?: unknown;
      security?: { auth?: { selectedType?: unknown } };
    };
    const type =
      settings.security?.auth?.selectedType ?? settings.selectedAuthType;
    return typeof type === "string" ? type : null;
  } catch {
    return null;
  }
}

/**
 * Where the Gemini CLI would find a sign-in, or null when it has none and
 * would stop with "Please set an Auth method". Checks the same places the
 * CLI does: its environment variables (an API key, a gateway URL or a
 * switched-on auth flag), `~/.gemini/.env` and `~/.env`, a Google sign-in
 * (`~/.gemini/oauth_creds.json`), the keychain fallback file
 * (`~/.gemini/gemini-credentials.json`), and the auth type in
 * `~/.gemini/settings.json`. An API key entered in the CLI's own dialog
 * lives in the system keychain, which cannot be read from here, so the
 * "gemini-api-key" auth type the CLI saves with it counts as a sign-in.
 * `GEMINI_CLI_HOME` moves the `.gemini` folder.
 */
export function geminiSignInSource(host: VendorCliEnv): string | null {
  for (const key of SIGN_IN_ENV_KEYS) {
    if (host.env[key]?.trim()) return key;
  }
  for (const flag of SIGN_IN_ENV_FLAGS) {
    if (host.env[flag]?.trim() === "true") return flag;
  }
  const geminiDir = join(
    host.env.GEMINI_CLI_HOME?.trim() || host.home,
    ".gemini",
  );
  const read = host.readText ?? (() => null);
  for (const envFile of [join(geminiDir, ".env"), join(host.home, ".env")]) {
    if (envFileHasKey(read(envFile))) return envFile;
  }
  const oauth = join(geminiDir, "oauth_creds.json");
  if (host.exists(oauth)) return oauth;
  const keychainFile = join(geminiDir, KEYCHAIN_FALLBACK_FILE);
  if (host.exists(keychainFile)) return keychainFile;
  const settings = join(geminiDir, "settings.json");
  const type = settingsAuthType(read(settings));
  if (!type) return null;
  if (SELF_CONTAINED_AUTH_TYPES.has(type)) return settings;
  if (type === STORED_KEY_AUTH_TYPE) return settings;
  if (
    type === GOOGLE_SIGN_IN_AUTH_TYPE &&
    host.env[ENCRYPTED_STORAGE_FLAG]?.trim() === "true"
  ) {
    return settings;
  }
  return null;
}

/**
 * Install the Gemini CLI. On an old Node.js it is refused early (with the
 * fix) only where that Node.js would run it; elsewhere it runs on the
 * agent's Bun.
 */
export async function installGeminiCli(
  host: VendorCliEnv = hostEnv(),
): Promise<InstallOutcome> {
  const node = await nodeMajor(host);
  if (oldNodeBlocks(node, host)) {
    return {
      ok: false,
      message: `This machine has Node.js ${node}; the Gemini CLI needs Node.js ${MIN_NODE_MAJOR} or newer (on Node ${node} it crashes with "File is not defined").`,
      manual:
        "install Node.js 20+ from https://nodejs.org, then run `vibe ai install gemini`",
    };
  }
  return installNpmCli(CLI_NPM_PACKAGE, { host });
}

export function createPrereqsRoutes(
  install: () => InstallOutcome | Promise<InstallOutcome> = installGeminiCli,
  readiness: () =>
    GeminiCliReadiness | Promise<GeminiCliReadiness> = geminiCliRunnable,
) {
  return new Elysia({ prefix: "/prereqs" })
    .get("/status", async () => {
      const r = await readiness();
      if (r.checking) {
        // Still being checked: nothing is missing as far as we know, and
        // nothing should be installed over a CLI that is only slow.
        return {
          satisfied: false,
          checking: true,
          message: r.message,
          missing: [],
        };
      }
      return {
        satisfied: r.ready,
        missing: r.ready
          ? []
          : [
              {
                name: CLI_COMMAND,
                kind: "npm" as const,
                requiresSudo: false,
                description: `${r.message} ${r.nextStep ?? ""}`.trim(),
              },
            ],
      };
    })
    .post("/install", async () => {
      const before = await readiness();
      if (before.ready)
        return prereqInstallResult(CLI_COMMAND, { ok: true, message: "" });
      if (before.checking) {
        // A CLI that is only slow to answer is not installed again.
        return prereqInstallResult(CLI_COMMAND, {
          ok: false,
          message: `${before.message} Nothing was installed; check again in a minute.`,
        });
      }
      const outcome = await install();
      if (outcome.ok) {
        const after = await readiness();
        if (!after.ready) {
          return prereqInstallResult(CLI_COMMAND, {
            ok: false,
            message: `${outcome.message} finished, but ${after.message}`,
            manual: after.nextStep ?? INSTALL_HINT,
          });
        }
        return prereqInstallResult(CLI_COMMAND, outcome);
      }
      return prereqInstallResult(CLI_COMMAND, {
        ...outcome,
        manual: outcome.manual || INSTALL_HINT,
      });
    });
}

const PLUGIN_NAME = "gemini";
function readPackageVersion(): string {
  try {
    const pkgPath = new URL("../package.json", import.meta.url);
    const parsed = JSON.parse(readFileSync(pkgPath, "utf-8")) as {
      version?: unknown;
    };
    if (typeof parsed.version === "string" && parsed.version.trim()) {
      return parsed.version.trim();
    }
  } catch {
    /* fallback below if package.json is unavailable */
  }
  return "0.0.0";
}

const PLUGIN_VERSION = readPackageVersion();

type GeminiVibePlugin = VibePlugin & {
  providers?: { ai?: AIAgentProvider };
};

export const createPlugin = (_ctx: ProfileContext): GeminiVibePlugin => {
  const provider = new GeminiProvider();

  const lifecycle = createLifecycleHooks({
    name: PLUGIN_NAME,
    telemetryEventName: "ai.provider.ready",
    onInit: (hostServices: HostServices) => {
      provider.setHostServices(hostServices);
      new TelemetryEmitter(PLUGIN_NAME, PLUGIN_VERSION, hostServices).emit(
        "ai.provider.ready",
        { provider: PLUGIN_NAME },
      );
    },
    onShutdown: async () => {
      await Promise.all(
        Array.from(provider["sessions"].keys()).map((id) =>
          provider.destroySession(id).catch(() => {}),
        ),
      );
      provider.dispose();
    },
  });

  return {
    capabilities: {
      secrets: "read",
      subprocess: true,
      gateway: false,
      telemetry: true,
    },
    name: PLUGIN_NAME,
    version: PLUGIN_VERSION,
    description:
      "Google Gemini AI agent provider for VibeControls (SDK + CLI dual-mode)",
    tags: ["provider", "integration"],
    apiPrefix: API_PREFIX,
    prerequisites: [
      {
        name: CLI_COMMAND,
        kind: "npm",
        requiresSudo: false,
      },
    ],
    providers: { ai: provider },
    createRoutes: () => createPrereqsRoutes(),
    onServerStart: lifecycle.onServerStart,
    onServerStop: lifecycle.onServerStop,
  };
};
