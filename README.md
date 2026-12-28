# @vibecontrols/vibe-plugin-ai-gemini

<!-- VIBECONTROLS_OSS_BODY_START -->

> Google Gemini CLI and SDK provider — Gemini 2.5 Flash (default), Gemini 2.5 Pro and Gemini 2.0 Flash, with your Gemini API key or Google sign-in.

## Install

```bash
vibe plugin install @vibecontrols/vibe-plugin-ai-gemini
```

Or install the npm package directly into an existing project that hosts the VibeControls agent:

```bash
bun add @vibecontrols/vibe-plugin-ai-gemini
# or
npm install @vibecontrols/vibe-plugin-ai-gemini
```

## How it works

AI **providers** implement the `AIProvider` contract from `@vibecontrols/vibe-plugin-ai` (meta). Once installed and registered, the agent can route prompts, hooks and MCP requests through this provider alongside any others you have configured. The meta plugin handles fan-out, provider selection and capability negotiation.

This package is a **provider** registered against the `@vibecontrols/vibe-plugin-ai` meta plugin. Install the meta plugin first; this provider plugs into it.

## Privacy of prompts in CLI mode

In CLI mode the plugin hands the prompt, including the conversation context from the second message on, to the Gemini CLI on standard input. It never puts the prompt on the command line, so other users of the same machine cannot read it in the process list (`ps`, `/proc/<pid>/cmdline`). The CLI reads up to 8 MB of input this way.

The Gemini CLI waits only one second for that input. On a very busy machine its own start-up can take longer, and it then ends with "No input provided via stdin" before it contacts Google or runs any tool. The plugin starts such a run again, up to three times; if every start misses the input, the chat says that the agent's machine was too busy, so you can send the message again.

The plugin hands the CLI exactly one key variable: `GEMINI_API_KEY`, or `GOOGLE_API_KEY` when you use Vertex AI (`GOOGLE_GENAI_USE_VERTEXAI=true`). A refused key is reported as one sentence with the next step, without the CLI's stack trace or local paths.

One limitation remains in the CLI itself: when you turn on the Gemini CLI's own sandbox (`GEMINI_SANDBOX` or the `sandbox` setting), the CLI passes the input to the sandbox process as a `--prompt` argument. The plugin never turns the sandbox on.

## Folder trust and Stop

The plugin trusts a folder for the Gemini CLI (`--skip-trust`) only when you chose that folder as the session's working folder. Without a chosen folder the CLI runs in the agent's own directory, which is not trusted for you: its project settings, `.env` file, MCP servers and hooks stay off, and when the CLI's folder trust is turned on it refuses the run and the error tells you to choose a working folder.

Stop in the app, deleting the session and stopping or reloading the plugin end the running request: the Gemini CLI process is stopped (SIGTERM, then SIGKILL after five seconds), and an API request is aborted. A stopped request is not counted in the session's usage.

## Models

With a Gemini API key, the model picker shows the chat models that key can
use, read from the Gemini API (`models.list`) and reused for ten minutes.
Image, speech, live and embedding models are left out, since a chat session
cannot use them. Without a key (CLI sign-in with Google), or when that request
fails, it shows a short built-in list: Gemini Helium (the default), Gemini
Carbon, Gemini Neon, Gemini 3.8 Flash and Gemini 3.5 Flash-Lite. The codes and
prices come from Google's [model list](https://aistudio.google.com/docs/models)
and [pricing](https://aistudio.google.com/docs/pricing) pages. Gemini 2.5
Flash and 2.5 Pro are deprecated there and Gemini 2.0 Flash is shut down, so
they are no longer offered.

## Upstream

- **Gemini CLI** — <https://github.com/google-gemini/gemini-cli>

## More

- npm: <https://www.npmjs.com/package/@vibecontrols/vibe-plugin-ai-gemini>
- Source: <https://github.com/BurdenOff/vibe-plugin-ai-gemini>
- Plugin contract / SDK: <https://github.com/BurdenOff/vibecontrols-plugin-sdk>
- Plugin catalogue: <https://vibecontrols.com/plugins/ai-gemini>

<!-- VIBECONTROLS_OSS_BODY_END -->

<!-- VIBECONTROLS_OSS_FOOTER_START -->

---

## About VibeControls

**VibeControls** is the agentic engineering mission control for AI-native teams. Vibe-plugins extend the VibeControls agent with new providers, tools, sessions, tunnels, storage backends, and security stages.

- Website: <https://vibecontrols.com>
- Documentation: <https://docs.vibecontrols.com>
- Plugin SDK: <https://github.com/BurdenOff/vibecontrols-plugin-sdk>
- All plugins: <https://github.com/BurdenOff?q=vibe-plugin-&type=all>

## Credits

This plugin builds on the following upstream open-source projects. All trademarks and copyrights remain with their respective owners.

- **Gemini CLI** — <https://github.com/google-gemini/gemini-cli>

## License

Released under the [MIT License](./LICENSE).

Copyright (c) 2026 Burdenoff Consultancy Services Private Limited, Algoshred Technologies Private Limited, and all its sister companies.

Maintainer: **Vignesh T.V** — <https://github.com/tvvignesh>

**Note**: this plugin is open source under MIT. The `@vibecontrols/agent` runtime that loads and orchestrates plugins is **closed source** and proprietary to Burdenoff Consultancy Services Pvt. Ltd. If you want a fully self-hostable agent, please open an issue or contact the maintainer.

<!-- VIBECONTROLS_OSS_FOOTER_END -->
