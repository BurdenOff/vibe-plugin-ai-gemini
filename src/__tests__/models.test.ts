/**
 * BOFF-25808: the model list comes from the Gemini API when a key is set,
 * with a short fallback checked against Google's docs; image, speech and
 * live models are never offered for chat.
 */
import { describe, expect, it } from "bun:test";

const { fetchGeminiModels, geminiModelPrice, geminiModelsFromApi } =
  await import("../index.js");

const entries = [
  {
    name: "models/gemini-helium",
    displayName: "Gemini Helium",
    inputTokenLimit: 1_048_576,
    outputTokenLimit: 65_536,
    supportedActions: ["generateContent", "countTokens"],
  },
  {
    name: "models/gemini-3.1-flash-image",
    displayName: "Nano Banana 2",
    supportedActions: ["generateContent"],
  },
  {
    name: "models/gemini-3.8-flash-tts",
    supportedActions: ["generateContent"],
  },
  { name: "models/gemini-4-live", supportedActions: ["bidiGenerateContent"] },
  { name: "models/gemini-embedding-2", supportedActions: ["embedContent"] },
  { name: "models/imagen-5", supportedActions: ["predict"] },
  {
    name: "models/gemini-omni-1.2-flash",
    supportedActions: ["generateContent"],
  },
  { name: "models/gemini-future-9", supportedActions: ["generateContent"] },
  { name: "models/gemini-helium", supportedActions: ["generateContent"] },
];

describe("geminiModelsFromApi", () => {
  it("keeps chat models only and fills prices from the table", () => {
    const models = geminiModelsFromApi(entries);
    expect(models.map((m) => m.id)).toEqual([
      "gemini-helium",
      "gemini-future-9",
    ]);
    expect(models[0]).toMatchObject({
      name: "Gemini Helium",
      provider: "gemini",
      contextWindow: 1_048_576,
      maxOutputTokens: 65_536,
      inputPricePerMToken: 1.5,
      outputPricePerMToken: 7.5,
    });
    expect(models[1]!.name).toBe("gemini-future-9");
    expect(models[1]!.inputPricePerMToken).toBe(0);
  });
});

describe("fetchGeminiModels", () => {
  function lister(list: unknown[] | Error) {
    return () => ({
      models: {
        list: async () => {
          if (list instanceof Error) throw list;
          return (async function* () {
            yield* list as never[];
          })();
        },
      },
    });
  }

  it("lists the key's chat models", async () => {
    const models = await fetchGeminiModels("k", lister(entries));
    expect(models.map((m) => m.id)).toContain("gemini-helium");
  });

  it("throws when the API fails or lists no chat models", async () => {
    await expect(
      fetchGeminiModels("k", lister(new Error("API key not valid"))),
    ).rejects.toThrow("API key not valid");
    await expect(
      fetchGeminiModels(
        "k",
        lister([{ name: "models/gemini-3.1-flash-image" }]),
      ),
    ).rejects.toThrow("no chat models");
  });
});

describe("geminiModelPrice", () => {
  it("knows the current models, with or without the models/ prefix", () => {
    expect(geminiModelPrice("gemini-4-carbon")).toEqual([4, 20]);
    expect(geminiModelPrice("models/gemini-3.5-flash-lite")).toEqual([
      0.3, 2.5,
    ]);
    expect(geminiModelPrice("gemini-2.0-flash")).toBeUndefined();
  });
});

describe("provider.listModels without a key", () => {
  it("returns the fallback list, with no retired or image models", async () => {
    const saved = {
      g: process.env.GEMINI_API_KEY,
      o: process.env.GOOGLE_API_KEY,
    };
    delete process.env.GEMINI_API_KEY;
    delete process.env.GOOGLE_API_KEY;
    try {
      const { createPlugin } = await import("../index.js");
      const provider = createPlugin({ name: "t", dataDir: "/tmp" }).providers!
        .ai! as unknown as { listModels(): Promise<Array<{ id: string }>> };
      const ids = (await provider.listModels()).map((m) => m.id);
      expect(ids).toEqual([
        "gemini-helium",
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
      ]);
      expect(ids.some((id) => /2\.0|2\.5|image|tts|live/.test(id))).toBe(false);
    } finally {
      if (saved.g !== undefined) process.env.GEMINI_API_KEY = saved.g;
      if (saved.o !== undefined) process.env.GOOGLE_API_KEY = saved.o;
    }
  });
});
