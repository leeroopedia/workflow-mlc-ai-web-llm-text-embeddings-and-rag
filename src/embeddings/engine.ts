/**
 * Engine initialization for embedding and multi-model (RAG) use cases.
 *
 * Wraps the WebLLM CreateMLCEngine factory to provide a simple interface
 * for loading embedding models alone or alongside an LLM for RAG.
 */

import * as webllm from "@mlc-ai/web-llm";
import { DEFAULTS } from "../../config/models";

/** Callback type for reporting model loading progress. */
export type ProgressCallback = (report: webllm.InitProgressReport) => void;

/**
 * Create an MLCEngine loaded with a single embedding model.
 *
 * @param modelId - The embedding model ID from the WebLLM registry.
 *                  Defaults to the Snowflake Arctic Embed M (batch size 4).
 * @param onProgress - Optional callback invoked during model download/loading.
 * @returns A promise that resolves to an initialized MLCEngine.
 *
 * @example
 * ```ts
 * const engine = await createEmbeddingEngine();
 * const response = await engine.embeddings.create({ input: ["Hello world"] });
 * console.log(response.data[0].embedding);
 * ```
 */
export async function createEmbeddingEngine(
  modelId: string = DEFAULTS.embeddingModel,
  onProgress?: ProgressCallback,
): Promise<webllm.MLCEngineInterface> {
  const engine = await webllm.CreateMLCEngine(modelId, {
    initProgressCallback: onProgress,
    logLevel: "INFO",
  });
  return engine;
}

/**
 * Create an MLCEngine loaded with both an embedding model and an LLM.
 * This is required for RAG pipelines that need to generate embeddings
 * for retrieval and then use an LLM for answer generation.
 *
 * @param embeddingModelId - The embedding model ID.
 * @param llmModelId - The LLM model ID for text generation.
 * @param onProgress - Optional callback invoked during model download/loading.
 * @returns A promise that resolves to an initialized multi-model MLCEngine.
 *
 * @example
 * ```ts
 * const engine = await createRagEngine();
 * // Use embedding model for retrieval
 * const embeddings = await engine.embeddings.create({
 *   input: ["query text"],
 *   model: "snowflake-arctic-embed-m-q0f32-MLC-b4",
 * });
 * // Use LLM for generation
 * const reply = await engine.chat.completions.create({
 *   messages: [{ role: "user", content: "..." }],
 *   model: "gemma-2-2b-it-q4f32_1-MLC-1k",
 * });
 * ```
 */
export async function createRagEngine(
  embeddingModelId: string = DEFAULTS.embeddingModel,
  llmModelId: string = DEFAULTS.llmModel,
  onProgress?: ProgressCallback,
): Promise<webllm.MLCEngineInterface> {
  const engine = await webllm.CreateMLCEngine(
    [embeddingModelId, llmModelId],
    {
      initProgressCallback: onProgress,
      logLevel: "INFO",
    },
  );
  return engine;
}
