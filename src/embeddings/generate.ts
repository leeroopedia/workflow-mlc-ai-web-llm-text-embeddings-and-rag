/**
 * Embedding generation using the WebLLM engine.
 *
 * Provides a high-level interface for generating embeddings via the
 * OpenAI-compatible embeddings.create() API.
 */

import type * as webllm from "@mlc-ai/web-llm";

/** Result of an embedding operation with vectors and usage stats. */
export interface EmbeddingResult {
  /** The embedding vectors, one per input. */
  vectors: number[][];
  /** Number of tokens processed. */
  totalTokens: number;
  /** Tokens processed per second during embedding. */
  tokensPerSecond: number;
}

/**
 * Generate embeddings for one or more text inputs.
 *
 * @param engine - An initialized MLCEngine with an embedding model loaded.
 * @param inputs - A single string or array of strings to embed.
 * @param modelId - The embedding model ID. Required when multiple models
 *                  are loaded in the engine (e.g., for RAG).
 * @returns The embedding vectors and usage statistics.
 *
 * @example
 * ```ts
 * const engine = await createEmbeddingEngine();
 * const result = await generateEmbeddings(engine, [
 *   "[CLS] The Data Cloud! [SEP]",
 *   "[CLS] Mexico City of Course! [SEP]",
 * ]);
 * console.log(result.vectors.length); // 2
 * console.log(result.vectors[0].length); // embedding dimension
 * ```
 */
export async function generateEmbeddings(
  engine: webllm.MLCEngineInterface,
  inputs: string | string[],
  modelId?: string,
): Promise<EmbeddingResult> {
  const input = typeof inputs === "string" ? [inputs] : inputs;

  const response = await engine.embeddings.create({
    input,
    ...(modelId ? { model: modelId } : {}),
  });

  const vectors: number[][] = [];
  for (let i = 0; i < response.data.length; i++) {
    vectors.push(response.data[i].embedding);
  }

  return {
    vectors,
    totalTokens: response.usage.total_tokens,
    tokensPerSecond: response.usage.extra.prefill_tokens_per_s,
  };
}
