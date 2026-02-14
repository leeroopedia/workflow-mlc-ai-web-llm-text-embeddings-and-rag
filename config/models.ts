/**
 * Model configuration for embedding and LLM models used in this workflow.
 *
 * Embedding models produce fixed-dimension vector representations of text.
 * The batch size suffix (e.g., "-b4") indicates the maximum number of inputs
 * that can be processed in a single forward pass. Larger batch sizes consume
 * more memory but process multiple inputs faster.
 */

/** Available embedding models from the WebLLM registry. */
export const EMBEDDING_MODELS = {
  /** Snowflake Arctic Embed M — good balance of quality and speed, batch size 4. */
  ARCTIC_EMBED_M_B4: "snowflake-arctic-embed-m-q0f32-MLC-b4",
  /** Snowflake Arctic Embed M — larger batch for bulk operations, batch size 32. */
  ARCTIC_EMBED_M_B32: "snowflake-arctic-embed-m-q0f32-MLC-b32",
  /** Snowflake Arctic Embed M v1.5 — improved model, batch size 4. */
  ARCTIC_EMBED_M_V15_B4: "snowflake-arctic-embed-m-v1.5-q0f32-MLC",
} as const;

/** Available LLM models for the generation step in RAG pipelines. */
export const LLM_MODELS = {
  /** Gemma 2 2B — compact model suitable for RAG generation, 1k context. */
  GEMMA_2_2B_1K: "gemma-2-2b-it-q4f32_1-MLC-1k",
  /** Llama 3.2 1B — lightweight model for fast generation. */
  LLAMA_3_2_1B: "Llama-3.2-1B-Instruct-q4f32_1-MLC",
} as const;

/** Default model selections. */
export const DEFAULTS = {
  embeddingModel: EMBEDDING_MODELS.ARCTIC_EMBED_M_B4,
  llmModel: LLM_MODELS.GEMMA_2_2B_1K,
} as const;

/**
 * Query prefix required by Snowflake Arctic Embed models for asymmetric retrieval.
 * Documents do not need a prefix, but queries must include this prefix to
 * produce embeddings optimized for retrieval.
 */
export const SNOWFLAKE_QUERY_PREFIX =
  "Represent this sentence for searching relevant passages: ";
