/**
 * Embedding module — engine initialization, input formatting, and vector generation.
 */

export { createEmbeddingEngine, createRagEngine } from "./engine";
export type { ProgressCallback } from "./engine";
export { formatDocument, formatQuery, formatDocuments, formatQueries } from "./format";
export { generateEmbeddings } from "./generate";
export type { EmbeddingResult } from "./generate";
