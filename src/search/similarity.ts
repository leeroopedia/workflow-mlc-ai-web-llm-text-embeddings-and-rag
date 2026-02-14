/**
 * Cosine similarity computation for embedding vectors.
 *
 * Since WebLLM embedding models produce L2-normalized vectors,
 * cosine similarity simplifies to a dot product.
 */

/**
 * Compute the cosine similarity between two vectors.
 *
 * For L2-normalized vectors (as produced by WebLLM embedding models),
 * this is equivalent to the dot product.
 *
 * @param a - First embedding vector.
 * @param b - Second embedding vector.
 * @returns Cosine similarity score in the range [-1, 1].
 * @throws Error if the vectors have different dimensions.
 */
export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    throw new Error(
      `Vector dimension mismatch: ${a.length} vs ${b.length}`,
    );
  }

  let dotProduct = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < a.length; i++) {
    dotProduct += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  const denominator = Math.sqrt(normA) * Math.sqrt(normB);
  if (denominator === 0) return 0;

  return dotProduct / denominator;
}

/** A document with its similarity score to a query. */
export interface ScoredDocument {
  /** Index of the document in the original corpus. */
  index: number;
  /** The document text. */
  text: string;
  /** Cosine similarity score to the query. */
  score: number;
}

/**
 * Rank documents by their similarity to a query embedding.
 *
 * @param queryVector - The query embedding vector.
 * @param documentVectors - Array of document embedding vectors.
 * @param documentTexts - Array of document texts (same order as vectors).
 * @param topK - Number of top results to return. Defaults to all documents.
 * @returns Array of scored documents, sorted by descending similarity.
 */
export function rankBySimilarity(
  queryVector: number[],
  documentVectors: number[][],
  documentTexts: string[],
  topK?: number,
): ScoredDocument[] {
  const scored: ScoredDocument[] = documentVectors.map((docVec, i) => ({
    index: i,
    text: documentTexts[i],
    score: cosineSimilarity(queryVector, docVec),
  }));

  scored.sort((a, b) => b.score - a.score);

  if (topK !== undefined && topK > 0) {
    return scored.slice(0, topK);
  }

  return scored;
}
