/**
 * LangChain.js adapter for WebLLM embeddings.
 *
 * Implements the LangChain EmbeddingsInterface to allow WebLLM's embedding
 * engine to be used with LangChain vector stores, retrievers, and chains.
 */

import type * as webllm from "@mlc-ai/web-llm";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";

/**
 * Wraps a WebLLM engine as a LangChain EmbeddingsInterface.
 *
 * This adapter enables using WebLLM's in-browser embedding models with
 * LangChain.js components such as MemoryVectorStore, Chroma, and other
 * vector stores that accept an EmbeddingsInterface.
 *
 * @example
 * ```ts
 * import { MemoryVectorStore } from "langchain/vectorstores/memory";
 *
 * const engine = await createEmbeddingEngine();
 * const embeddings = new WebLLMEmbeddings(engine, modelId);
 * const vectorStore = await MemoryVectorStore.fromTexts(
 *   ["document 1", "document 2"],
 *   [{ id: 1 }, { id: 2 }],
 *   embeddings,
 * );
 * const results = await vectorStore.similaritySearch("query", 1);
 * ```
 */
export class WebLLMEmbeddings implements EmbeddingsInterface {
  private engine: webllm.MLCEngineInterface;
  private modelId: string;

  /**
   * @param engine - An initialized MLCEngine with an embedding model loaded.
   * @param modelId - The embedding model ID. Required when multiple models
   *                  are loaded in the engine.
   */
  constructor(engine: webllm.MLCEngineInterface, modelId: string) {
    this.engine = engine;
    this.modelId = modelId;
  }

  /**
   * Embed multiple texts using the WebLLM engine.
   *
   * @param texts - Array of texts to embed.
   * @returns Array of embedding vectors.
   */
  private async _embed(texts: string[]): Promise<number[][]> {
    const reply = await this.engine.embeddings.create({
      input: texts,
      model: this.modelId,
    });
    const result: number[][] = [];
    for (let i = 0; i < texts.length; i++) {
      result.push(reply.data[i].embedding);
    }
    return result;
  }

  /**
   * Embed a single query string.
   * Required by LangChain's EmbeddingsInterface.
   *
   * @param document - The query text to embed.
   * @returns The embedding vector.
   */
  async embedQuery(document: string): Promise<number[]> {
    return this._embed([document]).then((embeddings) => embeddings[0]);
  }

  /**
   * Embed multiple documents.
   * Required by LangChain's EmbeddingsInterface.
   *
   * @param documents - Array of document texts to embed.
   * @returns Array of embedding vectors.
   */
  async embedDocuments(documents: string[]): Promise<number[][]> {
    return this._embed(documents);
  }
}
