/**
 * RAG (Retrieval-Augmented Generation) pipeline using WebLLM.
 *
 * Combines the embedding model for document retrieval with an LLM for
 * answer generation, all running client-side in the browser via WebGPU.
 */

import type * as webllm from "@mlc-ai/web-llm";
import { generateEmbeddings } from "../embeddings/generate";
import { formatDocument, formatQuery } from "../embeddings/format";
import { rankBySimilarity, type ScoredDocument } from "../search/similarity";

/** A document in the RAG corpus. */
export interface RagDocument {
  /** The document content text. */
  content: string;
  /** Optional metadata associated with the document. */
  metadata?: Record<string, unknown>;
}

/** Result of a RAG query. */
export interface RagResult {
  /** The LLM-generated answer grounded in retrieved context. */
  answer: string;
  /** The documents retrieved as context for the answer. */
  retrievedDocuments: ScoredDocument[];
}

/**
 * In-browser RAG pipeline that uses WebLLM for both retrieval and generation.
 *
 * @example
 * ```ts
 * const engine = await createRagEngine();
 * const pipeline = new RagPipeline(engine, embeddingModelId, llmModelId);
 *
 * await pipeline.addDocuments([
 *   { content: "Mitochondria is the powerhouse of the cell." },
 *   { content: "The Eiffel Tower is in Paris, France." },
 * ]);
 *
 * const result = await pipeline.query("What is the powerhouse of the cell?");
 * console.log(result.answer);
 * ```
 */
export class RagPipeline {
  private engine: webllm.MLCEngineInterface;
  private embeddingModelId: string;
  private llmModelId: string;
  private documents: RagDocument[] = [];
  private documentVectors: number[][] = [];
  private topK: number;

  /**
   * @param engine - An MLCEngine with both embedding and LLM models loaded.
   * @param embeddingModelId - The ID of the loaded embedding model.
   * @param llmModelId - The ID of the loaded LLM model.
   * @param topK - Number of documents to retrieve per query. Defaults to 3.
   */
  constructor(
    engine: webllm.MLCEngineInterface,
    embeddingModelId: string,
    llmModelId: string,
    topK: number = 3,
  ) {
    this.engine = engine;
    this.embeddingModelId = embeddingModelId;
    this.llmModelId = llmModelId;
    this.topK = topK;
  }

  /**
   * Add documents to the RAG corpus. Each document is embedded and stored
   * for later retrieval.
   *
   * @param documents - Array of documents to add.
   */
  async addDocuments(documents: RagDocument[]): Promise<void> {
    const formattedTexts = documents.map((doc) => formatDocument(doc.content));
    const result = await generateEmbeddings(
      this.engine,
      formattedTexts,
      this.embeddingModelId,
    );

    this.documents.push(...documents);
    this.documentVectors.push(...result.vectors);
  }

  /**
   * Query the RAG pipeline. Retrieves relevant documents using the embedding
   * model, then generates an answer using the LLM.
   *
   * @param question - The user's question.
   * @param topK - Override the default number of documents to retrieve.
   * @returns The generated answer and retrieved context documents.
   */
  async query(question: string, topK?: number): Promise<RagResult> {
    const k = topK ?? this.topK;

    // 1. Embed the query
    const formattedQuery = formatQuery(question);
    const queryResult = await generateEmbeddings(
      this.engine,
      [formattedQuery],
      this.embeddingModelId,
    );
    const queryVector = queryResult.vectors[0];

    // 2. Retrieve relevant documents
    const documentTexts = this.documents.map((doc) => doc.content);
    const retrievedDocuments = rankBySimilarity(
      queryVector,
      this.documentVectors,
      documentTexts,
      k,
    );

    // 3. Build context-augmented prompt
    const context = retrievedDocuments
      .map((doc) => doc.text)
      .join("\n\n");

    const prompt = `Answer the question based only on the following context:\n${context}\n\nQuestion: ${question}`;

    // 4. Generate answer with LLM
    const reply = await this.engine.chat.completions.create({
      messages: [{ role: "user", content: prompt }],
      model: this.llmModelId,
    });

    const answer = reply.choices[0].message.content ?? "";

    return { answer, retrievedDocuments };
  }

  /** Get the number of documents currently in the corpus. */
  get documentCount(): number {
    return this.documents.length;
  }
}
