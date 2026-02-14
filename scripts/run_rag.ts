/**
 * Full RAG (Retrieval-Augmented Generation) pipeline using WebLLM.
 *
 * This script demonstrates the complete RAG workflow:
 * 1. Load both an embedding model and an LLM into a single engine
 * 2. Add documents to the RAG pipeline
 * 3. Query the pipeline — it retrieves relevant context and generates an answer
 *
 * Both models run entirely in the browser via WebGPU.
 *
 * Usage: Open public/rag.html in a WebGPU-capable browser.
 */

import { createRagEngine } from "../src/embeddings";
import { RagPipeline } from "../src/rag";
import { DEFAULTS } from "../config/models";

function setLabel(id: string, text: string): void {
  const label = document.getElementById(id);
  if (label) label.innerText = text;
}

export async function runRag(): Promise<void> {
  console.log("=== WebLLM RAG Pipeline Demo ===\n");

  // Step 1: Create multi-model engine (embedding + LLM)
  setLabel("status-label", "Loading models (this may take a moment)...");
  console.log(`Embedding model: ${DEFAULTS.embeddingModel}`);
  console.log(`LLM model: ${DEFAULTS.llmModel}\n`);

  const engine = await createRagEngine(
    DEFAULTS.embeddingModel,
    DEFAULTS.llmModel,
    (report) => {
      setLabel("status-label", report.text);
      console.log(`Loading: ${report.text}`);
    },
  );

  // Step 2: Build RAG pipeline with sample documents
  setLabel("status-label", "Building document index...");

  const pipeline = new RagPipeline(
    engine,
    DEFAULTS.embeddingModel,
    DEFAULTS.llmModel,
    3,
  );

  await pipeline.addDocuments([
    { content: "Mitochondria is the powerhouse of the cell." },
    { content: "The Eiffel Tower was completed in 1889 for the World's Fair in Paris." },
    { content: "Python is a popular programming language created by Guido van Rossum." },
    { content: "The Pacific Ocean is the largest and deepest ocean on Earth." },
    { content: "DNA carries the genetic instructions for all living organisms." },
  ]);

  console.log(`Indexed ${pipeline.documentCount} documents.\n`);

  // Step 3: Query the RAG pipeline
  const questions = [
    "What is the powerhouse of the cell?",
    "When was the Eiffel Tower built?",
    "What does DNA carry?",
  ];

  let output = "RAG Results:\n\n";
  for (const question of questions) {
    setLabel("status-label", `Answering: "${question}"`);
    console.log(`Question: ${question}`);

    const result = await pipeline.query(question);

    console.log(`Answer: ${result.answer}`);
    console.log(`Retrieved ${result.retrievedDocuments.length} documents:`);
    result.retrievedDocuments.forEach((doc) => {
      console.log(`  [${doc.score.toFixed(4)}] ${doc.text}`);
    });
    console.log();

    output += `Q: ${question}\n`;
    output += `A: ${result.answer}\n`;
    output += `Context: ${result.retrievedDocuments.map((d) => d.text).join(" | ")}\n\n`;
  }

  setLabel("status-label", "Done!");
  setLabel("output-label", output);
}

runRag();
