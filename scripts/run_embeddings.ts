/**
 * Generate text embeddings and compute similarity scores.
 *
 * This script demonstrates the core embedding workflow:
 * 1. Load an embedding model via WebLLM
 * 2. Format documents and queries for the model
 * 3. Generate embedding vectors
 * 4. Compute cosine similarity between queries and documents
 *
 * Usage: Open public/embeddings.html in a WebGPU-capable browser.
 */

import {
  createEmbeddingEngine,
  formatDocuments,
  formatQueries,
  generateEmbeddings,
} from "../src/embeddings";
import { cosineSimilarity } from "../src/search";
import { DEFAULTS } from "../config/models";

function setLabel(id: string, text: string): void {
  const label = document.getElementById(id);
  if (label) label.innerText = text;
}

export async function runEmbeddings(): Promise<void> {
  console.log("=== WebLLM Text Embeddings Demo ===\n");

  // Step 1: Create the embedding engine
  setLabel("status-label", "Loading embedding model...");
  console.log(`Loading model: ${DEFAULTS.embeddingModel}`);

  const engine = await createEmbeddingEngine(
    DEFAULTS.embeddingModel,
    (report) => {
      setLabel("status-label", report.text);
      console.log(`Loading: ${report.text}`);
    },
  );

  setLabel("status-label", "Model loaded. Generating embeddings...");

  // Step 2: Prepare sample documents and queries
  const rawDocuments = ["The Data Cloud!", "Mexico City of Course!"];
  const rawQueries = ["What is Snowflake?", "Where can I get the best tacos?"];

  const documents = formatDocuments(rawDocuments);
  const queries = formatQueries(rawQueries);

  console.log("Formatted documents:", documents);
  console.log("Formatted queries:", queries);

  // Step 3: Generate embeddings
  const docResult = await generateEmbeddings(engine, documents);
  console.log(`Document embeddings: ${docResult.vectors.length} vectors`);
  console.log(`Tokens processed: ${docResult.totalTokens}`);
  console.log(`Speed: ${docResult.tokensPerSecond.toFixed(1)} tokens/s\n`);

  const queryResult = await generateEmbeddings(engine, queries);
  console.log(`Query embeddings: ${queryResult.vectors.length} vectors`);

  // Step 4: Compute and display similarity scores
  let output = "Similarity Scores:\n\n";
  for (let i = 0; i < rawQueries.length; i++) {
    console.log(`\nQuery: "${rawQueries[i]}"`);
    output += `Query: "${rawQueries[i]}"\n`;
    for (let j = 0; j < rawDocuments.length; j++) {
      const score = cosineSimilarity(
        queryResult.vectors[i],
        docResult.vectors[j],
      );
      const line = `  → "${rawDocuments[j]}": ${score.toFixed(4)}`;
      console.log(line);
      output += line + "\n";
    }
    output += "\n";
  }

  setLabel("status-label", "Done!");
  setLabel("output-label", output);
}

runEmbeddings();
