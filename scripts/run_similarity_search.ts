/**
 * Semantic similarity search using WebLLM embeddings with LangChain.js.
 *
 * This script demonstrates using the LangChain adapter to:
 * 1. Load an embedding model
 * 2. Create a MemoryVectorStore from documents
 * 3. Perform similarity search against queries
 *
 * Usage: Open public/similarity.html in a WebGPU-capable browser.
 */

import { MemoryVectorStore } from "langchain/vectorstores/memory";
import type { Document } from "@langchain/core/documents";
import { createEmbeddingEngine, formatDocuments, formatQueries } from "../src/embeddings";
import { WebLLMEmbeddings } from "../src/langchain_integration";
import { DEFAULTS } from "../config/models";

function setLabel(id: string, text: string): void {
  const label = document.getElementById(id);
  if (label) label.innerText = text;
}

export async function runSimilaritySearch(): Promise<void> {
  console.log("=== Semantic Similarity Search Demo ===\n");

  // Step 1: Create engine and LangChain adapter
  setLabel("status-label", "Loading embedding model...");

  const engine = await createEmbeddingEngine(
    DEFAULTS.embeddingModel,
    (report) => {
      setLabel("status-label", report.text);
      console.log(`Loading: ${report.text}`);
    },
  );

  const embeddings = new WebLLMEmbeddings(engine, DEFAULTS.embeddingModel);

  // Step 2: Build vector store with sample documents
  setLabel("status-label", "Building vector store...");

  const rawDocuments = ["The Data Cloud!", "Mexico City of Course!"];
  const formattedDocuments = formatDocuments(rawDocuments);

  const vectorStore = await MemoryVectorStore.fromExistingIndex(embeddings);

  const documents: Document[] = formattedDocuments.map((text, i) => ({
    pageContent: text,
    metadata: { original: rawDocuments[i], index: i },
  }));

  await vectorStore.addDocuments(documents);
  console.log(`Added ${documents.length} documents to vector store.\n`);

  // Step 3: Run similarity searches
  setLabel("status-label", "Running similarity searches...");

  const rawQueries = ["What is Snowflake?", "Where can I get the best tacos?"];
  const formattedQueries = formatQueries(rawQueries);

  let output = "Search Results:\n\n";
  for (let i = 0; i < rawQueries.length; i++) {
    console.log(`Query: "${rawQueries[i]}"`);
    output += `Query: "${rawQueries[i]}"\n`;

    const results = await vectorStore.similaritySearch(formattedQueries[i], 1);
    for (const doc of results) {
      const line = `  → Best match: "${doc.metadata.original}"`;
      console.log(line);
      output += line + "\n";
    }
    output += "\n";
  }

  setLabel("status-label", "Done!");
  setLabel("output-label", output);
}

runSimilaritySearch();
