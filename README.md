# WebLLM Text Embeddings & RAG

> Generate text embeddings and run retrieval-augmented generation pipelines entirely in the browser using WebGPU-accelerated models — no server required.

## Overview

### What is this?

This project demonstrates how to compute text embeddings and build RAG (Retrieval-Augmented Generation) pipelines that run completely in a web browser. It uses [MLC AI's WebLLM](https://github.com/mlc-ai/web-llm) library to load and run embedding models and LLMs directly on the user's GPU via WebGPU, with an OpenAI-compatible API.

### Why use this?

Traditional embedding and RAG pipelines require a backend server with GPU access, which introduces latency, costs, and privacy concerns since user data must leave the device. This workflow runs everything client-side:

- **Privacy**: Documents never leave the user's browser
- **Offline-capable**: Works without network access after initial model download
- **Zero infrastructure**: No GPU servers or API keys to manage
- **Low latency**: No network round-trips for inference

### When to use this?

Use this when you need semantic understanding in the browser:

- Privacy-sensitive applications where documents should not leave the device
- Offline-capable applications that need semantic search
- Prototyping RAG pipelines without setting up backend infrastructure
- Client-side document similarity, clustering, or classification

**Example use cases:**
- In-browser semantic search over personal notes or documents
- Privacy-preserving customer support chatbot with knowledge base retrieval
- Offline-capable Q&A system for field workers
- Client-side document deduplication and clustering

---

## Quick Start

### Prerequisites

- **Browser**: Chrome 113+ or Edge 113+ (WebGPU required)
- **Node.js**: 18+
- **GPU**: Any GPU with WebGPU support (most modern GPUs)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mlc-ai-web-llm-text-embeddings-and-rag.git
cd workflow-mlc-ai-web-llm-text-embeddings-and-rag
npm install
```

### Basic Usage

```bash
# Run the embeddings demo
npm run start:embeddings

# Run the similarity search demo (with LangChain.js)
npm run start:similarity

# Run the full RAG pipeline demo
npm run start:rag

# Run all demos (landing page with links)
npm start
```

Open the URL shown in the terminal (e.g., `http://localhost:8885`) in a WebGPU-capable browser. The first run will download model weights (~100MB for the embedding model), which are cached in the browser for subsequent runs.

---

## Project Structure

```
workflow-mlc-ai-web-llm-text-embeddings-and-rag/
├── README.md
├── package.json
├── tsconfig.json
├── config/
│   └── models.ts               # Model IDs, defaults, and query prefixes
├── src/
│   ├── embeddings/
│   │   ├── index.ts            # Public API for embedding module
│   │   ├── engine.ts           # Engine initialization (single & multi-model)
│   │   ├── format.ts           # Input formatting (CLS/SEP tokens, query prefix)
│   │   └── generate.ts         # Embedding vector generation
│   ├── search/
│   │   ├── index.ts            # Public API for search module
│   │   └── similarity.ts       # Cosine similarity & document ranking
│   ├── rag/
│   │   ├── index.ts            # Public API for RAG module
│   │   └── pipeline.ts         # RAG pipeline (retrieve + generate)
│   └── langchain_integration/
│       ├── index.ts            # Public API for LangChain adapter
│       └── embeddings_adapter.ts  # EmbeddingsInterface adapter for LangChain.js
├── scripts/
│   ├── run_embeddings.ts       # Demo: generate embeddings & compute similarity
│   ├── run_similarity_search.ts # Demo: LangChain vector store similarity search
│   └── run_rag.ts              # Demo: full RAG pipeline
├── public/
│   ├── index.html              # Landing page with links to all demos
│   ├── embeddings.html         # Embeddings demo page
│   ├── similarity.html         # Similarity search demo page
│   └── rag.html                # RAG pipeline demo page
└── .gitignore
```

**Why this structure?**

The workflow has three distinct concerns — embedding generation, similarity search, and RAG orchestration — plus a LangChain integration layer. Each concern is in its own module under `src/`, making it easy to use just the parts you need. Scripts in `scripts/` serve as both runnable demos and usage documentation. Config is separated so model selections can be changed without touching application code.

---

## Configuration

Model selections and formatting options are centralized in `config/models.ts`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `DEFAULTS.embeddingModel` | Embedding model used for vector generation | `snowflake-arctic-embed-m-q0f32-MLC-b4` |
| `DEFAULTS.llmModel` | LLM used for answer generation in RAG | `gemma-2-2b-it-q4f32_1-MLC-1k` |
| `SNOWFLAKE_QUERY_PREFIX` | Prefix prepended to queries for asymmetric retrieval | `"Represent this sentence for searching relevant passages: "` |

### Embedding Models

| Model ID | Batch Size | Notes |
|----------|------------|-------|
| `snowflake-arctic-embed-m-q0f32-MLC-b4` | 4 | Good for interactive use, lower memory |
| `snowflake-arctic-embed-m-q0f32-MLC-b32` | 32 | Better for bulk embedding, higher memory |
| `snowflake-arctic-embed-m-v1.5-q0f32-MLC` | 4 | Improved v1.5 model |

The batch size suffix (e.g., `-b4`) determines how many inputs are processed in a single GPU forward pass. Inputs exceeding the batch size are automatically processed in multiple passes.

---

## Detailed Usage

### Step 1: Generate Embeddings

```typescript
import { createEmbeddingEngine, formatDocuments, generateEmbeddings } from "./src/embeddings";

const engine = await createEmbeddingEngine();
const docs = formatDocuments(["Hello world", "Goodbye world"]);
const result = await generateEmbeddings(engine, docs);
console.log(result.vectors);    // [[0.1, 0.2, ...], [0.3, 0.4, ...]]
console.log(result.totalTokens); // number of tokens processed
```

### Step 2: Compute Similarity

```typescript
import { cosineSimilarity, rankBySimilarity } from "./src/search";

// Direct similarity
const score = cosineSimilarity(vectorA, vectorB);

// Rank documents by relevance to a query
const ranked = rankBySimilarity(queryVector, docVectors, docTexts, 3);
console.log(ranked[0].text, ranked[0].score);
```

### Step 3: LangChain Integration

```typescript
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { WebLLMEmbeddings } from "./src/langchain_integration";

const embeddings = new WebLLMEmbeddings(engine, modelId);
const store = await MemoryVectorStore.fromTexts(
  ["doc 1", "doc 2"],
  [{ id: 1 }, { id: 2 }],
  embeddings,
);
const results = await store.similaritySearch("query", 1);
```

### Step 4: Full RAG Pipeline

```typescript
import { createRagEngine } from "./src/embeddings";
import { RagPipeline } from "./src/rag";

const engine = await createRagEngine();
const pipeline = new RagPipeline(engine, embeddingModelId, llmModelId);

await pipeline.addDocuments([
  { content: "Mitochondria is the powerhouse of the cell." },
]);

const result = await pipeline.query("What is the powerhouse of the cell?");
console.log(result.answer);
// "The powerhouse of the cell is the mitochondria."
```

### Advanced Options

**Custom model selection:**
```typescript
import { EMBEDDING_MODELS, LLM_MODELS } from "./config/models";

const engine = await createRagEngine(
  EMBEDDING_MODELS.ARCTIC_EMBED_M_B32,  // larger batch for bulk
  LLM_MODELS.LLAMA_3_2_1B,              // different LLM
);
```

**Progress monitoring:**
```typescript
const engine = await createEmbeddingEngine(modelId, (report) => {
  console.log(`${report.text}`);
  // e.g., "Loading model... 45%"
});
```

---

## How It Works

```
┌──────────────────────────────────────────────────────┐
│                    Browser (Client-Side)              │
│                                                      │
│  ┌─────────────┐    ┌──────────────┐    ┌─────────┐ │
│  │  Documents   │───▶│  Embedding   │───▶│ Vector  │ │
│  │  & Queries   │    │  Model (GPU) │    │ Store   │ │
│  └─────────────┘    └──────────────┘    └────┬────┘ │
│                                              │      │
│  ┌─────────────┐    ┌──────────────┐    ┌────▼────┐ │
│  │   Answer     │◀──│  LLM (GPU)   │◀──│Retriever│ │
│  └─────────────┘    └──────────────┘    └─────────┘ │
│                                                      │
│  WebGPU ─────────────────────────────── GPU Memory   │
└──────────────────────────────────────────────────────┘
```

1. **Embedding Model** (Snowflake Arctic Embed) tokenizes input, runs a forward pass on the GPU, applies mean pooling and L2 normalization to produce unit vectors
2. **Similarity Search** computes cosine similarity (dot product on normalized vectors) to find relevant documents
3. **LLM** (Gemma 2 or Llama 3.2) generates a natural language answer grounded in the retrieved context

All models are compiled to WebGPU via [Apache TVM](https://tvm.apache.org/) and loaded through the WebLLM runtime.

---

## References

- [MLC AI WebLLM](https://github.com/mlc-ai/web-llm) — the underlying library for in-browser LLM inference
- [WebLLM Documentation](https://webllm.mlc.ai) — official WebLLM docs
- [Snowflake Arctic Embed](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5) — the embedding model used
- [LangChain.js](https://js.langchain.com/) — JavaScript LLM framework with vector store support
- [WebGPU Specification](https://www.w3.org/TR/webgpu/) — the GPU API powering browser-based inference

---

## License

Apache-2.0 — see the [WebLLM license](https://github.com/mlc-ai/web-llm/blob/main/LICENSE) for the underlying library.
