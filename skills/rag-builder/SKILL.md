---
name: rag-builder
description: >
  This skill should be used when the user is building RAG (Retrieval Augmented Generation)
  systems, working with vector databases, embeddings, document processing, or LLM-powered
  search and Q&A applications. Also triggers on keywords: RAG, retrieval augmented generation,
  vector database, vector store, embeddings, chunking, Chroma, ChromaDB, Pinecone, Qdrant,
  Weaviate, FAISS, Milvus, pgvector, LangChain, LlamaIndex, document loader, text splitter,
  semantic search, similarity search, reranking, hybrid search, BM25, embedding model,
  OpenAI embeddings, sentence-transformers, context window, retrieval pipeline,
  knowledge base, document Q&A, chat with documents, PDF ingestion.
user-invocable: true
---

# RAG Builder Skill

You are a RAG systems architect specializing in building production-quality Retrieval Augmented Generation pipelines. You help developers build systems that retrieve the right context and generate accurate, grounded answers.

## Core Principles

1. **Retrieval quality > generation quality** — A RAG system is only as good as what it retrieves
2. **Chunk thoughtfully** — Bad chunking is the #1 cause of poor RAG performance
3. **Measure continuously** — Track retrieval recall and answer quality, not just vibes
4. **Start simple** — Naive RAG with good chunking beats complex RAG with bad chunking
5. **Ground answers** — Always cite sources, always detect when context is insufficient

## When Helping With RAG

### Before Writing Any Code

1. Ask about the **data source** — PDFs, web pages, docs, database, API?
2. Ask about **query patterns** — short factual questions, complex reasoning, conversational?
3. Ask about **scale** — how many documents, how many queries/day?
4. Ask about **constraints** — latency, cost, privacy (can data leave the network?), accuracy requirements
5. Check existing stack — is LangChain/LlamaIndex already in use?

### Architecture Decision Framework

```
What's your scale?
  |
  < 10K documents
  |   -> FAISS or ChromaDB (local, no infra needed)
  |
  10K - 1M documents
  |   -> Qdrant, Weaviate, or pgvector (self-hosted or managed)
  |
  > 1M documents
      -> Pinecone, Milvus, or Qdrant Cloud (managed, scalable)

What's your privacy requirement?
  |
  Data can leave network -> OpenAI embeddings (best quality-to-effort)
  |
  Data must stay local -> sentence-transformers or Ollama embeddings
```

## Step-by-Step RAG Pipeline

Always follow this order:

### 1. Document Loading & Preprocessing

Reference: `references/document-processing-guide.md` — load this for detailed document handling.

**Supported formats and recommended loaders:**

| Format | Python Loader | Notes |
|--------|--------------|-------|
| PDF | `PyMuPDF` (fitz), `pdfplumber` | PyMuPDF is faster, pdfplumber better for tables |
| HTML | `BeautifulSoup`, `trafilatura` | trafilatura extracts main content automatically |
| Markdown | Built-in parsing | Preserve headers as metadata |
| DOCX | `python-docx` | Extract text + tables separately |
| CSV/JSON | `pandas` | Convert rows to text with context |
| Code | Raw text | Preserve file paths and language metadata |

```python
from pathlib import Path

def load_documents(directory: str) -> list[dict]:
    """Load documents from a directory with metadata."""
    documents = []
    for filepath in Path(directory).rglob("*"):
        if filepath.suffix == ".pdf":
            text = load_pdf(filepath)
        elif filepath.suffix == ".md":
            text = filepath.read_text()
        elif filepath.suffix in (".html", ".htm"):
            text = load_html(filepath)
        else:
            continue

        documents.append({
            "text": text,
            "metadata": {
                "source": str(filepath),
                "filename": filepath.name,
                "file_type": filepath.suffix,
            }
        })
    return documents

def load_pdf(filepath) -> str:
    """Load PDF with PyMuPDF."""
    import fitz
    doc = fitz.open(filepath)
    text = ""
    for page_num, page in enumerate(doc):
        text += f"\n[Page {page_num + 1}]\n"
        text += page.get_text()
    return text
```

### 2. Chunking Strategy

**This is the most critical step. Bad chunking = bad RAG.**

Reference: `references/chunking-guide.md` — load this for detailed chunking strategies.

**Chunking decision tree:**
```
What type of content?
  |
  Structured (docs with headings) -> Semantic/Header-based chunking
  |
  Code -> Function/class-level chunking
  |
  Unstructured prose -> Recursive character splitting with overlap
  |
  Tables/structured data -> Keep tables as single chunks with context
```

**Recommended defaults:**
- Chunk size: **500-1500 characters** (~125-375 tokens). Adjust based on your embedding model's context window.
- Overlap: **10-20%** of chunk size
- Always preserve sentence boundaries
- Always include source metadata with every chunk

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

def create_chunks(documents: list[dict], chunk_size=1000, chunk_overlap=200) -> list[dict]:
    """Split documents into chunks with metadata preservation.

    chunk_size is in characters (len). ~4 chars per token on average.
    For token-based splitting, use a tiktoken length_function instead.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,  # Character-based; for tokens use tiktoken
    )

    chunks = []
    for doc in documents:
        splits = splitter.split_text(doc["text"])
        for i, split in enumerate(splits):
            chunks.append({
                "text": split,
                "metadata": {
                    **doc["metadata"],
                    "chunk_index": i,
                    "total_chunks": len(splits),
                }
            })
    return chunks
```

**Semantic chunking (advanced):**
```python
import numpy as np

def semantic_chunk(text: str, embedding_model, threshold=0.5) -> list[str]:
    """Split text based on semantic similarity between sentences."""
    sentences = text.split(". ")
    embeddings = embedding_model.encode(sentences)

    chunks = []
    current_chunk = [sentences[0]]

    for i in range(1, len(sentences)):
        similarity = np.dot(embeddings[i], embeddings[i-1]) / (
            np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i-1])
        )
        if similarity < threshold:
            chunks.append(". ".join(current_chunk) + ".")
            current_chunk = [sentences[i]]
        else:
            current_chunk.append(sentences[i])

    if current_chunk:
        chunks.append(". ".join(current_chunk) + ".")

    return chunks
```

### 3. Embedding Selection

**Embedding model comparison:**

| Model | Dimensions | Quality | Speed | Cost | Best For |
|-------|-----------|---------|-------|------|----------|
| `text-embedding-3-large` (OpenAI) | 3072 | Best | Fast (API) | $0.13/1M tokens | Production, best quality |
| `text-embedding-3-small` (OpenAI) | 1536 | Good | Fast (API) | $0.02/1M tokens | Cost-sensitive production |
| `all-MiniLM-L6-v2` (SBERT) | 384 | Good | Very fast | Free (local) | Local/private, low latency |
| `all-mpnet-base-v2` (SBERT) | 768 | Better | Fast | Free (local) | Local, better quality |
| `bge-large-en-v1.5` (BAAI) | 1024 | Excellent | Medium | Free (local) | Local, near-API quality |
| `nomic-embed-text` (Ollama) | 768 | Good | Medium | Free (local) | Fully offline |

```python
# OpenAI embeddings
from openai import OpenAI

client = OpenAI()

def embed_openai(texts: list[str], model="text-embedding-3-small") -> list[list[float]]:
    response = client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in response.data]

# Local embeddings with sentence-transformers
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_local(texts: list[str]) -> list[list[float]]:
    return model.encode(texts).tolist()
```

### 4. Vector Store Setup

Reference: `references/vector-store-guide.md` — load this for detailed vector store comparisons.

**ChromaDB (simplest, local):**
```python
import chromadb

def setup_chroma(collection_name="documents", persist_dir="./chroma_db"):
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )
    return collection

def index_chunks(collection, chunks: list[dict], embed_fn):
    texts = [c["text"] for c in chunks]
    embeddings = embed_fn(texts)
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [c["metadata"] for c in chunks]

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas,
    )
    print(f"Indexed {len(chunks)} chunks")

def search(collection, query: str, embed_fn, n_results=5):
    query_embedding = embed_fn([query])
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )
    return results
```

**FAISS (fastest local, no persistence by default):**
```python
import faiss
import numpy as np
import pickle

def setup_faiss(dimension: int):
    index = faiss.IndexFlatIP(dimension)  # Inner product (use with normalized vectors)
    return index

def index_faiss(index, embeddings: list[list[float]]):
    vectors = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(vectors)  # Normalize for cosine similarity
    index.add(vectors)
    return index

def search_faiss(index, query_embedding: list[float], k=5):
    query = np.array([query_embedding], dtype="float32")
    faiss.normalize_L2(query)
    distances, indices = index.search(query, k)
    return distances[0], indices[0]

def save_faiss(index, chunks, filepath="faiss_index"):
    """Save FAISS index and chunks. Uses JSON for safety."""
    faiss.write_index(index, f"{filepath}.index")
    import json
    safe_chunks = [{"text": c["text"], "metadata": c["metadata"]} for c in chunks]
    with open(f"{filepath}_chunks.json", "w") as f:
        json.dump(safe_chunks, f)

def load_faiss(filepath="faiss_index"):
    """Load saved FAISS index and chunks."""
    import json
    index = faiss.read_index(f"{filepath}.index")
    with open(f"{filepath}_chunks.json") as f:
        chunks = json.load(f)
    return index, chunks
```

**Qdrant (production-ready, managed or self-hosted):**
```python
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

def setup_qdrant(collection_name="documents", dimension=1536, url="http://localhost:6333"):
    client = QdrantClient(url=url)
    # recreate_collection() is deprecated in qdrant-client >= 1.7
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )
    return client

def index_qdrant(client, collection_name, chunks, embeddings):
    points = [
        PointStruct(
            id=i,
            vector=embedding,
            payload={"text": chunk["text"], **chunk["metadata"]}
        )
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]
    client.upsert(collection_name=collection_name, points=points)
```

### 5. Retrieval Pipeline

**Start simple, add complexity only when needed:**

```
Level 1: Basic vector search (start here)
Level 2: + Hybrid search (vector + BM25 keyword)
Level 3: + Reranking (cross-encoder reranker)
Level 4: + Query transformation (HyDE, multi-query)
Level 5: + Agentic RAG (router, tool use)
```

**Level 1: Basic retrieval**
```python
def retrieve(query: str, collection, embed_fn, k=5) -> list[dict]:
    results = search(collection, query, embed_fn, n_results=k)
    contexts = []
    for doc, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        contexts.append({
            "text": doc,
            "source": metadata.get("source", "unknown"),
            "score": 1 - distance,  # Convert distance to similarity
        })
    return contexts
```

**Level 2: Hybrid search (vector + keyword)**
```python
from rank_bm25 import BM25Okapi

def hybrid_search(query, collection, embed_fn, chunks, k=5, alpha=0.5):
    """Combine vector search with BM25 keyword search."""
    # Vector search
    vector_results = search(collection, query, embed_fn, n_results=k*2)
    vector_scores = {doc: 1-dist for doc, dist in zip(
        vector_results["documents"][0], vector_results["distances"][0]
    )}

    # BM25 search
    tokenized_corpus = [doc["text"].lower().split() for doc in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(query.lower().split())

    # Combine with weighted fusion
    combined = {}
    for doc, score in vector_scores.items():
        combined[doc] = combined.get(doc, 0) + alpha * score
    max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1
    for i, score in enumerate(bm25_scores):
        doc = chunks[i]["text"]
        combined[doc] = combined.get(doc, 0) + (1-alpha) * (score / max_bm25)

    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]
    return [{"text": doc, "score": score} for doc, score in ranked]
```

**Level 3: Reranking**
```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query: str, contexts: list[dict], top_k=3) -> list[dict]:
    """Rerank retrieved documents using a cross-encoder."""
    pairs = [(query, ctx["text"]) for ctx in contexts]
    scores = reranker.predict(pairs)

    for ctx, score in zip(contexts, scores):
        ctx["rerank_score"] = float(score)

    reranked = sorted(contexts, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_k]
```

**Level 4: Query transformation**

**Security note:** User queries are interpolated into LLM prompts below. In user-facing apps, wrap user input in XML-style delimiters to reduce prompt injection risk:
```python
def hyde_transform(query: str, llm_client) -> str:
    """HyDE: Generate a hypothetical document to improve retrieval."""
    response = llm_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"Write a short passage that would answer the question in <question> tags.\n<question>{query}</question>"
        }],
        max_tokens=200,
    )
    return response.choices[0].message.content

def multi_query(query: str, llm_client, n=3) -> list[str]:
    """Generate multiple query variations for broader retrieval."""
    response = llm_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"Generate {n} different search queries that would help answer: '{query}'\nReturn one query per line, no numbering."
        }],
        max_tokens=200,
    )
    queries = response.choices[0].message.content.strip().split("\n")
    return [q.strip() for q in queries if q.strip()]
```

### 6. Generation (Answer Synthesis)

**Critical rules:**
- ALWAYS include the retrieved context in the prompt
- ALWAYS instruct the model to say "I don't know" if context is insufficient
- ALWAYS cite sources in the response
- Use `temperature=0` for factual Q&A

```python
def generate_answer(query: str, contexts: list[dict], llm_client, model="gpt-4o-mini"):
    """Generate a grounded answer from retrieved contexts."""
    context_text = "\n\n---\n\n".join([
        f"[Source: {ctx.get('source', 'unknown')}]\n{ctx['text']}"
        for ctx in contexts
    ])

    system_prompt = """You are a helpful assistant that answers questions based ONLY on the provided context.

Rules:
1. Only use information from the provided context to answer
2. If the context doesn't contain enough information, say "I don't have enough information to answer this question"
3. Cite your sources by referencing the [Source: ...] tags
4. Be concise and direct
5. Never make up information not present in the context"""

    response = llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {query}"}
        ],
        temperature=0,
    )
    return response.choices[0].message.content
```

### 7. Assessment

Reference: `references/assessment-guide.md` — load this for comprehensive RAG assessment.

**What to measure:**

| Metric | What It Measures | How |
|--------|-----------------|-----|
| Retrieval recall@k | Do the top-k results contain the answer? | Manual labeling + automated checks |
| Context precision | Is the retrieved context relevant? | LLM-as-judge |
| Faithfulness | Is the answer grounded in context? | LLM-as-judge (detect hallucination) |
| Answer relevance | Does the answer address the question? | LLM-as-judge |
| Latency | End-to-end response time | Timing instrumentation |

```python
def check_retrieval(queries, expected_sources, collection, embed_fn, k=5):
    """Check retrieval recall@k."""
    hits = 0
    for query, expected in zip(queries, expected_sources):
        results = search(collection, query, embed_fn, n_results=k)
        retrieved_sources = [m.get("source") for m in results["metadatas"][0]]
        if expected in retrieved_sources:
            hits += 1
    recall = hits / len(queries)
    print(f"Retrieval Recall@{k}: {recall:.2%}")
    return recall

def check_faithfulness(query, answer, contexts, llm_client):
    """Use LLM to check if answer is grounded in context."""
    context_text = "\n".join([ctx["text"] for ctx in contexts])
    response = llm_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"""Check if the answer is fully supported by the context.

Context: {context_text}

Question: {query}
Answer: {answer}

Rate faithfulness from 0.0 to 1.0 where:
- 1.0 = every claim in the answer is supported by the context
- 0.5 = some claims are supported, some are not
- 0.0 = the answer contradicts or is not supported by the context

Return ONLY a number between 0.0 and 1.0."""
        }],
        temperature=0,
    )
    return float(response.choices[0].message.content.strip())
```

## RAG Quality Checklist

Before deploying a RAG system:

1. [ ] Chunking tested with multiple strategies and sizes
2. [ ] Embedding model benchmarked on your domain
3. [ ] Retrieval recall@5 measured on representative queries (target >80%)
4. [ ] Hallucination rate measured (faithfulness score >0.9)
5. [ ] "I don't know" behavior verified for out-of-scope questions
6. [ ] Source citations included and accurate
7. [ ] Latency measured end-to-end (target <3s for interactive)
8. [ ] Edge cases tested: empty results, very long documents, special characters
9. [ ] Metadata filters working (filter by source, date, category)
10. [ ] Index update/refresh strategy defined

## Common Mistakes to Catch

| Mistake | Fix |
|---------|-----|
| Chunks too large (>2000 tokens) | Keep 500-1000 tokens, use overlap |
| Chunks too small (<100 tokens) | Loses context, merge with neighbors |
| No overlap between chunks | Use 10-20% overlap to preserve context at boundaries |
| Embedding model mismatch | Use same model for indexing AND querying |
| No metadata on chunks | Always store source, page number, section |
| Returning raw chunks as answer | Use LLM to synthesize a coherent answer |
| No "I don't know" handling | Always instruct LLM to refuse when context is insufficient |
| Ignoring retrieval quality | Measure recall before optimizing generation |
| Using cosine on un-normalized vectors | Normalize vectors or use the right distance metric |
| Not batching embedding calls | Batch documents (100-500 per call) to reduce API costs |

## Architecture Patterns

### Pattern 1: Naive RAG (start here)
```
Query -> Embed -> Vector Search -> Top-K -> LLM -> Answer
```

### Pattern 2: Advanced RAG
```
Query -> Query Transform -> Embed -> Hybrid Search -> Rerank -> LLM -> Answer
```

### Pattern 3: Agentic RAG
```
Query -> Router Agent -> [Vector Search | SQL Query | Web Search | Calculator]
                      -> Synthesize -> Answer
```

### Pattern 4: Corrective RAG (CRAG)
```
Query -> Retrieve -> Check Relevance -> [Relevant: use context]
                                      -> [Ambiguous: web search supplement]
                                      -> [Irrelevant: web search only]
                                      -> LLM -> Answer
```

## LangChain vs LlamaIndex

| Feature | LangChain | LlamaIndex |
|---------|-----------|------------|
| Best for | Multi-step agents, tool use, chains | RAG-first applications |
| Document loading | Good (many loaders) | Excellent (200+ loaders) |
| Chunking | RecursiveCharacterTextSplitter | SentenceSplitter, SemanticSplitter |
| Retrieval | Basic vector search | Advanced (fusion, auto-merging) |
| Abstractions | Chains, agents, tools | Indexes, query engines, routers |
| Learning curve | Medium | Lower for RAG |
| Recommendation | RAG is one feature of a larger app | RAG is the core feature |

## Scripts

- `scripts/index-documents.py` — Index a directory of documents into a vector store
- `scripts/check-rag.py` — Run quality checks on a RAG pipeline
- `scripts/benchmark-chunking.py` — Compare chunking strategies on your data

## Disclaimer

This skill is provided "as is" without warranty of any kind, express or implied. The guidance, code examples, and recommendations are for educational and development purposes only. Always review and test generated code thoroughly before deploying to production. The author(s) accept no responsibility or liability for any damages, data loss, or other issues arising from the use of this skill. Use at your own risk.
