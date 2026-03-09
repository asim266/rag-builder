# Chunking Strategies Guide

## Why Chunking Matters

Chunking is the single most impactful decision in a RAG pipeline. The right chunk size and strategy determine:
- Whether the relevant information is in a single retrievable unit
- Whether the context fits in the LLM's prompt without truncation
- Whether embedding quality is high enough for accurate retrieval

## Strategy 1: Recursive Character Splitting (Default)

**Best for:** General-purpose unstructured text

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Target chunk size in characters
    chunk_overlap=200,     # Overlap to preserve context at boundaries
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)

chunks = splitter.split_text(text)
```

**Tuning guidelines:**
- Start with `chunk_size=1000, chunk_overlap=200`
- If retrieval misses context: increase size to 1500-2000
- If retrieval returns irrelevant noise: decrease size to 500-800
- Always maintain 10-20% overlap

## Strategy 2: Semantic Chunking

**Best for:** Documents where topics shift within paragraphs

```python
from sentence_transformers import SentenceTransformer
import numpy as np

def semantic_chunk(text, model_name="all-MiniLM-L6-v2", threshold=0.5, min_chunk_size=100):
    """Split based on semantic similarity between adjacent sentences."""
    model = SentenceTransformer(model_name)
    sentences = [s.strip() for s in text.split(". ") if s.strip()]

    if len(sentences) <= 1:
        return [text]

    embeddings = model.encode(sentences)

    # Calculate similarity between adjacent sentences
    similarities = []
    for i in range(len(embeddings) - 1):
        sim = np.dot(embeddings[i], embeddings[i+1]) / (
            np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i+1])
        )
        similarities.append(sim)

    # Split at low-similarity points
    chunks = []
    current = [sentences[0]]
    for i, sim in enumerate(similarities):
        if sim < threshold and len(". ".join(current)) > min_chunk_size:
            chunks.append(". ".join(current) + ".")
            current = [sentences[i + 1]]
        else:
            current.append(sentences[i + 1])

    if current:
        chunks.append(". ".join(current) + ".")

    return chunks
```

## Strategy 3: Header-Based / Markdown Chunking

**Best for:** Documentation, README files, structured content

```python
from langchain.text_splitter import MarkdownHeaderTextSplitter

headers_to_split_on = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
chunks = splitter.split_text(markdown_text)

# Each chunk includes header hierarchy in metadata
# e.g., {"h1": "Installation", "h2": "Requirements", "content": "..."}
```

## Strategy 4: Code-Aware Chunking

**Best for:** Source code files

```python
import ast

def chunk_python_code(code: str, filepath: str) -> list[dict]:
    """Split Python code by functions and classes."""
    chunks = []
    try:
        tree = ast.parse(code)
        lines = code.split("\n")

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = node.lineno - 1
                end = node.end_lineno
                chunk_text = "\n".join(lines[start:end])

                # Add context: imports and module docstring
                context = ""
                for n in ast.iter_child_nodes(tree):
                    if isinstance(n, (ast.Import, ast.ImportFrom)):
                        context += "\n".join(lines[n.lineno-1:n.end_lineno]) + "\n"

                chunks.append({
                    "text": context + "\n" + chunk_text,
                    "metadata": {
                        "source": filepath,
                        "type": type(node).__name__,
                        "name": node.name,
                        "start_line": node.lineno,
                        "end_line": node.end_lineno,
                    }
                })
    except SyntaxError:
        # Fallback to recursive splitting for non-parseable code
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        for i, chunk in enumerate(splitter.split_text(code)):
            chunks.append({"text": chunk, "metadata": {"source": filepath, "chunk_index": i}})

    return chunks
```

## Strategy 5: Parent-Child Chunking

**Best for:** When you need both precision (small chunks for retrieval) and context (large chunks for generation)

```python
def parent_child_chunk(text, parent_size=2000, child_size=400, child_overlap=50):
    """Create hierarchical chunks: retrieve on children, return parent as context."""
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=parent_size, chunk_overlap=0)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=child_size, chunk_overlap=child_overlap)

    parents = parent_splitter.split_text(text)
    result = []

    for parent_idx, parent in enumerate(parents):
        children = child_splitter.split_text(parent)
        for child_idx, child in enumerate(children):
            result.append({
                "child_text": child,       # Embed and search on this
                "parent_text": parent,     # Return this as context to LLM
                "metadata": {
                    "parent_index": parent_idx,
                    "child_index": child_idx,
                }
            })
    return result
```

## Chunk Size Benchmarking

```python
def benchmark_chunk_sizes(text, queries, embed_fn, sizes=[500, 750, 1000, 1500, 2000]):
    """Compare retrieval quality across chunk sizes."""
    import chromadb

    results = {}
    for size in sizes:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=int(size * 0.15)
        )
        chunks = splitter.split_text(text)

        # Create temp collection
        client = chromadb.EphemeralClient()
        collection = client.create_collection(f"bench_{size}")

        embeddings = embed_fn(chunks)
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[f"c_{i}" for i in range(len(chunks))],
        )

        # Test retrieval
        total_score = 0
        for query in queries:
            qe = embed_fn([query])
            res = collection.query(query_embeddings=qe, n_results=3)
            # Simple relevance: average similarity of top-3
            total_score += sum(1 - d for d in res["distances"][0]) / 3

        avg_score = total_score / len(queries)
        results[size] = {"avg_score": avg_score, "n_chunks": len(chunks)}
        print(f"Size {size:>5}: {len(chunks):>4} chunks, avg score: {avg_score:.4f}")

    return results
```

## Rules of Thumb

| Content Type | Chunk Size | Overlap | Strategy |
|-------------|-----------|---------|----------|
| Short docs (<5 pages) | 500-800 | 100-150 | Recursive |
| Long docs (>20 pages) | 800-1200 | 150-250 | Semantic or Header |
| Technical docs | 800-1000 | 200 | Header-based |
| Legal/contracts | 1000-1500 | 200-300 | Paragraph-aware |
| Code | Function-level | N/A | AST-based |
| Q&A pairs | Per question | 0 | No splitting |
| Chat logs | Per conversation | 0 | Turn-based |
