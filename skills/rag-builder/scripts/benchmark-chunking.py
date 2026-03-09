#!/usr/bin/env python3
"""Benchmark different chunking strategies on your documents.

Usage:
    python benchmark-chunking.py document.pdf --queries "What is X?" "How does Y work?"
    python benchmark-chunking.py document.md --queries-file test_queries.txt
"""

import argparse
import time
from pathlib import Path

import chromadb
import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_document(filepath: str) -> str:
    path = Path(filepath)
    if path.suffix == ".pdf":
        import fitz
        doc = fitz.open(filepath)
        return "\n".join(page.get_text() for page in doc)
    else:
        return path.read_text(encoding="utf-8", errors="ignore")


def get_embedding_fn():
    """Use sentence-transformers for fast local benchmarking."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    def embed(texts):
        return model.encode(texts).tolist()
    return embed


def benchmark(text, queries, embed_fn, chunk_sizes, overlap_ratio=0.15):
    results = {}

    for size in chunk_sizes:
        overlap = int(size * overlap_ratio)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_text(text)

        # Create ephemeral collection
        client = chromadb.EphemeralClient()
        collection = client.create_collection(
            name=f"bench_{size}",
            metadata={"hnsw:space": "cosine"},
        )

        # Embed and index
        start = time.time()
        embeddings = embed_fn(chunks)
        index_time = time.time() - start

        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[f"c_{i}" for i in range(len(chunks))],
        )

        # Query
        total_top1_score = 0
        total_top3_score = 0
        query_times = []

        for query in queries:
            qstart = time.time()
            qemb = embed_fn([query])
            res = collection.query(
                query_embeddings=qemb,
                n_results=min(5, len(chunks)),
                include=["distances"],
            )
            query_times.append(time.time() - qstart)

            similarities = [1 - d for d in res["distances"][0]]
            total_top1_score += similarities[0] if similarities else 0
            total_top3_score += np.mean(similarities[:3]) if len(similarities) >= 3 else np.mean(similarities)

        avg_top1 = total_top1_score / len(queries)
        avg_top3 = total_top3_score / len(queries)
        avg_query_time = np.mean(query_times)

        results[size] = {
            "n_chunks": len(chunks),
            "avg_chunk_len": int(np.mean([len(c) for c in chunks])),
            "overlap": overlap,
            "top1_similarity": round(avg_top1, 4),
            "top3_similarity": round(avg_top3, 4),
            "index_time_s": round(index_time, 2),
            "avg_query_time_ms": round(avg_query_time * 1000, 1),
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark chunking strategies")
    parser.add_argument("document", help="Path to document file")
    parser.add_argument("--queries", nargs="+", help="Test queries")
    parser.add_argument("--queries-file", help="File with queries (one per line)")
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[300, 500, 750, 1000, 1500, 2000],
        help="Chunk sizes to test",
    )
    args = parser.parse_args()

    # Load document
    text = load_document(args.document)
    print(f"Document: {args.document} ({len(text)} chars)")

    # Load queries
    if args.queries:
        queries = args.queries
    elif args.queries_file:
        queries = Path(args.queries_file).read_text().strip().split("\n")
    else:
        print("Provide --queries or --queries-file")
        return

    print(f"Queries: {len(queries)}")
    print(f"Chunk sizes to test: {args.sizes}")

    # Get embedding function
    print("\nLoading embedding model...")
    embed_fn = get_embedding_fn()

    # Run benchmark
    print("\nRunning benchmark...\n")
    results = benchmark(text, queries, embed_fn, args.sizes)

    # Display results
    print(f"{'Size':>6} {'Chunks':>7} {'AvgLen':>7} {'Top1 Sim':>9} {'Top3 Sim':>9} {'Query ms':>9}")
    print("-" * 55)
    for size in sorted(results.keys()):
        r = results[size]
        print(
            f"{size:>6} {r['n_chunks']:>7} {r['avg_chunk_len']:>7} "
            f"{r['top1_similarity']:>9.4f} {r['top3_similarity']:>9.4f} "
            f"{r['avg_query_time_ms']:>9.1f}"
        )

    # Recommendation
    best_size = max(results.keys(), key=lambda s: results[s]["top1_similarity"])
    print(f"\nBest chunk size by top-1 similarity: {best_size}")
    print(f"  Chunks: {results[best_size]['n_chunks']}, Similarity: {results[best_size]['top1_similarity']:.4f}")


if __name__ == "__main__":
    main()
