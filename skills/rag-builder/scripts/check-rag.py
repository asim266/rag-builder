#!/usr/bin/env python3
"""Run quality checks on a RAG pipeline using a test query set.

Usage:
    python check-rag.py --collection my_docs --queries test_queries.json
    python check-rag.py --collection my_docs --query "What is the return policy?"

test_queries.json format:
[
    {"query": "What is X?", "expected_source": "doc.pdf"},
    {"query": "How does Y work?", "expected_answer_contains": ["keyword1"]}
]
"""

import argparse
import json
import time

import chromadb
from openai import OpenAI


def get_embedding_fn():
    client = OpenAI()
    def embed(texts):
        response = client.embeddings.create(input=texts, model="text-embedding-3-small")
        return [item.embedding for item in response.data]
    return embed


def search(collection, query, embed_fn, k=5):
    query_embedding = embed_fn([query])
    return collection.query(
        query_embeddings=query_embedding,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )


def generate_answer(query, contexts, llm_client):
    context_text = "\n\n---\n\n".join([
        f"[Source: {ctx.get('source', 'unknown')}]\n{ctx['text']}"
        for ctx in contexts
    ])

    response = llm_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer based ONLY on the provided context. If insufficient, say 'I don't have enough information.'"},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {query}"},
        ],
        temperature=0,
    )
    return response.choices[0].message.content


def check_relevance(query, answer, llm_client):
    response = llm_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"Rate how well this answer addresses the question (0.0-1.0). Return ONLY a number.\n\nQuestion: {query}\nAnswer: {answer}"
        }],
        temperature=0,
    )
    try:
        return float(response.choices[0].message.content.strip())
    except ValueError:
        return 0.0


def run_check(collection, queries, embed_fn, llm_client, k=5):
    results = []

    for test in queries:
        query = test["query"]
        start = time.time()

        # Retrieve
        raw_results = search(collection, query, embed_fn, k)
        contexts = []
        for doc, meta, dist in zip(
            raw_results["documents"][0],
            raw_results["metadatas"][0],
            raw_results["distances"][0],
        ):
            contexts.append({"text": doc, "source": meta.get("source", ""), "score": 1 - dist})

        # Generate
        answer = generate_answer(query, contexts, llm_client)
        latency = time.time() - start

        # Check retrieval
        retrieval_hit = None
        if "expected_source" in test:
            sources = [c["source"] for c in contexts]
            retrieval_hit = any(test["expected_source"] in s for s in sources)

        # Check keywords
        keyword_score = None
        if "expected_answer_contains" in test:
            kws = test["expected_answer_contains"]
            found = sum(1 for kw in kws if kw.lower() in answer.lower())
            keyword_score = found / len(kws)

        # Check relevance
        relevance = check_relevance(query, answer, llm_client)

        result = {
            "query": query,
            "answer": answer[:200],
            "top_score": round(contexts[0]["score"], 4) if contexts else 0,
            "retrieval_hit": retrieval_hit,
            "keyword_score": keyword_score,
            "relevance": relevance,
            "latency": round(latency, 2),
        }
        results.append(result)

        status = "PASS" if relevance >= 0.7 else "FAIL"
        print(f"[{status}] {query[:60]:<60} rel={relevance:.2f} lat={latency:.1f}s")

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total queries: {len(results)}")
    print(f"Avg relevance: {sum(r['relevance'] for r in results) / len(results):.3f}")
    print(f"Avg latency: {sum(r['latency'] for r in results) / len(results):.2f}s")

    passing = sum(1 for r in results if r["relevance"] >= 0.7)
    print(f"Passing (relevance >= 0.7): {passing}/{len(results)} ({passing/len(results):.0%})")

    if any(r["retrieval_hit"] is not None for r in results):
        hits = [r for r in results if r["retrieval_hit"] is not None]
        recall = sum(1 for r in hits if r["retrieval_hit"]) / len(hits)
        print(f"Retrieval recall: {recall:.2%}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Check RAG pipeline quality")
    parser.add_argument("--collection", default="documents", help="ChromaDB collection name")
    parser.add_argument("--persist-dir", default="./chroma_db", help="ChromaDB directory")
    parser.add_argument("--queries", help="Path to JSON file with test queries")
    parser.add_argument("--query", help="Single query to test")
    parser.add_argument("--k", type=int, default=5, help="Number of results to retrieve")
    args = parser.parse_args()

    # Setup
    client = chromadb.PersistentClient(path=args.persist_dir)
    collection = client.get_collection(args.collection)
    embed_fn = get_embedding_fn()
    llm_client = OpenAI()

    # Build query list
    if args.queries:
        with open(args.queries) as f:
            queries = json.load(f)
    elif args.query:
        queries = [{"query": args.query}]
    else:
        print("Provide --queries or --query")
        return

    results = run_check(collection, queries, embed_fn, llm_client, args.k)

    # Save results
    output_file = "rag_check_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()
