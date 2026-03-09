# RAG Assessment Guide

## What to Measure

A RAG system has two components to assess independently:

1. **Retrieval Quality** — Is the right context being found?
2. **Generation Quality** — Is the answer accurate and grounded?

## Retrieval Metrics

### Recall@K
"Of the relevant documents, how many appeared in the top-K results?"

```python
def recall_at_k(queries: list[str], ground_truth: list[list[str]], search_fn, k=5) -> float:
    """
    queries: list of query strings
    ground_truth: list of lists of relevant document IDs/sources
    search_fn: function(query, k) -> list of retrieved doc IDs
    """
    total_recall = 0
    for query, relevant_docs in zip(queries, ground_truth):
        retrieved = search_fn(query, k)
        hits = len(set(retrieved) & set(relevant_docs))
        recall = hits / len(relevant_docs) if relevant_docs else 0
        total_recall += recall
    return total_recall / len(queries)
```

### Mean Reciprocal Rank (MRR)
"How high does the first relevant result appear?"

```python
def mrr(queries, ground_truth, search_fn, k=10):
    total_rr = 0
    for query, relevant_docs in zip(queries, ground_truth):
        retrieved = search_fn(query, k)
        for rank, doc_id in enumerate(retrieved, 1):
            if doc_id in relevant_docs:
                total_rr += 1 / rank
                break
    return total_rr / len(queries)
```

### Normalized Discounted Cumulative Gain (NDCG)
"Are the most relevant results ranked highest?"

```python
import numpy as np

def ndcg_at_k(queries, ground_truth_scores, search_fn, k=5):
    """ground_truth_scores: dict mapping doc_id -> relevance score (0-3)"""
    def dcg(scores):
        return sum(s / np.log2(i + 2) for i, s in enumerate(scores))

    total_ndcg = 0
    for query, gt_scores in zip(queries, ground_truth_scores):
        retrieved = search_fn(query, k)
        actual_scores = [gt_scores.get(doc_id, 0) for doc_id in retrieved]
        ideal_scores = sorted(gt_scores.values(), reverse=True)[:k]

        actual_dcg = dcg(actual_scores)
        ideal_dcg = dcg(ideal_scores)
        total_ndcg += actual_dcg / ideal_dcg if ideal_dcg > 0 else 0

    return total_ndcg / len(queries)
```

## Generation Metrics

### Faithfulness (Groundedness)
"Is every claim in the answer supported by the retrieved context?"

```python
def assess_faithfulness(query, answer, contexts, llm_client):
    context_text = "\n---\n".join([c["text"] for c in contexts])

    response = llm_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"""Analyze the answer for faithfulness to the provided context.

Context:
{context_text}

Question: {query}
Answer: {answer}

For each claim in the answer, determine if it is:
1. SUPPORTED - directly stated or clearly implied by the context
2. NOT SUPPORTED - not mentioned in the context
3. CONTRADICTED - conflicts with the context

Then give an overall faithfulness score from 0.0 to 1.0.

Format:
Claims analysis:
- [claim]: [SUPPORTED/NOT SUPPORTED/CONTRADICTED]
...
Overall score: [0.0-1.0]"""
        }],
        temperature=0,
    )
    return response.choices[0].message.content
```

### Answer Relevance
"Does the answer actually address the question?"

```python
def assess_relevance(query, answer, llm_client):
    response = llm_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"""Rate how well the answer addresses the question.

Question: {query}
Answer: {answer}

Score from 0.0 to 1.0:
- 1.0: Fully addresses the question with a complete answer
- 0.7: Addresses the question but missing some details
- 0.4: Partially relevant but doesn't fully answer
- 0.1: Mostly irrelevant to the question
- 0.0: Completely off-topic

Return ONLY the score as a number."""
        }],
        temperature=0,
    )
    return float(response.choices[0].message.content.strip())
```

### Context Precision
"How much of the retrieved context is actually relevant?"

```python
def assess_context_precision(query, contexts, llm_client):
    relevant_count = 0
    for ctx in contexts:
        response = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": f"""Is this context relevant to answering the question?

Question: {query}
Context: {ctx['text'][:500]}

Answer YES or NO only."""
            }],
            temperature=0,
        )
        if "YES" in response.choices[0].message.content.upper():
            relevant_count += 1

    return relevant_count / len(contexts)
```

## End-to-End Assessment Pipeline

```python
import time
import json

def full_assessment(
    rag_pipeline,
    test_queries: list[dict],
    llm_client,
    output_file="rag_report.json"
):
    """
    Run full assessment on a RAG pipeline.

    test_queries format:
    [
        {
            "query": "What is X?",
            "expected_source": "doc1.pdf",  # optional
            "expected_answer_contains": ["keyword1", "keyword2"],  # optional
        }
    ]
    """
    results = []

    for test in test_queries:
        query = test["query"]
        start_time = time.time()

        # Run the pipeline
        contexts = rag_pipeline.retrieve(query)
        answer = rag_pipeline.generate(query, contexts)
        latency = time.time() - start_time

        # Assess retrieval
        retrieval_score = None
        if "expected_source" in test:
            sources = [c.get("source", "") for c in contexts]
            retrieval_score = 1.0 if test["expected_source"] in sources else 0.0

        # Assess generation
        faithfulness = assess_faithfulness(query, answer, contexts, llm_client)
        relevance = assess_relevance(query, answer, llm_client)
        precision = assess_context_precision(query, contexts, llm_client)

        # Keyword check
        keyword_score = None
        if "expected_answer_contains" in test:
            keywords = test["expected_answer_contains"]
            found = sum(1 for kw in keywords if kw.lower() in answer.lower())
            keyword_score = found / len(keywords)

        result = {
            "query": query,
            "answer": answer,
            "n_contexts": len(contexts),
            "latency_seconds": round(latency, 2),
            "retrieval_hit": retrieval_score,
            "faithfulness": faithfulness,
            "relevance": relevance,
            "context_precision": precision,
            "keyword_score": keyword_score,
        }
        results.append(result)
        print(f"  Query: {query[:50]}... | Latency: {latency:.1f}s | Relevance: {relevance:.2f}")

    # Summary
    summary = {
        "total_queries": len(results),
        "avg_latency": round(sum(r["latency_seconds"] for r in results) / len(results), 2),
        "avg_relevance": round(sum(r["relevance"] for r in results) / len(results), 3),
        "avg_context_precision": round(sum(r["context_precision"] for r in results) / len(results), 3),
    }

    if any(r["retrieval_hit"] is not None for r in results):
        scored = [r for r in results if r["retrieval_hit"] is not None]
        summary["retrieval_recall"] = round(sum(r["retrieval_hit"] for r in scored) / len(scored), 3)

    report = {"summary": summary, "results": results}
    with open(output_file, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSummary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    return report
```

## Building a Test Set

```python
def generate_test_queries(documents, llm_client, n_per_doc=3):
    """Auto-generate test queries from documents."""
    test_set = []
    for doc in documents[:20]:  # Limit to avoid costs
        response = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": f"""Generate {n_per_doc} questions that can be answered using this text.
For each question, also provide the expected answer.

Text:
{doc['text'][:2000]}

Format each as:
Q: [question]
A: [expected answer]"""
            }],
            temperature=0.7,
        )

        content = response.choices[0].message.content
        pairs = content.split("Q: ")[1:]  # Skip empty first element
        for pair in pairs:
            parts = pair.split("A: ", 1)
            if len(parts) == 2:
                test_set.append({
                    "query": parts[0].strip(),
                    "expected_source": doc["metadata"].get("source"),
                    "reference_answer": parts[1].strip(),
                })

    return test_set
```

## Target Metrics

| Metric | Minimum | Good | Excellent |
|--------|---------|------|-----------|
| Retrieval Recall@5 | 70% | 85% | 95% |
| MRR | 0.5 | 0.7 | 0.9 |
| Faithfulness | 0.8 | 0.9 | 0.95 |
| Answer Relevance | 0.7 | 0.85 | 0.95 |
| Context Precision | 0.5 | 0.7 | 0.9 |
| Latency (interactive) | <5s | <3s | <1s |
| Latency (batch) | <30s | <10s | <5s |
