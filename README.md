# RAG Builder - Claude Code Plugin

A Claude Code skill that provides expert guidance for building production-quality Retrieval Augmented Generation (RAG) pipelines.

## What It Does

- **Document Processing** - Loaders for PDF (PyMuPDF, pdfplumber), HTML (trafilatura), Markdown, DOCX, and CSV with metadata preservation
- **Chunking Strategies** - 5 strategies (recursive, semantic, header-based, code-aware, parent-child) with benchmarking tools to find the optimal chunk size
- **Embedding Selection** - Comparison of OpenAI, sentence-transformers, BGE, and Ollama models with cost/quality tradeoffs
- **Vector Stores** - Full setup guides for ChromaDB, FAISS, Qdrant, pgvector, and Pinecone with code examples and performance comparison
- **Retrieval Pipelines** - 5 progressive levels from basic vector search to agentic RAG, including hybrid search (BM25 + vector), reranking (cross-encoder), and query transformation (HyDE, multi-query)
- **Grounded Generation** - Answer synthesis with source citations, "I don't know" handling, and hallucination prevention
- **RAG Evaluation** - Retrieval recall, faithfulness, answer relevance, context precision, and latency metrics

## Installation

```
/plugin install gh:asim266/rag-builder
```

## Triggers On

Any mention of: `RAG`, `retrieval augmented generation`, `vector database`, `vector store`, `embeddings`, `chunking`, `ChromaDB`, `Pinecone`, `Qdrant`, `Weaviate`, `FAISS`, `pgvector`, `LangChain`, `LlamaIndex`, `semantic search`, `similarity search`, `reranking`, `hybrid search`, `BM25`, `embedding model`, `sentence-transformers`, `retrieval pipeline`, `knowledge base`, `document Q&A`, `chat with documents`, or `PDF ingestion`.

## Bundled Scripts

- `scripts/index-documents.py` - Index a directory of documents into ChromaDB (`python index-documents.py ./docs --collection my_docs`)
- `scripts/check-rag.py` - Run quality checks on a RAG pipeline with test queries
- `scripts/benchmark-chunking.py` - Compare chunking strategies to find the optimal chunk size for your data

## Reference Guides

- `references/document-processing-guide.md` - Loaders for PDF, HTML, Markdown, DOCX, CSV with preprocessing
- `references/chunking-guide.md` - 5 chunking strategies with tuning guidelines and rules of thumb
- `references/vector-store-guide.md` - ChromaDB, FAISS, Qdrant, pgvector, Pinecone comparison with full code
- `references/assessment-guide.md` - Retrieval and generation metrics with target benchmarks

## Disclaimer

This plugin is provided "as is" without warranty of any kind, express or implied. The guidance, code examples, and recommendations are for educational and development purposes only. Always review and test generated code thoroughly before deploying to production. The author(s) accept no responsibility or liability for any damages, data loss, or other issues arising from the use of this plugin. **Use at your own risk.**

## License

MIT
