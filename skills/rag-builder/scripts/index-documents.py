#!/usr/bin/env python3
"""Index a directory of documents into a ChromaDB vector store.

Usage:
    python index-documents.py ./docs --collection my_docs
    python index-documents.py ./docs --collection my_docs --chunk-size 800 --embedding local
"""

import argparse
from pathlib import Path

import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_file(filepath: Path) -> str | None:
    """Load a single file based on its extension."""
    try:
        if filepath.suffix == ".pdf":
            import fitz
            doc = fitz.open(filepath)
            return "\n".join(page.get_text() for page in doc)
        elif filepath.suffix in (".md", ".txt", ".py", ".js", ".ts", ".html"):
            return filepath.read_text(encoding="utf-8", errors="ignore")
        elif filepath.suffix == ".docx":
            import docx
            doc = docx.Document(filepath)
            return "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        print(f"  Warning: Failed to load {filepath}: {e}")
    return None


def get_embedding_fn(embedding_type: str):
    """Return an embedding function."""
    if embedding_type == "openai":
        from openai import OpenAI
        client = OpenAI()
        def embed(texts):
            response = client.embeddings.create(input=texts, model="text-embedding-3-small")
            return [item.embedding for item in response.data]
        return embed
    elif embedding_type == "local":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        def embed(texts):
            return model.encode(texts).tolist()
        return embed
    else:
        raise ValueError(f"Unknown embedding type: {embedding_type}")


def main():
    parser = argparse.ArgumentParser(description="Index documents into ChromaDB")
    parser.add_argument("directory", help="Directory containing documents")
    parser.add_argument("--collection", default="documents", help="Collection name")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size in characters")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap")
    parser.add_argument("--embedding", choices=["openai", "local"], default="openai")
    parser.add_argument("--persist-dir", default="./chroma_db", help="ChromaDB storage directory")
    args = parser.parse_args()

    directory = Path(args.directory).resolve()
    if not directory.exists():
        print(f"Directory not found: {directory}")
        return
    if not directory.is_dir():
        print(f"Not a directory: {directory}")
        return

    # Load documents
    print(f"Loading documents from {directory}...")
    documents = []
    supported = {".pdf", ".md", ".txt", ".py", ".js", ".ts", ".html", ".docx"}
    for filepath in sorted(directory.rglob("*")):
        # Skip symlinks to prevent path traversal
        if filepath.is_symlink():
            continue
        if filepath.suffix in supported and filepath.is_file():
            text = load_file(filepath)
            if text and text.strip():
                documents.append({
                    "text": text,
                    "metadata": {
                        "source": str(filepath),
                        "filename": filepath.name,
                        "file_type": filepath.suffix,
                    }
                })
                print(f"  Loaded: {filepath.name} ({len(text)} chars)")

    if not documents:
        print("No documents found.")
        return

    print(f"\nLoaded {len(documents)} documents")

    # Chunk documents
    print(f"\nChunking (size={args.chunk_size}, overlap={args.chunk_overlap})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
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

    print(f"Created {len(chunks)} chunks")

    # Embed and index
    print(f"\nEmbedding with {args.embedding}...")
    embed_fn = get_embedding_fn(args.embedding)

    # Batch embedding
    batch_size = 100
    all_embeddings = []
    for i in range(0, len(chunks), batch_size):
        batch = [c["text"] for c in chunks[i:i+batch_size]]
        all_embeddings.extend(embed_fn(batch))
        print(f"  Embedded {min(i+batch_size, len(chunks))}/{len(chunks)} chunks")

    # Store in ChromaDB
    print(f"\nIndexing into ChromaDB ({args.persist_dir})...")
    client = chromadb.PersistentClient(path=args.persist_dir)
    collection = client.get_or_create_collection(
        name=args.collection,
        metadata={"hnsw:space": "cosine"},
    )

    # Add in batches
    for i in range(0, len(chunks), batch_size):
        end = min(i + batch_size, len(chunks))
        collection.add(
            documents=[c["text"] for c in chunks[i:end]],
            embeddings=all_embeddings[i:end],
            ids=[f"chunk_{j}" for j in range(i, end)],
            metadatas=[c["metadata"] for c in chunks[i:end]],
        )

    print(f"\nDone! Indexed {len(chunks)} chunks into collection '{args.collection}'")
    print(f"Persist directory: {args.persist_dir}")


if __name__ == "__main__":
    main()
