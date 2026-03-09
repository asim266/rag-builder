# Vector Store Comparison Guide

## Quick Decision Matrix

| Need | Recommendation |
|------|---------------|
| Prototyping / local dev | ChromaDB or FAISS |
| Production, < 1M vectors | Qdrant (self-hosted or cloud) |
| Production, > 1M vectors | Pinecone or Milvus |
| Already using PostgreSQL | pgvector |
| Need GraphQL API | Weaviate |
| Maximum speed, read-heavy | FAISS |
| Need hybrid search built-in | Qdrant or Weaviate |

## ChromaDB

**Best for:** Prototyping, small-to-medium projects, local development

```python
import chromadb

# Persistent (data survives restarts)
client = chromadb.PersistentClient(path="./chroma_db")

# In-memory (fast, no persistence)
client = chromadb.EphemeralClient()

# Create or get collection
collection = client.get_or_create_collection(
    name="my_docs",
    metadata={"hnsw:space": "cosine"},  # cosine, l2, or ip
)

# Add documents
collection.add(
    documents=["text1", "text2"],
    embeddings=[[0.1, 0.2, ...], [0.3, 0.4, ...]],
    metadatas=[{"source": "a.pdf"}, {"source": "b.pdf"}],
    ids=["id1", "id2"],
)

# Query
results = collection.query(
    query_embeddings=[[0.1, 0.2, ...]],
    n_results=5,
    where={"source": "a.pdf"},  # Metadata filtering
    include=["documents", "metadatas", "distances"],
)

# Delete
collection.delete(ids=["id1"])

# Update
collection.update(ids=["id2"], documents=["updated text"])
```

**Pros:** Zero config, embedded, good Python API, metadata filtering
**Cons:** Not suitable for >1M vectors, no built-in replication

## FAISS

**Best for:** Maximum speed, large-scale similarity search, read-heavy workloads

```python
import faiss
import numpy as np

dimension = 384
# Flat index (exact search, best quality)
index = faiss.IndexFlatIP(dimension)  # Inner product
# or
index = faiss.IndexFlatL2(dimension)  # L2 distance

# IVF index (approximate, faster for large datasets)
nlist = 100  # Number of clusters
quantizer = faiss.IndexFlatL2(dimension)
index = faiss.IndexIVFFlat(quantizer, dimension, nlist)

# Add vectors (must be float32 numpy arrays)
vectors = np.random.random((1000, dimension)).astype('float32')
faiss.normalize_L2(vectors)  # Normalize for cosine similarity
index.train(vectors)  # Required for IVF
index.add(vectors)

# Search
query = np.random.random((1, dimension)).astype('float32')
faiss.normalize_L2(query)
distances, indices = index.search(query, k=5)

# Save / Load
faiss.write_index(index, "my_index.faiss")
index = faiss.read_index("my_index.faiss")
```

**Pros:** Fastest search, GPU support, battle-tested at scale
**Cons:** No metadata filtering, no built-in persistence, no CRUD

## Qdrant

**Best for:** Production systems, hybrid search, filtering

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue
)

# Local (embedded)
client = QdrantClient(path="./qdrant_db")
# or Docker: QdrantClient(url="http://localhost:6333")
# or Cloud: QdrantClient(url="https://xxx.qdrant.io", api_key="...")

# Create collection (recreate_collection was removed in qdrant-client >= 1.7)
if client.collection_exists("docs"):
    client.delete_collection("docs")
client.create_collection(
    collection_name="docs",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

# Upsert points
client.upsert(
    collection_name="docs",
    points=[
        PointStruct(id=1, vector=[0.1, 0.2, ...], payload={"text": "hello", "source": "a.pdf"}),
        PointStruct(id=2, vector=[0.3, 0.4, ...], payload={"text": "world", "source": "b.pdf"}),
    ]
)

# Search with filtering
results = client.search(
    collection_name="docs",
    query_vector=[0.1, 0.2, ...],
    limit=5,
    query_filter=Filter(
        must=[FieldCondition(key="source", match=MatchValue(value="a.pdf"))]
    ),
)
```

**Pros:** Rich filtering, hybrid search, good scaling, Rust-based performance
**Cons:** More setup than Chroma, requires Docker for non-embedded

## pgvector (PostgreSQL)

**Best for:** Teams already using PostgreSQL, simple deployments

```sql
-- Enable extension
CREATE EXTENSION vector;

-- Create table with vector column
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    content TEXT,
    metadata JSONB,
    embedding vector(384)  -- dimension must match your model
);

-- Create index for fast search
CREATE INDEX ON documents USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- Insert
INSERT INTO documents (content, metadata, embedding)
VALUES ('hello world', '{"source": "a.pdf"}', '[0.1, 0.2, ...]');

-- Search (cosine similarity)
SELECT content, metadata, 1 - (embedding <=> $1) AS similarity
FROM documents
ORDER BY embedding <=> $1
LIMIT 5;
```

```python
# Python with psycopg2
import psycopg2
from pgvector.psycopg2 import register_vector

conn = psycopg2.connect("postgresql://...")
register_vector(conn)

cur = conn.cursor()
cur.execute(
    "SELECT content, 1 - (embedding <=> %s) AS similarity FROM documents ORDER BY embedding <=> %s LIMIT 5",
    (query_embedding, query_embedding)
)
results = cur.fetchall()
```

**Pros:** No new infrastructure, SQL filtering, ACID transactions, joins with other tables
**Cons:** Slower than specialized vector DBs at scale, manual index tuning

## Pinecone

**Best for:** Fully managed, large-scale production

```python
from pinecone import Pinecone

pc = Pinecone(api_key="YOUR_API_KEY")

# Create index
pc.create_index(
    name="docs",
    dimension=384,
    metric="cosine",
    spec={"serverless": {"cloud": "aws", "region": "us-east-1"}}
)

index = pc.Index("docs")

# Upsert
index.upsert(vectors=[
    {"id": "1", "values": [0.1, 0.2, ...], "metadata": {"source": "a.pdf"}},
    {"id": "2", "values": [0.3, 0.4, ...], "metadata": {"source": "b.pdf"}},
])

# Query
results = index.query(
    vector=[0.1, 0.2, ...],
    top_k=5,
    filter={"source": {"$eq": "a.pdf"}},
    include_metadata=True,
)
```

**Pros:** Zero ops, auto-scaling, built-in namespaces, metadata filtering
**Cons:** Vendor lock-in, cost at scale, data leaves your network

## Performance Comparison

| Store | Insert Speed | Query Speed (1M vectors) | Memory | Filtering |
|-------|-------------|------------------------|--------|-----------|
| FAISS | Very fast | <1ms | In-memory | None |
| ChromaDB | Fast | ~5ms | Moderate | Basic |
| Qdrant | Fast | ~2ms | Moderate | Rich |
| pgvector | Medium | ~10ms | Disk-based | SQL |
| Pinecone | Medium | ~5ms | Managed | Rich |
| Weaviate | Medium | ~5ms | Moderate | GraphQL |
