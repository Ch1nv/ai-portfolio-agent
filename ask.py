import faiss
import numpy as np

from rag_utils import load_documents, chunk_text, normalize_vectors
from embed import embed_text
from sqlite_rag_store import SQLiteRAGStore


RAG_DB_PATH = "rag_store.db"
FAISS_INDEX_PATH = "faiss.index"
FAISS_IDS_PATH = "faiss_ids.npy"


store = SQLiteRAGStore(db_path=RAG_DB_PATH)
store.clear()

docs = load_documents("data")

embeddings = []
faiss_ids = []

for doc in docs:
    chunks = chunk_text(doc["text"])

    for i, chunk in enumerate(chunks):
        print(f"Embedding {doc['source']} chunk {i + 1}")

        chunk_db_id = store.add_chunk(
            source=doc["source"],
            chunk_index=i,
            text=chunk
        )

        emb = embed_text(chunk)

        embeddings.append(emb)
        faiss_ids.append(chunk_db_id)

if not embeddings:
    raise ValueError("No documents found in data/. Please add .txt or .md files.")

embeddings = np.vstack(embeddings)
embeddings = normalize_vectors(embeddings)

dim = embeddings.shape[1]

index = faiss.IndexFlatIP(dim)
index.add(embeddings)

faiss.write_index(index, FAISS_INDEX_PATH)
np.save(FAISS_IDS_PATH, np.array(faiss_ids, dtype=np.int64))

print("Done.")
print(f"Total chunks: {len(faiss_ids)}")
print(f"Embedding dimension: {dim}")