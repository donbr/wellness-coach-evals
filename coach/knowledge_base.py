"""Local Qdrant vector store builder for the wellness knowledge base."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
QDRANT_DIR = Path(os.environ.get("QDRANT_STORAGE_DIR", str(REPO_ROOT / "qdrant_storage")))
COLLECTION_NAME = "wellness_knowledge_base"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-small")


def build_knowledge_base(
    data_dir: Path = DATA_DIR,
    storage_dir: Path = QDRANT_DIR,
    embed_model: str = EMBED_MODEL,
) -> tuple[Any, list[str], QdrantClient]:
    """Load wellness guides into a local Qdrant vector store and return retriever resources.

    Returns:
        `(retriever, guide_contexts, qdrant_client)`. Callers must close
        `qdrant_client` (e.g., in a `finally:` block) to release the local lock.
    """
    documents = []
    for file_name in ("HealthWellnessGuide.txt", "MentalHealthGuide.txt"):
        documents += TextLoader(str(data_dir / file_name)).load()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100
    ).split_documents(documents)
    guide_contexts = [c.page_content for c in chunks]

    embeddings = OpenAIEmbeddings(model=embed_model)
    embedding_dim = len(embeddings.embed_query("test"))

    qdrant_client = QdrantClient(path=str(storage_dir))
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
        )

    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )
    if qdrant_client.count(COLLECTION_NAME).count == 0:
        vector_store.add_documents(chunks)
        print(f"Embedded {len(chunks)} chunks into Qdrant ({storage_dir})")
    else:
        print(f"Loaded Qdrant collection from disk ({storage_dir}) - skipped re-embedding")

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    return retriever, guide_contexts, qdrant_client
