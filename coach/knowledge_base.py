"""Local Qdrant vector store builder for the wellness knowledge base."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from langchain.embeddings import init_embeddings
from langchain_community.document_loaders import TextLoader
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
QDRANT_DIR = Path(os.environ.get("QDRANT_STORAGE_DIR", str(REPO_ROOT / "qdrant_storage")))
COLLECTION_NAME = "wellness_knowledge_base"
DEFAULT_EMBED_MODEL = "text-embedding-3-small"
EMBED_MODEL = os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL)


def build_embeddings(embed_model: str = EMBED_MODEL) -> Any:
    """Create an embeddings client from a `provider:model` spec (bare names default to OpenAI)."""
    provider, sep, model = embed_model.partition(":")
    if sep and provider == "openrouter":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=model,
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            check_embedding_ctx_length=False,
            chunk_size=64,
            model_kwargs={"encoding_format": "float"},
        )
    spec = embed_model if sep else f"openai:{embed_model}"
    return init_embeddings(spec)


def _storage_target(storage_dir: Path, embed_model: str) -> tuple[Path, str]:
    """Isolate Qdrant directory and collection when using a non-default embedder."""
    if embed_model in (DEFAULT_EMBED_MODEL, f"openai:{DEFAULT_EMBED_MODEL}"):
        return storage_dir, COLLECTION_NAME
    suffix = hashlib.sha256(embed_model.encode("utf-8")).hexdigest()[:12]
    return storage_dir / f"embed_{suffix}", f"{COLLECTION_NAME}_{suffix}"


def build_knowledge_base(
    data_dir: Path = DATA_DIR,
    storage_dir: Path = QDRANT_DIR,
    embed_model: str = EMBED_MODEL,
    *,
    embeddings: Any = None,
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

    embedder = embeddings if embeddings is not None else build_embeddings(embed_model)
    embedding_dim = len(embedder.embed_query("test"))

    target_dir, collection_name = _storage_target(storage_dir, embed_model)
    target_dir.mkdir(parents=True, exist_ok=True)
    qdrant_client = QdrantClient(path=str(target_dir))
    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
        )

    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embedder,
    )
    if qdrant_client.count(collection_name).count == 0:
        vector_store.add_documents(chunks)
        print(f"Embedded {len(chunks)} chunks into Qdrant ({target_dir})")
    else:
        print(f"Loaded Qdrant collection from disk ({target_dir}) - skipped re-embedding")

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    return retriever, guide_contexts, qdrant_client
