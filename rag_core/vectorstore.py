"""Pinecone access with the *user's own* key.

Every uploaded file is a separate NAMESPACE inside one index. Which index?
  1. the index the user picked on the Account page, else
  2. the configured index name (PINECONE_INDEX, default "rag-chatbot") if it exists, else
  3. any existing index that fits our embeddings (dense, 1536 dims, cosine), else
  4. create the configured index (fails on free plans that already hit the index limit,
     with a clear message telling the user what to do).
Each document remembers its index, so chat keeps working even if the choice changes later.
"""
from __future__ import annotations

import time
from functools import lru_cache

from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from .config import get_settings


class VectorStoreError(Exception):
    pass


@lru_cache(maxsize=64)
def _client(api_key: str) -> Pinecone:
    return Pinecone(api_key=api_key, source_tag="rag_mcp_project")


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=get_settings().embedding_model)


def _require(api_key: str) -> Pinecone:
    if not api_key:
        raise VectorStoreError("No Pinecone API key. Save one on the Account page.")
    return _client(api_key)


def is_compatible(info: dict) -> bool:
    """Can we store our vectors in this index?"""
    return (
        info.get("dimension") == get_settings().embedding_dim
        and info.get("metric") == "cosine"
        and info.get("vector_type", "dense") == "dense"
        and not info.get("embed")  # indexes with integrated embedding expect text records, not vectors
    )


def list_compatible_indexes(api_key: str) -> list[str]:
    try:
        infos = [i.to_dict() for i in _require(api_key).list_indexes()]
    except VectorStoreError:
        raise
    except Exception as e:
        raise VectorStoreError(f"Pinecone error: {_short(e)}") from e
    return sorted(i["name"] for i in infos if is_compatible(i))


def resolve_index_name(api_key: str, preferred: str | None = None) -> str:
    """Pick the index for NEW uploads (see module docstring)."""
    s = get_settings()
    pc = _require(api_key)
    compatible = list_compatible_indexes(api_key)
    if preferred:
        if preferred in compatible:
            return preferred
        raise VectorStoreError(
            f"Index '{preferred}' is not usable (it must be dense, {s.embedding_dim} dims, cosine). "
            "Pick another one on the Account page.")
    if s.pinecone_index in compatible:
        return s.pinecone_index
    if compatible:
        return compatible[0]
    try:
        pc.create_index(
            name=s.pinecone_index,
            dimension=s.embedding_dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=s.pinecone_cloud, region=s.pinecone_region),
        )
    except Exception as e:
        msg = str(e)
        if "max serverless indexes" in msg or "FORBIDDEN" in msg:
            raise VectorStoreError(
                "Your Pinecone project has reached its index limit and has no index we can reuse "
                f"(needs: dense, {s.embedding_dim} dimensions, cosine). Delete an unused index in the "
                f"Pinecone console, or create one with {s.embedding_dim} dimensions + cosine, then try again."
            ) from e
        raise VectorStoreError(f"Pinecone error: {_short(e)}") from e
    for _ in range(60):  # wait up to ~60s for the new index
        if pc.describe_index(s.pinecone_index).status["ready"]:
            break
        time.sleep(1)
    return s.pinecone_index


def get_vectorstore(api_key: str, namespace: str, index_name: str) -> PineconeVectorStore:
    index = _require(api_key).Index(index_name)
    return PineconeVectorStore(index=index, embedding=get_embeddings(), namespace=namespace)


def delete_namespace(api_key: str, namespace: str, index_name: str) -> None:
    try:
        _require(api_key).Index(index_name).delete(delete_all=True, namespace=namespace)
    except Exception as e:
        if "not found" not in str(e).lower():  # already gone is fine
            raise VectorStoreError(f"Pinecone error: {_short(e)}") from e


def _short(e: Exception) -> str:
    """Pinecone exceptions include all HTTP headers; keep only the useful message."""
    text = str(e)
    if "HTTP response body:" in text:
        return text.split("HTTP response body:", 1)[1].strip()[:300]
    return text[:300]
