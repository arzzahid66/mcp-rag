"""Public API of the app. Streamlit, the MCP server and the eval runner call ONLY this.

Every function takes user_id first and only ever touches that user's rows:
this is where multi-user isolation is enforced.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Iterator

from langchain_core.messages import AIMessageChunk, HumanMessage

from . import auth, db
from .config import get_settings
from .graph import RagContext, get_chat_graph, get_stateless_graph
from .ingest import IngestResult, ProgressFn, ingest
from .prompts import get_prompt
from .vectorstore import delete_namespace, get_vectorstore


class ServiceError(Exception):
    """User-facing error (safe message)."""


class NotFoundError(ServiceError):
    pass


@dataclass
class ChatResult:
    answer: str
    refused: bool
    citations: list[dict] = field(default_factory=list)
    rewritten_query: str = ""
    prompt_version: int = 0
    latency_ms: int = 0
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ documents
def _pinecone_key(user_id: int) -> str:
    key = auth.get_pinecone_key(user_id)
    if not key:
        raise ServiceError("No Pinecone API key saved. Add one on the Account page first.")
    return key


def upload_file(user_id: int, filename: str, data: bytes, progress: ProgressFn | None = None) -> IngestResult:
    return ingest(user_id, filename, data, _pinecone_key(user_id), progress, auth.get_pinecone_index(user_id))


def list_documents(user_id: int) -> list[dict]:
    return db.fetch_all(
        "SELECT id, namespace, filename, n_chunks, pinecone_index, uploaded_at FROM documents WHERE user_id=%s ORDER BY uploaded_at DESC",
        (user_id,),
    )


def _index_of(doc: dict) -> str:
    # Documents uploaded before we stored the index lived in the configured default index.
    return doc.get("pinecone_index") or get_settings().pinecone_index


def get_document(user_id: int, namespace: str) -> dict:
    row = db.fetch_one("SELECT * FROM documents WHERE user_id=%s AND namespace=%s", (user_id, namespace))
    if not row:  # also covers "belongs to another user": we never confirm it exists
        raise NotFoundError(f"Document '{namespace}' not found.")
    return row


def delete_document(user_id: int, namespace: str) -> None:
    doc = get_document(user_id, namespace)
    delete_namespace(_pinecone_key(user_id), namespace, _index_of(doc))
    db.execute("DELETE FROM documents WHERE user_id=%s AND namespace=%s", (user_id, namespace))


def get_chunks(user_id: int, namespace: str) -> list[dict]:
    doc = get_document(user_id, namespace)
    return db.fetch_all("SELECT chunk_id, idx, page, text FROM chunks WHERE document_id=%s ORDER BY idx", (doc["id"],))


# ------------------------------------------------------------------ chat
def _context(user_id: int, namespace: str, prompt_version: int | None) -> tuple[RagContext, int]:
    doc = get_document(user_id, namespace)
    s = get_settings()
    system = get_prompt("rag_system", prompt_version)
    ctx = RagContext(
        vectorstore=get_vectorstore(_pinecone_key(user_id), namespace, _index_of(doc)),
        system_prompt=system["content"],
        rewriter_prompt=get_prompt("query_rewriter")["content"],
        top_k=s.top_k,
        min_score=s.min_score,
    )
    return ctx, system["version"]


def _thread(user_id: int, namespace: str, thread_id: str) -> dict:
    # Prefix with user + document so one user's thread id can never load another user's memory.
    return {"configurable": {"thread_id": f"u{user_id}:{namespace}:{thread_id}"}}


def _result(state: dict, version: int, started: float) -> ChatResult:
    return ChatResult(
        answer=state["answer"],
        refused=state["refused"],
        citations=state.get("docs", []),
        rewritten_query=state.get("rewritten_query", ""),
        prompt_version=version,
        latency_ms=int((time.perf_counter() - started) * 1000),
        usage=state.get("usage") or {},
    )


def _log(user_id: int, namespace: str, thread_id: str, question: str, r: ChatResult) -> None:
    from psycopg.types.json import Jsonb

    db.execute(
        """INSERT INTO chat_logs (user_id, thread_id, namespace, question, answer, contexts, prompt_version,
                                  refused, latency_ms, tokens_in, tokens_out)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (user_id, thread_id, namespace, question, r.answer, Jsonb(r.citations), r.prompt_version, r.refused,
         r.latency_ms, r.usage.get("input_tokens"), r.usage.get("output_tokens")),
    )


def chat(user_id: int, namespace: str, question: str, thread_id: str = "default", prompt_version: int | None = None) -> ChatResult:
    question = question.strip()
    if not question:
        raise ServiceError("Question is empty.")
    ctx, version = _context(user_id, namespace, prompt_version)
    started = time.perf_counter()
    state = get_chat_graph().invoke(
        {"messages": [HumanMessage(question)], "question": question}, _thread(user_id, namespace, thread_id), context=ctx
    )
    result = _result(state, version, started)
    _log(user_id, namespace, thread_id, question, result)
    return result


def chat_stream(
    user_id: int, namespace: str, question: str, thread_id: str = "default", prompt_version: int | None = None
) -> Iterator[str | ChatResult]:
    """Yield answer tokens (str) as they arrive, then the final ChatResult."""
    question = question.strip()
    if not question:
        raise ServiceError("Question is empty.")
    ctx, version = _context(user_id, namespace, prompt_version)
    started = time.perf_counter()
    final: dict = {}
    for mode, payload in get_chat_graph().stream(
        {"messages": [HumanMessage(question)], "question": question},
        _thread(user_id, namespace, thread_id),
        context=ctx,
        stream_mode=["messages", "values"],
    ):
        if mode == "messages":
            chunk, meta = payload
            # Only real token chunks. The node's final AIMessage is also emitted in this stream;
            # yielding it too would print the answer twice.
            if meta.get("langgraph_node") == "generate" and isinstance(chunk, AIMessageChunk) and chunk.content:
                yield str(chunk.content)
        else:
            final = payload
    result = _result(final, version, started)
    if result.refused and final.get("docs") == []:
        yield result.answer  # the refuse node does not call the LLM, so nothing was streamed
    _log(user_id, namespace, thread_id, question, result)
    yield result


def answer_once(user_id: int, namespace: str, question: str, prompt_version: int | None = None) -> ChatResult:
    """Stateless answer (no memory, no chat log). Used by the eval runner."""
    ctx, version = _context(user_id, namespace, prompt_version)
    started = time.perf_counter()
    state = get_stateless_graph().invoke({"messages": [HumanMessage(question)], "question": question}, context=ctx)
    return _result(state, version, started)


def get_history(user_id: int, namespace: str, thread_id: str) -> list[dict]:
    snap = get_chat_graph().get_state(_thread(user_id, namespace, thread_id))
    msgs = (snap.values or {}).get("messages", []) if snap else []
    return [{"role": "user" if m.type == "human" else "assistant", "content": m.content} for m in msgs]
