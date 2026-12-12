r"""The RAG pipeline as a LangGraph graph.

    START -> contextualize -> retrieve -> grade_docs --(relevant docs?)--> generate -> END
                                                      \--(none)----------> refuse   -> END

Per-request dependencies (vector store, prompts) are passed as the graph *context*
(LangGraph Runtime), not stored in state: state is what gets checkpointed to Neon,
and we never want API keys or clients written into checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langchain_pinecone import PineconeVectorStore

from . import db
from .config import get_settings
from .prompts import REFUSAL, fill

HISTORY_TURNS = 6  # messages of history sent to the rewriter / generator


@dataclass
class RagContext:
    vectorstore: PineconeVectorStore
    system_prompt: str  # template with {context}
    rewriter_prompt: str  # template with {history} {question}
    top_k: int = 4
    min_score: float = 0.25


class RagState(MessagesState):
    question: str
    rewritten_query: str
    docs: list[dict]
    answer: str
    refused: bool
    usage: dict


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(model=get_settings().chat_model, temperature=0, stream_usage=True)


def _history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Previous turns only (the last message is the current question)."""
    return messages[:-1][-HISTORY_TURNS:]


def format_context(docs: list[dict]) -> str:
    if not docs:
        return "(no passages retrieved)"
    return "\n\n".join(f"[{d['n']}] (page {d['page'] or '-'})\n{d['text']}" for d in docs)


# ------------------------------------------------------------------ nodes
def contextualize(state: RagState, runtime: Runtime[RagContext]) -> dict:
    history = _history(state["messages"])
    if not any(isinstance(m, HumanMessage) for m in history):
        return {"rewritten_query": state["question"]}  # first turn: nothing to resolve
    text = "\n".join(f"{m.type}: {m.content}" for m in history)
    prompt = fill(runtime.context.rewriter_prompt, history=text, question=state["question"])
    out = get_llm().invoke([HumanMessage(prompt)])
    return {"rewritten_query": str(out.content).strip() or state["question"]}


def retrieve(state: RagState, runtime: Runtime[RagContext]) -> dict:
    ctx = runtime.context
    hits = ctx.vectorstore.similarity_search_with_score(state["rewritten_query"], k=ctx.top_k)
    docs = [
        {
            "chunk_id": doc.metadata.get("chunk_id", ""),
            "page": int(doc.metadata.get("page") or 0),
            "source": doc.metadata.get("source", ""),
            "text": doc.page_content,
            "score": round(float(score), 4),
        }
        for doc, score in hits
    ]
    return {"docs": docs}


def grade_docs(state: RagState, runtime: Runtime[RagContext]) -> dict:
    """Cheap relevance filter: drop chunks whose similarity is below a threshold."""
    kept = [d for d in state["docs"] if d["score"] >= runtime.context.min_score]
    for n, d in enumerate(kept, start=1):
        d["n"] = n  # citation number shown to the model and the user
    return {"docs": kept}


def route_after_grading(state: RagState) -> str:
    return "generate" if state["docs"] else "refuse"


def generate(state: RagState, runtime: Runtime[RagContext]) -> dict:
    system = fill(runtime.context.system_prompt, context=format_context(state["docs"]))
    msgs = [SystemMessage(system), *_history(state["messages"]), HumanMessage(state["question"])]
    out = get_llm().invoke(msgs)
    answer = str(out.content).strip()
    usage = dict(out.usage_metadata or {})
    return {
        "answer": answer,
        "refused": is_refusal(answer),
        "usage": {"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)},
        "messages": [AIMessage(answer)],
    }


def refuse(state: RagState) -> dict:
    return {"answer": REFUSAL, "refused": True, "usage": {}, "messages": [AIMessage(REFUSAL)]}


def is_refusal(answer: str) -> bool:
    return REFUSAL.lower().rstrip(".") in answer.lower()


# ------------------------------------------------------------------ build
def build_graph(checkpointer: Any = None):
    g = StateGraph(RagState, context_schema=RagContext)
    g.add_node("contextualize", contextualize)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_docs", grade_docs)
    g.add_node("generate", generate)
    g.add_node("refuse", refuse)
    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "retrieve")
    g.add_edge("retrieve", "grade_docs")
    g.add_conditional_edges("grade_docs", route_after_grading, ["generate", "refuse"])
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile(checkpointer=checkpointer)


@lru_cache(maxsize=1)
def get_checkpointer() -> PostgresSaver:
    return PostgresSaver(db.get_pool())


@lru_cache(maxsize=1)
def get_chat_graph():
    """With memory in Neon: used for real conversations."""
    return build_graph(get_checkpointer())


@lru_cache(maxsize=1)
def get_stateless_graph():
    """No memory: used for evals, so every test case is independent."""
    return build_graph(None)
