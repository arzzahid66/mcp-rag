import uuid

import streamlit as st

from rag_core import auth, prompts, service
from rag_core.ingest import SUPPORTED, IngestError
from rag_core.vectorstore import VectorStoreError
from ui_common import current_user, doc_label

user = current_user()
uid = user["id"]
st.session_state.setdefault("thread_id", uuid.uuid4().hex[:12])

# ------------------------------------------------------------ sidebar: upload + pick document
with st.sidebar:
    st.subheader("Documents")
    if not auth.has_own_pinecone_key(uid) and not auth.get_pinecone_key(uid):
        st.warning("Save your Pinecone API key on the **Account** page first.")
    up = st.file_uploader("Upload a file", type=[e.lstrip(".") for e in sorted(SUPPORTED)])
    if up is not None and st.button("Add to my documents", type="primary", width="stretch"):
        bar = st.progress(0.0, "Starting…")
        try:
            res = service.upload_file(uid, up.name, up.getvalue(), lambda p, m: bar.progress(min(p, 1.0), m))
            st.session_state.namespace = res.namespace
            st.success("Already uploaded, reusing it." if res.already_existed else f"Indexed {res.n_chunks} chunks.")
        except (IngestError, VectorStoreError, service.ServiceError) as e:
            st.error(str(e))

    docs = service.list_documents(uid)
    if not docs:
        st.info("No documents yet.")
if not docs:
    st.title("💬 Chat")
    st.write("Upload a PDF, DOCX, TXT or MD file in the sidebar to start.")
    st.stop()
with st.sidebar:
    by_ns = {d["namespace"]: d for d in docs}
    default = list(by_ns).index(st.session_state.get("namespace")) if st.session_state.get("namespace") in by_ns else 0
    namespace = st.selectbox("Chat with", list(by_ns), index=default, format_func=lambda n: doc_label(by_ns[n]))
    if namespace != st.session_state.get("namespace"):
        st.session_state.namespace = namespace
        st.session_state.thread_id = uuid.uuid4().hex[:12]

    with st.expander("Settings"):
        versions = prompts.list_versions("rag_system")
        active = next(v["version"] for v in versions if v["is_active"])
        prompt_version = st.selectbox(
            "System prompt version", [v["version"] for v in versions],
            index=[v["version"] for v in versions].index(active),
            format_func=lambda v: f"v{v}" + (" (active)" if v == active else ""),
        )
        if st.button("Delete this document", type="secondary"):
            service.delete_document(uid, namespace)
            st.session_state.pop("namespace", None)
            st.rerun()

    if st.button("➕ New conversation", width="stretch"):
        st.session_state.thread_id = uuid.uuid4().hex[:12]
        st.rerun()

# ------------------------------------------------------------ chat
st.title(f"💬 {by_ns[namespace]['filename']}")
thread = st.session_state.thread_id
cache_key = f"msgs:{namespace}:{thread}"
if cache_key not in st.session_state:  # memory lives in Neon (LangGraph checkpointer)
    st.session_state[cache_key] = service.get_history(uid, namespace, thread)
messages: list[dict] = st.session_state[cache_key]


def show_sources(meta: dict) -> None:
    cites = meta.get("citations") or []
    caption = f"prompt v{meta.get('prompt_version')} · {meta.get('latency_ms', 0):,} ms"
    if meta.get("rewritten_query"):
        caption += f" · searched: “{meta['rewritten_query']}”"
    st.caption(caption)
    if cites:
        with st.expander(f"Sources ({len(cites)})"):
            for c in cites:
                st.markdown(f"**[{c['n']}]** page {c['page'] or '-'} · similarity {c['score']:.3f}")
                st.text(c["text"][:1200])


for m in messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("meta"):
            show_sources(m["meta"])

if question := st.chat_input("Ask something about this document…"):
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        final = {}

        def tokens():
            for item in service.chat_stream(uid, namespace, question, thread, prompt_version):
                if isinstance(item, str):
                    yield item
                else:
                    final["result"] = item

        try:
            st.write_stream(tokens())
            r = final["result"]
            meta = {"citations": r.citations, "prompt_version": r.prompt_version, "latency_ms": r.latency_ms,
                    "rewritten_query": r.rewritten_query if r.rewritten_query != question else ""}
            show_sources(meta)
            messages.append({"role": "assistant", "content": r.answer, "meta": meta})
        except (service.ServiceError, VectorStoreError) as e:
            st.error(str(e))
