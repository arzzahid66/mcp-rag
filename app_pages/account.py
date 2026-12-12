import json
import sys
from pathlib import Path

import streamlit as st

from rag_core import auth
from rag_core.vectorstore import VectorStoreError, list_compatible_indexes
from ui_common import current_user

user = current_user()
uid = user["id"]
st.title("🔑 Account")
st.write(f"Signed in as **{user['email']}**")

# ------------------------------------------------------------ Pinecone
st.subheader("Pinecone API key")
st.caption("Stored encrypted in Neon (Fernet). Your documents live in YOUR Pinecone project, "
           "index `rag-chatbot`, one namespace per file.")
if auth.has_own_pinecone_key(uid):
    st.success("A Pinecone key is saved.")
with st.form("pinecone"):
    key = st.text_input("Pinecone API key", type="password", placeholder="pcsk_…")
    if st.form_submit_button("Save key"):
        try:
            auth.save_pinecone_key(uid, key)
            st.success("Saved.")
        except auth.AuthError as e:
            st.error(str(e))

if auth.get_pinecone_key(uid):
    st.markdown("**Pinecone index for new uploads**")
    st.caption("Free Pinecone plans allow only 5 indexes, so we reuse one of yours. Each file gets its own "
               "namespace, so your existing data in that index is not touched.")
    try:
        compatible = list_compatible_indexes(auth.get_pinecone_key(uid))
    except VectorStoreError as e:
        st.error(str(e))
        compatible = []
    current = auth.get_pinecone_index(uid)
    options = [""] + compatible + ([current] if current and current not in compatible else [])
    choice = st.selectbox(
        "Index (dense · 1536 dims · cosine)", options, index=options.index(current or ""),
        format_func=lambda x: x or "Automatic (reuse a compatible index, or create 'rag-chatbot')",
    )
    if choice != (current or ""):
        auth.set_pinecone_index(uid, choice or None)
        st.success(f"New uploads will use: {choice or 'automatic choice'}")
    if not compatible:
        st.info("No compatible index found. One called 'rag-chatbot' will be created on first upload "
                "(needs a free index slot).")

# ------------------------------------------------------------ MCP API keys
st.subheader("MCP API keys")
st.caption("Use an API key to connect Claude Desktop / Claude Code / any MCP client to your documents. "
           "Only a hash is stored; the key is shown once.")
with st.form("new_key", clear_on_submit=True):
    label = st.text_input("Label", placeholder="e.g. Claude Desktop on laptop")
    if st.form_submit_button("Create API key", type="primary"):
        st.session_state.new_api_key = auth.create_api_key(uid, label)

if new := st.session_state.get("new_api_key"):
    st.warning("Copy this key now. It will not be shown again.")
    st.code(new, language=None)
    project = Path(__file__).resolve().parent.parent
    cfg = {"mcpServers": {"rag-chatbot": {
        "command": sys.executable,
        "args": [str(project / "mcp_server.py")],
        "env": {"RAG_API_KEY": new, "MCP_TRANSPORT": "stdio"},
    }}}
    with st.expander("Claude Desktop config (stdio)"):
        st.code(json.dumps(cfg, indent=2), language="json")
    with st.expander("Remote client (streamable-http)"):
        st.code(f'Run:  MCP_TRANSPORT=streamable-http python mcp_server.py\n'
                f'URL:  http://127.0.0.1:8000/mcp\nHeader:  Authorization: Bearer {new}', language=None)
    if st.button("I have copied it"):
        del st.session_state.new_api_key
        st.rerun()

keys = auth.list_api_keys(uid)
if keys:
    for k in keys:
        c1, c2, c3, c4 = st.columns([2, 3, 3, 1])
        c1.code(k["key_prefix"] + "…", language=None)
        c2.write(k["label"] or "-")
        status = "revoked" if k["revoked_at"] else (
            f"last used {k['last_used_at']:%Y-%m-%d %H:%M}" if k["last_used_at"] else "never used")
        c3.caption(status)
        if not k["revoked_at"] and c4.button("Revoke", key=f"rev{k['id']}"):
            auth.revoke_api_key(uid, k["id"])
            st.rerun()
