"""Helpers shared by the Streamlit pages."""
from __future__ import annotations

import streamlit as st

from rag_core import auth


def current_user() -> dict:
    """The logged-in user. Pages only run after streamlit_app.py has verified the session."""
    user = st.session_state.get("user")
    if not user:
        st.stop()
    return user


def logout() -> None:
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()


def check_session() -> dict | None:
    token = st.session_state.get("session_token")
    if not token:
        return None
    try:
        return auth.verify_session_token(token)
    except auth.AuthError:
        st.session_state.pop("session_token", None)
        st.session_state.pop("user", None)
        return None


def doc_label(d: dict) -> str:
    return f"{d['filename']}  ·  {d['n_chunks']} chunks"


def fmt_metric(name: str, value: float | None) -> str:
    if value is None:
        return "-"
    if name in ("latency_ms", "tokens"):
        return f"{value:,.0f}"
    if name in ("faithfulness", "answer_relevance", "context_relevance", "correctness"):
        return f"{value:.2f} / 5"
    return f"{value:.0%}"
