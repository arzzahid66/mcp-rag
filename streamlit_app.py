"""Entry point:  streamlit run streamlit_app.py

Login / sign-up gate first; after login, a multi-page app (Chat, Prompts, Evaluation, Account).
"""
import html
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from rag_core import auth, oauth  # noqa: E402
from rag_core.db import migrate  # noqa: E402
from ui_common import check_session, logout  # noqa: E402

st.set_page_config(page_title="RAG Chatbot + Evals", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Preparing database…")
def _setup() -> bool:
    migrate()  # idempotent: creates tables + default prompts on first run
    return True


_setup()


def login_screen() -> None:
    st.title("📚 RAG Chatbot")
    st.caption("Chat with your own documents · prompts versioned in Neon · LLM-as-judge evaluation · MCP server")
    left, _ = st.columns([1, 1])
    with left:
        tab_login, tab_signup = st.tabs(["Log in", "Sign up"])
        with tab_login, st.form("login"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary", width="stretch"):
                _do(lambda: auth.login(email, password))
        with tab_signup, st.form("signup"):
            email = st.text_input("Email", key="su_email")
            password = st.text_input("Password (min 8 characters)", type="password", key="su_pw")
            confirm = st.text_input("Confirm password", type="password", key="su_pw2")
            if st.form_submit_button("Create account", type="primary", width="stretch"):
                if password != confirm:
                    st.error("Passwords do not match.")
                else:
                    _do(lambda: auth.signup(email, password))


def _do(action) -> None:
    try:
        user = action()
    except auth.AuthError as e:
        st.error(str(e))
        return
    st.session_state.user = {"id": user["id"], "email": user["email"]}
    st.session_state.session_token = auth.issue_session_token(user)
    st.rerun()


def oauth_consent(user: dict) -> None:
    """Shown when Claude (or another MCP client) sent the user here to log in (OAuth /authorize)."""
    token = st.session_state.mcp_auth
    try:
        req = oauth.read_request(token)
    except auth.AuthError as e:
        st.error(str(e))
        if st.button("Continue to the app"):
            st.session_state.pop("mcp_auth", None)
            st.query_params.clear()
            st.rerun()
        return
    allow = oauth.approval_url(token, user, approved=True)
    deny = oauth.approval_url(token, user, approved=False)
    st.title("🔌 Connect to your RAG Chatbot")
    st.write(f"**{req['client_name']}** wants to use your account **{user['email']}**: read and upload "
             "your documents, chat with them, manage prompts and run evaluations.")
    st.caption("You can disconnect any time by revoking its `OAuth:` key on the Account page.")
    # A component iframe may navigate the whole tab on a click, which a normal Streamlit link cannot.
    btn = ("display:inline-block;padding:.6rem 1.4rem;margin-right:.6rem;border-radius:.5rem;"
           "font:600 1rem system-ui,sans-serif;text-decoration:none;")
    components.html(
        f'<a href="{html.escape(allow)}" target="_top" style="{btn}background:#ff4b4b;color:#fff">Allow</a>'
        f'<a href="{html.escape(deny)}" target="_top" style="{btn}border:1px solid #ccc;color:#333">Cancel</a>',
        height=60)


if "mcp_auth" in st.query_params:  # keep it across the login rerun
    st.session_state.mcp_auth = st.query_params["mcp_auth"]

user = check_session()
if not user:
    if st.session_state.get("mcp_auth"):
        st.info("Log in (or sign up) to connect Claude to your account.")
    login_screen()
    st.stop()
st.session_state.user = user

if st.session_state.get("mcp_auth"):
    oauth_consent(user)
    st.stop()

with st.sidebar:
    st.caption(f"Signed in as **{user['email']}**")
    if st.button("Log out", width="stretch"):
        logout()

pages = [
    st.Page("app_pages/chat.py", title="Chat", icon="💬", default=True),
    st.Page("app_pages/prompts.py", title="Prompts", icon="📝"),
    st.Page("app_pages/evaluation.py", title="Evaluation", icon="🧪"),
    st.Page("app_pages/account.py", title="Account", icon="🔑"),
]
st.navigation(pages).run()
