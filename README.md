# RAG Chatbot + LLM-as-Judge Evals (Streamlit)

Chat with your own documents (each user brings their own Pinecone key), prompts versioned in Neon,
LLM-judge evaluation, and the login page for the `rag-chatbot` MCP server's OAuth flow
(claude.ai connectors).

## Run locally
```bash
pip install -r requirements.txt
# create .env with OPENAI_API_KEY, DATABASE_URL, APP_SECRET_KEY (see .streamlit/secrets.toml.example)
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud
1. New app -> this repo, branch `main`, main file `streamlit_app.py`.
2. App settings -> Secrets: paste the keys from `.streamlit/secrets.toml.example` with real values.
   `APP_SECRET_KEY` must be the same as on the MCP server.
3. Give the app URL to the MCP server as `STREAMLIT_URL`.

## Connect from claude.ai
Settings -> Connectors -> Add custom connector -> `https://rag.54-91-102-101.sslip.io/mcp`.
Claude sends you to this app: log in or sign up, click **Allow**, and you are back in Claude, connected.
The connection appears on the Account page as an `OAuth: Claude` key; revoke it to disconnect.

## MCP server (`mcp_server.py`)
Same `rag_core/` as the Streamlit app. Deployed on AWS EC2 behind Caddy:
`https://rag.54-91-102-101.sslip.io/mcp` (systemd unit in `deploy/rag-mcp.service`).

```bash
pip install -r requirements-server.txt -c deploy/constraints.txt
# .env: OPENAI_API_KEY, DATABASE_URL, APP_SECRET_KEY (same as Streamlit)
MCP_TRANSPORT=streamable-http PUBLIC_URL=https://your-host STREAMLIT_URL=https://your-app.streamlit.app python mcp_server.py
RAG_API_KEY=rk_... python mcp_server.py      # stdio for local Claude Desktop / Claude Code
```
Auth: OAuth 2.1 (dynamic client registration + PKCE) with the Streamlit app as the login page,
or `Authorization: Bearer rk_...` with a key from the Account page. Flow: `rag_core/oauth.py`.

Tests: `pip install pytest pytest-asyncio && python -m pytest` (DB tests need `DATABASE_URL`).
