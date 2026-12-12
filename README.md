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
