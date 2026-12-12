"""rag-chatbot MCP server: upload documents, chat with them, manage prompts, run evals.

Transports (same switch as Agent_Mcp/my_mcp_server.py):
    stdio            (default)  local clients like Claude Desktop / Claude Code.
                                The user is identified by RAG_API_KEY in the environment.
    streamable-http             remote clients. Every request must carry `Authorization: Bearer rk_...`.
                                Two ways to get one: paste an Account-page key, or let the client run
                                OAuth 2.1 (claude.ai connectors): this server is the authorization
                                server and sends the browser to the Streamlit login (STREAMLIT_URL).

Run:   python mcp_server.py
Debug: npx @modelcontextprotocol/inspector ..\\.venv\\Scripts\\python.exe mcp_server.py

Professional patterns used here (look for them):
  * Auth outside the tools: passwords never pass through the LLM; tools only see "current user".
  * Typed Pydantic outputs  -> clients get an outputSchema + structuredContent.
  * Tool annotations        -> readOnly / destructive / idempotent hints for the client UI.
  * Progress + logging      -> ctx.report_progress / ctx.info during long jobs.
  * Clear, actionable errors via ToolError; unexpected errors are logged, never leaked.
  * Blocking work runs in a worker thread, so one slow eval never freezes the server.
"""
from __future__ import annotations

import base64
import html
import logging
import os
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any, Callable, TypeVar
from urllib.parse import urlencode

import anyio
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).parent / ".env")  # before rag_core reads settings

from mcp.server.auth.middleware.auth_context import get_access_token  # noqa: E402
from mcp.server.auth.provider import (  # noqa: E402
    AccessToken, AuthorizationCode, AuthorizationParams, AuthorizeError, RefreshToken, TokenError,
    construct_redirect_uri,
)
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions, RevocationOptions  # noqa: E402
from mcp.server.fastmcp import Context, FastMCP  # noqa: E402
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import HTMLResponse, RedirectResponse, Response  # noqa: E402

from rag_core import auth, oauth, prompts, service  # noqa: E402
from rag_core.db import close_pool  # noqa: E402
from rag_core.eval import dataset as ds  # noqa: E402
from rag_core.eval import runner  # noqa: E402
from rag_core.ingest import IngestError  # noqa: E402
from rag_core.vectorstore import VectorStoreError  # noqa: E402

log = logging.getLogger("rag-mcp")
TRANSPORT = os.getenv("MCP_TRANSPORT", "stdio")
HOST, PORT = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8000"))
SCOPE = "rag"
T = TypeVar("T")

# Errors whose message is safe and useful to show to the model / user.
EXPECTED_ERRORS = (service.ServiceError, auth.AuthError, IngestError, VectorStoreError, LookupError, ValueError)


# ============================================================ auth
PUBLIC_URL = os.getenv("PUBLIC_URL", f"http://{HOST}:{PORT}").rstrip("/")
STREAMLIT_URL = os.getenv("STREAMLIT_URL", "").rstrip("/")  # the login page OAuth sends people to


class RagOAuthProvider:
    """OAuth 2.1 authorization server for claude.ai connectors (see rag_core/oauth.py for the flow).

    Access tokens are ordinary `rk_` API keys, so `Authorization: Bearer rk_...` from the
    Account page keeps working exactly as before (Claude Code --header, scripts, CI).
    """

    # ---- dynamic client registration
    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        info = await anyio.to_thread.run_sync(oauth.get_client, client_id)
        return OAuthClientInformationFull.model_validate(info) if info else None

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        await anyio.to_thread.run_sync(oauth.save_client, client_info.client_id,
                                       client_info.model_dump(mode="json", exclude_none=True))

    # ---- /authorize: send the browser to the Streamlit login page
    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        if not STREAMLIT_URL:
            raise AuthorizeError("server_error", "STREAMLIT_URL is not configured on the MCP server.")
        request = oauth.sign_request({
            "client_id": client.client_id,
            "client_name": client.client_name or "an MCP client",
            "redirect_uri": str(params.redirect_uri),
            "redirect_uri_explicit": params.redirect_uri_provided_explicitly,
            "code_challenge": params.code_challenge,
            "state": params.state,
            "scopes": params.scopes or [SCOPE],
            "resource": params.resource,
        }, callback_url=f"{PUBLIC_URL}/oauth/callback")
        return f"{STREAMLIT_URL}/?{urlencode({'mcp_auth': request})}"

    # ---- /token: authorization_code grant
    async def load_authorization_code(self, client: OAuthClientInformationFull, authorization_code: str
                                      ) -> AuthorizationCode | None:
        d = await anyio.to_thread.run_sync(oauth.load_code, client.client_id, authorization_code)
        if not d:
            return None
        return AuthorizationCode(code=authorization_code, scopes=d["scopes"], expires_at=d["expires_at"],
                                 client_id=client.client_id, code_challenge=d["code_challenge"],
                                 redirect_uri=d["redirect_uri"],
                                 redirect_uri_provided_explicitly=d["redirect_uri_explicit"],
                                 resource=d.get("resource"), subject=str(d["user_id"]))

    async def exchange_authorization_code(self, client: OAuthClientInformationFull,
                                          authorization_code: AuthorizationCode) -> OAuthToken:
        if not await anyio.to_thread.run_sync(oauth.consume_code, authorization_code.code):
            raise TokenError("invalid_grant", "Authorization code was already used.")
        return await self._issue(client, int(authorization_code.subject), authorization_code.scopes,
                                 authorization_code.resource)

    # ---- /token: refresh_token grant (rotates both tokens)
    async def load_refresh_token(self, client: OAuthClientInformationFull, refresh_token: str) -> RefreshToken | None:
        row = await anyio.to_thread.run_sync(oauth.load_refresh, client.client_id, refresh_token)
        if not row:
            return None
        return RefreshToken(token=refresh_token, client_id=client.client_id, scopes=row["scopes"].split(),
                            resource=row["resource"], subject=str(row["user_id"]))

    async def exchange_refresh_token(self, client: OAuthClientInformationFull, refresh_token: RefreshToken,
                                     scopes: list[str]) -> OAuthToken:
        if not await anyio.to_thread.run_sync(oauth.revoke_refresh, refresh_token.token):
            raise TokenError("invalid_grant", "Refresh token was already used.")
        return await self._issue(client, int(refresh_token.subject), scopes or refresh_token.scopes,
                                 refresh_token.resource)

    async def _issue(self, client: OAuthClientInformationFull, user_id: int, scopes: list[str],
                     resource: str | None) -> OAuthToken:
        access, refresh = await anyio.to_thread.run_sync(
            oauth.issue_tokens, user_id, client.client_id, client.client_name or "MCP client", scopes, resource)
        return OAuthToken(access_token=access, token_type="Bearer", scope=" ".join(scopes), refresh_token=refresh)

    # ---- every MCP request: Bearer token -> user (OAuth tokens and Account-page keys alike)
    async def load_access_token(self, token: str) -> AccessToken | None:
        try:
            user = await anyio.to_thread.run_sync(auth.verify_api_key, token)
        except auth.AuthError:
            return None
        return AccessToken(token=token, client_id=f"user-{user['id']}", scopes=[SCOPE],
                           subject=str(user["id"]), claims={"email": user["email"]})

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        if isinstance(token, RefreshToken):
            await anyio.to_thread.run_sync(oauth.revoke_refresh, token.token)
        else:
            await anyio.to_thread.run_sync(oauth.revoke_access, token.token)


def _error_page(message: str, status: int = 400) -> HTMLResponse:
    return HTMLResponse(f"<!doctype html><meta charset=utf-8><title>Sign-in failed</title>"
                        f"<body style='font-family:system-ui;max-width:32rem;margin:4rem auto'>"
                        f"<h2>Could not connect</h2><p>{html.escape(message)}</p></body>", status_code=status)


async def oauth_callback(request: Request) -> Response:
    """Streamlit sends the browser here after the user logged in and clicked Allow / Cancel."""
    try:
        ticket, req = oauth.read_ticket(request.query_params.get("ticket", ""))
    except auth.AuthError as e:
        return _error_page(str(e))
    if not ticket.get("ok") or not ticket.get("sub"):
        return RedirectResponse(construct_redirect_uri(req["redirect_uri"], error="access_denied",
                                                       error_description="The user cancelled.", state=req["state"]),
                                status_code=302)
    data = {k: req[k] for k in ("redirect_uri", "redirect_uri_explicit", "code_challenge", "scopes", "resource")}
    try:
        code = await anyio.to_thread.run_sync(oauth.create_code, ticket["jti"], req["client_id"],
                                              int(ticket["sub"]), data)
    except auth.AuthError as e:
        return _error_page(str(e))
    log.info("OAuth: user %s authorized client %s", ticket["sub"], req["client_id"])
    return RedirectResponse(construct_redirect_uri(req["redirect_uri"], code=code, state=req["state"]),
                            status_code=302)


_stdio_user: dict | None = None


def current_user() -> dict:
    """Who is calling? HTTP: from the verified bearer token. stdio: from RAG_API_KEY."""
    global _stdio_user
    token = get_access_token()
    if token is not None:
        return {"id": int(token.subject), "email": (token.claims or {}).get("email", "")}
    if TRANSPORT == "stdio":
        if _stdio_user is None:
            try:
                _stdio_user = auth.verify_api_key(os.getenv("RAG_API_KEY", ""))
            except auth.AuthError as e:
                raise ToolError(f"{e} Create a key on the Streamlit Account page and set RAG_API_KEY "
                                "in this server's environment.") from None
        return _stdio_user
    raise ToolError("Unauthorized.")  # not reachable: the HTTP middleware already rejects it


async def call(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run blocking service code in a worker thread and translate errors for the client."""
    try:
        return await anyio.to_thread.run_sync(partial(fn, *args, **kwargs))
    except ToolError:
        raise
    except EXPECTED_ERRORS as e:
        raise ToolError(str(e)) from None
    except Exception:
        log.exception("Unexpected error in %s", getattr(fn, "__name__", fn))
        raise ToolError("Internal server error. Check the server logs.") from None


def progress_bridge(ctx: Context) -> Callable[[float, float], None]:
    """Lets code running in a worker thread report MCP progress (an async call) safely."""
    def report(done: float, total: float = 1.0) -> None:
        try:
            anyio.from_thread.run(ctx.report_progress, float(done), float(total))
        except Exception:
            pass  # progress is best-effort; never fail the job because of it
    return report


# ============================================================ server
@asynccontextmanager
async def lifespan(_server: FastMCP):
    log.info("rag-chatbot MCP starting (transport=%s)", TRANSPORT)
    if TRANSPORT != "stdio":
        await anyio.to_thread.run_sync(oauth.ensure_tables)
        if not STREAMLIT_URL:
            log.warning("STREAMLIT_URL is not set: OAuth logins (claude.ai connectors) will fail.")
    try:
        yield {}
    finally:
        close_pool()


INSTRUCTIONS = """Chat with the user's own documents (RAG) and evaluate answer quality.
Typical flow: list_documents -> (upload_document) -> chat(namespace=...).
To measure quality: generate_eval_dataset -> run_evaluation -> compare_eval_runs.
Prompts are versioned: create_prompt_version then run_evaluation(prompt_version=N) BEFORE activate_prompt.
Always cite sources from `citations` when relaying an answer."""

_http_kwargs: dict[str, Any] = {}
if TRANSPORT != "stdio":
    _http_kwargs = {
        "auth_server_provider": RagOAuthProvider(),
        "auth": AuthSettings(
            issuer_url=PUBLIC_URL, resource_server_url=f"{PUBLIC_URL}/mcp", required_scopes=[SCOPE],
            client_registration_options=ClientRegistrationOptions(enabled=True, valid_scopes=[SCOPE],
                                                                  default_scopes=[SCOPE]),
            revocation_options=RevocationOptions(enabled=True),
            validate_token_resource=False),  # Account-page keys are not audience-bound
    }

mcp = FastMCP("rag-chatbot", instructions=INSTRUCTIONS, host=HOST, port=PORT, lifespan=lifespan, **_http_kwargs)
if TRANSPORT != "stdio":
    mcp.custom_route("/oauth/callback", methods=["GET"])(oauth_callback)

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


# ============================================================ output models
class WhoAmI(BaseModel):
    user_id: int
    email: str
    has_pinecone_key: bool
    transport: str


class DocumentInfo(BaseModel):
    namespace: str = Field(description="Pass this to chat / eval tools.")
    filename: str
    n_chunks: int
    uploaded_at: str


class UploadResult(DocumentInfo):
    already_existed: bool = Field(description="True if the same file was uploaded before (no re-embedding).")


class Citation(BaseModel):
    n: int = Field(description="Citation number used in the answer, e.g. [1].")
    page: int
    score: float = Field(description="Cosine similarity of the chunk to the query.")
    text: str


class ChatAnswer(BaseModel):
    answer: str
    refused: bool = Field(description="True when the document did not contain the answer.")
    citations: list[Citation]
    rewritten_query: str
    prompt_version: int
    latency_ms: int


class PromptInfo(BaseModel):
    name: str
    version: int
    is_active: bool
    notes: str
    content: str | None = None


class DatasetInfo(BaseModel):
    dataset_id: int
    name: str
    namespace: str
    n_cases: int


class EvalRunInfo(BaseModel):
    run_id: int
    dataset_id: int
    prompt_version: int
    status: str
    summary: dict[str, float] = Field(description="Mean of each metric. Judge scores are 1-5; rates are 0-1.")
    failed_cases: list[dict] = Field(default_factory=list, description="Cases that did not pass, with judge reasoning.")


class MetricDelta(BaseModel):
    a: float
    b: float
    delta: float
    better: bool | None


class Comparison(BaseModel):
    run_a: int
    run_b: int
    prompt_a: int
    prompt_b: int
    metrics: dict[str, MetricDelta]
    regressions: list[dict] = Field(description="Cases that passed in A but fail in B.")
    improvements: list[dict]


def _doc(d: dict) -> DocumentInfo:
    return DocumentInfo(namespace=d["namespace"], filename=d["filename"], n_chunks=d["n_chunks"],
                        uploaded_at=d["uploaded_at"].isoformat())


def _run_info(user_id: int, run_id: int, include_failures: bool = True) -> EvalRunInfo:
    run = runner.get_run(user_id, run_id)
    failed = []
    if include_failures:
        for r in runner.get_results(user_id, run_id):
            if not r["scores"].get("passed"):
                failed.append({"case_id": r["case_id"], "question": r["question"], "answer": r["answer"][:500],
                               "scores": r["scores"], "judge_reasoning": r["judge_reasoning"]})
    return EvalRunInfo(run_id=run_id, dataset_id=run["dataset_id"], prompt_version=run["prompt_version"],
                       status=run["status"], summary=run["summary"] or {}, failed_cases=failed[:20])


# ============================================================ tools: account & documents
@mcp.tool(annotations=READ_ONLY)
async def whoami() -> WhoAmI:
    """Show which account this MCP connection is using and whether a Pinecone key is saved."""
    user = current_user()
    has = await call(auth.has_own_pinecone_key, user["id"])
    return WhoAmI(user_id=user["id"], email=user["email"], has_pinecone_key=has, transport=TRANSPORT)


@mcp.tool(annotations=READ_ONLY)
async def list_documents() -> list[DocumentInfo]:
    """List the documents you have uploaded. Use the `namespace` with `chat`."""
    user = current_user()
    return [_doc(d) for d in await call(service.list_documents, user["id"])]


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, idempotentHint=True, openWorldHint=True))
async def upload_document(filename: str, content_base64: str | None = None, file_path: str | None = None,
                          ctx: Context | None = None) -> UploadResult:
    """Upload a PDF, TXT, MD or DOCX file so you can chat with it.

    Give EITHER content_base64 (the file bytes, base64-encoded) OR file_path (a path on the
    server machine; only allowed for local stdio connections). Uploading the same file twice is
    free: it returns the existing document. Uses the Pinecone key saved on your account.
    """
    user = current_user()
    if bool(content_base64) == bool(file_path):
        raise ToolError("Provide exactly one of content_base64 or file_path.")
    if file_path:
        if TRANSPORT != "stdio":  # never let a remote caller read files from the server's disk
            raise ToolError("file_path is only allowed over stdio. Send content_base64 instead.")
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise ToolError(f"File not found: {path}")
        data = path.read_bytes()
    else:
        try:
            data = base64.b64decode(content_base64 or "", validate=True)
        except ValueError:
            raise ToolError("content_base64 is not valid base64.") from None
    report = progress_bridge(ctx) if ctx else None
    if ctx:
        await ctx.info(f"Ingesting {filename} ({len(data):,} bytes)")
    res = await call(service.upload_file, user["id"], filename, data,
                     (lambda p, _m: report(p, 1.0)) if report else None)
    doc = await call(service.get_document, user["id"], res.namespace)
    return UploadResult(**_doc(doc).model_dump(), already_existed=res.already_existed)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True))
async def delete_document(namespace: str) -> str:
    """Permanently delete a document: its vectors in Pinecone, its chunks, and its eval data."""
    user = current_user()
    await call(service.delete_document, user["id"], namespace)
    return f"Deleted {namespace}."


# ============================================================ tools: chat
@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
async def chat(question: str, namespace: str, thread_id: str = "mcp") -> ChatAnswer:
    """Ask a question about one uploaded document. Answers come only from the document, with
    numbered citations. Reuse the same thread_id for follow-up questions (conversation memory)."""
    user = current_user()
    r = await call(service.chat, user["id"], namespace, question, thread_id)
    return ChatAnswer(answer=r.answer, refused=r.refused, rewritten_query=r.rewritten_query,
                      prompt_version=r.prompt_version, latency_ms=r.latency_ms,
                      citations=[Citation(n=c["n"], page=c["page"], score=c["score"], text=c["text"][:800])
                                 for c in r.citations])


# ============================================================ tools: prompts
@mcp.tool(annotations=READ_ONLY)
async def list_prompts(name: str | None = None, include_content: bool = False) -> list[PromptInfo]:
    """List prompt versions. Names include rag_system, query_rewriter and judge_* prompts."""
    current_user()
    names = [name] if name else await call(prompts.list_prompt_names)
    out = []
    for n in names:
        for v in await call(prompts.list_versions, n):
            out.append(PromptInfo(name=v["name"], version=v["version"], is_active=v["is_active"], notes=v["notes"],
                                  content=v["content"] if include_content else None))
    return out


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, idempotentHint=False))
async def create_prompt_version(name: str, content: str, notes: str = "") -> PromptInfo:
    """Create a NEW version of a prompt (old versions are never changed). It is NOT activated:
    evaluate it first with run_evaluation(prompt_version=...), then call activate_prompt.
    rag_system prompts must contain the {context} placeholder."""
    user = current_user()
    if name == "rag_system" and "{context}" not in content:
        raise ToolError("rag_system prompts must include the {context} placeholder.")
    version = await call(prompts.create_version, name, content, notes, user["id"])
    return PromptInfo(name=name, version=version, is_active=False, notes=notes)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, idempotentHint=True))
async def activate_prompt(name: str, version: int) -> str:
    """Make a prompt version the one used in production (affects every user's chat)."""
    current_user()
    await call(prompts.activate_version, name, version)
    return f"{name} v{version} is now active."


# ============================================================ tools: evaluation
@mcp.tool(annotations=READ_ONLY)
async def list_eval_datasets() -> list[DatasetInfo]:
    """List your evaluation datasets."""
    user = current_user()
    return [DatasetInfo(dataset_id=d["id"], name=d["name"], namespace=d["namespace"], n_cases=d["n_cases"])
            for d in await call(ds.list_datasets, user["id"])]


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
async def generate_eval_dataset(namespace: str, name: str, n_answerable: int = 8, n_unanswerable: int = 2,
                                ctx: Context | None = None) -> DatasetInfo:
    """Draft a test set from a document: Q/A pairs from real chunks plus questions the document
    cannot answer (to test refusals). Review it by hand (Streamlit Evaluation page) before trusting it."""
    user = current_user()
    if not (1 <= n_answerable <= 50 and 0 <= n_unanswerable <= 20):
        raise ToolError("n_answerable must be 1-50 and n_unanswerable 0-20.")
    report = progress_bridge(ctx) if ctx else None
    dataset_id = await call(ds.generate_dataset, user["id"], namespace, name, n_answerable, n_unanswerable,
                            progress=(lambda p, _m: report(p, 1.0)) if report else None)
    d = next(x for x in await call(ds.list_datasets, user["id"]) if x["id"] == dataset_id)
    return DatasetInfo(dataset_id=d["id"], name=d["name"], namespace=d["namespace"], n_cases=d["n_cases"])


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
async def run_evaluation(dataset_id: int, prompt_version: int | None = None, ctx: Context | None = None) -> EvalRunInfo:
    """Run every case of a dataset through the chatbot and grade it with LLM judges
    (faithfulness, answer relevance, context relevance, correctness) plus retrieval hit rate and
    refusal accuracy. prompt_version=None uses the active rag_system prompt. Can take a few minutes."""
    user = current_user()
    report = progress_bridge(ctx) if ctx else None
    run_id = await call(runner.run_eval, user["id"], dataset_id, prompt_version, progress=report)
    return await call(_run_info, user["id"], run_id)


@mcp.tool(annotations=READ_ONLY)
async def get_eval_run(run_id: int) -> EvalRunInfo:
    """Summary of an eval run plus the failed cases with the judges' reasoning."""
    user = current_user()
    return await call(_run_info, user["id"], run_id)


@mcp.tool(annotations=READ_ONLY)
async def compare_eval_runs(run_a: int, run_b: int) -> Comparison:
    """Compare two runs on the same dataset (e.g. prompt v1 vs v2): metric deltas and the exact
    cases that regressed or improved. Use this before activating a new prompt."""
    user = current_user()
    return Comparison(**await call(runner.compare_runs, user["id"], run_a, run_b))


# ============================================================ resources
@mcp.resource("prompts://{name}/active", mime_type="text/plain")
def active_prompt(name: str) -> str:
    """The currently active text of a prompt."""
    current_user()
    try:
        return prompts.get_prompt(name)["content"]
    except LookupError as e:
        raise ToolError(str(e)) from None


@mcp.resource("docs://list", mime_type="application/json")
def docs_resource() -> list[dict]:
    """Your uploaded documents."""
    user = current_user()
    return [_doc(d).model_dump() for d in service.list_documents(user["id"])]


@mcp.resource("eval://runs/{run_id}", mime_type="application/json")
def eval_run_resource(run_id: str) -> dict:
    """A full eval run report."""
    user = current_user()
    return _run_info(user["id"], int(run_id)).model_dump()


# ============================================================ prompts (reusable workflows)
@mcp.prompt(title="Evaluate my RAG chatbot")
def evaluate_rag(namespace: str) -> str:
    """Step-by-step evaluation workflow for one document."""
    return f"""Evaluate the RAG chatbot on document `{namespace}`:
1. Call list_eval_datasets. If none exists for this namespace, call generate_eval_dataset
   (namespace="{namespace}", name="{namespace}-golden").
2. Call run_evaluation with that dataset (active prompt) and report the summary as a table.
3. For each failed case, explain the likely root cause:
   - low context_relevance or hit=0 -> retrieval problem (chunking, top_k, embeddings)
   - low faithfulness              -> the model added facts not in the context (prompt problem)
   - refusal_correct=0             -> answered an unanswerable question (hallucination)
   - false_refusal=1               -> refused although the answer was retrievable
4. Suggest ONE concrete prompt change, create it with create_prompt_version, evaluate it with
   run_evaluation(prompt_version=N), and call compare_eval_runs.
5. Recommend whether to activate it. Do NOT call activate_prompt without asking me."""


@mcp.prompt(title="Ask my document")
def ask_document(namespace: str, question: str) -> str:
    return (f"Use the chat tool with namespace=\"{namespace}\" to answer: {question}\n"
            "Quote the citation numbers and say clearly if the document does not contain the answer.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    mcp.run(transport=TRANSPORT)
