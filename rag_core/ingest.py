"""Load a file -> split into chunks -> embed -> upsert to Pinecone + record in Neon."""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import db
from .config import get_settings
from .vectorstore import get_vectorstore, resolve_index_name

SUPPORTED = {".pdf", ".txt", ".md", ".docx"}
MAX_BYTES = 20 * 1024 * 1024  # 20 MB

ProgressFn = Callable[[float, str], None]


class IngestError(Exception):
    pass


@dataclass
class IngestResult:
    document_id: int
    namespace: str
    filename: str
    n_chunks: int
    already_existed: bool


def load_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return [(page_number_or_None, text), ...]."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise IngestError(f"Unsupported file type '{ext}'. Use one of: {', '.join(sorted(SUPPORTED))}")
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if ext == ".docx":
        import docx2txt

        return [(None, docx2txt.process(io.BytesIO(data)))]
    return [(None, data.decode("utf-8", errors="replace"))]


def split(pages: list[tuple[int | None, str]], namespace: str) -> list[Document]:
    s = get_settings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)
    docs: list[Document] = []
    for page, text in pages:
        for piece in splitter.split_text(text):
            if piece.strip():
                idx = len(docs)
                docs.append(
                    Document(
                        page_content=piece,
                        metadata={"chunk_id": f"{namespace}-{idx}", "idx": idx, "page": page or 0},
                    )
                )
    return docs


def make_namespace(user_id: int, filename: str, content_hash: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", Path(filename).stem.lower()).strip("-")[:40] or "file"
    return f"u{user_id}-{slug}-{content_hash[:8]}"


def ingest(user_id: int, filename: str, data: bytes, pinecone_key: str, progress: ProgressFn | None = None,
           preferred_index: str | None = None) -> IngestResult:
    progress = progress or (lambda p, m: None)
    if not data:
        raise IngestError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise IngestError("File is larger than 20 MB.")

    content_hash = hashlib.sha256(data).hexdigest()
    existing = db.fetch_one(
        "SELECT id, namespace, filename, n_chunks FROM documents WHERE user_id=%s AND content_hash=%s",
        (user_id, content_hash),
    )
    if existing:  # idempotent: same bytes uploaded twice -> no re-embedding cost
        return IngestResult(existing["id"], existing["namespace"], existing["filename"], existing["n_chunks"], True)

    progress(0.1, "Reading file")
    pages = load_pages(filename, data)
    namespace = make_namespace(user_id, filename, content_hash)
    chunks = split(pages, namespace)
    if not chunks:
        raise IngestError("No text found in the file (scanned PDFs need OCR first).")

    progress(0.2, "Finding a Pinecone index")
    index_name = resolve_index_name(pinecone_key, preferred_index)
    progress(0.3, f"Embedding {len(chunks)} chunks into index '{index_name}'")
    store = get_vectorstore(pinecone_key, namespace, index_name)
    batch = 64
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        for d in part:
            d.metadata["source"] = filename
        store.add_documents(part, ids=[d.metadata["chunk_id"] for d in part])
        progress(0.3 + 0.6 * min(1.0, (start + batch) / len(chunks)), "Uploading to Pinecone")

    with db.conn() as c, c.transaction():
        doc = c.execute(
            """INSERT INTO documents (user_id, namespace, filename, content_hash, n_chunks, pinecone_index)
               VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
            (user_id, namespace, filename, content_hash, len(chunks), index_name),
        ).fetchone()
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (chunk_id, document_id, idx, page, text) VALUES (%s, %s, %s, %s, %s)",
                [(d.metadata["chunk_id"], doc["id"], d.metadata["idx"], d.metadata["page"], d.page_content) for d in chunks],
            )
    progress(1.0, "Done")
    return IngestResult(doc["id"], namespace, filename, len(chunks), False)
