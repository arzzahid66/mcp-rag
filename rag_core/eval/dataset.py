"""Golden datasets: create, inspect, export/import for human review.

Workflow (this is what makes a dataset "golden"):
  1. generate_dataset()  -> the LLM drafts Q/A pairs from real chunks (+ unanswerable questions)
  2. export_csv()        -> a person opens it in Excel/Sheets, fixes or deletes bad rows
  3. import_csv()        -> saved as a NEW dataset (datasets are never edited in place, so old
                            eval runs stay reproducible)
Also: from_chat_logs() turns real user questions into a dataset (no reference answer).
"""
from __future__ import annotations

import csv
import io
import random
from typing import Callable

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from .. import db
from ..config import get_settings
from ..prompts import fill, get_prompt
from ..service import NotFoundError, get_chunks, get_document
from .schemas import GeneratedQA, GeneratedQuestion

CSV_FIELDS = ["question", "reference_answer", "reference_chunk_id", "answerable", "tags"]
MIN_CHUNK_CHARS = 200


def _llm():
    return ChatOpenAI(model=get_settings().chat_model, temperature=0.7)


def _create(user_id: int, namespace: str, name: str, cases: list[dict]) -> int:
    if not cases:
        raise ValueError("Dataset has no cases.")
    with db.conn() as c, c.transaction():
        ds = c.execute(
            "INSERT INTO eval_datasets (user_id, name, namespace) VALUES (%s,%s,%s) RETURNING id",
            (user_id, name, namespace),
        ).fetchone()
        with c.cursor() as cur:
            cur.executemany(
                """INSERT INTO eval_cases (dataset_id, question, reference_answer, reference_chunk_id, answerable, tags)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
                [(ds["id"], x["question"], x.get("reference_answer", ""), x.get("reference_chunk_id") or None,
                  bool(x.get("answerable", True)), list(x.get("tags", []))) for x in cases],
            )
    return ds["id"]


def generate_dataset(user_id: int, namespace: str, name: str, n_answerable: int = 8, n_unanswerable: int = 2,
                     seed: int = 42, progress: Callable[[float, str], None] | None = None) -> int:
    progress = progress or (lambda p, m: None)
    chunks = [c for c in get_chunks(user_id, namespace) if len(c["text"]) >= MIN_CHUNK_CHARS]
    if not chunks:
        raise ValueError("Document has no chunks long enough to generate questions from.")
    rng = random.Random(seed)  # fixed seed -> same chunks picked every time (reproducible)
    picked = rng.sample(chunks, min(n_answerable, len(chunks)))

    qa_llm = _llm().with_structured_output(GeneratedQA, method="json_schema")
    neg_llm = _llm().with_structured_output(GeneratedQuestion, method="json_schema")
    qa_tpl, neg_tpl = get_prompt("dataset_generator")["content"], get_prompt("dataset_unanswerable")["content"]
    total = len(picked) + n_unanswerable
    cases: list[dict] = []

    for i, ch in enumerate(picked):
        qa = qa_llm.invoke([HumanMessage(fill(qa_tpl, passage=ch["text"]))])
        cases.append({"question": qa.question, "reference_answer": qa.reference_answer,
                      "reference_chunk_id": ch["chunk_id"], "answerable": True, "tags": ["synthetic"]})
        progress((i + 1) / total, f"Question {i + 1}/{total}")

    sample_text = "\n---\n".join(c["text"][:500] for c in rng.sample(chunks, min(3, len(chunks))))
    for j in range(n_unanswerable):
        q = neg_llm.invoke([HumanMessage(fill(neg_tpl, passage=sample_text) + f"\n\n(Variation #{j + 1})")])
        cases.append({"question": q.question, "reference_answer": "", "answerable": False,
                      "tags": ["synthetic", "unanswerable"]})
        progress((len(picked) + j + 1) / total, f"Question {len(picked) + j + 1}/{total}")

    return _create(user_id, namespace, name, cases)


def from_chat_logs(user_id: int, namespace: str, name: str, limit: int = 20) -> int:
    """Production traffic -> dataset. No reference answers, so `correctness` is skipped."""
    get_document(user_id, namespace)
    rows = db.fetch_all(
        """SELECT DISTINCT ON (lower(question)) question FROM chat_logs
           WHERE user_id=%s AND namespace=%s ORDER BY lower(question), created_at DESC LIMIT %s""",
        (user_id, namespace, limit),
    )
    return _create(user_id, namespace, name, [{"question": r["question"], "tags": ["from_logs"]} for r in rows])


def list_datasets(user_id: int) -> list[dict]:
    return db.fetch_all(
        """SELECT d.id, d.name, d.namespace, d.created_at, count(c.id) AS n_cases
           FROM eval_datasets d LEFT JOIN eval_cases c ON c.dataset_id = d.id
           WHERE d.user_id=%s GROUP BY d.id ORDER BY d.created_at DESC""",
        (user_id,),
    )


def get_dataset(user_id: int, dataset_id: int) -> dict:
    row = db.fetch_one("SELECT * FROM eval_datasets WHERE id=%s AND user_id=%s", (dataset_id, user_id))
    if not row:
        raise NotFoundError(f"Dataset {dataset_id} not found.")
    return row


def get_cases(user_id: int, dataset_id: int) -> list[dict]:
    get_dataset(user_id, dataset_id)
    return db.fetch_all("SELECT * FROM eval_cases WHERE dataset_id=%s ORDER BY id", (dataset_id,))


def export_csv(user_id: int, dataset_id: int) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    w.writeheader()
    for c in get_cases(user_id, dataset_id):
        w.writerow({"question": c["question"], "reference_answer": c["reference_answer"],
                    "reference_chunk_id": c["reference_chunk_id"] or "", "answerable": str(c["answerable"]).lower(),
                    "tags": ";".join(c["tags"])})
    return buf.getvalue()


def import_csv(user_id: int, namespace: str, name: str, text: str) -> int:
    get_document(user_id, namespace)
    cases = []
    for row in csv.DictReader(io.StringIO(text.lstrip("﻿"))):
        q = (row.get("question") or "").strip()
        if not q:
            continue
        cases.append({
            "question": q,
            "reference_answer": (row.get("reference_answer") or "").strip(),
            "reference_chunk_id": (row.get("reference_chunk_id") or "").strip() or None,
            "answerable": (row.get("answerable") or "true").strip().lower() not in ("false", "0", "no"),
            "tags": [t for t in (row.get("tags") or "").split(";") if t] + ["reviewed"],
        })
    return _create(user_id, namespace, name, cases)
