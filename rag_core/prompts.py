"""Versioned prompt store in Neon.

Every prompt has a name ("rag_system", "judge_faithfulness", ...) and many versions.
Exactly one version per name is *active*; the app uses the active one unless a
caller asks for a specific version (that is how evals compare v1 vs v2).

Placeholders use {curly} names and are filled with str.replace (not str.format),
so curly braces inside documents can never break a prompt.
"""
from __future__ import annotations

from . import db

REFUSAL = "I couldn't find that in the uploaded document."

DEFAULT_PROMPTS: dict[str, list[tuple[str, str]]] = {
    # name: [(content, notes), ...]  -> v1 is activated, later versions stay inactive
    "rag_system": [
        (
            f"""You are a helpful assistant that answers questions about the user's document.

Use ONLY the numbered context passages below. Rules:
- Cite the passages you used with their numbers, like [1] or [2][3].
- If the answer is not in the context, reply exactly: "{REFUSAL}"
- Do not use outside knowledge.

Context:
{{context}}""",
            "Baseline prompt.",
        ),
        (
            f"""You are a precise document assistant. Answer strictly from the numbered context passages.

Rules:
1. Every sentence that states a fact must end with a citation like [1].
2. Be concise: 1-4 sentences, or a short bullet list for multi-part answers.
3. If the passages do not contain the answer, reply exactly: "{REFUSAL}"
4. Never add facts that are not in the passages, even if you know them.
5. If passages only partly answer the question, answer that part and say what is missing.

Context:
{{context}}""",
            "Stricter grounding + concise. Candidate to compare against v1.",
        ),
    ],
    "query_rewriter": [
        (
            """Rewrite the user's latest question into a standalone search query, using the chat history to resolve
pronouns and references ("it", "that section", "the second one"). Return ONLY the rewritten query.
If the question is already standalone, return it unchanged.

Chat history:
{history}

Latest question: {question}""",
            "Baseline.",
        )
    ],
    "dataset_generator": [
        (
            """You create evaluation data for a question-answering system.

From the passage below, write ONE realistic question a user might ask that is fully answerable
from the passage alone, and the correct reference answer (1-3 sentences, only facts from the passage).
Avoid yes/no questions and avoid copying a sentence verbatim as the question.

Passage:
{passage}""",
            "Baseline.",
        )
    ],
    "dataset_unanswerable": [
        (
            """You create NEGATIVE evaluation data for a question-answering system.

Here are some passages from a document. Write ONE question that sounds related to the document's
topic but whose answer is NOT contained in these passages (and is unlikely to be anywhere in the
document). The system should refuse to answer it.

Passages:
{passage}""",
            "Baseline.",
        )
    ],
    # ---------------- Judges ----------------
    # Each judge must reason BEFORE scoring; rubric anchors keep scores consistent.
    "judge_faithfulness": [
        (
            """You are grading whether an AI answer is FAITHFUL to the retrieved context (no hallucination).

Question: {question}

Retrieved context:
{context}

Answer to grade:
{answer}

Steps: list each factual claim in the answer, check if the context supports it, then score.
Rubric:
5 = every claim is supported by the context
4 = all key claims supported; a minor detail is unsupported but harmless
3 = some claims supported, at least one important claim unsupported
2 = most claims unsupported
1 = the answer contradicts the context or is invented
A correct refusal ("not in the document") with no claims scores 5.""",
            "Baseline.",
        )
    ],
    "judge_answer_relevance": [
        (
            """You are grading whether an AI answer ADDRESSES the user's question (ignore whether it is true).

Question: {question}

Answer to grade:
{answer}

Rubric:
5 = directly and completely answers what was asked, no filler
4 = answers it, with small gaps or some unnecessary content
3 = partially answers or is noticeably vague
2 = mostly off-topic
1 = does not address the question at all
If the answer is a refusal, score 3 (judge refusals separately).""",
            "Baseline.",
        )
    ],
    "judge_context_relevance": [
        (
            """You are grading RETRIEVAL quality: are the retrieved passages useful for answering the question?

Question: {question}

Retrieved context:
{context}

Rubric:
5 = the passages contain everything needed to answer
4 = the passages contain the key information, plus some noise
3 = the passages contain part of the needed information
2 = the passages are on-topic but do not contain the answer
1 = the passages are irrelevant or empty""",
            "Baseline.",
        )
    ],
    "judge_correctness": [
        (
            """You are grading whether an AI answer is CORRECT compared with a reference answer written by a person.

Question: {question}

Reference answer:
{reference}

Answer to grade:
{answer}

Compare meaning, not wording. Extra correct detail is fine; missing or wrong key facts are not.
Rubric:
5 = same meaning as the reference, all key facts present
4 = correct, misses a minor detail
3 = partly correct, misses or garbles a key fact
2 = mostly wrong
1 = wrong, contradicts the reference, or refuses when the reference has an answer""",
            "Baseline.",
        )
    ],
}


def seed_defaults() -> None:
    """Insert the default prompts if they do not exist yet. Never overwrites edits."""
    for name, versions in DEFAULT_PROMPTS.items():
        for i, (content, notes) in enumerate(versions, start=1):
            db.execute(
                """INSERT INTO prompts (name, version, content, notes, is_active)
                   VALUES (%s, %s, %s, %s, false) ON CONFLICT (name, version) DO NOTHING""",
                (name, i, content, notes),
            )
        # activate v1 only if nothing is active yet
        if not db.fetch_one("SELECT 1 FROM prompts WHERE name=%s AND is_active", (name,)):
            db.execute("UPDATE prompts SET is_active=true WHERE name=%s AND version=1", (name,))


def get_prompt(name: str, version: int | None = None) -> dict:
    """Return {'name','version','content',...}. version=None -> the active version."""
    if version is None:
        row = db.fetch_one("SELECT * FROM prompts WHERE name=%s AND is_active", (name,))
    else:
        row = db.fetch_one("SELECT * FROM prompts WHERE name=%s AND version=%s", (name, version))
    if not row:
        raise LookupError(f"Prompt '{name}' version {version or 'active'} not found")
    return row


def list_prompt_names() -> list[str]:
    return [r["name"] for r in db.fetch_all("SELECT DISTINCT name FROM prompts ORDER BY name")]


def list_versions(name: str) -> list[dict]:
    return db.fetch_all(
        "SELECT name, version, is_active, notes, content, created_at FROM prompts WHERE name=%s ORDER BY version",
        (name,),
    )


def create_version(name: str, content: str, notes: str = "", user_id: int | None = None, activate: bool = False) -> int:
    """Add a new version (never edits old ones: old eval runs must stay reproducible)."""
    with db.conn() as c, c.transaction():
        row = c.execute(
            """INSERT INTO prompts (name, version, content, notes, created_by)
               SELECT %s, COALESCE(MAX(version), 0) + 1, %s, %s, %s FROM prompts WHERE name=%s
               RETURNING version""",
            (name, content, notes, user_id, name),
        ).fetchone()
    version = row["version"]
    if activate:
        activate_version(name, version)
    return version


def activate_version(name: str, version: int) -> None:
    with db.conn() as c, c.transaction():
        if not c.execute("SELECT 1 FROM prompts WHERE name=%s AND version=%s", (name, version)).fetchone():
            raise LookupError(f"Prompt '{name}' v{version} not found")
        c.execute("UPDATE prompts SET is_active=false WHERE name=%s AND is_active", (name,))
        c.execute("UPDATE prompts SET is_active=true WHERE name=%s AND version=%s", (name, version))


def fill(template: str, **values: str) -> str:
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template
