"""Experiments: run a dataset through the RAG system with a given prompt version, judge
every answer, store everything in Neon, and compare runs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from psycopg.types.json import Jsonb

from .. import db
from ..config import get_settings
from ..prompts import get_prompt
from ..service import NotFoundError, answer_once
from .dataset import get_cases, get_dataset
from .judges import evaluate_case, judge_prompt_versions, summarize

# Metrics where a LOWER value is better (used to decide what counts as a regression).
LOWER_IS_BETTER = {"false_refusal", "latency_ms", "tokens"}
HEADLINE = ["passed", "faithfulness", "correctness", "answer_relevance", "context_relevance",
            "hit", "refusal_correct", "false_refusal", "latency_ms"]


def _run_case(user_id: int, namespace: str, case: dict, prompt_version: int) -> dict:
    result = answer_once(user_id, namespace, case["question"], prompt_version).to_dict()
    scores, why = evaluate_case(case, result)
    return {"case": case, "result": result, "scores": scores, "why": why}


def run_eval(user_id: int, dataset_id: int, prompt_version: int | None = None, max_workers: int = 4,
             progress: Callable[[int, int], None] | None = None) -> int:
    """Returns the run id. progress(done, total) is called after each case."""
    ds = get_dataset(user_id, dataset_id)
    cases = get_cases(user_id, dataset_id)
    version = get_prompt("rag_system", prompt_version)["version"]
    s = get_settings()
    config = {"chat_model": s.chat_model, "top_k": s.top_k, "min_score": s.min_score,
              "chunk_size": s.chunk_size, "judge_prompt_versions": judge_prompt_versions()}
    run = db.fetch_one(
        """INSERT INTO eval_runs (user_id, dataset_id, prompt_name, prompt_version, judge_model, config)
           VALUES (%s,%s,'rag_system',%s,%s,%s) RETURNING id""",
        (user_id, dataset_id, version, s.judge_model, Jsonb(config)),
    )
    run_id = run["id"]
    all_scores: list[dict] = []
    done = 0
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_run_case, user_id, ds["namespace"], c, version) for c in cases]
            for fut in as_completed(futures):
                r = fut.result()
                db.execute(
                    """INSERT INTO eval_results (run_id, case_id, answer, contexts, scores, judge_reasoning, latency_ms)
                       VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                    (run_id, r["case"]["id"], r["result"]["answer"], Jsonb(r["result"]["citations"]),
                     Jsonb(r["scores"]), Jsonb(r["why"]), r["result"]["latency_ms"]),
                )
                all_scores.append(r["scores"])
                done += 1
                if progress:
                    progress(done, len(cases))
    except Exception:
        db.execute("UPDATE eval_runs SET status='failed', finished_at=now() WHERE id=%s", (run_id,))
        raise
    db.execute("UPDATE eval_runs SET status='done', summary=%s, finished_at=now() WHERE id=%s",
               (Jsonb(summarize(all_scores)), run_id))
    return run_id


def list_runs(user_id: int, dataset_id: int | None = None) -> list[dict]:
    sql = """SELECT r.id, r.dataset_id, d.name AS dataset, r.prompt_version, r.judge_model, r.status,
                    r.summary, r.started_at FROM eval_runs r JOIN eval_datasets d ON d.id = r.dataset_id
             WHERE r.user_id=%s"""
    params: list = [user_id]
    if dataset_id is not None:
        sql += " AND r.dataset_id=%s"
        params.append(dataset_id)
    return db.fetch_all(sql + " ORDER BY r.started_at DESC", params)


def get_run(user_id: int, run_id: int) -> dict:
    row = db.fetch_one("SELECT * FROM eval_runs WHERE id=%s AND user_id=%s", (run_id, user_id))
    if not row:
        raise NotFoundError(f"Eval run {run_id} not found.")
    return row


def get_results(user_id: int, run_id: int) -> list[dict]:
    get_run(user_id, run_id)
    return db.fetch_all(
        """SELECT res.id, res.case_id, c.question, c.reference_answer, c.answerable, res.answer,
                  res.contexts, res.scores, res.judge_reasoning, res.latency_ms
           FROM eval_results res JOIN eval_cases c ON c.id = res.case_id
           WHERE res.run_id=%s ORDER BY res.case_id""",
        (run_id,),
    )


def compare_runs(user_id: int, run_a: int, run_b: int) -> dict:
    """B vs A: metric deltas + the individual cases that got worse / better."""
    a, b = get_run(user_id, run_a), get_run(user_id, run_b)
    if a["dataset_id"] != b["dataset_id"]:
        raise ValueError("Runs must use the same dataset to be comparable.")
    sa, sb = a["summary"] or {}, b["summary"] or {}
    metrics = {}
    for m in sorted(set(sa) | set(sb)):
        if m in sa and m in sb and m != "n_cases":
            delta = round(sb[m] - sa[m], 3)
            better = delta < 0 if m in LOWER_IS_BETTER else delta > 0
            metrics[m] = {"a": sa[m], "b": sb[m], "delta": delta, "better": better if delta else None}

    ra = {r["case_id"]: r for r in get_results(user_id, run_a)}
    rb = {r["case_id"]: r for r in get_results(user_id, run_b)}
    regressions, improvements = [], []
    for cid in ra.keys() & rb.keys():
        pa, pb = ra[cid]["scores"].get("passed", 0), rb[cid]["scores"].get("passed", 0)
        if pa == pb:
            continue
        item = {"case_id": cid, "question": ra[cid]["question"], "answer_a": ra[cid]["answer"],
                "answer_b": rb[cid]["answer"], "scores_a": ra[cid]["scores"], "scores_b": rb[cid]["scores"],
                "judge_reasoning_b": rb[cid]["judge_reasoning"]}
        (regressions if pa > pb else improvements).append(item)
    return {"run_a": run_a, "run_b": run_b, "prompt_a": a["prompt_version"], "prompt_b": b["prompt_version"],
            "metrics": metrics, "regressions": regressions, "improvements": improvements}
