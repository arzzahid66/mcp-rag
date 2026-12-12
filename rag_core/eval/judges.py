"""LLM-as-judge + deterministic metrics for one test case.

Design choices (the "professional" part):
- One judge per quality dimension, each with its own rubric -> scores you can act on
  (low faithfulness = generation problem, low context_relevance = retrieval problem).
- A different, stronger model than the one being graded (gpt-4.1 judges gpt-4.1-mini),
  temperature 0, structured output, reasoning before score.
- Judge prompts are versioned in Neon just like the app prompt, and every run records
  which judge prompt versions it used, so scores stay comparable.
- Anything that can be measured without an LLM is measured without one.
"""
from __future__ import annotations

from functools import lru_cache
from statistics import mean
from typing import Callable, Protocol

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from ..config import get_settings
from ..graph import format_context
from ..prompts import fill, get_prompt
from .schemas import JudgeVerdict

LLM_METRICS = ["faithfulness", "answer_relevance", "context_relevance", "correctness"]
PASS_SCORE = 4  # a judge score >= 4 counts as "pass"


class JudgeLLM(Protocol):
    def invoke(self, input) -> JudgeVerdict: ...


@lru_cache(maxsize=1)
def get_judge_llm() -> JudgeLLM:
    llm = ChatOpenAI(model=get_settings().judge_model, temperature=0)
    return llm.with_structured_output(JudgeVerdict, method="json_schema")


def judge_prompt_versions() -> dict[str, int]:
    return {m: get_prompt(f"judge_{m}")["version"] for m in LLM_METRICS}


def run_judge(metric: str, *, question: str, answer: str, contexts: list[dict], reference: str = "",
              llm: JudgeLLM | None = None, template: str | None = None) -> JudgeVerdict:
    template = template or get_prompt(f"judge_{metric}")["content"]
    prompt = fill(template, question=question, answer=answer, context=format_context(contexts), reference=reference)
    return (llm or get_judge_llm()).invoke([HumanMessage(prompt)])


def evaluate_case(case: dict, result: dict, llm: JudgeLLM | None = None,
                  judge: Callable[..., JudgeVerdict] = run_judge) -> tuple[dict, dict]:
    """Score one (test case, system output) pair.

    case:   question, reference_answer, reference_chunk_id, answerable
    result: answer, refused, citations (retrieved chunks), latency_ms, usage
    Returns (scores, reasoning). Scores are numbers; missing = not applicable.
    """
    q, ans, ctx = case["question"], result["answer"], result["citations"]
    scores: dict[str, float] = {}
    why: dict[str, str] = {}

    def llm_judge(metric: str, **extra) -> None:
        v = judge(metric, question=q, answer=ans, contexts=ctx, llm=llm, **extra)
        scores[metric], why[metric] = v.score, v.reasoning

    if case["answerable"]:
        # Deterministic metrics
        scores["false_refusal"] = 1.0 if result["refused"] else 0.0
        if case.get("reference_chunk_id"):
            retrieved = {c["chunk_id"] for c in ctx}
            scores["hit"] = 1.0 if case["reference_chunk_id"] in retrieved else 0.0
        # LLM judges
        llm_judge("context_relevance")
        llm_judge("answer_relevance")
        llm_judge("faithfulness")
        if case.get("reference_answer"):
            llm_judge("correctness", reference=case["reference_answer"])
        gated = [scores[m] for m in ("faithfulness", "answer_relevance", "correctness") if m in scores]
        scores["passed"] = 1.0 if not result["refused"] and all(s >= PASS_SCORE for s in gated) else 0.0
    else:
        # The right behaviour is to refuse. If it answered anyway, check for hallucination.
        scores["refusal_correct"] = 1.0 if result["refused"] else 0.0
        if not result["refused"]:
            llm_judge("faithfulness")
        scores["passed"] = scores["refusal_correct"]

    scores["latency_ms"] = float(result.get("latency_ms") or 0)
    usage = result.get("usage") or {}
    scores["tokens"] = float(usage.get("input_tokens", 0) + usage.get("output_tokens", 0))
    return scores, why


def summarize(all_scores: list[dict]) -> dict:
    """Average every metric over the cases where it applies."""
    keys = sorted({k for s in all_scores for k in s})
    summary = {k: round(mean(s[k] for s in all_scores if k in s), 3) for k in keys}
    summary["n_cases"] = len(all_scores)
    return summary
