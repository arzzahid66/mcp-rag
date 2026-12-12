"""Eval logic is tested WITHOUT calling an LLM: the judge is injected."""
from rag_core.eval.calibration import agreement_stats
from rag_core.eval.judges import evaluate_case, summarize
from rag_core.eval.schemas import JudgeVerdict
from rag_core.graph import is_refusal
from rag_core.prompts import REFUSAL, fill

CTX = [{"n": 1, "chunk_id": "ns-3", "page": 2, "text": "Refunds take 14 days.", "score": 0.6}]


def fake_judge(scores: dict):
    calls = []

    def judge(metric, **kwargs):
        calls.append(metric)
        return JudgeVerdict(reasoning=f"fake {metric}", score=scores.get(metric, 5))

    judge.calls = calls
    return judge


def test_answerable_case_all_good_passes():
    case = {"question": "How long do refunds take?", "reference_answer": "14 days", "reference_chunk_id": "ns-3",
            "answerable": True}
    result = {"answer": "Refunds take 14 days [1].", "refused": False, "citations": CTX, "latency_ms": 900,
              "usage": {"input_tokens": 100, "output_tokens": 10}}
    j = fake_judge({})
    scores, why = evaluate_case(case, result, judge=j)
    assert scores["hit"] == 1.0 and scores["false_refusal"] == 0.0
    assert scores["passed"] == 1.0
    assert set(j.calls) == {"faithfulness", "answer_relevance", "context_relevance", "correctness"}
    assert scores["tokens"] == 110 and why["faithfulness"] == "fake faithfulness"


def test_low_faithfulness_fails_the_case():
    case = {"question": "q", "reference_answer": "r", "reference_chunk_id": "other", "answerable": True}
    result = {"answer": "made up", "refused": False, "citations": CTX, "latency_ms": 1, "usage": {}}
    scores, _ = evaluate_case(case, result, judge=fake_judge({"faithfulness": 2}))
    assert scores["passed"] == 0.0 and scores["hit"] == 0.0


def test_unanswerable_refused_passes_without_llm_calls():
    case = {"question": "CEO's salary?", "reference_answer": "", "answerable": False}
    result = {"answer": REFUSAL, "refused": True, "citations": [], "latency_ms": 5, "usage": {}}
    j = fake_judge({})
    scores, _ = evaluate_case(case, result, judge=j)
    assert scores["refusal_correct"] == 1.0 and scores["passed"] == 1.0 and j.calls == []


def test_unanswerable_answered_is_checked_for_hallucination():
    case = {"question": "CEO's salary?", "reference_answer": "", "answerable": False}
    result = {"answer": "It is $1M.", "refused": False, "citations": CTX, "latency_ms": 5, "usage": {}}
    j = fake_judge({"faithfulness": 1})
    scores, _ = evaluate_case(case, result, judge=j)
    assert scores["passed"] == 0.0 and scores["faithfulness"] == 1 and j.calls == ["faithfulness"]


def test_summarize_averages_only_where_metric_applies():
    s = summarize([{"passed": 1.0, "hit": 1.0}, {"passed": 0.0}, {"passed": 1.0, "hit": 0.0}])
    assert s == {"hit": 0.5, "passed": 0.667, "n_cases": 3}


def test_agreement_stats():
    st = agreement_stats([(5, 5), (4, 5), (2, 4), (1, 1)])
    assert st["exact"] == 0.5 and st["within_1"] == 0.75 and st["pass_fail_agreement"] == 0.75
    assert st["judge_bias"] == 0.75  # judge more lenient than the human


def test_refusal_detection_and_fill():
    assert is_refusal("Sorry. " + REFUSAL)
    assert not is_refusal("Refunds take 14 days.")
    assert fill("Q: {question} {json: {x}}", question="hi") == "Q: hi {json: {x}}"
