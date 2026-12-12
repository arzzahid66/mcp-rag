"""Judge calibration: can we trust the LLM judge?

You grade some eval results yourself (1-5, same rubric). We then measure how often the
judge agrees with you. Rule of thumb: within-1 agreement >= 80% and a small mean absolute
error means the judge is usable; otherwise improve the judge prompt (new version!) and re-check.
"""
from __future__ import annotations

from statistics import mean

from .. import db
from ..service import NotFoundError
from .judges import LLM_METRICS


def add_label(user_id: int, result_id: int, metric: str, score: int) -> None:
    if metric not in LLM_METRICS:
        raise ValueError(f"metric must be one of {LLM_METRICS}")
    if not 1 <= score <= 5:
        raise ValueError("score must be 1-5")
    owned = db.fetch_one(
        """SELECT 1 FROM eval_results res JOIN eval_runs r ON r.id = res.run_id
           WHERE res.id=%s AND r.user_id=%s""",
        (result_id, user_id),
    )
    if not owned:
        raise NotFoundError(f"Result {result_id} not found.")
    db.execute(
        """INSERT INTO human_labels (result_id, metric, score, user_id) VALUES (%s,%s,%s,%s)
           ON CONFLICT (result_id, metric) DO UPDATE SET score=EXCLUDED.score, created_at=now()""",
        (result_id, metric, score, user_id),
    )


def agreement_stats(pairs: list[tuple[int, int]]) -> dict:
    """pairs = [(human, judge), ...]. Pure function, easy to unit test."""
    if not pairs:
        return {"n": 0}
    diffs = [abs(h - j) for h, j in pairs]
    return {
        "n": len(pairs),
        "exact": round(sum(d == 0 for d in diffs) / len(pairs), 3),
        "within_1": round(sum(d <= 1 for d in diffs) / len(pairs), 3),
        "mae": round(mean(diffs), 3),
        # Does the judge agree on pass/fail (score >= 4)? Often what matters most.
        "pass_fail_agreement": round(sum((h >= 4) == (j >= 4) for h, j in pairs) / len(pairs), 3),
        "judge_bias": round(mean(j - h for h, j in pairs), 3),  # > 0: judge is more lenient than you
    }


def calibration_report(user_id: int, run_id: int | None = None) -> dict:
    sql = """SELECT hl.metric, hl.score AS human, (res.scores ->> hl.metric)::float AS judge, res.id AS result_id
             FROM human_labels hl JOIN eval_results res ON res.id = hl.result_id
             JOIN eval_runs r ON r.id = res.run_id
             WHERE r.user_id=%s AND res.scores ? hl.metric"""
    params: list = [user_id]
    if run_id is not None:
        sql += " AND r.id=%s"
        params.append(run_id)
    rows = db.fetch_all(sql, params)
    report = {}
    for m in LLM_METRICS:
        pairs = [(r["human"], int(r["judge"])) for r in rows if r["metric"] == m]
        stats = agreement_stats(pairs)
        stats["disagreements"] = [r["result_id"] for r in rows if r["metric"] == m and abs(r["human"] - r["judge"]) >= 2]
        report[m] = stats
    return report
