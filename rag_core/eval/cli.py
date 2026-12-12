"""Eval from the terminal (and from CI).

Identify yourself with an API key from the Account page:
    set RAG_API_KEY=rk_...           (PowerShell: $env:RAG_API_KEY="rk_...")

    python -m rag_core.eval.cli datasets
    python -m rag_core.eval.cli generate --namespace u1-handbook-1a2b3c4d --name handbook-v1 --n 8 --neg 2
    python -m rag_core.eval.cli export --dataset 1 --out handbook.csv
    python -m rag_core.eval.cli import --namespace u1-handbook-1a2b3c4d --name handbook-reviewed --file handbook.csv
    python -m rag_core.eval.cli run --dataset 2 --prompt-version 1
    python -m rag_core.eval.cli run --dataset 2 --prompt-version 2 --gate passed=0.8 --gate faithfulness=4.0
    python -m rag_core.eval.cli compare 1 2
    python -m rag_core.eval.cli calibration --run 1

`run` exits with code 1 when a --gate fails: plug it into CI to block a bad prompt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ..auth import AuthError, verify_api_key
from ..config import get_settings
from . import calibration, dataset, runner


def _user() -> dict:
    key = os.getenv("RAG_API_KEY", "")
    if not key:
        from dotenv import dotenv_values

        key = dotenv_values(Path(__file__).resolve().parents[2] / ".env").get("RAG_API_KEY", "")
    try:
        return verify_api_key(key or "")
    except AuthError as e:
        sys.exit(f"Auth failed: {e} Set RAG_API_KEY to a key from the Streamlit Account page.")


def _print_summary(summary: dict) -> None:
    for k in runner.HEADLINE + ["n_cases"]:
        if k in summary:
            print(f"  {k:<18} {summary[k]}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rag-eval")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("datasets")
    g = sub.add_parser("generate"); g.add_argument("--namespace", required=True); g.add_argument("--name", required=True)
    g.add_argument("--n", type=int, default=8); g.add_argument("--neg", type=int, default=2)
    e = sub.add_parser("export"); e.add_argument("--dataset", type=int, required=True); e.add_argument("--out", required=True)
    i = sub.add_parser("import"); i.add_argument("--namespace", required=True); i.add_argument("--name", required=True)
    i.add_argument("--file", required=True)
    r = sub.add_parser("run"); r.add_argument("--dataset", type=int, required=True)
    r.add_argument("--prompt-version", type=int, default=None)
    r.add_argument("--gate", action="append", default=[], help="metric=min, e.g. passed=0.8 (repeatable)")
    c = sub.add_parser("compare"); c.add_argument("run_a", type=int); c.add_argument("run_b", type=int)
    k = sub.add_parser("calibration"); k.add_argument("--run", type=int, default=None)
    args = p.parse_args(argv)
    uid = _user()["id"]

    if args.cmd == "datasets":
        for d in dataset.list_datasets(uid):
            print(f"#{d['id']:<4} {d['name']:<30} cases={d['n_cases']:<4} {d['namespace']}")
    elif args.cmd == "generate":
        ds = dataset.generate_dataset(uid, args.namespace, args.name, args.n, args.neg,
                                      progress=lambda f, m: print(f"  {m}"))
        print(f"Created dataset #{ds}. Export it, review it by hand, then import it back.")
    elif args.cmd == "export":
        Path(args.out).write_text(dataset.export_csv(uid, args.dataset), encoding="utf-8")
        print(f"Wrote {args.out}")
    elif args.cmd == "import":
        ds = dataset.import_csv(uid, args.namespace, args.name, Path(args.file).read_text(encoding="utf-8"))
        print(f"Created dataset #{ds}")
    elif args.cmd == "run":
        run_id = runner.run_eval(uid, args.dataset, args.prompt_version,
                                 progress=lambda d, t: print(f"\r  {d}/{t} cases", end="", flush=True))
        run = runner.get_run(uid, run_id)
        print(f"\nRun #{run_id}  prompt v{run['prompt_version']}  judge={run['judge_model']}")
        _print_summary(run["summary"])
        failed = []
        for gate in args.gate:
            metric, _, minimum = gate.partition("=")
            value = run["summary"].get(metric)
            if value is None or value < float(minimum):
                failed.append(f"{metric}={value} < {minimum}")
        if failed:
            print("GATE FAILED: " + "; ".join(failed))
            return 1
        if args.gate:
            print("All gates passed.")
    elif args.cmd == "compare":
        cmp = runner.compare_runs(uid, args.run_a, args.run_b)
        print(f"Run #{cmp['run_a']} (v{cmp['prompt_a']})  ->  Run #{cmp['run_b']} (v{cmp['prompt_b']})")
        for m, v in cmp["metrics"].items():
            mark = {True: "better", False: "WORSE", None: ""}[v["better"]]
            print(f"  {m:<18} {v['a']:>8} -> {v['b']:>8}  ({v['delta']:+}) {mark}")
        print(f"Regressions: {len(cmp['regressions'])}   Improvements: {len(cmp['improvements'])}")
        for x in cmp["regressions"]:
            print(f"  - case {x['case_id']}: {x['question']}")
    elif args.cmd == "calibration":
        print(json.dumps(calibration.calibration_report(uid, args.run), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
