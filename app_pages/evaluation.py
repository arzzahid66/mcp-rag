import pandas as pd
import streamlit as st

from rag_core import prompts, service
from rag_core.eval import calibration, dataset, runner
from rag_core.eval.judges import LLM_METRICS
from ui_common import current_user, fmt_metric

user = current_user()
uid = user["id"]
st.title("🧪 Evaluation")
st.caption("Golden dataset → run with a prompt version → LLM judges + deterministic metrics → compare → "
           "check the judge against your own labels.")

docs = {d["namespace"]: d for d in service.list_documents(uid)}
if not docs:
    st.info("Upload a document on the Chat page first.")
    st.stop()

t_data, t_run, t_results, t_compare, t_calib = st.tabs(
    ["1 · Datasets", "2 · Run", "3 · Results", "4 · Compare", "5 · Judge calibration"])

# ============================================================ 1. datasets
with t_data:
    st.subheader("Create a dataset")
    mode = st.radio("Source", ["Generate from document", "Import reviewed CSV", "From real chat questions"],
                    horizontal=True)
    ns = st.selectbox("Document", list(docs), format_func=lambda n: docs[n]["filename"], key="ds_ns")
    name = st.text_input("Dataset name", value=f"{docs[ns]['filename'].rsplit('.', 1)[0]}-golden")
    if mode == "Generate from document":
        c1, c2 = st.columns(2)
        n_pos = c1.number_input("Answerable questions", 1, 50, 8)
        n_neg = c2.number_input("Unanswerable questions (should be refused)", 0, 20, 2)
        if st.button("Generate", type="primary"):
            bar = st.progress(0.0, "Generating…")
            try:
                ds_id = dataset.generate_dataset(uid, ns, name, int(n_pos), int(n_neg),
                                                 progress=lambda p, m: bar.progress(p, m))
                st.success(f"Dataset #{ds_id} created. Now download it below, review every row, and import it back.")
            except Exception as e:
                st.error(str(e))
    elif mode == "Import reviewed CSV":
        f = st.file_uploader("CSV with columns: " + ", ".join(dataset.CSV_FIELDS), type=["csv"])
        if f and st.button("Import", type="primary"):
            try:
                ds_id = dataset.import_csv(uid, ns, name, f.getvalue().decode("utf-8"))
                st.success(f"Dataset #{ds_id} imported.")
            except Exception as e:
                st.error(str(e))
    else:
        st.caption("Real user questions have no reference answer, so `correctness` is skipped for them.")
        if st.button("Build from chat logs", type="primary"):
            try:
                ds_id = dataset.from_chat_logs(uid, ns, name)
                st.success(f"Dataset #{ds_id} created.")
            except Exception as e:
                st.error(str(e))

    st.divider()
    st.subheader("Your datasets")
    all_ds = dataset.list_datasets(uid)
    if all_ds:
        pick = st.selectbox("Inspect", [d["id"] for d in all_ds],
                            format_func=lambda i: next(f"#{d['id']} {d['name']} ({d['n_cases']} cases)" for d in all_ds if d["id"] == i))
        cases = dataset.get_cases(uid, pick)
        st.dataframe(pd.DataFrame(cases)[["question", "reference_answer", "answerable", "reference_chunk_id", "tags"]],
                     width="stretch", hide_index=True)
        st.download_button("⬇ Download CSV for review", dataset.export_csv(uid, pick), f"dataset_{pick}.csv", "text/csv")

# ============================================================ 2. run
with t_run:
    all_ds = dataset.list_datasets(uid)
    if not all_ds:
        st.info("Create a dataset first.")
    else:
        ds_id = st.selectbox("Dataset", [d["id"] for d in all_ds], key="run_ds",
                             format_func=lambda i: next(f"#{d['id']} {d['name']} ({d['n_cases']} cases)" for d in all_ds if d["id"] == i))
        versions = prompts.list_versions("rag_system")
        vlist = [v["version"] for v in versions]
        active = next(v["version"] for v in versions if v["is_active"])
        pv = st.selectbox("rag_system prompt version", vlist, index=vlist.index(active),
                          format_func=lambda v: f"v{v}" + (" (active)" if v == active else ""))
        st.caption("Judge prompt versions are recorded with each run, so you know exactly what graded it.")
        if st.button("▶ Run evaluation", type="primary"):
            bar = st.progress(0.0, "Running…")
            try:
                run_id = runner.run_eval(uid, ds_id, pv, progress=lambda d, t: bar.progress(d / t, f"{d}/{t} cases"))
                st.session_state.last_run = run_id
                st.success(f"Run #{run_id} finished. See the Results tab.")
            except Exception as e:
                st.error(f"Run failed: {e}")

# ============================================================ 3. results
METRIC_HELP = {
    "passed": "Share of cases that passed every gate",
    "faithfulness": "Is every claim grounded in the retrieved text? (hallucination)",
    "correctness": "Does the answer match the reference answer?",
    "answer_relevance": "Does it answer what was asked?",
    "context_relevance": "Did retrieval bring the right chunks?",
    "hit": "Reference chunk was retrieved (recall@k)",
    "refusal_correct": "Refused the unanswerable questions",
    "false_refusal": "Refused although it should have answered (lower is better)",
    "latency_ms": "Average time per answer",
}

with t_results:
    runs = runner.list_runs(uid)
    if not runs:
        st.info("No runs yet.")
    else:
        ids = [r["id"] for r in runs]
        default = ids.index(st.session_state["last_run"]) if st.session_state.get("last_run") in ids else 0
        run_id = st.selectbox("Run", ids, index=default, format_func=lambda i: next(
            f"#{r['id']} · {r['dataset']} · prompt v{r['prompt_version']} · {r['status']} · {r['started_at']:%m-%d %H:%M}"
            for r in runs if r["id"] == i))
        run = runner.get_run(uid, run_id)
        summary = run["summary"] or {}
        shown = [m for m in runner.HEADLINE if m in summary]
        cols = st.columns(min(5, len(shown)) or 1)
        for i, m in enumerate(shown):
            cols[i % len(cols)].metric(m, fmt_metric(m, summary[m]), help=METRIC_HELP.get(m))

        results = runner.get_results(uid, run_id)
        only_failed = st.toggle("Show only failed cases", value=True)
        for r in results:
            s = r["scores"]
            if only_failed and s.get("passed"):
                continue
            icon = "✅" if s.get("passed") else "❌"
            with st.expander(f"{icon} {r['question']}"):
                c1, c2 = st.columns(2)
                c1.markdown("**Answer**")
                c1.write(r["answer"])
                c2.markdown("**Reference**" + ("" if r["answerable"] else " (should refuse)"))
                c2.write(r["reference_answer"] or "-")
                st.markdown("**Scores**  " + "  ·  ".join(f"`{k}` {v:g}" for k, v in s.items() if k not in ("tokens",)))
                for metric, why in (r["judge_reasoning"] or {}).items():
                    st.markdown(f"**{metric}** judge: {why}")
                if r["contexts"]:
                    st.caption("Retrieved: " + ", ".join(f"[{c['n']}] p{c['page']} ({c['score']:.2f})" for c in r["contexts"]))
                # label for calibration
                judged = [m for m in LLM_METRICS if m in s]
                if judged:
                    lc1, lc2, lc3 = st.columns([2, 2, 1])
                    lm = lc1.selectbox("Your grade for", judged, key=f"lm{r['id']}")
                    ls = lc2.slider("Score", 1, 5, int(s[lm]), key=f"ls{r['id']}")
                    if lc3.button("Save label", key=f"lb{r['id']}"):
                        calibration.add_label(uid, r["id"], lm, ls)
                        st.toast("Label saved")

# ============================================================ 4. compare
with t_compare:
    runs = [r for r in runner.list_runs(uid) if r["status"] == "done"]
    if len(runs) < 2:
        st.info("You need two finished runs on the same dataset (e.g. prompt v1 and v2).")
    else:
        label = {r["id"]: f"#{r['id']} · {r['dataset']} · v{r['prompt_version']}" for r in runs}
        c1, c2 = st.columns(2)
        a = c1.selectbox("Baseline (A)", list(label), index=1, format_func=label.get)
        b = c2.selectbox("Candidate (B)", list(label), index=0, format_func=label.get)
        try:
            cmp = runner.compare_runs(uid, a, b)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        rows = [{"metric": m, "A": v["a"], "B": v["b"], "delta": v["delta"],
                 "verdict": {True: "✅ better", False: "🔻 worse", None: "="}[v["better"]]}
                for m, v in cmp["metrics"].items() if m != "tokens"]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        judge_rows = [r for r in rows if r["metric"] in LLM_METRICS]
        if judge_rows:
            st.bar_chart(pd.DataFrame(judge_rows).set_index("metric")[["A", "B"]], stack=False)
        st.markdown(f"**{len(cmp['regressions'])} regressions · {len(cmp['improvements'])} improvements**")
        for x in cmp["regressions"]:
            with st.expander(f"🔻 {x['question']}"):
                c1, c2 = st.columns(2)
                c1.markdown("**A**")
                c1.write(x["answer_a"])
                c2.markdown("**B**")
                c2.write(x["answer_b"])
                for m, why in (x["judge_reasoning_b"] or {}).items():
                    st.caption(f"{m}: {why}")
        st.caption("Rule: activate B only if no important metric got worse and you have read every regression.")

# ============================================================ 5. calibration
with t_calib:
    st.write("Grade some results yourself on the **Results** tab (aim for 20+ labels per metric). "
             "Then check whether the LLM judge agrees with you.")
    report = calibration.calibration_report(uid)
    rows = [{"metric": m, "labels": s.get("n", 0), "exact": s.get("exact"), "within ±1": s.get("within_1"),
             "pass/fail agree": s.get("pass_fail_agreement"), "MAE": s.get("mae"),
             "judge bias": s.get("judge_bias")} for m, s in report.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("judge bias > 0 means the judge is more lenient than you. If pass/fail agreement < 80%, write a "
               "new judge_* prompt version (Prompts page), re-run, and check again.")
