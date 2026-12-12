import difflib

import streamlit as st

from rag_core import prompts
from ui_common import current_user

user = current_user()
st.title("📝 Prompts")
st.caption("Every prompt is versioned in Neon. Versions are never edited, only added, so old eval runs stay "
           "reproducible. Workflow: create a version → evaluate it → compare with the active one → activate.")

names = prompts.list_prompt_names()
name = st.selectbox("Prompt", names, index=names.index("rag_system") if "rag_system" in names else 0)
versions = prompts.list_versions(name)
by_v = {v["version"]: v for v in versions}
active = next((v["version"] for v in versions if v["is_active"]), None)

st.dataframe(
    [{"version": f"v{v['version']}", "active": "✅" if v["is_active"] else "", "notes": v["notes"],
      "created": v["created_at"].strftime("%Y-%m-%d %H:%M")} for v in versions],
    hide_index=True, width="stretch",
)

tab_view, tab_diff, tab_new = st.tabs(["View / activate", "Diff", "New version"])

with tab_view:
    v = st.selectbox("Version", list(by_v), index=list(by_v).index(active) if active else 0,
                     format_func=lambda x: f"v{x}" + (" (active)" if x == active else ""))
    st.code(by_v[v]["content"], language="markdown", wrap_lines=True)
    if v != active and st.button(f"Activate v{v}", type="primary"):
        prompts.activate_version(name, v)
        st.success(f"{name} v{v} is now active.")
        st.rerun()

with tab_diff:
    if len(versions) < 2:
        st.info("Only one version so far.")
    else:
        c1, c2 = st.columns(2)
        a = c1.selectbox("From", list(by_v), index=0, format_func=lambda x: f"v{x}")
        b = c2.selectbox("To", list(by_v), index=len(by_v) - 1, format_func=lambda x: f"v{x}")
        diff = difflib.unified_diff(by_v[a]["content"].splitlines(), by_v[b]["content"].splitlines(),
                                    f"v{a}", f"v{b}", lineterm="")
        st.code("\n".join(diff) or "(identical)", language="diff")

with tab_new:
    with st.form("new_version"):
        base = by_v[active]["content"] if active else ""
        content = st.text_area("Content", value=base, height=320,
                               help="Placeholders: rag_system → {context}; judges → {question} {answer} {context} {reference}")
        notes = st.text_input("What changed and why?")
        make_active = st.checkbox("Activate immediately (not recommended: evaluate first)")
        if st.form_submit_button("Create version", type="primary"):
            if name == "rag_system" and "{context}" not in content:
                st.error("rag_system prompts must contain {context}.")
            else:
                new_v = prompts.create_version(name, content, notes, user["id"], activate=make_active)
                st.success(f"Created {name} v{new_v}. Evaluate it on the Evaluation page.")
                st.rerun()
