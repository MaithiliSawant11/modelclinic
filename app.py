"""ModelClinic user workspace. Run with launch.py for persistent local history."""
import csv
from datetime import datetime
import json
import os
import re
from pathlib import Path
import sqlite3
from accounts import Accounts, STYLES, DEPTHS

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

import visuals
from chat_format import blocks
from assistant import SUGGESTIONS, explain, check_groq_connection
from dashboard import build_report, headers
from retrieval import ISSUES, METHODS, VERSION, chunks_from_notebook, embed, search
from storage import History
from hosted import CloudAccounts, CloudHistory, SessionExpired

local = os.getenv("MODELCLINIC_LOCAL") == "1"
state = st.session_state


def hosted_groq_key():
    """Read the operator's secret only on the server. Never use a widget or session state."""
    try:
        value = st.secrets.get("GROQ_API_KEY", "")
    except (StreamlitSecretNotFoundError, FileNotFoundError):
        value = ""
    return value.strip() if isinstance(value, str) else ""


def accounts():
    root = Path(os.getenv("MODELCLINIC_HOME", str(Path.home() / ".modelclinic")))
    return Accounts(root)


def logout():
    if "cloud" in state:
        state.cloud.sign_out()
    # Wipe all account-specific widgets, uploads, keys, and audit state.
    for key in list(state.keys()):
        del state[key]


def authenticate(manager):
    profile = manager.profile(state.get("account_id"))
    if profile:
        return profile
    st.html(visuals.BRAND)
    _, main, _ = st.columns([1, 2, 1])
    with main, st.container(key="auth_panel"):
        st.title("Your private workspace")
        st.caption("Sign in to keep your audits, conversations and assistant preferences together.")
        if isinstance(manager, CloudAccounts) and hosted_groq_key():
            st.caption("You can turn on AI explanations in chat after signing in.")
        mode = st.radio("Account", ["Sign in", "Create account"], horizontal=True)
        with st.form("auth_form", clear_on_submit=True):
            name = st.text_input("Full name", max_chars=80) if mode == "Create account" else ""
            email = st.text_input("Email", max_chars=254)
            password = st.text_input("Password", type="password", max_chars=256)
            confirm = st.text_input("Confirm password", type="password", max_chars=256) if mode == "Create account" else ""
            submitted = st.form_submit_button(mode, type="primary", width="stretch")
        if submitted:
            try:
                if mode == "Create account":
                    if password != confirm:
                        raise ValueError("Passwords don't match.")
                    uid = manager.create(name, email, password)
                    if not uid:
                        st.info("Check your email to confirm your account, then come back and sign in.")
                        return None
                else:
                    uid = manager.login(email, password)
                if not uid:
                    st.error("Couldn't sign in. Check your credentials or wait a minute after repeated attempts.")
                else:
                    for key in list(state.keys()):
                        del state[key]
                    if isinstance(manager, CloudAccounts):
                        state.cloud = manager
                    state.account_id = uid
                    st.rerun()
            except ValueError as error:
                st.error(str(error))
        if isinstance(manager, CloudAccounts):
            st.caption("Online accounts are separate from your local installation. Use a password of at least 10 characters.")
        else:
            st.caption("Local password authentication. Email acts as your login identifier. Email ownership is not verified.")
    return None


def reset():
    for key in ("run", "chat", "results", "previous_run", "saved_id", "filter_query", "related"):
        state.pop(key, None)


def new_audit():
    reset()
    state.workspace = "Upload"


def activate(run):
    if state.get("run") != run:
        state.run = run
        for key in ("chat", "results", "filter_query", "related", "previous_run"):
            state.pop(key, None)


def sidebar(runs, profile, manager):
    st.html(visuals.BRAND)
    st.text("Welcome, " + profile["name"])
    st.caption("Your private account")
    st.button("Sign out", on_click=logout, width="stretch")
    with st.expander("Personalize assistant"):
        with st.form("preferences"):
            style = st.selectbox("Explanation style", STYLES, index=STYLES.index(profile["style"]))
            depth = st.selectbox("Answer length", DEPTHS, index=DEPTHS.index(profile["depth"]))
            if st.form_submit_button("Save preferences"):
                manager.preferences(profile["id"], style, depth)
                st.rerun()
    st.radio("Workspace", ["Upload", "History"], key="workspace", on_change=reset)
    if state.get("run") or state.workspace == "History":
        st.button("New audit", icon=":material/add:", on_click=new_audit, width="stretch")
    st.caption(f"{len(runs)} saved {'audit' if len(runs)==1 else 'audits'} · " + "Private account history")
    st.divider()
    if isinstance(manager, CloudAccounts):
        with st.expander("What gets saved?"):
            st.write("Your account stores your reports, notebook excerpts, search index and conversations. "
                     "Raw CSV rows are not saved. Deleting an audit also deletes its conversation.")
        return None
    return local_options()


def local_options():
    use_local = local
    choices = ["Offline", "Ollama", "Groq"] if use_local else ["Offline", "Groq"]
    provider = st.selectbox("Assistant mode", choices)
    model = "qwen3:4b"
    key = ""
    if provider == "Groq":
        key = (os.getenv("GROQ_API_KEY") or "").strip() if use_local else ""
        if key:
            st.caption("Using the API key saved on this computer.")
            if st.checkbox("Use a different API key"):
                key = ""
        if not key:
            key = st.text_input("Groq API key", type="password", placeholder="gsk_…").strip()
            st.caption("[Create a Groq API key](https://console.groq.com/keys)")
        if st.button("Test Groq connection", disabled=not key, width="stretch"):
            with st.spinner("Sending a test greeting to Groq…"):
                success, message = check_groq_connection(key)
            (st.success if success else st.error)(message)
        consent = st.checkbox("Send questions, recent conversation, preferences, audit evidence and matched code excerpts to Groq.")
        if not (consent and key):
            st.caption("Offline answers are active until you add a key and enable sharing.")
            provider = "Offline"
    elif provider == "Ollama":
        model = st.selectbox("Local model", ["qwen3:4b", "qwen3:0.6b"])
        st.caption("Start Ollama and install the selected model once.")
        st.code("ollama pull " + model, language=None)
    else:
        st.caption("Works without an API key. Answers are based on your audit and its notebook.")
    with st.expander("What gets saved?"):
        st.write("Your account stores reports, filenames, notebook code, search index and audit conversations. Raw CSV rows and API keys are not saved in the account database.")
        st.write("Delete an audit from History to remove its report and indexed cells.")
    return provider, key, model


def upload(store):
    st.html(visuals.hero(None), unsafe_allow_javascript=True)
    left, right = st.columns(2)
    notebook = left.file_uploader("Python notebook", type="ipynb", max_upload_size=10)
    data = right.file_uploader("Split data", type="csv", max_upload_size=15)
    if notebook is None or data is None:
        with st.expander("How to prepare your CSV", expanded=True):
            st.write("Use your own classification dataset and any column names. After upload, choose the roles of your own columns.")
            st.markdown(
                "- **Features:** the inputs to your model (any number and names).\n"
                "- **Actual label:** the true class of each row.\n"
                "- **Train/test assignment:** a column containing `train` or `test` from your actual experiment.\n"
                "- **Predicted label (optional):** your model's predicted class for each test row."
            )
            st.caption("A raw dataset without the original split cannot verify train/test overlap or held-out scores. Export the actual split from your experiment; see the README for an example. The notebook is read, not executed. Use UTF-8 files.")
        return
    columns = headers(data.getvalue())
    st.write("Map columns from your uploaded CSV. Confirm the label and split choices before running.")

    def select(col, label, choices, aliases, optional=False):
        default = next((i for i, name in enumerate(choices) if name and name.lower().strip() in aliases),
                       0 if optional else None)
        return col.selectbox(label, choices, index=default,
                             format_func=lambda x: x or "No predictions",
                             placeholder="Choose a column")

    a, b, c = st.columns(3)
    target = select(a, "Actual label", columns, ["target", "success", "label", "y", "y_true"])
    split = select(b, "Partition (train / test)", [x for x in columns if x != target], ["split", "partition", "set"])
    remaining = [x for x in columns if x not in (target, split)]
    prediction = select(c, "Predicted label", [None] + remaining, ["prediction", "predicted", "y_pred"], optional=True)
    if target is None or split is None:
        st.info("Select the true label and the actual train/test assignment columns to continue.")
        return
    features = [x for x in remaining if x != prediction]
    st.caption("Overlap compares all remaining columns. Remove IDs or unused predictions from the CSV.")
    st.text(", ".join(features))
    if not features:
        st.warning("Include at least one feature column.")
    if st.button("Run audit", type="primary", icon=":material/play_arrow:", disabled=not features):
        raw = notebook.getvalue()
        with st.spinner("Checking the split and indexing notebook cells with MiniLM and CodeBERT…"):
            report = build_report(raw, data.getvalue(), target, split, prediction)
            chunks = chunks_from_notebook(raw)
            embed(chunks)
            activate(store.save(notebook.name, data.name, report, chunks, VERSION))
        st.rerun()


def run_label(run):
    created = datetime.fromisoformat(run["created"]).astimezone().strftime("%d %b %H:%M")
    return f"#{run['id']} · {run['notebook']} · {created}"


def saved(store, runs):
    if not runs:
        st.info("Your audit history is empty. Upload a notebook and CSV to begin.")
        return
    options = {item["id"]: run_label(item) for item in runs}
    run = st.selectbox("Open a saved audit", options.keys(), format_func=options.get, key="saved_id")
    activate(run)
    with st.expander("Remove this audit"):
        st.caption("Deletes its stored report and indexed notebook cells.")
        if st.button("Delete audit " + str(run)):
            store.delete(run)
            for key in ("run", "chat", "results"):
                state.pop(key, None)
            st.rerun()


def evaluation(data):
    values = visuals.metrics(data)
    styles = []
    for index, (_, value) in enumerate(values):
        styles.append(f".st-key-score{index} {{--tone:{visuals.TONES[index]};--amount:{value:.4%}}}")
    st.markdown("<style>" + "".join(styles) + "</style>", unsafe_allow_html=True)
    for index, (col, (label, value)) in enumerate(zip(st.columns(len(values)), values)):
        with col.container(key=f"score{index}"):
            st.metric(label, f"{value:.1%}")
    if "supplied_predictions" not in data:
        st.info("Choose a prediction column to see model scores. The notebook and overlap checks are available below.")
        return
    left, right = st.columns([1, 1.1])
    result = data["evaluation"]
    labels = result["labels"]
    with left, st.container(key="matrix"):
        st.subheader("Confusion matrix")
        if len(labels) <= 12:
            st.plotly_chart(visuals.matrix_chart(result), theme=None, config={"displayModeBar": False}, width="stretch")
        else:
            st.caption("Rows show actual labels. Columns show predicted labels.")
            st.dataframe([{"Actual": label, **dict(zip(["Pred " + name for name in labels], values))}
                          for label, values in zip(labels, result["matrix"])], hide_index=True)
    with right, st.container(key="classdetail"):
        st.subheader("Class metrics")
        st.html(visuals.class_table(result))
        if len(data["test_class_counts"]) == 1:
            st.warning("Only one class appears in the test labels. Other classes cannot be evaluated for recall.")


def evidence(report):
    code, data = report["notebook"], report["dataset"]
    with st.container(key="notebook"):
        st.subheader("Notebook checks")
        if code["unparsed_code_cells"]:
            st.warning(f"Could not parse cells {code['unparsed_code_cells']}. Review them manually.")
        if not code["findings"]:
            st.info("No direct fit_transform → train_test_split pattern found in parsed cells.")
        for item in code["findings"]:
            st.warning("Review preprocessing before the split")
            for key in ("fit", "split"):
                ref = item[key]
                st.caption(f"Cell {ref['cell']} · Line {ref['line']}")
                st.code(ref["snippet"], language="python", wrap_lines=True)
            st.write(item["explanation"])
        st.caption("This rule follows direct assignments in saved cell order. Review helper functions and execution order separately.")
    with st.container(key="overlap"):
        st.subheader("Feature overlap")
        st.markdown(f"**{data['test_rows_with_train_feature_match']:,} of {data['test_rows']:,}** test rows exactly match a training row.")
        st.text("Compared columns · " + ", ".join(data["feature_match_columns"]))
        st.caption("Values are compared as CSV text. Verify whether matches refer to the same underlying record.")


def references(matches):
    for row in matches:
        st.caption(f"Audit {row['run']} · Cell {row['cell']} · From line {row['line']} · Rank score {row['score']:.3f}")
        st.code(row["source"], language="python", wrap_lines=True)


def render_answer(body):
    for kind, part in blocks(body):
        if kind != "markdown":
            st.code(part, language=kind if kind in {"python", "sql", "json", "bash"} else None,
                    wrap_lines=True)
        else:
            # Strip markdown link/image syntax and HTML tags before displaying model prose.
            part = re.sub(r"!?\[([^\]\n]*)\]\([^\n)]*\)", r"\1", part)
            part = part.replace("<", "&lt;").replace(">", "&gt;").replace("[", "\\[").replace("]", "\\]")
            st.markdown(part.strip(), unsafe_allow_html=False)


def hosted_options(store):
    """Ask before sharing any part of the signed-in user's current audit."""
    key = hosted_groq_key()
    offline = ("Offline", "", "")
    if not key:
        st.caption("AI is temporarily unavailable. You can still ask questions about your audit.")
        return offline, None
    st.caption("AI uses Groq. If you turn it on, your questions, recent chat, preferences, "
               "audit findings and relevant notebook code may be sent to Groq. Leave it off to keep answers local.")
    consent = st.toggle("Use AI for my answers", key="allow_groq", value=False)
    if not consent:
        return offline, None

    counter = st.empty()

    def update(remaining):
        if remaining is None:
            counter.caption("AI is temporarily unavailable. Your audit can still answer questions.")
        elif remaining <= 0:
            counter.caption("Daily AI limit reached. Local answers are available until midnight IST.")
        else:
            counter.caption(f"{remaining} of 10 AI questions left today · Resets at midnight IST")

    def reserve():
        left = store.ai_quota(consume=True)
        update(left)
        return left

    update(store.ai_quota())
    return ("Groq", key, ""), reserve


def questions(report, store, options, profile):
    reserve = None
    if isinstance(store, CloudHistory):
        options, reserve = hosted_options(store)
    history = store.messages(state.run)
    if history and st.button("Clear conversation", key="clear_chat"):
        store.clear_messages(state.run)
        st.rerun()
    st.caption("Ask in your own words. I'll explain what your results mean and help you decide what to check next.")
    question = None
    for col, suggestion in zip(st.columns(3), SUGGESTIONS):
        if col.button(suggestion, width="stretch"):
            question = suggestion
    messages = st.container(key="conversation")
    question = st.chat_input("What's on your mind about this model?", max_chars=600) or question
    if question and question.strip():
        with st.spinner("Looking at your audit…"):
            previous = history[-1][0] if history else ""
            reply = explain(report, question.strip(), store, state.run, *options, previous=previous,
                            conversation=history[-4:] if options[0] != "Offline" else [],
                            preferences={"style":profile["style"], "depth":profile["depth"]},
                            reserve_question=reserve)
            store.add_message(state.run, question.strip(), reply)
            history.append((question.strip(), reply))
    with messages:
        if not history:
            with st.chat_message("assistant", avatar=":material/monitor_heart:"):
                st.text("Hi " + profile["name"] + "! I'm your ModelClinic assistant. I can help you make sense of your scores, spot possible mistakes, and work out what to improve. Where would you like to start?")
        show_all = len(history) > 10 and st.checkbox("Show earlier messages", key="show_all_chat")
        for prompt, reply in (history if show_all else history[-10:]):
            st.chat_message("user").text(prompt)
            with st.chat_message("assistant", avatar=":material/monitor_heart:"):
                render_answer(reply["text"])
                if "Offline" in reply["route"] and reply["route"] != "Offline":
                    reason = reply.get("detail") or "The original request did not record a specific reason."
                    st.caption(f"{reason} Showing the local audit answer.")
                with st.expander("Sources & technical details"):
                    st.caption(reply["route"])
                    if reply.get("detail") and "Offline" not in reply["route"]:
                        st.caption(reply["detail"])
                    if reply["facts"]:
                        st.text(reply["facts"])
                    else:
                        st.caption("Answer is based on the current audit rules.")
                    if reply["refs"]:
                        references(reply["refs"])


def explorer(store, others):
    st.subheader("Find notebook evidence")
    method = st.selectbox("Ranking method", METHODS, index=METHODS.index("MiniLM"))
    query = st.text_input("Search cells", placeholder="Where did I scale the inputs?", max_chars=500, key="filter_query")
    issue = None
    if method in ("CodeBERT", "Hybrid"):
        choices = ISSUES if method == "CodeBERT" else ["Auto"] + ISSUES
        selected = st.selectbox("Issue to inspect", choices)
        issue = None if selected == "Auto" else selected
        st.caption("CodeBERT ranks cells for review. The notebook check provides rule-based evidence.")
    extra = []
    if others:
        extra = st.multiselect("Also search these audits", list(others), format_func=others.get, key="related")
    scope = (state.run, *extra)
    signature = (scope, query, method, issue)
    if st.button("Search", disabled=not query.strip() and not issue):
        with st.spinner("Searching notebook cells…"):
            matches = []
            for run in scope:
                matches.extend(search(store, run, query or issue, method, issue))
            state.results = (signature, matches)
    if state.get("results") and state.results[0] == signature:
        if not state.results[1]:
            st.info("No matching cells. Try a different query or ranking method.")
        references(state.results[1])


def comparison(store, report, others):
    if not others:
        st.info("Run a second audit to compare scores and findings.")
        return
    other = st.selectbox("Compare with", list(others), format_func=others.get, key="previous_run")
    prior = store.load(other)

    def summary(item):
        data = item["dataset"]
        values = {label: f"{value:.2%}" for label, value in visuals.metrics(data)}
        return {"Target": item["inputs"]["target"], "Training rows": str(data["train_rows"]),
                "Test rows": str(data["test_rows"]), **values,
                "Feature matches": str(data["test_rows_with_train_feature_match"]),
                "Notebook warnings": str(len(item["notebook"]["findings"]))}

    a, b = summary(report), summary(prior)
    st.table([{"Measure": label, f"Audit {state.run}": a.get(label, "—"), f"Audit {other}": b.get(label, "—")}
              for label in dict.fromkeys([*a, *b])])
    st.caption("Compare model performance on the same held-out examples and target. A matching row count alone cannot establish that.")


def main(cloud_config=None):
    if cloud_config:
        if "cloud" not in state:
            state.cloud = CloudAccounts(*cloud_config)
        manager = state.cloud
    else:
        manager = accounts()
    profile = authenticate(manager)
    if not profile:
        return
    store = CloudHistory(manager, profile["id"]) if cloud_config else History(manager.history_path(profile["id"]))
    runs = store.list_runs()
    with st.sidebar:
        options = sidebar(runs, profile, manager)
    if state.workspace == "History":
        saved(store, runs)
    elif not state.get("run"):
        upload(store)
        return
    if not state.get("run"):
        return
    current = next((r for r in runs if r["id"] == state.run), None)
    if not current:
        reset()
        st.rerun()
    report = store.load(state.run)
    others = {r["id"]: run_label(r) for r in runs if r["id"] != state.run}
    st.html(visuals.hero(report), unsafe_allow_javascript=True)
    st.text(f"Audit {state.run}   /   {current['notebook']}   /   {current['dataset']}")
    summary, chat, find, compare = st.tabs(["Report", "Ask ModelClinic", "Search cells", "Compare"])
    with summary:
        evaluation(report["dataset"])
        evidence(report)
        st.download_button("Export JSON", json.dumps(report, indent=2), "audit.json",
                           "application/json", icon=":material/download:")
    with chat, st.container(key="questions"):
        st.subheader("Ask about this audit")
        questions(report, store, options, profile)
    with find:
        explorer(store, others)
    with compare:
        comparison(store, report, others)



def run_app(cloud_config=None):
    st.set_page_config(page_title="ModelClinic · Audit workspace", page_icon=":material/monitor_heart:", layout="wide")
    st.markdown("<style>" + visuals.css() + (visuals.ASSETS / "app.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)
    try:
        main(cloud_config)
    except SessionExpired as error:
        logout()
        st.warning(str(error))
        st.button("Back to sign in")
    except (ValueError, csv.Error, RecursionError, OverflowError, sqlite3.Error, OSError) as error:
        st.error(str(error))


if __name__ == "__main__":
    run_app()
