"""Prompt Evaluation Framework - Streamlit dashboard.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_core.comparison import (
    EvaluationAborted, RunConfig, best_prompt, metric_columns, metric_matrix,
    metric_winners, pairwise_comparison, run_evaluation, summarize,
)
from app_core.dataset import DatasetError, dataset_to_csv_bytes, dataset_to_json_bytes, load_dataset, load_sample_dataset
from app_core.evaluator import DEFAULT_WEIGHTS, METRIC_DESCRIPTIONS, Evaluator, LLMJudgeMetric
from app_core.llm import (
    DEFAULT_MODEL, SUGGESTED_MODELS, LLMClient, LLMConfig, api_key_configured,
)
from app_core.reporting import build_pdf_report, results_to_csv_bytes, results_to_json_bytes, save_reports
from app_core.templates import PromptTemplate, TemplateError, TemplateManager, compare_templates
from utils.helpers import REPORTS_DIR, SAMPLE_DATASET_PATH

st.set_page_config(page_title="Prompt Evaluation Framework", page_icon="🧪", layout="wide", initial_sidebar_state="expanded")

PAGES = [
    "🏠 Home Dashboard", "📝 Prompt Templates", "📂 Dataset Upload", "▶️ Run Evaluation",
    "⚖️ Compare Prompts", "📊 Evaluation Results", "⬇️ Download Reports",
]
METRIC_LABELS = {"relevance": "Relevance", "accuracy": "Accuracy", "completeness": "Completeness",
                 "clarity": "Clarity", "conciseness": "Conciseness", "llm_judge": "LLM Judge"}
PLOT_COLORS = px.colors.qualitative.Bold

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1280px;}
.hero {background: linear-gradient(120deg,#4F46E5 0%,#7C3AED 55%,#06B6D4 100%); color:#fff; padding: 1.4rem 1.6rem;
       border-radius: 16px; margin-bottom: 1.1rem;}
.hero h1 {margin:0; font-size: 1.7rem; color:#fff;} .hero p {margin:.3rem 0 0; opacity:.92;}
.card {border:1px solid rgba(128,128,160,.30); border-radius:14px; padding:1rem 1.1rem; background: rgba(128,128,160,.08);
       height:100%; min-height: 104px;}
.card .label {font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; opacity:.7;}
.card .value {font-size:1.7rem; font-weight:700; line-height:1.25; word-break:break-word;}
.card .hint {font-size:.8rem; opacity:.65;}
.badge {display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.78rem; font-weight:600;}
.badge.mock {background:#FEF3C7; color:#92400E;} .badge.live {background:#D1FAE5; color:#065F46;}
.best {border-left:6px solid #10B981; padding:.9rem 1.1rem; border-radius:10px; background: rgba(16,185,129,.12);}
@media (max-width: 700px) {.card .value {font-size:1.3rem;} .hero h1 {font-size:1.3rem;}}
</style>
"""


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------
def init_state() -> None:
    if "manager" not in st.session_state:
        st.session_state.manager = TemplateManager()
    defaults = {"dataset": None, "results": None, "summary": None, "run_info": None, "pdf_cache": None,
                "mode": "Auto", "model_choice": None, "temperature": 0.2, "max_tokens": 700}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def make_client(config_only: bool = False) -> LLMClient:
    mode = st.session_state.mode
    mock = True if mode == "Mock Mode" else False if mode == "Groq API" else None
    model = st.session_state.get("model_name") or DEFAULT_MODEL
    return LLMClient(LLMConfig(model=model, temperature=st.session_state.temperature,
                               max_tokens=st.session_state.max_tokens, mock_mode=mock))


def card(label: str, value: str, hint: str = "") -> str:
    return f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div><div class="hint">{hint}</div></div>'


def cards(items: List[tuple]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, hint) in zip(cols, items):
        col.markdown(card(label, value, hint), unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def need_results() -> bool:
    if st.session_state.results is None:
        st.info("No evaluation results yet. Go to **▶️ Run Evaluation** to create some.")
        return False
    return True


def parse_key_values(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        if "=" not in line:
            raise ValueError(f"Invalid line '{line}': use name=value.")
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"Invalid variable name '{key}'.")
        out[key] = value.strip()
    return out


def sidebar() -> str:
    with st.sidebar:
        st.markdown("## 🧪 Prompt Evaluator")
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        st.markdown("**LLM settings**")
        st.selectbox("Mode", ["Auto", "Mock Mode", "Groq API"], key="mode",
                     help="Auto uses Groq when GROQ_API_KEY is set, otherwise Mock Mode.")
        client = make_client()
        if client.mock_mode:
            st.markdown('<span class="badge mock">MOCK MODE - simulated answers</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge live">GROQ API - live</span>', unsafe_allow_html=True)
        if st.session_state.mode == "Groq API" and not api_key_configured():
            st.error("GROQ_API_KEY is not set. Add it to your .env file and restart.")
        options = list(dict.fromkeys([DEFAULT_MODEL, *SUGGESTED_MODELS]))
        if st.session_state.get("live_models"):
            options = list(dict.fromkeys(options + st.session_state.live_models))
        choice = st.selectbox("Model", options + ["Custom..."], key="model_choice_widget")
        st.session_state.model_name = st.text_input("Custom model id", value=DEFAULT_MODEL) if choice == "Custom..." else choice
        if api_key_configured() and st.button("Refresh model list from Groq", width="stretch"):
            with st.spinner("Fetching models..."):
                st.session_state.live_models = LLMClient(LLMConfig(mock_mode=False)).list_models()
            st.rerun()
        st.slider("Temperature", 0.0, 1.5, key="temperature", step=0.05)
        st.slider("Max response tokens", 64, 2048, key="max_tokens", step=32)
        st.caption("The API key is read only from the GROQ_API_KEY environment variable.")
    return page


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home() -> None:
    hero("Prompt Evaluation Framework", "Compare prompt templates, score LLM responses automatically and rank what works best.")
    mgr: TemplateManager = st.session_state.manager
    ds = st.session_state.dataset
    results = st.session_state.results
    best = best_prompt(st.session_state.summary) if st.session_state.summary is not None else "-"
    cards([
        ("Prompt templates", str(len(mgr.names())), "available"),
        ("Dataset rows", str(len(ds)) if ds else "0", ds.source if ds else "no dataset loaded"),
        ("Responses evaluated", str(len(results)) if results is not None else "0", "last run"),
        ("Best prompt", best, "highest mean overall score"),
    ])
    st.write("")
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Quick start")
        st.markdown(
            "1. **Prompt Templates** - review or create templates (use `{{question}}` and your own `{{variables}}`).\n"
            "2. **Dataset Upload** - load a CSV/JSON file or the built-in sample dataset.\n"
            "3. **Run Evaluation** - pick templates and run (Mock Mode works without an API key).\n"
            "4. **Compare / Results** - inspect rankings and metric charts.\n"
            "5. **Download Reports** - export CSV, JSON and PDF."
        )
        st.info("Scores are heuristic. 'Accuracy' measures similarity to a reference answer, not verified truth.")
    with right:
        st.subheader("Latest ranking")
        if st.session_state.summary is not None:
            s = st.session_state.summary
            fig = px.bar(s.sort_values("overall"), x="overall", y="prompt_name", orientation="h", range_x=[0, 10],
                         text="overall", color="overall", color_continuous_scale="Viridis")
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False, yaxis_title=None,
                              xaxis_title="Average overall score")
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("Run an evaluation to see rankings here.")
    with st.expander("How scoring works"):
        for name, text in METRIC_DESCRIPTIONS.items():
            st.markdown(f"**{METRIC_LABELS.get(name, name)}** (weight {DEFAULT_WEIGHTS.get(name, 0):.0%}) - {text}")


def page_templates() -> None:
    hero("Prompt Template Management", "Create, edit, validate and compare reusable prompt configurations.")
    mgr: TemplateManager = st.session_state.manager
    NEW = "➕ New template"
    selected = st.selectbox("Template", [NEW] + mgr.names(), key="tpl_selected")
    is_new = selected == NEW
    current: Optional[PromptTemplate] = None if is_new else mgr.get(selected)
    k = "new" if is_new else selected  # widget keys change with the selection so values reset

    left, right = st.columns([3, 2])
    with left:
        name = st.text_input("Name", value="" if is_new else current.name, key=f"n_{k}")
        desc = st.text_input("Description", value="" if is_new else current.description, key=f"d_{k}")
        system = st.text_area("System prompt", value="You are a helpful assistant." if is_new else current.system_prompt,
                              height=80, key=f"s_{k}")
        body = st.text_area("Template (use {{question}} and optional {{variables}})",
                            value="{{question}}" if is_new else current.template, height=170, key=f"t_{k}")
        defaults_text = st.text_area("Variable defaults (one per line: name=value)",
                                     value="" if is_new else "\n".join(f"{a}={b}" for a, b in current.defaults.items()),
                                     height=80, key=f"v_{k}")
    try:
        defaults = parse_key_values(defaults_text)
        draft = PromptTemplate(name.strip(), body, desc.strip(), system, defaults)
        errors = draft.validate()
    except ValueError as exc:
        draft, errors = None, [str(exc)]

    with right:
        st.markdown("**Validation**")
        if errors:
            for e in errors:
                st.error(e)
        else:
            st.success("Template is valid.")
            st.caption("Variables: " + (", ".join(f"`{v}`" for v in draft.variables) or "none"))
        st.markdown("**Live preview**")
        sample_q = st.text_input("Sample question", "What is photosynthesis?", key=f"pq_{k}")
        if draft and not errors:
            st.code(f"[system]\n{draft.render_system(sample_q)}\n\n[user]\n{draft.render(sample_q)}", language="text")

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("💾 Save" if not is_new else "💾 Create", type="primary", disabled=bool(errors), width="stretch"):
        try:
            mgr.create(draft) if is_new else mgr.update(selected, draft)
            st.session_state.flash = f"Template '{draft.name}' saved."
            st.rerun()
        except TemplateError as exc:
            st.error(str(exc))
    if not is_new:
        if b2.button("📄 Duplicate", width="stretch"):
            copy = mgr.duplicate(selected)
            st.session_state.flash = f"Created '{copy.name}'."
            st.rerun()
        if b3.button("🗑️ Delete", width="stretch"):
            st.session_state.confirm_delete = selected
        if st.session_state.get("confirm_delete") == selected:
            st.warning(f"Delete '{selected}' permanently?")
            if st.button("Yes, delete it"):
                mgr.delete(selected)
                st.session_state.confirm_delete = None
                st.session_state.flash = f"Deleted '{selected}'."
                st.rerun()
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))

    st.divider()
    st.subheader("Template comparison")
    if len(mgr.names()) >= 2:
        c1, c2 = st.columns(2)
        a = c1.selectbox("Template A", mgr.names(), index=0, key="cmp_a")
        b = c2.selectbox("Template B", mgr.names(), index=1, key="cmp_b")
        if a == b:
            st.warning("Choose two different templates.")
        else:
            q = st.text_input("Question for the rendered comparison", "Why is the sky blue?", key="cmp_q")
            ta, tb = mgr.get(a), mgr.get(b)
            info = compare_templates(ta, tb, q)
            m1, m2 = st.columns(2)
            for col, t in ((m1, ta), (m2, tb)):
                col.markdown(f"**{t.name}** - {info['length_words'][t.name]} words, variables: {', '.join(t.variables) or 'none'}")
                col.code(t.render(q), language="text")
            st.markdown("**Differences**")
            st.code(info["diff"], language="diff")
    else:
        st.caption("Create at least two templates to compare them.")

    st.divider()
    ex, im = st.columns(2)
    ex.download_button("⬇️ Export templates (JSON)", mgr.export_json(), "templates.json", "application/json", width="stretch")
    upload = im.file_uploader("Import templates (JSON)", type=["json"], key="tpl_import")
    if upload is not None and st.button("Import uploaded templates"):
        try:
            count = mgr.import_json(upload.getvalue().decode("utf-8"))
            st.success(f"Imported {count} template(s) (existing names were kept).")
        except (TemplateError, UnicodeDecodeError) as exc:
            st.error(f"Import failed: {exc}")


def page_dataset() -> None:
    hero("Dataset Upload", "Load questions with optional reference answers from CSV or JSON.")
    c1, c2 = st.columns([3, 2])
    with c1:
        upload = st.file_uploader("Upload a CSV or JSON dataset", type=["csv", "json"])
        if upload is not None and st.session_state.get("loaded_upload") != (upload.name, upload.size):
            try:
                st.session_state.dataset = load_dataset(upload.getvalue(), upload.name)
                st.session_state.loaded_upload = (upload.name, upload.size)
                st.success(f"Loaded {len(st.session_state.dataset)} rows from {upload.name}.")
            except DatasetError as exc:
                st.error(f"Could not load dataset: {exc}")
            except Exception as exc:  # unexpected parser failure: never crash the app
                st.error(f"Unexpected error while reading the file: {exc}")
    with c2:
        st.markdown("**Or use the sample dataset**")
        if st.button("Load sample dataset (15 Q&A)", width="stretch"):
            st.session_state.dataset = load_sample_dataset()
            st.session_state.loaded_upload = None
            st.success("Sample dataset loaded.")
        st.download_button("⬇️ Download sample CSV", SAMPLE_DATASET_PATH.read_bytes(), "sample_dataset.csv", "text/csv", width="stretch")
    st.caption("Expected columns - question (also: prompt, query, input) and optional reference_answer (also: reference, answer, expected). "
               "JSON may be a list of objects, a list of question strings, or an object with a 'data' list.")

    ds = st.session_state.dataset
    if ds is None:
        st.info("No dataset loaded yet.")
        return
    st.divider()
    cards([("Source", ds.source or "-", "dataset"), ("Rows", str(len(ds)), "questions"),
           ("With reference", f"{ds.reference_count}/{len(ds)}", "answers for accuracy scoring"),
           ("Avg question length", f"{ds.data['question'].str.split().str.len().mean():.1f}", "words")])
    for w in ds.warnings:
        st.warning(w)
    st.subheader("Preview")
    st.dataframe(ds.data, width="stretch", height=360, hide_index=True)
    d1, d2 = st.columns(2)
    d1.download_button("Export as CSV", dataset_to_csv_bytes(ds.data), "dataset.csv", "text/csv", width="stretch")
    d2.download_button("Export as JSON", dataset_to_json_bytes(ds.data), "dataset.json", "application/json", width="stretch")


def page_run() -> None:
    hero("Run Evaluation", "Generate responses for every selected prompt and score them on the same dataset.")
    mgr: TemplateManager = st.session_state.manager
    ds = st.session_state.dataset
    if ds is None:
        st.warning("Load a dataset first (📂 Dataset Upload).")
        return
    valid = [t.name for t in mgr.all() if t.is_valid()]
    chosen = st.multiselect("Prompt templates to compare", valid, default=valid[: min(len(valid), 5)])
    c1, c2 = st.columns(2)
    limit = c1.slider("Questions to evaluate", 1, len(ds), min(len(ds), 15)) if len(ds) > 1 else 1
    client = make_client()
    use_judge = c2.checkbox("Add LLM-as-a-Judge metric (extra Groq call per response)", value=False, disabled=client.mock_mode,
                            help="Not available in Mock Mode.")
    extra_vars = st.text_area("Variable overrides for this run (optional, name=value per line)", height=70,
                              help="Overrides template defaults, e.g. audience=a high school student")
    n_calls = len(chosen) * limit * (2 if use_judge else 1)
    st.caption(f"{len(chosen)} prompt(s) x {limit} question(s) = {len(chosen) * limit} generations"
               + (f" (+{len(chosen) * limit} judge calls)" if use_judge else "")
               + f" | model: `{client.config.model if not client.mock_mode else 'mock'}`")
    if client.mock_mode:
        st.info("Mock Mode: answers are simulated by a built-in engine. Set GROQ_API_KEY to evaluate a real model.")
    if not client.mock_mode and n_calls > 100:
        st.warning("This is a large run; Groq rate limits may slow it down (requests are retried automatically).")

    if st.button("🚀 Run evaluation", type="primary", disabled=not chosen):
        try:
            variables = parse_key_values(extra_vars)
        except ValueError as exc:
            st.error(str(exc))
            return
        evaluator = Evaluator()
        if use_judge:
            evaluator.add_metric(LLMJudgeMetric(LLMClient(LLMConfig(model=client.config.model, temperature=0.0, mock_mode=False))))
        bar = st.progress(0.0, text="Starting...")

        def on_progress(done: int, total: int, label: str) -> None:
            bar.progress(done / total, text=f"{done}/{total} - {label}")

        try:
            results = run_evaluation([mgr.get(n) for n in chosen], ds, client, evaluator, RunConfig(limit, variables), on_progress)
        except EvaluationAborted as exc:
            st.error(f"Evaluation stopped: {exc}")
            return
        except (ValueError, TemplateError) as exc:
            st.error(str(exc))
            return
        bar.progress(1.0, text="Done")
        st.session_state.results = results
        st.session_state.summary = summarize(results)
        st.session_state.pdf_cache = None
        failed = int(results["error"].fillna("").astype(str).ne("").sum())
        try:
            saved = save_reports(results, include_pdf=False)
            st.caption(f"CSV auto-saved to `reports/{saved['csv'].name}`")
        except OSError:
            pass
        if failed:
            st.warning(f"{failed} generation(s) failed and are excluded from scores. See Evaluation Results for details.")
        st.success(f"Evaluation complete. Best prompt: **{best_prompt(st.session_state.summary)}**")
        st.dataframe(st.session_state.summary[["rank", "prompt_name", "overall", "avg_time", "success_rate"]], hide_index=True, width="stretch")


def page_compare() -> None:
    hero("Compare Prompts", "Rankings, metric-wise comparison and head-to-head analysis.")
    if not need_results():
        return
    results, summary = st.session_state.results, st.session_state.summary
    best = summary.sort_values("rank").iloc[0]
    st.markdown(f'<div class="best">🏆 <b>Best-performing prompt: {best.prompt_name}</b> - overall {best.overall:.2f}/10, '
                f'average time {best.avg_time:.2f}s</div>', unsafe_allow_html=True)
    st.write("")
    metrics = [c for c in summary.columns if c in METRIC_LABELS]
    st.subheader("Ranking")
    cfg = {"overall": st.column_config.ProgressColumn("Overall", min_value=0, max_value=10, format="%.2f"),
           "avg_time": st.column_config.NumberColumn("Avg time (s)", format="%.3f"),
           "success_rate": st.column_config.NumberColumn("Success", format="percent")}
    cfg.update({m: st.column_config.NumberColumn(METRIC_LABELS[m], format="%.2f") for m in metrics})
    st.dataframe(summary[["rank", "prompt_name", "overall", *metrics, "avg_time", "success_rate"]], column_config=cfg,
                 hide_index=True, width="stretch")
    winners = metric_winners(summary)
    st.caption("Metric leaders: " + " | ".join(f"**{METRIC_LABELS.get(m, m)}**: {p}" for m, p in winners.items()))

    t1, t2, t3, t4, t5 = st.tabs(["Overall", "Metric-wise", "Radar", "Speed vs quality", "Head-to-head"])
    matrix = metric_matrix(summary)
    with t1:
        fig = px.bar(summary.sort_values("overall"), x="overall", y="prompt_name", orientation="h", text="overall",
                     error_x="overall_std", range_x=[0, 10.8], color="prompt_name", color_discrete_sequence=PLOT_COLORS)
        fig.update_layout(showlegend=False, height=360, yaxis_title=None, xaxis_title="Average overall score (bars: std dev)")
        st.plotly_chart(fig, width="stretch")
    with t2:
        long = matrix.reset_index().melt("prompt_name", var_name="metric", value_name="score")
        long["metric"] = long["metric"].map(METRIC_LABELS)
        fig = px.bar(long, x="metric", y="score", color="prompt_name", barmode="group", range_y=[0, 10],
                     color_discrete_sequence=PLOT_COLORS)
        fig.update_layout(height=420, xaxis_title=None, yaxis_title="Average score (0-10)", legend_title=None)
        st.plotly_chart(fig, width="stretch")
        heat = px.imshow(matrix.rename(columns=METRIC_LABELS), text_auto=".2f", zmin=0, zmax=10, aspect="auto",
                         color_continuous_scale="RdYlGn")
        heat.update_layout(height=60 + 55 * len(matrix), coloraxis_showscale=False, yaxis_title=None)
        st.plotly_chart(heat, width="stretch")
    with t3:
        fig = go.Figure()
        labels = [METRIC_LABELS[c] for c in matrix.columns]
        for i, name in enumerate(matrix.index):
            vals = matrix.loc[name].fillna(0).tolist()
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=labels + labels[:1], name=name, fill="toself", opacity=0.45,
                                          line_color=PLOT_COLORS[i % len(PLOT_COLORS)]))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 10])), height=480)
        st.plotly_chart(fig, width="stretch")
    with t4:
        fig = px.scatter(summary, x="avg_time", y="overall", text="prompt_name", size=[18] * len(summary), color="prompt_name",
                         color_discrete_sequence=PLOT_COLORS)
        fig.update_traces(textposition="top center")
        fig.update_layout(showlegend=False, height=420, xaxis_title="Average response time (s)", yaxis_title="Average overall score",
                          yaxis_range=[0, 10.5])
        st.plotly_chart(fig, width="stretch")
        st.caption("Top-left is best: high quality and fast." + (" Times in Mock Mode are simulated." if results["mock"].any() else ""))
    with t5:
        names = list(summary["prompt_name"])
        if len(names) < 2:
            st.info("Evaluate at least two prompts for a head-to-head comparison.")
        else:
            c1, c2 = st.columns(2)
            a = c1.selectbox("Prompt A", names, index=0, key="pw_a")
            b = c2.selectbox("Prompt B", names, index=1, key="pw_b")
            try:
                pw = pairwise_comparison(results, a, b)
                cards([(f"{a} wins", str(pw[f"{a}_wins"]), "questions"), ("Ties", str(pw["ties"]), "|diff| <= 0.05"),
                       (f"{b} wins", str(pw[f"{b}_wins"]), "questions"), ("Mean difference", f"{pw['mean_difference']:+.2f}", f"A minus B; winner: {pw['winner']}")])
            except ValueError as exc:
                st.warning(str(exc))


def page_results() -> None:
    hero("Evaluation Results", "Explore every generated response, its scores and the reason behind them.")
    if not need_results():
        return
    results: pd.DataFrame = st.session_state.results
    metrics = metric_columns(results) + ["overall"]
    f1, f2 = st.columns([2, 2])
    prompts = f1.multiselect("Prompt", sorted(results["prompt_name"].unique()), default=sorted(results["prompt_name"].unique()))
    search = f2.text_input("Search question or response")
    f3, f4 = st.columns([3, 1])
    score_range = f3.slider("Overall score range", 0.0, 10.0, (0.0, 10.0), 0.1)
    errors_only = f4.checkbox("Errors only")
    view = results[results["prompt_name"].isin(prompts)]
    if search:
        mask = view["question"].str.contains(search, case=False, regex=False) | view["response"].str.contains(search, case=False, regex=False)
        view = view[mask]
    if errors_only:
        view = view[view["error"].fillna("").astype(str) != ""]
    else:
        view = view[view["overall"].isna() | view["overall"].between(*score_range)]
    st.caption(f"{len(view)} of {len(results)} rows")
    shown = ["prompt_name", "question", "response", *metrics, "execution_time"]
    st.dataframe(view[shown], hide_index=True, width="stretch", height=380,
                 column_config={"overall": st.column_config.ProgressColumn("Overall", min_value=0, max_value=10, format="%.2f")})
    if results["error"].fillna("").astype(str).ne("").any():
        with st.expander("⚠️ Failed generations"):
            st.dataframe(results[results["error"].fillna("").astype(str) != ""][["prompt_name", "question", "error"]], hide_index=True, width="stretch")

    st.subheader("Score distribution")
    fig = px.box(results.dropna(subset=["overall"]), x="prompt_name", y="overall", color="prompt_name", points="all",
                 color_discrete_sequence=PLOT_COLORS)
    fig.update_layout(showlegend=False, height=380, xaxis_title=None, yaxis_title="Overall score", yaxis_range=[0, 10.5])
    st.plotly_chart(fig, width="stretch")

    st.subheader("Inspect a response")
    if len(view):
        idx = st.selectbox("Row", list(view.index), format_func=lambda i: f"{results.at[i, 'prompt_name']} | {results.at[i, 'question'][:70]}")
        row = results.loc[idx]
        c1, c2 = st.columns(2)
        c1.markdown(f"**Question**\n\n{row['question']}")
        c1.markdown(f"**Reference answer**\n\n{row['reference_answer'] or '_none_'}")
        c2.markdown(f"**Response** ({row['execution_time']:.2f}s{', simulated' if row['mock'] else ''})\n\n{row['response'] or '_no response_'}")
        if row["error"]:
            st.error(row["error"])
        elif row["score_notes"]:
            notes = json.loads(row["score_notes"])
            st.dataframe(pd.DataFrame({"metric": [METRIC_LABELS.get(m, m) for m in notes],
                                       "score": [row.get(m) for m in notes], "heuristic rationale": list(notes.values())}),
                         hide_index=True, width="stretch")


def page_reports() -> None:
    hero("Download Reports", "Export results as CSV, JSON or a full PDF report with charts and methodology.")
    if not need_results():
        return
    results = st.session_state.results
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ CSV report", results_to_csv_bytes(results), "evaluation_report.csv", "text/csv", width="stretch")
    c2.download_button("⬇️ JSON results", results_to_json_bytes(results), "evaluation_results.json", "application/json", width="stretch")
    with c3:
        if st.button("📄 Generate PDF report", type="primary", width="stretch"):
            with st.spinner("Building PDF..."):
                try:
                    st.session_state.pdf_cache = build_pdf_report(results, model=make_client().config.model)
                except Exception as exc:
                    st.session_state.pdf_cache = None
                    st.error(f"PDF generation failed: {exc}")
        if st.session_state.pdf_cache:
            st.download_button("⬇️ Download PDF", st.session_state.pdf_cache, "evaluation_report.pdf", "application/pdf", width="stretch")
    st.divider()
    if st.button("💾 Save CSV + PDF to the reports/ folder"):
        try:
            paths = save_reports(results)
            st.success("Saved: " + ", ".join(f"`reports/{p.name}`" for p in paths.values()))
        except Exception as exc:
            st.error(f"Could not save reports: {exc}")
    saved = sorted(REPORTS_DIR.glob("evaluation_*.*"), reverse=True)[:10] if REPORTS_DIR.exists() else []
    if saved:
        st.markdown("**Recent saved reports**")
        for p in saved:
            st.caption(f"reports/{p.name}")
    with st.expander("Report preview (CSV head)"):
        st.dataframe(pd.read_csv(pd.io.common.BytesIO(results_to_csv_bytes(results))).head(10), hide_index=True, width="stretch")


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    page = sidebar()
    {PAGES[0]: page_home, PAGES[1]: page_templates, PAGES[2]: page_dataset, PAGES[3]: page_run,
     PAGES[4]: page_compare, PAGES[5]: page_results, PAGES[6]: page_reports}[page]()


main()
