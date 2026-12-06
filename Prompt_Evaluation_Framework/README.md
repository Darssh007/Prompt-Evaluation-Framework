# 🧪 Prompt Evaluation Framework

A Streamlit application that **compares prompt templates**, generates responses with an LLM (Groq API or a built-in
offline Mock Mode), **scores every response automatically** on five metrics, **ranks the prompts**, and exports
**CSV / JSON / PDF reports**.

---

## 1. Introduction

Choosing between prompt wordings is usually done by eye. This framework turns it into a repeatable experiment:
run several prompt templates over the *same* question set, score the answers with the same rules, and see which prompt
wins overall and on each metric.

## 2. Problem statement

Prompt quality is hard to compare objectively: results vary by question, "better" is multi-dimensional (accurate? brief?
clear?), and manual review does not scale. Teams need a lightweight, transparent way to benchmark prompts before shipping.

## 3. Objectives

- Manage reusable prompt templates with dynamic variables and validation.
- Generate responses for many prompts × questions using Groq, with robust error / rate-limit handling.
- Score each response from 0–10 on relevance, accuracy, completeness, clarity and conciseness.
- Rank prompts and visualise the comparison.
- Produce downloadable CSV and PDF reports.
- Work fully offline (Mock Mode) so the pipeline can be demonstrated without an API key.

## 4. Features

| Area | What you get |
|------|--------------|
| Templates | Create / edit / delete / duplicate, `{{variables}}` with defaults, validation, live preview, side-by-side template diff, JSON import/export, persisted in `data/templates.json` |
| LLM | Groq via secure env-var key, configurable model / temperature / max tokens, retries with back-off, `Retry-After` support, per-response timing, **Mock Mode** |
| Evaluation | 5 heuristic metrics (0–10), weighted overall score, reference-based scoring, modular metric classes, optional **LLM-as-a-Judge** metric |
| Datasets | CSV + JSON upload, column aliases, validation, duplicate/blank removal, preview, built-in 15-question sample |
| Comparison | Ranking, best prompt, averages, metric-wise charts, radar chart, heat-map, speed-vs-quality, head-to-head wins |
| Reports | CSV, JSON and multi-page PDF (summary, ranking, metric tables, charts, per-question scores, methodology, limitations) |
| Dashboard | 7 sections, score cards, interactive Plotly charts, responsive layout |

## 5. Technology stack

Python 3.11+ · Streamlit · Groq API (OpenAI-compatible REST, called with the standard library) · Pandas · NumPy ·
Plotly · scikit-learn (TF-IDF cosine similarity) · ReportLab (PDF + native charts) · python-dotenv · Pytest

## 6. Architecture

```
┌────────────┐   ┌──────────────┐   ┌─────────────┐
│ templates  │──▶│  comparison  │──▶│  reporting  │──▶ CSV / JSON / PDF
└────────────┘   │ (run + rank) │   └─────────────┘
┌────────────┐   │              │   ┌─────────────┐
│  dataset   │──▶│              │◀──│  evaluator  │  5 metrics + optional LLM judge
└────────────┘   └──────┬───────┘   └─────────────┘
                        ▼
                 ┌─────────────┐
                 │     llm     │  Groq client  |  Mock engine
                 └─────────────┘
                 app.py (Streamlit) calls only the app_core modules
```

All logic lives in `app_core/` and has no Streamlit dependency, so it is unit-tested directly.

## 7. Folder structure

```
Prompt_Evaluation_Framework/
├── app.py                  # Streamlit dashboard (7 sections)
├── requirements.txt
├── .env.example            # copy to .env and add GROQ_API_KEY
├── .gitignore
├── pytest.ini
├── README.md
├── app_core/
│   ├── templates.py        # PromptTemplate, TemplateManager, validation, diff
│   ├── llm.py              # Groq client, retries, MockEngine
│   ├── evaluator.py        # Metric classes, Evaluator, LLMJudgeMetric
│   ├── dataset.py          # CSV/JSON loading + validation
│   ├── comparison.py       # run_evaluation, summarize, ranking, pairwise
│   └── reporting.py        # CSV / JSON / PDF generation
├── utils/helpers.py        # tokenising, paths, small utilities
├── data/
│   └── sample_dataset.csv  # 15 questions with reference answers
├── reports/                # auto-saved / exported reports
└── tests/                  # 74 pytest tests
```

## 8. Installation (Windows PowerShell)

```powershell
# 1. Go to the project folder
cd path\to\Prompt_Evaluation_Framework

# 2. Create and activate a virtual environment (Python 3.11 or newer)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
#    If activation is blocked:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

## 9. Groq API configuration

1. Create a key at <https://console.groq.com/keys>.
2. Copy the example file and edit it:

```powershell
Copy-Item .env.example .env
notepad .env
```

```
GROQ_API_KEY=gsk_your_real_key
GROQ_MODEL=openai/gpt-oss-120b
```

Or set it for the current PowerShell session only: `$env:GROQ_API_KEY = "gsk_your_real_key"`

- The key is read **only** from the environment (or `.env`, which is git-ignored). It is never hard-coded, logged or written to reports.
- **Models change.** Groq retires models regularly (for example `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` were
  scheduled for shutdown in August 2026). The default is `openai/gpt-oss-120b`; use the sidebar's
  *Refresh model list from Groq* button or *Custom...* to pick another id from <https://console.groq.com/docs/models>.
- No key? The app automatically runs in **Mock Mode**.

## 10. Running the application

```powershell
streamlit run app.py
```

Open <http://localhost:8501>. Run the tests with `python -m pytest`.

## 11. How to use each module

1. **🏠 Home Dashboard** – status cards, quick start, latest ranking, scoring overview.
2. **📝 Prompt Templates** – pick a template or *New template*. Use `{{question}}` (required) and any custom `{{variable}}`
   (give each a default as `name=value`). Live validation and preview update as you type. Save / duplicate / delete,
   compare two templates (rendered output + diff), import/export JSON. `{{reference}}` is rejected on purpose so the answer key cannot leak into prompts.
3. **📂 Dataset Upload** – upload CSV or JSON, or load the sample. Columns: `question` and optional `reference_answer`
   (aliases such as `prompt`, `answer`, `expected` work). JSON may be a list of objects, a list of strings or `{"data": [...]}`. Warnings show cleaned rows and missing references.
4. **▶️ Run Evaluation** – choose templates and number of questions, optionally add per-run variable overrides and the
   LLM judge, then run. A CSV is auto-saved to `reports/`.
5. **⚖️ Compare Prompts** – ranking table, best prompt, overall / metric-wise / radar / speed-vs-quality charts and head-to-head wins between any two prompts.
6. **📊 Evaluation Results** – filter every row, inspect a response with the reference and a per-metric rationale, view score distributions and failed generations.
7. **⬇️ Download Reports** – CSV, JSON, PDF; or save CSV + PDF into `reports/`.

## 12. Sample evaluation workflow

1. `streamlit run app.py` → sidebar shows **MOCK MODE** (no key set).
2. *Dataset Upload* → **Load sample dataset**.
3. *Run Evaluation* → keep the 5 default templates, 15 questions → **Run evaluation**.
4. *Compare Prompts* → see which prompt ranks first and which wins each metric.
5. *Download Reports* → **Generate PDF report**.
6. Add your key to `.env`, restart, rerun to evaluate a real model.

## 13. Evaluation metrics explained

All scores are 0–10. The overall score is the weighted mean of the *applicable* metrics
(relevance 25 %, accuracy 30 %, completeness 20 %, clarity 15 %, conciseness 10 %; LLM judge 25 % if enabled).

| Metric | How it is computed |
|--------|--------------------|
| Relevance | Coverage of the question's key terms + TF-IDF cosine similarity to the question (and reference) |
| Accuracy | **Similarity to the reference answer**: key-term recall, TF-IDF cosine, matching numbers. Needs a reference; otherwise *not applicable* and excluded from the overall score |
| Completeness | Share of reference sentences covered + length adequacy (question-part coverage without a reference) |
| Clarity | Sentence length, Flesch reading ease, lists/paragraph structure, repetition |
| Conciseness | Length vs. the reference (or a word budget) minus penalties for filler phrases and repetition |
| LLM Judge (optional) | A Groq model rates the answer 0–10 against a fixed rubric; unavailable in Mock Mode |

### ⚠️ Heuristic scoring is not fact-checking

These metrics are text statistics. **They do not verify facts.** "Accuracy" only measures how closely a response resembles
the reference answer: a wrong answer that reuses the reference's wording can score well, and a correct answer phrased
differently can score poorly. Use the scores to compare prompts *relative to each other*, and add human review or the LLM
judge for important decisions. The same disclaimer is printed in the PDF methodology section.

### Extending with your own metric (e.g. another judge)

```python
from app_core.evaluator import Metric, MetricResult, Evaluator

class MyMetric(Metric):
    name = "my_metric"
    def score(self, question, response, reference=None):
        return MetricResult(self.name, 7.5, "why", method="custom")

evaluator = Evaluator()
evaluator.add_metric(MyMetric(), weight=0.2)
```

## 14. Mock Mode

With no `GROQ_API_KEY` (or the sidebar mode set to *Mock Mode*) a deterministic offline engine produces answers that
imitate different prompt styles (concise, step-by-step, structured, ...) and a simulated response time. **Mock answers are
not produced by a language model** – they exist to exercise the whole pipeline, and reports are labelled accordingly.

## 15. Limitations and future improvements

- Heuristic metrics cannot detect factual errors, contradictions or hallucinations (see above).
- Mock Mode is a simulation; its scores say nothing about real model quality.
- Evaluation runs sequentially (simple and rate-limit friendly); concurrency would speed up large runs.
- English-oriented tokenisation and readability formulas.
- Groq model availability changes; the default model may need updating.
- Ideas: embedding-based similarity, per-metric weight sliders in the UI, multi-judge ensembles, prompt-variable grids,
  run history, statistical significance tests between prompts, response caching.

## 16. Testing

```powershell
python -m pytest
```

74 tests cover template rendering / variables / validation / persistence, dataset parsing and error handling, every
metric and the overall score, the Groq client (success, retries, rate limits, auth errors – with mocked HTTP), Mock Mode,
comparison and ranking, and CSV / JSON / PDF generation.
