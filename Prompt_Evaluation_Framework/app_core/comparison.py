"""Runs prompt templates over a dataset, scores responses and ranks prompts."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from app_core.dataset import LoadedDataset
from app_core.evaluator import METRIC_NAMES, Evaluator
from app_core.llm import LLMClient
from app_core.templates import PromptTemplate, TemplateError

RESULT_COLUMNS = [
    "prompt_name", "question_id", "question", "reference_answer", "response",
    "relevance", "accuracy", "completeness", "clarity", "conciseness",
    "overall", "execution_time", "model", "mock", "error", "score_notes",
]
ProgressCallback = Callable[[int, int, str], None]


class EvaluationAborted(RuntimeError):
    """Raised when a run cannot continue (e.g. invalid API key)."""


@dataclass
class RunConfig:
    row_limit: Optional[int] = None
    variables: Dict[str, str] = field(default_factory=dict)


def run_evaluation(
    templates: Sequence[PromptTemplate],
    dataset: LoadedDataset,
    client: LLMClient,
    evaluator: Optional[Evaluator] = None,
    config: Optional[RunConfig] = None,
    progress: Optional[ProgressCallback] = None,
) -> pd.DataFrame:
    """Evaluate every template on the same dataset rows; returns one row per (prompt, question)."""
    if not templates:
        raise ValueError("Select at least one prompt template.")
    if len(dataset) == 0:
        raise ValueError("The dataset has no rows.")
    names = [t.name for t in templates]
    if len(set(names)) != len(names):
        raise ValueError("Template names must be unique.")
    for tpl in templates:
        errors = tpl.validate()
        if errors:
            raise TemplateError(f"Template '{tpl.name}' is invalid: {' '.join(errors)}")

    evaluator = evaluator or Evaluator()
    config = config or RunConfig()
    rows_df = dataset.data if not config.row_limit else dataset.data.head(config.row_limit)
    total = len(templates) * len(rows_df)
    done = 0
    records: List[dict] = []

    for tpl in templates:
        for row in rows_df.itertuples(index=False):
            question, reference = row.question, row.reference_answer
            base = {
                "prompt_name": tpl.name, "question_id": row.id, "question": question,
                "reference_answer": reference, "model": client.config.model,
                "mock": client.mock_mode,
            }
            try:
                prompt = tpl.render(question, **config.variables)
                system = tpl.render_system(question, **config.variables)
            except TemplateError as exc:
                records.append({**base, **_empty_scores(), "response": "", "execution_time": 0.0, "error": str(exc), "score_notes": ""})
                done += 1
                continue
            resp = client.generate(prompt, system_prompt=system)
            if resp.auth_error:
                raise EvaluationAborted(resp.error)
            if resp.ok:
                result = evaluator.evaluate(question, resp.text, reference)
                scores = {**_empty_scores(), **result.scores, "overall": result.overall}
                notes = json.dumps(result.details, ensure_ascii=False)
            else:
                scores, notes = _empty_scores(), ""
            records.append({**base, **scores, "response": resp.text, "execution_time": round(resp.elapsed, 3),
                            "error": resp.error, "score_notes": notes})
            done += 1
            if progress:
                progress(done, total, f"{tpl.name}: question {row.id}")

    extra = [m for m in evaluator.metric_names if m not in METRIC_NAMES]
    df = pd.DataFrame(records)
    cols = RESULT_COLUMNS[:10] + extra + RESULT_COLUMNS[10:]
    for col in extra:
        if col not in df.columns:
            df[col] = np.nan
    for col in cols:
        if col not in df.columns:
            df[col] = np.nan
    df = df[cols]
    for col in METRIC_NAMES + extra + ["overall", "execution_time"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")  # None -> NaN keeps columns numeric
    return df


def _empty_scores() -> Dict[str, float]:
    return {**{m: np.nan for m in METRIC_NAMES}, "overall": np.nan}


def metric_columns(results: pd.DataFrame) -> List[str]:
    fixed = {"prompt_name", "question_id", "question", "reference_answer", "response", "overall",
             "execution_time", "model", "mock", "error", "score_notes"}
    return [c for c in results.columns if c not in fixed and pd.api.types.is_numeric_dtype(results[c])]


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Per-prompt averages + rank. Ranks by mean overall; ties broken by faster time."""
    if results.empty:
        raise ValueError("No results to summarise.")
    metrics = metric_columns(results)
    ok = results["error"].fillna("").astype(str).eq("")
    grouped = results.groupby("prompt_name", sort=False)
    summary = grouped[metrics + ["overall", "execution_time"]].mean(numeric_only=True)
    summary["overall_std"] = grouped["overall"].std(ddof=0)
    summary["runs"] = grouped.size()
    summary["successful"] = results[ok].groupby("prompt_name", sort=False).size().reindex(summary.index).fillna(0).astype(int)
    summary["success_rate"] = summary["successful"] / summary["runs"]
    summary = summary.rename(columns={"execution_time": "avg_time"})
    summary = summary.sort_values(["overall", "avg_time"], ascending=[False, True], na_position="last")
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    return summary.round(3).reset_index()


def best_prompt(summary: pd.DataFrame) -> str:
    return str(summary.sort_values("rank").iloc[0]["prompt_name"])


def metric_winners(summary: pd.DataFrame) -> Dict[str, str]:
    """Which prompt leads each metric (ignores metrics with no data)."""
    winners = {}
    for metric in [c for c in summary.columns if c in METRIC_NAMES or c == "llm_judge"]:
        col = summary[metric].dropna()
        if not col.empty:
            winners[metric] = str(summary.loc[col.idxmax(), "prompt_name"])
    return winners


def metric_matrix(summary: pd.DataFrame) -> pd.DataFrame:
    """Prompts x metrics table of average scores."""
    cols = [c for c in summary.columns if c in METRIC_NAMES or c == "llm_judge"]
    return summary.set_index("prompt_name")[cols]


def pairwise_comparison(results: pd.DataFrame, prompt_a: str, prompt_b: str) -> dict:
    """Head-to-head on shared questions: wins/ties and mean score difference."""
    if prompt_a == prompt_b:
        raise ValueError("Choose two different prompts.")
    a = results[results["prompt_name"] == prompt_a].set_index("question_id")["overall"]
    b = results[results["prompt_name"] == prompt_b].set_index("question_id")["overall"]
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    if joined.empty:
        raise ValueError("The two prompts have no scored questions in common.")
    diff = joined["a"] - joined["b"]
    return {
        "questions_compared": int(len(joined)),
        f"{prompt_a}_wins": int((diff > 0.05).sum()),
        f"{prompt_b}_wins": int((diff < -0.05).sum()),
        "ties": int((diff.abs() <= 0.05).sum()),
        "mean_difference": round(float(diff.mean()), 3),
        "winner": prompt_a if diff.mean() > 0.05 else prompt_b if diff.mean() < -0.05 else "tie",
    }
