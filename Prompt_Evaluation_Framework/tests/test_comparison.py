import numpy as np
import pytest

from app_core.comparison import (
    EvaluationAborted, RunConfig, best_prompt, metric_matrix, metric_winners, pairwise_comparison, run_evaluation, summarize,
)
from app_core.dataset import load_dataset, load_sample_dataset
from app_core.evaluator import Evaluator
from app_core.llm import LLMClient, LLMConfig
from app_core.templates import DEFAULT_TEMPLATES, PromptTemplate


def test_full_run_shape(sample_results):
    assert len(sample_results) == len(DEFAULT_TEMPLATES) * len(load_sample_dataset())
    assert sample_results["mock"].all()
    assert sample_results["overall"].between(0, 10).all()
    assert (sample_results["execution_time"] > 0).all()


def test_summary_ranking_and_best(sample_results):
    s = summarize(sample_results)
    assert list(s["rank"]) == list(range(1, len(s) + 1))
    assert s["overall"].is_monotonic_decreasing
    assert best_prompt(s) == s.iloc[0]["prompt_name"]
    assert set(metric_matrix(s).columns) >= {"relevance", "accuracy", "completeness", "clarity", "conciseness"}
    assert set(metric_winners(s)) >= {"relevance", "accuracy"}
    assert (s["success_rate"] == 1).all()


def test_concise_prompt_has_lower_completeness_in_mock(sample_results):
    s = summarize(sample_results).set_index("prompt_name")
    assert s.loc["Concise Answer", "completeness"] < s.loc["Step-by-Step Explainer", "completeness"]


def test_pairwise(sample_results):
    pw = pairwise_comparison(sample_results, "Concise Answer", "Step-by-Step Explainer")
    assert pw["winner"] == "Step-by-Step Explainer" and pw["questions_compared"] == 15
    with pytest.raises(ValueError):
        pairwise_comparison(sample_results, "Basic Direct", "Basic Direct")


def test_row_limit_variables_and_progress(mock_client):
    calls = []
    tpl = PromptTemplate("Persona", "{{question}}", system_prompt="You are {{role}}.", defaults={"role": "x"})
    res = run_evaluation([tpl], load_sample_dataset(), mock_client, config=RunConfig(row_limit=3, variables={"role": "y"}),
                         progress=lambda d, t, label: calls.append((d, t)))
    assert len(res) == 3 and calls[-1] == (3, 3)


def test_input_validation(mock_client):
    ds = load_sample_dataset()
    with pytest.raises(ValueError):
        run_evaluation([], ds, mock_client)
    t = DEFAULT_TEMPLATES[0]
    with pytest.raises(ValueError):
        run_evaluation([t, t], ds, mock_client)
    from app_core.templates import TemplateError
    with pytest.raises(TemplateError):
        run_evaluation([PromptTemplate("bad", "no variable")], ds, mock_client)


def test_dataset_without_references_still_runs(mock_client):
    ds = load_dataset(b'["What is machine learning?", "What is an API?"]', "q.json")
    res = run_evaluation(DEFAULT_TEMPLATES[:2], ds, mock_client)
    assert res["accuracy"].isna().all() and res["overall"].notna().all()
    s = summarize(res)
    assert s["accuracy"].isna().all()


def test_failed_generations_are_recorded_not_scored(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = LLMClient(LLMConfig(mock_mode=False))
    with pytest.raises(EvaluationAborted):
        run_evaluation(DEFAULT_TEMPLATES[:1], load_sample_dataset(), client)


def test_transient_errors_are_kept_in_results(mock_client, monkeypatch):
    from app_core.llm import LLMResponse
    orig = mock_client.generate
    n = {"i": 0}

    def flaky(prompt, system_prompt=""):
        n["i"] += 1
        return LLMResponse("", 0.1, "m", False, error="HTTP 500: boom") if n["i"] == 2 else orig(prompt, system_prompt)

    monkeypatch.setattr(mock_client, "generate", flaky)
    res = run_evaluation(DEFAULT_TEMPLATES[:1], load_sample_dataset(), mock_client, config=RunConfig(row_limit=3))
    assert res["error"].ne("").sum() == 1 and np.isnan(res.loc[1, "overall"])
    s = summarize(res)
    assert s.iloc[0]["success_rate"] == pytest.approx(2 / 3, abs=0.01)
