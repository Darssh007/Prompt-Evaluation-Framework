import pytest

from app_core.evaluator import (
    AccuracyMetric, ClarityMetric, CompletenessMetric, ConcisenessMetric, EvaluationResult, Evaluator,
    LLMJudgeMetric, Metric, MetricResult, RelevanceMetric, flesch_reading_ease,
)

Q = "What is photosynthesis?"
REF = ("Photosynthesis is the process by which plants, algae and some bacteria convert light energy into chemical energy. "
       "They use sunlight, water and carbon dioxide to produce glucose and release oxygen.")


def test_scores_are_within_0_10_for_all_metrics():
    res = Evaluator().evaluate(Q, REF, REF)
    for name, score in res.scores.items():
        assert 0 <= score <= 10, name
    assert 0 <= res.overall <= 10


def test_good_answer_beats_bad_answer():
    ev = Evaluator()
    good = ev.evaluate(Q, REF, REF).overall
    bad = ev.evaluate(Q, "I like pizza and football.", REF).overall
    assert good > bad + 3


def test_accuracy_is_reference_similarity_and_not_applicable_without_reference():
    metric = AccuracyMetric()
    assert metric.score(Q, REF, None).score is None
    assert metric.score(Q, REF, None).method == "n/a"
    assert metric.score(Q, REF, REF).method == "reference-heuristic"
    assert "not fact" in metric.score(Q, REF, REF).rationale.lower()


def test_accuracy_matches_numbers():
    ref = "Water boils at 100 degrees Celsius at sea level."
    right = AccuracyMetric().score("Boiling point?", "Water boils at 100 degrees Celsius at sea level.", ref).score
    wrong = AccuracyMetric().score("Boiling point?", "Water boils at 50 degrees Celsius at sea level.", ref).score
    assert right > wrong


def test_overall_excludes_inapplicable_metrics():
    ev = Evaluator()
    res = ev.evaluate(Q, "Plants convert light into chemical energy using water and carbon dioxide.", None)
    assert res.scores["accuracy"] is None
    present = [s for s in res.scores.values() if s is not None]
    assert min(present) <= res.overall <= max(present)


def test_empty_response_scores_zero():
    res = Evaluator().evaluate(Q, "", REF)
    assert res.overall == 0
    assert all(v == 0 for v in res.scores.values())


def test_completeness_rewards_covering_the_reference():
    full = CompletenessMetric().score(Q, REF, REF).score
    partial = CompletenessMetric().score(Q, "Photosynthesis is the process plants use.", REF).score
    assert full > partial


def test_conciseness_penalises_rambling_and_filler():
    concise = ConcisenessMetric().score(Q, REF, REF).score
    rambling = ConcisenessMetric().score(Q, "Great question! Basically, " + REF * 6, REF).score
    assert concise > rambling


def test_clarity_penalises_repetition():
    clear = ClarityMetric().score(Q, REF).score
    repeated = ClarityMetric().score(Q, "plants make food from light and water " * 12).score
    assert clear > repeated


def test_relevance_prefers_on_topic():
    on = RelevanceMetric().score(Q, "Photosynthesis lets plants turn sunlight into energy.").score
    off = RelevanceMetric().score(Q, "The stock market closed higher on Tuesday.").score
    assert on > off


def test_flesch_reading_ease_sane():
    assert flesch_reading_ease("The cat sat on the mat. The dog ran.") > flesch_reading_ease(
        "Epistemological considerations notwithstanding, institutional heterogeneity necessitates methodological pluralism.")
    assert flesch_reading_ease("") == 0.0


def test_custom_metric_can_be_added_and_weighted():
    class AlwaysTen(Metric):
        name = "always_ten"

        def score(self, question, response, reference=None):
            return MetricResult(self.name, 10.0, "constant")

    ev = Evaluator(metrics=[AlwaysTen()], weights={"always_ten": 1.0})
    assert ev.evaluate(Q, "x", None).overall == 10.0
    ev2 = Evaluator()
    ev2.add_metric(AlwaysTen(), weight=0.5)
    assert "always_ten" in ev2.evaluate(Q, REF, REF).scores
    with pytest.raises(ValueError):
        ev2.add_metric(AlwaysTen())


def test_llm_judge_unavailable_in_mock_mode(mock_client):
    result = LLMJudgeMetric(mock_client).score(Q, REF, REF)
    assert result.score is None


def test_llm_judge_parses_json_rating():
    class FakeResp:
        ok, error, text = True, "", 'Sure: {"score": 8.5, "reason": "Good"}'

    class FakeClient:
        mock_mode = False

        def generate(self, prompt, system_prompt=""):
            return FakeResp()

    res = LLMJudgeMetric(FakeClient()).score(Q, REF, REF)
    assert res.score == 8.5 and res.method == "llm-judge"
    ev = Evaluator()
    ev.add_metric(LLMJudgeMetric(FakeClient()))
    assert ev.evaluate(Q, REF, REF).scores["llm_judge"] == 8.5


def test_result_as_dict():
    assert isinstance(Evaluator().evaluate(Q, REF, REF), EvaluationResult)
    assert "overall" in Evaluator().evaluate(Q, REF, REF).as_dict()
