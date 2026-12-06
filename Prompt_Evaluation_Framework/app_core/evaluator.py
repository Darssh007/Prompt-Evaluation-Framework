"""Automatic evaluation engine.

IMPORTANT - what these scores are and are not
---------------------------------------------
Every built-in metric is a *heuristic* computed from text statistics
(term overlap, TF-IDF cosine similarity, length and readability measures).
They are useful for comparing prompts relative to each other, but they:

* do NOT verify facts. "Accuracy" measures similarity to a supplied reference
  answer; a fluent but wrong answer that reuses the reference's wording can
  score well, and a correct answer phrased differently can score poorly.
* are not a replacement for human review or an LLM-as-a-Judge.

When no reference answer exists, Accuracy is *not applicable* (score is None)
and it is excluded from the overall score instead of being guessed.

Extending: subclass :class:`Metric` and register it with
:meth:`Evaluator.add_metric`. :class:`LLMJudgeMetric` is a ready-made
LLM-as-a-Judge metric that plugs in the same way.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.helpers import clamp, content_terms, sentences, words

METRIC_NAMES = ["relevance", "accuracy", "completeness", "clarity", "conciseness"]

DEFAULT_WEIGHTS: Dict[str, float] = {
    "relevance": 0.25,
    "accuracy": 0.30,
    "completeness": 0.20,
    "clarity": 0.15,
    "conciseness": 0.10,
    "llm_judge": 0.25,
}

METRIC_DESCRIPTIONS: Dict[str, str] = {
    "relevance": "Does the response address the question? Question-term coverage and TF-IDF similarity to the question (and to the reference, if provided). Heuristic.",
    "accuracy": "Similarity to the reference answer: key-term recall, TF-IDF cosine similarity and matching of numbers. Requires a reference. This is NOT factual verification.",
    "completeness": "Share of the reference answer's sentences covered by the response plus a length-adequacy check (question-part coverage when there is no reference). Heuristic.",
    "clarity": "Readability: sentence length, Flesch reading ease, structure (lists / paragraphs) and repetition. Heuristic.",
    "conciseness": "Appropriate length (relative to the reference when available) with penalties for filler phrases and repetition. Heuristic.",
    "llm_judge": "Optional LLM-as-a-Judge rating (0-10) from a Groq model using a fixed rubric. Subject to the judge model's own biases and errors.",
}

FILLER_PHRASES = [
    "as an ai", "it is important to note", "it's important to note", "in conclusion",
    "basically", "great question", "certainly!", "sure!", "i hope this helps",
    "needless to say", "at the end of the day", "in today's world", "let me explain",
]
REFUSAL_PHRASES = ["i cannot", "i can't", "i'm unable", "i am unable", "i don't know", "as an ai language model"]
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class MetricResult:
    name: str
    score: Optional[float]  # None => not applicable
    rationale: str
    method: str = "heuristic"

    @property
    def applicable(self) -> bool:
        return self.score is not None


def _scaled(value: float, full_at: float) -> float:
    """Map ``value`` in [0, full_at] linearly onto [0, 1] (saturating)."""
    return max(0.0, min(1.0, value / full_at)) if full_at > 0 else 0.0


def _cosine(a: str, b: str) -> float:
    if not a.strip() or not b.strip():
        return 0.0
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform([a, b])
        return float(cosine_similarity(matrix[0], matrix[1])[0, 0])
    except ValueError:  # empty vocabulary (e.g. only stop words)
        return 0.0


def _repeat_ratio(tokens: List[str]) -> float:
    """Fraction of word trigrams that are repeats (0 = none repeated)."""
    if len(tokens) < 6:
        return 0.0
    grams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    return 1.0 - len(set(grams)) / len(grams)


def _syllables(word: str) -> int:
    word = word.lower()
    groups = re.findall(r"[aeiouy]+", word)
    count = len(groups)
    if word.endswith("e") and count > 1 and not word.endswith("le"):
        count -= 1
    return max(1, count)


def flesch_reading_ease(text: str) -> float:
    toks, sents = words(text), sentences(text)
    if not toks or not sents:
        return 0.0
    syl = sum(_syllables(w) for w in toks)
    return 206.835 - 1.015 * (len(toks) / len(sents)) - 84.6 * (syl / len(toks))


class Metric(ABC):
    """Base class for evaluation metrics (modular + reusable)."""

    name: str = "metric"
    requires_reference: bool = False

    @abstractmethod
    def score(self, question: str, response: str, reference: Optional[str] = None) -> MetricResult:
        ...

    def _result(self, score: Optional[float], rationale: str, method: str = "heuristic") -> MetricResult:
        return MetricResult(self.name, None if score is None else round(clamp(score), 2), rationale, method)


class RelevanceMetric(Metric):
    name = "relevance"

    def score(self, question, response, reference=None):
        if not (response or "").strip():
            return self._result(0.0, "Empty response.")
        q_terms, r_terms = set(content_terms(question)), set(content_terms(response))
        coverage = len(q_terms & r_terms) / len(q_terms) if q_terms else 0.5
        q_sim = _cosine(question, response)
        if reference and reference.strip():
            r_sim = _cosine(reference, response)
            value = 0.5 * _scaled(coverage, 0.6) + 0.3 * _scaled(q_sim, 0.35) + 0.2 * _scaled(r_sim, 0.6)
        else:
            value = 0.6 * _scaled(coverage, 0.7) + 0.4 * _scaled(q_sim, 0.35)
        score = 10 * value
        low = response.lower()
        refused = any(p in low for p in REFUSAL_PHRASES) and len(words(response)) < 40
        if refused:
            score -= 3
        note = f"question-term coverage {coverage:.0%}, TF-IDF similarity to question {q_sim:.2f}"
        if refused:
            note += "; refusal/uncertainty wording penalised"
        return self._result(score, note)


class AccuracyMetric(Metric):
    """Reference similarity - NOT factual verification."""

    name = "accuracy"
    requires_reference = True

    def score(self, question, response, reference=None):
        if not reference or not reference.strip():
            return self._result(None, "Not applicable: no reference answer supplied (accuracy cannot be assessed without one).", "n/a")
        if not (response or "").strip():
            return self._result(0.0, "Empty response.", "reference-heuristic")
        ref_terms, r_terms = set(content_terms(reference)), set(content_terms(response))
        recall = len(ref_terms & r_terms) / len(ref_terms) if ref_terms else 0.0
        cos = _cosine(reference, response)
        ref_nums = set(_NUMBER_RE.findall(reference))
        parts = [(0.5, _scaled(recall, 0.8)), (0.3, _scaled(cos, 0.6))]
        note = f"reference-term recall {recall:.0%}, TF-IDF similarity to reference {cos:.2f}"
        if ref_nums:
            hit = len(ref_nums & set(_NUMBER_RE.findall(response))) / len(ref_nums)
            parts.append((0.2, hit))
            note += f", numbers matched {hit:.0%}"
        else:
            parts[0] = (0.6, parts[0][1])
            parts[1] = (0.4, parts[1][1])
        value = sum(w * v for w, v in parts)
        return self._result(10 * value, note + " (similarity to reference, not fact-checking)", "reference-heuristic")


class CompletenessMetric(Metric):
    name = "completeness"

    def score(self, question, response, reference=None):
        resp_words = words(response)
        if not resp_words:
            return self._result(0.0, "Empty response.")
        r_terms = set(content_terms(response))
        if reference and reference.strip():
            covered, total = 0, 0
            for sent in sentences(reference):
                terms = set(content_terms(sent))
                if not terms:
                    continue
                total += 1
                if len(terms & r_terms) / len(terms) >= 0.5:
                    covered += 1
            sent_cov = covered / total if total else 0.0
            ref_len = max(1, len(words(reference)))
            length_ok = _scaled(len(resp_words) / ref_len, 0.8)
            value = 0.6 * sent_cov + 0.4 * length_ok
            note = f"{covered}/{total} reference sentences covered; length is {len(resp_words) / ref_len:.0%} of reference"
            return self._result(10 * value, note, "reference-heuristic")
        parts = [p.strip() for p in re.split(r"\?|;|\band\b|\bthen\b", question or "") if len(content_terms(p)) > 0]
        if parts:
            hit = sum(1 for p in parts if set(content_terms(p)) & r_terms) / len(parts)
        else:
            hit = 0.5
        length_ok = _scaled(len(resp_words), 40)
        return self._result(10 * (0.5 * hit + 0.5 * length_ok), f"{hit:.0%} of question parts addressed; {len(resp_words)} words (no reference available)")


class ClarityMetric(Metric):
    name = "clarity"

    def score(self, question, response, reference=None):
        toks, sents = words(response), sentences(response)
        if not toks:
            return self._result(0.0, "Empty response.")
        avg_len = len(toks) / max(1, len(sents))
        if 8 <= avg_len <= 25:
            sl = 1.0
        elif avg_len < 8:
            sl = 0.6 + 0.4 * _scaled(avg_len, 8)
        else:
            sl = max(0.0, 1.0 - (avg_len - 25) / 35)
        fre = flesch_reading_ease(response)
        fre_n = _scaled(clamp(fre, 0, 100), 45)
        rep = _repeat_ratio(toks)
        value = 0.4 * sl + 0.35 * fre_n + 0.25 * (1 - min(1.0, rep * 3))
        structured = bool(re.search(r"(^|\n)\s*(\d+[.)]|[-*\u2022])\s+", response)) or "\n\n" in response
        score = 10 * value + (0.8 if structured and len(toks) > 25 else 0.0)
        if len(toks) < 3:
            score = min(score, 4.0)
        return self._result(score, f"avg sentence {avg_len:.1f} words, Flesch ease {fre:.0f}, repetition {rep:.0%}" + (", structured layout" if structured else ""))


class ConcisenessMetric(Metric):
    name = "conciseness"

    def score(self, question, response, reference=None):
        toks = words(response)
        if not toks:
            return self._result(0.0, "Empty response.")
        n = len(toks)
        if reference and reference.strip():
            ratio = n / max(1, len(words(reference)))
            if ratio <= 1.5:
                length_score = 1.0 if ratio >= 0.4 else 0.6 + 0.4 * ratio / 0.4
            else:
                length_score = max(0.0, 1.0 - (ratio - 1.5) / 4.5)
            note = f"{n} words = {ratio:.1f}x reference length"
        else:
            length_score = 1.0 if n <= 80 else max(0.0, 1.0 - (n - 80) / 320)
            note = f"{n} words (no reference; ideal <= 80)"
        low = response.lower()
        fillers = sum(low.count(p) for p in FILLER_PHRASES)
        rep = _repeat_ratio(toks)
        score = 10 * length_score - min(3.0, 0.7 * fillers) - min(3.0, 5 * rep)
        if fillers:
            note += f", {fillers} filler phrase(s)"
        if rep > 0.05:
            note += f", repetition {rep:.0%}"
        return self._result(score, note)


class LLMJudgeMetric(Metric):
    """Optional LLM-as-a-Judge metric (requires a non-mock LLMClient)."""

    name = "llm_judge"
    RUBRIC = (
        "You are a strict grader. Rate the RESPONSE to the QUESTION from 0 to 10 for overall quality "
        "(correctness, relevance, completeness, clarity). Use the REFERENCE as ground truth when given. "
        'Reply with JSON only: {"score": <number 0-10>, "reason": "<one sentence>"}.'
    )

    def __init__(self, client) -> None:
        self.client = client

    def score(self, question, response, reference=None):
        if getattr(self.client, "mock_mode", True):
            return self._result(None, "LLM judge unavailable in Mock Mode.", "n/a")
        prompt = f"QUESTION: {question}\nREFERENCE: {reference or '(none)'}\nRESPONSE: {response}"
        result = self.client.generate(prompt, system_prompt=self.RUBRIC)
        if not result.ok:
            return self._result(None, f"Judge call failed: {result.error}", "n/a")
        match = re.search(r"\{.*\}", result.text, re.S)
        try:
            data = json.loads(match.group(0)) if match else {}
            value = float(data["score"])
        except (ValueError, KeyError, TypeError):
            return self._result(None, "Judge returned an unparseable rating.", "n/a")
        return self._result(value, str(data.get("reason", ""))[:200], "llm-judge")


@dataclass
class EvaluationResult:
    scores: Dict[str, Optional[float]]
    overall: float
    details: Dict[str, str] = field(default_factory=dict)
    methods: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {**self.scores, "overall": self.overall}


class Evaluator:
    """Runs a configurable set of metrics and combines them into an overall score."""

    def __init__(self, metrics: Optional[List[Metric]] = None, weights: Optional[Dict[str, float]] = None):
        self.metrics: List[Metric] = metrics if metrics is not None else [
            RelevanceMetric(), AccuracyMetric(), CompletenessMetric(), ClarityMetric(), ConcisenessMetric(),
        ]
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}

    def add_metric(self, metric: Metric, weight: Optional[float] = None) -> None:
        if any(m.name == metric.name for m in self.metrics):
            raise ValueError(f"Metric '{metric.name}' is already registered.")
        self.metrics.append(metric)
        if weight is not None:
            self.weights[metric.name] = float(weight)

    @property
    def metric_names(self) -> List[str]:
        return [m.name for m in self.metrics]

    def evaluate(self, question: str, response: str, reference: Optional[str] = None) -> EvaluationResult:
        reference = reference if isinstance(reference, str) and reference.strip() else None
        scores: Dict[str, Optional[float]] = {}
        details: Dict[str, str] = {}
        methods: Dict[str, str] = {}
        for metric in self.metrics:
            res = metric.score(question or "", response or "", reference)
            scores[metric.name], details[metric.name], methods[metric.name] = res.score, res.rationale, res.method
        return EvaluationResult(scores, self.overall(scores), details, methods)

    def overall(self, scores: Dict[str, Optional[float]]) -> float:
        """Weighted mean over applicable metrics (weights renormalised)."""
        pairs = [(self.weights.get(n, 1.0), s) for n, s in scores.items() if s is not None and not _isnan(s)]
        total = sum(w for w, _ in pairs)
        if total <= 0:
            return 0.0
        return round(float(np.dot([w for w, _ in pairs], [s for _, s in pairs]) / total), 2)


def _isnan(value) -> bool:
    return isinstance(value, float) and value != value
