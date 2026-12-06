import io
import json

import pandas as pd
import pytest

from app_core.comparison import RunConfig, run_evaluation, summarize
from app_core.dataset import load_dataset, load_sample_dataset
from app_core.reporting import build_pdf_report, results_to_csv_bytes, results_to_json_bytes, save_reports
from app_core.templates import DEFAULT_TEMPLATES


def test_csv_report_has_required_columns(sample_results):
    df = pd.read_csv(io.BytesIO(results_to_csv_bytes(sample_results)))
    for col in ["Prompt Name", "Original Question", "Generated Response", "Relevance (0-10)", "Accuracy (0-10)",
                "Completeness (0-10)", "Clarity (0-10)", "Conciseness (0-10)", "Overall Score (0-10)", "Execution Time (s)"]:
        assert col in df.columns, col
    assert len(df) == len(sample_results)


def test_json_report_roundtrip(sample_results):
    data = json.loads(results_to_json_bytes(sample_results))
    assert len(data) == len(sample_results) and "overall" in data[0]


def test_pdf_report_is_valid_and_contains_sections(sample_results):
    pdf = build_pdf_report(sample_results, title="Unit Test Report")
    assert pdf.startswith(b"%PDF") and len(pdf) > 5000
    from pypdf import PdfReader  # optional dev dependency

    text = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    for fragment in ["Unit Test Report", "Evaluation Summary", "Best-performing prompt", "Ranking",
                     "Individual Metric Scores", "Charts", "Evaluation Methodology", "do not verify factual correctness"]:
        assert fragment in text, fragment


def test_pdf_handles_special_characters_and_missing_reference(mock_client):
    ds = load_dataset('question\n"What is <b>bold</b> & \u00e9?"'.encode("utf-8"), "q.csv")
    res = run_evaluation(DEFAULT_TEMPLATES[:2], ds, mock_client)
    assert build_pdf_report(res).startswith(b"%PDF")


def test_single_prompt_pdf(mock_client):
    res = run_evaluation(DEFAULT_TEMPLATES[:1], load_sample_dataset(), mock_client, config=RunConfig(row_limit=2))
    assert build_pdf_report(res, summary=summarize(res)).startswith(b"%PDF")


def test_empty_results_rejected():
    with pytest.raises(ValueError):
        results_to_csv_bytes(pd.DataFrame())
    with pytest.raises(ValueError):
        build_pdf_report(pd.DataFrame())


def test_save_reports_writes_files(sample_results, tmp_path):
    paths = save_reports(sample_results, tmp_path)
    assert paths["csv"].exists() and paths["pdf"].exists()
    assert paths["pdf"].read_bytes().startswith(b"%PDF")
