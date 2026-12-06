"""CSV / JSON / PDF report generation (ReportLab for PDF; charts drawn natively)."""
from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app_core.comparison import best_prompt, metric_matrix, metric_winners, summarize
from app_core.evaluator import METRIC_DESCRIPTIONS
from utils.helpers import REPORTS_DIR, ensure_dir, timestamp, xml_escape

CSV_COLUMNS = [
    ("prompt_name", "Prompt Name"), ("question", "Original Question"), ("response", "Generated Response"),
]
PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#06B6D4", "#8B5CF6", "#EC4899", "#64748B"]


# ---------------------------------------------------------------------------
# CSV / JSON
# ---------------------------------------------------------------------------
def results_to_csv_bytes(results: pd.DataFrame) -> bytes:
    """CSV with: prompt, question, response, every metric, overall, execution time."""
    if results.empty:
        raise ValueError("There are no results to export.")
    from app_core.comparison import metric_columns

    metrics = metric_columns(results)
    out = pd.DataFrame({
        "Prompt Name": results["prompt_name"],
        "Original Question": results["question"],
        "Generated Response": results["response"],
    })
    for m in metrics:
        out[m.replace("_", " ").title() + " (0-10)"] = results[m]
    out["Overall Score (0-10)"] = results["overall"]
    out["Execution Time (s)"] = results["execution_time"]
    out["Error"] = results["error"].fillna("")
    out["Mock Mode"] = results["mock"]
    return out.to_csv(index=False).encode("utf-8-sig")


def results_to_json_bytes(results: pd.DataFrame) -> bytes:
    return json.dumps(json.loads(results.to_json(orient="records")), indent=2, ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def _styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("T", parent=base["Title"], fontSize=24, textColor=colors.HexColor("#1E1B4B"), spaceAfter=6),
        "sub": ParagraphStyle("S", parent=base["Normal"], fontSize=10, textColor=colors.HexColor("#64748B"), alignment=TA_CENTER, spaceAfter=14),
        "h1": ParagraphStyle("H1", parent=base["Heading1"], fontSize=15, textColor=colors.HexColor("#4F46E5"), spaceBefore=14, spaceAfter=6),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontSize=11.5, textColor=colors.HexColor("#1E293B"), spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("B", parent=base["BodyText"], fontSize=9.5, leading=13),
        "small": ParagraphStyle("Sm", parent=base["BodyText"], fontSize=8, leading=10, textColor=colors.HexColor("#475569")),
        "cell": ParagraphStyle("C", parent=base["BodyText"], fontSize=8, leading=10),
        "callout": ParagraphStyle("Co", parent=base["BodyText"], fontSize=11, leading=15, backColor=colors.HexColor("#EEF2FF"),
                                  borderPadding=8, textColor=colors.HexColor("#1E1B4B")),
        "warn": ParagraphStyle("W", parent=base["BodyText"], fontSize=9, leading=12, backColor=colors.HexColor("#FEF3C7"), borderPadding=6),
    }


def _table(data: List[List], col_widths=None, header_color="#4F46E5", font_size=8) -> Table:
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def _fmt(value, digits: int = 2) -> str:
    return "n/a" if value is None or (isinstance(value, float) and value != value) else f"{value:.{digits}f}"


def _hbar(title: str, labels: List[str], values: List[float], max_value: float, width=480, color="#4F46E5") -> Drawing:
    height = 40 + 26 * len(labels)
    d = Drawing(width, height)
    d.add(String(0, height - 12, title, fontSize=10, fontName="Helvetica-Bold"))
    chart = HorizontalBarChart()
    chart.x, chart.y, chart.width, chart.height = 130, 10, width - 170, height - 40
    chart.data = [list(reversed([0.0 if v != v else v for v in values]))]
    chart.categoryAxis.categoryNames = list(reversed([l if len(l) <= 24 else l[:22] + ".." for l in labels]))
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.valueMin, chart.valueAxis.valueMax = 0, max_value
    chart.valueAxis.labels.fontSize = 8
    chart.bars[0].fillColor = colors.HexColor(color)
    chart.barLabelFormat = "%.2f"
    chart.barLabels.fontSize = 7
    chart.barLabels.nudge = 14
    d.add(chart)
    return d


def _grouped_metric_chart(matrix: pd.DataFrame, width=500, height=250) -> Drawing:
    d = Drawing(width, height)
    d.add(String(0, height - 12, "Metric-wise comparison (average score, 0-10)", fontSize=10, fontName="Helvetica-Bold"))
    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 30, 55, width - 60, height - 100
    chart.data = [[0.0 if v != v else float(v) for v in matrix.loc[p]] for p in matrix.index]
    chart.categoryAxis.categoryNames = [c.replace("_", " ").title() for c in matrix.columns]
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.valueMin, chart.valueAxis.valueMax, chart.valueAxis.valueStep = 0, 10, 2
    chart.valueAxis.labels.fontSize = 8
    chart.groupSpacing = 8
    for i in range(len(matrix.index)):
        chart.bars[i].fillColor = colors.HexColor(PALETTE[i % len(PALETTE)])
    d.add(chart)
    legend = Legend()
    legend.x, legend.y, legend.fontSize = 30, 32, 7
    legend.alignment, legend.columnMaximum = "right", 2
    legend.colorNamePairs = [(colors.HexColor(PALETTE[i % len(PALETTE)]), p[:26]) for i, p in enumerate(matrix.index)]
    d.add(legend)
    return d


def build_pdf_report(
    results: pd.DataFrame,
    title: str = "Prompt Evaluation Report",
    model: Optional[str] = None,
    summary: Optional[pd.DataFrame] = None,
) -> bytes:
    """Create the full PDF report and return it as bytes."""
    if results.empty:
        raise ValueError("There are no results to include in a report.")
    summary = summary if summary is not None else summarize(results)
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.6 * cm, title=title, author="Prompt Evaluation Framework")
    story: List = []
    is_mock = bool(results["mock"].fillna(False).astype(bool).any())
    model_name = model or str(results["model"].iloc[0])
    best = best_prompt(summary)
    best_row = summary[summary["prompt_name"] == best].iloc[0]
    n_questions = results["question_id"].nunique()

    story += [Paragraph(xml_escape(title), st["title"]),
              Paragraph(f"Prompt Evaluation Framework &nbsp;|&nbsp; Generated {datetime.now():%Y-%m-%d %H:%M}", st["sub"])]
    if is_mock:
        story += [Paragraph("<b>Mock Mode:</b> responses in this report were SIMULATED by the built-in mock engine, not produced by a "
                            "language model. Use it to verify the pipeline, not to judge real prompt quality.", st["warn"]), Spacer(1, 8)]

    # 1. Summary
    errors = int(results["error"].fillna("").astype(str).ne("").sum())
    story.append(Paragraph("1. Evaluation Summary", st["h1"]))
    info = [["Prompts compared", str(summary["prompt_name"].nunique())], ["Questions evaluated", str(n_questions)],
            ["Total responses", str(len(results))], ["Failed generations", str(errors)],
            ["Model", xml_escape("mock (simulated)" if is_mock else model_name)],
            ["Average overall score", _fmt(float(results["overall"].mean()))],
            ["Average response time", f"{_fmt(float(results['execution_time'].mean()), 3)} s"]]
    t = Table(info, colWidths=[6 * cm, 10 * cm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                           ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9"))]))
    story += [t, Spacer(1, 8)]
    story.append(Paragraph(f"<b>Best-performing prompt: {xml_escape(best)}</b> with an average overall score of "
                           f"{_fmt(best_row['overall'])}/10 and an average response time of {_fmt(best_row['avg_time'], 3)} s.", st["callout"]))

    # 2. Ranking + comparison
    story.append(Paragraph("2. Prompt Comparison and Ranking", st["h1"]))
    rows = [["Rank", "Prompt", "Overall", "Std dev", "Avg time (s)", "Success"]]
    for r in summary.itertuples():
        rows.append([str(r.rank), Paragraph(xml_escape(r.prompt_name), st["cell"]), _fmt(r.overall), _fmt(r.overall_std),
                     _fmt(r.avg_time, 3), f"{r.success_rate:.0%}"])
    story.append(_table(rows, [1.4 * cm, 6.6 * cm, 2.2 * cm, 2.2 * cm, 2.6 * cm, 2.0 * cm]))

    # 3. Metric scores
    matrix = metric_matrix(summary)
    story.append(Paragraph("3. Individual Metric Scores (average per prompt)", st["h1"]))
    header = ["Prompt"] + [c.replace("_", " ").title() for c in matrix.columns] + ["Overall"]
    rows = [header]
    for name in matrix.index:
        rows.append([Paragraph(xml_escape(name), st["cell"])] + [_fmt(v) for v in matrix.loc[name]]
                    + [_fmt(summary.loc[summary["prompt_name"] == name, "overall"].iloc[0])])
    n_cols = len(header) - 1
    story.append(_table(rows, [4.6 * cm] + [(12.4 * cm) / n_cols] * n_cols))
    winners = metric_winners(summary)
    if winners:
        story.append(Spacer(1, 4))
        story.append(Paragraph("Metric leaders: " + "; ".join(f"<b>{k.replace('_', ' ').title()}</b>: {xml_escape(v)}" for k, v in winners.items()), st["small"]))

    # 4. Charts
    story.append(PageBreak())
    story.append(Paragraph("4. Charts", st["h1"]))
    ordered = summary.sort_values("rank")
    story.append(_hbar("Average overall score (0-10)", list(ordered["prompt_name"]), list(ordered["overall"]), 10))
    story.append(Spacer(1, 6))
    story.append(_grouped_metric_chart(matrix))
    story.append(Spacer(1, 6))
    max_t = max(0.1, float(ordered["avg_time"].max()) * 1.25)
    story.append(_hbar("Average response time (seconds)", list(ordered["prompt_name"]), list(ordered["avg_time"]), max_t, color="#F59E0B"))

    # 5. Per-question
    story.append(PageBreak())
    story.append(Paragraph("5. Per-Question Scores", st["h1"]))
    limit = 120
    rows = [["Prompt", "Question", "Overall", "Time (s)"]]
    for r in results.head(limit).itertuples():
        q = r.question if len(r.question) <= 70 else r.question[:67] + "..."
        rows.append([Paragraph(xml_escape(r.prompt_name), st["cell"]), Paragraph(xml_escape(q), st["cell"]),
                     _fmt(r.overall), _fmt(r.execution_time, 3)])
    story.append(_table(rows, [4.2 * cm, 8.4 * cm, 2.2 * cm, 2.2 * cm]))
    if len(results) > limit:
        story.append(Paragraph(f"Showing the first {limit} of {len(results)} rows. The CSV report contains every row.", st["small"]))

    # 6. Methodology
    story.append(PageBreak())
    story.append(Paragraph("6. Evaluation Methodology", st["h1"]))
    story.append(Paragraph(
        "Each prompt template is rendered for every dataset question, sent to the model, and the response is scored from 0 to 10 on each "
        "metric. The overall score is a weighted mean of the applicable metrics (relevance 25%, accuracy 30%, completeness 20%, clarity 15%, "
        "conciseness 10%; weights are renormalised when a metric is not applicable). Prompts are ranked by mean overall score; ties are "
        "broken by lower average response time.", st["body"]))
    story.append(Spacer(1, 4))
    for name in [m for m in matrix.columns]:
        story.append(Paragraph(f"<b>{name.replace('_', ' ').title()}</b> - {xml_escape(METRIC_DESCRIPTIONS.get(name, ''))}", st["body"]))
    story.append(Paragraph("7. Limitations", st["h1"]))
    story.append(Paragraph(
        "All built-in metrics are <b>heuristics</b> based on text statistics. <b>They do not verify factual correctness.</b> 'Accuracy' only "
        "measures similarity to the supplied reference answer: a wrong answer that echoes the reference can score high, and a correct answer "
        "worded differently can score low. When no reference is available, accuracy is not scored. Use these scores to compare prompts "
        "relative to each other and combine them with human review or an LLM-as-a-Judge for important decisions.", st["body"]))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#94A3B8"))
    canvas.drawString(1.8 * cm, 0.9 * cm, "Prompt Evaluation Framework")
    canvas.drawRightString(A4[0] - 1.8 * cm, 0.9 * cm, f"Page {doc.page}")
    canvas.restoreState()


def save_reports(results: pd.DataFrame, directory: Optional[Path] = None, include_pdf: bool = True) -> Dict[str, Path]:
    """Write CSV (+PDF) reports to disk and return their paths."""
    folder = ensure_dir(Path(directory) if directory else REPORTS_DIR)
    stamp = timestamp()
    paths = {"csv": folder / f"evaluation_{stamp}.csv"}
    paths["csv"].write_bytes(results_to_csv_bytes(results))
    if include_pdf:
        paths["pdf"] = folder / f"evaluation_{stamp}.pdf"
        paths["pdf"].write_bytes(build_pdf_report(results))
    return paths
