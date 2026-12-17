"""Presentation helpers shared by the dashboard and the portable sample report."""

from base64 import b64encode
from html import escape
from pathlib import Path

import plotly.graph_objects as go

ASSETS = Path(__file__).parent / "ui"
BRAND = '<div class="mc-brand"><i></i><span>Model<b>Clinic</b></span></div>'
TONES = ["#7cecd8", "#a3b8ff", "#c9a2ff", "#ffad96"]


def css():
    font = b64encode((ASSETS / "manrope.woff2").read_bytes()).decode()
    return (ASSETS / "design.css").read_text(encoding="utf-8").replace("FONT_DATA", font)


def hero(report):
    source = "Your report"
    if report is None:
        title = "New audit"
        text = "Upload a Python notebook and its train/test CSV to review your model and ask questions about the results."
        meta = ""
        source = "ModelClinic"
    else:
        title = "Classification audit"
        data = report["dataset"]
        meta = (f'<strong>Target · {escape(report["inputs"]["target"])}</strong>'
                f'<span>{data["train_rows"]:,} training rows</span><span>{data["test_rows"]:,} test rows</span>')
        model = data.get("supplied_predictions")
        if model:
            gap = (model["accuracy"] - data["majority_baseline"]["accuracy"]) * 100
            if abs(gap) < 1e-9:
                text = "Accuracy matches the majority baseline."
            else:
                direction = "above" if gap > 0 else "below"
                text = f"Accuracy is {abs(gap):.2f} percentage points {direction} baseline."
            missed = sum(value == 0 for value in model["recall_by_class"].values())
            if missed:
                text += " One class has zero recall." if missed == 1 else f" {missed} classes have zero recall."
        else:
            text = "Baseline and notebook checks are available. Add predictions to evaluate your classifier."
    return f"""
    <section class="mc-hero">
        <div class="mc-copy">
          <div class="mc-kicker">{source}</div>
          <div class="mc-heading" role="heading" aria-level="1">{title}</div>
          <div class="mc-description">{text}</div>
          <div class="mc-meta">{meta}</div>
        </div>
        <canvas aria-hidden="true" id="mc-orbit"></canvas>
        <button class="mc-pause" aria-label="Pause motion" type="button"></button>
    </section>
    <script>{(ASSETS / 'orbit.js').read_text(encoding='utf-8')}</script>"""


def metrics(data):
    baseline = ("Majority baseline", data["majority_baseline"]["accuracy"])
    model = data.get("supplied_predictions")
    if not model:
        return [baseline]
    return [("Model accuracy", model["accuracy"]), baseline,
            ("Balanced accuracy", model["balanced_accuracy"]),
            ("Lowest recall", min(model["recall_by_class"].values()))]


def matrix_chart(result):
    labels = result["labels"]
    chart = go.Figure(go.Heatmap(
        z=result["matrix"], x=labels, y=labels, texttemplate="%{z}",
        textfont={"size": 21 if len(labels) <= 5 else 11},
        colorscale=[[0, "#202b44"], [.25, "#3e588a"], [.6, "#579cb4"], [1, "#73ebd6"]],
        zmin=0, zmax=max(max(row) for row in result["matrix"]),
        showscale=False, xgap=5, ygap=5,
        hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} rows<extra></extra>",
    ))
    chart.update_layout(height=267, margin=dict(l=5, r=8, t=4, b=5),
                        font=dict(color="#cbd8f5", family="Manrope, sans-serif"),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    chart.update_xaxes(title="Predicted label", type="category", automargin=True, showgrid=False)
    chart.update_yaxes(title="Actual label", type="category", autorange="reversed", automargin=True, showgrid=False)
    return chart


def class_table(result):
    rows = []
    for row in result["classes"]:
        cells = [escape(row["label"])]
        for key in ("precision", "recall", "f1"):
            cells.append("—" if row[key] is None else f"{row[key]:.1%}")
        cells.append(str(row["support"]))
        rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>")
    bars = []
    if len(rows) <= 3:
        for row in result["classes"]:
            if row["recall"] is not None:
                recall = row["recall"]
                color = TONES[3] if recall == 0 else TONES[0]
                bars.append(f'<div><span>Class {escape(row["label"])} recall</span><span>{recall:.1%}</span></div>'
                            f'<i style="--amount:{recall:.3%};--tone:{color}"></i>')
    return f"""
    <div class="mc-table"><table aria-label="Class metrics">
      <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table></div><div class="mc-bars">{"".join(bars)}</div>
    <div class="mc-note">Support counts actual test examples. A dash marks an undefined metric.</div>"""
