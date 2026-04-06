"""
visualizer.py — All Plotly charts for ResumeIQ
Dark theme matching the app's aesthetic.
"""

import plotly.graph_objects as go
import plotly.express as px

# ── Theme ─────────────────────────────────────────────────────────────────────
BG        = "#0a0c10"
SURFACE   = "#111318"
CARD      = "#13161d"
BORDER    = "#1e2229"
ACCENT    = "#00e5a0"
ACCENT2   = "#7c6af7"
ACCENT3   = "#f7c948"
DANGER    = "#f05d5e"
MUTED     = "#6b7280"
TEXT      = "#e8eaf0"

LAYOUT_BASE = dict(
    paper_bgcolor=SURFACE,
    plot_bgcolor=SURFACE,
    font=dict(family="DM Mono, monospace", color=TEXT, size=11),
    margin=dict(l=20, r=20, t=40, b=20),
)


def score_color(score: float) -> str:
    if score >= 75:
        return ACCENT
    elif score >= 50:
        return ACCENT3
    return DANGER


def plot_match_scores(results: list) -> go.Figure:
    """Horizontal bar chart of match scores."""
    names = [r["name"].split("_")[0][:20] for r in results]
    scores = [r["match_score"] for r in results]
    colors = [score_color(s) for s in scores]

    fig = go.Figure(go.Bar(
        x=scores,
        y=names,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{s}%" for s in scores],
        textposition="outside",
        textfont=dict(color=TEXT, size=11),
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Match Score Ranking", font=dict(color=TEXT, size=13), x=0),
        xaxis=dict(
            range=[0, 110],
            showgrid=True, gridcolor=BORDER, gridwidth=1,
            ticksuffix="%", color=MUTED, zeroline=False,
        ),
        yaxis=dict(
            autorange="reversed",
            showgrid=False, color=MUTED,
        ),
        height=max(200, len(results) * 52 + 60),
        bargap=0.35,
    )
    return fig


def plot_ats_scores(results: list) -> go.Figure:
    """Grouped bar: match score vs ATS score."""
    names = [r["name"].split("_")[0][:20] for r in results]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Match Score",
        x=names,
        y=[r["match_score"] for r in results],
        marker_color=ACCENT,
        text=[f"{r['match_score']}%" for r in results],
        textposition="outside",
        textfont=dict(color=TEXT, size=10),
    ))
    fig.add_trace(go.Bar(
        name="ATS Score",
        x=names,
        y=[r["ats_score"] for r in results],
        marker_color=ACCENT2,
        text=[f"{r['ats_score']}%" for r in results],
        textposition="outside",
        textfont=dict(color=TEXT, size=10),
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Match Score vs ATS Score", font=dict(color=TEXT, size=13), x=0),
        barmode="group",
        xaxis=dict(showgrid=False, color=MUTED),
        yaxis=dict(
            range=[0, 115],
            showgrid=True, gridcolor=BORDER,
            ticksuffix="%", color=MUTED, zeroline=False
        ),
        legend=dict(
            font=dict(color=TEXT, size=10),
            bgcolor=SURFACE,
            bordercolor=BORDER,
        ),
        height=340,
        bargap=0.25,
        bargroupgap=0.05,
    )
    return fig


def plot_similarity_bars(results: list) -> go.Figure:
    """Horizontal bars for TF-IDF similarity scores."""
    names = [r["name"].split("_")[0][:20] for r in results]
    sims  = [r["sim"] for r in results]

    fig = go.Figure(go.Bar(
        x=sims,
        y=names,
        orientation="h",
        marker=dict(
            color=sims,
            colorscale=[[0, ACCENT2], [1, ACCENT]],
            line=dict(width=0),
        ),
        text=[f"{s}%" for s in sims],
        textposition="outside",
        textfont=dict(color=TEXT, size=11),
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="TF-IDF Cosine Similarity (×100)", font=dict(color=TEXT, size=13), x=0),
        xaxis=dict(
            range=[0, max(sims or [1]) * 1.25 + 5],
            showgrid=True, gridcolor=BORDER,
            ticksuffix="%", color=MUTED, zeroline=False,
        ),
        yaxis=dict(autorange="reversed", showgrid=False, color=MUTED),
        height=max(200, len(results) * 52 + 60),
        bargap=0.35,
    )
    return fig


def plot_confusion_matrix(cm: dict) -> go.Figure:
    """Annotated confusion matrix heatmap."""
    z = [[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]]
    text = [
        [f"TP\n{cm['tp']}", f"FN\n{cm['fn']}"],
        [f"FP\n{cm['fp']}", f"TN\n{cm['tn']}"],
    ]
    hover = [
        ["Correctly shortlisted", "Missed candidates"],
        ["False shortlisting",    "Correctly rejected"],
    ]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=["Predicted Positive", "Predicted Negative"],
        y=["Actual Positive", "Actual Negative"],
        text=text,
        texttemplate="%{text}",
        textfont=dict(size=14, color=TEXT, family="Syne, sans-serif"),
        hovertext=hover,
        hovertemplate="%{hovertext}<extra></extra>",
        colorscale=[
            [0.0, "rgb(19, 22, 29)"],
            [0.5, "rgba(0, 229, 160, 0.18)"],
            [1.0, "rgba(0, 229, 160, 0.38)"],
        ],
        showscale=False,
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Confusion Matrix — Test Set (426 samples)", font=dict(color=TEXT, size=13), x=0),
        xaxis=dict(color=MUTED, side="bottom"),
        yaxis=dict(color=MUTED, autorange="reversed"),
        height=300,
    )
    return fig


def plot_feature_importance() -> go.Figure:
    """Horizontal bar for feature importance (LR coefficients)."""
    features = [
        "Education level",
        "Role title match",
        "Experience years",
        "TF-IDF cosine sim.",
        "Skill keyword overlap",
    ]
    values = [0.091, 0.134, 0.189, 0.274, 0.312]
    colors = ["#38bdf8", DANGER, ACCENT3, ACCENT2, ACCENT]

    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
        textfont=dict(color=TEXT, size=11),
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text="Feature Importance (Logistic Regression Coefficients)", font=dict(color=TEXT, size=13), x=0),
        xaxis=dict(
            range=[0, 0.38],
            showgrid=True, gridcolor=BORDER, color=MUTED, zeroline=False
        ),
        yaxis=dict(showgrid=False, color=MUTED),
        height=300,
        bargap=0.4,
    )
    return fig


def plot_ats_gauge(score: int) -> go.Figure:
    """Donut gauge for ATS score."""
    color = score_color(score)

    fig = go.Figure(go.Pie(
        values=[score, 100 - score],
        hole=0.72,
        marker=dict(colors=[color, BORDER]),
        textinfo="none",
        hoverinfo="none",
        sort=False,
    ))

    fig.add_annotation(
        text=f"<b>{score}</b>",
        x=0.5, y=0.55,
        font=dict(size=22, color=color, family="Syne, sans-serif"),
        showarrow=False,
    )
    fig.add_annotation(
        text="ATS",
        x=0.5, y=0.38,
        font=dict(size=10, color=MUTED),
        showarrow=False,
    )

    layout = {**LAYOUT_BASE, "showlegend": False, "height": 160}
    layout["margin"] = dict(l=10, r=10, t=10, b=10)  # override LAYOUT_BASE margin
    fig.update_layout(**layout)
    return fig
