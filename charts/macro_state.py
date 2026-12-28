"""Charts for the Scenarios tab's historical analogs."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from models.macro_state import STATES

from .theme import AXIS_LIGHT, BACKGROUND, GRID, TEXT, apply_theme

STATE_COLORS = dict(zip(STATES, ("#338ced", "#e76624", "#00a888", "#d28e05")))
PANELS = {"stocks": ("S&P 500", "%"), "ten_year": ("10Y yield", " pts"), "unemployment": ("Unemployment", " pts"), "oil": ("Oil", "%")}


def build_state_odds_chart(rows: dict[str, pd.Series], faded: bool = False) -> go.Figure | None:
    """One stacked bar per row label. rows: {label: share of each state, 0-1}. faded greys the bars out."""
    if not rows:
        return None
    fig = go.Figure()
    for state, color in STATE_COLORS.items():
        share = [100 * row[state] for row in rows.values()]
        fig.add_trace(go.Bar(
            y=list(rows), x=share, orientation="h", name=state, opacity=0.35 if faded else 1,
            marker=dict(color=color, line=dict(color=BACKGROUND, width=2)),
            text=[f"{v:.0f}%" if v >= 7 else "" for v in share], textposition="inside", insidetextanchor="middle",
            textangle=0, textfont=dict(color=BACKGROUND, size=12), hovertemplate=f"{state}: %{{x:.0f}}%<extra></extra>",
        ))
    apply_theme(fig, "Odds of Each Macro State", height=180 + 44 * len(rows))
    fig.update_layout(barmode="stack", bargap=0.3, hovermode="closest", legend_traceorder="normal", margin_l=110)
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showspikes=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, showspikes=False)
    return fig


def build_outcomes_chart(outcomes: pd.DataFrame, faded: bool = False) -> go.Figure | None:
    """What followed each similar month: a dot per month, with a bar at the median. One panel per measure, each on its own
    scale. outcomes: columns (measure, months ahead)."""
    names = [n for n in PANELS if n in outcomes.columns.get_level_values(0) and outcomes[n].notna().any().any()]
    if not names:
        return None
    fig = make_subplots(rows=2, cols=2, subplot_titles=[PANELS[n][0] for n in names], vertical_spacing=0.2, horizontal_spacing=0.14)
    for i, name in enumerate(names):
        table, unit = outcomes[name], PANELS[name][1]
        at = dict(row=i // 2 + 1, col=i % 2 + 1)
        for h in table.columns:
            v = table[h].dropna()
            label = f"{h} mo"
            fig.add_trace(go.Scatter(
                x=[label] * len(v), y=v.values, mode="markers", showlegend=False, opacity=0.25 if faded else 0.65,
                marker=dict(color="#338ced", size=8, line=dict(color=BACKGROUND, width=1)),
                text=[f"{d:%b %Y}" for d in v.index], hovertemplate=f"After %{{text}}: %{{y:+.1f}}{unit}<extra></extra>"), **at)
            fig.add_trace(go.Scatter(
                x=[label], y=[v.median()], mode="markers", showlegend=False, opacity=0.35 if faded else 1,
                marker=dict(symbol="line-ew", size=34, line=dict(color=TEXT, width=3)),
                hovertemplate=f"Median: %{{y:+.1f}}{unit}<extra></extra>"), **at)
        fig.update_yaxes(ticksuffix=unit.strip() if unit == "%" else "", zeroline=True, zerolinecolor=AXIS_LIGHT, **at)
    apply_theme(fig, "What Followed Similar Months", height=460)
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_xaxes(showgrid=False, showspikes=False, linecolor=AXIS_LIGHT, tickfont=dict(color=AXIS_LIGHT, size=11))
    fig.update_yaxes(gridcolor=GRID, showspikes=False, tickfont=dict(color=AXIS_LIGHT, size=11), nticks=6)
    return fig
