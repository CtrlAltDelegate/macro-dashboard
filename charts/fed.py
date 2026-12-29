"""Charts for the Scenarios tab's Fed odds section."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from models.fed_odds import OUTCOMES

from .theme import BACKGROUND, GRID, apply_theme

# Cuts blue, hikes red, hold gray; the bigger move is the stronger color
OUTCOME_COLORS = dict(zip(OUTCOMES, ("#3987e5", "#1f5597", "#484f58", "#a03a3a", "#e66767")))
SOURCE_COLORS = {"Futures": "#3987e5", "Kalshi": "#c98500", "Model": "#199e70"}


def build_fed_odds_chart(odds: dict[pd.Timestamp, dict[str, dict]]) -> go.Figure | None:
    """One stacked bar per decision and source, from cuts to hikes. odds: {decision: {source: {outcome: 0-1}}}."""
    bars = [(f"{day:%b} {day.day}", source, row) for day, sources in odds.items() for source, row in sources.items()
            if source in SOURCE_COLORS]
    if not bars:
        return None
    fig = go.Figure()
    y = [[b[0] for b in bars], [b[1] for b in bars]]
    for outcome, color in OUTCOME_COLORS.items():
        share = [100 * row[outcome] for _, _, row in bars]
        fig.add_trace(go.Bar(
            y=y, x=share, orientation="h", name=outcome.capitalize(),
            marker=dict(color=color, line=dict(color=BACKGROUND, width=2)),
            text=[f"{v:.0f}%" if v >= 9 else "" for v in share], textposition="inside", insidetextanchor="middle",
            textangle=0, textfont=dict(color="#ffffff", size=11),
            hovertemplate=f"{outcome.capitalize()}: %{{x:.0f}}%<extra></extra>",
        ))
    apply_theme(fig, "Odds of Each Fed Decision", height=150 + 26 * len(bars))
    fig.update_layout(barmode="stack", bargap=0.18, hovermode="closest", legend_traceorder="normal", margin_l=110)
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showspikes=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, showspikes=False, dividercolor=GRID)
    return fig


def build_fed_history_chart(history: dict[str, pd.Series], title: str) -> go.Figure | None:
    """How one outcome's odds have moved. history: {source: odds 0-1 by day}."""
    fig = go.Figure()
    for source, s in history.items():
        if not s.empty:
            fig.add_trace(go.Scatter(
                x=s.index, y=100 * s.values, mode="lines" if len(s) > 1 else "markers", name=source,
                line=dict(color=SOURCE_COLORS[source], width=2), marker=dict(size=9), hovertemplate="%{y:.0f}%",
            ))
    if not fig.data:
        return None
    apply_theme(fig, title, height=380)
    fig.update_yaxes(range=[-2, 102], ticksuffix="%")
    return fig
