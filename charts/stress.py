"""Charts for the Scenarios tab's stress tests. They show totals only, never which positions are held."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from .theme import AXIS_LIGHT, BACKGROUND, TEXT, apply_theme

GAIN, LOSS, RANGE = "#338ced", "#e76624", "#338ced"


def build_scenario_chart(percent: pd.Series) -> go.Figure | None:
    """Total gain or loss in each scenario, as a percent of the starting value."""
    percent = percent.dropna()
    if percent.empty:
        return None
    fig = go.Figure(go.Bar(
        y=list(percent.index), x=percent.values, orientation="h", showlegend=False,
        marker=dict(color=[GAIN if v >= 0 else LOSS for v in percent], line=dict(color=BACKGROUND, width=2)),
        text=[f"{round(v, 1) + 0.0:+.1f}%" for v in percent], textposition="outside", textfont=dict(color=TEXT, size=12), cliponaxis=False,
        hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
    apply_theme(fig, "Gain or Loss by Scenario", height=120 + 36 * len(percent))
    low, high = min(percent.min(), 0), max(percent.max(), 0)
    room = 0.18 * ((high - low) or 1)
    fig.update_layout(hovermode="closest", bargap=0.3, margin_l=150)
    fig.update_xaxes(range=[low - room if low < 0 else 0, high + room], ticksuffix="%", showspikes=False, zeroline=True,
                     zerolinecolor=AXIS_LIGHT)
    fig.update_yaxes(autorange="reversed", showgrid=False, showspikes=False)
    return fig


def build_simulation_chart(ranges: dict[str, dict[int, float]]) -> go.Figure | None:
    """Range of simulated results: thin line 5th to 95th percentile, thick line 25th to 75th, mark at the middle.
    ranges: {row label: {percentile: percent}}."""
    if not ranges:
        return None
    fig = go.Figure()
    for i, (label, q) in enumerate(ranges.items()):
        for low, high, width, name in ((5, 95, 4, "5th to 95th percentile"), (25, 75, 16, "25th to 75th percentile")):
            fig.add_trace(go.Scatter(x=[q[low], q[high]], y=[label] * 2, mode="lines", name=name, legendgroup=name, showlegend=i == 0,
                                     line=dict(color=RANGE, width=width), opacity=0.55 if width < 10 else 1,
                                     hovertemplate=f"{name}: {q[low]:+.1f}% to {q[high]:+.1f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=[q[50]], y=[label], mode="markers", name="Median", legendgroup="Median", showlegend=i == 0,
                                 marker=dict(symbol="line-ns", size=22, line=dict(color=TEXT, width=3)),
                                 hovertemplate="Median: %{x:+.1f}%<extra></extra>"))
    apply_theme(fig, "Simulated Results After 13 Weeks", height=170 + 60 * len(ranges))
    fig.update_layout(hovermode="closest", margin_l=130)
    low, high = min(q[5] for q in ranges.values()), max(q[95] for q in ranges.values())
    room = 0.06 * ((high - low) or 1)
    fig.update_xaxes(range=[low - room, high + room], ticksuffix="%", showspikes=False, zeroline=True, zerolinecolor=AXIS_LIGHT)
    fig.update_yaxes(autorange="reversed", showgrid=False, showspikes=False, type="category")
    return fig
