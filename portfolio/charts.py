"""Plotly figure builders used by the Streamlit app."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

AGENT = "#1f77b4"
HOLD = "#ff7f0e"
BENCH = "#7f7f7f"
RISKY = "#2ca02c"


def _layout(fig: go.Figure, height: int = 360, y_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
        yaxis_title=y_title,
    )
    return fig


def rebased_comparison(series: dict[str, pd.Series], colors: dict[str, str] | None = None, log: bool = False) -> go.Figure:
    """Lines rebased to 100 on their common first date."""
    colors = colors or {}
    df = pd.concat(series, axis=1).dropna()
    fig = go.Figure()
    for name in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df[name] / df[name].iloc[0] * 100, name=name, line=dict(color=colors.get(name), width=2)))
    if log:
        fig.update_yaxes(type="log")
    return _layout(fig, y_title="Growth of 100")


def drawdowns(series: dict[str, pd.Series], colors: dict[str, str] | None = None) -> go.Figure:
    colors = colors or {}
    fig = go.Figure()
    for name, s in series.items():
        dd = (s / s.cummax() - 1) * 100
        fig.add_trace(go.Scatter(x=dd.index, y=dd, name=name, line=dict(color=colors.get(name), width=1.5), fill="tozeroy", opacity=0.6))
    return _layout(fig, height=260, y_title="Drawdown %")


def allocation_donut(table: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Pie(labels=table["Symbol"], values=table["Value"], hole=0.55, sort=True, textinfo="label+percent"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    return fig


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=corr.round(2).values,
            texttemplate="%{text}",
        )
    )
    fig.update_layout(height=max(260, 60 * len(corr)), margin=dict(l=10, r=10, t=10, b=10))
    return fig


def walk_forward_equity(equity: pd.DataFrame, fold_starts: list[pd.Timestamp], hold_label: str, log: bool = True) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity.index, y=equity["agent_value"], name="DRL agent", line=dict(color=AGENT, width=2)))
    fig.add_trace(go.Scatter(x=equity.index, y=equity["buy_hold_value"], name=hold_label, line=dict(color=HOLD, width=1.6, dash="dash")))
    for ts in fold_starts[1:]:
        fig.add_vline(x=ts, line=dict(color=BENCH, width=0.6, dash="dot"))
    if log:
        fig.update_yaxes(type="log")
    return _layout(fig, height=380, y_title="Value (₹)")


def exposure(equity: pd.DataFrame, risky_label: str) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=equity.index, y=equity["risky_weight"] * 100, name=f"{risky_label} weight", line=dict(color=RISKY, width=1, shape="hv"), fill="tozeroy"
        )
    )
    fig.update_yaxes(range=[0, 100])
    return _layout(fig, height=220, y_title=f"% in {risky_label}")
