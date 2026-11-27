"""Shared UI helpers (layout, styling, plot defaults). No physics here."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
LOGO = ROOT / "assets" / "rvce_logo.png"

PALETTE = ["#0B6E4F", "#E07A1F", "#2F5DA8", "#B23A48", "#6B4FA0", "#2A9D8F", "#8A8A8A"]

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1200px;}
h1 {font-size: 1.9rem !important;}
h2 {font-size: 1.35rem !important; margin-top: .6rem !important;}
h3 {font-size: 1.1rem !important;}
.sim-badge {display:inline-block; background:#FFF4E5; color:#8A4B00; border:1px solid #F3C27A;
  border-radius: 6px; padding: 2px 8px; font-size: .78rem; font-weight: 600; margin-bottom: .4rem;}
.headline {background: linear-gradient(90deg,#E8F4EF,#F7FBF9); border-left: 6px solid #0B6E4F;
  padding: 1rem 1.2rem; border-radius: 8px; font-size: 1.12rem; line-height: 1.55;}
.headline b {color:#0B6E4F;}
.unit-tag {display:inline-block; background:#EEF2F8; color:#2F5DA8; border-radius:4px; padding:1px 7px;
  font-size:.75rem; font-weight:600; margin-right:6px;}
.slide {border:1px solid #DDE5E1; border-radius:12px; padding: 1.4rem 1.6rem; background:#FCFEFD; min-height: 420px;}
.presenter {display:inline-block; background:#0B6E4F; color:white; border-radius:20px; padding:3px 12px;
  font-size:.82rem; font-weight:600;}
@media (max-width: 640px) { .block-container {padding-left: .7rem; padding-right: .7rem;} h1 {font-size:1.45rem !important;} }
</style>
"""


def setup_page():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, unit: str | None = None, subtitle: str | None = None, simulated: bool = True):
    tag = f'<span class="unit-tag">{unit}</span>' if unit else ""
    st.markdown(f"{tag}", unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    if simulated:
        st.markdown('<span class="sim-badge">SIMULATED — no physical measurements; '
                    'inputs from published specs, standards and stated assumptions</span>',
                    unsafe_allow_html=True)


def fig_layout(fig: go.Figure, title: str | None = None, xlab: str | None = None, ylab: str | None = None,
               height: int = 380, legend_top: bool = True) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=55, r=20, t=50 if title else 25, b=50),
                      title=dict(text=title, font=dict(size=15)) if title else None,
                      colorway=PALETTE, font=dict(size=12),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0) if legend_top else None)
    if xlab:
        fig.update_xaxes(title_text=xlab)
    if ylab:
        fig.update_yaxes(title_text=ylab)
    return fig


def show(fig: go.Figure, key: str | None = None):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True}, key=key)


def table(rows, fmt: dict | None = None, height=None):
    df = pd.DataFrame(rows)
    if fmt:
        sty = df.style.format(fmt, na_rep="–")
        st.dataframe(sty, hide_index=True, width="stretch", height=height or "auto")
    else:
        st.dataframe(df, hide_index=True, width="stretch", height=height or "auto")
    return df


def eq(latex: str, where: str | None = None):
    st.latex(latex)
    if where:
        st.caption(where)


def source_note(text: str):
    st.caption(f"Source / assumption: {text}")


def play_button_layout(fig, frame_ms=60):
    fig.update_layout(updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=-0.12, xanchor="left",
                                        buttons=[dict(label="▶ Play", method="animate",
                                                      args=[None, dict(frame=dict(duration=frame_ms, redraw=True),
                                                                       fromcurrent=True, transition=dict(duration=0),
                                                                       mode="immediate")]),
                                                 dict(label="⏸ Pause", method="animate",
                                                      args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                                         mode="immediate")])])])
    return fig
