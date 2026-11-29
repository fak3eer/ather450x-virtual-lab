"""Shared UI helpers (layout, styling, plot defaults). No physics here."""
from __future__ import annotations

from pathlib import Path

import numpy as np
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
.slide {border:1px solid #DDE5E1; border-radius:12px; padding: 1.4rem 1.6rem; background:#FCFEFD; min-height: 300px;}
.presenter {display:inline-block; background:#0B6E4F; color:white; border-radius:20px; padding:3px 12px;
  font-size:.82rem; font-weight:600;}
@media (max-width: 640px) { .block-container {padding-left: .7rem; padding-right: .7rem;} h1 {font-size:1.45rem !important;} }
</style>
"""


CARD_CSS = """
<style>
.cards {display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .8rem; margin: .3rem 0 1rem 0;}
.card {border:1px solid #E3EAE6; border-radius:12px; padding:.85rem 1rem; background:#FFFFFF;
  box-shadow: 0 1px 2px rgba(16,40,30,.04);}
.card .lbl {font-size:.78rem; color:#5F6E67; text-transform:uppercase; letter-spacing:.03em; font-weight:600;}
.card .val {font-size:1.65rem; font-weight:700; color:#16241E; margin-top:.15rem; line-height:1.2;}
.card .val small {font-size:.95rem; font-weight:500; color:#5F6E67;}
.card .note {font-size:.82rem; color:#5F6E67; margin-top:.25rem;}
.pill {display:inline-block; border-radius:999px; padding:1px 9px; font-size:.75rem; font-weight:600; margin-top:.35rem;}
.good {background:#E3F4EC; color:#0B6E4F;} .warn {background:#FFF1DC; color:#8A4B00;} .bad {background:#FBE4E6; color:#9B1C2C;}
.neutral {background:#EEF2F8; color:#2F5DA8;}
.lead {font-size:1.05rem; color:#33433C; margin:-.2rem 0 .8rem 0; line-height:1.5;}
.simtag {display:inline-block; font-size:.72rem; color:#8A4B00; background:#FFF4E5; border-radius:6px; padding:1px 7px;
  margin-left:.4rem; vertical-align: middle; font-weight:600;}
.kicker {font-size:.75rem; font-weight:700; color:#0B6E4F; letter-spacing:.06em; text-transform:uppercase;}
</style>
"""


def setup_page():
    st.markdown(CSS + CARD_CSS, unsafe_allow_html=True)


def header(title: str, unit: str | None = None, subtitle: str | None = None, simulated: bool = True):
    if unit:
        st.markdown(f'<div class="kicker">{unit}</div>', unsafe_allow_html=True)
    st.title(title)
    if subtitle or simulated:
        sim = '<span class="simtag">SIMULATED</span>' if simulated else ""
        st.markdown(f'<div class="lead">{subtitle or ""}{sim}</div>', unsafe_allow_html=True)


def tone_for_comfort(verdict: str) -> str:
    v = verdict.lower()
    if v.startswith("not") or v.startswith("a little"):
        return "good"
    if v.startswith("fairly") or v == "uncomfortable":
        return "warn"
    return "bad"


def cards(items):
    """items: list of dicts {label, value, unit?, note?, pill?, tone?}."""
    html = ['<div class="cards">']
    for it in items:
        unit = f" <small>{it['unit']}</small>" if it.get("unit") else ""
        note = f'<div class="note">{it["note"]}</div>' if it.get("note") else ""
        pill = f'<div><span class="pill {it.get("tone", "neutral")}">{it["pill"]}</span></div>' if it.get("pill") else ""
        html.append(f'<div class="card"><div class="lbl">{it["label"]}</div><div class="val">{it["value"]}{unit}</div>{pill}{note}</div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def study(options, key, default=None):
    """One-at-a-time study selector (keeps each page focused)."""
    sel = st.segmented_control("Study", options, default=default or options[0], key=key, label_visibility="collapsed")
    return sel or default or options[0]


def fig_layout(fig: go.Figure, title: str | None = None, xlab: str | None = None, ylab: str | None = None,
               height: int = 380, legend_top: bool = True) -> go.Figure:
    top = (32 if title else 10) + (28 if legend_top else 0)
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=55, r=20, t=top + 10, b=50),
                      title=dict(text=title, font=dict(size=14, color="#16241E"), x=0, xanchor="left", y=0.99, yanchor="top",
                                 xref="container", pad=dict(l=10)) if title else None,
                      colorway=PALETTE, font=dict(size=12, color="#33433C"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11)) if legend_top else None)
    fig.update_xaxes(gridcolor="#EEF2F0", zerolinecolor="#DDE5E1")
    fig.update_yaxes(gridcolor="#EEF2F0", zerolinecolor="#DDE5E1")
    if xlab:
        fig.update_xaxes(title_text=xlab)
    if ylab:
        fig.update_yaxes(title_text=ylab)
    return fig


def show(fig: go.Figure, key: str | None = None):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True}, key=key)


def _fmt_cell(v, f):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "–"
    except TypeError:
        pass
    if f is None:
        if isinstance(v, (float, np.floating)):
            return f"{v:.4g}"
        return str(v)
    try:
        return f.format(v)
    except (ValueError, TypeError):
        return str(v)


def table(rows, fmt: dict | None = None, height=None):
    """Render rows as a clean, pre-formatted table (no raw floats, '–' for missing)."""
    df = pd.DataFrame(rows)
    fmt = fmt or {}
    show_df = pd.DataFrame({c: [_fmt_cell(v, fmt.get(c)) for v in df[c]] for c in df.columns})
    st.dataframe(show_df, hide_index=True, width="stretch", height=height or "auto")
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


ANSWER_CSS = """
<style>
.block-container {max-width: 1080px; padding-top: 2.2rem;}
.q-kicker {font-size:.74rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:#0B6E4F; margin-bottom:.15rem;}
.q-title {font-size:2.05rem; font-weight:750; line-height:1.15; color:#12201A; margin:0 0 .55rem 0;}
.q-answer {font-size:1.22rem; line-height:1.5; color:#24332C; margin:0 0 1.1rem 0; max-width: 46rem;}
.q-answer b {color:#0B6E4F;}
.more {font-size:.8rem; color:#7A8781; margin-top:1.2rem; border-top:1px solid #EEF2F0; padding-top:.6rem;}
@media (max-width: 640px) {.q-title {font-size:1.55rem;} .q-answer {font-size:1.05rem;}}
</style>
"""


def page(kicker: str, question: str, answer_html: str):
    """Answer-first page head: small kicker, the question, then the answer in one sentence."""
    st.markdown(ANSWER_CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="q-kicker">{kicker} <span class="simtag">SIMULATED</span></div>'
                f'<div class="q-title">{question}</div><div class="q-answer">{answer_html}</div>', unsafe_allow_html=True)


def more(where: str):
    """Pointer to the documents for detail (theory, equations, tables, validation)."""
    st.markdown(f'<div class="more">Theory, equations, tables and validation: {where}</div>', unsafe_allow_html=True)
