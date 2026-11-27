"""Plotly animation builders (drawing only — the motion comes from core solvers)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .common import PALETTE, fig_layout, play_button_layout


def _spring(x0, y0, y1, coils=7, width=0.12):
    ys = np.linspace(y0, y1, coils * 2 + 3)
    xs = np.full_like(ys, x0)
    xs[2:-2] = x0 + width * np.array([(-1) ** i for i in range(len(ys) - 4)])
    return xs, ys


def chain_animation(disp_list, labels, base=None, scale=1.0, height=430, title=None, n_frames=60, t=None):
    """Animate a vertical chain of masses. disp_list: list of arrays (bottom → top masses).
    base: optional array of road/base displacement."""
    n = len(disp_list)
    N = len(disp_list[0])
    idx = np.linspace(0, N - 1, n_frames).astype(int)
    y_rest = [1.2 * (i + 1) for i in range(n)]
    mh = 0.45

    def frame_data(k):
        data = []
        yb = (base[k] * scale) if base is not None else 0.0
        prev_top = yb
        for i in range(n):
            yc = y_rest[i] + disp_list[i][k] * scale
            xs, ys = _spring(0.0, prev_top, yc - mh / 2)
            data.append(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#555", width=2), showlegend=False))
            data.append(go.Scatter(x=[-0.35, 0.35, 0.35, -0.35, -0.35],
                                   y=[yc - mh / 2, yc - mh / 2, yc + mh / 2, yc + mh / 2, yc - mh / 2],
                                   fill="toself", mode="lines", line=dict(color=PALETTE[i % len(PALETTE)]),
                                   fillcolor=PALETTE[i % len(PALETTE)], name=labels[i], showlegend=False,
                                   hoverinfo="skip"))
            data.append(go.Scatter(x=[0.55], y=[yc], mode="text", text=[labels[i]], showlegend=False,
                                   textposition="middle right"))
            prev_top = yc + mh / 2
        data.append(go.Scatter(x=[-0.8, 0.8], y=[yb, yb], mode="lines", line=dict(color="#222", width=5),
                               showlegend=False))
        return data

    fig = go.Figure(data=frame_data(0), frames=[go.Frame(data=frame_data(k), name=str(k)) for k in idx])
    ymax = y_rest[-1] + 1.0
    fig.update_xaxes(range=[-1.0, 2.2], visible=False)
    fig.update_yaxes(range=[-0.6, ymax], visible=False, scaleanchor=None)
    fig_layout(fig, title, height=height)
    play_button_layout(fig, frame_ms=max(20, int(3000 / n_frames)))
    return fig


def mode_shape_animation(modes, freqs_hz, dof_labels, title="Mode shapes", n_frames=24):
    """Bar-style animated mode shapes for a lumped system (one subplot trace per mode)."""
    n_dof, n_modes = modes.shape
    phases = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    xs = np.arange(n_dof)

    def data(ph):
        out = []
        for j in range(n_modes):
            y = modes[:, j] * np.cos(ph)
            out.append(go.Scatter(x=xs + j * (n_dof + 1), y=y, mode="lines+markers",
                                  marker=dict(size=16, color=PALETTE[j % len(PALETTE)]),
                                  line=dict(width=3, color=PALETTE[j % len(PALETTE)]),
                                  name=f"Mode {j+1}: {freqs_hz[j]:.2f} Hz"))
        return out

    fig = go.Figure(data=data(0), frames=[go.Frame(data=data(p)) for p in phases])
    ticks, labels = [], []
    for j in range(n_modes):
        for i in range(n_dof):
            ticks.append(i + j * (n_dof + 1))
            labels.append(dof_labels[i])
    fig.update_xaxes(tickvals=ticks, ticktext=labels, tickangle=-30)
    fig.update_yaxes(range=[-1.25, 1.25], title_text="normalised amplitude")
    fig_layout(fig, title, height=400)
    play_button_layout(fig, 60)
    return fig


def surface_animation(x, y, W, title, n_frames=16, colorscale="RdBu"):
    phases = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    zmax = float(np.max(np.abs(W)))

    def surf(ph):
        return go.Surface(x=x * 1000, y=y * 1000, z=W * np.cos(ph), colorscale=colorscale, cmin=-zmax, cmax=zmax,
                          showscale=False)

    fig = go.Figure(data=[surf(0)], frames=[go.Frame(data=[surf(p)]) for p in phases])
    fig.update_layout(scene=dict(xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis=dict(range=[-1.3 * zmax, 1.3 * zmax], visible=False),
                                 aspectmode="manual", aspectratio=dict(x=1, y=float(y.max() / x.max()), z=0.45),
                                 camera=dict(eye=dict(x=1.4, y=-1.5, z=0.9))))
    fig_layout(fig, title, height=380)
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=40))
    play_button_layout(fig, 70)
    return fig
