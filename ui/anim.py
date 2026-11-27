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
    """One panel per mode: each DOF is a dot on its own level, swinging left/right with the mode shape."""
    from plotly.subplots import make_subplots
    n_dof, n_modes = modes.shape
    phases = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    ys = np.arange(n_dof)

    def data(ph):
        out = []
        for j in range(n_modes):
            x = modes[:, j] * np.cos(ph)
            col = PALETTE[j % len(PALETTE)]
            out.append(go.Scatter(x=x, y=ys, mode="lines+markers", marker=dict(size=18, color=col),
                                  line=dict(width=3, color=col), showlegend=False, hoverinfo="skip"))
        return out

    fig = make_subplots(rows=1, cols=n_modes, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=[f"Mode {j+1} · {freqs_hz[j]:.2f} Hz" for j in range(n_modes)])
    for j, tr in enumerate(data(0)):
        fig.add_trace(tr, row=1, col=j + 1)
    fig.frames = [go.Frame(data=data(p), traces=list(range(n_modes))) for p in phases]
    for j in range(n_modes):
        fig.update_xaxes(range=[-1.3, 1.3], showticklabels=False, zeroline=True, zerolinecolor="#BBB", row=1, col=j + 1)
    fig.update_yaxes(tickvals=list(ys), ticktext=dof_labels, range=[-0.6, n_dof - 0.4])
    fig_layout(fig, None, height=320, legend_top=False)
    fig.update_layout(margin=dict(t=40, b=60))
    play_button_layout(fig, 60)
    return fig


def surface_animation(x, y, W, title, n_frames=16, colorscale="RdBu"):
    phases = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    zmax = float(np.max(np.abs(W)))

    def surf(ph):
        return go.Surface(x=x * 1000, y=y * 1000, z=W * np.cos(ph), colorscale=colorscale, cmin=-zmax, cmax=zmax,
                          showscale=False)

    fig = go.Figure(data=[surf(0)], frames=[go.Frame(data=[surf(p)]) for p in phases])
    fig.update_layout(scene=dict(zaxis=dict(range=[-1.1 * zmax, 1.1 * zmax], visible=False), xaxis=dict(showticklabels=False, title=""), yaxis=dict(showticklabels=False, title=""),
                                 aspectmode="manual", aspectratio=dict(x=1, y=float(y.max() / x.max()), z=0.8),
                                 camera=dict(eye=dict(x=1.4, y=-1.5, z=0.9))))
    fig_layout(fig, title, height=380)
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=40))
    play_button_layout(fig, 70)
    return fig
