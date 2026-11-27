import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import cached
from ui.anim import mode_shape_animation
from ui.common import cards, eq, fig_layout, header, show, table

header("Multi-DOF methods", "Unit III · Multi-DOF",
       "The scooter as 2–3 connected masses. Natural frequencies are found four ways and compared with the exact answer.")

choice = st.segmented_control("Model", ["Quarter-scooter (2-DOF)", "Rider–body–wheel (3-DOF)", "Pitch–bounce (2-DOF)"],
                              default="Rider–body–wheel (3-DOF)", label_visibility="collapsed") or "Rider–body–wheel (3-DOF)"
key = {"Quarter-scooter (2-DOF)": "quarter", "Rider–body–wheel (3-DOF)": "chain3", "Pitch–bounce (2-DOF)": "pitch"}[choice]
model, res = cached.mdof_compare(key)
w_ex, X_ex = res["exact"]
row1 = res["rows"][0]

cards([{"label": f"Mode {i+1}", "value": f"{w/2/np.pi:.2f}", "unit": "Hz"} for i, w in enumerate(w_ex)] +
      [{"label": "Dunkerley (lower bound)", "value": f"{row1['Dunkerley error %']:+.1f}", "unit": "%", "tone": "neutral", "pill": "error on mode 1"}])

a, b = st.columns([1.1, 1])
with a:
    labels = [d.split(" ")[0] for d in model.dof]
    modes = X_ex
    if key == "pitch":
        a_, b_ = model.extra["a"], model.extra["b"]
        modes = np.array([[1, -b_], [1, a_]]) @ X_ex
        modes = modes / np.max(np.abs(modes), axis=0)
        labels = ["rear axle", "front axle"]
    show(mode_shape_animation(modes, w_ex / 2 / np.pi, labels, "Mode shapes (press Play)"))
with b:
    st.markdown("**Four methods, mode 1**")
    tbl = [{"Method": "Exact eigenvalue", "f₁ (Hz)": row1["Exact eigen (Hz)"], "Error": "—"},
           {"Method": "Matrix iteration", "f₁ (Hz)": row1["Matrix iteration (Hz)"], "Error": f"{row1['MI error %']:+.1e} %"},
           {"Method": "Stodola", "f₁ (Hz)": row1["Stodola (Hz)"], "Error": f"{row1['Stodola error %']:+.1e} %"},
           {"Method": "Dunkerley", "f₁ (Hz)": row1["Dunkerley (Hz)"], "Error": f"{row1['Dunkerley error %']:+.2f} %"}]
    table(tbl, {"f₁ (Hz)": "{:.4f}"})
    st.caption("The iterative methods converge to the exact result. Dunkerley always comes out slightly low. It is "
               "worst when the modes are close together, as in pitch–bounce.")

with st.expander("All modes, all methods"):
    fmt = {c: "{:.4f}" for c in ["Exact eigen (Hz)", "Matrix iteration (Hz)", "Stodola (Hz)", "Dunkerley (Hz)", "Rayleigh (Hz)"]}
    fmt.update({c: "{:+.2e}" for c in ["MI error %", "Stodola error %", "Dunkerley error %", "Rayleigh error %"]})
    table(res["rows"], fmt)
    st.caption(model.note)
with st.expander("Influence coefficients & matrices"):
    st.markdown("**Influence coefficients [A] = [K]⁻¹**, where a_ij is the deflection at i for a unit force at j")
    st.dataframe(pd.DataFrame(res["A"], index=model.dof, columns=model.dof).style.format("{:.3e}"), width="stretch")
    c1, c2 = st.columns(2)
    c1.markdown("**[M]**")
    c1.dataframe(pd.DataFrame(model.M, index=model.dof, columns=model.dof).style.format("{:.2f}"), width="stretch")
    c2.markdown("**[K]**")
    c2.dataframe(pd.DataFrame(model.K, index=model.dof, columns=model.dof).style.format("{:.0f}"), width="stretch")
with st.expander("How the iterations converge"):
    fig = go.Figure()
    for i, h in enumerate(res["mi"][2]):
        fig.add_scatter(x=np.arange(1, len(h) + 1), y=np.array(h) / 2 / np.pi, mode="lines+markers", name=f"mode {i+1}")
    fig.update_xaxes(type="log")
    show(fig_layout(fig, "Matrix iteration (with sweeping for higher modes)", "iteration", "f (Hz)", 280))
    st.markdown("**Stodola, first iterations (mode 1)**")
    st.dataframe(pd.DataFrame(res["stodola"][2][0][:5]), hide_index=True, width="stretch")
with st.expander("Equations"):
    eq(r"([K]-\omega^2[M])\{X\}=0,\quad [D]=[A][M],\ [D]\{X\}=\tfrac{1}{\omega^2}\{X\},\quad \frac{1}{\omega_1^2}\approx\sum a_{ii}m_i\ (\text{Dunkerley})")
