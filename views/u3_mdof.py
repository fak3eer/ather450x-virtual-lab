import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import mdof
from ui import cached
from ui.anim import chain_animation, mode_shape_animation
from ui.common import eq, fig_layout, header, show, source_note, table

header("Multi-DOF scooter models — solved four ways", "UNIT III · Multi-DOF",
       "Influence coefficients · natural frequencies & mode shapes · exact eigen vs matrix iteration vs Stodola vs Dunkerley")

choice = st.segmented_control("Model", ["2-DOF quarter-scooter", "3-DOF rider–sprung–unsprung", "2-DOF pitch–bounce"],
                              default="3-DOF rider–sprung–unsprung")
choice = choice or "3-DOF rider–sprung–unsprung"
pillion = st.toggle("Pillion on board", value=False)
key = {"2-DOF quarter-scooter": "quarter", "3-DOF rider–sprung–unsprung": "chain3", "2-DOF pitch–bounce": "pitch"}[choice]
model, res = cached.mdof_compare(key, pillion)
w_ex, X_ex = res["exact"]
st.caption(model.note)

fmt = {c: "{:.4f}" for c in ["Exact eigen (Hz)", "Matrix iteration (Hz)", "Stodola (Hz)", "Dunkerley (Hz)", "Rayleigh (Hz)"]}
fmt.update({c: "{:+.4f}" for c in ["MI error %", "Stodola error %", "Dunkerley error %", "Rayleigh error %"]})
st.subheader("Natural frequencies — four methods side by side")
table(res["rows"], fmt)
st.caption("Matrix iteration and Stodola converge to the exact eigenvalues (sweeping/orthogonality gives the higher modes). "
           "Dunkerley is always a **lower bound** on ω₁ and Rayleigh (static-deflection shape) an **upper bound** — "
           "the exact value is bracketed between them.")

c1, c2 = st.columns([1.3, 1])
with c1:
    labels = [d.split(" ")[0] if key != "pitch" else d for d in model.dof]
    modes = X_ex.copy()
    if key == "pitch":
        # show front/rear axle displacements instead of (z, θ) for readability
        a_, b_ = model.extra["a"], model.extra["b"]
        T = np.array([[1, -b_], [1, a_]])
        modes = T @ X_ex
        modes /= np.max(np.abs(modes), axis=0)
        labels = ["rear axle", "front axle"]
    show(mode_shape_animation(modes, w_ex / 2 / np.pi, labels, "Animated mode shapes (exact eigenvectors)"))
with c2:
    st.markdown("**Mode-shape vectors (exact, max = 1)**")
    df = pd.DataFrame(X_ex, index=model.dof, columns=[f"Mode {i+1}" for i in range(len(w_ex))])
    st.dataframe(df.style.format("{:+.4f}"), width="stretch")
    st.markdown("**Influence (flexibility) coefficients A = K⁻¹**")
    unit = "m/N" if key != "pitch" else "mixed (m/N, rad/N·m)"
    st.dataframe(pd.DataFrame(res["A"], index=model.dof, columns=model.dof).style.format("{:.3e}"), width="stretch")
    st.caption(f"Units: {unit}. a_ij = deflection at i due to unit force at j; A is symmetric (Maxwell reciprocity).")

if key != "pitch":
    st.subheader("Free motion — start from the static-deflection shape")
    t = np.linspace(0, 3, 600)
    x0 = mdof.static_deflection_shape(res["A"], model.M) * 0.02
    X = mdof.modal_response_free(model.M, model.K, x0, t)
    show(chain_animation([X[i] for i in range(X.shape[0])], [d.split(" ")[0] for d in model.dof], scale=10.0,
                         n_frames=80, title="Animated chain (displacement × 10, undamped)"))

t1, t2, t3, t4 = st.tabs(["Matrix iteration", "Stodola", "Dunkerley", "Equations & matrices"])
with t1:
    hist = res["mi"][2]
    fig = go.Figure()
    for i, h in enumerate(hist):
        fig.add_scatter(x=np.arange(1, len(h) + 1), y=np.array(h) / 2 / np.pi, mode="lines+markers", name=f"Mode {i+1}")
        fig.add_hline(y=w_ex[i] / 2 / np.pi, line_dash="dot", line_color="#999")
    fig.update_xaxes(type="log")
    show(fig_layout(fig, "Matrix-iteration convergence (dashed = exact)", "iteration", "f (Hz)", 330))
    st.markdown("Iterate **x ← D x** with the dynamical matrix **D = A M**; the ratio converges to 1/ω₁². For mode 2 "
                "the sweeping matrix **S = I − x₁x₁ᵀM / (x₁ᵀMx₁)** removes mode 1 from every trial vector.")
with t2:
    tables = res["stodola"][2]
    m_sel = st.radio("Mode", list(range(1, len(tables) + 1)), horizontal=True, format_func=lambda i: f"Mode {i}")
    rows = tables[m_sel - 1][:8]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Tabular Stodola: assume deflection → inertia loads m·x (per unit ω²) → deflections y = A·(m x) → "
               "station estimates ω² = x/y → normalise y and repeat. Mode 2 is purged of mode 1 by orthogonality.")
with t3:
    A = res["A"]
    mvec = np.diag(model.M)
    rows = [{"DOF": d, "m_i": mvec[i], "a_ii": A[i, i], "a_ii·m_i (s²)": A[i, i] * mvec[i]} for i, d in enumerate(model.dof)]
    table(rows, {"m_i": "{:.3f}", "a_ii": "{:.3e}", "a_ii·m_i (s²)": "{:.4e}"})
    st.markdown(f"Σ a_ii m_i = {np.sum(np.diag(A)*mvec):.4e} s² → ω₁ ≈ **{res['dunkerley']:.3f} rad/s** "
                f"({res['dunkerley']/2/np.pi:.3f} Hz) vs exact {w_ex[0]/2/np.pi:.3f} Hz.")
    st.caption("Dunkerley ignores the higher-mode terms in the trace identity Σ 1/ω_i² = Σ a_ii m_i, so it "
               "under-estimates ω₁; the error is small when ω₂ ≫ ω₁ (quarter model) and larger when modes are close (pitch–bounce).")
with t4:
    eq(r"[M]\{\ddot x\}+[K]\{x\}=0,\quad ([K]-\omega^2[M])\{X\}=0,\quad [A]=[K]^{-1},\quad [D]=[A][M],\quad [D]\{X\}=\frac{1}{\omega^2}\{X\}")
    eq(r"\text{Dunkerley: }\frac{1}{\omega_1^2}\approx\sum_i a_{ii}m_i,\qquad \text{Rayleigh: }\omega^2\le\frac{\{x\}^T[K]\{x\}}{\{x\}^T[M]\{x\}}")
    eq(r"\text{Pitch–bounce: }\begin{bmatrix}m&0\\0&I_y\end{bmatrix}\begin{Bmatrix}\ddot z\\ \ddot\theta\end{Bmatrix}+\begin{bmatrix}k_f+k_r&k_fa-k_rb\\k_fa-k_rb&k_fa^2+k_rb^2\end{bmatrix}\begin{Bmatrix}z\\ \theta\end{Bmatrix}=0",
       "z: bounce at CG, θ: pitch (nose-up +), a/b: CG to front/rear axle, k_f/k_r: suspension and tyre in series.")
    st.markdown("**[M]**")
    st.dataframe(pd.DataFrame(model.M, index=model.dof, columns=model.dof).style.format("{:.3f}"), width="stretch")
    st.markdown("**[K]**")
    st.dataframe(pd.DataFrame(model.K, index=model.dof, columns=model.dof).style.format("{:.1f}"), width="stretch")
source_note("Masses/stiffnesses: Assumptions page. Rider: 75 % of 70 kg reacts at the rear corner on a seat+body spring (4.5 Hz).")
