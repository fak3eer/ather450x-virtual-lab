import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import forced, sdof
from core import params as prm
from ui.common import eq, fig_layout, header, show, source_note, table

header("Forced vibration & vibration isolation", "UNIT II · Forced SDOF",
       "Harmonic excitation · rotating unbalance · base excitation from the road · transmissibility")

m_s, m_u = prm.rear_corner_masses()
k_eq = sdof.k_series(prm.v("k_susp_r"), prm.v("k_tyre_r"))
wn = sdof.omega_n(k_eq, m_s)
z0 = sdof.damping_ratio(prm.v("c_susp_r"), k_eq, m_s)

st.subheader("Where does the 450X operate on the isolation chart?")
a, b = st.columns([1, 1.6])
with a:
    lam = st.slider("Road wavelength λ (m)", 1.0, 20.0, 4.5, 0.5,
                    help="Bengaluru white-topped concrete roads have transverse joints every few metres; "
                         "4.5 m is a representative joint spacing (assumption)")
    speed = st.slider("Riding speed (km/h)", 5, 90, 30, 1)
    zeta = st.slider("Damping ratio ζ", 0.05, 1.0, round(float(z0), 2), 0.01)
    f_exc = speed / 3.6 / lam
    r_op = 2 * np.pi * f_exc / wn
    TR = float(forced.transmissibility(r_op, zeta))
    v_res = wn / (2 * np.pi) * lam * 3.6
    st.metric("Excitation frequency f = v/λ", f"{f_exc:.2f} Hz")
    st.metric("Frequency ratio r = ω/ωₙ", f"{r_op:.2f}")
    st.metric("Transmissibility TR", f"{TR:.2f}", "isolating" if r_op > np.sqrt(2) else "amplifying",
              delta_color="normal" if r_op > np.sqrt(2) else "inverse")
    st.caption(f"Resonance (r = 1) on this road occurs at **{v_res:.0f} km/h**; isolation starts above "
               f"**{v_res*np.sqrt(2):.0f} km/h**.")
with b:
    r = np.linspace(0.01, 5, 600)
    fig = go.Figure()
    for zz in [0.05, 0.1, 0.25, 0.5, 1.0]:
        fig.add_scatter(x=r, y=forced.transmissibility(r, zz), name=f"ζ = {zz}", line=dict(width=1.3))
    fig.add_scatter(x=r, y=forced.transmissibility(r, zeta), name=f"450X ζ = {zeta:.2f}", line=dict(width=3.5, color="#0B6E4F"))
    sp = np.arange(10, 91, 10)
    rs = 2 * np.pi * (sp / 3.6 / lam) / wn
    fig.add_scatter(x=rs, y=forced.transmissibility(rs, zeta), mode="markers+text", text=[f"{s}" for s in sp],
                    textposition="top right", marker=dict(size=7, color="#E07A1F"), name="speed marks (km/h)")
    fig.add_scatter(x=[r_op], y=[TR], mode="markers", marker=dict(size=16, color="#B23A48", symbol="star"),
                    name=f"operating point @ {speed} km/h")
    fig.add_vline(x=np.sqrt(2), line_dash="dash", line_color="#666", annotation_text="r = √2", annotation_position="top")
    fig.update_yaxes(type="log", range=[-1.3, 1.1])
    fig_layout(fig, "Transmissibility (base excitation) with the 450X operating point", "r = ω/ωₙ", "TR = X/Y", 430)
    show(fig)
source_note("ωₙ from the rear-corner model (spring + tyre in series), rider only. The joint spacing λ is an assumption.")

t1, t2, t3 = st.tabs(["Harmonic excitation", "Rotating unbalance (rear wheel)", "Base excitation — time domain"])

with t1:
    a, b = st.columns([1, 1.5])
    with a:
        F0 = st.slider("Force amplitude F₀ (N)", 10.0, 500.0, 100.0, 10.0)
        rr = st.slider("Frequency ratio r", 0.1, 3.0, 1.3, 0.05)
        zz = st.slider("ζ ", 0.02, 1.0, round(float(z0), 2), 0.01, key="zh")
        cc = zz * sdof.c_critical(k_eq, m_s)
        Xs = forced.harmonic_amplitude(F0, k_eq, m_s, cc, rr * wn)
        st.markdown(f"Steady amplitude X = **{1000*Xs:.3f} mm**, phase φ = **{np.degrees(forced.phase(rr, zz)):.1f}°**, "
                    f"static deflection F₀/k = {1000*F0/k_eq:.3f} mm")
    with b:
        t, x = forced.forced_numeric(m_s, k_eq, cc, F0, rr * wn, 8.0)
        fig = go.Figure()
        fig.add_scatter(x=t, y=1000 * x, name="total (transient + steady)")
        fig.add_hline(y=1000 * Xs, line_dash="dot", annotation_text="closed-form X")
        fig.add_hline(y=-1000 * Xs, line_dash="dot")
        fig_layout(fig, "Response from rest (numerical) vs steady-state amplitude", "t (s)", "x (mm)", 320)
        show(fig)
    r = np.linspace(0.01, 3, 400)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for z_ in [0.05, 0.1, 0.25, 0.5, 1.0]:
            fig.add_scatter(x=r, y=forced.magnification(r, z_), name=f"ζ={z_}")
        fig.update_yaxes(range=[0, 6])
        show(fig_layout(fig, "Magnification factor X/(F₀/k)", "r", "MF", 320))
    with c2:
        fig = go.Figure()
        for z_ in [0.05, 0.1, 0.25, 0.5, 1.0]:
            fig.add_scatter(x=r, y=np.degrees(forced.phase(r, z_)), name=f"ζ={z_}")
        show(fig_layout(fig, "Phase angle φ", "r", "φ (deg)", 320))
    eq(r"m\ddot x+c\dot x+kx=F_0\cos\omega t,\quad X=\frac{F_0/k}{\sqrt{(1-r^2)^2+(2\zeta r)^2}},\quad \tan\phi=\frac{2\zeta r}{1-r^2}")

with t2:
    st.markdown("A missing 10 g balance weight on the 12-inch rear rim rotates at wheel speed and shakes the "
                "**unsprung mass** on the tyre spring. Its resonance (wheel hop) is near the top speed of the 450X.")
    a, b = st.columns([1, 1.5])
    with a:
        me = st.slider("Unbalance m·e (g·mm)", 200.0, 4000.0, prm.v("wheel_unbalance") * 1e6, 100.0) / 1e6
        zu = st.slider("Wheel-hop damping ratio ζ", 0.05, 0.6, 0.27, 0.01)
        k_hop = prm.v("k_tyre_r") + prm.v("k_susp_r")
        w_hop = sdof.omega_n(k_hop, m_u)
        c_hop = zu * sdof.c_critical(k_hop, m_u)
        v_hop = w_hop / (2 * np.pi) * 2 * np.pi * prm.R_ROLL * 3.6
        st.metric("Wheel-hop frequency", f"{w_hop/2/np.pi:.1f} Hz")
        st.metric("Speed where wheel rotation = hop frequency", f"{v_hop:.0f} km/h")
    with b:
        v = np.linspace(5, 120, 400)
        w = v / 3.6 / prm.R_ROLL
        X = forced.unbalance_amplitude(me, m_u, k_hop, c_hop, w)
        fig = go.Figure()
        fig.add_scatter(x=v, y=1e6 * X, name="hub amplitude X (µm)")
        fig.add_vline(x=prm.v("top_speed"), line_dash="dash", annotation_text="450X top speed")
        fig_layout(fig, "Rear-hub vibration from wheel unbalance vs speed", "Speed (km/h)", "X (µm)", 330)
        show(fig)
    rr = np.linspace(0, 4, 300)
    fig = go.Figure()
    for z_ in [0.05, 0.1, 0.25, 0.5, 1.0]:
        fig.add_scatter(x=rr, y=rr ** 2 * forced.magnification(rr, z_), name=f"ζ={z_}")
    fig.update_yaxes(range=[0, 5])
    show(fig_layout(fig, "Non-dimensional unbalance response MX/(m e)", "r", "MX/(me)", 300))
    eq(r"M\ddot x+c\dot x+kx=m e\,\omega^2\sin\omega t,\quad \frac{MX}{me}=\frac{r^2}{\sqrt{(1-r^2)^2+(2\zeta r)^2}}",
       "M: vibrating mass (unsprung 15 kg), m e: unbalance (kg·m), ω: wheel angular speed = v / R_roll. → 1 as r → ∞.")
    source_note(f"R_roll = {prm.R_ROLL*1000:.1f} mm from 100/80-12 tyre geometry × 0.97; unbalance 10 g × 150 mm assumed.")

with t3:
    a, b = st.columns([1, 1.5])
    with a:
        Y = st.slider("Road amplitude Y (mm)", 1.0, 20.0, 5.0, 0.5) / 1000
        r3 = st.slider("r = ω/ωₙ ", 0.2, 4.0, 2.0, 0.05)
        z3 = st.slider("ζ  ", 0.05, 1.0, round(float(z0), 2), 0.01, key="zb")
        c3 = z3 * sdof.c_critical(k_eq, m_s)
        TR3 = forced.transmissibility(r3, z3)
        st.markdown(f"TR = **{TR3:.3f}** → body amplitude **{1000*TR3*Y:.2f} mm**; "
                    f"isolation efficiency **{100*(1-TR3):.0f} %**" if TR3 < 1 else
                    f"TR = **{TR3:.3f}** → body amplitude **{1000*TR3*Y:.2f} mm** (amplified)")
    with b:
        t, x = forced.base_numeric(m_s, k_eq, c3, Y, r3 * wn, 10.0)
        fig = go.Figure()
        fig.add_scatter(x=t, y=1000 * Y * np.sin(r3 * wn * t), name="road y(t)", line=dict(dash="dot"))
        fig.add_scatter(x=t, y=1000 * x, name="body x(t)")
        fig_layout(fig, "Body vs road (numerical, from rest)", "t (s)", "mm", 330)
        show(fig)
    eq(r"m\ddot x+c(\dot x-\dot y)+k(x-y)=0,\quad TR=\frac{X}{Y}=\sqrt{\frac{1+(2\zeta r)^2}{(1-r^2)^2+(2\zeta r)^2}}",
       "Same expression gives force transmissibility F_T/F₀. Isolation (TR < 1) only for r > √2; there, less damping isolates better.")
    table([{"Region": "r < √2", "TR": "> 1 (amplification)", "Effect of more damping": "reduces TR (good)"},
           {"Region": "r = 1", "TR": "≈ 1/(2ζ)", "Effect of more damping": "strongly reduces peak"},
           {"Region": "r > √2", "TR": "< 1 (isolation)", "Effect of more damping": "increases TR (bad)"}])
