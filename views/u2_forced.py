import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import forced, sdof
from core import params as prm
from ui.common import cards, eq, fig_layout, header, show, study

header("Forced vibration", "Unit II · Forced SDOF",
       "Road bumps, a harmonic force and an unbalanced wheel all shake the scooter. When does the suspension help?")

m_s, m_u = prm.rear_corner_masses()
k_eq = sdof.k_series(prm.v("k_susp_r"), prm.v("k_tyre_r"))
wn = sdof.omega_n(k_eq, m_s)
z0 = sdof.damping_ratio(prm.v("c_susp_r"), k_eq, m_s)
LAM = 4.5  # m, representative joint spacing on white-topped concrete roads (assumption)
v_res = wn / (2 * np.pi) * LAM * 3.6

s = study(["Road isolation", "Harmonic force", "Wheel unbalance"], "u2")

if s == "Road isolation":
    cards([
        {"label": "Resonance on a 4.5 m joint spacing", "value": f"{v_res:.0f}", "unit": "km/h", "pill": "body bounces most", "tone": "bad"},
        {"label": "Isolation starts above", "value": f"{v_res*np.sqrt(2):.0f}", "unit": "km/h", "pill": "TR < 1", "tone": "good"},
    ])
    a, b = st.columns([1, 2])
    with a:
        speed = st.slider("Speed (km/h)", 5, 90, 30)
        lam = st.slider("Joint spacing λ (m)", 1.0, 20.0, LAM, 0.5)
        zeta = st.slider("Damping ratio ζ", 0.05, 1.0, round(float(z0), 2), 0.01)
        r_op = 2 * np.pi * speed / 3.6 / lam / wn
        TR = float(forced.transmissibility(r_op, zeta))
        st.metric("Transmissibility", f"{TR:.2f}", "isolating" if TR < 1 else "amplifying",
                  delta_color="normal" if TR < 1 else "inverse")
    with b:
        r = np.linspace(0.01, 5, 600)
        fig = go.Figure()
        fig.add_vrect(x0=np.sqrt(2), x1=5, fillcolor="#E3F4EC", opacity=0.6, line_width=0, layer="below")
        fig.add_scatter(x=r, y=forced.transmissibility(r, zeta), name="450X", line=dict(width=3, color="#0B6E4F"))
        sp = np.arange(10, 91, 20)
        rs = 2 * np.pi * (sp / 3.6 / lam) / wn
        fig.add_scatter(x=rs, y=forced.transmissibility(rs, zeta), mode="markers+text", text=[f"{x} km/h" for x in sp],
                        textposition="top right", marker=dict(size=6, color="#8A8A8A"), name="speeds")
        fig.add_scatter(x=[r_op], y=[TR], mode="markers", marker=dict(size=16, color="#E07A1F", symbol="star"), name="you")
        fig.update_yaxes(type="log", range=[-1.3, 1.1])
        fig.update_xaxes(range=[0, 5])
        fig_layout(fig, "Green zone = suspension isolates the rider", "frequency ratio r = ω/ωₙ", "TR = body / road", 360)
        fig.update_layout(showlegend=False)
        show(fig)
    with st.expander("Details"):
        eq(r"TR=\frac{X}{Y}=\sqrt{\frac{1+(2\zeta r)^2}{(1-r^2)^2+(2\zeta r)^2}},\qquad f=\frac{v}{\lambda}")
        st.markdown("Below r = √2 the suspension amplifies road input, and more damping helps. Above r = √2 it isolates, and "
                    "*less* damping isolates better. The joint spacing is an assumption, so slide it to see other roads.")

elif s == "Harmonic force":
    a, b = st.columns([1, 2])
    with a:
        F0 = st.slider("Force amplitude F₀ (N)", 10.0, 500.0, 100.0, 10.0)
        rr = st.slider("Frequency ratio r", 0.1, 3.0, 1.0, 0.05)
        zz = st.slider("Damping ratio ζ", 0.02, 1.0, round(float(z0), 2), 0.01)
        cc = zz * sdof.c_critical(k_eq, m_s)
        X = forced.harmonic_amplitude(F0, k_eq, m_s, cc, rr * wn)
        st.metric("Steady amplitude", f"{1000*X:.2f} mm", f"{X/(F0/k_eq):.2f} × static", delta_color="off")
    with b:
        r = np.linspace(0.01, 3, 400)
        fig = go.Figure()
        for z_ in [0.1, 0.25, 0.5]:
            fig.add_scatter(x=r, y=forced.magnification(r, z_), name=f"ζ = {z_}", line=dict(width=1.2, dash="dot"))
        fig.add_scatter(x=r, y=forced.magnification(r, zz), name=f"ζ = {zz:.2f}", line=dict(width=3, color="#0B6E4F"))
        fig.add_scatter(x=[rr], y=[float(forced.magnification(rr, zz))], mode="markers", marker=dict(size=13, color="#E07A1F"), name="you")
        fig.update_yaxes(range=[0, 6])
        show(fig_layout(fig, "Magnification factor peaks at resonance (r ≈ 1)", "r = ω/ωₙ", "X / (F₀/k)", 340))
    with st.expander("Details"):
        eq(r"m\ddot x+c\dot x+kx=F_0\cos\omega t,\quad X=\frac{F_0/k}{\sqrt{(1-r^2)^2+(2\zeta r)^2}},\quad \tan\phi=\frac{2\zeta r}{1-r^2}")
        t, x = forced.forced_numeric(m_s, k_eq, cc, F0, rr * wn, 8.0)
        fig = go.Figure(go.Scatter(x=t, y=1000 * x))
        fig.add_hline(y=1000 * X, line_dash="dot")
        show(fig_layout(fig, "Numerical solution from rest settles to the closed-form amplitude", "t (s)", "x (mm)", 260, legend_top=False))

else:
    k_hop = prm.v("k_tyre_r") + prm.v("k_susp_r")
    w_hop = sdof.omega_n(k_hop, m_u)
    v_hop = w_hop * prm.R_ROLL * 3.6
    cards([
        {"label": "Wheel-hop frequency", "value": f"{w_hop/2/np.pi:.1f}", "unit": "Hz"},
        {"label": "Wheel unbalance resonates at", "value": f"{v_hop:.0f}", "unit": "km/h", "pill": "near top speed", "tone": "warn",
         "note": "a missing 10 g balance weight shakes the rear hub"},
    ])
    a, b = st.columns([1, 2])
    with a:
        me = st.slider("Unbalance m·e (g·mm)", 200.0, 4000.0, prm.v("wheel_unbalance") * 1e6, 100.0) / 1e6
        zu = st.slider("Wheel-hop damping ζ", 0.05, 0.6, 0.27, 0.01)
    with b:
        v = np.linspace(5, 120, 400)
        X = forced.unbalance_amplitude(me, m_u, k_hop, zu * sdof.c_critical(k_hop, m_u), v / 3.6 / prm.R_ROLL)
        fig = go.Figure(go.Scatter(x=v, y=1e6 * X, line=dict(width=3, color="#0B6E4F")))
        fig.add_vline(x=prm.v("top_speed"), line_dash="dash", annotation_text="450X top speed")
        show(fig_layout(fig, "Rear-hub vibration from wheel unbalance", "Speed (km/h)", "X (µm)", 320, legend_top=False))
    with st.expander("Details"):
        eq(r"M\ddot x+c\dot x+kx=me\,\omega^2\sin\omega t,\qquad \frac{MX}{me}=\frac{r^2}{\sqrt{(1-r^2)^2+(2\zeta r)^2}}")
        st.caption(f"M = unsprung mass {m_u:.0f} kg, ω = v / R_roll (R_roll = {prm.R_ROLL*1000:.0f} mm from the 100/80-12 tyre).")
