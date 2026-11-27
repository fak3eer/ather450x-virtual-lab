import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import params as prm
from core import sdof
from ui.anim import chain_animation
from ui.common import cards, eq, fig_layout, header, show, study, table

header("Free vibration", "Unit I · Free SDOF",
       "The rear corner of the 450X as a mass on a spring and damper: how fast it bounces and how quickly that dies out.")

m_s, _ = prm.rear_corner_masses()
k_s, k_t, c = prm.v("k_susp_r"), prm.v("k_tyre_r"), prm.v("c_susp_r")
k_eq = sdof.k_series(k_s, k_t)
z0 = sdof.damping_ratio(c, k_eq, m_s)
cards([
    {"label": "Natural frequency", "value": f"{sdof.f_n(k_eq, m_s):.2f}", "unit": "Hz", "pill": "inside 1–2.5 Hz comfort band", "tone": "good"},
    {"label": "Damping ratio ζ", "value": f"{z0:.2f}", "pill": sdof.damping_regime(z0), "tone": "neutral",
     "note": f"{100*sdof.energy_loss_per_cycle_fraction(z0):.0f} % of energy lost per cycle"},
    {"label": "Static sag", "value": f"{1000*m_s*prm.G/k_s:.0f}", "unit": "mm", "note": f"{m_s:.0f} kg on the rear spring"},
])

s = study(["Natural frequency", "Damping", "Log decrement & energy", "Spring mass"], "u1")
mm, kk = m_s, k_s

if s == "Natural frequency":
    a, b = st.columns([1, 2])
    with a:
        ks = st.slider("Spring rate k_s (kN/m)", 8.0, 40.0, k_s / 1e3, 0.5) * 1e3
        kt = st.slider("Tyre stiffness k_t (kN/m)", 80.0, 250.0, k_t / 1e3, 5.0) * 1e3
        keq = sdof.k_series(ks, kt)
        st.metric("fₙ (spring + tyre in series)", f"{sdof.f_n(keq, mm):.2f} Hz",
                  f"{sdof.f_n(keq, mm) - sdof.f_n(ks, mm):+.2f} Hz vs spring alone", delta_color="off")
    with b:
        kk_ = np.linspace(8e3, 40e3, 100)
        fig = go.Figure()
        fig.add_hrect(y0=1.0, y1=2.5, fillcolor="#E3F4EC", opacity=0.7, line_width=0, layer="below")
        fig.add_scatter(x=kk_ / 1e3, y=[sdof.f_n(sdof.k_series(k, kt), mm) for k in kk_], name="spring + tyre", line=dict(width=3))
        fig.add_scatter(x=kk_ / 1e3, y=[sdof.f_n(k, mm) for k in kk_], name="spring only", line=dict(dash="dot"))
        fig.add_scatter(x=[ks / 1e3], y=[sdof.f_n(keq, mm)], mode="markers", marker=dict(size=13, color="#E07A1F"), name="your setting")
        show(fig_layout(fig, "Stiffer spring → higher bounce frequency (green = comfort band)", "k_s (kN/m)", "fₙ (Hz)", 340))
    with st.expander("Details: series & parallel springs"):
        eq(r"\omega_n=\sqrt{k/m},\qquad \frac{1}{k_{eq}}=\frac{1}{k_s}+\frac{1}{k_t}\ (\text{series}),\qquad k_{eq}=k_1+k_2\ (\text{parallel})")
        st.markdown(f"The tyre and the spring carry the same force, so they act **in series**. The two front-fork legs share the "
                    f"deflection, so they act **in parallel**: 2 × {prm.v('k_susp_f')/2e3:.0f} = {prm.v('k_susp_f')/1e3:.0f} kN/m.")

elif s == "Damping":
    a, b = st.columns([1, 2])
    with a:
        zeta = st.slider("Damping ratio ζ", 0.0, 2.5, round(float(z0), 2), 0.01)
        st.markdown(f"**{sdof.damping_regime(zeta)}**")
        st.caption("ζ < 1 oscillates · ζ = 1 returns fastest without overshoot · ζ > 1 creeps back")
    cc = sdof.c_critical(kk, mm)
    tt = np.linspace(0, 3, 600)
    xs = sdof.free_response(tt, mm, kk, zeta * cc, 0.02, 0.0)
    with b:
        fig = go.Figure()
        for lab, zz in [("ζ = 0.2", 0.2), ("ζ = 1", 1.0), ("ζ = 2", 2.0)]:
            fig.add_scatter(x=tt, y=1000 * sdof.free_response(tt, mm, kk, zz * cc, 0.02, 0.0), name=lab,
                            line=dict(width=1.2, dash="dot"))
        fig.add_scatter(x=tt, y=1000 * xs, name=f"your ζ = {zeta:.2f}", line=dict(width=3.5, color="#0B6E4F"))
        show(fig_layout(fig, "Released from 20 mm", "t (s)", "x (mm)", 320))
    with st.expander("Watch it move"):
        show(chain_animation([xs], ["rear corner"], scale=8.0, n_frames=60, height=360))
    with st.expander("Details: equations"):
        eq(r"m\ddot x+c\dot x+kx=0,\quad \zeta=\frac{c}{2\sqrt{km}},\quad x=e^{-\zeta\omega_nt}\left[x_0\cos\omega_dt+\frac{\dot x_0+\zeta\omega_nx_0}{\omega_d}\sin\omega_dt\right]")
        st.caption("Critical: x = (x₀ + (ẋ₀ + ωₙx₀)t)e^(−ωₙt). Over-damped: x = C₁e^(s₁t) + C₂e^(s₂t). Fork-seal friction adds "
                   "Coulomb damping, where the amplitude falls by 4F/k each cycle.")

elif s == "Log decrement & energy":
    zz = st.slider("Damping ratio ζ", 0.02, 0.6, round(float(z0), 2), 0.01, key="zld")
    tt = np.linspace(0, 4, 8001)
    x, vv = sdof.numeric_free_response(tt, mm, kk, zz * sdof.c_critical(kk, mm), 0.02, 0.0)
    delta, idx = sdof.log_decrement_from_signal(tt, x)
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_scatter(x=tt, y=1000 * x, name="x(t)")
        fig.add_scatter(x=tt[idx], y=1000 * x[idx], mode="markers", name="peaks", marker=dict(size=9, color="#E07A1F"))
        show(fig_layout(fig, f"Measured δ = {delta:.3f} → ζ = {sdof.zeta_from_log_decrement(delta):.3f}", "t (s)", "x (mm)", 300))
    with b:
        E = sdof.energy(mm, kk, x, vv)
        fig = go.Figure(go.Scatter(x=tt, y=E, fill="tozeroy", line=dict(color="#2F5DA8")))
        show(fig_layout(fig, f"Energy: {100*sdof.energy_loss_per_cycle_fraction(zz):.0f} % lost per cycle", "t (s)", "E (J)", 300, legend_top=False))
    with st.expander("Details"):
        eq(r"\delta=\ln\frac{x_n}{x_{n+1}}=\frac{2\pi\zeta}{\sqrt{1-\zeta^2}},\qquad \zeta=\frac{\delta}{\sqrt{4\pi^2+\delta^2}},\qquad \frac{\Delta E}{E}=1-e^{-2\delta}")
        table([{"Peak": i + 1, "t (s)": tt[j], "x (mm)": 1000 * x[j]} for i, j in enumerate(idx[:5])], {"t (s)": "{:.3f}", "x (mm)": "{:.3f}"})

else:
    a, b = st.columns([1, 2])
    with a:
        msp = st.slider("Spring coil mass m_sp (kg)", 0.0, 20.0, 0.6, 0.1)
        w_ray, w_ex = sdof.rayleigh_spring_mass(kk, mm, msp), sdof.exact_spring_mass(kk, mm, msp)
        st.metric("fₙ, Rayleigh (m + m_sp/3)", f"{w_ray/2/np.pi:.3f} Hz", f"{100*(w_ray-w_ex)/w_ex:+.3f} % vs exact", delta_color="off")
        st.caption("A real monoshock spring weighs about 0.5 kg, so the effect is tiny. Slide up to see when it starts to matter.")
    with b:
        r = np.linspace(0.001, 2.0, 120)
        fig = go.Figure()
        fig.add_scatter(x=r, y=[sdof.exact_spring_mass(1, 1, x) for x in r], name="exact", line=dict(width=3))
        fig.add_scatter(x=r, y=[sdof.rayleigh_spring_mass(1, 1, x) for x in r], name="Rayleigh", line=dict(dash="dash"))
        show(fig_layout(fig, "Rayleigh's ⅓ rule is accurate up to m_sp ≈ m", "m_sp / m", "ωₙ / √(k/m)", 300))
    with st.expander("Details"):
        eq(r"T_{spring}=\tfrac12\frac{m_{sp}}{3}\dot x^2\Rightarrow\omega_n=\sqrt{\frac{k}{m+m_{sp}/3}};\quad\text{exact: }\beta\tan\beta=\frac{m_{sp}}{m},\ \omega=\beta\sqrt{k/m_{sp}}")
