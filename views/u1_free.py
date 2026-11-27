import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import params as prm
from core import sdof
from ui.anim import chain_animation
from ui.common import eq, fig_layout, header, show, source_note, table

header("Free vibration of the Ather 450X rear suspension", "UNIT I · Free SDOF",
       "Undamped & damped free vibration · springs in series & parallel · effect of spring mass · "
       "log decrement & energy")

pillion = st.toggle("Pillion on board", value=False, help="Adds 60 kg and shifts load rearwards")
m_s, m_u = prm.rear_corner_masses(pillion)
k_s, k_t, c = prm.v("k_susp_r"), prm.v("k_tyre_r"), prm.v("c_susp_r")
k_eq = sdof.k_series(k_s, k_t)
wn = sdof.omega_n(k_eq, m_s)
z = sdof.damping_ratio(c, k_eq, m_s)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sprung mass on rear spring", f"{m_s:.1f} kg")
c2.metric("Natural frequency fₙ", f"{wn/2/np.pi:.2f} Hz", help="spring + tyre in series")
c3.metric("Damping ratio ζ", f"{z:.2f}", sdof.damping_regime(z), delta_color="off")
c4.metric("Static sag", f"{1000*m_s*prm.G/k_s:.0f} mm", help="Spring compression under static load")
st.caption("Results first: the rear corner of a 450X with one rider bounces at ≈ 2 Hz — inside the 1–2.5 Hz band "
           "that two-wheeler designers target for comfort. Explore why below.")

t1, t2, t3, t4, t5 = st.tabs(["1 · Natural frequency & springs", "2 · Effect of spring mass", "3 · Damping regimes",
                              "4 · Log decrement & energy", "Concepts & classification"])

with t1:
    a, b = st.columns([1, 1.3])
    with a:
        ks = st.slider("Rear spring wheel-rate k_s (kN/m)", 8.0, 40.0, k_s / 1e3, 0.5) * 1e3
        kt = st.slider("Rear tyre radial stiffness k_t (kN/m)", 80.0, 250.0, k_t / 1e3, 5.0) * 1e3
        mm = st.slider("Sprung mass m (kg)", 50.0, 160.0, float(round(m_s, 1)), 0.5)
        keq = sdof.k_series(ks, kt)
        st.markdown(f"**Series (spring → tyre):** k_eq = {keq/1e3:.2f} kN/m")
        st.markdown(f"fₙ (spring only) = **{sdof.f_n(ks, mm):.3f} Hz**  \nfₙ (spring + tyre) = **{sdof.f_n(keq, mm):.3f} Hz**")
        kf_leg = prm.v("k_susp_f") / 2
        st.markdown(f"**Parallel (front fork):** two legs of {kf_leg/1e3:.1f} kN/m each → "
                    f"k = {sdof.k_parallel(kf_leg, kf_leg)/1e3:.1f} kN/m; "
                    f"front fₙ ≈ {sdof.f_n(sdof.k_series(prm.v('k_susp_f'), prm.v('k_tyre_f')), prm.front_corner_masses(pillion)[0]):.2f} Hz")
    with b:
        kk = np.linspace(8e3, 40e3, 100)
        fig = go.Figure()
        fig.add_scatter(x=kk / 1e3, y=[sdof.f_n(k, mm) for k in kk], name="spring only")
        fig.add_scatter(x=kk / 1e3, y=[sdof.f_n(sdof.k_series(k, kt), mm) for k in kk], name="spring + tyre (series)")
        fig.add_hrect(y0=1.0, y1=2.5, fillcolor="#0B6E4F", opacity=0.07, line_width=0,
                      annotation_text="comfort band for two-wheelers", annotation_position="top left")
        fig.add_vline(x=ks / 1e3, line_dash="dash", line_color="#999")
        fig_layout(fig, "Natural frequency vs spring rate", "k_s (kN/m)", "fₙ (Hz)", 360)
        show(fig)
    eq(r"\omega_n=\sqrt{\frac{k}{m}},\quad \frac{1}{k_{eq}}=\frac{1}{k_s}+\frac{1}{k_t}\ \text{(series)},\quad k_{eq}=k_1+k_2\ \text{(parallel)}",
       "k: stiffness (N/m), m: sprung mass (kg), ωₙ: natural frequency (rad/s), fₙ = ωₙ/2π (Hz).")
    source_note("k_s, k_t are assumptions (Cossalter ranges); masses from Ather kerb mass + 70 kg rider, 58 % rear load share.")

with t2:
    a, b = st.columns([1, 1.3])
    with a:
        ms_spring = st.slider("Mass of the coil spring m_sp (kg)", 0.0, 20.0, 0.6, 0.1,
                              help="A real monoshock spring is ≈ 0.4–0.8 kg; push it up to see the effect")
        w_plain = sdof.omega_n(ks, mm)
        w_ray = sdof.rayleigh_spring_mass(ks, mm, ms_spring)
        w_ex = sdof.exact_spring_mass(ks, mm, ms_spring)
        table([{"Model": "Massless spring", "fₙ (Hz)": w_plain / 2 / np.pi},
               {"Model": "Rayleigh: m + m_sp/3", "fₙ (Hz)": w_ray / 2 / np.pi},
               {"Model": "Exact (wave in uniform spring)", "fₙ (Hz)": w_ex / 2 / np.pi}], {"fₙ (Hz)": "{:.4f}"})
        st.caption(f"Rayleigh error vs exact: {100*(w_ray-w_ex)/w_ex:+.4f} %")
    with b:
        r = np.linspace(0.001, 2.0, 120)
        fig = go.Figure()
        fig.add_scatter(x=r, y=[sdof.rayleigh_spring_mass(1, 1, x) for x in r], name="Rayleigh")
        fig.add_scatter(x=r, y=[sdof.exact_spring_mass(1, 1, x) for x in r], name="Exact", line=dict(dash="dash"))
        fig.add_scatter(x=r, y=np.ones_like(r), name="massless spring", line=dict(dash="dot"))
        fig_layout(fig, "Normalised ωₙ/√(k/m) vs spring-to-mass ratio", "m_sp / m", "ωₙ / √(k/m)", 340)
        show(fig)
    eq(r"T_{spring}=\tfrac12\int_0^l \frac{m_{sp}}{l}\left(\frac{y}{l}\dot x\right)^2 dy=\tfrac12\frac{m_{sp}}{3}\dot x^2\ \Rightarrow\ \omega_n=\sqrt{\frac{k}{m+m_{sp}/3}}",
       "Exact: β tan β = m_sp/m, ω = β √(k/m_sp). Rayleigh is within 0.5 % up to m_sp/m = 1.")

with t3:
    a, b = st.columns([1, 1.4])
    with a:
        zeta = st.slider("Damping ratio ζ", 0.0, 3.0, round(float(z), 2), 0.01)
        x0 = st.slider("Initial displacement x₀ (mm)", 5.0, 50.0, 20.0, 1.0) / 1000
        v0 = st.slider("Initial velocity ẋ₀ (m/s)", -1.0, 1.0, 0.0, 0.05)
        cc = sdof.c_critical(prm.v("k_susp_r"), mm)
        st.markdown(f"c = ζ·c_c = **{zeta*cc:.0f} N·s/m** (c_c = {cc:.0f} N·s/m) → **{sdof.damping_regime(zeta)}**")
    tt = np.linspace(0, 3, 600)
    kk_ = prm.v("k_susp_r")
    with b:
        fig = go.Figure()
        for lab, zz in [("ζ = 0.2 (under)", 0.2), ("ζ = 1 (critical)", 1.0), ("ζ = 2 (over)", 2.0), (f"your ζ = {zeta:.2f}", zeta)]:
            fig.add_scatter(x=tt, y=1000 * sdof.free_response(tt, mm, kk_, zz * cc, x0, v0), name=lab,
                            line=dict(width=3 if lab.startswith("your") else 1.6, dash=None if lab.startswith("your") else "dot"))
        fig_layout(fig, "Free response of the rear corner", "t (s)", "x (mm)", 360)
        show(fig)
    xs = sdof.free_response(tt, mm, kk_, zeta * cc, x0, v0)
    st.plotly_chart(chain_animation([xs], ["sprung mass"], scale=8.0, n_frames=60,
                                    title="Animated motion (displacement × 8)"), width="stretch")
    eq(r"m\ddot x+c\dot x+kx=0,\quad \zeta=\frac{c}{2\sqrt{km}},\quad x(t)=e^{-\zeta\omega_n t}\left[x_0\cos\omega_d t+\frac{\dot x_0+\zeta\omega_n x_0}{\omega_d}\sin\omega_d t\right],\ \omega_d=\omega_n\sqrt{1-\zeta^2}",
       "Critical (ζ=1): x=(x₀+(ẋ₀+ωₙx₀)t)e^{−ωₙt}. Over-damped (ζ>1): x=C₁e^{s₁t}+C₂e^{s₂t}, s₁,₂=(−ζ±√(ζ²−1))ωₙ.")

with t4:
    zz = st.slider("ζ for this study", 0.02, 0.6, round(float(z), 2), 0.01, key="zld")
    T = 4.0
    tt = np.linspace(0, T, 8001)
    cc2 = zz * sdof.c_critical(kk_, mm)
    x, vv = sdof.numeric_free_response(tt, mm, kk_, cc2, 0.02, 0.0)
    delta, idx = sdof.log_decrement_from_signal(tt, x)
    a, b = st.columns([1.4, 1])
    with a:
        fig = go.Figure()
        fig.add_scatter(x=tt, y=1000 * x, name="x(t)")
        fig.add_scatter(x=tt[idx], y=1000 * x[idx], mode="markers", name="peaks", marker=dict(size=9))
        env = 0.02 * np.exp(-zz * np.sqrt(kk_ / mm) * tt)
        fig.add_scatter(x=tt, y=1000 * env, name="envelope e^(−ζωₙt)", line=dict(dash="dot"))
        fig_layout(fig, "Decay record (numerical ODE, DOP853)", "t (s)", "x (mm)", 340)
        show(fig)
    with b:
        rows = [{"Peak n": i + 1, "t (s)": tt[j], "x_n (mm)": 1000 * x[j]} for i, j in enumerate(idx[:6])]
        table(rows, {"t (s)": "{:.3f}", "x_n (mm)": "{:.3f}"})
        if np.isfinite(delta):
            st.markdown(f"δ = ln(x₁/x₂) = **{delta:.4f}** → ζ = δ/√(4π²+δ²) = **{sdof.zeta_from_log_decrement(delta):.4f}** "
                        f"(input {zz:.4f})")
    E = sdof.energy(mm, kk_, x, vv)
    fig = go.Figure()
    fig.add_scatter(x=tt, y=0.5 * mm * vv ** 2, name="kinetic", line=dict(width=1))
    fig.add_scatter(x=tt, y=0.5 * kk_ * x ** 2, name="potential", line=dict(width=1))
    fig.add_scatter(x=tt, y=E, name="total", line=dict(width=3))
    fig_layout(fig, f"Vibration energy — {100*sdof.energy_loss_per_cycle_fraction(zz):.1f} % lost per cycle", "t (s)", "Energy (J)", 320)
    show(fig)
    eq(r"\delta=\ln\frac{x_n}{x_{n+1}}=\frac{2\pi\zeta}{\sqrt{1-\zeta^2}},\qquad \frac{\Delta E}{E}=1-e^{-2\delta}\approx 2\delta",
       "δ: logarithmic decrement; ΔE/E: fraction of vibration energy dissipated per cycle by the damper.")

with t5:
    st.markdown("""
**Why study vibration on a scooter?** Ride comfort (ISO 2631), rider fatigue and health on long delivery shifts,
road-holding (tyre-load fluctuation), component fatigue (frame, battery mounts, motor bearings) and noise radiated by vibrating panels.
""")
    table([
        {"Classification": "Free vs forced", "Ather 450X example": "Bounce after a hump (free) · road roughness at constant speed (forced)"},
        {"Classification": "Undamped vs damped", "Ather 450X example": "Spring alone vs monoshock with hydraulic damper"},
        {"Classification": "Linear vs non-linear", "Ather 450X example": "Linearised wheel rate vs progressive spring / bump-stop"},
        {"Classification": "Deterministic vs random", "Ather 450X example": "Speed hump (deterministic) · ISO 8608 road (random)"},
        {"Classification": "Discrete vs continuous", "Ather 450X example": "Lumped mass models vs motor shaft / plates (Labs 1–3)"},
        {"Classification": "Viscous / Coulomb / hysteretic damping", "Ather 450X example": "Shock oil · fork-seal friction · tyre rubber"},
    ])
    fr = st.slider("Fork-seal Coulomb friction F (N)", 0.0, 60.0, 20.0, 1.0)
    tt = np.linspace(0, 3, 3000)
    xc = sdof.coulomb_free_response(tt, mm, kk_, fr, 0.02)
    fig = go.Figure()
    fig.add_scatter(x=tt, y=1000 * xc, name="Coulomb only")
    fig.add_scatter(x=tt, y=1000 * sdof.coulomb_envelope(tt, mm, kk_, fr, 0.02), name="linear envelope 4F/k per cycle",
                    line=dict(dash="dot"))
    fig.update_yaxes(range=[-22, 22])
    fig_layout(fig, "Coulomb (dry-friction) damping: linear amplitude decay", "t (s)", "x (mm)", 320)
    show(fig)
