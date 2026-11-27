import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import forced
from core import params as prm
from ui.common import eq, fig_layout, header, show, source_note, table

header("Whirling of the motor / drive shaft", "UNIT II · Whirling of shafts (no damping)",
       "Critical speed of the PMSM rotor shaft vs the 450X's maximum motor speed")

N_top = prm.motor_rpm(prm.v("top_speed"))
a, b = st.columns([1, 1.5])
with a:
    d = st.slider("Shaft diameter d (mm)", 12.0, 40.0, prm.v("shaft_d") * 1000, 1.0) / 1000
    L = st.slider("Bearing span L (mm)", 100.0, 400.0, prm.v("shaft_L") * 1000, 5.0) / 1000
    mr = st.slider("Rotor mass at mid-span (kg)", 0.5, 6.0, prm.v("rotor_mass"), 0.1)
    e = st.slider("Rotor eccentricity e (µm)", 1.0, 100.0, prm.v("rotor_ecc") * 1e6, 1.0) / 1e6
    N_max = st.slider("Max motor speed to check (rpm)", 6000, 14000, 10000, 100,
                      help=f"Top speed 90 km/h ⇒ {N_top:.0f} rpm (spec ratio 7.8 & tyre radius). "
                           "Owners report the motor is capable of ~10 000 rpm.")
res = forced.whirl_critical_speed(210e9, d, L, mr)
N_cr = res["dunkerley"] * 60 / (2 * np.pi)
margin = N_cr / N_max
with a:
    st.metric("Critical speed (Dunkerley)", f"{N_cr:,.0f} rpm")
    st.metric("Safety margin N_cr / N_max", f"{margin:.1f} ×", "safe (> 1.3 rule of thumb)" if margin > 1.3 else "too close!",
              delta_color="normal" if margin > 1.3 else "inverse")
with b:
    N = np.linspace(100, max(1.5 * N_cr, 1.2 * N_max), 800)
    r = N / N_cr
    amp = np.abs(forced.whirl_amplitude(e, r))
    fig = go.Figure()
    fig.add_scatter(x=N, y=amp * 1e6, name="whirl radius of shaft centre")
    fig.add_vline(x=N_cr, line_color="#B23A48", annotation_text="N_cr", annotation_position="top")
    fig.add_vline(x=N_top, line_dash="dash", annotation_text="90 km/h", annotation_position="bottom right")
    fig.add_vline(x=N_max, line_dash="dot", annotation_text="N_max", annotation_position="top left")
    fig.update_yaxes(type="log")
    fig_layout(fig, "Undamped whirl amplitude vs motor speed", "Motor speed (rpm)", "radius (µm)", 400)
    show(fig)

table([{"Component": "Rotor on massless shaft", "Formula": "√(48EI/L³ / m)", "ω_cr (rad/s)": res["disc"], "N_cr (rpm)": res["disc"] * 60 / 2 / np.pi},
       {"Component": "Shaft alone (distributed mass)", "Formula": "π²√(EI/(ρA L⁴))", "ω_cr (rad/s)": res["shaft"], "N_cr (rpm)": res["shaft"] * 60 / 2 / np.pi},
       {"Component": "Combined — Dunkerley", "Formula": "1/ω² = 1/ω₁² + 1/ω₂²", "ω_cr (rad/s)": res["dunkerley"], "N_cr (rpm)": N_cr}],
      {"ω_cr (rad/s)": "{:,.0f}", "N_cr (rpm)": "{:,.0f}"})
st.caption(f"Static deflection under rotor weight δ = {res['static_defl']*1e6:.2f} µm; check: N_cr ≈ 946/√δ(mm) = "
           f"{946/np.sqrt(res['static_defl']*1000):,.0f} rpm.")

c1, c2 = st.columns(2)
with c1:
    rr = np.linspace(0.05, 3, 300)
    fig = go.Figure()
    fig.add_scatter(x=rr, y=np.abs(forced.whirl_amplitude(1, rr)), name="|r|/e")
    fig.add_hline(y=1, line_dash="dot", annotation_text="r → ∞: shaft centre orbits about the mass centre")
    fig.update_yaxes(range=[0, 6])
    show(fig_layout(fig, "Non-dimensional whirl radius r/e", "ω/ω_cr", "r/e", 320))
with c2:
    st.markdown("""
**Physics.** The rotor's mass centre G is offset by *e* from the shaft centre S. Centrifugal force *m ω² (r + e)*
is balanced by shaft stiffness *k r*, giving *r = e ω²/(ω_cr² − ω²)*.

* **Below** ω_cr: *r* has the same sign as *e* — the **heavy side flies out**.
* **At** ω_cr: undamped amplitude → ∞ (only damping and bearings limit it).
* **Above** ω_cr: *r* → −e — the **light side out**, the rotor spins about its mass centre (self-centring).

For the 450X the motor runs *well below* its first critical speed, so the rotor shaft is a **stiff (sub-critical)
shaft**; the margin above means bearings, not whirl, set the speed limit.
""")
eq(r"k\,r=m\omega^2(r+e)\ \Rightarrow\ \frac{r}{e}=\frac{(\omega/\omega_{cr})^2}{1-(\omega/\omega_{cr})^2},\qquad \omega_{cr}=\sqrt{\frac{k}{m}}=\sqrt{\frac{g}{\delta_{st}}},\qquad k=\frac{48EI}{L^3}",
   "E = 210 GPa (steel), I = πd⁴/64, L: bearing span, m: rotor mass, e: eccentricity, δ_st: static deflection.")
source_note("Motor rpm from Ather spec (7.8:1, 90 km/h) and tyre geometry; shaft dimensions and rotor mass are assumptions "
            "scaled from a public teardown of a comparable PMSM (Ø79 × 85 mm rotor).")
