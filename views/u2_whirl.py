import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import forced
from core import params as prm
from ui.common import cards, eq, fig_layout, header, show, table

header("Shaft whirling", "Unit II · Whirling of shafts",
       "Could the motor shaft reach its critical speed? We compare it with the 450X's highest motor speed.")

N_top = prm.motor_rpm(prm.v("top_speed"))
a, b = st.columns([1, 2])
with a:
    d = st.slider("Shaft diameter (mm)", 12.0, 40.0, prm.v("shaft_d") * 1000, 1.0) / 1000
    L = st.slider("Bearing span (mm)", 100.0, 400.0, prm.v("shaft_L") * 1000, 5.0) / 1000
    mr = st.slider("Rotor mass (kg)", 0.5, 6.0, prm.v("rotor_mass"), 0.1)
res = forced.whirl_critical_speed(210e9, d, L, mr)
N_cr = res["dunkerley"] * 60 / (2 * np.pi)
N_max = 10000
margin = N_cr / N_max
with b:
    cards([
        {"label": "Critical speed", "value": f"{N_cr:,.0f}", "unit": "rpm"},
        {"label": "Safety margin", "value": f"{margin:.1f}×", "pill": "safe" if margin > 1.3 else "too close",
         "tone": "good" if margin > 1.3 else "bad", "note": f"vs {N_max:,} rpm max (90 km/h ≈ {N_top:,.0f} rpm)"},
    ])
    N = np.linspace(100, max(1.4 * N_cr, 1.2 * N_max), 800)
    amp = np.abs(forced.whirl_amplitude(prm.v("rotor_ecc"), N / N_cr))
    fig = go.Figure(go.Scatter(x=N, y=amp * 1e6, line=dict(width=3, color="#0B6E4F")))
    fig.add_vrect(x0=0, x1=N_max, fillcolor="#E3F4EC", opacity=0.6, line_width=0, layer="below",
                  annotation_text="450X operating range", annotation_position="top left")
    fig.add_vline(x=N_cr, line_color="#9B1C2C", annotation_text="critical", annotation_position="top right")
    fig.update_yaxes(type="log")
    show(fig_layout(fig, None, "Motor speed (rpm)", "whirl radius (µm)", 300, legend_top=False))

st.markdown("**Verdict:** the motor runs well **below** its critical speed (a stiff, sub-critical shaft), so whirling is not a risk.")
with st.expander("Details"):
    table([{"Part": "Rotor on a massless shaft", "N_cr (rpm)": res["disc"] * 60 / 2 / np.pi},
           {"Part": "Shaft alone (its own mass)", "N_cr (rpm)": res["shaft"] * 60 / 2 / np.pi},
           {"Part": "Combined (Dunkerley)", "N_cr (rpm)": N_cr}], {"N_cr (rpm)": "{:,.0f}"})
    eq(r"\omega_{cr}=\sqrt{\frac{48EI}{mL^3}},\quad \omega_{shaft}=\pi^2\sqrt{\frac{EI}{\rho AL^4}},\quad \frac{1}{\omega^2}=\frac{1}{\omega_1^2}+\frac{1}{\omega_2^2},\quad \frac{r}{e}=\frac{(\omega/\omega_{cr})^2}{1-(\omega/\omega_{cr})^2}")
    st.caption("Below ω_cr the heavy side flies out. Above it the rotor self-centres (light side out). Shaft size and rotor "
               "mass are assumptions scaled from a public teardown of a similar PMSM.")
