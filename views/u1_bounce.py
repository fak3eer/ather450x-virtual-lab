import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import params as prm
from core import sdof
from ui.anim import chain_animation
from ui.common import cards, fig_layout, more, page, show

m, _ = prm.rear_corner_masses()
k = prm.v("k_susp_r")
k_eq = sdof.k_series(k, prm.v("k_tyre_r"))
z0 = sdof.damping_ratio(prm.v("c_susp_r"), k_eq, m)
fn = sdof.f_n(k_eq, m)

page("Unit I · Free vibration", "How does the rear suspension bounce?",
     f"After a bump the rear of the 450X bounces about <b>{fn:.1f} times a second</b>. The damper removes "
     f"<b>{100*sdof.energy_loss_per_cycle_fraction(z0):.0f} %</b> of the energy each bounce, so the motion is gone within one bounce.")

zeta = st.slider("Damper strength (damping ratio ζ)", 0.0, 2.0, round(float(z0), 2), 0.01,
                 help="0 = no damper · 1 = critical damping · the 450X ≈ 0.33")
cc = sdof.c_critical(k, m)
t = np.linspace(0, 3, 600)
x = sdof.free_response(t, m, k, zeta * cc, 0.02, 0.0)
regime = sdof.damping_regime(zeta)
cards([
    {"label": "Bounce frequency", "value": f"{fn:.2f}", "unit": "Hz", "pill": "comfort band 1–2.5 Hz", "tone": "good"},
    {"label": "With your damper", "value": regime.split("-")[0].capitalize() + ("-damped" if "-" in regime else ""),
     "pill": "keeps oscillating" if zeta < 0.15 else ("settles fast" if zeta <= 1.05 else "creeps back slowly"),
     "tone": "bad" if zeta < 0.15 else ("good" if zeta <= 1.05 else "warn")},
])

fig = go.Figure()
fig.add_scatter(x=t, y=1000 * sdof.free_response(t, m, k, z0 * cc, 0.02, 0.0), name="450X as built",
                line=dict(width=1.5, dash="dot", color="#8A8A8A"))
fig.add_scatter(x=t, y=1000 * x, name="your setting", line=dict(width=4, color="#0B6E4F"))
show(fig_layout(fig, "Rear of the scooter after being pushed down 20 mm", "time (s)", "height (mm)", 330))

with st.expander("Watch it bounce"):
    show(chain_animation([x], ["rear of scooter"], scale=8.0, n_frames=60, height=340))
more("Report Sec. III-A and slide 4. Covers springs in series and parallel, spring mass (Rayleigh), log decrement and energy.")
