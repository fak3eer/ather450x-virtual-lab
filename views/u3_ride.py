import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import params as prm
from ui import cached
from ui.anim import mode_shape_animation
from ui.common import cards, fig_layout, more, page, show, study, tone_for_comfort

model, res = cached.mdof_compare("chain3")
w_ex, X_ex = res["exact"]

page("Unit III · Multi-DOF", "How rough is a ride on Bengaluru roads?",
     "Scooter, wheel and rider vibrate in three natural <b>modes</b>. In the second, at about "
     f"<b>{w_ex[1]/2/np.pi:.0f} Hz</b>, rider and scooter move against each other. That falls in the 4–8 Hz band where the "
     "body is most sensitive, so humps and potholes feel harsh.")

s = study(["Speed hump", "Road quality", "Natural modes"], "u3")

if s == "Speed hump":
    c1, c2 = st.columns([3, 1])
    speed = c1.slider("Speed over the hump (km/h)", 10, 50, 30, 5)
    pillion = c2.toggle("Pillion", value=False)
    x, z, sim, met = cached.road_sim("Speed hump", "C (average)", speed, pillion)
    lift = met["liftoff_r"] or met["liftoff_f"]
    cards([
        {"label": "Peak rider vibration", "value": f"{met['MTVV']:.1f}", "unit": "m/s²",
         "pill": prm.comfort_verdict(met["MTVV"]), "tone": tone_for_comfort(prm.comfort_verdict(met["MTVV"]))},
        {"label": "Rear tyre", "value": "Leaves the road" if lift else "Stays down", "tone": "bad" if lift else "good",
         "pill": "no grip for a moment" if lift else "grip kept"},
    ])
    fig = go.Figure()
    fig.add_scatter(x=sim["t"], y=met["aw_t"], line=dict(width=2.5, color="#0B6E4F"), name="rider")
    fig.add_scatter(x=sim["t"], y=10 * sim["yf"], line=dict(width=1.5, color="#B9C4BF"), name="hump shape (scaled)")
    show(fig_layout(fig, "What the rider feels crossing a standard 10 cm hump", "time (s)", "felt vibration (m/s²)", 320))

elif s == "Road quality":
    rows = cached.road_speed_table(False)
    cols = [c for c in rows[0] if c != "Road class"]
    names = {"A": "Excellent", "B": "Good", "C": "Average", "D": "Poor", "E": "Very poor"}
    Z = np.array([[rw[c] for c in cols] for rw in rows])
    fig = go.Figure(go.Heatmap(z=Z, x=cols, y=[names[rw["Road class"][0]] for rw in rows], colorscale="RdYlGn_r",
                               zmin=0, zmax=2.5, text=[[prm.comfort_verdict(v).replace(" uncomfortable", "").replace("Not", "OK")
                                                         for v in r] for r in Z],
                               texttemplate="%{text}", showscale=False, hovertemplate="%{z:.2f} m/s²<extra></extra>"))
    show(fig_layout(fig, "Comfort by road quality and speed (ISO 2631-1)", None, None, 340, legend_top=False))
    st.caption("On an average road, keep to about 30 km/h. On poor roads every speed is uncomfortable.")

else:
    cards([{"label": f"Mode {i+1}", "value": f"{w/2/np.pi:.1f}", "unit": "Hz",
            "note": ["scooter and rider bounce together", "rider and scooter move against each other", "wheel hops on the tyre"][i]} for i, w in enumerate(w_ex)])
    show(mode_shape_animation(X_ex, w_ex / 2 / np.pi, ["wheel", "scooter", "rider"]))
    r1 = res["rows"][0]
    st.caption(f"Solved four ways: exact eigenvalues, matrix iteration and Stodola agree exactly ({r1['Exact eigen (Hz)']:.3f} Hz). "
               f"Dunkerley's quick estimate is {abs(r1['Dunkerley error %']):.0f} % low, as expected for a lower bound.")

more("Report Secs. IV–V and slides 7–8. Covers influence coefficients, matrix iteration, Stodola and Dunkerley, ISO 8608 roads, "
     "the ISO 2631 Wk weighting, and the suspension design trade-off.")
