import plotly.graph_objects as go
import streamlit as st

from core import headline
from core import params as prm
from ui import cached
from ui.common import cards, fig_layout, page, show, tone_for_comfort

_, m = cached.hump_event(30.0)
aw_c30 = cached.psd_ride("C (average)", 30)["aw"]
_, _, _, doses = headline.delivery_rider_day()
dose_n, _ = doses["NIOSH REL (85 dB(A), 3 dB exchange)"]

page("Ather 450X · ME372IA virtual lab",
     "How much does a 450X rider shake, and how loud is it?",
     f"The scooter is comfortable on good roads. Speed humps are the problem: at <b>30 km/h</b> one gives the rider "
     f"<b>{m['MTVV']:.1f} m/s²</b>, which ISO 2631 rates <b>{m['verdict_mtvv'].lower()}</b>. For noise, wind under the helmet "
     f"matters far more than the motor.")

cards([
    {"label": "Speed hump at 30 km/h", "value": f"{m['MTVV']:.1f}", "unit": "m/s²", "pill": m["verdict_mtvv"],
     "tone": tone_for_comfort(m["verdict_mtvv"])},
    {"label": "Average road at 30 km/h", "value": f"{aw_c30:.1f}", "unit": "m/s²", "pill": prm.comfort_verdict(aw_c30),
     "tone": tone_for_comfort(prm.comfort_verdict(aw_c30))},
    {"label": "Delivery rider's daily noise", "value": f"{dose_n:.0f}", "unit": "% of limit", "pill": "safe" if dose_n < 100 else "over limit",
     "tone": "good" if dose_n < 100 else "bad"},
])

sweep = cached.hump_sweep()
sp = [r["Speed (km/h)"] for r in sweep]
fig = go.Figure()
for lo, hi, col, lab in [(0, 1.0, "#E3F4EC", "comfortable"), (1.0, 1.6, "#FFF1DC", "uncomfortable"), (1.6, 6, "#FBE4E6", "very uncomfortable")]:
    fig.add_hrect(y0=lo, y1=hi, fillcolor=col, opacity=0.7, line_width=0, layer="below",
                  annotation_text=lab, annotation_position="top left", annotation_font=dict(size=11, color="#5F6E67"))
fig.add_scatter(x=sp, y=[r["MTVV (m/s²)"] for r in sweep], mode="lines+markers", line=dict(width=4, color="#0B6E4F"),
                marker=dict(size=9), hovertemplate="%{x} km/h → %{y:.1f} m/s²<extra></extra>")
fig.update_yaxes(range=[0, max(r["MTVV (m/s²)"] for r in sweep) * 1.08])
fig_layout(fig, "Take humps slowly: only about 10–15 km/h stays comfortable", "speed over the hump (km/h)", "rider vibration (m/s²)",
           360, legend_top=False)
fig.update_layout(showlegend=False)
show(fig)

st.markdown("**Explore** each syllabus unit from the menu on the left. Every page answers one question, and you can "
            "change one or two things to see what happens.")
st.caption("Raghav Mahawar (1RV23ME086) · Panyam Chetan Sai Anirv (1RV23ME079) · Omkar Das (1RV23ME077) · RVCE Mechanical, Sem VII")
