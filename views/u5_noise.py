import plotly.graph_objects as go
import streamlit as st

from core import headline, noise
from core import params as prm
from ui.common import cards, fig_layout, more, page, show

segs, levels, hours, _ = headline.delivery_rider_day()

page("Unit V · Noise", "Is a delivery rider's hearing at risk?",
     "<b>Not on a typical city day.</b> The dose stays well under the limit, because wind noise only gets dangerous at "
     "higher speeds. If the 2 hours of main-road riding are done at <b>65 km/h or faster</b>, the day crosses the limit.")

c1, c2 = st.columns(2)
riding_speed = c1.slider("Usual riding speed (km/h)", 20, 70, 40, 5)
prot = c2.slider("Ear protection while riding (dB)", 0, 20, 0, 5)
Ls, names = [], []
for (n, h, v_), L in zip(segs, levels):
    if v_ > 0:
        v_ = riding_speed if v_ >= 40 else min(v_, riding_speed)
        L = noise.rider_ear_level(v_, prm.v("traffic_leq_day"), ear_red=prot)
        n = f"Riding {v_} km/h"
    Ls.append(L)
    names.append(n)
D, twa = noise.dose(Ls, hours, 85.0, 3.0)
cards([{"label": "Daily noise dose", "value": f"{D:.0f}", "unit": "% of limit",
        "pill": "safe" if D < 50 else ("getting close" if D < 100 else "over the limit"),
        "tone": "good" if D < 50 else ("warn" if D < 100 else "bad"), "note": "NIOSH, 85 dB(A) for 8 h"},
       {"label": "Loudest part of the day", "value": f"{max(Ls):.0f}", "unit": "dB(A)", "note": names[Ls.index(max(Ls))]}])

fig = go.Figure(go.Bar(x=names, y=Ls, text=[f"{h:g} h" for h in hours], textposition="inside", insidetextanchor="end",
                       marker_color=["#9B1C2C" if L >= 85 else "#0B6E4F" for L in Ls], textfont=dict(color="white")))
fig.add_hline(y=85, line_dash="dash", line_color="#9B1C2C", annotation_text="85 dB(A) limit")
fig.update_yaxes(range=[50, 100])
show(fig_layout(fig, "A 9-hour delivery day, by activity", None, "level at the ear (dB(A))", 320, legend_top=False))
st.caption("Best fix: ear protection (10–12 dB). Sealing the helmet adds about 5 dB. Making the motor quieter barely helps.")
more("Report Sec. VI and slide 10. Covers the sound level meter, intensity probe, octave analyser, ISO 3744 sound power, "
     "noise effects on people, absorption and the mass law.")
