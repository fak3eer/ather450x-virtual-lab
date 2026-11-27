import plotly.graph_objects as go
import streamlit as st

from core import headline
from core import params as prm
from ui import cached
from ui.common import cards, fig_layout, header, show, table, tone_for_comfort

header("Ather 450X: ride vibration & noise",
       subtitle="How much vibration and noise does a 450X rider get on Bengaluru roads, and is it acceptable? "
                "A virtual lab for ME372IA Vibrations & Acoustics, RVCE.")

_, m = cached.hump_event(30.0)
aw_c30 = cached.psd_ride("C (average)", 30)["aw"]
_, _, _, doses = headline.delivery_rider_day()
dose_n, twa_n = doses["NIOSH REL (85 dB(A), 3 dB exchange)"]

st.markdown(f"""<div class="headline">At <b>30 km/h over a standard speed hump</b>, the rider gets a peak seat vibration (MTVV) of
<b>{m['MTVV']:.1f} m/s²</b>. ISO 2631-1 rates this <b>{m['verdict_mtvv'].lower()}</b>.</div>""", unsafe_allow_html=True)
st.write("")
cards([
    {"label": "Speed hump · 30 km/h", "value": f"{m['MTVV']:.2f}", "unit": "m/s²", "pill": m["verdict_mtvv"],
     "tone": tone_for_comfort(m["verdict_mtvv"]), "note": "IRC:99 hump, 100 mm × 3.7 m"},
    {"label": "Average road · 30 km/h", "value": f"{aw_c30:.2f}", "unit": "m/s²", "pill": prm.comfort_verdict(aw_c30),
     "tone": tone_for_comfort(prm.comfort_verdict(aw_c30)), "note": "ISO 8608 class C, weighted r.m.s."},
    {"label": "Delivery rider noise dose", "value": f"{dose_n:.0f}", "unit": "%", "pill": "below limit" if dose_n < 100 else "over limit",
     "tone": "good" if dose_n < 50 else ("warn" if dose_n < 100 else "bad"), "note": f"NIOSH, 9-h city day · TWA {twa_n:.0f} dB(A)"},
])

sweep = cached.hump_sweep()
sp = [r["Speed (km/h)"] for r in sweep]
fig = go.Figure()
for lo, hi, col in [(0, 1.0, "#E3F4EC"), (1.0, 1.6, "#FFF1DC"), (1.6, 6, "#FBE4E6")]:
    fig.add_hrect(y0=lo, y1=hi, fillcolor=col, opacity=0.6, line_width=0, layer="below")
fig.add_scatter(x=sp, y=[r["MTVV (m/s²)"] for r in sweep], mode="lines+markers", line=dict(width=3, color="#0B6E4F"),
                marker=dict(size=8), name="rider MTVV", hovertemplate="%{x} km/h → %{y:.2f} m/s²<extra></extra>")
lift = [r["Speed (km/h)"] for r in sweep if r["Rear wheel lift-off"]]
if lift:
    fig.add_vline(x=min(lift), line_dash="dash", line_color="#9B1C2C",
                  annotation_text=f"rear wheel lifts off ≥ {min(lift)} km/h", annotation_position="top left")
fig.update_yaxes(range=[0, max(r["MTVV (m/s²)"] for r in sweep) * 1.1])
fig_layout(fig, "Slow down for humps: comfort vs crossing speed", "Crossing speed (km/h)", "MTVV (m/s²)", 340, legend_top=False)
fig.update_layout(showlegend=False)
show(fig)
st.caption("Green = comfortable, amber = uncomfortable, red = very uncomfortable (ISO 2631-1 Annex C).")

st.markdown("""**Three take-aways**
1. The 450X rear suspension bounces at about **2 Hz**, so it is comfortable on good roads (classes A–B).
2. Humps taken faster than about **25 km/h** are very uncomfortable. Above about **35 km/h** the rear tyre briefly leaves the road.
3. For noise, **wind under the helmet** dominates. The motor whine is 15–20 dB quieter.""")

with st.expander("Team"):
    table([{"Name": n, "USN": u, "Role": r} for n, u, r in prm.TEAM])
with st.expander("Syllabus → where to find it"):
    syl = [
        ("I", "Free vibration, springs in series/parallel, spring mass, damping, log decrement, energy", "Free vibration"),
        ("II", "Harmonic, rotating unbalance, base excitation, transmissibility & isolation", "Forced vibration"),
        ("II", "Whirling of shafts", "Shaft whirling"),
        ("II", "Vibrometer, accelerometer, FFT analyser", "Instruments & FFT"),
        ("III", "Influence coefficients, modes, matrix iteration, Stodola, Dunkerley", "Multi-DOF methods"),
        ("III", "Application: ISO 8608 roads, ISO 2631 comfort, design trade-off", "Road ride comfort"),
        ("IV", "c, λ, k, p, u, intensity, energy density, spherical waves, directivity, dB, bands, weighting", "Acoustics & motor whine"),
        ("V", "SLM, intensity meter, octave analyser, dosimeter, sound power, human impact, control, absorption, insulation", "Noise & control"),
        ("Lab 1–4", "Plate modal tests (cantilever, free-free, composite), shaker FRF", "Labs 1–4 · Vibration"),
        ("Lab 5–8", "SLM calibration, SPL vs location, noise-control effectiveness, A/B/C networks", "Labs 5–8 · Acoustics"),
    ]
    table([{"Unit": a, "Topics": b, "Page": c} for a, b, c in syl])
with st.expander("How to use"):
    st.markdown("Use the sidebar. Every page starts with its result. Move the sliders to explore, and open **Details** "
                "for theory and equations. **Presentation** runs the 10-minute viva. **Validation** shows each solver checked "
                "against a closed-form answer. All numbers are simulated from Ather's published specs, ISO standards and "
                "the stated assumptions, which you can check on **Assumptions & sources**.")
