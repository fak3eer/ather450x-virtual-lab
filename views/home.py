import plotly.graph_objects as go
import streamlit as st

from core import params as prm
from core import headline
from ui import cached
from ui.common import fig_layout, header, show, table

header("Ride Vibration & Noise of the Ather 450X Electric Scooter: A Virtual Lab",
       subtitle="ME372IA Vibrations & Acoustics · RVCE Bengaluru · Department of Mechanical Engineering · "
                "Semester VII · ACY 2026-27")

sim, m = cached.hump_event(30.0)
sim25, m25 = cached.hump_event(25.0)
aw_c30 = cached.psd_ride("C (average)", 30)["aw"]
segs, levels, hours, doses = headline.delivery_rider_day()
dose_n, twa_n = doses["NIOSH REL (85 dB(A), 3 dB exchange)"]

st.markdown(
    f"""<div class="headline">
Over a standard <b>IRC:99 speed hump (100 mm × 3.7 m)</b> at <b>30 km/h</b>, the rider of an Ather 450X sees a
peak 1-second running r.m.s. seat acceleration (MTVV) of <b>{m['MTVV']:.2f} m/s²</b> and a VDV of
<b>{m['VDV']:.2f} m/s<sup>1.75</sup></b> → ISO 2631-1 verdict: <b>{m['verdict_mtvv']}</b>.
At the hump's 25 km/h design speed the MTVV falls to <b>{m25['MTVV']:.2f} m/s²</b> ({m25['verdict_mtvv'].lower()}).
On an average (ISO 8608 class C) road at 30 km/h the weighted r.m.s. is <b>{aw_c30:.2f} m/s²</b>
({prm.comfort_verdict(aw_c30).lower()}). A delivery rider's day of noise reaches a NIOSH daily dose of
<b>{dose_n:.0f} %</b> (8-h TWA {twa_n:.1f} dB(A)) — wind noise under the helmet, not the motor, dominates.
</div>""", unsafe_allow_html=True)
st.write("")

c1, c2, c3, c4 = st.columns(4)
c1.metric("MTVV over hump @ 30 km/h", f"{m['MTVV']:.2f} m/s²", help="ISO 2631-1 maximum transient vibration value (1 s)")
c2.metric("Crest factor", f"{m['crest']:.1f}", help="> 9 ⇒ basic r.m.s. method alone is not sufficient")
c3.metric("Rear travel used", f"{1000*m['travel_r_max']:.0f} mm", f"of {1000*prm.v('rear_travel'):.0f} mm (assumed)",
          delta_color="off")
c4.metric("Delivery-rider noise dose", f"{dose_n:.0f} %", "NIOSH 85 dB(A)/3 dB", delta_color="off")

sweep = cached.hump_sweep()
fig = go.Figure()
sp = [r["Speed (km/h)"] for r in sweep]
fig.add_scatter(x=sp, y=[r["MTVV (m/s²)"] for r in sweep], mode="lines+markers", name="MTVV (m/s²)")
for lim, txt in prm.ISO2631_COMFORT[:-1]:
    fig.add_hline(y=lim, line_dash="dot", line_color="#999", annotation_text=txt, annotation_position="top left",
                  annotation_font_size=10)
lift = [r["Speed (km/h)"] for r in sweep if r["Rear wheel lift-off"]]
if lift:
    fig.add_vrect(x0=min(lift) - 2.5, x1=max(sp) + 1, fillcolor="#B23A48", opacity=0.08, line_width=0,
                  annotation_text="rear wheel leaves the road", annotation_position="top right")
fig_layout(fig, "Speed hump: rider MTVV vs crossing speed (rider only)", "Speed (km/h)", "MTVV (m/s²)", 360)
show(fig)

with st.expander("Team", expanded=True):
    table([{"Name": n, "USN": u, "Role": r} for n, u, r in prm.TEAM])

st.subheader("Syllabus → page map")
syl = [
    ("Unit I", "Basic concept, classification, natural frequency, undamped free vibration, equation of motion",
     "Free vibration of the rear suspension"),
    ("Unit I", "Springs in series & parallel; effect of mass of spring (Rayleigh)", "Free vibration — tabs 1–2"),
    ("Unit I", "Damping types; over/critical/under-damped; log decrement; vibration energy", "Free vibration — tabs 3–4"),
    ("Unit II", "Harmonic excitation; rotating unbalance (wheel & motor rotor)", "Forced vibration & isolation"),
    ("Unit II", "Base excitation; transmissibility & isolation with 450X operating point vs speed",
     "Forced vibration & isolation"),
    ("Unit II", "Whirling of shafts without damping; critical speed vs max motor rpm", "Whirling of the motor shaft"),
    ("Unit II", "Vibrometer & accelerometer; FFT analyser (sampling, aliasing, windowing, leakage)",
     "Vibration instruments & FFT"),
    ("Unit III", "Influence coefficients; natural frequencies & mode shapes", "2-/3-DOF models: four methods"),
    ("Unit III", "Matrix iteration, Stodola, Dunkerley (vs exact eigen)", "2-/3-DOF models: four methods"),
    ("Unit III (application)", "ISO 8608 roads, ISO 2631-1 Wk, RMS/VDV/crest, design sweep", "Road ride & ISO 2631 comfort"),
    ("Unit IV", "c, λ, f, k; pressure & particle velocity; intensity & energy density; spherical waves",
     "Acoustics fundamentals & motor whine"),
    ("Unit IV", "Directivity factor & index; decibels; adding/subtracting levels; octave bands; A/B/C",
     "Acoustics fundamentals & motor whine"),
    ("Unit V", "Sound level meters; intensity meters; octave-band analysers; dosimeter", "Noise measurement & control"),
    ("Unit V", "Sound power; impact on humans; A-weighting; control strategy; absorption & insulation",
     "Noise measurement & control"),
    ("Part B 1–3", "Modal testing of MS plate (cantilever, free-free) & composite plate (free-free)",
     "Labs 1–4 · Vibration"),
    ("Part B 4", "FRF measurement with modally tuned shaker", "Labs 1–4 · Vibration"),
    ("Part B 5–8", "SLM operation & calibration; SPL at locations; noise-control effectiveness; A/B/C networks",
     "Labs 5–8 · Acoustics"),
]
table([{"Syllabus unit": a, "Topic": b, "Where in the app": c} for a, b, c in syl])

st.subheader("How to use this app")
st.markdown("""
1. **Start here**, then open **Presentation mode** for the 10-minute viva walk-through (presenter tags and speaker notes on every slide).
2. Each **Unit** page leads with the result; theory, equations and tables sit in tabs and expanders. Every slider re-computes live.
3. **Part B · Virtual Lab** has one tab per experiment with aim, theory, apparatus, procedure, simulated observation table, graphs, result and viva questions.
4. **Validation** shows every solver checked against a closed form (pass/fail); **Assumptions & references** traces every number to a source.
5. **Download report (PDF)** exports a printable summary of the whole project.
""")
st.info("All numbers are simulated. Vehicle data are from Ather Energy's published spec sheet; road and comfort "
        "follow ISO 8608 and ISO 2631-1; unpublished quantities (spring rates, unsprung masses, motor pole/slot count) "
        "are engineering assumptions listed with justifications on the *Assumptions & references* page.", icon="ℹ️")
