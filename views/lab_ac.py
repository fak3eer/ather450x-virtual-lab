import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import acoustics as ac
from core import lab
from core import signal_tools as sig
from ui.common import cards, fig_layout, more, page, show, study

page("Part B · Labs 5–8", "How do we measure and control sound?",
     "Calibrate the sound level meter, see how sound fades with distance in a room, compare noise fixes and "
     "check the A, B and C weighting networks. You can also analyse your own voice.")

exp = study(["5 · Calibrate", "6 · Distance", "7 · Noise fixes", "8 · Weighting", "Your mic"], "laba")

if exp.startswith("5"):
    sens = st.slider("Real microphone sensitivity (mV/Pa). The meter assumes 50.", 40.0, 60.0, 46.3, 0.1)
    rows, corr = lab.slm_calibration(sens, 50.0)
    cards([{"label": "Reads at 94 dB before calibrating", "value": f"{rows[0]['Reading before cal (dB)']:.1f}", "unit": "dB",
            "pill": f"{rows[0]['Reading before cal (dB)']-94:+.1f} dB off", "tone": "bad" if abs(corr) > 0.4 else "good"},
           {"label": "After calibrating, check at 114 dB", "value": f"{rows[1]['Reading after cal (dB)']:.1f}", "unit": "dB",
            "pill": "within ±0.4 dB", "tone": "good"}])
    st.caption("94 dB is exactly 1 Pa. Every reading moves by the same correction, so one adjustment fixes all of them.")

elif exp.startswith("6"):
    alpha = st.slider("How absorbent the room is (0 = bare, 0.6 = treated)", 0.02, 0.6, 0.10, 0.01)
    rr = np.logspace(np.log10(0.3), np.log10(12), 200)
    sv = lab.room_survey(82.0, 2, (10.0, 8.0, 4.0), alpha, rr)
    cards([{"label": "Sound stops fading beyond", "value": f"{sv['rc']:.1f}", "unit": "m", "note": "critical distance"}])
    fig = go.Figure()
    fig.add_scatter(x=rr, y=sv["L_model"], line=dict(width=4, color="#0B6E4F"), name="in the room")
    fig.add_scatter(x=rr, y=sv["L_ff"], line=dict(width=1.5, dash="dot", color="#8A8A8A"), name="open air")
    fig.update_xaxes(type="log")
    show(fig_layout(fig, "Close up it drops 6 dB per doubling of distance; further out, echoes keep it level", "distance (m)", "level (dB(A))", 320))

elif exp.startswith("7"):
    measure = st.radio("Fix", ["Enclosure (panel + lining)", "Barrier", "Room absorption"], horizontal=True)
    params = {"m_s": 3.2, "lining": "PU acoustic foam 25 mm", "delta": 0.15, "frac": 0.3, "S": 304.0}
    if measure == "Room absorption":
        params["lining"] = "Mineral wool 50 mm"
    Lp = lab.source_spectrum_450x(50)
    IL, Lafter = lab.control_measures(Lp, measure, params)
    A = ac.weighting_db(lab.SOURCE_OCTAVES, "A")
    LA0, LA1 = ac.db_add(Lp + A), ac.db_add(Lafter + A)
    cards([{"label": "Overall reduction", "value": f"{LA0-LA1:.1f}", "unit": "dB(A)", "tone": "good",
            "pill": f"{LA0:.0f} → {LA1:.0f} dB(A)"}])
    fig = go.Figure()
    fig.add_bar(x=[str(b) for b in lab.SOURCE_OCTAVES], y=Lp, name="before", marker_color="#C9D6D0")
    fig.add_bar(x=[str(b) for b in lab.SOURCE_OCTAVES], y=Lafter, name="after", marker_color="#0B6E4F")
    show(fig_layout(fig, "Fixes work best on the high-pitched whine", "frequency band (Hz)", "level (dB)", 320))

elif exp.startswith("8"):
    freqs = np.array([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
    ff = np.logspace(1, np.log10(20000), 300)
    fig = go.Figure()
    devs = []
    for cv, col in zip("ABC", ["#0B6E4F", "#E07A1F", "#2F5DA8"]):
        meas = lab.measure_network(cv, freqs)
        devs.append(np.max(np.abs(meas[freqs <= 4000] - ac.weighting_db(freqs[freqs <= 4000], cv))))
        fig.add_scatter(x=ff, y=ac.weighting_db(ff, cv), name=cv, line=dict(color=col, width=3))
        fig.add_scatter(x=freqs, y=meas, mode="markers", marker=dict(size=9, color=col, symbol="circle-open"), showlegend=False)
    fig.update_xaxes(type="log")
    fig.update_yaxes(range=[-45, 5])
    cards([{"label": "Measured vs standard, up to 4 kHz", "value": f"±{max(devs):.2f}", "unit": "dB", "tone": "good", "pill": "Class 1 OK"}])
    show(fig_layout(fig, "Tone tests (circles) on the A, B, C curves: A ignores low pitches like the ear does", "frequency (Hz)", "gain (dB)", 330))

else:
    st.caption("Record a few seconds: hum, whistle, or play the 450X whine from Unit IV. Levels are relative (not calibrated).")
    audio = st.audio_input("Record", sample_rate=44100)
    if audio is not None:
        x, fsr = sig.read_wav(audio.getvalue())
        if len(x) < fsr * 0.3:
            st.warning("Too short. Record at least half a second.")
        else:
            f, A_ = sig.amplitude_spectrum(x, fsr, "Hanning")
            pk = f[np.argmax(A_[1:]) + 1]
            cen, Lb = ac.band_levels(x, fsr, 3)
            cards([{"label": "Dominant pitch", "value": f"{pk:.0f}", "unit": "Hz"},
                   {"label": "A-weighted level", "value": f"{ac.weighted_level(Lb, cen, 'A'):.0f}", "unit": "dBFS"}])
            fig = go.Figure(go.Scatter(x=f[1:], y=20 * np.log10(A_[1:] + 1e-12), line=dict(color="#0B6E4F")))
            fig.update_xaxes(type="log", range=[np.log10(50), np.log10(fsr / 2)])
            show(fig_layout(fig, "Your sound's spectrum", "frequency (Hz)", "dB", 300, legend_top=False))

more("Report §10 (Labs 5–8): aim, theory, apparatus, procedure, observation tables, results and viva questions.")
