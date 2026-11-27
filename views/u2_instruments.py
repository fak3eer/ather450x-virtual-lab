import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import forced, headline, signal_tools as sig
from core import params as prm
from ui import cached
from ui.common import eq, fig_layout, header, show, study, table

header("Instruments & FFT", "Unit II · Vibration instruments",
       "Which sensor measures the scooter correctly, and how an FFT analyser can fool you.")

s = study(["Vibrometer vs accelerometer", "FFT analyser"], "u2i")

if s == "Vibrometer vs accelerometer":
    a, b = st.columns([1, 2])
    with a:
        z = st.slider("Sensor damping ζ", 0.0, 1.0, 0.7, 0.01)
        st.markdown(f"Within ±5 %:  \n• **vibrometer** for r ≥ {forced.vibrometer_min_r(z):.2f}  \n"
                    f"• **accelerometer** for r ≤ {forced.accelerometer_max_r(z):.2f}")
        st.caption("ζ ≈ 0.7 gives the widest flat range, which is why commercial sensors use it.")
    with b:
        r = np.linspace(0.01, 5, 600)
        fig = go.Figure()
        fig.add_hrect(y0=0.95, y1=1.05, fillcolor="#E3F4EC", opacity=0.8, line_width=0, layer="below")
        fig.add_scatter(x=r, y=forced.vibrometer_ratio(r, z), name="vibrometer", line=dict(width=3))
        fig.add_scatter(x=r, y=forced.accelerometer_ratio(r, z), name="accelerometer", line=dict(width=3))
        fig.update_yaxes(range=[0, 2.5])
        show(fig_layout(fig, "Reading ÷ true value (green = within ±5 %)", "r = ω / ωₙ of the sensor", "ratio", 330))
    st.markdown("**For the 450X:** every vibration of interest is far below an accelerometer's natural frequency (kHz), "
                "so an **accelerometer** reads all of them correctly.")
    rows = [{"Vibration": k_, "f (Hz)": f, "Accelerometer error (25 kHz sensor)": 100 * (forced.accelerometer_ratio(f / 25000, z) - 1)}
            for k_, f in headline.key_frequencies(60.0).items()]
    table(rows, {"f (Hz)": "{:,.1f}", "Accelerometer error (25 kHz sensor)": "{:+.3f} %"})
    with st.expander("Details"):
        eq(r"\frac{Z}{Y}=\frac{r^2}{\sqrt{(1-r^2)^2+(2\zeta r)^2}}\ (\to1,\ r\gg1),\qquad \frac{\omega_n^2Z}{\omega^2Y}=\frac{1}{\sqrt{(1-r^2)^2+(2\zeta r)^2}}\ (\to1,\ r\ll1)")

else:
    _, _, sim, _ = cached.road_sim("ISO 8608 random road", "C (average)", 30, length=200.0)
    tone_f = 30 * prm.motor_rpm(30) / 60
    a, b = st.columns([1, 2])
    with a:
        fs = st.select_slider("Sampling rate (Hz)", [256, 512, 1024, 2048, 4096], 512)
        aa = st.toggle("Anti-aliasing filter", value=False)
        win = st.selectbox("Window", list(sig.WINDOWS), index=1)
        N = st.select_slider("Record length (samples)", [512, 1024, 2048, 4096], 1024)
    fs_an = 16384
    t_an = np.arange(int((N / fs + 0.1) * fs_an)) / fs_an
    x_an = np.interp(t_an, sim["t"], sim["a_seat"]) + 0.3 * np.sin(2 * np.pi * tone_f * t_an)
    xs = sig.analyser_capture(x_an, fs_an, fs, N, anti_alias=aa)
    f, A = sig.amplitude_spectrum(xs, fs, win)
    fal = float(sig.alias_frequency(tone_f, fs))
    with b:
        fig = go.Figure(go.Scatter(x=f, y=A, line=dict(width=1.5, color="#0B6E4F")))
        if tone_f > fs / 2 and not aa:
            fig.add_vline(x=fal, line_dash="dot", line_color="#9B1C2C", annotation_text=f"fake peak: {tone_f:.0f} Hz tone aliased to {fal:.0f} Hz")
        fig.update_yaxes(type="log")
        show(fig_layout(fig, f"Seat accelerometer, 30 km/h · Δf = {fs/N:.2f} Hz · Nyquist {fs/2:.0f} Hz", "f (Hz)", "amplitude (m/s²)", 360, legend_top=False))
    if tone_f > fs / 2 and not aa:
        st.warning(f"The {tone_f:.0f} Hz motor tone is above Nyquist ({fs/2:.0f} Hz) and shows up as a false {fal:.0f} Hz peak. "
                   "Turn on the anti-aliasing filter or raise the sampling rate.")
    else:
        st.success("No aliasing: the motor tone is either filtered out or correctly inside the band.")
    with st.expander("Details: the four rules"):
        table([
            {"Concept": "Nyquist", "Rule": "f_s ≥ 2 f_max"},
            {"Concept": "Aliasing", "Rule": "f_alias = |f − n·f_s|. Prevent it with an analogue low-pass before sampling"},
            {"Concept": "Resolution", "Rule": "Δf = f_s / N = 1 / T"},
            {"Concept": "Leakage & windows", "Rule": "Hanning in general, Flat-top for amplitude, Rectangular for transients"},
        ])
