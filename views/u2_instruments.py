import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import forced, headline, signal_tools as sig
from core import params as prm
from ui import cached
from ui.common import eq, fig_layout, header, show, source_note, table

header("Vibration instruments & the FFT analyser", "UNIT II · Vibration instruments",
       "Seismic vibrometer vs accelerometer · frequency-ratio regimes · live FFT of the simulated ride signal")

t1, t2 = st.tabs(["Vibrometer vs accelerometer", "FFT analyser (live)"])

with t1:
    a, b = st.columns([1, 1.6])
    with a:
        z = st.slider("Pickup damping ratio ζ", 0.0, 1.0, 0.7, 0.01)
        tol = st.slider("Allowed amplitude error (%)", 1, 10, 5) / 100
        r_vmin = forced.vibrometer_min_r(z, tol)
        r_amax = forced.accelerometer_max_r(z, tol)
        st.markdown(f"**Vibrometer** usable for r ≥ **{r_vmin:.2f}** (± {tol*100:.0f} %)  \n"
                    f"**Accelerometer** usable for r ≤ **{r_amax:.2f}** (± {tol*100:.0f} %)")
        st.caption("ζ ≈ 0.7 gives the widest flat region for both — that is why commercial pickups are designed near 0.65–0.7.")
    with b:
        r = np.linspace(0.01, 5, 600)
        fig = go.Figure()
        fig.add_scatter(x=r, y=forced.vibrometer_ratio(r, z), name="vibrometer Z/Y")
        fig.add_scatter(x=r, y=forced.accelerometer_ratio(r, z), name="accelerometer ωₙ²Z/(ω²Y)")
        fig.add_hrect(y0=1 - tol, y1=1 + tol, fillcolor="#0B6E4F", opacity=0.1, line_width=0)
        fig.update_yaxes(range=[0, 3])
        fig_layout(fig, "Instrument amplitude ratio", "r = ω/ωₙ", "ratio", 360)
        show(fig)
    st.subheader("Which pickup for the 450X?")
    f_events = headline.key_frequencies(60.0)
    fn_v = st.number_input("Vibrometer natural frequency (Hz)", 0.5, 20.0, 1.0, 0.5)
    fn_a = st.number_input("Accelerometer natural frequency (Hz)", 1000.0, 50000.0, 25000.0, 1000.0)
    rows = []
    for k_, f in f_events.items():
        ev = forced.vibrometer_ratio(f / fn_v, z) - 1
        ea = forced.accelerometer_ratio(f / fn_a, z) - 1
        rows.append({"Vibration": k_, "f (Hz)": f, "Vibrometer error %": 100 * ev, "Accelerometer error %": 100 * ea})
    table(rows, {"f (Hz)": "{:.1f}", "Vibrometer error %": "{:+.2f}", "Accelerometer error %": "{:+.3f}"})
    r = np.logspace(-2, 1.3, 400)
    fig = go.Figure()
    fig.add_scatter(x=r, y=100 * (forced.vibrometer_ratio(r, z) - 1), name="vibrometer error")
    fig.add_scatter(x=r, y=100 * (forced.accelerometer_ratio(r, z) - 1), name="accelerometer error")
    fig.update_xaxes(type="log")
    fig.update_yaxes(range=[-60, 60])
    show(fig_layout(fig, "Measurement error vs frequency ratio", "r (log)", "error (%)", 320))
    eq(r"\frac{Z}{Y}=\frac{r^2}{\sqrt{(1-r^2)^2+(2\zeta r)^2}}\ \xrightarrow{r\gg1}\ 1,\qquad \frac{\omega_n^2 Z}{\omega^2 Y}=\frac{1}{\sqrt{(1-r^2)^2+(2\zeta r)^2}}\ \xrightarrow{r\ll1}\ 1",
       "Z: relative displacement of the seismic mass, Y: housing (structure) displacement amplitude, r = ω/ωₙ of the pickup.")

with t2:
    st.markdown("A virtual FFT analyser reading an accelerometer on the **seat** of the 450X (class C road, 30 km/h), "
                "plus a small **motor-mount tone** at the torque-ripple order. Change the analyser settings and watch "
                "**aliasing** and **leakage** happen.")
    _, _, sim, _ = cached.road_sim("ISO 8608 random road", "C (average)", 30, length=200.0)
    a, b = st.columns([1, 1.7])
    with a:
        fs = st.select_slider("Sampling rate f_s (Hz)", [128, 256, 400, 512, 1024, 2048, 4096], 512)
        aa = st.toggle("Anti-aliasing filter (0.4 f_s)", value=False)
        N = st.select_slider("Record length N (samples)", [256, 512, 1024, 2048, 4096], 1024)
        win = st.selectbox("Window", list(sig.WINDOWS), index=1)
        tone_f = 30 * prm.motor_rpm(30) / 60
        add_tone = st.toggle(f"Add motor tone ({tone_f:.0f} Hz, 0.3 m/s²)", value=True)
        test = st.toggle("Replace by a pure 20.3 Hz test tone (leakage demo)", value=False)
    # build a high-rate 'analogue' signal (ride signal is band-limited < 100 Hz)
    fs_an = 16384
    T_an = (N / fs) + 0.1
    t_an = np.arange(int(T_an * fs_an)) / fs_an
    ride_an = np.interp(t_an, sim["t"], sim["a_seat"])
    x_an = (np.sin(2 * np.pi * 20.3 * t_an) if test else ride_an) + (0.3 * np.sin(2 * np.pi * tone_f * t_an) if add_tone else 0)
    xs = sig.analyser_capture(x_an, fs_an, fs, N, anti_alias=aa)
    f, A = sig.amplitude_spectrum(xs, fs, win)
    with b:
        fig = go.Figure()
        fig.add_scatter(x=f, y=A, name="analyser spectrum", line=dict(width=1.4))
        if add_tone:
            fal = float(sig.alias_frequency(tone_f, fs))
            if tone_f > fs / 2:
                fig.add_vline(x=fal, line_dash="dot", line_color="#B23A48",
                              annotation_text=f"alias of {tone_f:.0f} Hz → {fal:.0f} Hz" + (" (filtered)" if aa else ""))
        fig.update_yaxes(type="log")
        fig_layout(fig, f"Δf = f_s/N = {fs/N:.3f} Hz · Nyquist = {fs/2:.0f} Hz · window: {win}", "f (Hz)", "|A| (m/s²)", 380)
        show(fig)
    fig = go.Figure()
    fig.add_scatter(x=np.arange(N) / fs, y=xs, mode="lines", name="sampled record")
    show(fig_layout(fig, "Time record captured by the analyser", "t (s)", "a (m/s²)", 240))
    table([
        {"Concept": "Sampling / Nyquist", "Rule": "f_s ≥ 2 f_max; analyser shows 0 … f_s/2", "What you see": "Tone above f_s/2 folds back"},
        {"Concept": "Aliasing", "Rule": "f_alias = |f − n f_s|", "What you see": "Motor tone appears at a false low frequency unless the anti-alias filter is on"},
        {"Concept": "Resolution", "Rule": "Δf = f_s / N = 1/T", "What you see": "Longer record ⇒ finer lines"},
        {"Concept": "Leakage", "Rule": "Non-integer cycles in T smear energy", "What you see": "20.3 Hz test tone spreads with Rectangular; Hanning/Flat-top contain it"},
        {"Concept": "Windowing", "Rule": "Hanning (general), Flat-top (amplitude), Rectangular (transients)", "What you see": "Flat-top gives correct peak amplitude"},
    ])
    eq(r"X_k=\sum_{n=0}^{N-1} w_n x_n e^{-j2\pi kn/N},\quad f_k=k\frac{f_s}{N},\quad |A_k|=\frac{2|X_k|}{\sum w_n}")
    source_note("Ride signal = simulated rider acceleration (Road ride page model). Motor tone frequency = 30 × motor rev/s (assumed 10-pole motor).")
