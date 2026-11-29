import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import forced, sdof, signal_tools as sig
from core import params as prm
from ui import cached
from ui.common import cards, fig_layout, more, page, show, study

m, _ = prm.rear_corner_masses()
k_eq = sdof.k_series(prm.v("k_susp_r"), prm.v("k_tyre_r"))
wn = sdof.omega_n(k_eq, m)
z0 = sdof.damping_ratio(prm.v("c_susp_r"), k_eq, m)
LAM = 4.5
v_iso = wn / (2 * np.pi) * LAM * 3.6 * np.sqrt(2)

page("Unit II · Forced vibration", "When does the suspension actually protect you?",
     f"On a road with joints every 4.5 m, the suspension <b>makes the shaking worse below {v_iso:.0f} km/h</b> and "
     f"<b>reduces it above</b>. The motor shaft never comes near its whirling speed.")

s = study(["Road shaking", "Motor shaft", "Sensors"], "u2")

if s == "Road shaking":
    speed = st.slider("Riding speed (km/h)", 5, 90, 30)
    r_op = 2 * np.pi * speed / 3.6 / LAM / wn
    TR = float(forced.transmissibility(r_op, z0))
    cards([{"label": f"Shaking passed to rider at {speed} km/h", "value": f"{TR:.1f}×",
            "pill": "suspension helps" if TR < 1 else "suspension amplifies", "tone": "good" if TR < 1 else "bad"}])
    v = np.linspace(5, 90, 300)
    T = forced.transmissibility(2 * np.pi * v / 3.6 / LAM / wn, z0)
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=1, fillcolor="#E3F4EC", opacity=0.7, line_width=0, layer="below")
    fig.add_scatter(x=v, y=T, line=dict(width=4, color="#0B6E4F"))
    fig.add_scatter(x=[speed], y=[TR], mode="markers", marker=dict(size=16, color="#E07A1F"))
    fig_layout(fig, "Below 1 (green) the suspension protects the rider", "speed (km/h)", "body motion ÷ road motion", 330, legend_top=False)
    fig.update_layout(showlegend=False)
    show(fig)

elif s == "Motor shaft":
    res = forced.whirl_critical_speed(210e9, prm.v("shaft_d"), prm.v("shaft_L"), prm.v("rotor_mass"))
    N_cr = res["dunkerley"] * 60 / (2 * np.pi)
    cards([{"label": "Shaft whirls at", "value": f"{N_cr:,.0f}", "unit": "rpm"},
           {"label": "Motor's highest speed", "value": "≈ 10,000", "unit": "rpm", "pill": f"{N_cr/10000:.1f}× safety margin", "tone": "good"}])
    N = np.linspace(100, 1.3 * N_cr, 600)
    amp = np.abs(forced.whirl_amplitude(prm.v("rotor_ecc"), N / N_cr)) * 1e6
    fig = go.Figure(go.Scatter(x=N, y=amp, line=dict(width=4, color="#0B6E4F")))
    fig.add_vrect(x0=0, x1=10000, fillcolor="#E3F4EC", opacity=0.7, line_width=0, layer="below",
                  annotation_text="where the motor runs", annotation_position="top left")
    fig.update_yaxes(type="log")
    show(fig_layout(fig, "Shaft deflection explodes only at the critical speed, far above the operating range",
                    "motor speed (rpm)", "deflection (µm)", 330, legend_top=False))

else:
    _, _, simr, _ = cached.road_sim("ISO 8608 random road", "C (average)", 30, length=200.0)
    fs = st.select_slider("How fast the analyser samples (Hz)", [512, 1024, 2048, 4096], 512)
    tone_f = 30 * prm.motor_rpm(30) / 60
    t_an = np.arange(int((1024 / fs + 0.1) * 16384)) / 16384
    x_an = np.interp(t_an, simr["t"], simr["a_seat"]) + 0.3 * np.sin(2 * np.pi * tone_f * t_an)
    f, A = sig.amplitude_spectrum(sig.analyser_capture(x_an, 16384, fs, 1024), fs, "Hanning")
    aliased = tone_f > fs / 2
    fal = float(sig.alias_frequency(tone_f, fs))
    cards([{"label": "Motor tone (true)", "value": f"{tone_f:,.0f}", "unit": "Hz"},
           {"label": "Analyser shows it at", "value": f"{fal if aliased else tone_f:,.0f}", "unit": "Hz",
            "pill": "fake peak (aliasing)" if aliased else "correct", "tone": "bad" if aliased else "good"}])
    fig = go.Figure(go.Scatter(x=f, y=A, line=dict(width=1.6, color="#0B6E4F")))
    fig.update_yaxes(type="log")
    show(fig_layout(fig, "Seat accelerometer spectrum: sample too slowly and the motor tone lands in the wrong place",
                    "frequency (Hz)", "amplitude (m/s²)", 320, legend_top=False))
    st.caption("An accelerometer suits every 450X vibration: its natural frequency (kHz) is far above all of them.")

more("Report Sec. III-B and slides 5–6. Covers harmonic and unbalance forcing, transmissibility, critical speed, vibrometer vs "
     "accelerometer, windowing and leakage.")
