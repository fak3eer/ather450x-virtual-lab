import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal as ss

from core import acoustics as ac
from core import params as prm
from core import signal_tools as sig
from ui.common import cards, eq, fig_layout, header, show, study, table


@st.cache_data(show_spinner=False)
def _audio(speed, ramp):
    _, y, fs = ac.synth_ride_audio(speed, seconds=4.0 if ramp else 3.0, ramp=ramp)
    return y, fs


header("Acoustics & motor whine", "Unit IV · Basics of Acoustics",
       "What the 450X sounds like, and the acoustics needed to describe it.")

speed = st.slider("Scooter speed (km/h)", 10, 90, 50, 5)
orders = ac.whine_frequencies(speed)
main = max(orders, key=lambda o: o[3])
c = ac.speed_of_sound(30)
cards([
    {"label": "Main whine tone", "value": f"{main[2]:,.0f}", "unit": "Hz", "note": f"wavelength {100*c/main[2]:.0f} cm"},
    {"label": "Whine at the ear", "value": f"{ac.whine_level(speed):.0f}", "unit": "dB(A)", "note": "assumed level"},
    {"label": "Wind at the ear", "value": f"{ac.wind_noise_level(speed):.0f}", "unit": "dB(A)",
     "pill": f"{ac.wind_noise_level(speed)-ac.whine_level(speed):.0f} dB louder than whine", "tone": "warn"},
])
a, b = st.columns(2)
with a:
    y, fs = _audio(speed, False)
    st.markdown(f"**Listen: {speed} km/h**")
    st.audio(sig.wav_bytes(y, fs), format="audio/wav")
with b:
    y2, fs2 = _audio(70, True)
    st.markdown("**Listen: run-up 5 → 70 km/h**")
    st.audio(sig.wav_bytes(y2, fs2), format="audio/wav")
st.caption("Synthesised from the motor-order model, not recorded. Levels are relative.")

s = study(["Where the tones come from", "Waves & intensity", "Spreading & directivity", "Decibels", "Bands & weighting"], "u4")

if s == "Where the tones come from":
    f_sg, t_sg, S = ss.spectrogram(y2, fs2, nperseg=1024, noverlap=768)
    sel = f_sg < 6000
    fig = go.Figure(go.Heatmap(x=t_sg, y=f_sg[sel], z=10 * np.log10(S[sel] + 1e-12), colorscale="Magma", showscale=False))
    show(fig_layout(fig, "Run-up spectrogram: each line is one motor order, rising with speed", "t (s)", "f (Hz)", 320, legend_top=False))
    table([{"Source": n, "Order": f"{o:.0f}", f"f at {speed} km/h (Hz)": f"{f:,.0f}"} for n, o, f, _ in orders])
    st.caption("f = order × motor rev/s, where motor rpm = wheel rpm × 7.8 (Ather spec). Ather does not publish the pole/slot "
               "and pulley tooth counts, so we assume 10 poles, 12 slots and an 18-tooth pulley.")

elif s == "Waves & intensity":
    a, b = st.columns(2)
    with a:
        T = st.slider("Air temperature (°C)", 0.0, 45.0, 30.0, 1.0)
        f = st.slider("Frequency (Hz)", 20, 20000, int(main[2]), 10)
        Lp = st.slider("Sound pressure level (dB)", 40, 120, 80)
    cc = ac.speed_of_sound(T)
    p = ac.p_from_spl(Lp)
    pw = ac.plane_wave(p, ac.air_density(T), cc)
    with b:
        table([{"Quantity": "Speed of sound c", "Value": f"{cc:.1f} m/s"},
               {"Quantity": "Wavelength λ = c/f", "Value": f"{100*cc/f:.1f} cm"},
               {"Quantity": "Wave number k = 2πf/c", "Value": f"{2*np.pi*f/cc:.1f} rad/m"},
               {"Quantity": "Pressure p (rms)", "Value": f"{p:.3g} Pa"},
               {"Quantity": "Particle velocity u = p/ρc", "Value": f"{pw['u_rms']*1000:.3g} mm/s"},
               {"Quantity": "Intensity I = p²/ρc", "Value": f"{pw['I']:.3g} W/m²"},
               {"Quantity": "Energy density e = I/c", "Value": f"{pw['e']:.3g} J/m³"}])
    eq(r"c=\sqrt{\gamma RT},\quad \lambda=c/f,\quad k=\omega/c,\quad p=\rho_0cu,\quad I=\frac{p_{rms}^2}{\rho_0c},\quad e=\frac{p_{rms}^2}{\rho_0c^2}")

elif s == "Spreading & directivity":
    a, b = st.columns([1, 2])
    with a:
        Lw = st.slider("Source power level L_W (dB)", 60, 110, 85)
        Q = st.radio("Where is the source?", ["Free space (Q = 1)", "On the road (Q = 2)", "Road + wall (Q = 4)"], index=1)
        Qv = {"F": 1.0, "O": 2.0, "R": 4.0}[Q[0]]
        st.metric("Directivity index", f"{ac.directivity_index(Qv):.1f} dB")
    with b:
        r = np.logspace(-0.5, 1.7, 100)
        fig = go.Figure(go.Scatter(x=r, y=ac.lp_free_field(Lw, r, Qv), line=dict(width=3, color="#0B6E4F")))
        fig.update_xaxes(type="log")
        show(fig_layout(fig, "−6 dB for every doubling of distance", "distance r (m)", "Lp (dB)", 320, legend_top=False))
    eq(r"I=\frac{QW}{4\pi r^2},\quad L_p=L_W+10\log Q-20\log r-11,\quad z=\rho_0c\frac{jkr}{1+jkr}\ (\text{near field when }kr<1)")

elif s == "Decibels":
    a, b = st.columns(2)
    with a:
        st.markdown("**Add sources**")
        L = [st.number_input("Wind (dB(A))", 0.0, 140.0, round(float(ac.wind_noise_level(speed)), 1)),
             st.number_input("Traffic (dB(A))", 0.0, 140.0, prm.v("traffic_leq_day")),
             st.number_input("Motor whine (dB(A))", 0.0, 140.0, round(float(ac.whine_level(speed)), 1))]
        st.metric("Total at the ear", f"{ac.db_add(L):.1f} dB(A)")
    with b:
        st.markdown("**Subtract background**")
        Lt = st.number_input("Measured total (dB)", 0.0, 140.0, 78.0)
        Lb = st.number_input("Background (dB)", 0.0, 140.0, 74.0)
        Ls = ac.db_subtract(Lt, Lb)
        st.metric("Source alone", f"{Ls:.1f} dB" if np.isfinite(Ls) else "not measurable")
    st.caption("Decibels add on an energy basis: 80 ⊕ 80 = 83 dB. A source 10 dB below another adds less than 0.5 dB.")
    eq(r"L_{tot}=10\log\sum10^{L_i/10},\qquad L_s=10\log\left(10^{L_t/10}-10^{L_b/10}\right)")

else:
    ff = np.logspace(1, np.log10(20000), 400)
    fig = go.Figure()
    for cv in "ABC":
        fig.add_scatter(x=ff, y=ac.weighting_db(ff, cv), name=f"{cv}-weighting", line=dict(width=2.5))
    fig.update_xaxes(type="log")
    fig.update_yaxes(range=[-50, 5])
    show(fig_layout(fig, "A follows the ear at low levels: it ignores low frequencies", "f (Hz)", "dB", 320))
    yb, fsb = _audio(speed, False)
    cen, band = ac.band_levels(yb, fsb, 1)
    band = band - np.max(band) + ac.whine_level(speed)
    table([{"Octave band (Hz)": f"{c_:g}", "Linear (dB)": f"{l:.1f}", "A-weighted (dB)": f"{l + float(ac.weighting_db([c_], 'A')[0]):.1f}"}
           for c_, l in zip(cen, band)])
    st.caption(f"Overall: {ac.db_add(band):.1f} dB(Z) · {ac.weighted_level(band, cen, 'A'):.1f} dB(A) · "
               f"{ac.weighted_level(band, cen, 'C'):.1f} dB(C). Octave band edges are f_c/√2 to f_c·√2.")
