import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal as ss

from core import acoustics as ac
from core import signal_tools as sig
from ui.common import cards, fig_layout, more, page, show


@st.cache_data(show_spinner=False)
def _audio(speed, ramp):
    _, y, fs = ac.synth_ride_audio(speed, seconds=4.0 if ramp else 3.0, ramp=ramp)
    return y, fs


page("Unit IV · Acoustics", "What does a 450X sound like?",
     "A high-pitched <b>whine from the motor and belt</b> that rises with speed. At the rider's ear it is "
     "15–20 dB quieter than the wind, so you rarely notice it once moving.")

speed = st.slider("Speed (km/h)", 10, 90, 50, 5)
orders = ac.whine_frequencies(speed)
main = max(orders, key=lambda o: o[3])
cards([
    {"label": "Main whine pitch", "value": f"{main[2]:,.0f}", "unit": "Hz", "note": f"wavelength {100*ac.speed_of_sound(30)/main[2]:.0f} cm"},
    {"label": "Whine at the ear", "value": f"{ac.whine_level(speed):.0f}", "unit": "dB(A)"},
    {"label": "Wind at the ear", "value": f"{ac.wind_noise_level(speed):.0f}", "unit": "dB(A)", "pill": "the loudest source", "tone": "warn"},
])
y, fs = _audio(speed, False)
st.audio(sig.wav_bytes(y, fs), format="audio/wav")

y2, fs2 = _audio(70, True)
f_sg, t_sg, S = ss.spectrogram(y2, fs2, nperseg=1024, noverlap=768)
sel = f_sg < 6000
fig = go.Figure(go.Heatmap(x=t_sg * 70 / t_sg[-1], y=f_sg[sel], z=10 * np.log10(S[sel] + 1e-12), colorscale="Magma", showscale=False,
                           hoverinfo="skip"))
show(fig_layout(fig, "Speeding up from 5 to 70 km/h: each line is one motor tone climbing with speed", "speed (km/h)", "pitch (Hz)", 300,
                legend_top=False))
with st.expander("Listen to the run-up"):
    st.audio(sig.wav_bytes(y2, fs2), format="audio/wav")
st.caption("Synthesised from the motor's speed and gear ratio, not recorded.")
more("Report Sec. VI and slide 9. Covers speed of sound, pressure, intensity, spherical spreading, directivity, decibel "
     "arithmetic, octave bands and A/B/C weighting.")
