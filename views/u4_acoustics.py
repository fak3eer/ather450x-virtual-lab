import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import signal as ss

from core import acoustics as ac
from core import params as prm
from core import signal_tools as sig
from ui.common import eq, fig_layout, header, show, source_note, table


@st.cache_data(show_spinner=False)
def _audio(speed, ramp, wind_mix):
    t, y, fs = ac.synth_ride_audio(speed, seconds=4.0 if ramp else 3.0, ramp=ramp, wind_mix=wind_mix)
    return y, fs


header("Acoustics fundamentals — with the 450X motor whine", "UNIT IV · Basics of Acoustics",
       "c, λ, f, k · pressure & particle velocity · intensity & energy density · spherical spreading · directivity · "
       "decibels · octave bands · A/B/C weighting")

speed = st.slider("Scooter speed (km/h)", 5, 90, 50, 5)
T_c = 30.0
c = ac.speed_of_sound(T_c)
orders = ac.whine_frequencies(speed)
main = max(orders, key=lambda o: o[3])
k1, k2, k3, k4 = st.columns(4)
k1.metric("Motor speed", f"{prm.motor_rpm(speed):,.0f} rpm")
k2.metric("Dominant whine (6p order)", f"{main[2]:,.0f} Hz", f"λ = {100*c/main[2]:.1f} cm", delta_color="off")
k3.metric("Whine at ear (assumed)", f"{ac.whine_level(speed):.0f} dB(A)")
k4.metric("Wind noise at ear", f"{ac.wind_noise_level(speed):.0f} dB(A)",
          f"{ac.wind_noise_level(speed)-ac.whine_level(speed):+.0f} dB vs whine", delta_color="off")

a, b = st.columns([1.1, 1])
with a:
    table([{"Order source": n, "Order": o, "f (Hz)": f, "λ (m)": c / f, "k (rad/m)": 2 * np.pi * f / c}
           for n, o, f, _ in orders], {"Order": "{:.0f}", "f (Hz)": "{:,.0f}", "λ (m)": "{:.3f}", "k (rad/m)": "{:.1f}"})
    source_note("Motor rpm = wheel rpm × 7.8 (Ather spec). Pole/slot count 10/12 and 18-tooth pulley are assumptions "
                "(not published by Ather) — the orders scale exactly with rpm, so only the labels depend on them.")
with b:
    mix = st.slider("Road/wind noise in the audio mix", 0.0, 1.0, 0.25, 0.05)
    y, fs = _audio(speed, False, mix)
    st.markdown(f"**Constant {speed} km/h** (synthesised)")
    st.audio(sig.wav_bytes(y, fs), format="audio/wav")
    y2, fs2 = _audio(70, True, mix)
    st.markdown("**Run-up 5 → 70 km/h** (synthesised)")
    st.audio(sig.wav_bytes(y2, fs2), format="audio/wav")
    st.caption("Relative levels only — use headphones at a modest volume. The sound is synthesised from the order "
               "model, not recorded.")

f_sg, t_sg, S = ss.spectrogram(y2, fs2, nperseg=1024, noverlap=768)
sel = f_sg < 6000
fig = go.Figure(go.Heatmap(x=t_sg, y=f_sg[sel], z=10 * np.log10(S[sel] + 1e-12), colorscale="Magma", showscale=False))
fig_layout(fig, "Spectrogram of the run-up: motor orders fan out with speed", "t (s)", "f (Hz)", 330, legend_top=False)
show(fig)

tabs = st.tabs(["Waves: c, λ, k", "Pressure, velocity, intensity", "Spherical spreading", "Directivity",
                "Decibels", "Octave bands & weighting"])
with tabs[0]:
    a, b = st.columns([1, 1.3])
    with a:
        Tc = st.slider("Air temperature (°C)", 0.0, 45.0, 30.0, 1.0)
        f = st.slider("Frequency f (Hz)", 20, 20000, int(main[2]), 10)
        cc = ac.speed_of_sound(Tc)
        st.markdown(f"c = √(γRT) = **{cc:.2f} m/s** · λ = c/f = **{cc/f*100:.2f} cm** · k = 2πf/c = **{2*np.pi*f/cc:.2f} rad/m** "
                    f"· T = 1/f = {1e3/f:.3f} ms")
    with b:
        xx = np.linspace(0, 3 * cc / f, 400)
        fig = go.Figure()
        for i, tt in enumerate([0, 0.25, 0.5]):
            fig.add_scatter(x=100 * xx, y=np.cos(2 * np.pi * f * tt / f - 2 * np.pi * f / cc * xx), name=f"t = {tt:.2f} T")
        show(fig_layout(fig, "p(x, t) = P cos(ωt − kx)", "x (cm)", "p/P", 280))
    eq(r"c=\sqrt{\gamma R T}\approx 331.3\sqrt{1+\tfrac{T_c}{273.15}},\quad \lambda=\frac{c}{f},\quad k=\frac{2\pi}{\lambda}=\frac{\omega}{c}")
with tabs[1]:
    Lp = st.slider("Sound pressure level Lp (dB)", 40, 130, 94)
    rho = ac.air_density(T_c)
    p = ac.p_from_spl(Lp)
    pw = ac.plane_wave(p, rho, c)
    table([{"Quantity": "RMS pressure p", "Value": f"{p:.4g} Pa"},
           {"Quantity": "Particle velocity u = p/ρc", "Value": f"{pw['u_rms']*1e3:.4g} mm/s"},
           {"Quantity": "Particle displacement ξ = u/ω (at whine f)", "Value": f"{pw['u_rms']/(2*np.pi*main[2])*1e9:.4g} nm"},
           {"Quantity": "Intensity I = p²/ρc", "Value": f"{pw['I']:.4g} W/m²  (L_I = {10*np.log10(pw['I']/1e-12):.1f} dB)"},
           {"Quantity": "Energy density e = p²/ρc²", "Value": f"{pw['e']:.4g} J/m³"},
           {"Quantity": "Characteristic impedance ρc", "Value": f"{pw['Z']:.1f} Pa·s/m (rayl)"}])
    eq(r"p=\rho_0 c\,u,\quad I=\frac{p_{rms}^2}{\rho_0 c},\quad e=\frac{p_{rms}^2}{\rho_0 c^2}=\frac{I}{c},\quad L_p=20\log\frac{p_{rms}}{20\,\mu\text{Pa}}")
with tabs[2]:
    a, b = st.columns([1, 1.4])
    with a:
        W = st.select_slider("Source sound power W (W)", [1e-6, 1e-5, 1e-4, 1e-3, 1e-2], 1e-4,
                             format_func=lambda w: f"{w:.0e} W ({ac.lw_from_power(w):.0f} dB)")
        fr = st.slider("Frequency (Hz) ", 50, 5000, 500, 50)
        r0 = st.slider("Distance r (m)", 0.1, 20.0, 1.0, 0.1)
        sw = ac.spherical_wave(W, np.array([r0]), ac.air_density(T_c), c, fr)
        st.markdown(f"I = W/4πr² = **{sw['I'][0]:.3e} W/m²** · Lp = **{sw['Lp'][0]:.1f} dB** · "
                    f"|Z|/ρc = {abs(sw['Z'][0])/(ac.air_density(T_c)*c):.3f} · phase(Z) = {sw['phase_deg'][0]:.1f}° · "
                    f"kr = {2*np.pi*fr/c*r0:.2f}")
    with b:
        rr = np.logspace(-1, np.log10(50), 200)
        sw2 = ac.spherical_wave(W, rr, ac.air_density(T_c), c, fr)
        fig = go.Figure()
        fig.add_scatter(x=rr, y=sw2["Lp"], name="Lp (dB)")
        fig.add_scatter(x=rr, y=90 - sw2["phase_deg"], name="90° − phase(Z): near field → 0", yaxis="y2", line=dict(dash="dot"))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="deg"))
        fig.update_xaxes(type="log")
        show(fig_layout(fig, "−6 dB per doubling of distance; near field for kr < 1", "r (m)", "Lp (dB)", 320))
    eq(r"p(r,t)=\frac{A}{r}e^{j(\omega t-kr)},\quad z=\rho_0c\frac{jkr}{1+jkr},\quad I=\frac{QW}{4\pi r^2},\quad L_p=L_W+DI-20\log r-11")
with tabs[3]:
    th = np.linspace(0, np.pi, 361)
    pat = st.radio("Source", ["Monopole in free space (Q=1)", "On the road — hemisphere (Q=2)",
                              "Road + wall (Q=4)", "Dipole (e.g. vibrating panel)"], horizontal=True)
    if pat.startswith("Dipole"):
        D2 = ac.dipole_pattern(th)
        Q = ac.directivity_from_pattern(th, D2)
    else:
        Q = {"M": 1.0, "O": 2.0, "R": 4.0}[pat[0]]
        D2 = np.ones_like(th)
    fig = go.Figure(go.Scatterpolar(r=np.concatenate([D2, D2[::-1]]), theta=np.degrees(np.concatenate([th, 2 * np.pi - th[::-1]])),
                                    mode="lines", fill="toself"))
    fig_layout(fig, f"Q = {Q:.2f}, DI = 10 log Q = {ac.directivity_index(Q):.2f} dB", height=360, legend_top=False)
    show(fig)
    eq(r"Q(\theta)=\frac{I(\theta)}{\bar I}=\frac{I(\theta)}{W/4\pi r^2},\qquad DI=10\log_{10}Q")
with tabs[4]:
    a, b = st.columns(2)
    with a:
        st.markdown("**Add levels (incoherent sources)**")
        L1 = st.number_input("Wind at ear (dB(A))", 0.0, 140.0, round(float(ac.wind_noise_level(speed)), 1))
        L2 = st.number_input("Traffic (dB(A))", 0.0, 140.0, prm.v("traffic_leq_day"))
        L3 = st.number_input("Motor whine (dB(A))", 0.0, 140.0, round(float(ac.whine_level(speed)), 1))
        tot = ac.db_add([L1, L2, L3])
        st.metric("Total", f"{tot:.1f} dB(A)")
        st.caption(f"Removing the whine changes the total by only {tot-ac.db_add([L1, L2]):.2f} dB — "
                   "a source 10 dB below another adds < 0.5 dB.")
    with b:
        st.markdown("**Subtract background (e.g. scooter pass-by minus traffic)**")
        Lt = st.number_input("Measured total (dB)", 0.0, 140.0, 78.0)
        Lb = st.number_input("Background (dB)", 0.0, 140.0, 74.0)
        Ls = ac.db_subtract(Lt, Lb)
        st.metric("Source alone", f"{Ls:.1f} dB" if np.isfinite(Ls) else "undefined (total ≤ background)")
        d = np.linspace(0, 15, 100)
        fig = go.Figure(go.Scatter(x=d, y=10 * np.log10(1 + 10 ** (-d / 10)), name="add"))
        show(fig_layout(fig, "dB to add to the higher level", "difference L₁ − L₂ (dB)", "increment (dB)", 250))
    eq(r"L_{tot}=10\log_{10}\sum_i 10^{L_i/10},\qquad L_s=10\log_{10}\left(10^{L_t/10}-10^{L_b/10}\right)")
with tabs[5]:
    yb, fsb = _audio(speed, False, mix)
    cen, band = ac.band_levels(yb, fsb, 3)
    band = band - np.max(band) + ac.whine_level(speed)
    fig = go.Figure()
    fig.add_bar(x=[f"{c_:g}" for c_ in cen], y=band, name="Z (linear)")
    fig.add_bar(x=[f"{c_:g}" for c_ in cen], y=band + ac.weighting_db(cen, "A"), name="A-weighted")
    fig_layout(fig, "1/3-octave spectrum of the synthesised ride sound (relative, scaled to whine level)", "band centre (Hz)", "dB", 340)
    fig.update_yaxes(range=[float(np.max(band)) - 60, float(np.max(band)) + 5])
    show(fig)
    st.markdown(f"Overall: **{ac.db_add(band):.1f} dB(Z)**, **{ac.weighted_level(band, cen, 'A'):.1f} dB(A)**, "
                f"**{ac.weighted_level(band, cen, 'B'):.1f} dB(B)**, **{ac.weighted_level(band, cen, 'C'):.1f} dB(C)**")
    ff = np.logspace(1, np.log10(20000), 400)
    fig = go.Figure()
    for cv in "ABC":
        fig.add_scatter(x=ff, y=ac.weighting_db(ff, cv), name=f"{cv}-weighting")
    fig.update_xaxes(type="log")
    fig.update_yaxes(range=[-50, 5])
    show(fig_layout(fig, "Frequency weightings (IEC 61672 / IEC 60651)", "f (Hz)", "dB", 300))
    lo1, hi1 = ac.band_edges(ac.OCTAVE_CENTRES, 1)
    table([{"Octave centre (Hz)": c_, "Lower (Hz)": l, "Upper (Hz)": h, "A (dB)": float(ac.weighting_db([c_], "A")[0]),
            "B (dB)": float(ac.weighting_db([c_], "B")[0]), "C (dB)": float(ac.weighting_db([c_], "C")[0])}
           for c_, l, h in zip(ac.OCTAVE_CENTRES, lo1, hi1)],
          {"Lower (Hz)": "{:.1f}", "Upper (Hz)": "{:.1f}", "A (dB)": "{:+.1f}", "B (dB)": "{:+.1f}", "C (dB)": "{:+.1f}"})
    eq(r"f_u=2^{1/2}f_c,\ f_l=2^{-1/2}f_c\ \text{(octave)};\quad f_u/f_l=2^{1/3}\ \text{(1/3 octave)};\quad L_A=10\log\sum 10^{(L_i+A_i)/10}")
