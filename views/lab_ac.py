import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import acoustics as ac
from core import lab, noise
from core import signal_tools as sig
from ui.common import header, eq, fig_layout, show, table
from ui.labkit import lab_intro, result_box, viva

header("Labs 5–8 · Acoustics", "Part B · Virtual Lab", "Section II of Part B. One tab per experiment, plus a live microphone demo.", simulated=False)
t5, t6, t7, t8, tb = st.tabs(["Exp 5 · SLM operation & calibration", "Exp 6 · SPL at different locations",
                              "Exp 7 · Effectiveness of noise control", "Exp 8 · A, B, C weighting networks",
                              "Bonus · Your microphone"])

with t5:
    lab_intro(5, "Sound level meter operation and calibration",
              aim="To study the controls of a Class 1 sound level meter (frequency weighting, time weighting, range) and to "
                  "calibrate it with an acoustic calibrator at 94 dB and verify linearity at 114 dB.",
              theory_md=r"""
An SLM = microphone → preamplifier → weighting network (A/C/Z) → squaring → exponential time averaging
(Fast 125 ms, Slow 1 s) → log display: $L=10\log(\overline{p_w^2}/p_0^2)$. The microphone's sensitivity (mV/Pa)
drifts with temperature, humidity and age, so before every session the meter is adjusted to a calibrator
producing a known level at 1 kHz: **94 dB = 1 Pa rms**, **114 dB = 10 Pa rms** (IEC 60942).
At 1 kHz the A, C and Z weightings are all 0 dB, so the reading is independent of weighting.""",
              apparatus=["Class 1 SLM with ½-inch free-field microphone (nominal 50 mV/Pa)",
                         "Class 1 acoustic calibrator, 94 / 114 dB at 1 kHz", "Screwdriver / menu for gain adjustment"],
              procedure=["Switch on, select A-weighting, Fast, range 30–130 dB; let it warm up.",
                         "Push the microphone fully into the calibrator coupler; switch the calibrator to 94 dB.",
                         "Note the reading; adjust the calibration gain until the meter reads 94.0 dB.",
                         "Switch the calibrator to 114 dB; note the reading (linearity check, tolerance ± 0.4 dB).",
                         "Repeat Fast/Slow and A/C/Z to confirm no change at 1 kHz."])
    c1, c2 = st.columns(2)
    sens = c1.slider("Actual microphone sensitivity (mV/Pa) — unknown to the student", 40.0, 60.0, 46.3, 0.1)
    nom = c2.number_input("Nominal sensitivity set in the SLM (mV/Pa)", 30.0, 70.0, 50.0, 0.5)
    rows, corr = lab.slm_calibration(sens, nom)
    table(rows, {"Mic output (mV rms)": "{:.2f}", "Reading before cal (dB)": "{:.2f}", "Reading after cal (dB)": "{:.2f}",
                 "Error after cal (dB)": "{:+.2f}"})
    fs = 48000
    t, p = lab.calibrator_signal(94.0, fs=fs)
    fig = go.Figure()
    for k_, tau in noise.TIME_CONSTANTS.items():
        fig.add_scatter(x=t[::48], y=noise.time_weighted_level(p, fs, tau)[::48], name=k_)
    fig.add_hline(y=94, line_dash="dot")
    fig.update_yaxes(range=[40, 100])
    show(fig_layout(fig, "Calibrator switched on at t = 0.3 s: Fast settles in ~0.5 s, Slow in ~4 s", "t (s)", "L (dB)", 330))
    result_box(f"Calibration correction {corr:+.2f} dB applied at 94 dB; the 114 dB check reads {rows[1]['Reading after cal (dB)']:.2f} dB "
               f"(error {rows[1]['Error after cal (dB)']:+.2f} dB, within ± 0.4 dB).")
    viva([("Why 94 dB?", "94 dB re 20 µPa = 1 Pa rms — a convenient round pressure."),
          ("Why calibrate at 1 kHz?", "All standard weightings are 0 dB at 1 kHz, so the correction applies to every weighting."),
          ("Fast vs Slow?", "Fast (125 ms) follows fluctuations (traffic); Slow (1 s) gives a steadier reading for steady noise."),
          ("What is the effect of a 1 % error in sensitivity?", "20 log(1.01) ≈ 0.09 dB.")])

with t6:
    lab_intro(6, "Determination of SPL at different locations",
              aim="To measure the sound pressure level at increasing distances from a source in a room and separate the "
                  "direct (inverse-square) and reverberant fields; to find the critical distance.",
              theory_md=r"""
In a room, $L_p=L_W+10\log\left(\dfrac{Q}{4\pi r^2}+\dfrac{4}{R}\right)$ with room constant $R=S\bar\alpha/(1-\bar\alpha)$.
Close to the source the direct term dominates (−6 dB per doubling of distance); far away the reverberant term
$4/R$ is constant. They are equal at the **critical distance** $r_c=\sqrt{QR/16\pi}$.""",
              apparatus=["Calibrated SLM on a tripod, measuring tape", "Source: Ather 450X on a roller stand at 50 km/h (L_W ≈ 82 dB(A), assumed)",
                         "Laboratory room (dimensions below)"],
              procedure=["Place the scooter on the floor (Q = 2) away from walls.", "Measure L_A at 0.5, 1, 2, 3, 4, 6, 8 m along a line.",
                         "Plot L_p vs log r; fit the −6 dB/dd line near the source and the plateau far away.",
                         "Read the critical distance; compare with r_c from the room constant."])
    c = st.columns(5)
    Lw = c[0].number_input("Source L_W (dB(A))", 60.0, 110.0, 82.0, 0.5)
    Q = c[1].selectbox("Q", [1, 2, 4, 8], index=1)
    Lx = c[2].number_input("Room L (m)", 4.0, 30.0, 10.0, 0.5)
    Ly = c[3].number_input("Room W (m)", 3.0, 30.0, 8.0, 0.5)
    alpha = c[4].slider("Mean absorption ᾱ", 0.02, 0.6, 0.10, 0.01)
    radii = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8])
    sv = lab.room_survey(Lw, Q, (Lx, Ly, 4.0), alpha, radii)
    rr = np.logspace(np.log10(0.3), np.log10(12), 200)
    sv2 = lab.room_survey(Lw, Q, (Lx, Ly, 4.0), alpha, rr)
    fig = go.Figure()
    fig.add_scatter(x=rr, y=sv2["L_ff"], name="direct field", line=dict(dash="dot"))
    fig.add_scatter(x=rr, y=sv2["L_rev"], name="reverberant field", line=dict(dash="dot"))
    fig.add_scatter(x=rr, y=sv2["L_model"], name="total (theory)")
    fig.add_scatter(x=radii, y=sv["L_meas"], mode="markers", marker=dict(size=10), name="simulated readings")
    fig.add_vline(x=sv["rc"], line_dash="dash", annotation_text=f"r_c = {sv['rc']:.2f} m")
    fig.update_xaxes(type="log")
    show(fig_layout(fig, f"Room: V = {sv['V']:.0f} m³, S = {sv['S']:.0f} m², R = {sv['R']:.1f} m², T60 ≈ {sv['T60']:.2f} s", "r (m)", "L_p (dB(A))", 380))
    table([{"r (m)": r_, "Reading (dB(A))": lm, "Theory (dB(A))": lt, "Direct only": lf} for r_, lm, lt, lf in zip(radii, sv["L_meas"], sv["L_model"], sv["L_ff"])],
          {"Reading (dB(A))": "{:.1f}", "Theory (dB(A))": "{:.1f}", "Direct only": "{:.1f}"})
    result_box(f"Inside {sv['rc']:.2f} m the level falls ≈ 6 dB per doubling; beyond it the level levels off at {sv['L_rev'][0]:.1f} dB(A) "
               "— adding absorption lowers only the reverberant plateau.")
    viva([("Why does doubling distance not always give −6 dB indoors?", "Beyond the critical distance the reverberant field dominates and is distance-independent."),
          ("How does the room constant change with absorption?", "R = Sᾱ/(1−ᾱ) rises steeply with ᾱ, lowering the reverberant level by 10 log(R₂/R₁)."),
          ("Why Q = 2 for a scooter on the floor?", "The floor reflects all sound into a hemisphere, doubling intensity relative to free space (+3 dB).")])

with t7:
    lab_intro(7, "Evaluating the effectiveness of noise control measures",
              aim="To measure octave-band levels of the 450X drive (motor + belt) before and after an enclosure, a barrier "
                  "and room absorption, and to compute insertion loss and the overall dB(A) reduction.",
              theory_md=r"""
**Insertion loss** $IL=L_{before}-L_{after}$ per band. Enclosure: $IL\approx TL+10\log\bar\alpha_{inside}$ with
mass-law $TL=20\log(m_sf)-47$. Barrier (Maekawa): $IL=10\log(3+20N)$, Fresnel number $N=2\delta/\lambda$.
Absorption: reverberant level falls by $10\log(R_2/R_1)$. Overall effectiveness is judged on the **A-weighted** total.""",
              apparatus=["SLM with octave-band filters", "Source: 450X drive on roller stand", "Enclosure panels, barrier, absorptive lining"],
              procedure=["Measure octave-band L_p at the receiver without treatment.", "Install one measure at a time; repeat measurement.",
                         "Compute IL per band and overall L_A before/after.", "Rank measures by dB(A) reduction and cost."])
    measure = st.radio("Measure", ["Enclosure (panel + lining)", "Barrier", "Room absorption"], horizontal=True)
    params = {}
    c = st.columns(3)
    if measure.startswith("Enclosure"):
        panel = c[0].selectbox("Panel", list(noise.SURFACE_DENSITY), index=0)
        params["m_s"] = noise.SURFACE_DENSITY[panel]
        params["lining"] = c[1].selectbox("Lining", list(noise.ABSORPTION), index=6)
    elif measure == "Barrier":
        params["delta"] = c[0].slider("Path difference δ (m)", 0.01, 1.0, 0.15, 0.01)
    else:
        params["lining"] = c[0].selectbox("Treatment", list(noise.ABSORPTION), index=5)
        params["frac"] = c[1].slider("Fraction of surfaces treated", 0.05, 0.8, 0.3, 0.05)
        params["S"] = 2 * (10 * 8 + 8 * 4 + 10 * 4)
    Lp = lab.source_spectrum_450x(50)
    IL, Lafter = lab.control_measures(Lp, measure, params)
    bands = lab.SOURCE_OCTAVES
    A = ac.weighting_db(bands, "A")
    LA0, LA1 = ac.db_add(Lp + A), ac.db_add(Lafter + A)
    fig = go.Figure()
    fig.add_bar(x=[str(b) for b in bands], y=Lp, name="before")
    fig.add_bar(x=[str(b) for b in bands], y=Lafter, name="after")
    show(fig_layout(fig, f"Octave-band levels at 1 m — L_A {LA0:.1f} → {LA1:.1f} dB(A)", "octave band (Hz)", "L_p (dB)", 340))
    table([{"Band (Hz)": int(b), "Before (dB)": l0, "After (dB)": l1, "IL (dB)": il} for b, l0, l1, il in zip(bands, Lp, Lafter, IL)],
          {"Before (dB)": "{:.1f}", "After (dB)": "{:.1f}", "IL (dB)": "{:.1f}"})
    result_box(f"{measure}: overall reduction {LA0-LA1:.1f} dB(A). High-frequency whine is easy to block; low-frequency "
               "content needs mass (enclosure) — barriers and absorption help little below 250 Hz.")
    viva([("Why is a barrier weak at low frequency?", "Long wavelengths diffract over the edge; N = 2δ/λ is small."),
          ("Why line an enclosure?", "Without absorption the inside builds up a reverberant field that cancels much of the panel TL (IL ≈ TL + 10 log ᾱ)."),
          ("What is the mass law?", "TL rises 6 dB per doubling of surface mass or frequency, below the coincidence frequency.")])

with t8:
    lab_intro(8, "Investigating the frequency response of A, B and C weighting networks",
              aim="To feed pure tones through the A, B and C weighting networks of a (digital) SLM, measure the output "
                  "relative to 1 kHz, and compare with the analytic curves and Class 1 tolerances.",
              theory_md=r"""
The weightings approximate inverted equal-loudness contours: **A** ≈ 40-phon (low levels), **B** ≈ 70-phon (withdrawn),
**C** ≈ 100-phon (nearly flat; used for peak and low-frequency noise). IEC 61672 defines them by poles at
20.6, 107.7, 737.9 and 12 194 Hz (A) and 20.6, 12 194 Hz (C); B adds a pole at 158.5 Hz.
A digital meter realises them as IIR filters via the bilinear transform, which **warps** the response near
the Nyquist frequency — visible above ≈ 8 kHz at 48 kHz sampling.""",
              apparatus=["Signal generator (sine)", "Digital SLM network (bilinear IIR, 48 kHz)", "True-rms voltmeter / level readout"],
              procedure=["Set the generator to 1 kHz, 1 V; set the reference to 0 dB.", "Step through octave frequencies 31.5 Hz – 16 kHz at constant input.",
                         "Record the output level for A, B and C.", "Tabulate deviation from the analytic curve and Class 1 tolerance."])
    fsel = st.select_slider("Network sampling rate", [32000, 48000, 96000], 48000)
    freqs = np.array([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
    rows = []
    fig = go.Figure()
    ff = np.logspace(1, np.log10(20000), 300)
    for cv, col in zip("ABC", ["#0B6E4F", "#E07A1F", "#2F5DA8"]):
        meas = lab.measure_network(cv, freqs, fsel)
        fig.add_scatter(x=ff, y=ac.weighting_db(ff, cv), name=f"{cv} analytic", line=dict(color=col))
        fig.add_scatter(x=freqs, y=meas, mode="markers", marker=dict(size=9, color=col, symbol="circle-open"), name=f"{cv} measured")
        for f_, m_ in zip(freqs, meas):
            rows.append({"Network": cv, "f (Hz)": f_, "Measured (dB)": m_, "Analytic (dB)": float(ac.weighting_db([f_], cv)[0])})
    fig.update_xaxes(type="log")
    fig.update_yaxes(range=[-45, 5])
    show(fig_layout(fig, f"Weighting networks measured with pure tones (digital IIR at {fsel/1000:.0f} kHz)", "f (Hz)", "relative level (dB)", 380))
    for r_ in rows:
        r_["Deviation (dB)"] = r_["Measured (dB)"] - r_["Analytic (dB)"]
        tol = lab.CLASS1_TOL.get(r_["f (Hz)"] if r_["f (Hz)"] != 31.5 else 31.5, (np.inf, -np.inf))
        r_["Class 1 OK"] = bool(tol[1] <= r_["Deviation (dB)"] <= tol[0])
    piv = {}
    for r_ in rows:
        d = piv.setdefault(r_["f (Hz)"], {"f (Hz)": r_["f (Hz)"], "_fail": []})
        d[f"{r_['Network']} (dB)"] = round(r_["Measured (dB)"], 1) + 0.0
        if not r_["Class 1 OK"]:
            d["_fail"].append(r_["Network"])
    for d in piv.values():
        fails = d.pop("_fail")
        d["Class 1"] = "✅" if not fails else "⚠️ " + ", ".join(fails)
    table(list(piv.values()), {"f (Hz)": "{:g}", "A (dB)": "{:+.1f}", "B (dB)": "{:+.1f}", "C (dB)": "{:+.1f}"})
    result_box("All three networks match the analytic curves within 0.1 dB up to 4 kHz; above 8 kHz the bilinear transform "
               "warps the response (larger error at lower sampling rates) — why real digital SLMs over-sample or pre-warp.")
    viva([("Why is A-weighting used for hearing-damage limits?", "It correlates well with NIHL risk and annoyance for typical broadband noise, despite being derived for 40 phon."),
          ("When is C-weighting preferred?", "For peak levels (L_Cpeak) and when low-frequency content matters (e.g. L_C − L_A > 15 dB signals strong LF noise)."),
          ("Why is B-weighting rarely used now?", "It was intended for medium levels but added little practical value; IEC 61672 dropped it.")])
    eq(r"R_A(f)=\frac{12194^2f^4}{(f^2+20.6^2)\sqrt{(f^2+107.7^2)(f^2+737.9^2)}(f^2+12194^2)},\quad A=20\log R_A+2.00")

with tb:
    st.markdown("### Live demo: analyse your own microphone")
    st.markdown('<span class="sim-badge">UNCALIBRATED — relative levels only (phone/laptop mics are not measurement microphones)</span>',
                unsafe_allow_html=True)
    st.markdown("Record a few seconds (e.g. hum a tone, clap, or play the 450X whine from the Unit IV page) and see the spectrum, "
                "1/3-octave bands and the A-weighted level relative to full scale.")
    audio = st.audio_input("Record", sample_rate=44100)
    if audio is not None:
        x, fsr = sig.read_wav(audio.getvalue())
        if len(x) < fsr * 0.3:
            st.warning("Recording is too short — record at least half a second.")
        else:
            f, A_ = sig.amplitude_spectrum(x, fsr, "Hanning")
            fig = go.Figure(go.Scatter(x=f[1:], y=20 * np.log10(A_[1:] + 1e-12)))
            fig.update_xaxes(type="log", range=[np.log10(20), np.log10(fsr / 2)])
            show(fig_layout(fig, "Amplitude spectrum (dBFS)", "f (Hz)", "dB re full scale", 320, legend_top=False))
            cen, Lb = ac.band_levels(x, fsr, 3)
            fig = go.Figure()
            fig.add_bar(x=[f"{c_:g}" for c_ in cen], y=Lb, name="Z")
            fig.add_bar(x=[f"{c_:g}" for c_ in cen], y=Lb + ac.weighting_db(cen, "A"), name="A-weighted")
            show(fig_layout(fig, "1/3-octave bands (dBFS)", "band (Hz)", "dBFS", 320))
            pk = f[np.argmax(A_[1:]) + 1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Overall (Z)", f"{ac.db_add(Lb):.1f} dBFS")
            c2.metric("Overall (A)", f"{ac.weighted_level(Lb, cen, 'A'):.1f} dBFS(A)")
            c3.metric("Dominant frequency", f"{pk:.0f} Hz")
    else:
        st.info("Click the microphone to start; your browser will ask for permission. Nothing is stored.")
