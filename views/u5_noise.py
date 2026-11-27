import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import acoustics as ac
from core import headline, noise
from core import params as prm
from ui.common import eq, fig_layout, header, show, source_note, table


@st.cache_data(show_spinner=False)
def _traffic(leq, seed):
    t, p = noise.synth_traffic_pressure(30.0, 8000, leq, seed)
    pA = noise.weight_signal(p, 8000, "A")
    return t, p, pA


header("Noise measurement & control", "UNIT V · Noise Measurement & Control",
       "Sound level meter · intensity meter · octave-band analyser · dosimeter · sound power · impact on humans · "
       "control strategy · absorption & insulation")

segs, levels, hours, doses = headline.delivery_rider_day()
dN = doses["NIOSH REL (85 dB(A), 3 dB exchange)"]
dK = doses["Karnataka Factories Rules / OSHA (90 dB(A), 5 dB exchange)"]
c1, c2, c3 = st.columns(3)
c1.metric("Delivery rider 9-h day — NIOSH dose", f"{dN[0]:.0f} %", f"TWA {dN[1]:.1f} dB(A)", delta_color="off")
c2.metric("Karnataka Factories Rules dose", f"{dK[0]:.0f} %", f"TWA {dK[1]:.1f} dB(A)", delta_color="off")
c3.metric("KSPCB RVCE station (night)", f"{prm.v('rvce_station_night'):.0f} dB(A)", "silence-zone limit 40", delta_color="inverse")
st.caption("Results first: riding itself (helmet wind noise at 25–40 km/h) drives the dose; the EV's quiet motor is not the problem. "
           "Edit the day on the **Dosimeter** tab.")

tabs = st.tabs(["Sound level meter", "Intensity meter", "Octave-band analyser", "Dosimeter", "Sound power (ISO 3744)",
                "Impact on humans", "Control, absorption & insulation"])

with tabs[0]:
    a, b = st.columns([1, 2])
    with a:
        leq_t = st.slider("Roadside traffic Leq (dB)", 60.0, 85.0, prm.v("traffic_leq_day"), 0.5)
        seed = st.number_input("Random seed (new traffic)", 1, 99, 5)
        curve = st.radio("Frequency weighting", ["A", "C", "Z"], horizontal=True)
    t, p, pA = _traffic(leq_t, int(seed))
    pw = pA if curve == "A" else (noise.weight_signal(p, 8000, "C") if curve == "C" else p)
    LF = noise.time_weighted_level(pw, 8000, noise.TIME_CONSTANTS["Fast"])
    LS = noise.time_weighted_level(pw, 8000, noise.TIME_CONSTANTS["Slow"])
    LI = noise.time_weighted_level(pw, 8000, noise.TIME_CONSTANTS["Impulse"])
    dec = 40
    with b:
        fig = go.Figure()
        fig.add_scatter(x=t[::dec], y=LI[::dec], name="Impulse (35 ms)", line=dict(width=0.8))
        fig.add_scatter(x=t[::dec], y=LF[::dec], name="Fast (125 ms)", line=dict(width=1.4))
        fig.add_scatter(x=t[::dec], y=LS[::dec], name="Slow (1 s)", line=dict(width=2.4))
        Leq_ = noise.leq(pw)
        fig.add_hline(y=Leq_, line_dash="dash", annotation_text=f"L{curve}eq = {Leq_:.1f} dB")
        fig.update_yaxes(range=[Leq_ - 20, Leq_ + 25])
        show(fig_layout(fig, "Virtual SLM at the kerb: horns and a scooter pass-by", "t (s)", f"L{curve} (dB)", 360))
    stats = noise.percentile_levels(LF[8000:])
    table([{"Index": k, "Value (dB)": v} for k, v in {f"L{curve}eq": Leq_, **stats}.items()], {"Value (dB)": "{:.1f}"})
    eq(r"L_{\tau}(t)=10\log\frac{\frac1\tau\int_{-\infty}^{t}p_w^2(\xi)e^{-(t-\xi)/\tau}d\xi}{p_0^2},\quad L_{eq}=10\log\frac{1}{T}\int_0^T\frac{p_w^2}{p_0^2}dt",
       "Fast τ = 0.125 s, Slow τ = 1 s, Impulse 35 ms rise (IEC 61672). L10/L90: level exceeded 10 %/90 % of the time.")

with tabs[1]:
    a, b = st.columns([1, 1.6])
    with a:
        dr = st.select_slider("Spacer Δr (mm)", [6, 12, 25, 50], 12)
        pm = st.slider("Microphone phase mismatch (°)", 0.0, 1.0, 0.05, 0.01)
        refl = st.slider("Reflected-wave amplitude (reactive field)", 0.0, 0.9, 0.0, 0.05)
    ff = np.logspace(np.log10(50), np.log10(10000), 40)
    rows = [noise.pp_probe_measurement(f_, dr / 1000, 80, reflection=refl, phase_mismatch_deg=pm, T=0.2) for f_ in ff]
    err = [10 * np.log10(max(m_, 1e-30) / it) if m_ > 0 else np.nan for m_, it in rows]
    with b:
        fig = go.Figure()
        fig.add_scatter(x=ff, y=err, name="simulated probe error", mode="lines+markers")
        fig.add_scatter(x=ff, y=10 * np.log10(noise.pp_intensity_error(2 * np.pi * ff / 343 * dr / 1000)), name="finite-difference limit sin(kΔr)/kΔr",
                        line=dict(dash="dot"))
        fig.add_hrect(y0=-1, y1=1, fillcolor="#0B6E4F", opacity=0.08, line_width=0, annotation_text="±1 dB")
        fig.update_xaxes(type="log")
        fig.update_yaxes(range=[-8, 4])
        show(fig_layout(fig, "Two-microphone (p–p) intensity probe error", "f (Hz)", "L_I error (dB)", 350))
    st.caption("High-frequency limit from the finite difference (kΔr ≲ 1); low-frequency limit from phase mismatch, "
               "worse in reactive fields — choose a large spacer for low f, a small one for high f.")
    eq(r"\hat u=-\frac{1}{\rho_0\Delta r}\int (p_2-p_1)dt,\quad \hat I=\overline{\frac{p_1+p_2}{2}\,\hat u},\quad \frac{\hat I}{I}=\frac{\sin k\Delta r}{k\Delta r}")

with tabs[2]:
    t, p, pA = _traffic(prm.v("traffic_leq_day"), 5)
    cen, Lb = ac.band_levels(p, 8000, 1, ref=ac.P_REF)
    cen3, Lb3 = ac.band_levels(p, 8000, 3, ref=ac.P_REF)
    fig = go.Figure()
    fig.add_bar(x=[f"{c_:g}" for c_ in cen3], y=Lb3, name="1/3-octave", marker_color="#9DC3B4")
    fig.add_scatter(x=[f"{c_:g}" for c_ in cen], y=Lb, name="octave", mode="markers", marker=dict(size=12, color="#0B6E4F"))
    show(fig_layout(fig, "Octave-band analysis of kerbside traffic (synthetic)", "band (Hz)", "Lp (dB)", 340))
    table([{"Octave (Hz)": c_, "Lp (dB)": l, "A-corr (dB)": float(ac.weighting_db([c_], 'A')[0]), "LpA (dB)": l + float(ac.weighting_db([c_], 'A')[0])}
           for c_, l in zip(cen, Lb)], {"Lp (dB)": "{:.1f}", "A-corr (dB)": "{:+.1f}", "LpA (dB)": "{:.1f}"})
    st.markdown(f"Σ bands = **{ac.db_add(Lb):.1f} dB(Z)** · A-weighted **{ac.weighted_level(Lb, cen, 'A'):.1f} dB(A)** "
                f"(time-domain check L_Aeq = {noise.leq(pA):.1f} dB(A))")

with tabs[3]:
    st.markdown("Edit the day. Levels for riding segments are computed as **wind (speed) ⊕ traffic ⊕ motor whine**; "
                "fixed-level rows use the level you type.")
    default = pd.DataFrame([{"Activity": n, "Hours": h, "Speed (km/h)": max(v_, 0), "Level dB(A) (if not riding)": round(L, 1)}
                            for (n, h, v_), L in zip(segs, levels)])
    df = st.data_editor(default, num_rows="dynamic", width="stretch", key="dose_ed",
                        column_config={"Hours": st.column_config.NumberColumn(min_value=0.0, max_value=16.0, step=0.25),
                                       "Speed (km/h)": st.column_config.NumberColumn(min_value=0, max_value=90, step=5)})
    Ls, Hs = [], []
    for _, row in df.dropna(subset=["Hours"]).iterrows():
        v_ = float(row["Speed (km/h)"] or 0)
        L = noise.rider_ear_level(v_, prm.v("traffic_leq_day")) if v_ > 0 else float(row["Level dB(A) (if not riding)"])
        Ls.append(L)
        Hs.append(float(row["Hours"]))
    prot = st.slider("Hearing protection attenuation while riding (dB)", 0, 20, 0)
    Ls_p = [L - prot if v_ > 0 else L for L, v_ in zip(Ls, df["Speed (km/h)"].fillna(0))]
    res = []
    for crit, (Lc, q) in noise.CRITERIA.items():
        D, twa = noise.dose(Ls_p, Hs, Lc, q)
        res.append({"Criterion": crit, "Daily dose (%)": D, "8-h TWA (dB(A))": twa,
                    "Status": "exceeds" if D > 100 else ("action level" if D > 50 else "OK")})
    table(res, {"Daily dose (%)": "{:.0f}", "8-h TWA (dB(A))": "{:.1f}"})
    fig = go.Figure()
    fig.add_bar(x=list(df["Activity"]), y=Ls_p, text=[f"{h:g} h" for h in Hs], textposition="outside")
    fig.add_hline(y=85, line_dash="dash", annotation_text="85 dB(A) NIOSH REL")
    fig.add_hline(y=90, line_dash="dot", annotation_text="90 dB(A) KFR / OSHA")
    show(fig_layout(fig, "Level by activity", None, "dB(A)", 320))
    eq(r"D=100\sum_i\frac{C_i}{T_i},\quad T_i=\frac{8}{2^{(L_i-L_c)/q}}\ \text{h},\quad TWA=L_c+\frac{q}{\log_{10}2}\log_{10}\frac{D}{100}",
       "NIOSH: L_c = 85 dB(A), q = 3 dB. Karnataka Factories Rules / OSHA: L_c = 90 dB(A), q = 5 dB.")
    source_note("Wind noise ≈ 90 dB(A) at 60 km/h, +47 dB/decade (helmet studies). Traffic 74 dB(A): Bengaluru junction Leq 71.7–76.6.")

with tabs[4]:
    a, b = st.columns([1, 1.4])
    with a:
        Lw_true = st.slider("True Lw of 450X on a roller dyno at 50 km/h (dB(A)) — hidden 'answer'", 70.0, 95.0, 82.0, 0.5)
        r_h = st.slider("Hemisphere radius r (m)", 1.0, 4.0, 2.0, 0.5)
        Lbg = st.slider("Background level (dB(A))", 40.0, 75.0, 55.0, 1.0)
        pos, Lmeas = noise.simulate_iso3744(Lw_true, r_h, Lbg)
        dL = ac.db_average(Lmeas) - Lbg
        K1 = noise.background_correction(dL)
        Lw_est, Lbar, S = noise.sound_power_from_spl(Lmeas, r_h, K1=K1)
        st.metric("Estimated Lw", f"{Lw_est:.1f} dB(A)", f"{Lw_est-Lw_true:+.2f} dB vs true", delta_color="off")
        st.caption(f"L̄p = {Lbar:.2f} dB, S = 2πr² = {S:.2f} m², ΔL = {dL:.1f} dB → K₁ = {K1:.2f} dB"
                   + ("" if dL >= 6 else " — ΔL < 6 dB: measurement not valid per ISO 3744"))
    with b:
        fig = go.Figure(go.Scatter3d(x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode="markers+text",
                                     text=[f"{i+1}: {L:.1f}" for i, L in enumerate(Lmeas)],
                                     marker=dict(size=5, color=Lmeas, colorscale="Viridis")))
        fig.update_layout(scene=dict(aspectmode="data"))
        show(fig_layout(fig, "ISO 3744 key microphone positions (hemisphere)", height=360, legend_top=False))
    table([{"Pos": i + 1, "x (m)": p_[0], "y (m)": p_[1], "z (m)": p_[2], "Lp measured (dB(A))": L} for i, (p_, L) in enumerate(zip(pos, Lmeas))],
          {"x (m)": "{:.2f}", "y (m)": "{:.2f}", "z (m)": "{:.2f}", "Lp measured (dB(A))": "{:.1f}"})
    eq(r"\overline{L_p}=10\log\frac1N\sum 10^{L_{pi}/10},\quad L_W=\overline{L_p}-K_1-K_2+10\log\frac{S}{S_0},\quad K_1=-10\log(1-10^{-0.1\Delta L})")

with tabs[5]:
    table([
        {"Level dB(A)": "30–40", "Typical situation": "Quiet bedroom", "Effect": "Sleep undisturbed (WHO night guideline 40 dB Lnight)"},
        {"Level dB(A)": "55–65", "Typical situation": "CPCB commercial-zone day limit 65", "Effect": "Annoyance; speech needs raised voice at 1 m"},
        {"Level dB(A)": "70–80", "Typical situation": "Bengaluru junction / RVCE station 82 at night", "Effect": "Speech interference, stress, sleep disturbance; BP rise with long-term exposure"},
        {"Level dB(A)": "85", "Typical situation": "Helmet at ≈ 45 km/h", "Effect": "NIOSH REL for 8 h — risk of noise-induced hearing loss (NIHL)"},
        {"Level dB(A)": "90–100", "Typical situation": "Helmet at 60–100 km/h", "Effect": "Temporary threshold shift after ~1 h; tinnitus"},
        {"Level dB(A)": "> 115", "Typical situation": "Horn at 1 m", "Effect": "No unprotected exposure permitted (KFR)"},
        {"Level dB(A)": "140 peak", "Typical situation": "Impulse", "Effect": "Immediate acoustic trauma"},
    ])
    table([{"Zone (Noise Rules 2000)": z_, "Day dB(A) Leq": d_, "Night dB(A) Leq": n_} for z_, d_, n_ in
           [("Industrial", 75, 70), ("Commercial", 65, 55), ("Residential", 55, 45), ("Silence (RVCE campus area)", 50, 40)]])
    st.caption("Sources: Noise Pollution (Regulation & Control) Rules 2000; KSPCB station data reported by The Hindu; "
               "NIOSH 1998; Karnataka Factories Rules.")

with tabs[6]:
    st.markdown("**Strategy: source → path → receiver.** Predicted reductions for realistic fixes on a 450X delivery shift:")
    TLp = float(noise.mass_law_tl(noise.SURFACE_DENSITY["ABS body panel 3 mm"], ac.whine_frequencies(30)[1][2]))
    alpha_belt = float(np.interp(ac.whine_frequencies(30)[1][2], noise.ABS_BANDS, noise.ABSORPTION["PU acoustic foam 25 mm"]))
    il_belt = float(noise.enclosure_il(TLp, alpha_belt))
    rows = []
    for m_, where, path, red, basis in noise.CONTROL_MEASURES:
        rows.append({"Measure": m_, "Where": where, "Acts on": path, "Predicted reduction (dB)": il_belt if red is None else red, "Basis": basis})
    table(rows, {"Predicted reduction (dB)": "{:.1f}"})
    Lride = noise.rider_ear_level(40, prm.v("traffic_leq_day"))
    Lfix = noise.rider_ear_level(40, prm.v("traffic_leq_day"), wind_red=5, whine_red=8, ear_red=10)
    st.success(f"At 40 km/h the at-ear level drops from **{Lride:.1f}** to **{Lfix:.1f} dB(A)** with neck seal + skewed rotor + ear-muff inserts.")
    c1_, c2_ = st.columns(2)
    with c1_:
        st.markdown("**Insulation — mass law**")
        mat = st.selectbox("Panel", list(noise.SURFACE_DENSITY))
        ms_ = noise.SURFACE_DENSITY[mat]
        ff = np.logspace(np.log10(63), np.log10(8000), 200)
        fig = go.Figure()
        fig.add_scatter(x=ff, y=noise.mass_law_tl(ms_, ff), name="field incidence")
        fig.add_scatter(x=ff, y=noise.mass_law_tl(ms_, ff, field=False), name="normal incidence", line=dict(dash="dot"))
        fig.update_xaxes(type="log")
        show(fig_layout(fig, f"TL of {mat} ({ms_} kg/m²): +6 dB per doubling of mass or frequency", "f (Hz)", "TL (dB)", 300))
    with c2_:
        st.markdown("**Absorption — room/garage treatment (Sabine)**")
        V = st.slider("Room volume V (m³)", 20.0, 300.0, 60.0, 5.0)
        S_ = st.slider("Room surface S (m²)", 40.0, 300.0, 100.0, 5.0)
        mat2 = st.selectbox("Treatment on 30 % of surfaces", list(noise.ABSORPTION), index=5)
        base = np.array(noise.ABSORPTION["Painted concrete"])
        a_avg = 0.7 * base + 0.3 * np.array(noise.ABSORPTION[mat2])
        T60b = noise.sabine_t60(V, S_, base)
        T60t = noise.sabine_t60(V, S_, a_avg)
        NR = 10 * np.log10(noise.room_constant(S_, a_avg) / noise.room_constant(S_, base))
        table([{"Band (Hz)": int(f_), "ᾱ before": b_, "ᾱ after": a_, "T60 before (s)": t1_, "T60 after (s)": t2_, "Reverberant ΔL (dB)": n_}
               for f_, b_, a_, t1_, t2_, n_ in zip(noise.ABS_BANDS, base, a_avg, T60b, T60t, NR)],
              {"ᾱ before": "{:.2f}", "ᾱ after": "{:.2f}", "T60 before (s)": "{:.2f}", "T60 after (s)": "{:.2f}", "Reverberant ΔL (dB)": "{:.1f}"})
    eq(r"TL=20\log(m_sf)-47\ \text{(field)},\quad T_{60}=\frac{0.161V}{S\bar\alpha},\quad R=\frac{S\bar\alpha}{1-\bar\alpha},\quad \Delta L=10\log\frac{R_2}{R_1},\quad IL_{encl}\approx TL+10\log\bar\alpha")
