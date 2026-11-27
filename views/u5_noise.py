import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import acoustics as ac
from core import headline, noise
from core import params as prm
from ui.common import cards, eq, fig_layout, header, show, study, table


@st.cache_data(show_spinner=False)
def _traffic(leq):
    t, p = noise.synth_traffic_pressure(30.0, 8000, leq, 5)
    return t, p, noise.weight_signal(p, 8000, "A")


header("Noise & control", "Unit V · Noise Measurement & Control",
       "How much noise a delivery rider takes in, how it's measured, and what actually reduces it.")

s = study(["Rider's daily dose", "Sound level meter", "Other instruments", "Reduce the noise"], "u5")

if s == "Rider's daily dose":
    segs, levels, hours, _ = headline.delivery_rider_day()
    default = pd.DataFrame([{"Activity": n, "Hours": h, "Speed (km/h)": max(v_, 0), "Level if stopped (dB(A))": round(L, 1)}
                            for (n, h, v_), L in zip(segs, levels)])
    prot = st.session_state.get("prot", 0)
    df = st.session_state.get("dose_df", default)
    Ls, Hs = [], []
    for _, row in df.dropna(subset=["Hours"]).iterrows():
        v_ = float(row["Speed (km/h)"] or 0)
        L = noise.rider_ear_level(v_, prm.v("traffic_leq_day"), ear_red=prot) if v_ > 0 else float(row["Level if stopped (dB(A))"])
        Ls.append(L)
        Hs.append(float(row["Hours"]))
    (Dn, tn), (Dk, tk) = [noise.dose(Ls, Hs, Lc, q) for Lc, q in noise.CRITERIA.values()]
    cards([
        {"label": "Daily dose (NIOSH)", "value": f"{Dn:.0f}", "unit": "%", "pill": "OK" if Dn < 100 else "over limit",
         "tone": "good" if Dn < 50 else ("warn" if Dn < 100 else "bad"), "note": f"8-h average {tn:.0f} dB(A)"},
        {"label": "Daily dose (Karnataka Factories Rules)", "value": f"{Dk:.0f}", "unit": "%", "pill": "OK" if Dk < 100 else "over limit",
         "tone": "good" if Dk < 100 else "bad", "note": "90 dB(A), 5 dB exchange"},
    ])
    prot = st.slider("Hearing protection while riding (dB)", 0, 20, 0, key="prot")
    with st.expander("Edit the day", expanded=False):
        edited = st.data_editor(default, num_rows="dynamic", width="stretch", key="dose_ed", hide_index=True)
        if not edited.equals(st.session_state.get("dose_df", default)):
            st.session_state.dose_df = edited
            st.rerun()
    fig = go.Figure(go.Bar(x=list(df["Activity"]), y=Ls, text=[f"{L:.0f} dB · {h:g} h" for L, h in zip(Ls, Hs)],
                           textposition="inside", insidetextanchor="end", marker_color="#0B6E4F", textfont=dict(color="white")))
    fig.add_hline(y=85, line_dash="dash", annotation_text="85 dB(A)")
    fig.update_yaxes(range=[50, 100])
    show(fig_layout(fig, "Level at the ear by activity (riding = wind ⊕ traffic ⊕ whine)", None, "dB(A)", 320, legend_top=False))
    with st.expander("Details"):
        eq(r"D=100\sum\frac{C_i}{T_i},\quad T_i=\frac{8}{2^{(L_i-L_c)/q}}\ \text{h}")
        st.caption("NIOSH: L_c = 85 dB(A), q = 3 dB. Wind ≈ 90 dB(A) at 60 km/h, +47 dB per decade of speed. "
                   "Traffic 74 dB(A) (Bengaluru junction surveys).")

elif s == "Sound level meter":
    curve = st.segmented_control("Weighting", ["A", "C", "Z"], default="A") or "A"
    t, p, pA = _traffic(prm.v("traffic_leq_day"))
    pw = pA if curve == "A" else (noise.weight_signal(p, 8000, "C") if curve == "C" else p)
    LF = noise.time_weighted_level(pw, 8000, 0.125)
    LS = noise.time_weighted_level(pw, 8000, 1.0)
    Leq_ = noise.leq(pw)
    stt = noise.percentile_levels(LF[8000:])
    cards([{"label": f"L{curve}eq", "value": f"{Leq_:.1f}", "unit": "dB"},
           {"label": "L10 (noisy moments)", "value": f"{stt['L10']:.1f}", "unit": "dB"},
           {"label": "L90 (background)", "value": f"{stt['L90']:.1f}", "unit": "dB"}])
    fig = go.Figure()
    fig.add_scatter(x=t[::40], y=LF[::40], name="Fast (0.125 s)", line=dict(width=1.3))
    fig.add_scatter(x=t[::40], y=LS[::40], name="Slow (1 s)", line=dict(width=3))
    fig.add_hline(y=Leq_, line_dash="dash")
    fig.update_yaxes(range=[Leq_ - 15, Leq_ + 22])
    show(fig_layout(fig, "30 s at a Bengaluru kerb: horns spike the Fast reading, Slow smooths them", "t (s)", "dB", 330))
    with st.expander("Details"):
        eq(r"L_\tau(t)=10\log\frac{\frac1\tau\int p_w^2e^{-(t-\xi)/\tau}d\xi}{p_0^2},\qquad L_{eq}=10\log\frac1T\int\frac{p_w^2}{p_0^2}dt")

elif s == "Other instruments":
    tool = st.radio("Instrument", ["Octave-band analyser", "Intensity probe", "Sound power (ISO 3744)"], horizontal=True)
    if tool == "Octave-band analyser":
        t, p, pA = _traffic(prm.v("traffic_leq_day"))
        cen, Lb = ac.band_levels(p, 8000, 1, ref=ac.P_REF)
        A = np.array([float(ac.weighting_db([c_], "A")[0]) for c_ in cen])
        fig = go.Figure()
        fig.add_bar(x=[f"{c_:g}" for c_ in cen], y=Lb, name="linear", marker_color="#B9D4C9")
        fig.add_bar(x=[f"{c_:g}" for c_ in cen], y=Lb + A, name="A-weighted", marker_color="#0B6E4F")
        show(fig_layout(fig, f"Traffic octave bands · total {ac.weighted_level(Lb, cen, 'A'):.1f} dB(A)", "band (Hz)", "dB", 320))
    elif tool == "Intensity probe":
        dr = st.select_slider("Microphone spacer (mm)", [6, 12, 25, 50], 12)
        ff = np.logspace(np.log10(50), 4, 200)
        err = 10 * np.log10(noise.pp_intensity_error(2 * np.pi * ff / 343 * dr / 1000))
        fig = go.Figure(go.Scatter(x=ff, y=err, line=dict(width=3, color="#0B6E4F")))
        fig.add_hrect(y0=-1, y1=1, fillcolor="#E3F4EC", opacity=0.7, line_width=0, layer="below")
        fig.update_xaxes(type="log")
        fig.update_yaxes(range=[-8, 2])
        show(fig_layout(fig, "Two-mic probe error: small spacer for high f, big spacer for low f", "f (Hz)", "error (dB)", 300, legend_top=False))
        eq(r"\hat I=-\frac{1}{\rho_0\Delta r}\overline{\tfrac{p_1+p_2}{2}\int(p_2-p_1)dt},\qquad \hat I/I=\frac{\sin k\Delta r}{k\Delta r}")
    else:
        r_h = st.slider("Hemisphere radius (m)", 1.0, 4.0, 2.0, 0.5)
        pos, Lm = noise.simulate_iso3744(82.0, r_h, 55.0)
        K1 = noise.background_correction(ac.db_average(Lm) - 55.0)
        Lw, Lbar, S = noise.sound_power_from_spl(Lm, r_h, K1=K1)
        cards([{"label": "Sound power of 450X drive (50 km/h, dyno)", "value": f"{Lw:.1f}", "unit": "dB(A)",
                "note": f"from 10 mics, L̄p = {Lbar:.1f} dB, S = {S:.1f} m²"}])
        eq(r"L_W=\overline{L_p}+10\log\frac{S}{S_0}-K_1-K_2,\qquad S=2\pi r^2")

else:
    Lride = noise.rider_ear_level(40, prm.v("traffic_leq_day"))
    TLp = float(noise.mass_law_tl(noise.SURFACE_DENSITY["ABS body panel 3 mm"], ac.whine_frequencies(30)[1][2]))
    alpha = float(np.interp(ac.whine_frequencies(30)[1][2], noise.ABS_BANDS, noise.ABSORPTION["PU acoustic foam 25 mm"]))
    rows = []
    for m_, where, path, red, basis in noise.CONTROL_MEASURES:
        rows.append({"Fix": m_, "Type": where, "Cuts": path, "dB": float(noise.enclosure_il(TLp, alpha)) if red is None else red})
    pick = st.multiselect("Apply fixes", [r["Fix"] for r in rows],
                          default=["Ear-muff inserts inside the helmet", "Neck-seal / visor-seal helmet modification"])
    wind = sum(r["dB"] for r in rows if r["Fix"] in pick and "Wind noise" in r["Cuts"])
    whine = sum(r["dB"] for r in rows if r["Fix"] in pick and ("Motor" in r["Cuts"] or "Belt" in r["Cuts"]))
    ear = max([r["dB"] for r in rows if r["Fix"] in pick and r["Type"] == "Receiver"] or [0])
    Lfix = noise.rider_ear_level(40, prm.v("traffic_leq_day"), wind_red=wind, whine_red=whine, ear_red=ear)
    cards([{"label": "At the ear, 40 km/h", "value": f"{Lride:.1f} → {Lfix:.1f}", "unit": "dB(A)",
            "pill": f"−{Lride-Lfix:.1f} dB", "tone": "good"}])
    table(rows, {"dB": "{:.1f}"})
    st.caption("Receiver fixes (ear protection) work best because wind noise dominates. Motor fixes barely change the total. "
               "Basis and sources for each fix are on Assumptions & sources.")
    with st.expander("Insulation & absorption calculators"):
        c1, c2 = st.columns(2)
        with c1:
            mat = st.selectbox("Panel", list(noise.SURFACE_DENSITY))
            ff = np.logspace(np.log10(63), np.log10(8000), 100)
            fig = go.Figure(go.Scatter(x=ff, y=noise.mass_law_tl(noise.SURFACE_DENSITY[mat], ff), line=dict(width=3)))
            fig.update_xaxes(type="log")
            show(fig_layout(fig, "Mass law: +6 dB per doubling", "f (Hz)", "TL (dB)", 260, legend_top=False))
        with c2:
            mat2 = st.selectbox("Absorber on 30 % of a 60 m³ room", list(noise.ABSORPTION), index=5)
            base = np.array(noise.ABSORPTION["Painted concrete"])
            a_avg = 0.7 * base + 0.3 * np.array(noise.ABSORPTION[mat2])
            NR = 10 * np.log10(noise.room_constant(100, a_avg) / noise.room_constant(100, base))
            fig = go.Figure(go.Bar(x=[str(b) for b in noise.ABS_BANDS], y=NR, marker_color="#0B6E4F"))
            show(fig_layout(fig, "Reverberant level reduction", "band (Hz)", "dB", 260, legend_top=False))
        eq(r"TL=20\log(m_sf)-47,\quad R=\frac{S\bar\alpha}{1-\bar\alpha},\quad \Delta L=10\log\frac{R_2}{R_1},\quad T_{60}=\frac{0.161V}{S\bar\alpha}")
    with st.expander("Impact on humans & limits"):
        table([{"dB(A)": "50 / 40", "What": "Silence-zone limit, day / night (Noise Rules 2000)"},
               {"dB(A)": "70–80", "What": "Bengaluru junctions. RVCE station read 82 at night: stress, sleep loss, speech interference"},
               {"dB(A)": "85", "What": "NIOSH 8-h limit: hearing-loss risk"},
               {"dB(A)": "90+", "What": "Helmet wind noise above 60 km/h: temporary threshold shift, tinnitus"}])
