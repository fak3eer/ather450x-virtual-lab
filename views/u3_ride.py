import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import params as prm
from core import ride
from ui import cached
from ui.common import eq, fig_layout, header, show, source_note, table

header("Road ride on Bengaluru roads — ISO 2631-1 comfort", "UNIT III · Multi-DOF application",
       "Half-scooter + rider model (bounce, pitch, two wheel-hop DOFs, rider; + pillion) on ISO 8608 roads, humps and potholes")

c0, c1, c2, c3 = st.columns([1.2, 1, 1, 0.8])
kind = c0.selectbox("Road input", ["ISO 8608 random road", "Speed hump", "Pothole"])
cls = c1.selectbox("ISO 8608 class", list(prm.ISO8608_CLASSES), index=2, disabled=kind != "ISO 8608 random road")
speed = c2.slider("Speed (km/h)", 10, 80, 30, 5)
pillion = c3.toggle("Pillion", value=False)
hump_h, hump_w, pot_d = 0.10, 3.7, 0.05
if kind == "Speed hump":
    h1, h2 = st.columns(2)
    hump_h = h1.slider("Hump height (mm)", 50, 150, 100, 5) / 1000
    hump_w = h2.slider("Hump chord (m)", 1.0, 5.0, 3.7, 0.1,
                       help="IRC:99-2018: 3.7 m chord, 100 mm height. Many local humps are shorter and steeper.")
elif kind == "Pothole":
    pot_d = st.slider("Pothole depth (mm)", 20, 120, 50, 5) / 1000

x, z, sim, met = cached.road_sim(kind, cls, speed, pillion, 300.0, 7, hump_h, hump_w, pot_d)

transient = kind != "ISO 8608 random road"
main_val = met["MTVV"] if transient else met["aw_rms"]
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Weighted r.m.s. a_w", f"{met['aw_rms']:.2f} m/s²")
k2.metric("MTVV (1 s)", f"{met['MTVV']:.2f} m/s²")
k3.metric("VDV", f"{met['VDV']:.2f} m/s^1.75")
k4.metric("Crest factor", f"{met['crest']:.1f}", "≤ 9 basic method OK" if met["basic_ok"] else "> 9 use VDV/MTVV",
          delta_color="normal" if met["basic_ok"] else "inverse")
k5.metric("ISO 2631 verdict", prm.comfort_verdict(main_val), "on MTVV" if transient else "on a_w", delta_color="off")
if met["liftoff_r"] or met["liftoff_f"]:
    st.error(f"Wheel lift-off: {'rear ' if met['liftoff_r'] else ''}{'front' if met['liftoff_f'] else ''} tyre load drops to zero — "
             "road-holding and braking are lost for a moment.", icon="⚠️")
if pillion and "pillion" in met:
    st.info(f"Pillion: a_w = {met['pillion']['aw_rms']:.2f} m/s², MTVV = {met['pillion']['MTVV']:.2f} m/s² → "
            f"{prm.comfort_verdict(met['pillion']['MTVV'] if transient else met['pillion']['aw_rms'])} "
            "(the pillion sits behind the rear axle line where pitch adds to bounce).")

fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                    subplot_titles=("Road under front / rear wheel (mm)", "Rider acceleration (m/s²)",
                                    "Rear suspension travel (mm)", "Rear tyre load (N)"))
t = sim["t"]
fig.add_scatter(x=t, y=1000 * sim["yf"], name="front wheel road", row=1, col=1)
fig.add_scatter(x=t, y=1000 * sim["yr"], name="rear wheel road", row=1, col=1)
fig.add_scatter(x=t, y=sim["a_seat"], name="unweighted", row=2, col=1, line=dict(width=1))
fig.add_scatter(x=t, y=met["aw_t"], name="Wk-weighted", row=2, col=1, line=dict(width=1.6))
fig.add_scatter(x=t, y=1000 * sim["travel_r"], name="travel", row=3, col=1)
fig.add_hline(y=1000 * prm.v("rear_travel") / 2, line_dash="dot", row=3, col=1)
fig.add_hline(y=-1000 * prm.v("rear_travel") / 2, line_dash="dot", row=3, col=1)
fig.add_scatter(x=t, y=sim["static_r"] - sim["tyre_r"], name="tyre load", row=4, col=1)
fig.add_hline(y=0, line_color="#B23A48", row=4, col=1)
if not transient:
    fig.update_xaxes(range=[0, min(t[-1], 12)])
fig_layout(fig, None, height=760)
fig.update_xaxes(title_text="t (s)", row=4, col=1)
show(fig)
source_note("Rear travel limits ±45 mm about static (assumed 90 mm total). Tyre load = static share − k_t (z_u − y). "
            "Road smoothed by a 0.10 m contact-patch (envelopment) filter.")

tA, tB, tC, tD, tE = st.tabs(["PSD response & Wk", "Comfort map (road × speed)", "Rider vs rider + pillion",
                              "Design sweep & optimum damping", "Model & equations"])
with tA:
    r = cached.psd_ride(cls, speed, pillion)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=r["f"], y=r["Ga"], name="rider accel PSD (unweighted)", secondary_y=False)
    fig.add_scatter(x=r["f"], y=r["Gaw"], name="Wk-weighted PSD", secondary_y=False)
    fig.add_scatter(x=r["f"], y=np.abs(ride.wk_response(r["f"])), name="|Wk|", line=dict(dash="dot"), secondary_y=True)
    fig.update_xaxes(type="log", title_text="f (Hz)")
    fig.update_yaxes(type="log", title_text="PSD ((m/s²)²/Hz)", secondary_y=False)
    fig.update_yaxes(title_text="|Wk|", range=[0, 1.2], secondary_y=True)
    fig_layout(fig, f"Frequency-domain ride: class {cls.split()[0]}, {speed} km/h → a_w = {r['aw']:.3f} m/s² ({r['verdict']})", height=400)
    show(fig)
    st.caption("Peaks: ~2 Hz body bounce/pitch, ~4–6 Hz rider-on-seat (where Wk is largest), ~17 Hz wheel hop. "
               "The PSD method and the time simulation agree within 1 % (see Validation).")
with tB:
    rows = cached.road_speed_table(pillion)
    cols = [c for c in rows[0] if c != "Road class"]
    Z = np.array([[rw[c] for c in cols] for rw in rows])
    fig = go.Figure(go.Heatmap(z=Z, x=cols, y=[rw["Road class"] for rw in rows], colorscale="RdYlGn_r",
                               zmin=0, zmax=2.5, text=[[f"{v:.2f}<br>{prm.comfort_verdict(v).replace(' uncomfortable','')}" for v in rw_] for rw_ in Z],
                               texttemplate="%{text}", colorbar=dict(title="a_w m/s²")))
    show(fig_layout(fig, "ISO 2631-1 a_w (m/s²) and comfort verdict by road class and speed", height=380, legend_top=False))
    table([{"a_w (m/s²)": f"< {lim}" if np.isfinite(lim) else "> 2.5", "ISO 2631-1 Annex C": txt} for lim, txt in prm.ISO2631_COMFORT])
with tC:
    sp = [20, 30, 40, 50, 60]
    rows = []
    for s in sp:
        a1 = cached.psd_ride(cls, s, False)["aw"]
        a2 = cached.psd_ride(cls, s, True)["aw"]
        a3 = cached.psd_ride(cls, s, True, who="pillion")["aw"]
        rows.append({"Speed (km/h)": s, "Rider only — rider a_w": a1, "Rider + pillion — rider a_w": a2,
                     "Rider + pillion — pillion a_w": a3})
    fig = go.Figure()
    for k in list(rows[0])[1:]:
        fig.add_scatter(x=sp, y=[r_[k] for r_ in rows], mode="lines+markers", name=k)
    show(fig_layout(fig, f"Loading effect on class {cls.split()[0]} road", "Speed (km/h)", "a_w (m/s²)", 340))
    table(rows, {k: "{:.3f}" for k in list(rows[0])[1:]})
    fr1, z1 = ride.modal_summary(prm.build_scooter(False))
    fr2, z2 = ride.modal_summary(prm.build_scooter(True))
    st.caption("Body modes (Hz) rider only: " + ", ".join(f"{f:.2f}" for f in fr1) + " · with pillion: " + ", ".join(f"{f:.2f}" for f in fr2))
with tD:
    st.markdown("Scale **both** spring rates and **all** damper coefficients from the baseline and evaluate on the "
                f"selected road (class {cls.split()[0]}, {speed} km/h). Three objectives fight each other:")
    ks, cs, AW, DLC, TR = cached.design_sweep(cls, speed, pillion)
    c1_, c2_, c3_ = st.columns(3)
    for col, Zm, ttl, unit in [(c1_, AW, "Comfort a_w", "m/s²"), (c2_, DLC, "Road-holding: dyn. tyre load / static", "–"),
                               (c3_, TR * 1000, "Suspension travel r.m.s.", "mm")]:
        with col:
            fig = go.Figure(go.Contour(z=Zm, x=ks, y=cs, colorscale="Viridis", contours=dict(showlabels=True),
                                       colorbar=dict(title=unit, thickness=10)))
            fig.add_scatter(x=[1], y=[1], mode="markers", marker=dict(symbol="star", size=14, color="white",
                                                                     line=dict(color="black", width=1)), name="450X baseline")
            if Zm is AW:
                opt = cs[np.argmin(AW, axis=0)]
                fig.add_scatter(x=ks, y=opt, mode="lines", line=dict(color="white", dash="dash"), name="min-a_w damping")
            fig_layout(fig, ttl, "spring scale ×k", "damping scale ×c", 330, legend_top=False)
            fig.update_layout(showlegend=False)
            show(fig)
    j1 = int(np.argmin(np.abs(ks - 1)))
    i_opt = int(np.argmin(AW[:, j1]))
    st.success(f"At the baseline spring rate, comfort-optimal damping is **{cs[i_opt]:.2f} × baseline** "
               f"(a_w {AW[i_opt, j1]:.3f} vs {AW[np.argmin(np.abs(cs-1)), j1]:.3f} m/s²), "
               f"while road-holding prefers {cs[int(np.argmin(DLC[:, j1]))]:.2f} × — the classic comfort/road-holding conflict.")
    fig = go.Figure()
    for j in range(0, len(ks), 3):
        fig.add_scatter(x=AW[:, j], y=DLC[:, j], mode="lines+markers", name=f"k × {ks[j]:.2f}",
                        text=[f"c × {c:.2f}" for c in cs])
    fig.add_scatter(x=[AW[np.argmin(np.abs(cs-1)), j1]], y=[DLC[np.argmin(np.abs(cs-1)), j1]], mode="markers",
                    marker=dict(size=16, symbol="star", color="black"), name="baseline")
    show(fig_layout(fig, "Trade-off curves (each line = one spring rate, moving along = damping)",
                    "comfort a_w (m/s²)", "dynamic tyre load ratio", 380))
with tE:
    sc = prm.build_scooter(pillion)
    fr, zr = ride.modal_summary(sc)
    table([{"Mode": i + 1, "f (Hz)": f, "ζ": z_} for i, (f, z_) in enumerate(zip(fr, zr))], {"f (Hz)": "{:.2f}", "ζ": "{:.3f}"})
    eq(r"[M]\{\ddot q\}+[C]\{\dot q\}+[K]\{q\}=\{B_f\}k_{tf}\,y(t)+\{B_r\}k_{tr}\,y\!\left(t-\tfrac{L}{v}\right),\quad q=\{z,\theta,z_{uf},z_{ur},z_r\}",
       "Body point at x moves z + xθ; springs assembled as k·(e·q)²; rear wheel sees the front input delayed by wheelbase/speed.")
    eq(r"G_z(n)=G_z(n_0)\left(\frac{n}{n_0}\right)^{-2},\ n_0=0.1\ \text{cycles/m};\quad G(f)=\frac{G_z(f/v)}{v};\quad a_w=\sqrt{\int |W_k(f)|^2|H_a(f)|^2G(f)\,df}")
    eq(r"\mathrm{VDV}=\left(\int_0^T a_w^4\,dt\right)^{1/4},\quad \mathrm{MTVV}=\max_t\sqrt{\frac{1}{\tau}\int_{t-\tau}^{t}a_w^2\,dt},\ \tau=1\,\mathrm{s},\quad CF=\frac{\max|a_w|}{a_{w,rms}}")
    table([{"Quantity": k, "Value": f"{v_:.4g}"} for k, v_ in vars(sc).items()])
