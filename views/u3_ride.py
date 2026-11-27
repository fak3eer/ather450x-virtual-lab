import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import params as prm
from core import ride
from ui import cached
from ui.common import cards, eq, fig_layout, header, show, study, table, tone_for_comfort

header("Road ride comfort", "Unit III · Application",
       "The full scooter-plus-rider model on Bengaluru-type roads, judged by ISO 2631-1.")

s = study(["Ride a road", "Comfort map", "Tune the suspension"], "ride")

if s == "Ride a road":
    c0, c1, c2 = st.columns([1.3, 1, 0.7])
    kind = c0.segmented_control("Road", ["Speed hump", "Pothole", "ISO 8608 random road"], default="Speed hump") or "Speed hump"
    speed = c1.slider("Speed (km/h)", 10, 60, 30, 5)
    pillion = c2.toggle("Pillion", value=False)
    cls = "C (average)"
    if kind == "ISO 8608 random road":
        cls = st.select_slider("Road class", list(prm.ISO8608_CLASSES), value="C (average)")
    x, z, sim, met = cached.road_sim(kind, cls, speed, pillion, 300.0)
    transient = kind != "ISO 8608 random road"
    val = met["MTVV"] if transient else met["aw_rms"]
    verdict = prm.comfort_verdict(val)
    cards([
        {"label": "Peak 1-s vibration (MTVV)" if transient else "Weighted r.m.s. a_w", "value": f"{val:.2f}", "unit": "m/s²",
         "pill": verdict, "tone": tone_for_comfort(verdict)},
        {"label": "Rear suspension travel used", "value": f"{1000*met['travel_r_max']:.0f}", "unit": f"of {1000*prm.v('rear_travel'):.0f} mm",
         "tone": "bad" if met["travel_r_max"] > prm.v("rear_travel") / 2 else "good",
         "pill": "bottoming risk" if met["travel_r_max"] > prm.v("rear_travel") / 2 else "within travel"},
        {"label": "Tyre contact", "value": "Lost" if (met["liftoff_r"] or met["liftoff_f"]) else "Kept",
         "tone": "bad" if (met["liftoff_r"] or met["liftoff_f"]) else "good",
         "pill": "wheel leaves the road" if (met["liftoff_r"] or met["liftoff_f"]) else "road-holding OK"},
    ])
    t = sim["t"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.35, 0.65], vertical_spacing=0.06)
    fig.add_scatter(x=t, y=1000 * sim["yf"], name="road under front wheel", line=dict(color="#8A8A8A"), row=1, col=1)
    fig.add_scatter(x=t, y=met["aw_t"], name="rider (ISO weighted)", line=dict(color="#0B6E4F", width=1.8), row=2, col=1)
    fig.update_yaxes(title_text="road (mm)", row=1, col=1)
    fig.update_yaxes(title_text="a_w (m/s²)", row=2, col=1)
    fig.update_xaxes(title_text="t (s)", row=2, col=1)
    if not transient:
        fig.update_xaxes(range=[0, 10])
    fig_layout(fig, None, height=420)
    show(fig)
    if pillion and "pillion" in met:
        pv = met["pillion"]["MTVV"] if transient else met["pillion"]["aw_rms"]
        st.info(f"The pillion gets {pv:.2f} m/s² ({prm.comfort_verdict(pv).lower()}). Sitting near the rear axle, "
                "they feel more pitch than the rider.")
    with st.expander("More signals: suspension travel and tyre load"):
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=("Rear suspension travel (mm)", "Rear tyre load (N): below 0 means lift-off"))
        fig.add_scatter(x=t, y=1000 * sim["travel_r"], row=1, col=1)
        fig.add_scatter(x=t, y=sim["static_r"] - sim["tyre_r"], row=2, col=1)
        fig.add_hline(y=0, line_color="#9B1C2C", row=2, col=1)
        fig_layout(fig, None, height=400)
        fig.update_layout(showlegend=False)
        show(fig)
        table([{"ISO 2631 metric": k, "Value": f"{v:.2f}"} for k, v in
               [("a_w r.m.s. (m/s²)", met["aw_rms"]), ("MTVV (m/s²)", met["MTVV"]), ("VDV (m/s^1.75)", met["VDV"]), ("Crest factor", met["crest"])]])

elif s == "Comfort map":
    pillion = st.toggle("Pillion", value=False, key="cm_p")
    rows = cached.road_speed_table(pillion)
    cols = [c for c in rows[0] if c != "Road class"]
    Z = np.array([[rw[c] for c in cols] for rw in rows])
    fig = go.Figure(go.Heatmap(z=Z, x=cols, y=[rw["Road class"] for rw in rows], colorscale="RdYlGn_r", zmin=0, zmax=2.5,
                               text=[[f"{v:.2f}" for v in r] for r in Z], texttemplate="%{text}",
                               colorbar=dict(title="m/s²", thickness=12)))
    show(fig_layout(fig, "Rider weighted vibration a_w by road class and speed", height=360, legend_top=False))
    st.markdown("**Reading it:** below 0.63 is fine and above 1.6 is very uncomfortable. On average (class C) roads, "
                "staying near 30 km/h keeps the ride 'fairly uncomfortable' at worst.")
    with st.expander("ISO 2631-1 comfort scale"):
        table([{"a_w (m/s²)": f"< {lim}" if np.isfinite(lim) else "> 2.5", "Likely reaction": txt} for lim, txt in prm.ISO2631_COMFORT])
    with st.expander("Frequency view (why 4–8 Hz matters)"):
        r = cached.psd_ride("C (average)", 30, pillion)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_scatter(x=r["f"], y=r["Gaw"], name="weighted rider PSD", fill="tozeroy", secondary_y=False)
        fig.add_scatter(x=r["f"], y=np.abs(ride.wk_response(r["f"])), name="ISO weighting Wk", line=dict(dash="dot"), secondary_y=True)
        fig.update_xaxes(type="log", title_text="f (Hz)")
        fig.update_yaxes(title_text="(m/s²)²/Hz", secondary_y=False)
        fig.update_yaxes(title_text="Wk", range=[0, 1.2], secondary_y=True)
        show(fig_layout(fig, "Class C, 30 km/h", height=320))

else:
    c1, c2 = st.columns(2)
    cls = c1.select_slider("Road class", list(prm.ISO8608_CLASSES), value="C (average)", key="ds_c")
    speed = c2.slider("Speed (km/h)", 10, 60, 30, 5, key="ds_v")
    ks, cs, AW, DLC, TR = cached.design_sweep(cls, speed)
    j1 = int(np.argmin(np.abs(ks - 1)))
    i_c, i_r, i_b = int(np.argmin(AW[:, j1])), int(np.argmin(DLC[:, j1])), int(np.argmin(np.abs(cs - 1)))
    cards([
        {"label": "Best damping for comfort", "value": f"{cs[i_c]:.2f}×", "note": f"a_w {AW[i_c, j1]:.2f} vs {AW[i_b, j1]:.2f} m/s² stock"},
        {"label": "Best damping for road-holding", "value": f"{cs[i_r]:.2f}×", "note": "minimum tyre-load fluctuation"},
    ])
    fig = go.Figure(go.Contour(z=AW, x=ks, y=cs, colorscale="Viridis", contours=dict(showlabels=True), colorbar=dict(title="a_w", thickness=12)))
    fig.add_scatter(x=[1], y=[1], mode="markers+text", text=["450X"], textposition="top center",
                    marker=dict(symbol="star", size=15, color="white", line=dict(color="black", width=1)))
    fig.add_scatter(x=ks, y=cs[np.argmin(AW, axis=0)], mode="lines", line=dict(color="white", dash="dash"))
    fig_layout(fig, "Rider comfort a_w (lower is better) · dashed = best damping for each spring", "spring rate × stock", "damping × stock", 380)
    fig.update_layout(showlegend=False)
    show(fig)
    st.markdown("**The trade-off:** softer springs and lighter damping improve comfort, but the tyre load fluctuates more and "
                "the suspension uses more travel. No single setting wins all three.")
    with st.expander("Road-holding and travel maps"):
        c1, c2 = st.columns(2)
        for col, Zm, ttl in [(c1, DLC, "Tyre-load fluctuation (÷ static)"), (c2, TR * 1000, "Suspension travel r.m.s. (mm)")]:
            f2 = go.Figure(go.Contour(z=Zm, x=ks, y=cs, colorscale="Viridis", contours=dict(showlabels=True), showscale=False))
            col.plotly_chart(fig_layout(f2, ttl, "spring ×", "damping ×", 300, legend_top=False), width="stretch")

with st.expander("Model & equations"):
    sc = prm.build_scooter()
    fr, zr = ride.modal_summary(sc)
    st.markdown("Five DOF: body bounce, body pitch, front wheel, rear wheel and rider. The rear wheel sees the same road as the "
                "front one, delayed by wheelbase ÷ speed. Modes: " + ", ".join(f"{f:.1f} Hz" for f in fr) + ".")
    eq(r"[M]\ddot q+[C]\dot q+[K]q=B_fk_{tf}\,y(t)+B_rk_{tr}\,y(t-L/v)")
    eq(r"G_d(n)=G_d(n_0)(n/n_0)^{-2},\quad a_w=\sqrt{\int|W_k|^2|H_a|^2G\,df},\quad \mathrm{VDV}=\left(\int a_w^4dt\right)^{1/4}")
