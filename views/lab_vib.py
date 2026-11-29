import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core import lab, plates
from ui import cached
from ui.anim import surface_animation
from ui.common import cards, fig_layout, more, page, show, study


@st.cache_data(show_spinner=False)
def _plate_test(mat, bc, h, seed):
    res = cached.plate(0.3, 0.3, h, mat, bc, 10, 8)
    f, H, coh, fs, df = lab.impact_test(res, 0.21, 0.27, 0.291, 0.03, zeta=0.008 if "GFRP" not in mat else 0.015,
                                        f_max=1.15 * res["f"][5], seed=seed)
    meas = lab.match_modes(res["f"][:6], lab.peak_pick(f, H, 12, coh=coh))
    return res, meas


page("Part B · Labs 1–4", "What are the plate's natural frequencies?",
     "A tap with an impact hammer makes the plate ring at its natural frequencies. The virtual FFT analyser picks them "
     "out, and they match plate theory to within <b>1 %</b>.")

exp = study(["1 · Steel, clamped", "2 · Steel, free", "3 · Composite, free", "4 · Shaker FRF"], "labv")

if not exp.startswith("4"):
    cfg = {"1": ("Mild steel (IS 2062)", "CFFF", 0.003), "2": ("Mild steel (IS 2062)", "FFFF", 0.003),
           "3": ("GFRP woven E-glass/epoxy", "FFFF", 0.004)}[exp[0]]
    res, meas = _plate_test(*cfg, int(exp[0]))
    ok = np.isfinite(meas)
    err = np.nanmax(np.abs(100 * (meas[ok] - res["f"][:6][ok]) / res["f"][:6][ok]))
    j = st.radio("Mode", [f"{i+1}" for i in range(6)], horizontal=True, format_func=lambda s: f"Mode {s}") 
    j = int(j) - 1
    cards([
        {"label": f"Mode {j+1}, theory", "value": f"{res['f'][j]:.1f}", "unit": "Hz"},
        {"label": f"Mode {j+1}, measured", "value": "not excited" if not np.isfinite(meas[j]) else f"{meas[j]:.1f}",
         "unit": "" if not np.isfinite(meas[j]) else "Hz",
         "pill": "sensor on a nodal line" if not np.isfinite(meas[j]) else f"{100*(meas[j]-res['f'][j])/res['f'][j]:+.2f} %",
         "tone": "warn" if not np.isfinite(meas[j]) else "good"},
        {"label": "All picked modes", "value": f"±{err:.2f}", "unit": "%", "note": "of theory", "tone": "good"},
    ])
    x, y, W = plates.mode_shape(res, j)
    show(surface_animation(x, y, W, f"300 × 300 mm {'GFRP' if 'GFRP' in cfg[0] else 'steel'} plate, "
                           f"{'clamped on one edge' if cfg[1] == 'CFFF' else 'hanging free'}: mode {j+1}"))
else:
    zeta_true = 0.010
    seg = st.select_slider("Analyser resolution (seconds per average)", [2, 4, 8, 16], 16,
                           help="Longer averages mean finer frequency lines")
    res = cached.plate(0.3, 0.3, 0.003, "Mild steel (IS 2062)", "CFFF", 10, 8)
    f, H1, coh, fs, df, navg = lab.shaker_test(res, 0.18, 0.24, 0.29, 0.29, zeta_true, 1.1 * res["f"][4], T=80, nperseg_s=seg)
    Hr = H1 / (-(2 * np.pi * f) ** 2)
    fn, zhp, _ = plates.half_power_damping(f, np.abs(Hr), res["f"][0], 0.08)
    e = 100 * (zhp - zeta_true) / zeta_true
    cards([{"label": "Mode 1 frequency", "value": f"{fn:.1f}", "unit": "Hz"},
           {"label": "Damping measured", "value": f"{zhp*100:.2f}", "unit": "%", "pill": f"true 1.00 % ({e:+.0f} %)",
            "tone": "good" if abs(e) < 10 else "bad"}])
    fig = go.Figure(go.Scatter(x=f, y=20 * np.log10(np.abs(Hr)), line=dict(width=2, color="#0B6E4F")))
    show(fig_layout(fig, "Frequency response from a shaker: each peak is a natural frequency", "frequency (Hz)", "response (dB)", 320,
                    legend_top=False))
    st.caption("Coarser resolution blurs the peaks, so the measured damping comes out too high.")

more("Report §9 (Labs 1–4): aim, theory, apparatus, procedure, observation tables, results and viva questions.")
