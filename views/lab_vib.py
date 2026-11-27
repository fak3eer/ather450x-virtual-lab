import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import lab, plates
from ui import cached
from ui.anim import surface_animation
from ui.common import eq, fig_layout, show, table
from ui.labkit import lab_intro, result_box, viva


@st.cache_data(show_spinner=False)
def _impact(a, b, h, mat, bc, xi, yi, xo, yo, zeta, seed):
    res = cached.plate(a, b, h, mat, bc, 10, 8)
    f, H, coh, fs, df = lab.impact_test(res, xi, yi, xo, yo, zeta=zeta, f_max=1.15 * res["f"][5], seed=seed)
    return f, H, coh, fs, df


def modal_lab(no, title, mat_default, bc, plate_default, key):
    lab_intro(no, title,
              aim=f"To determine the natural frequencies and mode shapes of a {plate_default[3]} plate under "
                  f"{'cantilever (one edge clamped)' if bc == 'CFFF' else 'free-free'} condition using an impact hammer, "
                  "accelerometer and FFT analyser, and compare them with classical plate theory.",
              theory_md=r"""
For a thin (Kirchhoff) plate the free vibration obeys $D\nabla^4 w+\rho h\,\ddot w=0$ with $D=Eh^3/12(1-\nu^2)$.
Rectangular plates with free edges have no closed-form solution, so we use the **Rayleigh–Ritz method**:
$w=\sum_i\sum_j c_{ij}P_i(\xi)P_j(\eta)$ (Legendre polynomials; the clamped edge uses $(1+\xi)^2P_i$),
minimise $U_{max}-T_{max}$ → $([K]-\omega^2[M])\{c\}=0$. Results are expressed as Leissa's
frequency parameter $\lambda=\omega a^2\sqrt{\rho h/D}$ and compared with his tabulated values.
In the experiment, each peak in the hammer-to-accelerometer FRF is a natural frequency; the sign/size of the
imaginary part at many points maps out the mode shape (nodal lines = zero response).
""" + ("For the orthotropic composite, $D_{11},D_{22},D_{12},D_{66}$ from classical lamination theory replace $D$." if "GFRP" in plate_default[3] or "CFRP" in plate_default[3] else ""),
              apparatus=["Plate specimen" + (" clamped along one edge in a rigid vice" if bc == "CFFF" else " hung on soft elastic cords (free-free)"),
                         "Impact hammer with force transducer (medium-hard tip, 0.6 ms contact)",
                         "Piezo accelerometer (wax-mounted, ≈ 5 g)", "4-channel FFT analyser, 800 lines, H1 estimator, 5 averages",
                         "Laptop with modal software"],
              procedure=["Mark a 5 × 5 grid on the plate; fix the accelerometer at a corner point (not on a nodal line).",
                         "Set the analyser: frequency span, rectangular window for force, exponential window for response, 5 averages.",
                         "Strike each grid point; check coherence ≈ 1 at the peaks; save H1.",
                         "Peak-pick natural frequencies; read imaginary parts at each point to build mode shapes.",
                         "Compare with theoretical values; compute % difference."])
    c = st.columns(5)
    a = c[0].number_input("Length a (mm)", 100, 600, plate_default[0], 10, key=f"a{key}") / 1000
    b = c[1].number_input("Width b (mm)", 100, 600, plate_default[1], 10, key=f"b{key}") / 1000
    h = c[2].number_input("Thickness h (mm)", 1.0, 10.0, plate_default[2], 0.5, key=f"h{key}") / 1000
    mat = c[3].selectbox("Material", list(plates.MATERIALS), index=list(plates.MATERIALS).index(mat_default), key=f"m{key}")
    zeta = c[4].number_input("Damping ζ (assumed)", 0.002, 0.05, 0.008 if "GFRP" not in mat else 0.015, 0.001, format="%.3f", key=f"z{key}")
    res = cached.plate(a, b, h, mat, bc, 10, 8)
    m_ = plates.MATERIALS[mat]
    D_iso = m_.E1 * h ** 3 / (12 * (1 - m_.nu12 ** 2))
    lam = plates.frequency_parameter(res, a, D_iso)
    leissa = plates.LEISSA_CFFF if bc == "CFFF" else plates.LEISSA_FFFF
    square = abs(a - b) < 1e-9
    xi, yi, xo, yo = 0.7 * a, 0.9 * b, 0.97 * a, 0.1 * b
    f, H, coh, fs, df = _impact(a, b, h, mat, bc, xi, yi, xo, yo, zeta, no)
    pk = lab.peak_pick(f, H, 12, coh=coh)
    meas = lab.match_modes(res["f"][:6], pk)
    rows = []
    for i in range(6):
        fl = leissa[i] / (a ** 2) / np.sqrt(res["rho_h"] / D_iso) / (2 * np.pi) if square else np.nan
        x_, y_, W = plates.mode_shape(res, i)
        nx, ny = plates.classify_nodes(W)
        rows.append({"Mode": i + 1, "Theory: Ritz (Hz)": res["f"][i], "λ (Ritz)": lam[i],
                     "Textbook: Leissa (Hz)": fl, "Simulated measurement (Hz)": meas[i],
                     "Meas. vs theory %": 100 * (meas[i] - res["f"][i]) / res["f"][i],
                     "Ritz vs Leissa %": 100 * (res["f"][i] - fl) / fl if square else np.nan})
    st.markdown("**Observation table**")
    table(rows, {"Theory: Ritz (Hz)": "{:.2f}", "λ (Ritz)": "{:.3f}", "Textbook: Leissa (Hz)": "{:.2f}",
                 "Simulated measurement (Hz)": "{:.2f}", "Meas. vs theory %": "{:+.2f}", "Ritz vs Leissa %": "{:+.2f}"})
    st.caption(f"Analyser resolution Δf = {df:.3f} Hz · sampling {fs:,.0f} Hz. "
               + ("Leissa values are for an isotropic square plate with ν = 0.3; for the composite they use the isotropic "
                  "D = E₁h³/12(1−ν²) as a reference only. " if square else "Leissa comparison only for square plates. ")
               + "A blank measurement means the mode was not excited at this hammer/accelerometer pair (near a nodal line).")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.05)
        fig.add_scatter(x=f, y=20 * np.log10(np.abs(H) + 1e-12), name="|H1| accelerance", row=1, col=1)
        for fm in pk:
            fig.add_vline(x=fm, line_dash="dot", line_color="#B23A48", row=1, col=1)
        fig.add_scatter(x=f, y=coh, name="coherence", row=2, col=1)
        fig.update_yaxes(title_text="dB re 1 (m/s²)/N", row=1, col=1)
        fig.update_yaxes(title_text="γ²", range=[0, 1.05], row=2, col=1)
        fig.update_xaxes(title_text="f (Hz)", row=2, col=1)
        show(fig_layout(fig, "Simulated impact-test FRF (5 averages) with picked peaks", height=430))
    with c2:
        sel = st.selectbox("Animate mode", [f"Mode {i+1} — {res['f'][i]:.1f} Hz" for i in range(6)], key=f"sel{key}")
        j = int(sel.split()[1]) - 1
        x_, y_, W = plates.mode_shape(res, j)
        show(surface_animation(x_, y_, W, f"Mode {j+1}: {res['f'][j]:.1f} Hz"), key=f"surf{key}")
    fig = make_subplots(rows=1, cols=6, horizontal_spacing=0.02, subplot_titles=[f"{res['f'][i]:.0f} Hz" for i in range(6)])
    for i in range(6):
        x_, y_, W = plates.mode_shape(res, i, 25, 25)
        fig.add_heatmap(x=x_ * 1000, y=y_ * 1000, z=W, colorscale="RdBu", zmid=0, showscale=False, row=1, col=i + 1)
        fig.add_contour(x=x_ * 1000, y=y_ * 1000, z=W, contours=dict(start=0, end=0, size=1, coloring="none"),
                        line=dict(color="black", width=2), showscale=False, row=1, col=i + 1)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    if bc == "CFFF":
        for i in range(6):
            fig.add_vline(x=0, line_color="#333", line_width=6, row=1, col=i + 1)
    show(fig_layout(fig, "Mode shapes (black = nodal lines" + ("; thick bar = clamped edge)" if bc == "CFFF" else ")"), height=240, legend_top=False))
    good = np.nanmax(np.abs([r["Meas. vs theory %"] for r in rows]))
    result_box(f"First natural frequency {res['f'][0]:.2f} Hz (theory) / {meas[0]:.2f} Hz (simulated measurement). "
               f"All picked modes agree with theory within {good:.1f} %"
               + (f"; the Ritz model matches Leissa within {np.nanmax(np.abs([r['Ritz vs Leissa %'] for r in rows])):.2f} %." if square else "."))
    return res


st.title("Part B · Virtual Lab — Vibration (Experiments 1–4)")
st.caption("ME372IA Section I. One tab per experiment: aim, theory, apparatus, procedure, simulated observation table, graphs, result, viva.")
t1, t2, t3, t4 = st.tabs(["Exp 1 · MS plate, cantilever", "Exp 2 · MS plate, free-free", "Exp 3 · Composite plate, free-free",
                          "Exp 4 · FRF with modally tuned shaker"])
with t1:
    modal_lab(1, "Modal testing of MS plate — cantilever", "Mild steel (IS 2062)", "CFFF", (300, 300, 3.0, "mild-steel"), "1")
    viva([("Why are cantilever plate frequencies lower than free-free ones?", "The clamp removes rigid-body freedom but the plate's first mode (bending about the clamp) has a long effective length and low stiffness; free-free modes start with twisting/saddle shapes that need more strain energy."),
          ("Why does the Ritz method give upper bounds?", "It constrains the deflection to a finite set of trial functions — an artificially stiffer system — so each computed frequency ≥ the exact one and converges from above."),
          ("What happens if the accelerometer sits on a nodal line?", "That mode's response is zero there; the peak disappears from the FRF. Always place it at a corner or off-symmetry point."),
          ("Why must the clamp be rigid?", "A compliant clamp adds rotational flexibility, lowering the measured frequencies — the commonest source of error in this experiment.")])
with t2:
    modal_lab(2, "Modal testing of MS plate — free-free", "Mild steel (IS 2062)", "FFFF", (300, 300, 3.0, "mild-steel"), "2")
    viva([("How is the free-free condition achieved?", "Hang the plate on soft elastic cords so the rigid-body (suspension) frequencies are < 10–20 % of the first flexible mode."),
          ("What are the three rigid-body modes?", "Translation normal to the plate and two rotations — they have zero frequency for a truly free plate and are discarded."),
          ("Why do two modes share one frequency in a square plate?", "Symmetry: the two orientations of the same nodal pattern are degenerate (e.g. modes 4/5 at λ ≈ 34.8)."),
          ("Which window is used for the hammer force?", "A rectangular or force window (short); the response uses an exponential window to avoid leakage of lightly-damped decays.")])
with t3:
    modal_lab(3, "Modal testing of composite plate — free-free", "GFRP woven E-glass/epoxy", "FFFF", (300, 300, 4.0, "GFRP woven composite"), "3")
    viva([("Why is a composite plate modelled as orthotropic?", "Fibres make stiffness direction-dependent: D₁₁ ≠ D₂₂ in general and D₆₆ is governed by the low matrix shear modulus."),
          ("Why is damping higher in GFRP than in steel?", "Visco-elastic epoxy matrix and fibre–matrix interfaces dissipate energy — typical ζ ≈ 1–2 % vs 0.1–0.5 % for steel."),
          ("What is the specific-stiffness advantage?", "Natural frequency scales with √(E/ρ); E/ρ of woven GFRP ≈ 11.6 MJ/kg vs 26.8 for steel — but CFRP UD reaches 84 MJ/kg along fibres."),
          ("How would you find D₁₁, D₂₂ from the test?", "Inverse method: update E₁, E₂, G₁₂ until Ritz frequencies match the measured ones (model updating).")])

with t4:
    lab_intro(4, "Measurement of FRF using a modally tuned shaker",
              aim="To measure the frequency response function of a cantilever MS plate with random excitation from a modally "
                  "tuned electrodynamic shaker and extract natural frequencies and damping ratios by peak picking and the half-power method.",
              theory_md=r"""
The FRF $H(\omega)=X(\omega)/F(\omega)$ of a lightly damped structure is a sum of modal terms
$H_{jk}(\omega)=\sum_r \dfrac{\phi_{jr}\phi_{kr}}{\omega_r^2-\omega^2+2i\zeta_r\omega_r\omega}$.
With random input the **H1 estimator** $H_1=G_{fx}/G_{ff}$ (averaged cross/auto spectra) removes output noise;
**coherence** $\gamma^2=|G_{fx}|^2/(G_{ff}G_{xx})$ near 1 means the response is linearly caused by the force.
Damping from the **half-power bandwidth**: $\zeta\approx (f_2-f_1)/2f_n$ where $|H|=|H|_{max}/\sqrt2$.
A *modally tuned* shaker has its own armature/flexure resonances moved away from the test band, and the
stinger decouples it so it adds negligible mass and stiffness at the drive point.""",
              apparatus=["Modally tuned electrodynamic shaker (e.g. 100 N) with stinger", "Force transducer at the drive point",
                         "Accelerometer at the free corner", "Power amplifier + signal generator (band-limited random)",
                         "FFT analyser: Hanning window, 50 % overlap, H1, coherence"],
              procedure=["Clamp the plate (cantilever). Attach the stinger + force transducer at the drive point.",
                         "Set random excitation up to the analysis span; set Δf and number of averages.",
                         "Acquire G_ff, G_xx, G_fx; compute H1 and coherence.",
                         "Peak-pick the natural frequencies; measure f₁, f₂ at the half-power points for each peak.",
                         "Compute ζ = (f₂ − f₁)/2fₙ; compare with the value set in the model."])
    c = st.columns(4)
    zeta_in = c[0].number_input("True modal damping ζ (model)", 0.002, 0.05, 0.010, 0.001, format="%.3f")
    T = c[1].select_slider("Record length (s)", [10, 20, 40, 80, 160], 40)
    seg = c[2].select_slider("Segment length (s) → Δf = 1/T_seg", [1, 2, 4, 8, 16], 4)
    snr = c[3].slider("Output SNR (dB)", 10, 60, 35)
    res = cached.plate(0.3, 0.3, 0.003, "Mild steel (IS 2062)", "CFFF", 10, 8)
    f, H1, coh, fs, df, navg = lab.shaker_test(res, 0.6 * 0.3, 0.8 * 0.3, 0.29, 0.29, zeta_in, 1.1 * res["f"][4], T=T, nperseg_s=seg, snr_db=snr)
    Hr = H1 / (-(2 * np.pi * f) ** 2)
    rows = []
    for i in range(4):
        fn, zhp, (f1, f2) = plates.half_power_damping(f, np.abs(Hr), res["f"][i], 0.08)
        rows.append({"Mode": i + 1, "Theory fₙ (Hz)": res["f"][i], "Peak-picked fₙ (Hz)": fn, "f₁ (Hz)": f1, "f₂ (Hz)": f2,
                     "ζ half-power": zhp, "ζ true": zeta_in, "ζ error %": 100 * (zhp - zeta_in) / zeta_in})
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.05)
    fig.add_scatter(x=f, y=20 * np.log10(np.abs(Hr)), name="|H1| receptance", row=1, col=1)
    exact = plates.plate_frf(res, f, 0.18, 0.24, 0.29, 0.29, zeta_in)
    fig.add_scatter(x=f, y=20 * np.log10(np.abs(exact)), name="exact model", line=dict(dash="dot"), row=1, col=1)
    fig.add_scatter(x=f, y=coh, name="coherence", row=2, col=1)
    fig.update_yaxes(title_text="dB re 1 m/N", row=1, col=1)
    fig.update_yaxes(range=[0, 1.05], title_text="γ²", row=2, col=1)
    fig.update_xaxes(title_text="f (Hz)", row=2, col=1)
    show(fig_layout(fig, f"Shaker FRF — Δf = {df:.3f} Hz, {navg} averages", height=460))
    st.markdown("**Observation table**")
    table(rows, {"Theory fₙ (Hz)": "{:.2f}", "Peak-picked fₙ (Hz)": "{:.2f}", "f₁ (Hz)": "{:.2f}", "f₂ (Hz)": "{:.2f}",
                 "ζ half-power": "{:.4f}", "ζ true": "{:.4f}", "ζ error %": "{:+.1f}"})
    st.caption("Try a short segment (coarse Δf): the half-power points cannot be resolved and ζ is over-estimated — "
               "the bandwidth must contain ≥ 5 spectral lines (Δf ≪ 2ζfₙ).")
    i0 = int(np.argmin(np.abs(f - res["f"][0])))
    w0 = slice(max(i0 - 40, 0), i0 + 40)
    fig = go.Figure(go.Scatter(x=np.real(Hr[w0]), y=np.imag(Hr[w0]), mode="lines+markers", marker=dict(size=4)))
    fig.update_yaxes(scaleanchor="x")
    show(fig_layout(fig, "Nyquist plot around mode 1 (a circle for a single dominant mode)", "Re H (m/N)", "Im H (m/N)", 360, legend_top=False))
    eq(r"H_1=\frac{G_{fx}}{G_{ff}},\quad \gamma^2=\frac{|G_{fx}|^2}{G_{ff}G_{xx}},\quad \zeta\approx\frac{f_2-f_1}{2f_n}")
    result_box(f"Mode 1 at {rows[0]['Peak-picked fₙ (Hz)']:.2f} Hz with ζ = {rows[0]['ζ half-power']:.4f} "
               f"(true {zeta_in:.4f}, error {rows[0]['ζ error %']:+.1f} %).")
    viva([("Why use H1 rather than H2?", "H1 = G_fx/G_ff is unbiased by noise on the response (output) — the usual case; H2 = G_xx/G_xf is better at resonance when force noise dominates."),
          ("What does a coherence dip at resonance indicate?", "Leakage/insufficient resolution or force-signal drop-out (the structure's impedance is low at resonance)."),
          ("Why a stinger?", "It transmits axial force only, so the shaker does not add rotational stiffness or mass to the structure."),
          ("What limits the half-power method?", "Resolution (Δf), noise and closely spaced modes; for coupled modes use circle-fit or curve-fit methods.")])
