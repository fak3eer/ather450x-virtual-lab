"""PDF export of the project report (fpdf2 + matplotlib; DejaVu font shipped with matplotlib)."""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from fpdf import FPDF  # noqa: E402

from . import acoustics as ac  # noqa: E402
from . import forced, headline, mdof, plates, ride, sdof, validation  # noqa: E402
from . import params as prm  # noqa: E402
from .content import EQUATIONS  # noqa: E402

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
GREEN = (11, 110, 79)


def _fig_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


class Report(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "", 8)
        self.set_text_color(110, 120, 115)
        self.cell(0, 6, "Ride Vibration & Noise of the Ather 450X — ME372IA, RVCE (simulated results)", align="L")
        self.ln(8)
        self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(110, 120, 115)
        self.cell(0, 6, f"Page {self.page_no()}", align="C")

    def h1(self, txt):
        self.set_font("DejaVu", "B", 14)
        self.set_text_color(*GREEN)
        self.multi_cell(0, 8, txt)
        self.set_text_color(0, 0, 0)
        self.ln(1)

    def body(self, txt, size=10):
        self.set_font("DejaVu", "", size)
        self.multi_cell(0, 5.2, txt)
        self.ln(1)

    def table(self, header, rows, widths, size=8):
        self.set_font("DejaVu", "B", size)
        self.set_fill_color(232, 244, 239)
        for h, w in zip(header, widths):
            self.cell(w, 6, h, border=1, fill=True)
        self.ln()
        self.set_font("DejaVu", "", size)
        for r in rows:
            y0 = self.get_y()
            if y0 > 265:
                self.add_page()
            for c, w in zip(r, widths):
                txt = str(c)
                maxc = int(w / (size * 0.19))
                self.cell(w, 5.5, txt if len(txt) <= maxc else txt[: maxc - 1] + "…", border=1)
            self.ln()
        self.ln(2)

    def image_bytes(self, png, w=180):
        self.image(io.BytesIO(png), w=w)
        self.ln(2)


def build_pdf(logo_png: str | None = None) -> bytes:
    pdf = Report(format="A4")
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    if logo_png:
        pdf.image(logo_png, x=85, y=18, w=40)
    pdf.set_y(66)
    pdf.set_font("DejaVu", "B", 18)
    pdf.set_text_color(*GREEN)
    pdf.multi_cell(0, 9, "Ride Vibration & Noise of the Ather 450X Electric Scooter: A Virtual Lab", align="C")
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("DejaVu", "", 11)
    pdf.ln(3)
    pdf.multi_cell(0, 6, "Course project — ME372IA Vibrations & Acoustics\nR. V. College of Engineering, Bengaluru · "
                         "Department of Mechanical Engineering\nSemester VII · ACY 2026-27", align="C")
    pdf.ln(6)
    pdf.table(["Name", "USN", "Role"], [list(t) for t in prm.TEAM], [55, 30, 105], size=9)
    sim, m = headline.hump_event(30.0)
    aw_c = ride.psd_ride(prm.build_scooter(), prm.ISO8608_CLASSES["C (average)"], 30)["aw"]
    segs, levels, hours, doses = headline.delivery_rider_day()
    dn = doses["NIOSH REL (85 dB(A), 3 dB exchange)"]
    pdf.h1("Headline answer")
    pdf.body(f"Over a standard IRC:99 speed hump (100 mm × 3.7 m) at 30 km/h, the rider of an Ather 450X sees a maximum transient "
             f"vibration value (MTVV, 1 s) of {m['MTVV']:.2f} m/s² and a VDV of {m['VDV']:.2f} m/s^1.75 → ISO 2631-1: "
             f"{m['verdict_mtvv']}. On an ISO 8608 class C road at 30 km/h the weighted r.m.s. is {aw_c:.2f} m/s² "
             f"({prm.comfort_verdict(aw_c)}). A simulated city delivery day gives a NIOSH noise dose of {dn[0]:.0f} % "
             f"(TWA {dn[1]:.1f} dB(A)); helmet wind noise, not the motor, dominates. All results are simulated from published "
             "specifications, ISO standards and stated assumptions — no physical measurements were made.")

    # ---- Unit I/II
    pdf.add_page()
    pdf.h1("Unit I — Free vibration of the rear suspension")
    ms, mu = prm.rear_corner_masses()
    keq = sdof.k_series(prm.v("k_susp_r"), prm.v("k_tyre_r"))
    z = sdof.damping_ratio(prm.v("c_susp_r"), keq, ms)
    pdf.body(f"Sprung mass on the rear spring {ms:.1f} kg; spring {prm.v('k_susp_r')/1e3:.0f} kN/m in series with tyre "
             f"{prm.v('k_tyre_r')/1e3:.0f} kN/m → k_eq = {keq/1e3:.2f} kN/m, fₙ = {sdof.f_n(keq, ms):.2f} Hz, ζ = {z:.2f}, "
             f"log decrement δ = {sdof.log_decrement_from_zeta(z):.3f}, energy lost per cycle "
             f"{100*sdof.energy_loss_per_cycle_fraction(z):.0f} %. Rayleigh's spring-mass correction (m + m_sp/3) agrees with the exact "
             "rod solution within 0.01 % for m_sp/m = 0.1.")
    t = np.linspace(0, 3, 600)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for zz in (0.2, 1.0, 2.0, z):
        ax.plot(t, 1000 * sdof.free_response(t, ms, prm.v("k_susp_r"), zz * sdof.c_critical(prm.v("k_susp_r"), ms), 0.02, 0),
                label=f"ζ = {zz:.2f}")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("x (mm)")
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    pdf.image_bytes(_fig_png(fig), 170)
    pdf.h1("Unit II — Forced vibration, whirling, instruments")
    wn = sdof.omega_n(keq, ms)
    pdf.body(f"On a 4.5 m joint spacing, resonance occurs at {wn/2/np.pi*4.5*3.6:.0f} km/h and isolation begins at "
             f"{wn/2/np.pi*4.5*3.6*np.sqrt(2):.0f} km/h. Wheel hop at {sdof.f_n(prm.v('k_tyre_r')+prm.v('k_susp_r'), mu):.1f} Hz "
             f"is excited by wheel unbalance near {sdof.f_n(prm.v('k_tyre_r')+prm.v('k_susp_r'), mu)*2*np.pi*prm.R_ROLL*3.6:.0f} km/h. "
             f"The motor runs at {prm.motor_rpm(90):.0f} rpm at 90 km/h.")
    wc = forced.whirl_critical_speed(210e9, prm.v("shaft_d"), prm.v("shaft_L"), prm.v("rotor_mass"))
    pdf.body(f"Motor shaft critical speed (Dunkerley) {wc['dunkerley']*60/2/np.pi:,.0f} rpm → margin "
             f"{wc['dunkerley']*60/2/np.pi/10000:.1f}× over a 10 000 rpm maximum (sub-critical shaft).")
    r = np.linspace(0.01, 4, 400)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for zz in (0.1, 0.25, 0.5, z):
        ax.semilogy(r, forced.transmissibility(r, zz), label=f"ζ = {zz:.2f}")
    ax.axvline(np.sqrt(2), ls="--", c="grey")
    ax.set_xlabel("r = ω/ωₙ")
    ax.set_ylabel("TR")
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    pdf.image_bytes(_fig_png(fig), 170)

    # ---- Unit III
    pdf.add_page()
    pdf.h1("Unit III — Multi-DOF models solved four ways")
    for model in (mdof.quarter_2dof(), mdof.chain_3dof(), mdof.pitch_bounce()):
        res = mdof.compare_methods(model)
        pdf.body(f"{model.name}: {model.note}", 9)
        rows = []
        for rw in res["rows"]:
            rows.append([rw["Mode"], f"{rw['Exact eigen (Hz)']:.4f}", f"{rw['Matrix iteration (Hz)']:.4f}",
                         "–" if np.isnan(rw["Stodola (Hz)"]) else f"{rw['Stodola (Hz)']:.4f}",
                         "–" if np.isnan(rw["Dunkerley (Hz)"]) else f"{rw['Dunkerley (Hz)']:.4f} ({rw['Dunkerley error %']:+.2f} %)"])
        pdf.table(["Mode", "Exact (Hz)", "Matrix iter. (Hz)", "Stodola (Hz)", "Dunkerley (Hz)"], rows, [15, 35, 40, 35, 60])
    pdf.h1("Road ride — ISO 8608 & ISO 2631-1")
    rows = headline.road_speed_table()
    cols = [c for c in rows[0] if c != "Road class"]
    pdf.table(["Road class"] + [c + " a_w" for c in cols],
              [[rw["Road class"]] + [f"{rw[c]:.2f}" for c in cols] for rw in rows], [40] + [28] * len(cols))
    sweep = headline.hump_speed_sweep()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot([s_["Speed (km/h)"] for s_ in sweep], [s_["MTVV (m/s²)"] for s_ in sweep], "o-")
    for lim, txt in prm.ISO2631_COMFORT[:-1]:
        ax.axhline(lim, ls=":", c="grey")
        ax.text(10, lim, txt, fontsize=6, va="bottom")
    ax.set_xlabel("Speed over IRC hump (km/h)")
    ax.set_ylabel("MTVV (m/s²)")
    ax.grid(alpha=.3)
    pdf.image_bytes(_fig_png(fig), 170)

    # ---- Units IV/V
    pdf.add_page()
    pdf.h1("Unit IV — Acoustics with the 450X motor whine")
    rows = [[n, f"{o:.0f}", f"{f:,.0f}", f"{ac.speed_of_sound(30)/f:.3f}"] for n, o, f, _ in ac.whine_frequencies(50)]
    pdf.table(["Order source (50 km/h)", "Order", "f (Hz)", "λ (m)"], rows, [95, 20, 35, 30])
    pdf.body("Speed of sound at 30 °C = {:.1f} m/s. Levels at the ear at 40 km/h: wind {:.1f}, traffic {:.1f}, whine {:.1f} dB(A) → "
             "total {:.1f} dB(A).".format(ac.speed_of_sound(30), ac.wind_noise_level(40), prm.v("traffic_leq_day"),
                                         ac.whine_level(40), ac.db_add([ac.wind_noise_level(40), prm.v("traffic_leq_day"), ac.whine_level(40)])))
    pdf.h1("Unit V — Noise measurement & control")
    rows = [[n, f"{h:g}", f"{L:.1f}"] for (n, h, v_), L in zip(segs, levels)]
    pdf.table(["Activity", "Hours", "dB(A)"], rows, [100, 25, 30])
    for crit, (D, twa) in doses.items():
        pdf.body(f"{crit}: dose {D:.0f} %, TWA {twa:.1f} dB(A)", 9)

    # ---- Labs
    pdf.h1("Part B — Virtual lab summary (simulated)")
    for bc, name in (("CFFF", "Exp 1: MS plate 300×300×3 mm, cantilever"), ("FFFF", "Exp 2: MS plate 300×300×3 mm, free-free")):
        res = plates.ritz_plate(0.3, 0.3, 0.003, plates.MATERIALS["Mild steel (IS 2062)"], bc, n=10, n_modes=6)
        pdf.body(name + ": f = " + ", ".join(f"{f:.1f}" for f in res["f"]) + " Hz", 9)
    res = plates.ritz_plate(0.3, 0.3, 0.004, plates.MATERIALS["GFRP woven E-glass/epoxy"], "FFFF", n=10, n_modes=6)
    pdf.body("Exp 3: GFRP woven plate 300×300×4 mm, free-free: f = " + ", ".join(f"{f:.1f}" for f in res["f"]) + " Hz", 9)
    pdf.body("Exp 4–8: shaker FRF with half-power damping, SLM calibration (94/114 dB), SPL vs distance with critical "
             "distance, insertion loss of enclosure/barrier/absorption, and A/B/C network response — see the app.", 9)

    # ---- Validation
    pdf.add_page()
    pdf.h1("Validation")
    vr = validation.run_all()
    pdf.table(["Check", "Ref", "Computed", "Err %", "Pass"],
              [[r_["Check"], f"{r_['Ref value']:.5g}", f"{r_['Computed']:.5g}", f"{r_['Error %']:.1e}", "PASS" if r_["Pass"] else "FAIL"] for r_ in vr],
              [105, 22, 22, 20, 14], size=7)

    # ---- Equations (selected) & references
    pdf.add_page()
    pdf.h1("Assumptions")
    pdf.table(["Parameter", "Value", "Unit", "Type", "Source"],
              [[r_["Parameter"], r_["Value"], r_["Unit"], r_["Type"], r_["Source"]] for r_ in prm.assumption_rows()],
              [50, 35, 25, 25, 45], size=7)
    pdf.h1("References")
    for k, v in prm.REFERENCES.items():
        pdf.body(f"[{k}] {v}", 8)
    pdf.body("Governing equations are listed in full (with symbol definitions) on the Sources & equations page of the app: "
             + ", ".join(EQUATIONS.keys()) + ".", 8)
    return bytes(pdf.output())
