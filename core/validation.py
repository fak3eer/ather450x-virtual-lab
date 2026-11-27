"""Analytical-vs-numerical checks shown on the Validation page (and run by pytest)."""
from __future__ import annotations

import numpy as np

from . import acoustics as ac
from . import forced, mdof, noise, plates, ride, sdof
from . import params as prm


def _row(name, unit, ref, num, tol_pct, ref_label="closed form", num_label="numerical"):
    err = abs(num - ref) / abs(ref) * 100 if ref != 0 else abs(num - ref) * 100
    return {"Check": name, "Reference": ref_label, "Ref value": ref, "Computed by": num_label,
            "Computed": num, "Unit": unit, "Error %": err, "Tolerance %": tol_pct, "Pass": err <= tol_pct}


def run_all():
    rows = []
    m, k = prm.rear_corner_masses()[0], prm.v("k_susp_r")
    c = prm.v("c_susp_r")
    t = np.linspace(0, 3, 3001)
    for label, cc in [("under-damped", c), ("critically damped", sdof.c_critical(k, m)), ("over-damped", 2.5 * sdof.c_critical(k, m))]:
        xa = sdof.free_response(t, m, k, cc, 0.02, 0.0)
        xn, _ = sdof.numeric_free_response(t, m, k, cc, 0.02, 0.0)
        err = np.max(np.abs(xa - xn)) / 0.02 * 100
        rows.append({"Check": f"Free SDOF {label}: x(t) closed form vs DOP853 ODE", "Reference": "closed form",
                     "Ref value": 0.02, "Computed by": "solve_ivp", "Computed": float(np.max(np.abs(xn))), "Unit": "m",
                     "Error %": err, "Tolerance %": 0.1, "Pass": err <= 0.1})
    # energy conservation (undamped)
    xn, vn = sdof.numeric_free_response(t, m, k, 0.0, 0.02, 0.0)
    E = sdof.energy(m, k, xn, vn)
    rows.append(_row("Undamped energy conservation over 3 s", "J", E[0], E[-1], 0.1, "E(0)", "E(3 s)"))
    # damped energy: dissipated = ∫ c v² dt
    xd, vd = sdof.numeric_free_response(t, m, k, c, 0.02, 0.0)
    Ed = sdof.energy(m, k, xd, vd)
    diss = np.trapezoid(c * vd ** 2, t)
    rows.append(_row("Damped energy balance: E0 − E(t) = ∫c ẋ² dt", "J", Ed[0] - Ed[-1], diss, 0.1,
                     "E0 − E(T)", "∫c ẋ² dt"))
    # log decrement
    z = sdof.damping_ratio(c, k, m)
    tt = np.linspace(0, 4, 40001)
    x = sdof.free_response(tt, m, k, c, 0.02, 0.0)
    d_meas, _ = sdof.log_decrement_from_signal(tt, x)
    rows.append(_row("Log decrement from peaks vs 2πζ/√(1−ζ²)", "–", sdof.log_decrement_from_zeta(z), d_meas, 0.1,
                     "formula", "peak ratio"))
    # RK4 time-step convergence
    exact = sdof.free_response(np.array([1.0]), m, k, c, 0.02, 0.0)[0]
    errs = []
    for dt in [4e-3, 2e-3, 1e-3]:
        errs.append(abs(sdof.rk4_free(m, k, c, 0.02, 0.0, dt, 1.0)[0] - exact))
    order = np.log2(errs[0] / errs[1])
    rows.append({"Check": "RK4 time-step convergence order (dt 4→2→1 ms)", "Reference": "theory", "Ref value": 4.0,
                 "Computed by": "log2(e_dt/e_dt/2)", "Computed": float(order), "Unit": "–",
                 "Error %": abs(order - 4) / 4 * 100, "Tolerance %": 5.0, "Pass": abs(order - 4) / 4 * 100 <= 5})
    # Rayleigh spring mass vs exact
    ks = 18000
    rows.append(_row("Spring-mass effect: Rayleigh (m+m_s/3) vs exact rod (m_s/m = 0.1)", "rad/s",
                     sdof.exact_spring_mass(ks, 90, 9), sdof.rayleigh_spring_mass(ks, 90, 9), 0.1, "β tanβ = m_s/m", "Rayleigh"))
    # forced steady state amplitude
    w = 1.3 * np.sqrt(k / m)
    tF, xF = forced.forced_numeric(m, k, c, 100.0, w, 12.0, n=24001)
    Xa = forced.harmonic_amplitude(100.0, k, m, c, w)
    tail = xF[tF > 9]
    rows.append(_row("Harmonic forcing: steady amplitude, closed form vs ODE", "m", Xa,
                     (tail.max() - tail.min()) / 2, 0.1))
    tB, xB = forced.base_numeric(m, k, c, 0.01, 2.0 * np.sqrt(k / m), 12.0, n=24001)
    TR = forced.transmissibility(2.0, sdof.damping_ratio(c, k, m)) * 0.01
    tail = xB[tB > 9]
    rows.append(_row("Base excitation: transmissibility, closed form vs ODE (r = 2)", "m", TR,
                     (tail.max() - tail.min()) / 2, 0.1))
    # whirling: Dunkerley vs Rayleigh-like exact? shaft-only exact vs Rayleigh sine
    E, d, Ls = 210e9, prm.v("shaft_d"), prm.v("shaft_L")
    I = np.pi * d ** 4 / 64
    mL = 7850 * np.pi * d ** 2 / 4
    w_exact = np.pi ** 2 * np.sqrt(E * I / (mL * Ls ** 4))
    xs = np.linspace(0, Ls, 2001)
    yv = xs * (Ls ** 3 - 2 * Ls * xs ** 2 + xs ** 3)  # static deflection under self-weight
    ypp = -12 * Ls * xs + 12 * xs ** 2
    w_ray = np.sqrt(np.trapezoid(E * I * ypp ** 2, xs) / np.trapezoid(mL * yv ** 2, xs))
    rows.append(_row("Whirling: shaft-only critical speed, exact π²√(EI/mL⁴) vs Rayleigh (static-deflection curve)", "rad/s", w_exact, w_ray, 0.1))
    # MDOF methods vs exact
    for model in (mdof.quarter_2dof(), mdof.chain_3dof(), mdof.pitch_bounce()):
        r = mdof.compare_methods(model)
        we = r["exact"][0]
        rows.append(_row(f"{model.name}: matrix iteration ω₁", "rad/s", we[0], r["mi"][0][0], 0.1, "eigh", "matrix iteration"))
        rows.append(_row(f"{model.name}: Stodola ω₁", "rad/s", we[0], r["stodola"][0][0], 0.1, "eigh", "Stodola"))
        rows.append(_row(f"{model.name}: matrix iteration ω_n (highest)", "rad/s", we[-1], r["mi"][0][-1], 0.1, "eigh", "MI + sweeping"))
        du = r["dunkerley"]
        rows.append({"Check": f"{model.name}: Dunkerley is a lower bound", "Reference": "eigh", "Ref value": we[0],
                     "Computed by": "Dunkerley", "Computed": du, "Unit": "rad/s",
                     "Error %": abs(du - we[0]) / we[0] * 100, "Tolerance %": np.nan, "Pass": bool(du <= we[0] * (1 + 1e-12))})
    # influence coefficients by definition vs K^-1
    m3 = mdof.chain_3dof()
    A_def = mdof.chain_flexibility(m3.extra["springs"])
    A_inv = mdof.influence_coefficients(m3.K)
    rows.append(_row("Influence coefficients: definition vs K⁻¹ (max entry)", "m/N", np.max(A_def), np.max(A_inv), 0.1,
                     "series springs", "K⁻¹"))
    # ride: time vs frequency domain
    sc = prm.build_scooter()
    G0 = prm.ISO8608_CLASSES["C (average)"]
    x, zr = ride.iso8608_profile(1200, 0.02, G0, seed=11)
    sim = ride.simulate(sc, x, zr, 30)
    aw_t = ride.evaluate_event(sim)["aw_rms"]
    aw_f = ride.psd_ride(sc, G0, 30)["aw"]
    rows.append(_row("Ride aw: time-domain (1.2 km, class C) vs PSD method", "m/s²", aw_f, aw_t, 5.0, "PSD ∫|H|²|Wk|²G df",
                     "time simulation"))
    # ISO 8608 synthesis variance
    xs8, zs8 = ride.iso8608_profile(5000, 0.05, G0, seed=1)
    n = np.linspace(0.011, 5.0, 200000)
    var_ref = np.trapezoid(ride.iso8608_psd(n, G0), n)
    rows.append(_row("ISO 8608 synthesis: profile variance vs ∫G_d dn", "m²", var_ref, float(np.var(zs8)), 2.0,
                     "∫G_d(n) dn", "synthesised"))
    # plates
    mat = plates.Material("iso", 200e9, 200e9, 200e9 / 2.6, 0.3, 7800)
    a, h = 0.3, 0.003
    D = 200e9 * h ** 3 / (12 * 0.91)
    rf = plates.ritz_plate(a, a, h, mat, "FFFF", n=10, n_modes=6)
    lam = plates.frequency_parameter(rf, a, D)
    for i in range(3):
        rows.append(_row(f"Free-free square plate λ{i+1} (Ritz) vs Leissa & Narita", "–", plates.LEISSA_FFFF[i], lam[i], 0.1,
                         "Leissa & Narita", "Ritz 10×10"))
    rc = plates.ritz_plate(a, a, h, mat, "CFFF", n=10, n_modes=6)
    lam = plates.frequency_parameter(rc, a, D)
    rows.append(_row("Cantilever square plate λ1 (Ritz) vs Leissa 1969", "–", plates.LEISSA_CFFF[0], lam[0], 1.0,
                     "Leissa 1969", "Ritz 10×10"))
    # Ritz convergence
    r8 = plates.frequency_parameter(plates.ritz_plate(a, a, h, mat, "CFFF", n=8, n_modes=1), a, D)[0]
    r12 = plates.frequency_parameter(plates.ritz_plate(a, a, h, mat, "CFFF", n=12, n_modes=1), a, D)[0]
    rows.append(_row("Ritz convergence: cantilever λ1, 8×8 vs 12×12 terms", "–", r12, r8, 0.1, "12×12", "8×8"))
    # half-power damping
    rp = plates.ritz_plate(0.3, 0.3, 0.003, plates.MATERIALS["Mild steel (IS 2062)"], "CFFF", n=10)
    f = np.linspace(1, 120, 20000)
    H = plates.plate_frf(rp, f, 0.25, 0.25, 0.29, 0.29, 0.01)
    fn, zhp, _ = plates.half_power_damping(f, np.abs(H), rp["f"][0])
    rows.append(_row("Half-power bandwidth ζ from synthetic FRF", "–", 0.01, zhp, 2.0, "input ζ", "half-power"))
    # acoustics
    rows.append(_row("Speed of sound at 20 °C: √(γRT) vs 331.3√(1+T/273.15)", "m/s",
                     331.3 * np.sqrt(1 + 20 / 273.15), ac.speed_of_sound(20), 0.1))
    rows.append(_row("A-weighting at 1 kHz = 0 dB (IEC 61672)", "dB", 1.0, 1.0 + float(ac.weighting_db([1000], "A")[0]), 0.1,
                     "0 dB", "formula"))
    rows.append(_row("A-weighting at 100 Hz = −19.1 dB (IEC 61672 table)", "dB", -19.1, float(ac.weighting_db([100], "A")[0]), 0.5))
    rows.append(_row("dB addition 90 ⊕ 90 = 93.01 dB", "dB", 90 + 10 * np.log10(2), ac.db_add([90, 90]), 0.01))
    sw = ac.spherical_wave(1e-3, np.array([1.0, 2.0]), 1.204, 343.0, 1000.0)
    rows.append(_row("Inverse-square law: Lp(1 m) − Lp(2 m) = 6.02 dB", "dB", 20 * np.log10(2), float(sw["Lp"][0] - sw["Lp"][1]), 0.1))
    # time-weighting: steady tone, Fast level converges to Leq
    fs = 48000
    tt = np.arange(fs * 3) / fs
    p = np.sqrt(2) * 1.0 * np.sin(2 * np.pi * 1000 * tt)
    LF = noise.time_weighted_level(p, fs, 0.125)
    rows.append(_row("SLM Fast on 94 dB calibrator tone (1 Pa rms)", "dB", 93.98, float(LF[-1]), 0.05, "20log(1/20µPa)", "exp. averaging"))
    # intensity probe
    Im, It = noise.pp_probe_measurement(500, 0.012)
    rows.append(_row("p–p intensity probe in a plane wave (Δr = 12 mm, 500 Hz)", "W/m²", It * float(noise.pp_intensity_error(2 * np.pi * 500 / 343 * 0.012)), Im, 1.0,
                     "I·sinc(kΔr)", "two-mic simulation"))
    # dosimeter
    D_, twa = noise.dose([88], [4], 85, 3)
    rows.append(_row("Dose: 88 dB(A) for 4 h (NIOSH) = 100 %", "%", 100.0, D_, 0.1))
    return rows
