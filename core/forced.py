"""Unit II — forced SDOF vibration, whirling of shafts, vibration instruments."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def magnification(r, z):
    r = np.asarray(r, float)
    with np.errstate(divide="ignore"):
        return 1.0 / np.sqrt((1 - r ** 2) ** 2 + (2 * z * r) ** 2)


def phase(r, z):
    r = np.asarray(r, float)
    return np.arctan2(2 * z * r, 1 - r ** 2)


def harmonic_amplitude(F0, k, m, c, w):
    wn = np.sqrt(k / m)
    z = c / (2 * np.sqrt(k * m))
    return F0 / k * magnification(w / wn, z)


def unbalance_amplitude(m_e: float, M: float, k: float, c: float, w):
    """Rotating unbalance: X = (m e / M) r^2 / sqrt(...). m_e = m*e (kg·m)."""
    wn = np.sqrt(k / M)
    z = c / (2 * np.sqrt(k * M))
    r = np.asarray(w, float) / wn
    return m_e / M * r ** 2 * magnification(r, z)


def transmissibility(r, z):
    """Displacement (base) transmissibility = force transmissibility."""
    r = np.asarray(r, float)
    return np.sqrt(1 + (2 * z * r) ** 2) * magnification(r, z)


def relative_motion_ratio(r, z):
    """Z/Y for base excitation (relative displacement)."""
    r = np.asarray(r, float)
    return r ** 2 * magnification(r, z)


def isolation_efficiency(r, z):
    return 1 - transmissibility(r, z)


def forced_numeric(m, k, c, F0, w, T, x0=0.0, v0=0.0, n=4000):
    t = np.linspace(0, T, n)
    sol = solve_ivp(lambda _t, y: [y[1], (F0 * np.cos(w * _t) - c * y[1] - k * y[0]) / m],
                    (0, T), [x0, v0], t_eval=t, rtol=1e-9, atol=1e-12, method="DOP853")
    return t, sol.y[0]


def base_numeric(m, k, c, Y, w, T, n=4000):
    t = np.linspace(0, T, n)

    def f(_t, s):
        y = Y * np.sin(w * _t)
        yd = Y * w * np.cos(w * _t)
        return [s[1], (-c * (s[1] - yd) - k * (s[0] - y)) / m]

    sol = solve_ivp(f, (0, T), [0.0, 0.0], t_eval=t, rtol=1e-9, atol=1e-12, method="DOP853")
    return t, sol.y[0]


# --------------------------------------------------------------- whirling of shafts
def shaft_stiffness_ss_centre(E, d, L):
    """Simply-supported shaft, load at mid-span: k = 48 E I / L^3."""
    I = np.pi * d ** 4 / 64
    return 48 * E * I / L ** 3


def whirl_critical_speed(E, d, L, m_disc, rho=7850.0):
    """Critical speed (rad/s) of a simply-supported shaft carrying a central disc.

    Returns dict with disc-only, shaft-only (exact π² sqrt(EI/mL^4)) and Dunkerley combined.
    """
    I = np.pi * d ** 4 / 64
    A = np.pi * d ** 2 / 4
    m_per_L = rho * A
    k = 48 * E * I / L ** 3
    w_disc = np.sqrt(k / m_disc)
    w_shaft = np.pi ** 2 * np.sqrt(E * I / (m_per_L * L ** 4))
    w_dunk = 1 / np.sqrt(1 / w_disc ** 2 + 1 / w_shaft ** 2)
    return {"disc": w_disc, "shaft": w_shaft, "dunkerley": w_dunk, "k": k, "static_defl": 9.81 / w_disc ** 2}


def whirl_amplitude(e, r, z=0.0):
    """Whirl radius of shaft centre / eccentricity: r^2 / sqrt((1-r^2)^2+(2zr)^2)."""
    r = np.asarray(r, float)
    return e * r ** 2 * magnification(r, z)


# --------------------------------------------------------------- vibration instruments
def vibrometer_ratio(r, z):
    """Seismic displacement pickup: Z/Y = r^2 / sqrt(...) -> 1 for r >> 1."""
    return relative_motion_ratio(r, z)


def accelerometer_ratio(r, z):
    """Normalised accelerometer output: wn^2 Z / (w^2 Y) = 1/sqrt(...) -> 1 for r << 1."""
    return magnification(r, z)


def usable_range(ratio_fn, z, tol=0.05, rmin=0.01, rmax=20, n=20000):
    r = np.linspace(rmin, rmax, n)
    ok = np.abs(ratio_fn(r, z) - 1) <= tol
    return r, ok


def vibrometer_min_r(z, tol=0.05):
    """Smallest r above which the vibrometer stays within ±tol (contiguous to r → ∞)."""
    r = np.linspace(0.05, 50, 50000)
    bad = np.abs(vibrometer_ratio(r, z) - 1) > tol
    return float(r[np.where(bad)[0][-1] + 1]) if bad.any() else float(r[0])


def accelerometer_max_r(z, tol=0.05):
    """Largest r below which the accelerometer stays within ±tol (contiguous from r → 0)."""
    r = np.linspace(1e-4, 5, 50000)
    bad = np.abs(accelerometer_ratio(r, z) - 1) > tol
    return float(r[np.where(bad)[0][0] - 1]) if bad.any() else float(r[-1])
