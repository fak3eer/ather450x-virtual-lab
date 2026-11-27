"""Unit I — free vibration of single-degree-of-freedom systems (Rao ch. 2, Grover ch. 2-3)."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def k_series(*ks: float) -> float:
    return 1.0 / sum(1.0 / k for k in ks)


def k_parallel(*ks: float) -> float:
    return float(sum(ks))


def omega_n(k: float, m: float) -> float:
    return float(np.sqrt(k / m))


def f_n(k: float, m: float) -> float:
    return omega_n(k, m) / (2 * np.pi)


def rayleigh_spring_mass(k: float, m: float, m_spring: float) -> float:
    """Natural frequency (rad/s) with spring mass by Rayleigh: m_eff = m + m_s/3."""
    return float(np.sqrt(k / (m + m_spring / 3.0)))


def exact_spring_mass(k: float, m: float, m_spring: float) -> float:
    """Exact fundamental of a mass on a uniform elastic rod (spring) of mass m_s.

    Solves beta * tan(beta) = m_s/m with omega = beta*sqrt(k/m_s).
    """
    if m_spring <= 0:
        return omega_n(k, m)
    r = m_spring / m
    from scipy.optimize import brentq
    beta = brentq(lambda b: b * np.tan(b) - r, 1e-9, np.pi / 2 - 1e-12)
    return float(beta * np.sqrt(k / m_spring))


def damping_ratio(c: float, k: float, m: float) -> float:
    return c / (2 * np.sqrt(k * m))


def c_critical(k: float, m: float) -> float:
    return 2 * np.sqrt(k * m)


def free_response(t: np.ndarray, m: float, k: float, c: float, x0: float, v0: float) -> np.ndarray:
    """Closed-form free response for under, critically and over-damped cases."""
    wn = omega_n(k, m)
    z = damping_ratio(c, k, m)
    if np.isclose(z, 1.0, atol=1e-9):
        return (x0 + (v0 + wn * x0) * t) * np.exp(-wn * t)
    if z < 1:
        wd = wn * np.sqrt(1 - z * z)
        return np.exp(-z * wn * t) * (x0 * np.cos(wd * t) + (v0 + z * wn * x0) / wd * np.sin(wd * t))
    s = wn * np.sqrt(z * z - 1)
    r1, r2 = -z * wn + s, -z * wn - s
    C1 = (v0 - r2 * x0) / (r1 - r2)
    C2 = x0 - C1
    return C1 * np.exp(r1 * t) + C2 * np.exp(r2 * t)


def numeric_free_response(t: np.ndarray, m: float, k: float, c: float, x0: float, v0: float,
                          rtol: float = 1e-10, atol: float = 1e-12):
    sol = solve_ivp(lambda _t, y: [y[1], -(c * y[1] + k * y[0]) / m], (t[0], t[-1]), [x0, v0],
                    t_eval=t, rtol=rtol, atol=atol, method="DOP853")
    return sol.y[0], sol.y[1]


def rk4_free(m, k, c, x0, v0, dt, T):
    """Fixed-step RK4 used for the time-step convergence study."""
    n = int(round(T / dt))
    y = np.array([x0, v0], float)

    def f(y):
        return np.array([y[1], -(c * y[1] + k * y[0]) / m])

    for _ in range(n):
        k1 = f(y)
        k2 = f(y + dt / 2 * k1)
        k3 = f(y + dt / 2 * k2)
        k4 = f(y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def log_decrement_from_zeta(z: float) -> float:
    return 2 * np.pi * z / np.sqrt(1 - z * z)


def zeta_from_log_decrement(delta: float) -> float:
    return delta / np.sqrt(4 * np.pi ** 2 + delta ** 2)


def log_decrement_from_signal(t: np.ndarray, x: np.ndarray, n_cycles: int = 1):
    """Measure log decrement from successive positive peaks of a sampled signal."""
    idx = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > 0))[0] + 1
    if len(idx) < n_cycles + 1:
        return np.nan, idx
    # refine peaks with parabolic interpolation
    peaks = []
    for i in idx:
        y0, y1, y2 = x[i - 1], x[i], x[i + 1]
        den = y0 - 2 * y1 + y2
        p = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        peaks.append(y1 - 0.25 * (y0 - y2) * p)
    peaks = np.array(peaks)
    delta = np.log(peaks[0] / peaks[n_cycles]) / n_cycles
    return float(delta), idx


def energy(m: float, k: float, x: np.ndarray, xdot: np.ndarray) -> np.ndarray:
    return 0.5 * m * xdot ** 2 + 0.5 * k * x ** 2


def energy_loss_per_cycle_fraction(z: float) -> float:
    """Fraction of energy lost per cycle: 1 - exp(-2 δ)."""
    return 1 - np.exp(-2 * log_decrement_from_zeta(z))


def damping_regime(z: float) -> str:
    if np.isclose(z, 1.0, atol=1e-3):
        return "Critically damped"
    return "Under-damped" if z < 1 else "Over-damped"


def coulomb_free_response(t, m, k, mu_N, x0):
    """Coulomb (dry-friction) damping — amplitude decays linearly by 4F/k per cycle."""
    sol = solve_ivp(lambda _t, y: [y[1], -(k * y[0] + mu_N * np.sign(y[1])) / m],
                    (t[0], t[-1]), [x0, 0.0], t_eval=t, max_step=(t[1] - t[0]))
    return sol.y[0]


def coulomb_envelope(t, m, k, mu_N, x0):
    """Amplitude envelope with Coulomb damping: drops 4F/k every period."""
    wn = omega_n(k, m)
    return np.clip(x0 - 4 * mu_N / k * t * wn / (2 * np.pi), 0, None)
