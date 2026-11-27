"""Unit V — noise measurement & control."""
from __future__ import annotations

import numpy as np
from scipy import signal as ss

from . import acoustics as ac

TIME_CONSTANTS = {"Fast": 0.125, "Slow": 1.0, "Impulse": 0.035}


def time_weighted_level(p, fs, tau):
    """Exponential time weighting of p² (IEC 61672): y' = (p² - y)/τ."""
    a = np.exp(-1 / (fs * tau))
    y = ss.lfilter([1 - a], [1, -a], p ** 2)
    return 10 * np.log10(np.maximum(y, 1e-20) / ac.P_REF ** 2)


def leq(p, fs=None):
    return float(10 * np.log10(np.mean(p ** 2) / ac.P_REF ** 2))


def leq_from_levels(levels, durations=None):
    levels = np.asarray(levels, float)
    w = np.ones_like(levels) if durations is None else np.asarray(durations, float)
    return float(10 * np.log10(np.sum(w * 10 ** (levels / 10)) / np.sum(w)))


def percentile_levels(L):
    return {"L10": float(np.percentile(L, 90)), "L50": float(np.percentile(L, 50)),
            "L90": float(np.percentile(L, 10)), "Lmax": float(np.max(L)), "Lmin": float(np.min(L))}


def weight_signal(x, fs, curve="A"):
    """Apply A/B/C weighting to a time signal in the frequency domain."""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / fs)
    g = np.zeros_like(f)
    g[1:] = 10 ** (ac.weighting_db(f[1:], curve) / 20)
    return np.fft.irfft(X * g, n)


# ------------------------------------------------------------------ dosimetry
CRITERIA = {
    "NIOSH REL (85 dB(A), 3 dB exchange)": (85.0, 3.0),
    "Karnataka Factories Rules / OSHA (90 dB(A), 5 dB exchange)": (90.0, 5.0),
}


def allowed_hours(L, Lc, q):
    return 8.0 / 2 ** ((np.asarray(L, float) - Lc) / q)


def dose(levels, hours, Lc, q, threshold=None):
    levels = np.asarray(levels, float)
    hours = np.asarray(hours, float)
    T = allowed_hours(levels, Lc, q)
    mask = np.ones_like(levels, bool) if threshold is None else levels >= threshold
    D = 100 * np.sum(np.where(mask, hours / T, 0.0))
    twa = Lc + q / np.log10(2) * np.log10(D / 100) if D > 0 else -np.inf
    return float(D), float(twa)


# ------------------------------------------------------------------ sound power (ISO 3744)
def iso3744_positions(r, n=10):
    """Key microphone positions on a hemisphere (ISO 3744 Annex B, 10 points, normalised)."""
    pts = np.array([[-0.99, 0, 0.15], [0.50, -0.86, 0.15], [0.50, 0.86, 0.15], [-0.45, 0.77, 0.45],
                    [-0.45, -0.77, 0.45], [0.89, 0, 0.45], [0.33, 0.57, 0.75], [-0.66, 0, 0.75],
                    [0.33, -0.57, 0.75], [0, 0, 1.0]])
    return pts[:n] * r


def sound_power_from_spl(Lp, r, K1=0.0, K2=0.0, surface="hemisphere"):
    S = 2 * np.pi * r ** 2 if surface == "hemisphere" else 4 * np.pi * r ** 2
    Lp_bar = ac.db_average(Lp)
    return float(Lp_bar - K1 - K2 + 10 * np.log10(S / 1.0)), Lp_bar, S


def background_correction(delta_L):
    """ISO 3744 K1 = -10 log(1 - 10^(-0.1 ΔL)); valid for ΔL ≥ 6 dB (≥ 10 dB → negligible)."""
    if delta_L <= 0:
        return np.nan
    return float(-10 * np.log10(1 - 10 ** (-0.1 * delta_L)))


# ------------------------------------------------------------------ rooms & control
def sabine_t60(V, S, alpha):
    return 0.161 * V / (S * alpha)


def room_constant(S, alpha):
    return S * alpha / (1 - alpha)


def lp_room(Lw, r, Q, R):
    return Lw + 10 * np.log10(Q / (4 * np.pi * np.asarray(r, float) ** 2) + 4 / R)


def critical_distance(Q, R):
    return float(np.sqrt(Q * R / (16 * np.pi)))


def mass_law_tl(m_s, f, field=True):
    """Transmission loss of a single limp panel (dB). Normal incidence: 20 log(m f) - 42."""
    tl0 = 20 * np.log10(m_s * np.asarray(f, float)) - 42.0
    return tl0 - 5.0 if field else tl0


def coincidence_frequency(E, rho, h, nu=0.3, c=343.0):
    D = E * h ** 3 / (12 * (1 - nu ** 2))
    return c ** 2 / (2 * np.pi) * np.sqrt(rho * h / D)


def enclosure_il(TL, alpha_inside):
    """Approximate enclosure insertion loss: IL ≈ TL + 10 log10(ᾱ) (Bies & Hansen)."""
    return np.asarray(TL, float) + 10 * np.log10(np.clip(alpha_inside, 1e-3, 1.0))


def barrier_il_maekawa(N):
    N = np.asarray(N, float)
    return np.where(N > -0.2, 10 * np.log10(np.clip(3 + 20 * N, 1, None)), 0.0)


def fresnel_number(path_diff, f, c=343.0):
    return 2 * path_diff * np.asarray(f, float) / c


# typical octave-band absorption coefficients (125 Hz … 4 kHz), Bies et al. / manufacturer data
ABSORPTION = {
    "Painted concrete": [0.01, 0.01, 0.02, 0.02, 0.02, 0.02],
    "Glass window": [0.35, 0.25, 0.18, 0.12, 0.07, 0.04],
    "Plywood panel 10 mm on studs": [0.28, 0.22, 0.17, 0.09, 0.10, 0.11],
    "Heavy curtain (pleated)": [0.07, 0.31, 0.49, 0.75, 0.70, 0.60],
    "Carpet on concrete": [0.02, 0.06, 0.14, 0.37, 0.60, 0.65],
    "Mineral wool 50 mm": [0.20, 0.65, 0.95, 1.00, 0.98, 0.95],
    "PU acoustic foam 25 mm": [0.08, 0.25, 0.55, 0.80, 0.90, 0.92],
    "PU acoustic foam 50 mm": [0.18, 0.45, 0.85, 0.98, 0.98, 0.96],
}
ABS_BANDS = np.array([125, 250, 500, 1000, 2000, 4000])

SURFACE_DENSITY = {  # kg/m^2
    "ABS body panel 3 mm": 3.2,
    "Steel sheet 1 mm": 7.85,
    "Aluminium 2 mm": 5.4,
    "Plywood 12 mm": 7.2,
    "Mass-loaded vinyl 5 kg/m²": 5.0,
    "Glass 6 mm": 15.0,
}


# ------------------------------------------------------------------ intensity probe (p–p)
def pp_intensity_error(k_dr):
    """Finite-difference bias of a p–p intensity probe in a plane wave: Î/I = sin(kΔr)/(kΔr)."""
    k_dr = np.asarray(k_dr, float)
    return np.sinc(k_dr / np.pi)


def pp_probe_measurement(f, dr, Lp=80.0, rho=1.2, c=343.0, fs=51200, T=0.5, reflection=0.0, phase_mismatch_deg=0.0):
    """Simulated two-microphone intensity measurement of a plane wave (+ optional reflected wave)."""
    t = np.arange(int(fs * T)) / fs
    A = np.sqrt(2) * ac.p_from_spl(Lp)
    k = 2 * np.pi * f / c
    w = 2 * np.pi * f
    pm = np.radians(phase_mismatch_deg)

    def p(x, extra=0.0):
        return A * (np.cos(w * t - k * x + extra) + reflection * np.cos(w * t + k * x + extra))

    p1, p2 = p(-dr / 2), p(dr / 2, pm)
    pbar = (p1 + p2) / 2
    dp = p2 - p1
    u = -np.cumsum(dp) / (rho * dr * fs)
    u -= np.mean(u)
    I_meas = float(np.mean(pbar * u))
    I_true = (A ** 2 / 2) * (1 - reflection ** 2) / (rho * c)
    return I_meas, I_true


# ------------------------------------------------------------------ synthetic field signals
def synth_traffic_pressure(duration=30.0, fs=8000, leq_target=74.0, seed=5, horns=True, passby=True):
    """Synthetic roadside traffic noise p(t) (Pa): pink-ish broadband with slow level
    fluctuation, a few horn blasts (≈ 400/500 Hz dual tone) and one scooter pass-by.
    Calibrated so that the unweighted Leq equals `leq_target` before events are added."""
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    white = rng.standard_normal(n)
    X = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1 / fs)
    X[1:] /= np.sqrt(np.maximum(f[1:], 20.0) / 100.0)
    X[0] = 0
    x = np.fft.irfft(X, n)
    env = 1 + 0.5 * np.sin(2 * np.pi * t / 9.0) + 0.3 * np.sin(2 * np.pi * t / 3.7 + 1)
    x = x * env
    x = x / np.sqrt(np.mean(x ** 2)) * ac.p_from_spl(leq_target)
    if horns:
        for t0 in rng.uniform(2, duration - 2, 3):
            m = (t > t0) & (t < t0 + 0.6)
            x[m] += ac.p_from_spl(leq_target + 14) * np.sqrt(2) * (np.sin(2 * np.pi * 410 * t[m]) + np.sin(2 * np.pi * 510 * t[m])) / 2
    if passby:
        tc = duration * 0.6
        d = np.sqrt(4.0 ** 2 + (12.0 * (t - tc)) ** 2)
        x += ac.p_from_spl(leq_target + 6) * (4.0 / d) * rng.standard_normal(n) * 0.7
    return t, x


CONTROL_MEASURES = [
    # (measure, where, path, reduction dB, basis/source)
    ("Ear-muff inserts inside the helmet", "Receiver", "Wind + traffic at ear", 10.0,
     "Swedish helmet-earmuff study reported ≈ 10 dB at-ear reduction (review, PMC539364)."),
    ("Foam ear-plugs (properly fitted, derated NRR)", "Receiver", "Wind + traffic at ear", 12.0,
     "NRR 29 derated 50 % per NIOSH practice for real-world fit ≈ 12 dB (assumption)."),
    ("Neck-seal / visor-seal helmet modification", "Path", "Wind noise at ear", 5.0,
     "Lower, Hurst & Thomas: 5–8 dB from sealing around the neck and visor (IOA proceedings)."),
    ("Low windscreen raised to deflect turbulence above helmet", "Path", "Wind noise at ear", 3.0,
     "Windscreen height/angle is a major factor (Lower et al.); 3 dB conservative assumption."),
    ("Skewed rotor (one slot pitch) on the PMSM", "Source", "Motor torque-ripple tone", 8.0,
     "Skewing suppresses slot harmonics/cogging; 6–10 dB typical in motor NVH literature (assumption)."),
    ("Belt-cover lined with 25 mm PU foam", "Path", "Belt-mesh tone", None,
     "Computed: enclosure IL ≈ TL(3 mm ABS) + 10 log ᾱ at the belt-mesh frequency."),
]


def simulate_iso3744(Lw_true, r, L_bg, seed=11, directivity_db=1.5, scatter_db=0.5):
    """Synthetic ISO 3744 survey: mild front/rear directivity + scatter + background."""
    rng = np.random.default_rng(seed)
    pos = iso3744_positions(r)
    dirv = directivity_db * np.cos(np.arctan2(pos[:, 1], pos[:, 0]))
    L_src = Lw_true - 10 * np.log10(2 * np.pi * r ** 2) + dirv + rng.normal(0, scatter_db, len(pos))
    L_meas = np.array([ac.db_add([L, L_bg]) for L in L_src])
    return pos, L_meas


def rider_ear_level(speed_kmh, traffic_db, wind_red=0.0, whine_red=0.0, ear_red=0.0):
    """At-ear level (dB(A)) = wind ⊕ traffic ⊕ whine, with optional reductions."""
    return ac.db_add([ac.wind_noise_level(speed_kmh) - wind_red, traffic_db,
                      ac.whine_level(speed_kmh) - whine_red]) - ear_red
