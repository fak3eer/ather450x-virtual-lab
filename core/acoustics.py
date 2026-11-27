"""Unit IV — basics of acoustics (Kinsler et al. ch. 5–7, 10; IEC 61672 weightings)."""
from __future__ import annotations

import numpy as np

from . import params as prm

P_REF = 20e-6  # Pa
W_REF = 1e-12  # W
I_REF = 1e-12  # W/m^2
R_AIR = 287.05
GAMMA = 1.402


def speed_of_sound(T_c: float) -> float:
    return float(np.sqrt(GAMMA * R_AIR * (T_c + 273.15)))


def air_density(T_c: float, p: float = 101_325.0) -> float:
    return p / (R_AIR * (T_c + 273.15))


def wavelength(f, c):
    return c / np.asarray(f, float)


def wavenumber(f, c):
    return 2 * np.pi * np.asarray(f, float) / c


def spl(p_rms):
    return 20 * np.log10(np.asarray(p_rms, float) / P_REF)


def p_from_spl(L):
    return P_REF * 10 ** (np.asarray(L, float) / 20)


def plane_wave(p_rms, rho, c):
    """Particle velocity, intensity and energy density of a plane progressive wave."""
    u = p_rms / (rho * c)
    I = p_rms ** 2 / (rho * c)
    e = p_rms ** 2 / (rho * c ** 2)
    return {"u_rms": u, "I": I, "e": e, "Z": rho * c}


def spherical_wave(W, r, rho, c, f, Q=1.0):
    """Monopole of power W: pressure, intensity, specific impedance and particle velocity at r."""
    k = 2 * np.pi * f / c
    r = np.asarray(r, float)
    I = Q * W / (4 * np.pi * r ** 2)
    p_rms = np.sqrt(I * rho * c)
    Zs = rho * c * (1j * k * r) / (1 + 1j * k * r)
    u_rms = p_rms / np.abs(Zs)
    e = I / c
    return {"I": I, "p_rms": p_rms, "Lp": spl(p_rms), "Z": Zs, "u_rms": u_rms, "e": e,
            "phase_deg": np.degrees(np.angle(Zs))}


def lw_from_power(W):
    return 10 * np.log10(W / W_REF)


def lp_free_field(Lw, r, Q=1.0):
    """Lp = Lw + DI - 20 log r - 11 (free field), DI = 10 log Q."""
    return Lw + 10 * np.log10(Q) - 20 * np.log10(r) - 10.99


def directivity_index(Q):
    return 10 * np.log10(Q)


def dipole_pattern(theta):
    return np.cos(theta) ** 2


def directivity_from_pattern(theta, D2):
    """Q = I(θ0)/I_avg, with axisymmetric pattern D²(θ) (θ from axis)."""
    I_avg = 0.5 * np.trapezoid(D2 * np.sin(theta), theta)
    return D2.max() / I_avg


def db_add(levels):
    levels = np.asarray(levels, float)
    return float(10 * np.log10(np.sum(10 ** (levels / 10))))


def db_subtract(total, background):
    if total <= background:
        return np.nan
    return float(10 * np.log10(10 ** (total / 10) - 10 ** (background / 10)))


def db_average(levels):
    levels = np.asarray(levels, float)
    return float(10 * np.log10(np.mean(10 ** (levels / 10))))


OCTAVE_CENTRES = np.array([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
THIRD_CENTRES = np.array([25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000,
                          1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000])


def band_edges(fc, fraction=1):
    """Base-2 exact edges for 1/fraction-octave bands (IEC 61260)."""
    fc = np.asarray(fc, float)
    return fc * 2 ** (-1 / (2 * fraction)), fc * 2 ** (1 / (2 * fraction))


def weighting_db(f, curve="A"):
    """IEC 61672-1 analytic A and C; B per IEC 60651 (withdrawn); Z = 0."""
    f = np.asarray(f, float)
    f2 = f ** 2
    if curve == "A":
        ra = 12194 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
        return 20 * np.log10(ra) + 2.00
    if curve == "B":
        rb = 12194 ** 2 * f ** 3 / ((f2 + 20.6 ** 2) * np.sqrt(f2 + 158.5 ** 2) * (f2 + 12194 ** 2))
        return 20 * np.log10(rb) + 0.17
    if curve == "C":
        rc = 12194 ** 2 * f2 / ((f2 + 20.6 ** 2) * (f2 + 12194 ** 2))
        return 20 * np.log10(rc) + 0.06
    return np.zeros_like(f)


def weighted_level(band_levels, centres, curve="A"):
    return db_add(np.asarray(band_levels) + weighting_db(centres, curve))


# ------------------------------------------------------------------ Ather motor/belt whine
def whine_orders():
    p = prm.v("motor_poles") / 2  # pole pairs
    Ns = prm.v("motor_slots")
    lcm = int(np.lcm(int(Ns), int(prm.v("motor_poles"))))
    return [
        ("Electrical fundamental (p × rev)", p, 0.15),
        ("Belt mesh (Z_motor × rev)", prm.v("belt_teeth_motor"), 0.45),
        ("Torque-ripple 6p (6th electrical harmonic)", 6 * p, 1.00),
        (f"Cogging LCM(N_s, 2p) = {lcm}", float(lcm), 0.35),
    ]


def whine_frequencies(speed_kmh):
    n = prm.motor_rpm(speed_kmh) / 60.0
    return [(name, order, order * n, amp) for name, order, amp in whine_orders()]


def wind_noise_level(speed_kmh):
    """At-ear wind/turbulence noise under a helmet (dB(A))."""
    v = max(speed_kmh, 1.0)
    return prm.v("wind_noise_60") + prm.v("wind_noise_slope") * np.log10(v / 60.0)


def whine_level(speed_kmh):
    """Assumed tonal level at the ear, scaling with motor speed (≈ 40 log N)."""
    v = max(speed_kmh, 1.0)
    return prm.v("whine_level_50") + 40 * np.log10(v / 50.0)


def synth_ride_audio(speed_kmh, seconds=3.0, fs=22050, wind_mix=0.25, seed=3, ramp=False):
    """Synthesised Ather 450X tonal whine + broadband road/wind noise (relative levels only)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    if ramp:
        v = np.linspace(5, speed_kmh, len(t))
    else:
        v = np.full(len(t), float(speed_kmh))
    rev = prm.motor_rpm(1.0) * v / 60.0  # rev/s, linear in speed
    phase_rev = 2 * np.pi * np.cumsum(rev) / fs
    y = np.zeros_like(t)
    for name, order, amp in whine_orders():
        f_inst = order * rev
        a = amp * (f_inst < fs / 2 * 0.95)
        y += a * np.sin(order * phase_rev + rng.uniform(0, 2 * np.pi))
    # broadband: pink-ish noise, scaled with speed
    white = rng.standard_normal(len(t))
    spec = np.fft.rfft(white)
    fr = np.fft.rfftfreq(len(t), 1 / fs)
    spec[1:] /= np.sqrt(fr[1:] / 100.0)
    spec[0] = 0
    pink = np.fft.irfft(spec, len(t))
    pink /= np.std(pink)
    y = y / max(np.std(y), 1e-9) + wind_mix * (v / max(speed_kmh, 1)) * pink
    fade = np.minimum(1, np.minimum(t, t[-1] - t) / 0.05)
    return t, y * fade, fs


def band_levels(x, fs, fraction=3, ref=1.0):
    """Fractional-octave band levels (dB re ref²) from a signal via Welch PSD integration."""
    from scipy import signal as ss
    f, P = ss.welch(x, fs, nperseg=min(len(x), 4096))
    centres = THIRD_CENTRES if fraction == 3 else OCTAVE_CENTRES
    lo, hi = band_edges(centres, fraction)
    df = f[1] - f[0]
    L = np.array([10 * np.log10(np.sum(P[(f >= l) & (f < h)]) * df / ref ** 2 + 1e-15) for l, h in zip(lo, hi)])
    keep = hi < fs / 2
    return centres[keep], L[keep]
