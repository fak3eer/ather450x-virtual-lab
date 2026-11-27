"""Virtual-lab instrument simulations (Part B). Every output here is simulated."""
from __future__ import annotations

import numpy as np
from scipy import signal as ss

from . import acoustics as ac
from . import noise, plates


# ------------------------------------------------------------------ modal testing
def impact_test(res, x_in, y_in, x_out, y_out, zeta=0.008, f_max=None, n_avg=5, snr_db=40.0, seed=1,
                hammer_tip_ms=0.6):
    """Simulated roving-hammer impact test: H1 accelerance with averaging, coherence.

    The structure's receptance comes from the Ritz modal model; hammer pulses are half-sines
    (tip contact time sets the usable bandwidth); noise is added to the accelerometer."""
    rng = np.random.default_rng(seed)
    f_max = f_max or 1.25 * float(res["f"][-1])
    tc = hammer_tip_ms / 1000
    fs = max(2.56 * f_max, 8.0 / tc)  # at least 8 samples across the hammer pulse
    T = max(4.0, 12.0 / (2 * np.pi * zeta * res["f"][0]))  # long enough for the decay
    n = int(T * fs)
    f = np.fft.rfftfreq(n, 1 / fs)
    H = plates.plate_frf(res, np.maximum(f, 1e-6), x_in, y_in, x_out, y_out, zeta)
    A = -(2 * np.pi * f) ** 2 * H  # accelerance
    Sff = np.zeros(len(f))
    Sfx = np.zeros(len(f), complex)
    Sxx = np.zeros(len(f))
    t = np.arange(n) / fs
    for _ in range(n_avg):
        F0 = 200 * rng.uniform(0.8, 1.2)
        pulse = np.where(t < tc, F0 * np.sin(np.pi * t / tc), 0.0)
        Fw = np.fft.rfft(pulse)
        Xw = A * Fw
        x = np.fft.irfft(Xw, n)
        x += rng.normal(0, np.std(x) * 10 ** (-snr_db / 20), n)
        fnoise = pulse + rng.normal(0, F0 * 1e-3, n)
        Fw = np.fft.rfft(fnoise)
        Xw = np.fft.rfft(x)
        Sff += np.abs(Fw) ** 2
        Sxx += np.abs(Xw) ** 2
        Sfx += np.conj(Fw) * Xw
    H1 = Sfx / np.maximum(Sff, 1e-30)
    coh = np.abs(Sfx) ** 2 / np.maximum(Sff * Sxx, 1e-30)
    keep = (f > 0.5) & (f <= f_max)
    return f[keep], H1[keep], coh[keep], fs, 1 / T


def peak_pick(f, H, n_peaks, prominence_db=10.0, f_min=10.0, coh=None, coh_min=0.9):
    """Peak picking on |H| (dB) with a prominence test and, if given, a coherence gate."""
    mag = 20 * np.log10(np.abs(H) + 1e-30)
    sel = f >= f_min
    fs_, ms_ = f[sel], mag[sel]
    idx, _ = ss.find_peaks(ms_, prominence=prominence_db)
    if coh is not None:
        cs_ = coh[sel]
        idx = np.array([i for i in idx if cs_[i] >= coh_min], int)
    idx = np.sort(idx)[: n_peaks]
    return fs_[idx]


def match_modes(f_model, f_meas):
    """Pair each model frequency with the nearest measured peak (or NaN)."""
    out = []
    used = set()
    for fm in f_model:
        if len(f_meas) == 0:
            out.append(np.nan)
            continue
        j = int(np.argmin(np.abs(f_meas - fm)))
        if j in used or abs(f_meas[j] - fm) > 0.08 * fm:
            out.append(np.nan)
        else:
            used.add(j)
            out.append(float(f_meas[j]))
    return np.array(out)


def shaker_test(res, x_in, y_in, x_out, y_out, zeta, f_max, T=40.0, nperseg_s=4.0, snr_db=35.0, seed=2):
    """Random excitation through a shaker + stinger; H1 by Welch averaging."""
    rng = np.random.default_rng(seed)
    fs = 2.56 * f_max
    n = int(T * fs)
    force = rng.standard_normal(n)
    b, a = ss.butter(6, 0.95 * f_max / (fs / 2))
    force = ss.lfilter(b, a, force) * 5.0
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    H = plates.plate_frf(res, np.maximum(f, 1e-6), x_in, y_in, x_out, y_out, zeta)
    A = -(2 * np.pi * f) ** 2 * H
    x = np.fft.irfft(np.fft.rfft(force, nfft) * A, nfft)[:n]
    x += rng.normal(0, np.std(x) * 10 ** (-snr_db / 20), n)
    nps = int(nperseg_s * fs)
    fw, Gff = ss.welch(force, fs, nperseg=nps)
    _, Gfx = ss.csd(force, x, fs, nperseg=nps)
    _, Gxx = ss.welch(x, fs, nperseg=nps)
    H1 = Gfx / Gff
    coh = np.abs(Gfx) ** 2 / (Gff * Gxx)
    keep = (fw > 1) & (fw <= f_max)
    return fw[keep], H1[keep], coh[keep], fs, fw[1] - fw[0], n // nps


# ------------------------------------------------------------------ SLM calibration
def slm_calibration(true_sens_mv_pa=46.3, nominal_mv_pa=50.0, cal_levels=(94.0, 114.0), seed=4):
    """SLM uses the nominal sensitivity until calibrated at 94 dB; then checked at 114 dB."""
    rng = np.random.default_rng(seed)
    rows = []
    gain_corr = None
    for i, L in enumerate(cal_levels):
        p = ac.p_from_spl(L)
        v = p * true_sens_mv_pa / 1000 * (1 + rng.normal(0, 0.0005))
        read_before = float(ac.spl(v / (nominal_mv_pa / 1000)))
        if gain_corr is None:
            gain_corr = L - read_before
        read_after = read_before + gain_corr
        rows.append({"Calibrator level (dB)": L, "Mic output (mV rms)": 1000 * v,
                     "Reading before cal (dB)": read_before, "Reading after cal (dB)": read_after,
                     "Error after cal (dB)": read_after - L})
    return rows, gain_corr


# ------------------------------------------------------------------ SPL at locations
def room_survey(Lw, Q, room, alpha, radii, seed=6, scatter=0.4):
    Lx, Ly, Lz = room
    V = Lx * Ly * Lz
    S = 2 * (Lx * Ly + Ly * Lz + Lx * Lz)
    R = noise.room_constant(S, alpha)
    rng = np.random.default_rng(seed)
    L_model = noise.lp_room(Lw, radii, Q, R)
    L_ff = Lw + 10 * np.log10(Q / (4 * np.pi * np.asarray(radii) ** 2))
    L_rev = Lw + 10 * np.log10(4 / R) * np.ones_like(np.asarray(radii, float))
    L_meas = L_model + rng.normal(0, scatter, len(radii))
    return {"V": V, "S": S, "R": R, "rc": noise.critical_distance(Q, R), "T60": noise.sabine_t60(V, S, alpha),
            "L_model": L_model, "L_ff": L_ff, "L_rev": L_rev, "L_meas": L_meas}


# ------------------------------------------------------------------ noise control
SOURCE_OCTAVES = np.array([125, 250, 500, 1000, 2000, 4000])


def source_spectrum_450x(speed=50.0):
    """Octave-band Lp (dB, linear) of the motor/belt at 1 m on a dyno — shaped by the order model (assumed)."""
    base = np.array([62.0, 64.0, 66.0, 68.0, 72.0, 70.0])
    for name, order, f, amp in ac.whine_frequencies(speed):
        j = int(np.argmin(np.abs(np.log2(SOURCE_OCTAVES / f))))
        base[j] = ac.db_add([base[j], 66 + 20 * np.log10(amp + 1e-9) + 10])
    return base


def control_measures(Lp, measure, params):
    bands = SOURCE_OCTAVES
    if measure == "Enclosure (panel + lining)":
        TL = noise.mass_law_tl(params["m_s"], bands)
        alpha = np.interp(bands, noise.ABS_BANDS, noise.ABSORPTION[params["lining"]])
        IL = np.clip(noise.enclosure_il(TL, alpha), 0, None)
    elif measure == "Barrier":
        N = noise.fresnel_number(params["delta"], bands)
        IL = noise.barrier_il_maekawa(N)
    else:  # room absorption
        a0 = np.array(noise.ABSORPTION["Painted concrete"])
        a1 = (1 - params["frac"]) * a0 + params["frac"] * np.array(noise.ABSORPTION[params["lining"]])
        IL = 10 * np.log10(noise.room_constant(params["S"], a1) / noise.room_constant(params["S"], a0))
        IL = IL * params.get("reverb_share", 1.0)
    return IL, Lp - IL


# ------------------------------------------------------------------ weighting networks
def _analog_zpk(curve):
    w = lambda f: 2 * np.pi * f  # noqa: E731
    if curve == "A":
        z = [0, 0, 0, 0]
        p = [-w(20.6), -w(20.6), -w(107.7), -w(737.9), -w(12194), -w(12194)]
    elif curve == "B":
        z = [0, 0, 0]
        p = [-w(20.6), -w(20.6), -w(158.5), -w(12194), -w(12194)]
    else:
        z = [0, 0]
        p = [-w(20.6), -w(20.6), -w(12194), -w(12194)]
    return np.array(z, float), np.array(p, float)


def weighting_filter(curve, fs=48000):
    """Digital weighting network by the bilinear transform, normalised to 0 dB at 1 kHz."""
    z, p = _analog_zpk(curve)
    zd, pd, kd = ss.bilinear_zpk(z, p, 1.0, fs)
    sos = ss.zpk2sos(zd, pd, kd)
    _, h = ss.sosfreqz(sos, worN=[1000.0], fs=fs)
    sos[0, :3] /= np.abs(h[0])
    return sos


def measure_network(curve, freqs, fs=48000, seconds=0.5):
    """Feed pure tones through the network and measure output/input level (as on a bench)."""
    sos = weighting_filter(curve, fs)
    out = []
    for f in freqs:
        t = np.arange(int(seconds * fs)) / fs
        x = np.sin(2 * np.pi * f * t)
        y = ss.sosfilt(sos, x)
        half = len(y) // 2
        out.append(20 * np.log10(np.sqrt(np.mean(y[half:] ** 2)) / np.sqrt(0.5)))
    return np.array(out)


# IEC 61672-1 class 1 tolerance (simplified, dB) by nominal frequency
CLASS1_TOL = {10: (3.0, -np.inf), 20: (2.5, -2.5), 31.5: (2.0, -2.0), 63: (1.5, -1.5), 125: (1.5, -1.5), 250: (1.4, -1.4),
              500: (1.4, -1.4), 1000: (1.1, -1.1), 2000: (1.6, -1.6), 4000: (1.6, -1.6), 8000: (2.1, -3.1),
              16000: (3.5, -17.0)}


def calibrator_signal(level_db=94.0, f=1000.0, fs=48000, T=1.5, t_on=0.3, seed=1):
    """Calibrator tone switched on at t_on (Pa) with a tiny noise floor."""
    t = np.arange(int(T * fs)) / fs
    p = np.where(t > t_on, np.sqrt(2) * ac.p_from_spl(level_db) * np.sin(2 * np.pi * f * t), 0.0)
    return t, p + 1e-4 * np.random.default_rng(seed).standard_normal(len(t))
