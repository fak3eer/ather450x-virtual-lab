"""FFT analyser helpers: spectra, windows, aliasing, leakage, Welch PSD, H1 FRF."""
from __future__ import annotations

import io
import wave

import numpy as np
from scipy import signal as ss

WINDOWS = {
    "Rectangular": "boxcar",
    "Hanning": "hann",
    "Hamming": "hamming",
    "Flat-top": "flattop",
    "Blackman": "blackman",
}


def amplitude_spectrum(x, fs, window="Hanning"):
    """Single-sided amplitude spectrum, corrected for the window's coherent gain."""
    n = len(x)
    w = ss.get_window(WINDOWS[window], n)
    X = np.fft.rfft(x * w)
    amp = np.abs(X) / np.sum(w) * 2
    amp[0] /= 2
    if n % 2 == 0:
        amp[-1] /= 2
    f = np.fft.rfftfreq(n, 1 / fs)
    return f, amp


def alias_frequency(f, fs):
    """Apparent frequency of a tone f sampled at fs (folding)."""
    f_mod = np.mod(f, fs)
    return np.where(f_mod > fs / 2, fs - f_mod, f_mod)


def psd_welch(x, fs, nperseg=None, window="hann"):
    nperseg = nperseg or min(len(x), int(fs * 4))
    return ss.welch(x, fs=fs, window=window, nperseg=nperseg, detrend="constant")


def h1_frf(force, resp, fs, nperseg):
    f, Gff = ss.welch(force, fs=fs, nperseg=nperseg)
    _, Gfx = ss.csd(force, resp, fs=fs, nperseg=nperseg)
    _, Gxx = ss.welch(resp, fs=fs, nperseg=nperseg)
    H1 = Gfx / Gff
    coh = np.abs(Gfx) ** 2 / (Gff * Gxx)
    return f, H1, coh


def wav_bytes(y, fs):
    y = np.asarray(y, float)
    peak = np.max(np.abs(y)) or 1.0
    y16 = np.int16(np.clip(y / peak * 0.89, -1, 1) * 32767)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(fs))
        w.writeframes(y16.tobytes())
    return buf.getvalue()


def read_wav(data: bytes):
    with wave.open(io.BytesIO(data), "rb") as w:
        fs = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[sw]
    x = np.frombuffer(raw, dtype=dtype).astype(float)
    if sw == 1:
        x = x - 128
    x = x.reshape(-1, ch).mean(axis=1) / float(2 ** (8 * sw - 1))
    return x, fs


def analyser_capture(x_analog, fs_analog, fs, N, anti_alias=False, cutoff_frac=0.4):
    """Sample a finely-resolved 'analogue' signal like an FFT analyser front end."""
    x = np.asarray(x_analog, float)
    if anti_alias:
        X = np.fft.rfft(x)
        fa = np.fft.rfftfreq(len(x), 1 / fs_analog)
        X[fa > cutoff_frac * fs] = 0
        x = np.fft.irfft(X, len(x))
    idx = (np.arange(N) * fs_analog / fs).astype(int)
    return x[idx]
