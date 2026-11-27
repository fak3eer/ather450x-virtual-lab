"""Road ride: ISO 8608 road profiles, half-scooter + rider model, ISO 2631-1 evaluation."""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from . import params as prm

# ===================================================================== ISO 2631-1 Wk
WK = dict(f1=0.4, f2=100.0, f3=12.5, f4=12.5, Q4=0.63, f5=2.37, Q5=0.91, f6=3.35, Q6=0.91)


def wk_response(f):
    """Complex Wk frequency weighting (ISO 2631-1 Annex A, band-limiting × weighting)."""
    f = np.asarray(f, float)
    s = 2j * np.pi * f
    w1, w2, w3, w4, w5, w6 = (2 * np.pi * WK[k] for k in ("f1", "f2", "f3", "f4", "f5", "f6"))
    Q1 = 1 / np.sqrt(2)
    Hh = s ** 2 / (s ** 2 + w1 / Q1 * s + w1 ** 2)
    Hl = w2 ** 2 / (s ** 2 + w2 / Q1 * s + w2 ** 2)
    Ht = (1 + s / w3) / (1 + s / (WK["Q4"] * w4) + s ** 2 / w4 ** 2)
    Hs = (1 + s / (WK["Q5"] * w5) + s ** 2 / w5 ** 2) / (1 + s / (WK["Q6"] * w6) + s ** 2 / w6 ** 2) * (w5 / w6) ** 2
    return Hh * Hl * Ht * Hs


def apply_wk(a, fs):
    """Weight a time history in the frequency domain (exact, zero-phase-error free)."""
    n = len(a)
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    A = np.fft.rfft(a, nfft)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    return np.fft.irfft(A * wk_response(f), nfft)[:n]


def iso2631_metrics(aw, fs):
    rms = float(np.sqrt(np.mean(aw ** 2)))
    peak = float(np.max(np.abs(aw)))
    vdv = float((np.sum(aw ** 4) / fs) ** 0.25)
    win = int(fs)  # 1 s running r.m.s. (linear integration) for MTVV
    if len(aw) >= win:
        c = np.cumsum(np.concatenate([[0], aw ** 2]))
        run = np.sqrt((c[win:] - c[:-win]) / win)
        mtvv = float(np.max(run))
    else:
        mtvv = rms
    cf = peak / rms if rms > 0 else np.nan
    return {"aw_rms": rms, "peak": peak, "VDV": vdv, "MTVV": mtvv, "crest": cf,
            "verdict": prm.comfort_verdict(rms), "basic_ok": cf <= 9,
            "MTVV/aw": mtvv / rms if rms > 0 else np.nan, "VDV/(aw T^¼)": vdv / (rms * (len(aw) / fs) ** 0.25) if rms > 0 else np.nan}


# ===================================================================== road profiles
def iso8608_psd(n, Gd0, w=2.0, n0=0.1):
    return Gd0 * (np.asarray(n, float) / n0) ** (-w)


def iso8608_profile(length, dx, Gd0, seed=7, n_min=0.011, n_max=5.0, w=2.0):
    """Random-phase harmonic synthesis of an ISO 8608 profile (track elevation, m)."""
    N = int(round(length / dx))
    x = np.arange(N) * dx
    dn = 1.0 / (N * dx)
    n = np.arange(1, N // 2) * dn
    amp = np.sqrt(2 * iso8608_psd(n, Gd0, w) * dn)
    amp[(n < n_min) | (n > n_max)] = 0.0
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi, len(n))
    spec = np.zeros(N // 2 + 1, complex)
    spec[1:len(n) + 1] = amp * np.exp(1j * phi) * N / 2
    z = np.fft.irfft(spec, N)
    return x, z


def hump_profile(x, x0, height=0.10, chord=3.7):
    """Circular-arc speed hump (IRC:99-2018 geometry by default)."""
    R = (chord ** 2 / 4 + height ** 2) / (2 * height)
    xi = x - x0 - chord / 2
    z = np.sqrt(np.clip(R ** 2 - xi ** 2, 0, None)) - (R - height)
    return np.where(np.abs(xi) <= chord / 2, np.clip(z, 0, None), 0.0)


def pothole_profile(x, x0, depth=0.05, length=0.6):
    xi = x - x0
    return np.where((xi >= 0) & (xi <= length), -depth * 0.5 * (1 - np.cos(2 * np.pi * xi / length)), 0.0)


# ===================================================================== half-scooter model
DOF_NAMES = ["body bounce z", "body pitch θ", "front unsprung", "rear unsprung", "rider"]


def half_scooter_matrices(sc: prm.Scooter):
    """DOF: [z, θ, z_uf, z_ur, z_rider, (z_pillion)]. θ positive = nose up.
    Body point at x (forward of CG) moves z + xθ."""
    has_p = sc.m_pillion > 0
    n = 6 if has_p else 5
    M = np.zeros((n, n))
    K = np.zeros((n, n))
    C = np.zeros((n, n))
    M[0, 0], M[1, 1], M[2, 2], M[3, 3], M[4, 4] = sc.m_s, sc.I_y, sc.m_uf, sc.m_ur, sc.m_rider
    if has_p:
        M[5, 5] = sc.m_pillion

    def add(vec, k, c):
        vec = np.asarray(vec, float)
        K[:] += k * np.outer(vec, vec)
        C[:] += c * np.outer(vec, vec)

    def body(x):
        e = np.zeros(n)
        e[0], e[1] = 1.0, x
        return e

    e = np.eye(n)
    add(body(sc.a) - e[2], sc.k_f, sc.c_f)
    add(body(-sc.b) - e[3], sc.k_r, sc.c_r)
    add(body(sc.x_rider) - e[4], sc.k_seat, sc.c_seat)
    if has_p:
        add(body(sc.x_pillion) - e[5], sc.k_seat * sc.m_pillion / sc.m_rider, sc.c_seat * sc.m_pillion / sc.m_rider)
    K[2, 2] += sc.kt_f
    K[3, 3] += sc.kt_r
    Bf = np.zeros(n)
    Bf[2] = sc.kt_f
    Br = np.zeros(n)
    Br[3] = sc.kt_r
    return M, K, C, Bf, Br


def seat_vector(sc: prm.Scooter, who="rider"):
    """ISO 2631 evaluation point. The seat cushion and seated body are lumped into one
    occupant DOF (k_seat, c_seat); its acceleration is taken as the seat–occupant interface
    acceleration. who = 'rider' | 'pillion' | 'frame' (rigid frame point under the rider)."""
    n = 6 if sc.m_pillion > 0 else 5
    c = np.zeros(n)
    if who == "rider":
        c[4] = 1.0
    elif who == "pillion" and n == 6:
        c[5] = 1.0
    else:
        c[0] = 1.0
        c[1] = sc.x_rider
    return c


def envelope_filter_psd(n_sp, lc=None):
    lc = prm.v("contact_length") if lc is None else lc
    return np.sinc(np.asarray(n_sp) * lc) ** 2


def envelope_profile(x, z, lc=None):
    lc = prm.v("contact_length") if lc is None else lc
    dx = x[1] - x[0]
    nwin = max(1, int(round(lc / dx)))
    if nwin == 1:
        return z
    return np.convolve(z, np.ones(nwin) / nwin, mode="same")


def frf(sc: prm.Scooter, f, speed_ms):
    """Displacement FRFs of all DOFs to a single-track road input (front, rear delayed)."""
    M, K, C, Bf, Br = half_scooter_matrices(sc)
    w = 2 * np.pi * np.asarray(f, float)
    tau = (sc.a + sc.b) / speed_ms
    Z = K[None] - (w ** 2)[:, None, None] * M[None] + 1j * w[:, None, None] * C[None]
    F = Bf[None, :] + Br[None, :] * np.exp(-1j * w * tau)[:, None]
    Q = np.linalg.solve(Z, F[..., None])[..., 0]
    return Q  # shape (nf, ndof)


def psd_ride(sc: prm.Scooter, Gd0, speed_kmh, f=None, who="rider"):
    """Frequency-domain ride evaluation: returns weighted r.m.s. seat acceleration, dynamic
    tyre-load ratio (rear), r.m.s. rear suspension travel, and the spectra."""
    v = speed_kmh / 3.6
    f = np.linspace(0.2, 80, 1600) if f is None else f
    Q = frf(sc, f, v)
    w = 2 * np.pi * f
    n_sp = f / v
    G = iso8608_psd(n_sp, Gd0) / v
    G[(n_sp < 0.011) | (n_sp > 5.0)] = 0.0
    G = G * envelope_filter_psd(n_sp)
    seat = seat_vector(sc, who)
    Ha = -(w ** 2) * (Q @ seat)
    Wk = wk_response(f)
    Ga = np.abs(Ha) ** 2 * G
    Gaw = np.abs(Wk) ** 2 * Ga
    df = np.gradient(f)
    aw = float(np.sqrt(np.sum(Gaw * df)))
    a_unw = float(np.sqrt(np.sum(Ga * df)))
    # rear tyre dynamic load = kt_r (z_ur - y_r)
    tau = (sc.a + sc.b) / v
    Ft = sc.kt_r * (Q[:, 3] - np.exp(-1j * w * tau))
    sF = float(np.sqrt(np.sum(np.abs(Ft) ** 2 * G * df)))
    static_r = (sc.m_total * sc.a / (sc.a + sc.b)) * prm.G
    # rear suspension travel = (z - bθ) - z_ur
    trav = Q[:, 0] - sc.b * Q[:, 1] - Q[:, 3]
    st = float(np.sqrt(np.sum(np.abs(trav) ** 2 * G * df)))
    return {"f": f, "G_road": G, "Ga": Ga, "Gaw": Gaw, "Ha": Ha, "aw": aw, "a_unw": a_unw,
            "DLC": sF / static_r, "travel_rms": st, "verdict": prm.comfort_verdict(aw)}


def state_space(sc: prm.Scooter):
    M, K, C, Bf, Br = half_scooter_matrices(sc)
    n = M.shape[0]
    Minv = np.linalg.inv(M)
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-Minv @ K, -Minv @ C]])
    B = np.vstack([np.zeros((n, 2)), Minv @ np.column_stack([Bf, Br])])
    return A, B, M, K, C


def simulate(sc: prm.Scooter, x_road, z_road, speed_kmh, fs=400.0, t_extra=2.0):
    """Time-domain simulation (exact ZOH discretisation). The rear wheel sees the same
    profile delayed by wheelbase/speed. Returns dict of time histories."""
    v = speed_kmh / 3.6
    L = sc.a + sc.b
    T = (x_road[-1] - x_road[0]) / v
    t = np.arange(0, T + t_extra, 1 / fs)
    z_road = envelope_profile(x_road, z_road)
    xf = x_road[0] + L + v * t  # front wheel starts one wheelbase in
    xr = xf - L
    yf = np.interp(xf, x_road, z_road, right=0.0)
    yr = np.interp(xr, x_road, z_road, right=0.0)
    A, B, M, K, C = state_space(sc)
    n2 = A.shape[0]
    big = np.zeros((n2 + 2, n2 + 2))
    big[:n2, :n2] = A * (1 / fs)
    big[:n2, n2:] = B * (1 / fs)
    E = expm(big)
    Ad, Bd = E[:n2, :n2], E[:n2, n2:]
    # start from static equilibrium with the initial road heights
    n = M.shape[0]
    X = np.zeros((len(t), n2))  # profiles start at zero height -> static equilibrium
    U = np.column_stack([yf, yr])
    for i in range(len(t) - 1):
        X[i + 1] = Ad @ X[i] + Bd @ U[i]
    q, qd = X[:, :n], X[:, n:]
    Minv = np.linalg.inv(M)
    _, _, _, Bf, Br = half_scooter_matrices(sc)
    qdd = (-(K @ q.T) - (C @ qd.T) + np.outer(Bf, yf) + np.outer(Br, yr)).T @ Minv.T
    a_seat = qdd @ seat_vector(sc, "rider")
    a_frame = qdd @ seat_vector(sc, "frame")
    a_pillion = qdd[:, 5] if q.shape[1] == 6 else None
    tyre_r = sc.kt_r * (q[:, 3] - yr)
    tyre_f = sc.kt_f * (q[:, 2] - yf)
    static_r = (sc.m_total * sc.a / L) * prm.G
    static_f = (sc.m_total * sc.b / L) * prm.G
    travel_r = q[:, 0] - sc.b * q[:, 1] - q[:, 3]
    travel_f = q[:, 0] + sc.a * q[:, 1] - q[:, 2]
    return {"t": t, "yf": yf, "yr": yr, "q": q, "a_seat": a_seat, "a_frame": a_frame, "a_pillion": a_pillion,
            "tyre_r": tyre_r, "tyre_f": tyre_f, "static_r": static_r, "static_f": static_f,
            "travel_r": travel_r, "travel_f": travel_f, "fs": fs}


def evaluate_event(sim):
    aw = apply_wk(sim["a_seat"], sim["fs"])
    m = iso2631_metrics(aw, sim["fs"])
    m["aw_t"] = aw
    m["liftoff_r"] = bool(np.any(sim["static_r"] - sim["tyre_r"] < 0))
    m["liftoff_f"] = bool(np.any(sim["static_f"] - sim["tyre_f"] < 0))
    m["travel_r_max"] = float(np.max(np.abs(sim["travel_r"])))
    m["travel_f_max"] = float(np.max(np.abs(sim["travel_f"])))
    return m


def modal_summary(sc: prm.Scooter):
    M, K, C, *_ = half_scooter_matrices(sc)
    n = M.shape[0]
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]])
    lam = np.linalg.eigvals(A)
    lam = lam[np.imag(lam) > 1e-6]
    wn = np.abs(lam)
    z = -np.real(lam) / wn
    order = np.argsort(wn)
    return wn[order] / (2 * np.pi), z[order]


def design_sweep(Gd0, speed_kmh, k_scales, c_scales, pillion=False):
    f = np.linspace(0.3, 60, 700)
    AW = np.zeros((len(c_scales), len(k_scales)))
    DLC = np.zeros_like(AW)
    TR = np.zeros_like(AW)
    for i, cs in enumerate(c_scales):
        for j, ks in enumerate(k_scales):
            sc = prm.build_scooter(pillion, k_scale_r=ks, k_scale_f=ks, c_scale=cs)
            r = psd_ride(sc, Gd0, speed_kmh, f=f)
            AW[i, j], DLC[i, j], TR[i, j] = r["aw"], r["DLC"], r["travel_rms"]
    return AW, DLC, TR
