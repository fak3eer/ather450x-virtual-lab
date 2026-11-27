"""Unit III — multi-degree-of-freedom systems.

Models
------
* 2-DOF quarter-scooter (rear corner): sprung + unsprung.
* 3-DOF chain: rider – sprung – unsprung (rear corner), grounded through the tyre.
* 2-DOF pitch–bounce of the sprung body on its (series) suspension+tyre springs.

Methods (all on the same matrices so they can be compared side-by-side)
------------------------------------------------------------------------
exact eigen (scipy.linalg.eigh), matrix iteration with sweeping, Stodola's
iterative inertia-load method, Dunkerley's lower bound, Rayleigh quotient.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh

from . import params as prm


# ------------------------------------------------------------------ model builders
def chain_matrices(masses, springs):
    """Grounded chain: spring springs[0] between ground and mass 0 (bottom), springs[i]
    between mass i-1 and mass i. Masses listed bottom-up."""
    n = len(masses)
    M = np.diag(masses).astype(float)
    K = np.zeros((n, n))
    for i, k in enumerate(springs):
        if i == 0:
            K[0, 0] += k
        else:
            K[i - 1, i - 1] += k
            K[i, i] += k
            K[i - 1, i] -= k
            K[i, i - 1] -= k
    return M, K


def chain_flexibility(springs):
    """Influence coefficients from their definition: a_ij = sum of 1/k of the springs
    shared by the load paths of i and j to ground (chain topology)."""
    n = len(springs)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j] = sum(1.0 / springs[s] for s in range(min(i, j) + 1))
    return A


@dataclass
class Model:
    name: str
    dof: list
    M: np.ndarray
    K: np.ndarray
    C: np.ndarray | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)


def quarter_2dof(pillion=False, k_scale=1.0) -> Model:
    ms, mu = prm.rear_corner_masses(pillion)
    ks = prm.v("k_susp_r") * k_scale
    kt = prm.v("k_tyre_r")
    M, K = chain_matrices([mu, ms], [kt, ks])
    return Model("2-DOF quarter-scooter (rear)", ["unsprung z_u", "sprung z_s"], M, K,
                 note=f"m_u = {mu:.1f} kg, m_s = {ms:.1f} kg, k_s = {ks/1e3:.1f} kN/m, k_t = {kt/1e3:.0f} kN/m")


def chain_3dof(pillion=False, k_scale=1.0) -> Model:
    ms, mu = prm.rear_corner_masses(pillion)
    mr = prm.v("rider_mass") * 0.75  # share of rider mass reacted at the rear corner
    ms_body = ms - mr
    ks = prm.v("k_susp_r") * k_scale
    kt = prm.v("k_tyre_r")
    kseat = prm.v("k_seat") * 0.75
    M, K = chain_matrices([mu, ms_body, mr], [kt, ks, kseat])
    return Model("3-DOF rider–sprung–unsprung (rear corner)", ["unsprung z_u", "sprung z_s", "rider z_r"], M, K,
                 note=f"m_u = {mu:.1f}, m_s = {ms_body:.1f}, m_r = {mr:.1f} kg; k_t = {kt/1e3:.0f}, "
                      f"k_s = {ks/1e3:.1f}, k_seat = {kseat/1e3:.1f} kN/m",
                 extra={"springs": [kt, ks, kseat]})


def pitch_bounce(pillion=False) -> Model:
    sc = prm.build_scooter(pillion)
    m_body = sc.m_s + sc.m_rider + sc.m_pillion
    # rider/pillion rigidly attached for this 2-DOF model -> add their pitch inertia
    I = sc.I_y + sc.m_rider * sc.x_rider ** 2 + sc.m_pillion * sc.x_pillion ** 2
    kf = 1 / (1 / sc.k_f + 1 / sc.kt_f)
    kr = 1 / (1 / sc.k_r + 1 / sc.kt_r)
    a, b = sc.a, sc.b
    M = np.diag([m_body, I])
    K = np.array([[kf + kr, kf * a - kr * b], [kf * a - kr * b, kf * a * a + kr * b * b]])
    return Model("2-DOF pitch–bounce (sprung body)", ["bounce z (m)", "pitch θ (rad)"], M, K,
                 note=f"m = {m_body:.1f} kg, I_y = {I:.1f} kg·m², a = {a:.3f} m, b = {b:.3f} m, "
                      f"k_f,eq = {kf/1e3:.2f}, k_r,eq = {kr/1e3:.2f} kN/m",
                 extra={"a": a, "b": b})


# ------------------------------------------------------------------ solvers
def influence_coefficients(K):
    return np.linalg.inv(K)


def exact_eigen(M, K):
    w2, X = eigh(K, M)
    w = np.sqrt(np.clip(w2, 0, None))
    # normalise so the largest |component| is +1 (classical textbook normalisation)
    for j in range(X.shape[1]):
        X[:, j] /= X[np.argmax(np.abs(X[:, j])), j]
    return w, X


def mass_normalise(M, X):
    Y = X.copy()
    for j in range(X.shape[1]):
        Y[:, j] /= np.sqrt(X[:, j] @ M @ X[:, j])
    return Y


def _normalise(x):
    return x / x[np.argmax(np.abs(x))]


def matrix_iteration(A, M, n_modes=None, tol=1e-10, max_iter=500, x0=None):
    """Matrix iteration on the dynamical matrix D = A M (A = flexibility). Higher modes by
    the sweeping matrix S_k = I - sum x_j x_j^T M / (x_j^T M x_j)."""
    n = M.shape[0]
    n_modes = n_modes or n
    D0 = A @ M
    omegas, modes, histories = [], [], []
    S = np.eye(n)
    for _ in range(n_modes):
        D = D0 @ S
        x = np.ones(n) if x0 is None else np.asarray(x0, float).copy()
        x = x + 0.1 * np.arange(1, n + 1)  # avoid starting orthogonal to the mode
        lam_old = 0.0
        hist = []
        for it in range(max_iter):
            y = D @ x
            idx = np.argmax(np.abs(y))
            lam = y[idx] / x[idx] if x[idx] != 0 else np.linalg.norm(y)
            x = _normalise(y)
            hist.append(np.sqrt(1 / lam) if lam > 0 else np.nan)
            if it > 0 and abs(lam - lam_old) <= tol * abs(lam):
                break
            lam_old = lam
        omegas.append(np.sqrt(1 / lam))
        modes.append(x)
        histories.append(hist)
        Mx = M @ x
        S = S - np.outer(x, Mx) / (x @ Mx)
    return np.array(omegas), np.array(modes).T, histories


def stodola(A, M, n_modes=2, tol=1e-10, max_iter=500):
    """Stodola's method in tabular form: assume a deflection x, compute inertia loads
    m_i x_i (per unit ω²), deflections y = A·F, estimate ω² station-by-station as x_i / y_i,
    re-normalise and repeat. Higher modes use orthogonality (sweeping) on the assumed shape.

    Returns omegas, modes and a list of iteration tables (for display)."""
    n = M.shape[0]
    m = np.diag(M)
    omegas, modes, tables = [], [], []
    found = []
    for r in range(n_modes):
        # starting shape: alternate signs for higher modes
        x = np.array([(-1) ** (i * r) * (i + 1) for i in range(n)], float)
        table = []
        w2 = np.nan
        for it in range(max_iter):
            for xf in found:  # purge lower modes (Gram–Schmidt in M-metric)
                x = x - (xf @ M @ x) / (xf @ M @ xf) * xf
            F = m * x
            y = A @ F
            ratios = x / y
            w2_new = (x @ M @ x) / (x @ M @ y)  # mass-weighted mean of station ratios
            table.append({"iter": it + 1, "x (assumed)": np.round(x, 5).tolist(),
                          "y = A·(m x)": np.round(y / np.max(np.abs(y)), 5).tolist(),
                          "ω² estimates x_i/y_i": np.round(ratios, 3).tolist(),
                          "ω (rad/s)": float(np.sqrt(w2_new))})
            x = _normalise(y)
            if it > 0 and abs(w2_new - w2) <= tol * w2_new:
                w2 = w2_new
                break
            w2 = w2_new
        found.append(x.copy())
        omegas.append(np.sqrt(w2))
        modes.append(x)
        tables.append(table)
    return np.array(omegas), np.array(modes).T, tables


def dunkerley(A, M):
    """Dunkerley: 1/ω1² ≈ Σ a_ii m_i  (always a lower bound on ω1)."""
    return 1.0 / np.sqrt(np.sum(np.diag(A) * np.diag(M)))


def rayleigh_quotient(M, K, x):
    return float(np.sqrt((x @ K @ x) / (x @ M @ x)))


def static_deflection_shape(A, M):
    return _normalise(A @ (np.diag(M) * 9.81))


def compare_methods(model: Model):
    A = influence_coefficients(model.K)
    w_ex, X_ex = exact_eigen(model.M, model.K)
    w_mi, X_mi, h_mi = matrix_iteration(A, model.M)
    w_st, X_st, t_st = stodola(A, model.M, n_modes=min(2, len(w_ex)))
    w_du = dunkerley(A, model.M)
    w_ra = rayleigh_quotient(model.M, model.K, static_deflection_shape(A, model.M))
    rows = []
    for i, we in enumerate(w_ex):
        row = {"Mode": i + 1, "Exact eigen (Hz)": we / 2 / np.pi,
               "Matrix iteration (Hz)": w_mi[i] / 2 / np.pi,
               "MI error %": 100 * (w_mi[i] - we) / we}
        if i < len(w_st):
            row["Stodola (Hz)"] = w_st[i] / 2 / np.pi
            row["Stodola error %"] = 100 * (w_st[i] - we) / we
        else:
            row["Stodola (Hz)"] = np.nan
            row["Stodola error %"] = np.nan
        if i == 0:
            row["Dunkerley (Hz)"] = w_du / 2 / np.pi
            row["Dunkerley error %"] = 100 * (w_du - we) / we
            row["Rayleigh (Hz)"] = w_ra / 2 / np.pi
            row["Rayleigh error %"] = 100 * (w_ra - we) / we
        else:
            row["Dunkerley (Hz)"] = np.nan
            row["Dunkerley error %"] = np.nan
            row["Rayleigh (Hz)"] = np.nan
            row["Rayleigh error %"] = np.nan
        rows.append(row)
    return {"A": A, "exact": (w_ex, X_ex), "mi": (w_mi, X_mi, h_mi), "stodola": (w_st, X_st, t_st),
            "dunkerley": w_du, "rayleigh": w_ra, "rows": rows}


def modal_response_free(M, K, x0, t):
    """Free undamped response by modal superposition (for animation)."""
    w, X = exact_eigen(M, K)
    Phi = mass_normalise(M, X)
    q0 = Phi.T @ M @ x0
    q = q0[:, None] * np.cos(w[:, None] * t[None, :])
    return Phi @ q
