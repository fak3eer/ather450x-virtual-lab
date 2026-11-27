"""Part B Labs 1–4 — rectangular Kirchhoff plates by the Rayleigh–Ritz method.

Trial functions: Legendre polynomials P_i(ξ) on ξ ∈ [-1, 1] (free edges); the clamped edge
at x = 0 (ξ = -1) is enforced by multiplying with (1 + ξ)². Handles specially orthotropic
laminates (D11, D22, D12, D66) — isotropic is the special case. Reference: Leissa (1969).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import legendre as L
from numpy.polynomial import Polynomial
from scipy.linalg import eigh


@dataclass
class Material:
    name: str
    E1: float
    E2: float
    G12: float
    nu12: float
    rho: float

    @property
    def nu21(self):
        return self.nu12 * self.E2 / self.E1


MATERIALS = {
    "Mild steel (IS 2062)": Material("Mild steel", 210e9, 210e9, 210e9 / (2 * 1.3), 0.30, 7850.0),
    "Aluminium 6061-T6": Material("Al 6061", 69e9, 69e9, 69e9 / (2 * 1.33), 0.33, 2700.0),
    "GFRP woven E-glass/epoxy": Material("GFRP woven", 22e9, 22e9, 3.8e9, 0.13, 1900.0),
    "CFRP unidirectional (0°)": Material("CFRP UD", 135e9, 10e9, 5.0e9, 0.30, 1600.0),
}


def bending_stiffness(mat: Material, h: float):
    den = 1 - mat.nu12 * mat.nu21
    D11 = mat.E1 * h ** 3 / (12 * den)
    D22 = mat.E2 * h ** 3 / (12 * den)
    D12 = mat.nu12 * mat.E2 * h ** 3 / (12 * den)
    D66 = mat.G12 * h ** 3 / 12
    return D11, D22, D12, D66


def _basis(n, clamped_left: bool):
    polys = []
    for i in range(n):
        c = np.zeros(i + 1)
        c[-1] = 1
        p = Polynomial(L.leg2poly(c))
        if clamped_left:
            p = p * Polynomial([1, 2, 1])  # (1+ξ)^2
        polys.append(p)
    return polys


def _1d_matrices(polys, ng=60):
    xg, wg = L.leggauss(ng)
    n = len(polys)
    V = np.array([[p(x) for x in xg] for p in polys])
    d1 = [p.deriv(1) for p in polys]
    d2 = [p.deriv(2) for p in polys]
    V1 = np.array([[p(x) for x in xg] for p in d1])
    V2 = np.array([[p(x) for x in xg] for p in d2])
    E00 = (V * wg) @ V.T
    E11 = (V1 * wg) @ V1.T
    E22 = (V2 * wg) @ V2.T
    E20 = (V2 * wg) @ V.T
    return {"E00": E00, "E11": E11, "E22": E22, "E20": E20, "n": n}


def ritz_plate(a, b, h, mat: Material, bc="CFFF", n=10, n_modes=8):
    """Natural frequencies (Hz) and mode-shape coefficients.

    bc: 'CFFF' (clamped along x = 0, cantilever) or 'FFFF' (free-free)."""
    clamp = bc == "CFFF"
    px = _basis(n, clamp)
    py = _basis(n, False)
    X = _1d_matrices(px)
    Y = _1d_matrices(py)
    D11, D22, D12, D66 = bending_stiffness(mat, h)
    sx, sy = 2 / a, 2 / b
    jac = (a / 2) * (b / 2)
    K = (D11 * sx ** 4 * np.kron(X["E22"], Y["E00"])
         + D22 * sy ** 4 * np.kron(X["E00"], Y["E22"])
         + D12 * sx ** 2 * sy ** 2 * (np.kron(X["E20"], Y["E20"].T) + np.kron(X["E20"].T, Y["E20"]))
         + 4 * D66 * sx ** 2 * sy ** 2 * np.kron(X["E11"], Y["E11"])) * jac
    M = mat.rho * h * np.kron(X["E00"], Y["E00"]) * jac
    K = 0.5 * (K + K.T)
    w2, V = eigh(K, M)
    w2 = np.clip(w2, 0, None)
    n_rigid = 0 if clamp else 3
    w = np.sqrt(w2[n_rigid:n_rigid + n_modes])
    V = V[:, n_rigid:n_rigid + n_modes]
    return {"f": w / (2 * np.pi), "omega": w, "coef": V, "px": px, "py": py, "a": a, "b": b, "n": n,
            "D": (D11, D22, D12, D66), "rho_h": mat.rho * h, "bc": bc}


def mode_shape(res, j, nx=31, ny=31, mass_normalise=False):
    xi = np.linspace(-1, 1, nx)
    eta = np.linspace(-1, 1, ny)
    Px = np.array([p(xi) for p in res["px"]])  # (n, nx)
    Py = np.array([p(eta) for p in res["py"]])
    C = res["coef"][:, j].reshape(res["n"], res["n"])
    W = Px.T @ C @ Py  # (nx, ny)
    if not mass_normalise:
        W = W / np.max(np.abs(W))
    x = (xi + 1) / 2 * res["a"]
    y = (eta + 1) / 2 * res["b"]
    return x, y, W.T  # W[y, x]


def mode_at_point(res, j, x, y):
    """Mass-normalised mode shape value at physical point (x, y)."""
    xi = 2 * x / res["a"] - 1
    eta = 2 * y / res["b"] - 1
    Px = np.array([p(xi) for p in res["px"]])
    Py = np.array([p(eta) for p in res["py"]])
    C = res["coef"][:, j].reshape(res["n"], res["n"])
    return float(Px @ C @ Py)


def frequency_parameter(res, a, isotropic_D):
    """λ = ω a² sqrt(ρh/D) (Leissa)."""
    return res["omega"] * a ** 2 * np.sqrt(res["rho_h"] / isotropic_D)


# Leissa reference values for the square plate, ν = 0.3 (λ = ω a² √(ρh/D))
LEISSA_CFFF = [3.492, 8.525, 21.429, 27.331, 31.111, 54.443]
LEISSA_FFFF = [13.468, 19.596, 24.271, 34.801, 34.801, 61.111]


def classify_nodes(W, tol=0.05):
    """Rough nodal-line description for the observation table."""
    ny, nx = W.shape
    sign_changes_x = int(np.sum(np.diff(np.sign(W[ny // 2 + ny // 7, :])) != 0))
    sign_changes_y = int(np.sum(np.diff(np.sign(W[:, nx - 2])) != 0))
    return sign_changes_x, sign_changes_y


def plate_frf(res, f, x_in, y_in, x_out, y_out, zeta=0.01, n_use=None):
    """Receptance FRF (m/N) by modal superposition with mass-normalised modes."""
    w = 2 * np.pi * np.asarray(f, float)
    n_use = n_use or len(res["omega"])
    H = np.zeros_like(w, dtype=complex)
    for r in range(n_use):
        wr = res["omega"][r]
        phi_in = mode_at_point(res, r, x_in, y_in)
        phi_out = mode_at_point(res, r, x_out, y_out)
        z = zeta[r] if np.ndim(zeta) else zeta
        H += phi_in * phi_out / (wr ** 2 - w ** 2 + 2j * z * wr * w)
    return H


def half_power_damping(f, mag, f_peak_guess, search=0.15):
    """Peak picking + half-power bandwidth: ζ ≈ (f2 - f1) / (2 f_n)."""
    sel = (f > f_peak_guess * (1 - search)) & (f < f_peak_guess * (1 + search))
    fi, mi = f[sel], mag[sel]
    if len(fi) < 5:
        return np.nan, np.nan, (np.nan, np.nan)
    k = np.argmax(mi)
    fn, peak = fi[k], mi[k]
    hp = peak / np.sqrt(2)
    left = np.where(mi[:k] < hp)[0]
    right = np.where(mi[k:] < hp)[0]
    if len(left) == 0 or len(right) == 0:
        return fn, np.nan, (np.nan, np.nan)
    i1 = left[-1]
    f1 = np.interp(hp, [mi[i1], mi[i1 + 1]], [fi[i1], fi[i1 + 1]])
    i2 = k + right[0]
    f2 = np.interp(hp, [mi[i2], mi[i2 - 1]], [fi[i2], fi[i2 - 1]])
    return fn, (f2 - f1) / (2 * fn), (f1, f2)
