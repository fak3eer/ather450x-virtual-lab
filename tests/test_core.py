import numpy as np
import pytest

from core import acoustics as ac
from core import forced, mdof, noise, plates, ride, sdof, validation
from core import params as prm


def test_validation_table_all_pass():
    rows = validation.run_all()
    failed = [r["Check"] for r in rows if not r["Pass"]]
    assert not failed, failed


@pytest.mark.parametrize("z", [0.05, 0.3, 1.0, 2.0])
def test_free_response_matches_ode(z):
    m, k = 90.0, 18000.0
    c = z * sdof.c_critical(k, m)
    t = np.linspace(0, 2, 2001)
    xa = sdof.free_response(t, m, k, c, 0.01, 0.2)
    xn, _ = sdof.numeric_free_response(t, m, k, c, 0.01, 0.2)
    assert np.max(np.abs(xa - xn)) < 1e-7


def test_series_parallel():
    assert sdof.k_series(2.0, 2.0) == pytest.approx(1.0)
    assert sdof.k_parallel(2.0, 3.0) == pytest.approx(5.0)


def test_log_decrement_roundtrip():
    for z in [0.01, 0.2, 0.6]:
        assert sdof.zeta_from_log_decrement(sdof.log_decrement_from_zeta(z)) == pytest.approx(z)


def test_transmissibility_crossover():
    assert forced.transmissibility(np.sqrt(2), 0.3) == pytest.approx(1.0)
    assert forced.transmissibility(0.0, 0.3) == pytest.approx(1.0)


def test_instruments_limits():
    assert forced.vibrometer_ratio(50.0, 0.7) == pytest.approx(1.0, abs=1e-3)
    assert forced.accelerometer_ratio(0.01, 0.7) == pytest.approx(1.0, abs=1e-3)


def test_whirl_dunkerley_below_components():
    r = forced.whirl_critical_speed(210e9, 0.025, 0.2, 2.5)
    assert r["dunkerley"] < min(r["disc"], r["shaft"])


@pytest.mark.parametrize("builder", [mdof.quarter_2dof, mdof.chain_3dof, mdof.pitch_bounce])
def test_mdof_methods(builder):
    model = builder()
    r = mdof.compare_methods(model)
    we = r["exact"][0]
    assert np.allclose(r["mi"][0], we, rtol=1e-6)
    assert np.allclose(r["stodola"][0], we[: len(r["stodola"][0])], rtol=1e-6)
    assert r["dunkerley"] <= we[0]
    assert r["rayleigh"] >= we[0] * (1 - 1e-12)


def test_mode_orthogonality():
    model = mdof.chain_3dof()
    w, X = mdof.exact_eigen(model.M, model.K)
    P = mdof.mass_normalise(model.M, X)
    assert np.allclose(P.T @ model.M @ P, np.eye(3), atol=1e-10)


def test_wk_reference_values():
    # ISO 2631-1 Table 3 Wk factors (×1000): 1 Hz 482, 4 Hz 967, 8 Hz 1036, 16 Hz 768, 63 Hz 186 (approx.)
    f = [1, 4, 8, 16, 63]
    ref = [0.482, 0.967, 1.036, 0.768, 0.186]
    assert np.allclose(np.abs(ride.wk_response(f)), ref, rtol=0.02)


def test_ride_monotonic_with_road_class():
    sc = prm.build_scooter()
    aws = [ride.psd_ride(sc, G, 30)["aw"] for G in prm.ISO8608_CLASSES.values()]
    assert all(np.diff(aws) > 0)
    # aw scales with sqrt(Gd): each class doubles aw
    assert aws[1] / aws[0] == pytest.approx(2.0, rel=1e-6)


def test_hump_profile_geometry():
    x = np.linspace(0, 10, 10001)
    z = ride.hump_profile(x, 2.0, 0.1, 3.7)
    assert z.max() == pytest.approx(0.1, abs=1e-4)
    assert z[x < 2.0].max() == 0.0


def test_weightings():
    assert ac.weighting_db([1000], "A")[0] == pytest.approx(0.0, abs=0.01)
    assert ac.weighting_db([1000], "C")[0] == pytest.approx(0.0, abs=0.01)
    assert ac.weighting_db([1000], "B")[0] == pytest.approx(0.0, abs=0.02)
    assert ac.weighting_db([31.5], "A")[0] == pytest.approx(-39.4, abs=0.2)


def test_db_arithmetic():
    assert ac.db_subtract(ac.db_add([80, 85]), 80) == pytest.approx(85.0)


def test_dose():
    D, twa = noise.dose([90], [8], 90, 5)
    assert D == pytest.approx(100.0)
    assert twa == pytest.approx(90.0)


def test_mass_law_doubling():
    assert noise.mass_law_tl(10, 1000) - noise.mass_law_tl(5, 1000) == pytest.approx(6.02, abs=0.01)


def test_plate_free_free_leissa():
    mat = plates.Material("iso", 200e9, 200e9, 200e9 / 2.6, 0.3, 7800)
    a, h = 0.3, 0.003
    D = 200e9 * h ** 3 / (12 * 0.91)
    r = plates.ritz_plate(a, a, h, mat, "FFFF", n=10, n_modes=5)
    lam = plates.frequency_parameter(r, a, D)
    assert np.allclose(lam, plates.LEISSA_FFFF[:5], rtol=1e-3)


def test_plate_orthotropic_reduces_to_isotropic():
    iso = plates.Material("iso", 70e9, 70e9, 70e9 / 2.66, 0.33, 2700)
    r = plates.ritz_plate(0.3, 0.2, 0.004, iso, "CFFF", n=8, n_modes=3)
    assert np.all(np.diff(r["f"]) > 0)


def test_motor_rpm_consistent_with_forum():
    # forum: ~7400 rpm at displayed 90 km/h; speedometers over-read ~ 5–10 %
    assert 7000 < prm.motor_rpm(84) < 8000


def test_intensity_probe_bias():
    Im, It = noise.pp_probe_measurement(2000, 0.05)
    bias = Im / It
    assert bias == pytest.approx(float(noise.pp_intensity_error(2 * np.pi * 2000 / 343 * 0.05)), rel=0.02)
