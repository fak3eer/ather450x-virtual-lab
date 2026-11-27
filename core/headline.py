"""Headline numbers shown on the Home page and in the presentation."""
from __future__ import annotations

import numpy as np

from . import acoustics as ac
from . import noise, ride
from . import params as prm


def hump_event(speed_kmh=30.0, pillion=False, height=None, chord=None):
    sc = prm.build_scooter(pillion)
    x = np.arange(0, 25, 0.01)
    z = ride.hump_profile(x, 3.0, height or prm.v("hump_height"), chord or prm.v("hump_width"))
    sim = ride.simulate(sc, x, z, speed_kmh, t_extra=2.0)
    m = ride.evaluate_event(sim)
    m["verdict_mtvv"] = prm.comfort_verdict(m["MTVV"])
    return sim, m


def hump_speed_sweep(speeds=(10, 15, 20, 25, 30, 35, 40, 45, 50), pillion=False):
    out = []
    for v in speeds:
        _, m = hump_event(v, pillion)
        out.append({"Speed (km/h)": v, "MTVV (m/s²)": m["MTVV"], "VDV (m/s^1.75)": m["VDV"],
                    "Peak a_w (m/s²)": m["peak"], "Rear travel max (mm)": 1000 * m["travel_r_max"],
                    "Rear wheel lift-off": m["liftoff_r"], "Verdict (MTVV)": prm.comfort_verdict(m["MTVV"])})
    return out


def road_speed_table(pillion=False, speeds=(20, 30, 40, 50, 60)):
    sc = prm.build_scooter(pillion)
    rows = []
    for cls, G in prm.ISO8608_CLASSES.items():
        row = {"Road class": cls}
        for v in speeds:
            row[f"{v} km/h"] = ride.psd_ride(sc, G, v)["aw"]
        rows.append(row)
    return rows


def delivery_rider_day():
    """Default delivery-rider day used on Home (dosimeter page lets you edit it)."""
    segs = [
        ("Riding 25 km/h (traffic)", 3.0, 25),
        ("Riding 40 km/h (arterial)", 2.0, 40),
        ("Waiting at signals", 1.5, 0),
        ("Pick-up / drop-off", 2.5, -1),
    ]
    levels, hours = [], []
    for name, h, v in segs:
        if v > 0:
            L = ac.db_add([ac.wind_noise_level(v), prm.v("traffic_leq_day"), ac.whine_level(v)])
        elif v == 0:
            L = prm.v("traffic_leq_day") + 2.0  # idling at junction, horns
        else:
            L = 68.0  # kerbside / restaurant entrance
        levels.append(L)
        hours.append(h)
    out = {}
    for crit, (Lc, q) in noise.CRITERIA.items():
        out[crit] = noise.dose(levels, hours, Lc, q)
    return segs, levels, hours, out


def key_frequencies(speed_kmh=60.0):
    from . import sdof
    m_s, m_u = prm.rear_corner_masses()
    return {
        "Sprung bounce (rear corner)": sdof.f_n(sdof.k_series(prm.v("k_susp_r"), prm.v("k_tyre_r")), m_s),
        "Rider on seat": sdof.f_n(prm.v("k_seat"), prm.v("rider_mass")),
        "Wheel hop (rear)": sdof.f_n(prm.v("k_tyre_r") + prm.v("k_susp_r"), m_u),
        f"Wheel 1× at {speed_kmh:.0f} km/h": prm.wheel_rpm(speed_kmh) / 60,
        f"Motor 6p order at {speed_kmh:.0f} km/h": 30 * prm.motor_rpm(speed_kmh) / 60,
    }
