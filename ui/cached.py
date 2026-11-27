"""st.cache_data wrappers around expensive core calls (keeps pages fast)."""
from __future__ import annotations

import numpy as np
import streamlit as st

from core import headline, mdof, plates, ride, validation
from core import params as prm


@st.cache_data(show_spinner=False)
def hump_event(speed, pillion=False, height=None, chord=None):
    sim, m = headline.hump_event(speed, pillion, height, chord)
    return sim, m


@st.cache_data(show_spinner=False)
def hump_sweep(pillion=False):
    return headline.hump_speed_sweep(pillion=pillion)


@st.cache_data(show_spinner=False)
def road_speed_table(pillion=False):
    return headline.road_speed_table(pillion)


@st.cache_data(show_spinner=False)
def psd_ride(cls, speed, pillion=False, k_scale=1.0, c_scale=1.0, who="rider"):
    sc = prm.build_scooter(pillion, k_scale_r=k_scale, k_scale_f=k_scale, c_scale=c_scale)
    return ride.psd_ride(sc, prm.ISO8608_CLASSES[cls], speed, who=who)


@st.cache_data(show_spinner=False)
def road_sim(kind, cls, speed, pillion=False, length=300.0, seed=7, hump_h=0.10, hump_w=3.7, pot_d=0.05):
    sc = prm.build_scooter(pillion)
    if kind == "ISO 8608 random road":
        x, z = ride.iso8608_profile(length, 0.01, prm.ISO8608_CLASSES[cls], seed=seed)
    elif kind == "Speed hump":
        x = np.arange(0, 25, 0.01)
        z = ride.hump_profile(x, 3.0, hump_h, hump_w)
    else:
        x = np.arange(0, 20, 0.01)
        z = ride.pothole_profile(x, 3.0, pot_d, 0.6)
    sim = ride.simulate(sc, x, z, speed)
    met = ride.evaluate_event(sim)
    if sim["a_pillion"] is not None:
        awp = ride.apply_wk(sim["a_pillion"], sim["fs"])
        met["pillion"] = ride.iso2631_metrics(awp, sim["fs"])
    return x, z, sim, met


@st.cache_data(show_spinner=False)
def design_sweep(cls, speed, pillion=False, n=13):
    ks = np.linspace(0.5, 2.0, n)
    cs = np.linspace(0.3, 2.5, n)
    AW, DLC, TR = ride.design_sweep(prm.ISO8608_CLASSES[cls], speed, ks, cs, pillion)
    return ks, cs, AW, DLC, TR


@st.cache_data(show_spinner=False)
def mdof_compare(name, pillion=False):
    model = {"quarter": mdof.quarter_2dof, "chain3": mdof.chain_3dof, "pitch": mdof.pitch_bounce}[name](pillion)
    return model, mdof.compare_methods(model)


@st.cache_data(show_spinner=False)
def plate(a, b, h, mat_name, bc, n=10, n_modes=8):
    return plates.ritz_plate(a, b, h, plates.MATERIALS[mat_name], bc, n=n, n_modes=n_modes)


@st.cache_data(show_spinner=False)
def validation_rows():
    return validation.run_all()
