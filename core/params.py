"""Single source of truth for every number used in the app.

Each entry carries: value, SI unit, source key (see REFERENCES) and a note.
Category "spec"  = published by Ather Energy or a vehicle-spec site.
Category "derived" = computed here from published specs.
Category "assumed" = engineering assumption, justified in the note.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81  # m/s^2


@dataclass(frozen=True)
class P:
    value: float
    unit: str
    cat: str  # spec | derived | assumed | standard
    src: str  # key into REFERENCES
    note: str


# ---------------------------------------------------------------- published specs
SPEC = {
    "kerb_mass": P(111.6, "kg", "spec", "ATHER_SPEC",
                   "450X 3.7 kWh kerb mass (2.9 kWh variant: 108 kg)."),
    "wheelbase": P(1.296, "m", "spec", "ATHER_SPEC", "129.6 cm."),
    "seat_height": P(0.780, "m", "spec", "ATHER_SPEC", "78 cm."),
    "ground_clearance": P(0.170, "m", "spec", "ATHER_SPEC", "17 cm."),
    "peak_power": P(6400.0, "W", "spec", "ATHER_SPEC", "6.4 kW peak, PMSM."),
    "peak_torque": P(26.0, "N·m", "spec", "ATHER_SPEC", "Motor torque."),
    "top_speed": P(90.0, "km/h", "spec", "ATHER_SPEC", "Top speed."),
    "gear_ratio": P(7.8, "–", "spec", "ATHER_SPEC", "Belt drive, transmission ratio 7.8:1."),
    "battery_voltage": P(51.1, "V", "spec", "ATHER_SPEC", "Nominal pack voltage."),
    "front_tyre": P(0.0, "90/90-12", "spec", "ATHER_SPEC", "Front tyre 90/90-12 tubeless, rim 12 x 2.15 in."),
    "rear_tyre": P(0.0, "100/80-12", "spec", "ATHER_SPEC", "Rear tyre 100/80-12 tubeless, rim 12 x 2.5 in."),
    "front_susp": P(0.0, "–", "spec", "ATHER_SPEC", "Telescopic fork."),
    "rear_susp": P(0.0, "–", "spec", "ATHER_SPEC", "Symmetrically mounted progressive monoshock."),
    "tyre_pressure_f": P(30.0, "psi", "spec", "TEAMBHP", "Recommended front pressure (rider only)."),
    "tyre_pressure_r": P(32.0, "psi", "spec", "TEAMBHP", "Recommended rear pressure (rider only)."),
    "motor_rpm_forum": P(7400.0, "rpm", "spec", "ATHER_FORUM",
                         "Owner-reported motor rpm at dashboard 90 km/h (unofficial, cross-check only)."),
}

# ---------------------------------------------------------------- assumptions
ASSUMED = {
    "rider_mass": P(70.0, "kg", "assumed", "JUSTIFY",
                    "Adult rider incl. helmet & gear; ISO 2631 tests commonly use 70–75 kg."),
    "pillion_mass": P(60.0, "kg", "assumed", "JUSTIFY", "Typical adult pillion."),
    "rear_load_frac": P(0.58, "–", "assumed", "COSSALTER",
                        "Static rear-axle load share with rider; scooters are rear-biased (battery under floor, "
                        "mid motor). Cossalter gives 40/60 to 50/50 for two-wheelers."),
    "m_unsprung_f": P(10.0, "kg", "assumed", "JUSTIFY",
                      "12-in alloy wheel + tyre + 200 mm disc/caliper + fork lowers."),
    "m_unsprung_r": P(15.0, "kg", "assumed", "JUSTIFY",
                      "12-in wheel + tyre + 190 mm disc + driven pulley + swing-arm share."),
    "k_susp_f": P(10_000.0, "N/m", "assumed", "COSSALTER",
                  "Front wheel rate. Gives ~1.9 Hz sprung bounce, inside the 1.5–2.5 Hz band typical of scooters."),
    "k_susp_r": P(18_000.0, "N/m", "assumed", "COSSALTER",
                  "Rear wheel rate (progressive shock linearised about static sag ≈ 49 mm). ~2.2 Hz."),
    "c_susp_f": P(600.0, "N·s/m", "assumed", "COSSALTER", "Gives ζ ≈ 0.37 front."),
    "c_susp_r": P(800.0, "N·s/m", "assumed", "COSSALTER", "Gives ζ ≈ 0.31 rear (comfort-biased 0.2–0.4)."),
    "k_tyre_f": P(130_000.0, "N/m", "assumed", "COSSALTER",
                  "90/90-12 at 30 psi. Two-wheeler tyre radial stiffness 100–200 kN/m."),
    "k_tyre_r": P(160_000.0, "N/m", "assumed", "COSSALTER", "100/80-12 at 32 psi (wider, higher pressure)."),
    "k_seat": P(56_000.0, "N/m", "assumed", "GRIFFIN",
                "Seat cushion + seated-body: rider vertical resonance ≈ 4.5 Hz (Griffin: 4–6 Hz)."),
    "c_seat": P(1_400.0, "N·s/m", "assumed", "GRIFFIN", "ζ ≈ 0.35 for the seated body."),
    "pitch_gyration": P(0.45, "m", "assumed", "JUSTIFY",
                        "Radius of gyration of sprung mass about lateral axis (≈ 0.35 × wheelbase)."),
    "x_seat_rider": P(0.50, "m", "assumed", "JUSTIFY", "Rider H-point ahead of rear axle."),
    "x_seat_pillion": P(0.18, "m", "assumed", "JUSTIFY", "Pillion H-point ahead of rear axle."),
    "contact_length": P(0.10, "m", "assumed", "COSSALTER",
                        "Tyre contact-patch length of a 12-in scooter tyre; used as a moving-average "
                        "'envelopment' filter on the road profile (sinc² in the PSD)."),
    "rear_travel": P(0.090, "m", "assumed", "JUSTIFY",
                     "Usable rear wheel travel (not published); scooter monoshocks offer ≈ 80–100 mm."),
    "rolling_radius_factor": P(0.97, "–", "assumed", "COSSALTER",
                               "Effective rolling radius ≈ 0.97 × unloaded radius for bias-ply scooter tyre."),
    "motor_poles": P(10.0, "–", "assumed", "OLA_TEARDOWN",
                     "Ather does not publish pole/slot counts. 12-slot/10-pole is the layout found in a public "
                     "teardown of a comparable Indian e-scooter PMSM (Ola S1 Pro) — used as a stand-in."),
    "motor_slots": P(12.0, "–", "assumed", "OLA_TEARDOWN", "See motor_poles."),
    "belt_teeth_motor": P(18.0, "–", "assumed", "JUSTIFY",
                          "Drive-pulley teeth (not published); sets belt-mesh order = 18."),
    "shaft_d": P(0.025, "m", "assumed", "JUSTIFY", "Motor output shaft diameter (typical 6 kW PMSM)."),
    "shaft_L": P(0.20, "m", "assumed", "JUSTIFY", "Bearing span."),
    "rotor_mass": P(2.5, "kg", "assumed", "OLA_TEARDOWN",
                    "Rotor of Ø79 mm × 85 mm lamination stack ≈ 2.5 kg (Ola teardown dimensions)."),
    "rotor_ecc": P(20e-6, "m", "assumed", "ISO1940",
                   "Mass eccentricity of rotor; G2.5 balance grade at 8000 rpm gives e ≈ 3 µm, "
                   "we take 20 µm (worn/unbalanced) for the demo."),
    "wheel_unbalance": P(10e-3 * 0.15, "kg·m", "assumed", "JUSTIFY",
                         "10 g at 150 mm on rear wheel (missing balance weight)."),
    "whine_level_50": P(58.0, "dB(A)", "assumed", "JUSTIFY",
                        "Motor/belt tonal SPL at rider ear at 50 km/h (helmet off). No public data; "
                        "chosen ≈ 15–20 dB below wind noise, consistent with 'quiet' EV perception."),
}

STANDARD = {
    "iso8608_n0": P(0.1, "cycles/m", "standard", "ISO8608", "Reference spatial frequency."),
    "iso8608_w": P(2.0, "–", "standard", "ISO8608", "Waviness exponent."),
    "hump_height": P(0.10, "m", "standard", "IRC99", "IRC:99-2018 speed hump height for 25 km/h."),
    "hump_width": P(3.7, "m", "standard", "IRC99", "IRC:99-2018 hump chord (circular profile)."),
    "wind_noise_60": P(90.0, "dB(A)", "standard", "WIND", "Wind noise at ear ≈ 90 dB(A) at 60 km/h."),
    "wind_noise_slope": P(47.0, "dB/decade", "standard", "WIND",
                          "Linear in log(speed): 90 dB(A) @ 60 km/h → 110 dB(A) @ 160 km/h."),
    "traffic_leq_day": P(74.0, "dB(A)", "standard", "BLR_NOISE",
                         "Bengaluru junction daytime Leq 71.7–76.6 dB(A); midpoint used."),
    "rvce_station_night": P(82.0, "dB(A)", "standard", "HINDU_RVCE",
                            "KSPCB RVCE (Mysuru Rd) monitoring station night-time reading."),
}

# ISO 8608 classes, Gd(n0) geometric mean, m^3, n0 = 0.1 cycles/m
ISO8608_CLASSES = {
    "A (very good)": 16e-6,
    "B (good)": 64e-6,
    "C (average)": 256e-6,
    "D (poor)": 1024e-6,
    "E (very poor)": 4096e-6,
}

# ISO 2631-1:1997 Annex C comfort reactions (overlapping bands)
ISO2631_COMFORT = [
    (0.315, "Not uncomfortable"),
    (0.63, "A little uncomfortable"),
    (1.0, "Fairly uncomfortable"),
    (1.6, "Uncomfortable"),
    (2.5, "Very uncomfortable"),
    (np.inf, "Extremely uncomfortable"),
]


def comfort_verdict(aw: float) -> str:
    for lim, txt in ISO2631_COMFORT:
        if aw < lim:
            return txt
    return ISO2631_COMFORT[-1][1]


def v(key: str) -> float:
    for d in (SPEC, ASSUMED, STANDARD):
        if key in d:
            return d[key].value
    raise KeyError(key)


# ---------------------------------------------------------------- derived quantities
def tyre_outer_radius(width_mm: float, aspect: float, rim_in: float) -> float:
    return (rim_in * 25.4 / 2 + width_mm * aspect / 100) / 1000.0


R_REAR_FREE = tyre_outer_radius(100, 80, 12)  # 0.2324 m
R_FRONT_FREE = tyre_outer_radius(90, 90, 12)  # 0.2334 m
R_ROLL = R_REAR_FREE * v("rolling_radius_factor")


def wheel_rpm(speed_kmh: float) -> float:
    return speed_kmh / 3.6 / R_ROLL * 60 / (2 * np.pi)


def motor_rpm(speed_kmh: float) -> float:
    return wheel_rpm(speed_kmh) * v("gear_ratio")


@dataclass
class Scooter:
    """Lumped parameters for the half-scooter + rider model."""
    m_total: float  # kerb + rider (+ pillion)
    m_s: float  # sprung body (excludes rider/pillion bodies, unsprung)
    I_y: float
    a: float  # CG to front axle
    b: float  # CG to rear axle
    m_uf: float
    m_ur: float
    k_f: float
    k_r: float
    c_f: float
    c_r: float
    kt_f: float
    kt_r: float
    m_rider: float
    k_seat: float
    c_seat: float
    x_rider: float  # rider seat point, +ve forward of CG
    m_pillion: float
    x_pillion: float


def build_scooter(pillion: bool = False, k_scale_r: float = 1.0, c_scale: float = 1.0,
                  k_scale_f: float = 1.0) -> Scooter:
    L = v("wheelbase")
    m_rider = v("rider_mass")
    m_p = v("pillion_mass") if pillion else 0.0
    m_total = v("kerb_mass") + m_rider + m_p
    # CG location of the whole vehicle from rear axle: rider-only share given,
    # pillion sits near rear axle and shifts the CG back.
    frac_r = v("rear_load_frac")
    x_cg_rider_only = (1 - frac_r) * L  # from rear axle
    m_ro = v("kerb_mass") + m_rider
    x_cg = (m_ro * x_cg_rider_only + m_p * v("x_seat_pillion")) / m_total
    m_s = v("kerb_mass") - v("m_unsprung_f") - v("m_unsprung_r")
    b = x_cg  # CG to rear axle
    a = L - b
    I_y = m_s * v("pitch_gyration") ** 2
    return Scooter(
        m_total=m_total, m_s=m_s, I_y=I_y, a=a, b=b,
        m_uf=v("m_unsprung_f"), m_ur=v("m_unsprung_r"),
        k_f=v("k_susp_f") * k_scale_f, k_r=v("k_susp_r") * k_scale_r,
        c_f=v("c_susp_f") * c_scale, c_r=v("c_susp_r") * c_scale,
        kt_f=v("k_tyre_f"), kt_r=v("k_tyre_r"),
        m_rider=m_rider, k_seat=v("k_seat"), c_seat=v("c_seat"),
        x_rider=v("x_seat_rider") - b,
        m_pillion=m_p, x_pillion=v("x_seat_pillion") - b,
    )


def rear_corner_masses(pillion: bool = False) -> tuple[float, float]:
    """Sprung mass carried by the rear spring (body + people share) and rear unsprung mass."""
    m_total = v("kerb_mass") + v("rider_mass") + (v("pillion_mass") if pillion else 0)
    frac = v("rear_load_frac") + (0.12 if pillion else 0.0)
    m_rear_axle = m_total * min(frac, 0.8)
    return m_rear_axle - v("m_unsprung_r"), v("m_unsprung_r")


def front_corner_masses(pillion: bool = False) -> tuple[float, float]:
    m_total = v("kerb_mass") + v("rider_mass") + (v("pillion_mass") if pillion else 0)
    m_ax, m_ur = rear_corner_masses(pillion)
    return m_total - (m_ax + m_ur) - v("m_unsprung_f"), v("m_unsprung_f")


REFERENCES = {
    "ATHER_SPEC": "Ather Energy, 'Ather 450 Spec Sheet', Oct 2024. media.atherenergy.com/Ather-450-Spec-Sheet-Oct-2024.pdf",
    "ATHER_BROCHURE": "Ather Energy, '450X/450S Brochure', Jan 2024. media.atherenergy.com/450XS_Brochure_Jan_24.pdf",
    "TEAMBHP": "Team-BHP, 'Ather 450X specifications' (tyre pressures). team-bhp.com/new-bikes/ather/450x/specifications/",
    "ATHER_FORUM": "Ather Community Forum, '450X: Product/Technical discussions' (motor rpm report). forum.atherenergy.com/t/450x-product-technical-discussions/5401",
    "OLA_TEARDOWN": "Public teardown of Ola S1 Pro PMSM (12-slot stator, 10-pole skewed IPM rotor, Ø79 × 85.5 mm), r/Motors, 2024.",
    "RAO": "S. S. Rao, Mechanical Vibrations, 6th ed., Pearson, 2017.",
    "THOMSON": "W. T. Thomson & M. D. Dahleh, Theory of Vibration with Applications, 5th ed., Pearson, 1998.",
    "GROVER": "G. K. Grover, Mechanical Vibrations, 8th ed., Nem Chand & Bros, 2009.",
    "KINSLER": "L. E. Kinsler, A. R. Frey, A. B. Coppens, J. V. Sanders, Fundamentals of Acoustics, 4th ed., Wiley, 2000.",
    "COSSALTER": "V. Cossalter, Motorcycle Dynamics, 2nd ed., Lulu, 2006 (suspension & tyre parameter ranges).",
    "GRIFFIN": "M. J. Griffin, Handbook of Human Vibration, Academic Press, 1990 (seated-body resonance 4–6 Hz).",
    "LEISSA": "A. W. Leissa, Vibration of Plates, NASA SP-160, 1969; Leissa & Narita values (ν = 0.3) as tabulated in arXiv:2102.05088.",
    "ISO2631": "ISO 2631-1:1997 Mechanical vibration and shock — Evaluation of human exposure to whole-body vibration — Part 1.",
    "ISO8608": "ISO 8608:2016 Mechanical vibration — Road surface profiles — Reporting of measured data.",
    "ISO3744": "ISO 3744:2010 Acoustics — Determination of sound power levels using sound pressure — Engineering method.",
    "IEC61672": "IEC 61672-1:2013 Electroacoustics — Sound level meters — Part 1: Specifications (A, C weighting; Fast/Slow).",
    "IEC60942": "IEC 60942:2017 Electroacoustics — Sound calibrators (94 / 114 dB at 1 kHz).",
    "ISO1940": "ISO 21940-11:2016 (formerly ISO 1940-1) Rotor balancing — balance quality grades.",
    "IRC99": "IRC:99-2018 Guidelines for Traffic Calming Measures in Urban and Rural Areas, Indian Roads Congress.",
    "WIND": "Review of motorcycle helmet wind noise: ≈ 90 dB(A) at 60 km/h rising linearly with log(speed) to 110 dB(A) at 160 km/h. PMC539364.",
    "BLR_NOISE": "Naik, Raghavendra & Akhil Kumar, 'Status of Noise Levels at Selected Traffic Junctions of Bengaluru City', IJFMR 2026; daytime Leq 71.7–76.6 dB(A).",
    "HINDU_RVCE": "The Hindu, 'Bengaluru's traffic takes a deafening turn for the worst' — KSPCB RVCE station 82 dB(A) Leq (night).",
    "KFR": "Karnataka Factories Rules, Schedule on high-noise operations: 90 dB(A) for 8 h, 92/6 h, 95/4 h, 97/3 h, 100/2 h, … max 115 dB(A).",
    "NIOSH": "NIOSH Criteria for a Recommended Standard: Occupational Noise Exposure, 1998 (85 dB(A), 3 dB exchange).",
    "BIES": "D. A. Bies, C. H. Hansen, C. Q. Howard, Engineering Noise Control, 5th ed., CRC Press, 2017 (mass law, absorption coefficients, barriers).",
    "CPCB": "Noise Pollution (Regulation and Control) Rules, 2000, MoEF India — ambient limits (commercial 65/55, silence 50/40 dB(A) day/night).",
    "JUSTIFY": "Engineering judgement by the team — justification given in the note; sensitivity can be explored with the sliders.",
}

TEAM = [
    ("Raghav Mahawar", "1RV23ME086", "Idea, problem statement & motivation (Ather 450X owner)"),
    ("Panyam Chetan Sai Anirv", "1RV23ME079", "Theory, equations & validation"),
    ("Omkar Das", "1RV23ME077", "Virtual lab & live demo"),
]


def assumption_rows():
    rows = []
    for d in (SPEC, ASSUMED, STANDARD):
        for k, p in d.items():
            textual = p.value == 0.0
            rows.append({"Parameter": k, "Value": p.unit if textual else f"{p.value:g}",
                         "Unit": "" if textual else p.unit, "Type": p.cat,
                         "Source": p.src, "Note / justification": p.note})
    return rows
