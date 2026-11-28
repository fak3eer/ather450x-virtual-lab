import pandas as pd
import streamlit as st

from core import params as prm
from core.content import EQUATIONS
from ui.common import header, table

header("Sources & equations", "Resources", "Where every number comes from, and every equation used.", simulated=False)

tA, tE, tR, tL = st.tabs(["Assumptions", "Equations", "References", "Limitations"])

with tA:
    kind = st.segmented_control("Show", ["spec", "standard", "assumed"], selection_mode="multi",
                                default=["spec", "standard", "assumed"], label_visibility="collapsed") or []
    st.caption("**spec**: published by Ather · **standard**: ISO / IEC / IRC or a published survey · **assumed**: our engineering judgement, with the reason given")
    df = pd.DataFrame(prm.assumption_rows())
    st.dataframe(df[df["Type"].isin(kind)][["Parameter", "Value", "Unit", "Type", "Note / justification", "Source"]],
                 hide_index=True, width="stretch", height=520,
                 column_config={"Note / justification": st.column_config.TextColumn(width="large")})
    with st.expander("Derived quantities"):
        table([
            {"Quantity": "Rolling radius (100/80-12)", "Value": f"{prm.R_ROLL*1000:.1f} mm", "How": "0.97 × (152.4 + 80) mm"},
            {"Quantity": "Motor speed at 90 km/h", "Value": f"{prm.motor_rpm(90):,.0f} rpm",
             "How": "wheel rpm × 7.8. Owners report ≈ 7 400 rpm at an indicated 90 km/h; speedometers read high"},
            {"Quantity": "Sprung mass, rear spring", "Value": f"{prm.rear_corner_masses()[0]:.1f} kg", "How": "0.58 × (111.6 + 70) − 15"},
            {"Quantity": "Sprung mass, front spring", "Value": f"{prm.front_corner_masses()[0]:.1f} kg", "How": "0.42 × (111.6 + 70) − 10"},
        ])

with tE:
    for section, eqs in EQUATIONS.items():
        with st.expander(section):
            for latex, where in eqs:
                st.latex(latex)
                if where:
                    st.caption(where)

with tR:
    for k, v in prm.REFERENCES.items():
        st.markdown(f"- **[{k}]** {v}")

with tL:
    st.markdown("""
- **No physical measurements.** Results depend on the assumed stiffness, damping and masses. The sliders show how sensitive they are.
- **Linear suspension.** The progressive spring and bump-stops are linearised. Tyre lift-off is flagged but not modelled as loss of contact.
- **Single-track road.** Both wheels see the same profile, the rear one delayed by wheelbase ÷ speed. Roll is ignored.
- **Simple rider.** The rider is one mass on a seat-plus-body spring (4.5 Hz). A real seated body has several modes.
- **Motor details assumed.** Tone frequencies scale exactly with rpm, but the pole/slot and pulley counts behind the order labels, and the tone levels, are assumptions.
""")
