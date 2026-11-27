import pandas as pd
import streamlit as st

from core import params as prm
from ui.common import header

header("Assumptions & references", "SUPPORTING",
       "Every number in the app traces to a row below. Type: spec = published by Ather / spec sites · standard = ISO/IEC/IRC "
       "or published survey · assumed = engineering assumption with justification · derived = computed.", simulated=False)

rows = prm.assumption_rows()
df = pd.DataFrame(rows)
kind = st.multiselect("Show types", ["spec", "standard", "assumed"], default=["spec", "standard", "assumed"])
st.dataframe(df[df["Type"].isin(kind)], hide_index=True, width="stretch", height=560,
             column_config={"Note / justification": st.column_config.TextColumn(width="large")})

st.subheader("Derived quantities")
st.dataframe(pd.DataFrame([
    {"Quantity": "Rear tyre free radius (100/80-12)", "Value": f"{prm.R_REAR_FREE*1000:.1f} mm", "How": "12 in × 25.4/2 + 0.80 × 100 mm"},
    {"Quantity": "Rolling radius", "Value": f"{prm.R_ROLL*1000:.1f} mm", "How": "0.97 × free radius"},
    {"Quantity": "Wheel speed at 90 km/h", "Value": f"{prm.wheel_rpm(90):.0f} rpm", "How": "v / R_roll"},
    {"Quantity": "Motor speed at 90 km/h", "Value": f"{prm.motor_rpm(90):.0f} rpm", "How": "× 7.8 belt ratio (cross-check: owners report ≈ 7400 rpm at indicated 90 km/h; speedometers read high)"},
    {"Quantity": "Sprung mass on rear spring (rider only)", "Value": f"{prm.rear_corner_masses()[0]:.1f} kg", "How": "0.58 × (111.6 + 70) − 15"},
    {"Quantity": "Sprung mass on front spring (rider only)", "Value": f"{prm.front_corner_masses()[0]:.1f} kg", "How": "0.42 × (111.6 + 70) − 10"},
]), hide_index=True, width="stretch")

st.subheader("References")
for k, v in prm.REFERENCES.items():
    st.markdown(f"- **[{k}]** {v}")

st.subheader("Limitations")
st.markdown("""
- No physical measurements: the model is only as good as the assumed stiffness, damping and mass values (sliders show sensitivity).
- Linear suspension (progressive spring and bump-stops linearised); tyre lift-off is flagged but not modelled as contact loss.
- Single-track road input (same profile under front and rear wheel, delayed by wheelbase/speed); roll ignored.
- Rider modelled as one mass on a seat+body spring (4.5 Hz); real seated-body response has several modes.
- Motor pole/slot and belt tooth counts are not published by Ather — tonal *frequencies* scale exactly with rpm, but the order *labels* depend on these assumptions; tonal levels are assumed.
- ISO 8608 classes describe statistical roughness; real Bengaluru roads also contain discrete events (humps, potholes, joints), which are simulated separately.
""")
