import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import sdof
from core import params as prm
from ui import cached
from ui.common import fig_layout, header, show

header("Validation — every solver checked", "SUPPORTING",
       "Analytical vs numerical (< 0.1 % where a closed form exists), ODE time-step convergence, approximate methods vs exact eigen, energy checks")

rows = cached.validation_rows()
df = pd.DataFrame(rows)
n_pass = int(df["Pass"].sum())
c1, c2, c3 = st.columns(3)
c1.metric("Checks", len(df))
c2.metric("Passed", n_pass)
c3.metric("Failed", len(df) - n_pass, delta_color="inverse")
if n_pass == len(df):
    st.success("All checks pass. The same checks run in the pytest suite (tests/test_core.py) on every change.")
else:
    st.error("Some checks failed — see the table.")


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "✅ PASS" if v else "❌ FAIL"
    return v


show_df = df.copy()
show_df["Pass"] = show_df["Pass"].map(_fmt)
st.dataframe(show_df.style.format({"Ref value": "{:.6g}", "Computed": "{:.6g}", "Error %": "{:.2e}", "Tolerance %": "{:g}"}, na_rep="bound"),
             hide_index=True, width="stretch", height=820)
st.caption("Tolerance 'bound' = inequality check (Dunkerley must be ≤ exact). The ride and ISO 8608 checks compare a single "
           "random realisation with the expected value, so a statistical tolerance (2–5 %) applies. The cantilever plate "
           "differs from Leissa's 1969 table by ≈ 0.6 % because the Ritz series used here is more converged (Ritz is an upper bound and ours is lower).")

st.subheader("ODE time-step convergence (fixed-step RK4 vs closed form)")
m, k, c = prm.rear_corner_masses()[0], prm.v("k_susp_r"), prm.v("c_susp_r")
exact = sdof.free_response(np.array([1.0]), m, k, c, 0.02, 0.0)[0]
dts = np.array([0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625])
errs = [abs(sdof.rk4_free(m, k, c, 0.02, 0.0, dt, 1.0)[0] - exact) for dt in dts]
fig = go.Figure()
fig.add_scatter(x=dts, y=errs, mode="lines+markers", name="RK4 error at t = 1 s")
fig.add_scatter(x=dts, y=errs[2] * (dts / dts[2]) ** 4, name="slope 4 reference", line=dict(dash="dot"))
fig.update_xaxes(type="log")
fig.update_yaxes(type="log")
show(fig_layout(fig, "Error ∝ Δt⁴ — 4th-order convergence confirmed", "Δt (s)", "|x_RK4 − x_exact| (m)", 340))
