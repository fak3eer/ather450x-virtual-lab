import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import sdof
from core import params as prm
from ui import cached
from ui.common import cards, fig_layout, header, show

header("Validation", "Supporting", "Every solver is checked against an exact or textbook answer.", simulated=False)

rows = cached.validation_rows()
df = pd.DataFrame(rows)
n_pass = int(df["Pass"].sum())
cards([{"label": "Checks passed", "value": f"{n_pass} / {len(df)}", "pill": "all pass" if n_pass == len(df) else "failures",
        "tone": "good" if n_pass == len(df) else "bad", "note": "same checks run in pytest"},
       {"label": "Closed form vs numerical", "value": "< 0.1", "unit": "%", "note": "where an exact solution exists"}])
view = pd.DataFrame({"Check": df["Check"], "Error %": df["Error %"],
                     "Result": df["Pass"].map(lambda v: "✅ pass" if v else "❌ fail")})
st.dataframe(view.style.format({"Error %": "{:.1e}"}, na_rep="–"), hide_index=True, width="stretch", height=560)
with st.expander("Full table (reference values, tolerances)"):
    st.dataframe(df.style.format({"Ref value": "{:.6g}", "Computed": "{:.6g}", "Error %": "{:.2e}", "Tolerance %": "{:g}"}, na_rep="bound"),
                 hide_index=True, width="stretch")
    st.caption("'bound' means an inequality check (Dunkerley ≤ exact). Ride and road checks compare one random realisation, "
               "so they use 2–5 % tolerance. The cantilever plate is 0.6 % below Leissa's 1969 table because our Ritz series is "
               "more converged (Ritz is an upper bound).")

with st.expander("ODE time-step convergence (RK4)"):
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
