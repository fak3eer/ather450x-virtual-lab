import streamlit as st

from core.content import EQUATIONS
from ui.common import header

header("Governing equations", "SUPPORTING", "Every equation used in the app, with all symbols defined. SI units throughout.",
       simulated=False)
for section, eqs in EQUATIONS.items():
    with st.expander(section, expanded=section.startswith("Unit I ")):
        for latex, where in eqs:
            st.latex(latex)
            if where:
                st.caption(where)
