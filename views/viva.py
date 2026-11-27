import streamlit as st

from core.content import VIVA
from ui.common import header

header("Viva preparation — 30 likely questions", "SUPPORTING", "Crisp answers, tagged by unit. Filter, then expand.", simulated=False)
units = sorted({u for u, _, _ in VIVA}, key=lambda u: ["I", "II", "III", "IV", "V"].index(u))
sel = st.pills("Unit", units, selection_mode="multi", default=units)
quiz = st.toggle("Quiz mode (hide answers until expanded)", value=True)
n = 0
for u, q, a in VIVA:
    if u not in (sel or []):
        continue
    n += 1
    if quiz:
        with st.expander(f"[Unit {u}] {q}"):
            st.markdown(a)
    else:
        st.markdown(f"**[Unit {u}] {q}**  \n{a}")
st.caption(f"{n} of {len(VIVA)} questions shown. Lab-specific viva questions are at the end of each experiment tab.")
