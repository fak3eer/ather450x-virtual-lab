"""Common layout for the virtual-lab record (aim → viva), kept compact."""
from __future__ import annotations

import streamlit as st


def lab_intro(no: int, title: str, aim: str, theory_md: str, apparatus: list[str], procedure: list[str]):
    st.markdown(f"#### Experiment {no} · {title} <span class='simtag'>SIMULATED</span>", unsafe_allow_html=True)
    st.markdown(f"**Aim:** {aim}")
    with st.expander("Theory · apparatus · procedure"):
        st.markdown(theory_md)
        c1, c2 = st.columns(2)
        c1.markdown("**Apparatus (virtual)**\n" + "\n".join(f"- {a}" for a in apparatus))
        c2.markdown("**Procedure**\n" + "\n".join(f"{i+1}. {p}" for i, p in enumerate(procedure)))


def result_box(text: str):
    st.success(f"**Result:** {text}")


def viva(qas: list[tuple[str, str]]):
    with st.expander("Viva questions"):
        for q, a in qas:
            st.markdown(f"**Q. {q}**  \n{a}")
