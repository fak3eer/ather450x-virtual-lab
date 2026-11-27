"""Common layout for the virtual-lab record (aim → viva)."""
from __future__ import annotations

import streamlit as st


def lab_intro(no: int, title: str, aim: str, theory_md: str, apparatus: list[str], procedure: list[str]):
    st.markdown(f"### Experiment {no}: {title}")
    st.markdown('<span class="sim-badge">SIMULATED OBSERVATIONS — virtual instrument, seeded noise</span>',
                unsafe_allow_html=True)
    st.markdown(f"**Aim.** {aim}")
    with st.expander("Theory", expanded=False):
        st.markdown(theory_md)
    c1, c2 = st.columns(2)
    with c1.expander("Apparatus (virtual)", expanded=False):
        st.markdown("\n".join(f"- {a}" for a in apparatus))
    with c2.expander("Procedure", expanded=False):
        st.markdown("\n".join(f"{i+1}. {p}" for i, p in enumerate(procedure)))


def result_box(text: str):
    st.success(f"**Result.** {text}")


def viva(qas: list[tuple[str, str]]):
    with st.expander("Viva questions", expanded=False):
        for q, a in qas:
            st.markdown(f"**Q. {q}**  \n{a}")
