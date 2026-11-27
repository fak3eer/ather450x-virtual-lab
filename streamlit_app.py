"""Ride Vibration & Noise of the Ather 450X Electric Scooter: A Virtual Lab.

ME372IA Vibrations & Acoustics — RVCE Bengaluru, Dept. of Mechanical Engineering, Sem VII (2026-27).
Entry point: multipage navigation. All physics lives in core/, all views in views/.
"""
import streamlit as st

from ui.common import LOGO, setup_page

st.set_page_config(page_title="Ather 450X Ride Vibration & Noise — Virtual Lab", page_icon=str(LOGO),
                   layout="wide", initial_sidebar_state="auto")
st.logo(str(LOGO), size="large", link="https://rvce.edu.in")
setup_page()

P = st.Page
pages = {
    "Start": [
        P("views/home.py", title="Home — headline answer", icon=":material/home:", default=True),
        P("views/presentation.py", title="Presentation mode", icon=":material/slideshow:"),
    ],
    "Unit I · Free SDOF": [
        P("views/u1_free.py", title="Free vibration of the rear suspension", icon=":material/vibration:"),
    ],
    "Unit II · Forced SDOF": [
        P("views/u2_forced.py", title="Forced vibration & isolation", icon=":material/waves:"),
        P("views/u2_whirl.py", title="Whirling of the motor shaft", icon=":material/autorenew:"),
        P("views/u2_instruments.py", title="Vibration instruments & FFT", icon=":material/monitor_heart:"),
    ],
    "Unit III · Multi-DOF": [
        P("views/u3_mdof.py", title="2-/3-DOF models: four methods", icon=":material/account_tree:"),
        P("views/u3_ride.py", title="Road ride & ISO 2631 comfort", icon=":material/two_wheeler:"),
    ],
    "Unit IV · Acoustics": [
        P("views/u4_acoustics.py", title="Acoustics fundamentals & motor whine", icon=":material/graphic_eq:"),
    ],
    "Unit V · Noise": [
        P("views/u5_noise.py", title="Noise measurement & control", icon=":material/hearing:"),
    ],
    "Part B · Virtual Lab": [
        P("views/lab_vib.py", title="Labs 1–4 · Vibration", icon=":material/science:"),
        P("views/lab_ac.py", title="Labs 5–8 · Acoustics (+ mic demo)", icon=":material/mic:"),
    ],
    "Supporting": [
        P("views/validation.py", title="Validation (pass/fail)", icon=":material/fact_check:"),
        P("views/equations.py", title="Equations", icon=":material/function:"),
        P("views/references.py", title="Assumptions & references", icon=":material/menu_book:"),
        P("views/viva.py", title="Viva prep (30 Q&A)", icon=":material/quiz:"),
        P("views/report.py", title="Download report (PDF)", icon=":material/picture_as_pdf:"),
    ],
}
nav = st.navigation(pages, position="sidebar", expanded=True)
with st.sidebar:
    st.caption("ME372IA Vibrations & Acoustics · RVCE · Sem VII · 2026-27")
    st.caption("Every result is **simulated** from published specs, ISO standards and stated assumptions.")
nav.run()
