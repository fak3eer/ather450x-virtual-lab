import streamlit as st

from core.report import build_pdf
from ui.common import LOGO, header


@st.cache_data(show_spinner="Building the PDF report…")
def _pdf():
    return build_pdf(str(LOGO))


header("Download the project report (PDF)", "SUPPORTING",
       "A printable summary of every unit, the lab results, validation, assumptions and references.")
st.markdown("The PDF is generated from the same physics core as the app, so its numbers always match what you see here.")
data = _pdf()
st.download_button("⬇ Download report (PDF)", data=data, file_name="Ather450X_Vibration_Noise_VirtualLab_ME372IA.pdf",
                   mime="application/pdf", type="primary", width="stretch")
st.caption(f"{len(data)/1024:.0f} kB · A4 · generated server-side with fpdf2 + matplotlib.")
