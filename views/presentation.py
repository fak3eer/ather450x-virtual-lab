import streamlit as st

from core import headline
from core import params as prm
from core.content import SLIDES
from ui import cached
from ui.common import header

header("Presentation mode — 10-minute viva", "START", "12 slide screens with presenter and speaker notes. Use the buttons or the slider.",
       simulated=False)

n_checks = len(cached.validation_rows())
_, m30 = cached.hump_event(30.0)
segs, levels, hours, doses = headline.delivery_rider_day()
dose_n = doses["NIOSH REL (85 dB(A), 3 dB exchange)"][0]
live = {
    "The problem": f"Live result: IRC hump at 30 km/h → MTVV {m30['MTVV']:.2f} m/s² ({m30['verdict_mtvv']}); "
                   f"city delivery day → NIOSH dose {dose_n:.0f} %.",
    "Headline result — the speed hump": f"MTVV {m30['MTVV']:.2f} m/s², VDV {m30['VDV']:.2f} m/s^1.75, crest factor {m30['crest']:.1f}, "
                                        f"rear travel used {1000*m30['travel_r_max']:.0f} of {1000*prm.v('rear_travel'):.0f} mm → {m30['verdict_mtvv']}.",
}

N = len(SLIDES)
if "slide_pick" not in st.session_state:
    st.session_state.slide_pick = 1


def _step(d):
    st.session_state.slide_pick = min(max(1, st.session_state.slide_pick + d), N)


c1, c2, c3 = st.columns([1, 4, 1])
c1.button("◀ Previous", width="stretch", on_click=_step, args=(-1,), disabled=st.session_state.slide_pick == 1)
c3.button("Next ▶", width="stretch", on_click=_step, args=(1,), disabled=st.session_state.slide_pick == N)
c2.select_slider("Slide", options=list(range(1, N + 1)), key="slide_pick", label_visibility="collapsed")
idx = st.session_state.slide_pick - 1

s = SLIDES[idx]
who = {"Raghav": "Raghav Mahawar — idea, problem & motivation", "Chetan": "Panyam Chetan Sai Anirv — theory & validation",
       "Omkar": "Omkar Das — virtual lab & demo"}[s["presenter"]]
bullets = "".join(f"<li style='margin-bottom:.55rem'>{b.format(n_checks=n_checks)}</li>" for b in s["bullets"])
extra = f"<div class='headline' style='margin-top:1rem'>{live[s['title']]}</div>" if s["title"] in live else ""
st.markdown(f"""<div class="slide">
<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.5rem">
<span style="color:#6b7a73;font-size:.85rem">Slide {idx+1} / {N}</span>
<span class="presenter">🎤 {who}</span></div>
<h2 style="margin-top:.8rem">{s['title']}</h2>
<ul style="font-size:1.15rem;line-height:1.5">{bullets}</ul>{extra}
</div>""", unsafe_allow_html=True)
with st.expander("Speaker notes", expanded=True):
    st.markdown(s["notes"])

st.subheader("Who says what (≈ 10 min)")
plan = {}
for i, sl in enumerate(SLIDES):
    plan.setdefault(sl["presenter"], []).append(f"{i+1}. {sl['title']}")
c = st.columns(3)
for col, (p, mins) in zip(c, [("Raghav", "≈ 3 min"), ("Chetan", "≈ 4 min"), ("Omkar", "≈ 3 min")]):
    with col:
        st.markdown(f"**{p}** · {mins}")
        st.markdown("\n".join(f"- {t}" for t in plan.get(p, [])))
