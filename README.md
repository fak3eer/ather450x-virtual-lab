# Ride Vibration & Noise of the Ather 450X Electric Scooter: A Virtual Lab

Course project for **ME372IA Vibrations & Acoustics** — R. V. College of Engineering, Bengaluru,
Department of Mechanical Engineering, Semester VII (ACY 2026-27).

| Name | USN | Role |
|---|---|---|
| Raghav Mahawar | 1RV23ME086 | Idea, problem statement & motivation |
| Panyam Chetan Sai Anirv | 1RV23ME079 | Theory, equations & validation |
| Omkar Das | 1RV23ME077 | Virtual lab & demo |

One multipage Streamlit app is the report, the presentation, the lab record and the demo. It models the vibration
and noise a rider of an Ather 450X experiences on Bengaluru roads using every unit of the syllabus, and recreates all
eight Part-B experiments as an interactive virtual lab.

> **All results are simulated.** Vehicle data come from Ather Energy's published spec sheet; roads from ISO 8608;
> comfort from ISO 2631-1; acoustics from IEC 61672 / ISO 3744. Unpublished quantities (spring and tyre rates,
> unsprung masses, motor pole/slot count) are engineering assumptions, each listed with a justification on the
> *Assumptions & references* page.

## The app (answer-first)

Eight pages, each answering one question in one sentence, with at most three key numbers, one chart and one or two controls.
Theory, equations, observation tables, validation and viva material live in the **report**, the **slides** and the **poster**.

| Page | Question | Syllabus |
|---|---|---|
| Overview | How much does a 450X rider shake, and how loud is it? | — |
| I · Suspension bounce | How does the rear suspension bounce? | Unit I |
| II · Road, shaft & sensors | When does the suspension actually protect you? | Unit II |
| III · Ride comfort | How rough is a ride on Bengaluru roads? | Unit III |
| IV · Sound of the 450X | What does a 450X sound like? | Unit IV |
| V · Rider noise exposure | Is a delivery rider's hearing at risk? | Unit V |
| Labs 1–4 · Vibration | What are the plate's natural frequencies? | Part B 1–4 |
| Labs 5–8 · Acoustics | How do we measure and control sound? | Part B 5–8 |

## Code layout

```
streamlit_app.py      navigation (st.navigation)
core/                 physics only — no Streamlit imports
  params.py           every number with unit, type and source
  sdof.py forced.py   Units I–II
  mdof.py ride.py     Unit III (eigen, matrix iteration, Stodola, Dunkerley; half-scooter + ISO 8608/2631)
  acoustics.py noise.py  Units IV–V
  plates.py lab.py    Part B (Rayleigh–Ritz plates, impact/shaker FRF, SLM, rooms, weighting networks)
  validation.py       analytical-vs-numerical checks (shown in app, asserted in tests)
ui/                   layout, cached wrappers, animations (no physics)
views/                one file per page (calls core/ only)
tests/                pytest: solver tests + page smoke tests
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.12
pip install -r requirements.txt
streamlit run streamlit_app.py
pytest -q
```
