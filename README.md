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

## Pages

| Section | Page | Syllabus |
|---|---|---|
| Start | Home (headline answer, team, syllabus map), Presentation mode (12 slides + notes) | — |
| Unit I | Free vibration of the rear suspension | springs in series/parallel, spring mass, damping, log decrement, energy |
| Unit II | Forced vibration & isolation · Whirling of the motor shaft · Vibration instruments & FFT | harmonic, unbalance, base excitation, transmissibility, critical speed, vibrometer/accelerometer, FFT |
| Unit III | 2-/3-DOF models (exact, matrix iteration, Stodola, Dunkerley) · Road ride & ISO 2631 | influence coefficients, modes, ISO 8608, Wk, RMS/VDV/MTVV, design sweep |
| Unit IV | Acoustics fundamentals & motor whine (playable audio) | c, λ, k, p, u, I, e, spherical waves, directivity, dB, bands, A/B/C |
| Unit V | Noise measurement & control | SLM, intensity probe, octave analyser, dosimeter, sound power, control, absorption, insulation |
| Part B | Labs 1–4 (plate modal tests, shaker FRF) · Labs 5–8 (SLM calibration, SPL vs distance, noise control, weighting networks) + live microphone | all 8 experiments |
| Supporting | Validation (pass/fail) · Equations · Assumptions & references · Viva prep (30 Q&A) · PDF report | — |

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
  report.py           PDF export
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
