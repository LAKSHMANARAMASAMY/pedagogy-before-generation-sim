# Pedagogy Before Generation: simulation code

Simulation code accompanying the article "Pedagogy Before Generation: A Pedagogically Grounded Agentic AI Framework for Personalized and Adaptive Learning in Higher Education, with a Simulation-Based Design Verification" by Princess Maria John, J. Jeyaboopathiraja, Amala Jayanthi Maria Soosai, and Lakshmana Kumar Ramasamy.

The code simulates learners in an eight-topic Python course under three conditions (A: conventional curriculum, B: unguided LLM assistant, C: the proposed framework), runs four ablations of the framework, and reproduces all results reported in Tables 5–7 and Figures 6–10 of the article.

## Requirements
- Python 3.9 or later
- `pip install -r requirements.txt` (installs scipy and matplotlib)

## How to run
```
python run_all.py   # calibration, evaluation, ablations, replicate cohorts, sensitivity -> results.json (~30 s)
python figs.py      # Figs. 6-10 from results.json
```

The results are deterministic. Seeds are fixed in `run_all.py`: calibration cohort 1001, evaluation cohort 2026, and replicate cohorts 3101–3505.

## Files
| File | Contents |
|---|---|
| `sim.py` | learner model, learning dynamics, conditions, Algorithms 1–4 |
| `run_all.py` | full experimental protocol and statistics |
| `figs.py` | figure generation |
| `results.json` | output used in the article |

## Calibration protocol (fixed before evaluation)
1. The global gain scale is set on the calibration cohort (300 learners). It is the value at which condition A's mean post-test is closest to 72.5%. This step is independent of condition C. Result: 0.23.
2. C's thresholds θp, θm and α0 are chosen by grid search over 60 combinations on the calibration cohort, maximising the mean post-test. Result: 0.80, 0.80, 0.45.
3. All reported results use the held-out evaluation cohort (500 learners), with the same learners in every condition.

## Parameters
All parameters are listed in `PARAMS` and `INTERV` in `sim.py` and documented in Table 4 and Section 6.2 of the article. They are assumptions informed by the learning-sciences literature and are **not fitted to student data**. The results verify the framework's design logic under these assumptions. They are not estimates of effects on real students.

## License
MIT. See LICENSE.
