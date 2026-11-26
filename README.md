# Predictors of Daily Fatigue in a High School Distance Runner (Pilot Case Study)

Data and code for the single-subject study "Investigating Predictors of Daily Fatigue in a High School Distance Runner Using Wearable and Training Data" (Rudra Rajput, under review at the *National High School Journal of Science*). A link to the published paper will be added here.

## Question

Can data available before a morning fatigue rating (previous-day training load, previous-night sleep, previous-day resting heart rate and HRV) predict that rating on days the model has not seen?

## Study summary

- One participant (the author, a 16-year-old distance runner), 36 consecutive days, June 12 to July 17, 2026.
- Morning ratings of fatigue, soreness, stress and sleep quality on 7-point scales, recorded before checking the watch.
- Apple Watch Series 5 data: sleep time, deep sleep, resting heart rate, HRV (SDNN), estimated VO2 max.
- Training load = session duration (min) x session RPE (1-10). 11 runs (8 easy, 3 tempo).
- Observational: training and sleep were not manipulated.

## Main results

| Measure | Value |
|---|---|
| Objective model (load, sleep, RHR, HRV), in-sample | R² = 0.494, adjusted R² = 0.427, F = 7.33 |
| Previous-day training load | b = 0.0059, 95% CI 0.0020 to 0.0099, p = 0.005 |
| Previous-night sleep time | p = 0.008 |
| Held-out MAE, 20 days (rolling origin, first window 15 days) | Objective model 0.595; historical mean 0.848; previous-day fatigue 1.000 |
| Random Forest, same four predictors, held-out MAE | 0.468 |
| Post-run-day indicator alone, held-out MAE | 0.566 |

All models underestimated the highest fatigue days. Results come from one athlete over 36 days and should be treated as exploratory.

## Files

| File | Contents |
|---|---|
| `fatigue_dataset_clean.csv` | Daily data, 36 rows (see data dictionary below) |
| `analysis.py` | All statistics: descriptives, five OLS models, diagnostics, GLSAR, rolling-origin evaluation, Random Forest |
| `figures.py` | Figures 1-6 (run after `analysis.py`) |
| `figures/` | The six figures as generated |
| `results/` | Output of `analysis.py` (`results.json`, held-out predictions, session table, model dataset) |

## How to reproduce

```bash
pip install -r requirements.txt
python analysis.py     # writes results.json and the CSV outputs to the current folder
python figures.py      # writes Figure1.png ... Figure6.png
```

Run both scripts from the repository root. With the versions in `requirements.txt` (Python 3.13), `results.json` matches the copy in `results/`. The Random Forest uses seed 42.

## Data dictionary

| Column | Description |
|---|---|
| Date | Calendar date (YYYY-MM-DD) |
| Type | Rest, Easy or Tempo |
| Fatigue | Morning fatigue, 1 (fresh) to 7 (exhausted) |
| Soreness | Morning soreness, 1 (none) to 7 (very sore) |
| Stress | Morning stress, 1 (low) to 7 (high) |
| SleepQ | Perceived sleep quality, 1 (great) to 7 (terrible) |
| Wake | Wake time (h:mm) |
| TIB | Time in bed (min) |
| SleepMin | Total sleep time (min), Apple Watch |
| DeepMin | Estimated deep sleep (min), Apple Watch |
| RHR | Resting heart rate (bpm) |
| HRV | Heart rate variability, SDNN (ms), daily value from Apple Health |
| VO2 | Estimated VO2 max (mL/kg/min); recorded on 11 days only |
| Duration | Run duration (min); 0 on rest days |
| Miles | Run distance (miles) |
| AvgHR | Mean heart rate during the run (bpm) |
| RPE | Session rating of perceived exertion, 1-10 |
| Load | Duration x RPE (arbitrary units). Rest days are stored as 1 in the raw sheet; `analysis.py` sets them to 0 |

## Notes

- Same-morning soreness, stress and sleep-quality ratings were recorded at the same time as fatigue, so they are treated as concurrent measures, not predictors.
- Mentor: Dr. Ryan Garten, Department of Kinesiology and Health Sciences, Virginia Commonwealth University.

## License

Code: MIT. Data: CC BY 4.0. See `LICENSE`.
