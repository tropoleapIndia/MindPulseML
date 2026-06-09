# MindPulseML

MindPulse pilot-session machine learning pipeline: exploratory analysis, rule-engine inference, and explainable AI.

## Pipeline

```bash
python InitialAnalysis.py   # EDA, correlations → analysis_output/
python InferenceModel.py    # Rule engines + evaluation → analysis_output/rules/
python ExplanableAI.py      # XAI + generated_rule_engines/
```

## Layout

| Path | Purpose |
|------|---------|
| `InitialAnalysis.py` | Dataset profiling, correlation analysis |
| `InferenceModel.py` | Threshold / weighted / event / session rule engines |
| `ExplanableAI.py` | Explanation model + deployable rule bundles |
| `PILOT_SESSIONS_PARAMETERS.md` | Column reference for pilot CSV |
| `mindpulse-pilot-sessions-2026-06-09.csv` | Pilot training/export data |
| `analysis_output/` | EDA artifacts, XAI outputs |
| `generated_rule_engines/` | Generated JSON + Python rule loaders |

## Requirements

- Python 3.10+
- `pandas`, `numpy`, `matplotlib`, `seaborn`

## Repository

https://github.com/tropoleapIndia/MindPulseML
