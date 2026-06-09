# weighted_score

Correlation-weighted stress and physical scores from InitialAnalysis.

- **Version:** 1.0.0
- **Granularity:** row

## Files

- `weighted_score.rules.json` — declarative rules
- `thresholds.json` — calibrated cutoffs
- `weighted_score_engine.py` — Python loader

## Run

```bash
python weighted_score_engine.py
```

## Evaluation (hold-out)

- Physical accuracy: 95.53%
- Stress accuracy: 98.76%
- Emotional accuracy: 97.17%
