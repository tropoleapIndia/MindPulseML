# threshold_cascade

Ordered clinical-style rules on vitals and encoded states.

- **Version:** 1.0.0
- **Granularity:** row

## Files

- `threshold_cascade.rules.json` — declarative rules
- `thresholds.json` — calibrated cutoffs
- `threshold_cascade_engine.py` — Python loader

## Run

```bash
python threshold_cascade_engine.py
```

## Evaluation (hold-out)

- Physical accuracy: 95.53%
- Stress accuracy: 95.53%
- Emotional accuracy: 97.17%
