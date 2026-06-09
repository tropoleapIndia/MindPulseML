# event_cascade

Escalation ladder for real-time alerts.

- **Version:** 1.0.0
- **Granularity:** row

## Files

- `event_cascade.rules.json` — declarative rules
- `thresholds.json` — calibrated cutoffs
- `event_cascade_engine.py` — Python loader

## Run

```bash
python event_cascade_engine.py
```

## Evaluation (hold-out)

- Physical accuracy: 95.53%
- Stress accuracy: 95.53%
- Emotional accuracy: 97.17%
