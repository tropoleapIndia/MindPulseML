# mindpulse_composite

Production ensemble: cascade + weighted tie-break + event escalation + session fusion.

- **Version:** 1.0.0
- **Granularity:** row|session

## Files

- `mindpulse_composite.rules.json` — declarative rules
- `thresholds.json` — calibrated cutoffs
- `mindpulse_composite_engine.py` — Python loader

## Run

```bash
python mindpulse_composite_engine.py
```

## Evaluation (hold-out)

- Physical accuracy: 95.53%
- Stress accuracy: 98.35%
- Emotional accuracy: 97.17%
