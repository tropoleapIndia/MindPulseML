# session_aggregate

Session-level min/mean rules (reduces row autocorrelation).

- **Version:** 1.0.0
- **Granularity:** session

## Files

- `session_aggregate.rules.json` — declarative rules
- `thresholds.json` — calibrated cutoffs
- `session_aggregate_engine.py` — Python loader

## Run

```bash
python session_aggregate_engine.py
```

## Evaluation (hold-out)

- Physical accuracy: 94.83%
- Stress accuracy: 94.83%
- Emotional accuracy: 87.93%
