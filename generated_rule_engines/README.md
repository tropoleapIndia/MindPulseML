# MindPulse Generated Rule Engines

Version **1.0.0** — auto-generated from pilot data.

## Quick start

```python
from generated_rule_engines.load_engine import load_engine
engine = load_engine('mindpulse_composite')
result = engine.predict_row(your_telemetry_dict)
```

## Engines

| ID | Use case |
|----|----------|
| `threshold_cascade` | On-device interpretable vitals rules |
| `weighted_score` | Fuzzy boundaries via correlation weights |
| `event_cascade` | Real-time alert escalation |
| `session_aggregate` | ~60s session summaries |
| `mindpulse_composite` | **Production default** |

See `registry.json` and `EXPLAINABLE_RULES.md` for details.
