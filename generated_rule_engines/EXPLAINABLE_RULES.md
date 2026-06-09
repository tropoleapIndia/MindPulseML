# Explainable AI — MindPulse Generated Rule Engines

Generated: 2026-06-09 14:29 UTC

## Overview

Five rule engines were generated from pilot session analysis. Each engine is
fully interpretable: every prediction lists `fired_rules` with human-readable explanations.

## Generated engines

### `threshold_cascade`

Ordered clinical-style rules on vitals and encoded states.

| Rule ID | Target | Output | Explanation |
|---------|--------|--------|-------------|
| physical_stress_signature | physical_state | Stressed | HRV is suppressed, mental load is high, and heart rate or focus indicate strain. |
| physical_focused_signature | physical_state | Focused | Focus and HRV are in the focused range with low mental load. |
| stress_high | stress_label | high | Physical stress state or stress-onset event detected. |
| emotion_positive | emotional_state | Positive | Happy emotion probability or positive valence exceeds threshold. |
| emotion_negative | emotional_state | Negative | Negative emotion probabilities dominate over neutral. |

### `weighted_score`

Correlation-weighted stress and physical scores from InitialAnalysis.

| Rule ID | Target | Output | Explanation |
|---------|--------|--------|-------------|
| stress_high_score | stress_label | high | Weighted stress score crossed the high threshold. |
| stress_elevated_score | stress_label | elevated | Weighted stress score crossed the elevated threshold. |
| physical_stressed_score | physical_state | Stressed | Weighted physiological score exceeds stressed cutoff. |

### `event_cascade`

Escalation ladder for real-time alerts.

### `session_aggregate`

Session-level min/mean rules (reduces row autocorrelation).

| Rule ID | Target | Output | Explanation |
|---------|--------|--------|-------------|
| session_stress_signature | physical_state | Stressed | Session aggregates show sustained stress physiology. |

### `mindpulse_composite`

Production ensemble: cascade + weighted tie-break + event escalation + session fusion.

## Calibrated thresholds (key vitals)

| Parameter | Value |
|-----------|-------|
| HRV stress max (ms) | 41.0 |
| HRV focused min (ms) | 51.0 |
| HR stress min (bpm) | 91.5 |
| Focus stress max | 50.0 |
| Focus focused min | 75.0 |
| Stress score high | 0.62 |
| Stress score elevated | 0.38 |

## Sample explanation payload

```json
{
  "prediction": {
    "physical_state": "Stressed",
    "stress_label": "high",
    "emotional_state": "Neutral",
    "confidence": 0.87,
    "engine": "mindpulse_composite",
    "fired_rules": [
      "physical_stress_signature",
      "stress_high_physical_or_onset",
      "emotion_neutral_default",
      "event_stress_onset"
    ],
    "scores": {
      "stress_score": 0.6055,
      "physical_score": 0.6512,
      "alert_level": 3.0
    }
  },
  "narrative": "Assessment: Stressed physiology \u00b7 high stress \u00b7 Neutral emotion. Primary drivers: Heart rate is 110 bpm (cohort median 72) \u2014 elevated HR is linked to higher stress in pilot data.; hr_rolling_mean_3s contributes to the stress assessment (toward stress).; Sensor confidence contributes to the stress assessment (toward stress). Key rule: HRV is suppressed, mental load is high, and heart rate or focus indicate strain. Suggestion: Take a 2\u20135 minute paced-breathing break (\u22486 breaths/min). Insight: If HRV rose above 51 ms (focused baseline), stress severity would likely decrease.",
  "headline": "Stressed physiology \u00b7 high stress \u00b7 Neutral emotion",
  "confidence_rationale": "Model confidence is 87%. Sensor confidence supports this reading. 4 rules aligned, strengthening the conclusion.",
  "fired_rules": [
    {
      "rule_id": "physical_stress_signature",
      "text": "HRV is suppressed, mental load is high, and heart rate or focus indicate strain."
    },
    {
      "rule_id": "stress_high_physical_or_onset",
      "text": "Physical stress state or stress-onset event detected."
    },
    {
      "rule_id": "emotion_neutral_default",
      "text": "No strong positive or negative emotion signal."
    },
    {
      "rule_id": "event_stress_onset",
      "text": "Stress-onset event flag raised (level 3 alert)."
    }
  ],
  "feature_contributions": [
    {
      "feature": "heart_rate_bpm",
      "label": "Heart rate",
      "value": 110.0,
      "cohort_median": 72.0,
      "deviation": "+53% vs cohort median (72.0)",
      "direction": "toward_stress",
      "weight": 0.8365,
      "contribution_score": 2.5095,
      "explanation": "Heart rate is 110 bpm (cohort median 72) \u2014 elevated HR is linked to higher stress in pilot data."
    },
    {
      "feature": "hr_rolling_mean_3s",
      "label": "Hr Rolling Mean 3S",
      "value": 110.0,
      "cohort_median": 72.0,
      "deviation": "+53% vs cohort median (72.0)",
      "direction": "toward_stress",
      "weight": 0.8365,
      "contribution_score": 2.5095,
      "explanation": "hr_rolling_mean_3s contributes to the stress assessment (toward stress)."
    },
    {
      "feature": "sensor_confidence",
      "label": "Sensor confidence",
      "value": 73.0,
      "cohort_median": 90.0,
      "deviation": "-19% vs cohort median (90.0)",
      "direction": "toward_stress",
      "weight": 0.5751,
      "contribution_score": 1.7253,
      "explanation": "Sensor confidence contributes to the stress assessment (toward stress)."
    },
    {
      "feature": "focus_index",
      "label": "Focus index",
      "value": 36.0,
      "cohort_median": 85.0,
      "deviation": "-58% vs cohort median (85.0)",
      "direction": "toward_stress",
      "weight": 0.56,
      "contribution_score": 1.68,
      "explanation": "Focus index is 36 (cohort median 85) \u2014 lower focus aligns with strained physiology."
    },
    {
      "feature": "hrv_rmssd_ms",
      "label": "HRV (RMSSD)",
      "value": 22.0,
      "cohort_median": 60.0,
      "deviation": "-63% vs cohort median (60.0)",
      "direction": "toward_stress",
      "weight": 0.5369,
      "contribution_score": 1.6107,
      "explanation": "HRV (RMSSD) is 22 ms (cohort median 60) \u2014 lower HRV indicates reduced parasympathetic activity."
    },
    {
      "feature": "autonomic_stability_encoded",
      "label": "Autonomic stability",
      "value": 0.0,
      "cohort_median": 2.0,
      "deviation": "-100% vs cohort median (2.0)",
      "direction": "toward_stress",
      "weight": 0.7627,
      "contribution_score": 1.5254,
      "explanation": "Autonomic stability contributes to the stress assessment (toward stress)."
    },
    {
      "feature": "mental_load_encoded",
      "label": "Mental load",
      "value": 2.0,
      "cohort_median": 0.1,
      "deviation": "+1928% vs cohort median (0.1)",
      "direction": "toward_stress",
      "weight": 0.7452,
      "contribution_score": 1.4169,
      "explanation": "Mental load is high (encoded 2)."
    },
    {
      "feature": "event_stress_onset_flag",
      "label": "Stress onset event",
      "value": 1.0,
      "cohort_median": 0.02,
      "deviation": "+4137% vs cohort median (0.0)",
      "direction": "toward_stress",
      "weight": 0.8789,
      "contribution_score": 0.8582,
      "explanation": "Stress onset event fired \u2014 temporal detector flagged an abrupt physiological shift."
    }
  ],
  "threshold_checks": [
    {
      "check": "hrv_stress",
      "label": "HRV",
      "value": 22.0,
      "operator": "<=",
      "threshold": 41.0,
      "passed": true,
      "unit": " ms",
      "message": "HRV 22.0 ms is within \u2264 41.0 ms stress band"
    },
    {
      "check": "hr_stress",
      "label": "Heart rate",
      "value": 110.0,
      "operator": ">=",
      "threshold": 91.5,
      "passed": true,
      "unit": " bpm",
      "message": "Heart rate 110.0 bpm is within \u2265 91.5 bpm stress band"
    },
    {
      "check": "focus_low",
      "label": "Focus",
      "value": 36.0,
      "operator": "<=",
      "threshold": 60.0,
      "passed": true,
      "unit": "",
      "message": "Focus 36.0 is within \u2264 60.0 stress band"
    },
    {
      "check": "mental_load",
      "label": "Mental load",
      "value": 2.0,
      "operator": ">=",
      "threshold": 2,
      "passed": true,
      "unit": "",
      "message": "Mental load 2.0 is within \u2265 2.0 stress band"
    }
  ],
  "counterfactuals": [
    "If HRV rose above 51 ms (focused baseline), stress severity would likely decrease.",
    "If heart rate settled below 78 bpm, elevated stress might resolve.",
    "If focus index recovered above 75, physical state may return to Focused."
  ],
  "recommendations": [
    "Take a 2\u20135 minute paced-breathing break (\u22486 breaths/min).",
    "Reduce cognitive load if possible; defer non-urgent tasks.",
    "Check posture and wrist-band contact for signal quality."
  ],
  "metadata": {
    "model_version": "1.0.0",
    "engine_id": "mindpulse_composite",
    "primary_target": "stress",
    "analysis_sources": [
      "numeric_summary.csv",
      "target_correlations_row.csv",
      "analysis_snapshot.json"
    ],
    "generated_at": "2026-06-09T14:29:53.054349+00:00"
  }
}
```

## Integration

```python
from generated_rule_engines.load_engine import load_engine
from ExplanableAI import explain_prediction

engine = load_engine('mindpulse_composite')
pred = engine.predict_row(row)
explanation = explain_prediction(pred, row)
```
