# MindPulse Rule Engine — Design & Recommendations

Generated: 2026-06-09 14:37 UTC

## Engines implemented

| Engine | Best for | Strengths | Limitations |
|--------|----------|-----------|-------------|
| **threshold_cascade** | On-device / clinical UX | Fully interpretable; maps to vitals | Brittle at class boundaries |
| **weighted_score** | Fuzzy boundaries | Uses correlation weights from EDA | Less explainable per prediction |
| **event_cascade** | Real-time alerts | Fast escalation on spikes | Depends on event detector quality |
| **session_aggregate** | Session reports | Reduces autocorrelation bias | Not for sub-second inference |
| **mindpulse_composite** | Production default | Combines cascade + events + session | More complex audit trail |

## Additional rule engines you can build next

1. **Recovery readiness engine** — Rules on overnight HRV slope, sleep score, morning resting HR
   (needs sleep/recovery columns from full MindPulse 92-parameter set).

2. **Cognitive load engine** — Separate from stress: HR elevation + stable HRV + high focus
   vs HR elevation + collapsing HRV (strain).

3. **Emotion–physiology fusion** — IF valence diverges from autonomic state (e.g. happy face +
   sympathetic surge) flag incongruence for coaching UX.

4. **Personal baseline engine** — Per-participant z-scores over first N sessions; rules on
   deviation from personal baseline instead of population thresholds.

5. **Fuzzy logic engine** — Membership functions for HR/HRV/focus (low/medium/high); defuzzify
   to stress probability; smooth transitions between states.

6. **Decision tree export** — Train shallow sklearn tree on session aggregates; export
   `sklearn.tree.export_text` as auditable rules (hybrid ML + rules).

7. **Temporal rule engine** — Stateful automaton: Calm → Elevated → Stressed only if
   conditions hold for ≥ N consecutive samples (reduces false alerts).

8. **Multi-output policy engine** — Maps states to interventions (breathing exercise, break,
   hydrate) using rule priority and contraindications.

## Calibrated thresholds

```json
{
  "hrv_stress_max": 41.0,
  "hrv_focused_min": 51.0,
  "hr_stress_min": 91.5,
  "hr_elevated_min": 78.0,
  "focus_stress_max": 50.0,
  "focus_elevated_max": 60.0,
  "focus_focused_min": 75.0,
  "spo2_low": 90.0,
  "sensor_confidence_min": 70.0,
  "mental_load_high": 2,
  "mental_load_moderate": 1,
  "autonomic_stressed": 2,
  "autonomic_focused": 1,
  "emotion_positive_happy_min": 0.4,
  "emotion_negative_anger_min": 0.5,
  "emotion_negative_sadness_min": 0.45,
  "emotion_neutral_dominant_min": 0.55,
  "valence_positive_min": 0.05,
  "valence_negative_max": -0.05,
  "stress_weights": {
    "event_stress_onset_flag": 0.8789,
    "heart_rate_bpm": 0.8365,
    "hr_rolling_mean_3s": 0.8365,
    "calories_active": 0.8353,
    "autonomic_stability_encoded": 0.7627,
    "mental_load_encoded": 0.7452,
    "sensor_confidence": 0.5751,
    "focus_index": 0.56
  },
  "physical_weights": {
    "autonomic_stability_encoded": 0.9958,
    "mental_load_encoded": 0.9519,
    "sensor_confidence": 0.725,
    "hrv_rmssd_ms": 0.7059,
    "focus_index": 0.7058,
    "lag_hrv_1": 0.695,
    "event_stress_onset_flag": 0.6942,
    "lag_hrv_2": 0.6839
  },
  "stress_score_high": 0.62,
  "stress_score_elevated": 0.38,
  "physical_score_stressed": 0.55
}
```

## Evaluation summary (hold-out sessions)

### `threshold_cascade` (row level, n=8656)

- Physical accuracy: **95.53%**
- Stress accuracy: **95.53%**
- Emotional accuracy: **97.17%**

### `weighted_score` (row level, n=8656)

- Physical accuracy: **95.53%**
- Stress accuracy: **98.76%**
- Emotional accuracy: **97.17%**

### `event_cascade` (row level, n=8656)

- Physical accuracy: **95.53%**
- Stress accuracy: **95.53%**
- Emotional accuracy: **97.17%**

### `mindpulse_composite` (row level, n=8656)

- Physical accuracy: **95.53%**
- Stress accuracy: **98.35%**
- Emotional accuracy: **97.17%**

### `session_aggregate` (session level, n=58)

- Physical accuracy: **94.83%**
- Stress accuracy: **94.83%**
- Emotional accuracy: **87.93%**

### `mindpulse_composite` (session level, n=58)

- Physical accuracy: **94.83%**
- Stress accuracy: **98.28%**
- Emotional accuracy: **87.93%**

### `mindpulse_composite` (row level, n=43289)

- Physical accuracy: **97.24%**
- Stress accuracy: **98.23%**
- Emotional accuracy: **96.6%**

## Deployment notes

- Ship `rule_thresholds.json` with the app; recalibrate per cohort quarterly.
- Log `fired_rules` for auditability in regulated or clinical pilots.
- Prefer **session_aggregate** or **temporal** engines for labeling training data;
  use **event_cascade** for live notifications.
- Class imbalance (~3% high stress) means accuracy alone is misleading — track
  precision/recall for `Stressed` and `high` in production monitoring.
