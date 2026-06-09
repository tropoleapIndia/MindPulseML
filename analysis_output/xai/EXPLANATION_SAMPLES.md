# MindPulse Explanation AI — Sample Outputs

Model version: 1.0.0

## stressed_row

**Stressed physiology · high stress · Neutral emotion**

Assessment: Stressed physiology · high stress · Neutral emotion. Primary drivers: Heart rate is 110 bpm (cohort median 72) — elevated HR is linked to higher stress in pilot data.; hr_rolling_mean_3s contributes to the stress assessment (toward stress).; Sensor confidence contributes to the stress assessment (toward stress). Key rule: HRV is suppressed, mental load is high, and heart rate or focus indicate strain. Suggestion: Take a 2–5 minute paced-breathing break (≈6 breaths/min). Insight: If HRV rose above 51 ms (focused baseline), stress severity would likely decrease.

### Top feature drivers

- **Heart rate**: Heart rate is 110 bpm (cohort median 72) — elevated HR is linked to higher stress in pilot data.
- **Hr Rolling Mean 3S**: hr_rolling_mean_3s contributes to the stress assessment (toward stress).
- **Sensor confidence**: Sensor confidence contributes to the stress assessment (toward stress).
- **Focus index**: Focus index is 36 (cohort median 85) — lower focus aligns with strained physiology.
- **HRV (RMSSD)**: HRV (RMSSD) is 22 ms (cohort median 60) — lower HRV indicates reduced parasympathetic activity.

### Recommendations

- Take a 2–5 minute paced-breathing break (≈6 breaths/min).
- Reduce cognitive load if possible; defer non-urgent tasks.
- Check posture and wrist-band contact for signal quality.

## focused_row

**Focused physiology · low stress · Neutral emotion**

Assessment: Focused physiology · low stress · Neutral emotion. Primary drivers: Mental load is low (encoded 0).; Stress onset event contributes to the stress assessment (toward calm).; Heart rate is 72 bpm (cohort median 72) — elevated HR is linked to higher stress in pilot data. Key rule: Focus and HRV are in the focused range with low mental load. Suggestion: Maintain current rhythm — vitals support sustained focus. Insight: Vitals are in a stable band — maintaining breathing and posture helps sustain this state.

### Top feature drivers

- **Mental load**: Mental load is low (encoded 0).
- **Stress onset event**: Stress onset event contributes to the stress assessment (toward calm).
- **Heart rate**: Heart rate is 72 bpm (cohort median 72) — elevated HR is linked to higher stress in pilot data.
- **Hr Rolling Mean 3S**: hr_rolling_mean_3s contributes to the stress assessment (toward calm).
- **Calories Active**: calories_active contributes to the stress assessment (toward calm).

### Recommendations

- Maintain current rhythm — vitals support sustained focus.
- Short movement breaks every 45–60 minutes help preserve HRV.

## session

**Focused physiology · low stress · Neutral emotion**

Session summary (149 samples, ~60s): Assessment: Focused physiology · low stress · Neutral emotion. Primary drivers: Mental load is low (encoded 0).; Sensor confidence contributes to the stress assessment (toward calm).; Stress onset event contributes to the stress assessment (toward calm). Key rule: Session mean focus and HRV indicate focused state. Suggestion: Maintain current rhythm — vitals support sustained focus. Insight: Vitals are in a stable band — maintaining breathing and posture helps sustain this state.

### Top feature drivers

- **Mental load**: Mental load is low (encoded 0).
- **Sensor confidence**: Sensor confidence contributes to the stress assessment (toward calm).
- **Stress onset event**: Stress onset event contributes to the stress assessment (toward calm).
- **Heart rate**: Heart rate is 72 bpm (cohort median 72) — elevated HR is linked to higher stress in pilot data.
- **Focus index**: Focus index is 85 (cohort median 85) — lower focus aligns with strained physiology.

### Recommendations

- Maintain current rhythm — vitals support sustained focus.
- Short movement breaks every 45–60 minutes help preserve HRV.
