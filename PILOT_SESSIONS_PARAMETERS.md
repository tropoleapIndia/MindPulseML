# MindPulse Pilot Sessions — Parameter Reference

Documentation for the columns in `mindpulse-pilot-sessions-2026-06-09.csv`.

---

## Dataset overview

| Property | Value |
|----------|-------|
| **File** | `mindpulse-pilot-sessions-2026-06-09.csv` |
| **Rows** | ~43,289 (one row per time step) |
| **Columns** | 62 |
| **Sessions** | 291 |
| **Participants** | 250+ |
| **Sampling interval** | ~400 ms between rows |
| **Typical session length** | ~149 rows (~60 seconds) |

Each row is a **single observation** at a point in time. Rows sharing the same `session_id` belong to one continuous recording. Features are engineered for machine learning: raw vitals, rolling statistics, lags, emotion probabilities, event flags, and human-readable labels.

**Important for ML:** Always group or split by `session_id` (or `case_id`) so training and test sets do not leak adjacent time steps from the same recording.

---

## Column index

1. [Session & identity](#1-session--identity) (8 columns)
2. [Core vitals](#2-core-vitals) (6 columns)
3. [Temporal HR/HRV features](#3-temporal-hrhv-features) (8 columns)
4. [Signal quality & validity](#4-signal-quality--validity) (4 columns)
5. [Autonomic & cognitive state](#5-autonomic--cognitive-state) (4 columns)
6. [Activity & environment](#6-activity--environment) (3 columns)
7. [Focus / attention](#7-focus--attention) (3 columns)
8. [Emotion probabilities](#8-emotion-probabilities) (7 columns)
9. [Emotion-derived features](#9-emotion-derived-features) (8 columns)
10. [Lag features](#10-lag-features) (6 columns)
11. [Event flags](#11-event-flags) (4 columns)
12. [Target labels](#12-target-labels) (3 columns)

---

## 1. Session & identity

### `session_id`

**Type:** string  
**Example:** `1777133286329_352050`

Unique identifier for one continuous recording session. Typically combines a Unix-style timestamp with a case suffix. Use this as the primary grouping key when aggregating per session or building train/test splits.

---

### `case_id`

**Type:** string (numeric ID)  
**Example:** `352050`

Identifier for the pilot case or run associated with the session. May map to a specific participant visit, scenario, or app recording instance. One case can correspond to one session in this export.

---

### `participant_id`

**Type:** string  
**Example:** `Dr. Niladri`

Human-readable participant name or label. Not guaranteed unique (name variants exist across the dataset). Prefer `session_id` or `case_id` for deduplication.

---

### `timestamp_ms`

**Type:** integer (milliseconds)

Absolute wall-clock time of the sample. Increments by ~400 ms within a session. Useful for aligning sessions to real-world time or merging with external logs.

---

### `relative_time_ms`

**Type:** integer (milliseconds)

Elapsed time since the **start** of the session. The first row of each session is typically `400` ms (not `0`). Step size between rows is ~400 ms.

---

### `time_index`

**Type:** integer (0-based)

Ordinal sample index within the session: `0` for the first row, `1` for the second, and so on. Equivalent to a frame counter. Session length in rows ≈ `max(time_index) + 1`.

---

### `age`

**Type:** integer (years)

Participant age at recording time. Observed range in this export: **6–55** (mean ~21). Static within a session.

---

### `gender_encoded`

**Type:** integer (categorical)

Sex/gender encoded as a small integer:

| Value | Approximate meaning | Notes |
|-------|---------------------|-------|
| `1` | Category A (male) | ~24,691 rows; ages 6–55 |
| `2` | Category B (female) | ~18,598 rows; ages 17–53 |

Exact label mapping (male/female/other) is not defined in the export metadata; treat as categorical and one-hot encode for modeling if needed.

---

## 2. Core vitals

These reflect instantaneous physiological measurements or model-derived estimates from the MindPulse band and telemetry pipeline.

### `heart_rate_bpm`

**Type:** float  
**Unit:** beats per minute (bpm)  
**Observed range:** 72–115

Current heart rate. On the MindPulse band, HR can come directly from BLE (Heart Rate Measurement characteristic or vendor opcodes `0x09` / `0x17`). When not directly available, the app may derive or smooth values from recent samples.

**Interpretation:** Higher HR often correlates with exertion, stress, or arousal; context (activity, emotion) matters.

---

### `hrv_rmssd_ms`

**Type:** float  
**Unit:** milliseconds (ms)  
**Observed range:** 22–88

**Root mean square of successive differences (RMSSD)** — a standard time-domain HRV metric reflecting short-term, beat-to-beat variability driven largely by parasympathetic (vagal) activity.

**Interpretation:** Higher RMSSD generally indicates better autonomic flexibility and recovery; sharp drops can signal stress, fatigue, or poor signal quality. In stressed rows in this dataset, HRV is often pinned low (~22 ms) with elevated HR.

---

### `spo2_percent`

**Type:** float  
**Unit:** percent (%)  
**Typical range:** 85–100 (clamped in app BLE parsing)

Blood oxygen saturation. Measured or estimated from the wearable. Values below ~95% may warrant clinical attention in real-world use; in pilot data, values are often in the high 80s–90s.

---

### `systolic_bp`

**Type:** float  
**Unit:** mmHg

Systolic blood pressure (pressure during heart contraction). May be directly measured or **estimated** from other vitals (e.g., SpO₂, HR) when the band does not provide BP.

---

### `diastolic_bp`

**Type:** float  
**Unit:** mmHg

Diastolic blood pressure (pressure between beats). Same direct vs. estimated behavior as systolic.

---

### `body_temp_c`

**Type:** float  
**Unit:** degrees Celsius (°C)  
**Typical range:** ~36–37.5

Body or skin temperature. Can come from a sensor or be inferred. Small drifts within a session are normal; spikes may reflect environment, exertion, or sensor contact.

---

## 3. Temporal HR/HRV features

Derived from recent history within the session. These capture **dynamics** (rate of change, variability) rather than level alone.

### `hr_delta`

**Type:** float (nullable)  
**Unit:** bpm

Change in `heart_rate_bpm` compared to the **previous row**:

`hr_delta[t] = heart_rate_bpm[t] − heart_rate_bpm[t−1]`

**Missing:** First row of each session (no prior sample). ~291 rows (0.7%) empty.

---

### `hrv_delta`

**Type:** float (nullable)  
**Unit:** ms

Change in `hrv_rmssd_ms` vs. the previous row.

**Missing:** First row of each session.

---

### `hrv_slope`

**Type:** float (nullable)

Estimated slope (rate of change) of HRV over a short recent window — indicates whether HRV is rising, falling, or flat.

**Missing:** First **two** rows of each session (~582 rows, 1.3%).

---

### `hrv_rolling_mean_3s`

**Type:** float  
**Unit:** ms

Mean of `hrv_rmssd_ms` over a rolling window of approximately **3 seconds** (~7–8 samples at 400 ms spacing). Smooths noise and highlights sustained HRV level.

---

### `hrv_rolling_std_3s`

**Type:** float  
**Unit:** ms

Standard deviation of HRV over the same ~3 s window. High values indicate HRV instability; values near 0 indicate flat HRV (common in stressed sessions with fixed HRV ~22).

---

### `hr_rolling_mean_3s`

**Type:** float  
**Unit:** bpm

Mean heart rate over a rolling ~3 s window.

---

### `hr_rolling_std_3s`

**Type:** float  
**Unit:** bpm

Standard deviation of heart rate over a rolling ~3 s window. Captures short-term HR variability (distinct from HRV, which uses beat-to-beat intervals).

---

## 4. Signal quality & validity

### `sensor_confidence`

**Type:** float  
**Scale:** ~0–100 (observed 71–94, mean ~89)

Composite confidence that the current sensor readings are reliable. Incorporates factors such as signal strength, contact quality, and consistency across channels. Higher is better for trusting vitals and derived features.

---

### `signal_quality_index`

**Type:** float (nullable)

Intended as a granular signal-quality metric (e.g., PPG waveform quality). **Fully empty in this export** (100% missing). Exclude from models or impute only if populated in future exports.

---

### `motion_artifact_flag`

**Type:** integer (0 or 1)

Binary flag: `1` if motion artifact was detected (movement corrupting the optical/cardiac signal), `0` otherwise. **All values are `0` in this file** — either no artifacts were detected or the detector did not fire for this cohort.

---

### `spo2_valid_flag`

**Type:** integer (0 or 1)

Binary flag indicating whether the SpO₂ reading passed validity checks (range, stability, sensor rules). ~98.5% of rows are `1`; ~669 rows are `0`. Filter or weight samples by this flag when training SpO₂-sensitive models.

---

## 5. Autonomic & cognitive state

Numeric encodings of composite MindPulse states (aligned with in-app telemetry such as autonomic state, mental load, and stability). In the Android app, similar labels are derived from focus index, HR, and HRV thresholds.

### `autonomic_state_encoded`

**Type:** integer (categorical)

Encoded autonomic regulation / arousal state:

| Value | `physical_state_label` | Meaning |
|-------|------------------------|---------|
| `0` | Recovery, Stressed | Low focus / recovery edge cases |
| `1` | Focused | Regulated, task-ready autonomic profile |
| `2` | Stressed | Elevated stress / sympathetic dominance |

**Counts in export:** 0 → 1,048; 1 → 41,219; 2 → 1,022.

Stressed rows (`2`) often co-occur with low `focus_index` (~36), high HR (~110), and low HRV (~22).

---

### `autonomic_stability_encoded`

**Type:** integer (categorical)

Whether autonomic responses are stable or variable:

| Value | Associated labels | Meaning |
|-------|-------------------|---------|
| `0` | Stressed | Variable / unstable autonomic pattern |
| `2` | Focused, Recovery | Stable autonomic pattern |

In app logic, stability is often `"Variable"` when mental load is High, else `"Stable"`.

---

### `mental_load_encoded`

**Type:** integer (categorical)

Encoded cognitive / physiological load:

| Value | App equivalent | `physical_state_label` |
|-------|----------------|------------------------|
| `0` | Low | Focused |
| `1` | Moderate | Focused, Recovery |
| `2` | High | Stressed |

App derivation (reference): High load when HR ≥ 90 or HRV ≤ 35; Moderate when HR ≥ 78 or HRV ≤ 45; else Low.

---

### `cognitive_readiness_encoded`

**Type:** integer (categorical)

Encoded readiness for cognitive work (e.g., “Ready for focus”, “Recovery advised”). **All rows are `0` in this export** — no variation. The string labels exist in the app (`cognitive_readiness` in telemetry) but were not differentiated in this CSV. Do not use as a predictive target without new data.

---

## 6. Activity & environment

### `calories_active`

**Type:** integer  
**Unit:** kcal (approximate)

Estimated active calories expended, typically cumulative over the day or session context. Increments slowly within sessions as activity is inferred from HR and movement.

---

### `activity_level`

**Type:** float (nullable)

Intended activity intensity index. **Fully empty in this export** (100% missing).

---

### `barometric_pressure`

**Type:** integer  
**Unit:** hPa (hectopascals)  
**Typical value:** ~1013

Ambient barometric pressure, often estimated from device/environment models. Used as context for altitude and weather-related physiology; usually stable within a short session.

---

## 7. Focus / attention

### `focus_index`

**Type:** float  
**Scale:** 0–100 (observed 32–96, mean ~84)

Composite **focus / attention** score. Higher values indicate better sustained attention and cognitive readiness. In app telemetry, focus is derived from vitals (e.g., SpO₂-based formulas) and trends over time.

**Thresholds (app reference):**

| Focus range | Autonomic label |
|-------------|-----------------|
| ≥ 78 | Focused |
| 60–77 | Balanced |
| 44–59 | Strained |
| < 44 | Stressed |

---

### `focus_delta`

**Type:** float (nullable)

Change in `focus_index` vs. the previous row. Positive = improving focus; negative = declining.

**Missing:** First row of each session.

---

### `focus_rolling_mean_3s`

**Type:** float

Mean `focus_index` over a rolling ~3 second window. Smoother than raw focus for trend detection.

---

## 8. Emotion probabilities

Seven columns from a multi-class emotion model. Each value is a **probability** in [0, 1]; the seven probabilities approximately sum to 1.0 per row.

### `emotion_anger`

Probability of anger / irritation.

### `emotion_disgust`

Probability of disgust / aversion.

### `emotion_fear`

Probability of fear / anxiety.

### `emotion_happy`

Probability of happiness / positive affect.

### `emotion_neutral`

Probability of neutral emotional state. Dominant in ~93% of rows (probability ≈ 1.0).

### `emotion_sadness`

Probability of sadness / low mood.

### `emotion_surprise`

Probability of surprise / startle.

**Note:** Early rows in a session often show `emotion_neutral = 1.0` and all others `0.0` until the model receives enough signal to differentiate.

---

## 9. Emotion-derived features

Aggregated metrics computed from the seven emotion probabilities.

### `dominant_emotion_encoded`

**Type:** integer (categorical)

Index of the emotion with the highest probability:

| Code | Dominant emotion |
|------|------------------|
| `0` | Neutral |
| `1` | Happy |
| `2` | Sadness |
| `3` | Anger |
| `4` | *(not observed in this export)* |
| `5` | Disgust |
| `6` | *(fear/surprise not dominant in this export)* |

---

### `emotion_entropy`

**Type:** float

Shannon-style entropy over the emotion distribution. **High** = mixed/uncertain emotions; **low** (~0) = one dominant class (typical when neutral = 1.0).

---

### `emotion_intensity`

**Type:** float

Strength of the dominant emotion (often equals the max of the seven probabilities). Value near 1.0 means a single emotion dominates.

---

### `emotion_variability`

**Type:** float

Measure of how spread out or volatile emotions are across recent samples or within the distribution. Useful for detecting emotional lability.

---

### `negative_emotion_score`

**Type:** float

Combined score from negative-valence emotions (anger, disgust, fear, sadness). Higher = more negative affect.

---

### `positive_emotion_score`

**Type:** float

Combined score from positive-valence emotions (primarily happy). Higher = more positive affect.

---

### `valence_score`

**Type:** float

Overall **pleasant vs. unpleasant** dimension: typically positive emotion minus negative emotion (or similar linear combination). Positive = pleasant; negative = unpleasant; near zero = neutral.

---

### `arousal_proxy`

**Type:** float

Proxy for **activation / energy** level derived from the emotion mix (high-arousal emotions such as anger, fear, surprise contribute more than low-arousal sadness or neutral).

---

## 10. Lag features

Past values included for **sequence models** (RNN, LSTM, temporal CNN) or autoregressive features.

### `lag_hrv_1`, `lag_hrv_2`, `lag_hrv_3`

**Type:** float (nullable)  
**Unit:** ms

`hrv_rmssd_ms` from 1, 2, and 3 time steps ago, respectively.

| Lag | Missing rows (per session start) |
|-----|--------------------------------|
| `lag_hrv_1` | 1st row |
| `lag_hrv_2` | 1st–2nd rows |
| `lag_hrv_3` | 1st–3rd rows |

---

### `lag_emotion_valence_1`, `lag_emotion_valence_2`, `lag_emotion_valence_3`

**Type:** float (nullable)

`valence_score` from 1, 2, and 3 time steps ago. Same missing pattern as HRV lags at session boundaries.

---

## 11. Event flags

Binary (0/1) indicators that a specific **event** was detected at this time step. Useful as auxiliary labels, sample weights, or inputs for event-detection models.

### `event_hrv_drop_flag`

`1` = sudden significant drop in HRV detected. **244 rows** in this export.

---

### `event_hr_spike_flag`

`1` = sudden significant increase in heart rate. **18 rows**.

---

### `event_stress_onset_flag`

`1` = onset of a stress episode (transition into stressed physiology). **1,022 rows** across **7 sessions** — often persists for most of those sessions once triggered.

---

### `event_emotion_spike_flag`

`1` = sharp change in emotional state (large shift in probabilities or valence). **44 rows**.

---

## 12. Target labels

Human-readable labels suitable as **classification targets** or for evaluation. These align with encoded fields above.

### `physical_state_label`

**Type:** string (categorical)

Overall physiological / autonomic state:

| Label | Approx. count | Description |
|-------|---------------|-------------|
| **Focused** | ~41,219 | Regulated vitals, higher focus, stable autonomic profile |
| **Stressed** | ~2,052 | Elevated stress pattern: often low HRV, higher HR, low focus |
| **Recovery** | ~18 | Transitional / recovery-oriented state |

Maps to `autonomic_state_encoded`: Focused ↔ `1`, Stressed ↔ `2`, Recovery ↔ `0` (with some overlap).

---

### `emotional_state_label`

**Type:** string (categorical)

Aggregated emotional tone:

| Label | Approx. count | Description |
|-------|---------------|-------------|
| **Neutral** | ~40,077 | Dominant neutral emotion |
| **Positive** | ~2,791 | Happy-dominant or positive valence |
| **Negative** | ~421 | Anger, sadness, disgust, or negative valence |

---

### `stress_label`

**Type:** string (categorical)

Stress **severity** tier:

| Label | Approx. count | Description |
|-------|---------------|-------------|
| **low** | ~41,972 | Baseline / non-stressed |
| **high** | ~1,266 | Clear stress (mostly with `physical_state_label = Stressed`) |
| **elevated** | ~51 | Mild elevation (often still `Focused` physically) |

---

## Data quality summary

| Column | Issue |
|--------|-------|
| `signal_quality_index` | 100% missing — drop for modeling |
| `activity_level` | 100% missing — drop for modeling |
| `cognitive_readiness_encoded` | No variation (all `0`) — drop or relabel in future exports |
| `hr_delta`, `hrv_delta`, `focus_delta`, `lag_*` | Expected nulls at session start |
| `motion_artifact_flag` | All `0` — no positive cases in this file |

---

## Suggested feature groups for ML

| Role | Columns |
|------|---------|
| **Identifiers (exclude from features)** | `session_id`, `case_id`, `participant_id`, `timestamp_ms` |
| **Time within session** | `relative_time_ms`, `time_index` |
| **Static covariates** | `age`, `gender_encoded` |
| **Vitals** | `heart_rate_bpm`, `hrv_rmssd_ms`, `spo2_percent`, `systolic_bp`, `diastolic_bp`, `body_temp_c` |
| **Temporal vitals** | `hr_delta`, `hrv_delta`, `hrv_slope`, `hrv_rolling_*`, `hr_rolling_*`, `lag_hrv_*` |
| **Quality** | `sensor_confidence`, `spo2_valid_flag` |
| **State encodings** | `autonomic_state_encoded`, `autonomic_stability_encoded`, `mental_load_encoded` |
| **Focus** | `focus_index`, `focus_delta`, `focus_rolling_mean_3s` |
| **Emotion** | `emotion_*`, `dominant_emotion_encoded`, `emotion_entropy`, `emotion_intensity`, `emotion_variability`, `negative_emotion_score`, `positive_emotion_score`, `valence_score`, `arousal_proxy`, `lag_emotion_valence_*` |
| **Events** | `event_*` flags |
| **Targets (examples)** | `physical_state_label`, `emotional_state_label`, `stress_label` |

---

## Related project documentation

- `MindPulsePro-AndroidApp/UI_PARAMETER_MAPPING_92.md` — how app UI parameters map to BLE vs. derived telemetry
- `MindPulsePro-AndroidApp/MindPulseCore/.../MindPulseTelemetryStore.kt` — live derivation of focus, autonomic state, mental load from vitals

---

*Generated for `mindpulse-pilot-sessions-2026-06-09.csv` — MindPulse ML Building folder.*
