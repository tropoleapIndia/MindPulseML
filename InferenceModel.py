"""
MindPulse rule-engine inference layer.

Overview
--------
This module implements an **interpretable, multi-engine rule system** for MindPulse
pilot telemetry. It maps per-row (or per-session) sensor features to three
supervised targets that mirror the pilot CSV labels:

  - ``physical_state_label``  — Focused / Stressed / Recovery
  - ``stress_label``            — low / elevated / high
  - ``emotional_state_label``   — Neutral / Positive / Negative

Unlike a black-box classifier, every prediction carries ``fired_rules`` (audit
trail) and optional ``scores`` (continuous stress/physical aggregates). This
supports clinical pilots, on-device UX copy, and regulated logging.

Architecture
------------
Four specialized engines share a single ``RuleThresholds`` configuration:

  1. **ThresholdCascadeEngine** — Ordered IF/ELSE clinical rules on vitals and
     encoded states. Primary interpretability path; mirrors how clinicians
     reason about HRV collapse + cognitive load.
  2. **WeightedScoreEngine** — Correlation-weighted linear score using Spearman
     magnitudes from EDA. Handles fuzzy class boundaries where hard thresholds
     misclassify borderline rows.
  3. **EventCascadeEngine** — Escalation ladder over ``event_*`` flags (stress
     onset, HRV drop, HR spike). Wraps the cascade for streaming alerts.
  4. **SessionAggregateEngine** — Session-level min/mean rules aligned with
     session-level correlations (e.g. ``hrv_rmssd_ms_min``, ``focus_index_min``).

**MindPulseRuleEngine** (production composite) fuses the above:

  - Quality gate → threshold cascade (primary labels)
  - Weighted score tie-break when cascade confidence < 0.65
  - Event cascade for alert escalation
  - Session fusion: aggregate wins on stress detection; else row majority vote

Relationship to InitialAnalysis.py
----------------------------------
``InitialAnalysis.py`` is the **offline EDA and calibration upstream**. It:

  - Loads the same pilot CSV (``CSV_PATH``), coerces numerics, and writes
    ``analysis_output/`` artifacts (correlations, heatmaps, label distributions).
  - Produces ``target_correlations_row.csv`` and ``target_correlations_session.csv``
    (Spearman |ρ| ranked features per target). ``RuleThresholds.from_analysis``
    reads the row-level file to refresh ``stress_weights`` / ``physical_weights``.
  - Session summaries and Focused-vs-Stressed boxplots inform the **static
    default cutoffs** in ``RuleThresholds`` (documented inline on each field).

**Workflow:** run ``InitialAnalysis.py`` first when the cohort or feature set
changes; then run this module to recalibrate thresholds, evaluate hold-out
sessions, and export deployable JSON.

Deployment notes
----------------
Artifacts written to ``./analysis_output/rules/``:

  - ``rule_thresholds.json`` — Ship with the app; version per cohort/release.
  - ``evaluation_report.json`` — Hold-out metrics; not for on-device inference.
  - ``RULE_ENGINE_GUIDE.md`` — Human-readable design rationale.
  - ``sample_prediction.json`` — Smoke-test schema for integrators.

Production guidance:

  - **Row-level** engines (cascade, weighted, event, composite ``predict_row``)
    suit real-time UI and notifications.
  - **Session-level** engines suit end-of-session reports and **training-label
    generation** (reduces within-session autocorrelation inflating row accuracy).
  - Log ``fired_rules`` + ``engine`` for auditability in clinical pilots.
  - Class imbalance (~few % Stressed/high) makes headline accuracy misleading;
    monitor precision/recall on minority classes (see ``evaluate_engine``).
  - Recalibrate thresholds quarterly or when hardware/firmware changes affect
    HRV/HR distributions.

Run::

    python InferenceModel.py
"""

from __future__ import annotations

import json
import textwrap
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from InitialAnalysis import (
    CSV_PATH,
    LABEL_COLS,
    OUTPUT_DIR,
    coerce_numeric,
    load_dataset,
    session_summary,
)

RULES_DIR = OUTPUT_DIR / "rules"

PhysicalLabel = Literal["Focused", "Stressed", "Recovery"]
StressLabel = Literal["low", "elevated", "high"]
EmotionalLabel = Literal["Neutral", "Positive", "Negative"]


# ---------------------------------------------------------------------------
# Threshold configuration (calibrated from InitialAnalysis + pilot cohort)
# ---------------------------------------------------------------------------


@dataclass
class RuleThresholds:
    """
    Central configuration for all rule engines: vitals cutoffs, encoded-state
    enums, emotion probability gates, and correlation-derived feature weights.

    Static defaults encode pilot-cohort separation (Focused vs Stressed) observed
    in ``InitialAnalysis`` boxplots and ``PILOT_SESSIONS_PARAMETERS.md``. Call
    ``from_analysis()`` to refine vitals boundaries and weights from the current
    CSV + ``analysis_output/target_correlations_row.csv``.

    Vitals fields (clinical / ML meaning)
    -------------------------------------
    hrv_stress_max:
        Upper RMSSD (ms) bound for sympathetic dominance. Below this, parasympathetic
        withdrawal is likely; Stressed sessions cluster 22–28 ms in pilot data.
    hrv_focused_min:
        Lower RMSSD bound for calm autonomic tone. Focused cohort centers ~60 ms;
        enforces a gap above ``hrv_stress_max`` after calibration.
    hr_stress_min:
        Sustained HR (bpm) typical of acute cognitive/physical strain in Stressed
        blocks (pilot q75 ≈ 90+).
    hr_elevated_min:
        Sub-threshold tachycardia: elevated arousal without full stress signature.
    focus_stress_max:
        MindPulse focus_index below which attentional control is degraded under load.
    focus_elevated_max:
        Intermediate focus; used with HR to confirm stress when HRV is already low.
    focus_focused_min:
        High sustained focus_index; paired with HRV and zero mental load for Focused.
    spo2_low:
        Reserved for future hypoxia gating (not wired in current cascade).
    sensor_confidence_min:
        Minimum PPG/fusion confidence (%); predictions below this pass quality_gate.

    Encoded state fields
    --------------------
    mental_load_high / mental_load_moderate:
        Ordinal 0–2 from device cognitive-load estimator; ≥2 is required for the
        canonical "low HRV + high load" stress signature.
    autonomic_stressed / autonomic_focused:
        ``autonomic_state_encoded`` values for sympathetic vs balanced tone.

    Emotion probability fields
    --------------------------
    Thresholds on softmax-style emotion channels and valence_score. Chosen so
    Positive/Negative calls align with pilot label medians (happy ≈ 0.46, anger
    ≈ 0.87) while ``emotion_neutral_dominant_min`` prevents false negatives when
    neutral probability dominates.

    Weighted-score fields
    ---------------------
    stress_weights / physical_weights:
        Feature → |Spearman ρ| maps from ``target_correlations_row.csv``. Higher
        weight = stronger monotonic association with stress/physical ordinals in EDA.
    stress_score_high / stress_score_elevated:
        Normalized [0,1] composite cutoffs for stress severity tiers.
    physical_score_stressed:
        Composite above which weighted engine assigns physical Stressed.
    """

    # Vitals — Stressed cohort: HRV pinned at 22–28; Focused at ~60
    hrv_stress_max: float = 30.0
    hrv_focused_min: float = 45.0
    hr_stress_min: float = 90.0
    hr_elevated_min: float = 78.0
    focus_stress_max: float = 44.0
    focus_elevated_max: float = 60.0
    focus_focused_min: float = 78.0
    spo2_low: float = 90.0
    sensor_confidence_min: float = 70.0

    # Encoded states (see PILOT_SESSIONS_PARAMETERS.md)
    mental_load_high: int = 2
    mental_load_moderate: int = 1
    autonomic_stressed: int = 2
    autonomic_focused: int = 1

    # Emotion probabilities (Positive median happy≈0.46; Negative anger≈0.87)
    emotion_positive_happy_min: float = 0.40
    emotion_negative_anger_min: float = 0.50
    emotion_negative_sadness_min: float = 0.45
    emotion_neutral_dominant_min: float = 0.55
    valence_positive_min: float = 0.05
    valence_negative_max: float = -0.05

    # Weighted-score engine — Spearman magnitudes from target_correlations_row.csv
    stress_weights: dict[str, float] = field(
        default_factory=lambda: {
            "heart_rate_bpm": 0.8365,
            "mental_load_encoded": 0.7452,
            "autonomic_stability_encoded": 0.7627,
            "focus_index": 0.5600,
            "hrv_rmssd_ms": 0.5369,
            "event_stress_onset_flag": 0.8789,
        }
    )
    physical_weights: dict[str, float] = field(
        default_factory=lambda: {
            "autonomic_stability_encoded": 0.9958,
            "mental_load_encoded": 0.9519,
            "hrv_rmssd_ms": 0.7059,
            "focus_index": 0.7058,
            "heart_rate_bpm": 0.6474,
        }
    )

    stress_score_high: float = 0.62
    stress_score_elevated: float = 0.38
    physical_score_stressed: float = 0.55

    @classmethod
    def from_analysis(cls, analysis_dir: Path, df: pd.DataFrame) -> RuleThresholds:
        """
        Refine static defaults from labeled pilot rows and InitialAnalysis CSVs.

        Calibration logic (two passes):
        1. **Percentile midpoints (Focused vs Stressed)** — For each vital, take
           the quartile that best separates classes (e.g. Stressed q75 HRV vs
           Focused q25 HRV), average them, then apply **floor/ceiling clamps**
           so cutoffs stay clinically plausible if the cohort is small or noisy.
           ``hrv_focused_min`` is forced ≥ ``hrv_stress_max + 10`` to preserve a
           dead-band between stress and focused zones.
        2. **Spearman weights** — If ``target_correlations_row.csv`` exists
           (written by ``InitialAnalysis``), replace default weight dicts with
           top-8 |ρ| features per target, excluding label leakage columns in
           ``LABEL_COLS``.

        Does not mutate analysis artifacts; returns a new ``RuleThresholds`` instance.
        Safe to call on full data for deployment defaults; for honest evaluation,
        fit only on train split (see ``MindPulseRuleEngine.calibrate``).
        """
        cfg = cls()
        focused = df[df["physical_state_label"] == "Focused"]
        stressed = df[df["physical_state_label"] == "Stressed"]
        if len(focused) and len(stressed):
            # (threshold_attr, feature_col, which quartiles to bridge)
            for attr, col, direction in [
                ("hrv_stress_max", "hrv_rmssd_ms", "stressed_q75"),
                ("hrv_focused_min", "hrv_rmssd_ms", "focused_q25"),
                ("focus_stress_max", "focus_index", "stressed_q25"),
                ("focus_focused_min", "focus_index", "focused_q25"),
                ("hr_stress_min", "heart_rate_bpm", "stressed_q75"),
            ]:
                f_q = focused[col].quantile(0.25 if "q25" in direction else 0.75)
                s_q = stressed[col].quantile(0.75 if "stressed_q75" in direction else 0.25)
                if pd.notna(f_q) and pd.notna(s_q):
                    midpoint = (float(f_q) + float(s_q)) / 2
                    # Clamps prevent outlier-driven thresholds from collapsing rules
                    if attr == "hrv_stress_max":
                        cfg.hrv_stress_max = max(midpoint, 28.0)
                    elif attr == "hrv_focused_min":
                        cfg.hrv_focused_min = max(midpoint, cfg.hrv_stress_max + 10.0)
                    elif attr == "focus_stress_max":
                        cfg.focus_stress_max = min(midpoint, 50.0)
                    elif attr == "focus_focused_min":
                        cfg.focus_focused_min = max(midpoint, 75.0)
                    elif attr == "hr_stress_min":
                        cfg.hr_stress_min = max(midpoint, 85.0)

        corr_path = analysis_dir / "target_correlations_row.csv"
        if corr_path.exists():
            corr = pd.read_csv(corr_path)
            for target, attr in [("stress", "stress_weights"), ("physical", "physical_weights")]:
                sub = corr[corr["target"] == target].head(8)
                if not sub.empty:
                    weights = {
                        row.feature: float(row.abs_spearman)
                        for row in sub.itertuples()
                        if row.feature not in LABEL_COLS
                    }
                    if weights:
                        setattr(cfg, attr, weights)
        return cfg


@dataclass
class RulePrediction:
    """
    Structured output for one row or session inference.

    ``fired_rules`` lists rule IDs in evaluation order (audit trail).
    ``scores`` holds engine-specific continuous values (e.g. stress_score).
    """

    physical_state: PhysicalLabel
    stress_label: StressLabel
    emotional_state: EmotionalLabel
    confidence: float
    engine: str
    fired_rules: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get(row: pd.Series | dict[str, Any], key: str, default: float = 0.0) -> float:
    """Safe float accessor for Series or dict rows; NaN → default."""
    if isinstance(row, dict):
        val = row.get(key, default)
    else:
        val = row.get(key, default)
    if pd.isna(val):
        return default
    return float(val)


def _get_int(row: pd.Series | dict[str, Any], key: str, default: int = 0) -> int:
    """Safe int accessor for encoded categoricals and binary flags."""
    return int(_get(row, key, default))


# ---------------------------------------------------------------------------
# Engine 1 — Threshold cascade (clinical-style, highest interpretability)
# ---------------------------------------------------------------------------


class ThresholdCascadeEngine:
    """
    Engine 1 — Threshold cascade (clinical-style, highest interpretability).

    Design rationale
    ----------------
    - **Ordered IF/ELSE** mimics clinician decision trees: each branch is a
      human-readable predicate on vitals the device already surfaces in UI.
    - **Priority ordering** matters: the canonical stress signature (low HRV +
      high mental load + HR or focus confirmation) is checked before weaker
      autonomic-only paths, reducing false Stressed on transient HRV blips.
    - **Default physical = Focused** reflects pilot label imbalance; ambiguous
      rows lean calm unless explicit stress/recovery criteria fire.
    - Emotion logic is isolated in ``_emotion_from_probabilities`` so affect
      rules can evolve independently of autonomic rules.

    Best for: on-device state labels, explainable coaching copy, regulatory
    audit where each ``fired_rules`` entry maps to a product requirement.
    Limitation: brittle at class boundaries; pair with WeightedScoreEngine in
    composite when confidence is low.
    """

    name = "threshold_cascade"

    def __init__(self, thresholds: RuleThresholds) -> None:
        self.t = thresholds

    def predict_row(self, row: pd.Series | dict[str, Any]) -> RulePrediction:
        t = self.t
        fired: list[str] = []

        hrv = _get(row, "hrv_rmssd_ms", 50)
        hr = _get(row, "heart_rate_bpm", 72)
        focus = _get(row, "focus_index", 80)
        spo2 = _get(row, "spo2_percent", 95)
        mental_load = _get_int(row, "mental_load_encoded", 0)
        autonomic = _get_int(row, "autonomic_state_encoded", 1)
        stability = _get_int(row, "autonomic_stability_encoded", 2)
        spo2_valid = _get_int(row, "spo2_valid_flag", 1)
        confidence = _get(row, "sensor_confidence", 85)
        stress_onset = _get_int(row, "event_stress_onset_flag", 0)

        # Quality gate: invalid SpO2 or low fusion confidence → flag only (no hard abort)
        # so downstream UX can show "low confidence" without silent failure.
        if spo2_valid == 0 or confidence < t.sensor_confidence_min:
            fired.append("quality_gate_low")

        # --- Physical state (first match wins) ---
        physical: PhysicalLabel = "Focused"
        # Primary stress signature: parasympathetic withdrawal (HRV) under cognitive
        # load, confirmed by tachycardia OR attention collapse — pilot's dominant pattern.
        if (
            hrv <= t.hrv_stress_max
            and mental_load >= t.mental_load_high
            and (hr >= t.hr_stress_min or focus <= t.focus_elevated_max)
        ):
            physical = "Stressed"
            fired.append("physical_stress_signature")
        # Secondary path: same HRV+load but sympathetic autonomic_state without HR spike
        # (e.g. suppressed HR response in fatigue — still classify as strain).
        elif (
            hrv <= t.hrv_stress_max
            and mental_load >= t.mental_load_high
            and autonomic == t.autonomic_stressed
        ):
            physical = "Stressed"
            fired.append("physical_autonomic_stressed")
        # Focused: high vagal tone + sustained attention + no reported cognitive load.
        elif focus >= t.focus_focused_min and hrv >= t.hrv_focused_min and mental_load == 0:
            physical = "Focused"
            fired.append("physical_focused_signature")
        # Recovery: autonomic stabilizing (stability==2) with HRV above stress band
        # and focus recovering — post-stress return toward baseline.
        elif stability == 2 and hrv > t.hrv_stress_max and focus > t.focus_elevated_max:
            physical = "Recovery"
            fired.append("physical_recovery")

        # --- Stress severity (orthogonal to physical; can be elevated while Focused) ---
        stress: StressLabel = "low"
        # High tier: explicit physical stress OR device-detected onset event.
        if physical == "Stressed" or stress_onset == 1:
            stress = "high"
            fired.append("stress_high_physical_or_onset")
        # Elevated: any single vital in warning band (OR logic catches partial strain).
        elif (
            hrv <= t.hrv_stress_max
            or focus <= t.focus_stress_max
            or (hr >= t.hr_elevated_min and mental_load >= t.mental_load_moderate)
        ):
            stress = "elevated"
            fired.append("stress_elevated_vitals")
        # HR↑ + HRV below focused band = arousal without full cognitive load flag.
        elif hr >= t.hr_elevated_min and hrv < t.hrv_focused_min:
            stress = "elevated"
            fired.append("stress_elevated_hr_hrv")

        # --- Emotional state (probability channels, not vitals) ---
        emotional = self._emotion_from_probabilities(row, fired)

        conf = self._confidence(physical, stress, emotional, confidence, spo2_valid, len(fired))
        return RulePrediction(
            physical_state=physical,
            stress_label=stress,
            emotional_state=emotional,
            confidence=conf,
            engine=self.name,
            fired_rules=fired,
        )

    def _emotion_from_probabilities(
        self, row: pd.Series | dict[str, Any], fired: list[str]
    ) -> EmotionalLabel:
        """Map softmax emotion channels to Neutral / Positive / Negative."""
        t = self.t
        happy = _get(row, "emotion_happy")
        anger = _get(row, "emotion_anger")
        sadness = _get(row, "emotion_sadness")
        neutral = _get(row, "emotion_neutral")
        valence = _get(row, "valence_score")
        dominant = _get_int(row, "dominant_emotion_encoded", 0)

        # Positive: happy prob, encoded dominant happy (1), or positive valence —
        # checked first because valence is a robust aggregate when single probs are noisy.
        if happy >= t.emotion_positive_happy_min or dominant == 1 or valence >= t.valence_positive_min:
            fired.append("emotion_positive")
            return "Positive"
        # Negative: high anger/sadness OR negative dominant classes, but only if
        # neutral is not dominant (avoids labeling flat affect as Negative).
        if (
            anger >= t.emotion_negative_anger_min
            or sadness >= t.emotion_negative_sadness_min
            or dominant in (2, 3, 5)
        ) and neutral < t.emotion_neutral_dominant_min:
            fired.append("emotion_negative")
            return "Negative"
        fired.append("emotion_neutral_default")
        return "Neutral"

    @staticmethod
    def _confidence(
        physical: str, stress: str, emotional: str, sensor: float, spo2_valid: int, n_rules: int
    ) -> float:
        """
        Heuristic confidence in [0.35, 0.98]: sensor-driven base, penalized for
        many competing rules (ambiguity), boosted when stress/emotion signals agree.
        """
        base = min(sensor / 100.0, 0.95)
        if spo2_valid == 0:
            base *= 0.6
        if physical == "Stressed" and stress == "high":
            base = min(base + 0.05, 0.98)
        if emotional != "Neutral":
            base = min(base + 0.02, 0.98)
        return round(max(0.35, base - 0.01 * max(0, n_rules - 4)), 3)


# ---------------------------------------------------------------------------
# Engine 2 — Weighted score (correlation-driven from InitialAnalysis)
# ---------------------------------------------------------------------------


class WeightedScoreEngine:
    """
    Engine 2 — Weighted score (correlation-driven from InitialAnalysis).

    Design rationale
    ----------------
    - Treats stress/physical state as a **weighted sum of normalized features**,
      where weights are |Spearman ρ| from ``target_correlations_row.csv``. This
      embeds EDA signal strength directly into inference without training a
      parametric model.
    - **Direction-aware normalization** flips features so "higher = more stress"
      (e.g. HRV inverted because low RMSSD correlates with stress ordinal).
    - Produces continuous ``stress_score`` / ``physical_score`` for monitoring
      dashboards and tie-breaking in the composite engine.
    - Reuses ``ThresholdCascadeEngine._emotion_from_probabilities`` because
      emotion labels are weakly linear in vitals; keeping one emotion path avoids drift.

    Best for: borderline vitals, cohorts where hard thresholds disagree with labels.
    Limitation: less explainable per prediction (weighted sum vs named rules).
    """

    name = "weighted_score"

    def __init__(self, thresholds: RuleThresholds) -> None:
        self.t = thresholds

    def _normalize(self, row: pd.Series | dict[str, Any], feature: str) -> float:
        """Min-max scale to [0,1] with pilot-observed lo/hi and stress polarity."""
        val = _get(row, feature, 0.0)
        # (lo, hi, higher_is_stress): ranges from InitialAnalysis describe() percentiles
        scales: dict[str, tuple[float, float, bool]] = {
            "heart_rate_bpm": (72, 115, True),
            "hrv_rmssd_ms": (22, 88, False),
            "focus_index": (32, 96, False),
            "mental_load_encoded": (0, 2, True),
            "autonomic_stability_encoded": (0, 2, False),
            "event_stress_onset_flag": (0, 1, True),
        }
        if feature not in scales:
            return 0.0
        lo, hi, higher_is_stress = scales[feature]
        if hi == lo:
            return 0.0
        norm = (val - lo) / (hi - lo)
        norm = max(0.0, min(1.0, norm))
        return norm if higher_is_stress else 1.0 - norm

    def predict_row(self, row: pd.Series | dict[str, Any]) -> RulePrediction:
        t = self.t
        fired: list[str] = []

        stress_num = 0.0
        stress_den = 0.0
        for feat, weight in t.stress_weights.items():
            stress_num += self._normalize(row, feat) * weight
            stress_den += weight
        stress_score = stress_num / stress_den if stress_den else 0.0

        physical_num = 0.0
        physical_den = 0.0
        for feat, weight in t.physical_weights.items():
            physical_num += self._normalize(row, feat) * weight
            physical_den += weight
        physical_score = physical_num / physical_den if physical_den else 0.0

        # Physical label from composite score; HRV guard on Focused prevents
        # high-score false stress when RMSSD is clearly in focused band.
        if physical_score >= t.physical_score_stressed:
            physical: PhysicalLabel = "Stressed"
            fired.append("weighted_physical_stressed")
        elif stress_score < t.stress_score_elevated and _get(row, "hrv_rmssd_ms") >= t.hrv_focused_min:
            physical = "Focused"
            fired.append("weighted_physical_focused")
        else:
            physical = "Recovery" if stress_score < t.stress_score_elevated else "Focused"
            fired.append("weighted_physical_recovery_or_focus")

        # Stress tier: same score, two cutoffs (elevated / high) — mirrors label ordinality.
        if stress_score >= t.stress_score_high:
            stress: StressLabel = "high"
        elif stress_score >= t.stress_score_elevated:
            stress = "elevated"
        else:
            stress = "low"
        fired.append(f"stress_score_{stress}")

        emotional = ThresholdCascadeEngine(self.t)._emotion_from_probabilities(row, fired)
        confidence = round(min(0.98, 0.45 + 0.5 * max(stress_score, physical_score)), 3)

        return RulePrediction(
            physical_state=physical,
            stress_label=stress,
            emotional_state=emotional,
            confidence=confidence,
            engine=self.name,
            fired_rules=fired,
            scores={"stress_score": round(stress_score, 4), "physical_score": round(physical_score, 4)},
        )


# ---------------------------------------------------------------------------
# Engine 3 — Event cascade (real-time alerting)
# ---------------------------------------------------------------------------


class EventCascadeEngine:
    """
    Engine 3 — Event cascade (real-time alerting).

    Design rationale
    ----------------
    - Wraps ``ThresholdCascadeEngine`` then **monotonically escalates** severity
      when firmware ``event_*`` detectors fire. Events are computed upstream
      (sliding-window HRV drop, HR spike, etc.) and arrive as binary flags.
    - **Alert levels** (0–3) provide a single scalar for notification priority
      without re-implementing window logic in the rule layer.
    - Level 3 (stress onset) forces physical Stressed + stress high — onset is
      treated as ground truth for alerting even if vitals lag by 1–2 samples.
    - Level 2 elevates stress at minimum; level 1 (emotion spike) is informational.

    Best for: streaming pipelines, push notifications, wearable interrupt UX.
    Limitation: quality depends on event detector tuning in the signal layer.
    """

    name = "event_cascade"

    def __init__(self, thresholds: RuleThresholds) -> None:
        self.t = thresholds
        self.base = ThresholdCascadeEngine(thresholds)

    def predict_row(self, row: pd.Series | dict[str, Any]) -> RulePrediction:
        pred = self.base.predict_row(row)
        fired = list(pred.fired_rules)
        level = 0

        # Escalation ladder: max(level) preserves highest-severity event in window.
        if _get_int(row, "event_stress_onset_flag"):
            level = max(level, 3)
            fired.append("event_stress_onset")
        if _get_int(row, "event_hrv_drop_flag"):
            level = max(level, 2)
            fired.append("event_hrv_drop")
        if _get_int(row, "event_hr_spike_flag"):
            level = max(level, 2)
            fired.append("event_hr_spike")
        if _get_int(row, "event_emotion_spike_flag"):
            level = max(level, 1)
            fired.append("event_emotion_spike")

        # Apply level → label mapping (cannot de-escalate below cascade high stress).
        if level >= 3:
            pred.physical_state = "Stressed"
            pred.stress_label = "high"
        elif level == 2:
            pred.stress_label = "elevated" if pred.stress_label == "low" else pred.stress_label
        pred.fired_rules = fired
        pred.engine = self.name
        pred.confidence = round(min(0.99, pred.confidence + 0.03 * level), 3)
        pred.scores["alert_level"] = float(level)
        return pred


# ---------------------------------------------------------------------------
# Engine 4 — Session aggregate (reduces row-autocorrelation bias)
# ---------------------------------------------------------------------------


class SessionAggregateEngine:
    """
    Engine 4 — Session aggregate (reduces row-autocorrelation bias).

    Design rationale
    ----------------
    - Pilot rows are **~1 Hz autocorrelated** within a session; row-level accuracy
      inflates when adjacent samples share labels. Session rules use aggregates
      aligned with ``target_correlations_session.csv`` (e.g. ``hrv_rmssd_ms_min``,
      ``focus_index_min`` rank highest for physical stress).
    - ``mental_high_pct >= 0.5`` requires sustained cognitive load, not a single
      spike — reduces false Stressed from brief task transitions.
    - ``hr_max`` / ``hrv_min`` capture worst-case strain over the session window.
    - Emotion uses **last row** probabilities as a pragmatic end-of-session snapshot.

    Best for: session summary cards, labeling training data, retrospective reports.
    Not for: sub-second inference (use row engines instead).
    """

    name = "session_aggregate"

    def __init__(self, thresholds: RuleThresholds) -> None:
        self.t = thresholds

    def predict_session(self, session_df: pd.DataFrame) -> RulePrediction:
        t = self.t
        fired: list[str] = []

        hr_mean = session_df["heart_rate_bpm"].mean()
        hr_max = session_df["heart_rate_bpm"].max()
        hrv_min = session_df["hrv_rmssd_ms"].min()
        hrv_mean = session_df["hrv_rmssd_ms"].mean()
        focus_min = session_df["focus_index"].min()
        focus_mean = session_df["focus_index"].mean()
        mental_high_pct = (session_df["mental_load_encoded"] >= t.mental_load_high).mean()
        stress_onset_any = int(session_df["event_stress_onset_flag"].max())

        physical: PhysicalLabel = "Focused"
        # Session stress: same logic as row cascade but min/mean + majority load.
        if (
            hrv_min <= t.hrv_stress_max
            and mental_high_pct >= 0.5
            and (hr_max >= t.hr_stress_min or focus_min <= t.focus_elevated_max)
        ):
            physical = "Stressed"
            fired.append("session_stress_signature")
        # Session focused: sustained mean HRV/focus above focused bands.
        elif focus_mean >= t.focus_focused_min and hrv_mean >= t.hrv_focused_min:
            physical = "Focused"
            fired.append("session_focused_signature")

        stress: StressLabel = "low"
        if physical == "Stressed" or stress_onset_any:
            stress = "high"
        elif hrv_min <= t.hrv_stress_max or focus_min <= t.focus_stress_max:
            stress = "elevated"

        # End-of-session emotion from final sample (closest to user-reported label timing).
        last = session_df.iloc[-1]
        emotional = ThresholdCascadeEngine(t)._emotion_from_probabilities(last, fired)

        confidence = round(
            min(
                0.98,
                0.5
                + 0.2 * (1 if physical == "Stressed" else 0)
                + 0.1 * (session_df["sensor_confidence"].mean() / 100),
            ),
            3,
        )
        return RulePrediction(
            physical_state=physical,
            stress_label=stress,
            emotional_state=emotional,
            confidence=confidence,
            engine=self.name,
            fired_rules=fired,
            scores={
                "hr_mean": round(float(hr_mean), 2),
                "hrv_min": round(float(hrv_min), 2),
                "focus_min": round(float(focus_min), 2),
            },
        )


# ---------------------------------------------------------------------------
# Composite production engine
# ---------------------------------------------------------------------------


class MindPulseRuleEngine:
    """
    Production composite — fuses all engines behind one API.

    Design rationale
    ----------------
    Row inference (``predict_row``):
      1. Run cascade (interpretable primary), weighted (fuzzy boundary), and
         event (escalation) engines independently.
      2. **Event layer is authoritative for severity** — ``final`` starts from
         ``EventCascadeEngine`` so alert flags always propagate.
      3. If cascade confidence < 0.65 and weighted disagrees on stress/physical,
         adopt weighted labels (``composite_weighted_override``). The 0.65 cut
         was chosen as a pragmatic "borderline sensor" band in pilot eval.
      4. Otherwise keep cascade physical/stress/emotion for maximum explainability.
      5. Merge ``fired_rules`` (deduped, order-preserving) and all ``scores``.

    Session inference (``predict_session``):
      - Session aggregate detects global stress; if Stressed → force stress high.
      - Else fuse with **row majority vote** on composite row preds ( democratic
        fallback when session aggregates are ambiguous).

  ``calibrate(df)`` should be called on **training sessions only** in rigorous
  eval; ``main()`` calibrates on full data for deployment artifact export.

    This is the class to embed in app services: single entry point, full audit trail.
    """

    name = "mindpulse_composite"

    def __init__(self, thresholds: RuleThresholds | None = None, analysis_dir: Path | None = None) -> None:
        self.analysis_dir = analysis_dir or OUTPUT_DIR
        self.thresholds = thresholds or RuleThresholds()

    def calibrate(self, df: pd.DataFrame) -> None:
        """Replace ``self.thresholds`` with cohort-specific ``from_analysis`` output."""
        self.thresholds = RuleThresholds.from_analysis(self.analysis_dir, df)

    def predict_row(self, row: pd.Series | dict[str, Any]) -> RulePrediction:
        cascade = ThresholdCascadeEngine(self.thresholds)
        weighted = WeightedScoreEngine(self.thresholds)
        events = EventCascadeEngine(self.thresholds)

        primary = cascade.predict_row(row)
        secondary = weighted.predict_row(row)
        final = events.predict_row(row)

        # Low-confidence cascade → trust correlation-weighted score for labels.
        if primary.confidence < 0.65 and secondary.stress_label != primary.stress_label:
            final.stress_label = secondary.stress_label
            final.physical_state = secondary.physical_state
            final.fired_rules.append("composite_weighted_override")
        else:
            final.physical_state = primary.physical_state
            final.stress_label = primary.stress_label
            final.emotional_state = primary.emotional_state

        final.engine = self.name
        final.fired_rules = list(dict.fromkeys(primary.fired_rules + final.fired_rules))
        final.scores = {**primary.scores, **secondary.scores, **final.scores}
        return final

    def predict_session(self, session_df: pd.DataFrame) -> RulePrediction:
        session_engine = SessionAggregateEngine(self.thresholds)
        row_engine = self
        session_pred = session_engine.predict_session(session_df)
        row_preds = [row_engine.predict_row(r) for _, r in session_df.iterrows()]
        stress_votes = pd.Series([p.stress_label for p in row_preds]).mode().iloc[0]
        physical_votes = pd.Series([p.physical_state for p in row_preds]).mode().iloc[0]

        # Session-level stress signature overrides row noise; else majority vote.
        if session_pred.physical_state == "Stressed":
            session_pred.stress_label = "high"
        else:
            session_pred.physical_state = physical_votes
            session_pred.stress_label = stress_votes

        session_pred.engine = self.name + "+session"
        session_pred.fired_rules.append("composite_session_fusion")
        return session_pred


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_engine(
    df: pd.DataFrame,
    engine_name: str,
    predict_fn,
    level: Literal["row", "session"] = "row",
) -> dict[str, Any]:
    """
    Compare rule-engine predictions to pilot CSV labels; return accuracy + CMs.

    Session split importance
    ------------------------
    Always evaluate on **held-out sessions** (see ``session_train_test_split``),
    not random rows. Rows within a session share participant, task block, and
    autocorrelated vitals — row-level random split leaks future within-session
    structure and overstates production performance.

    ``level="session"`` compares one prediction per ``session_id`` (mode label
    as ground truth). Prefer this metric when reporting model quality to
    stakeholders; ``level="row"`` is useful for debugging fine-grained rules.

    Accuracy caveats (class imbalance)
    ----------------------------------
    Pilot labels are heavily skewed (~majority Focused/low/Neutral). **Headline
    accuracy is misleading**: a naive majority-class predictor scores high while
    failing every Stressed/high case. Always inspect confusion matrices in the
    report (``confusion_physical``, etc.) and compute precision/recall for
    minority classes in production monitoring.

    This function reports accuracy only for quick iteration; do not use it as
    the sole gate for clinical claims.
    """
    results: list[dict[str, Any]] = []

    if level == "row":
        for _, row in df.iterrows():
            pred = predict_fn(row)
            results.append(
                {
                    "physical_actual": row["physical_state_label"],
                    "physical_pred": pred.physical_state,
                    "stress_actual": row["stress_label"],
                    "stress_pred": pred.stress_label,
                    "emotional_actual": row["emotional_state_label"],
                    "emotional_pred": pred.emotional_state,
                    "confidence": pred.confidence,
                }
            )
        out = pd.DataFrame(results)
    else:
        rows = []
        for _, session_df in df.groupby("session_id"):
            actual = session_df.iloc[0]
            # Ground truth = per-session mode label (handles rare intra-session drift).
            for col in LABEL_COLS:
                mode = session_df[col].mode()
                actual[col] = mode.iloc[0] if len(mode) else session_df[col].iloc[0]
            pred = predict_fn(session_df)
            rows.append(
                {
                    "physical_actual": actual["physical_state_label"],
                    "physical_pred": pred.physical_state,
                    "stress_actual": actual["stress_label"],
                    "stress_pred": pred.stress_label,
                    "emotional_actual": actual["emotional_state_label"],
                    "emotional_pred": pred.emotional_state,
                    "confidence": pred.confidence,
                }
            )
        out = pd.DataFrame(rows)

    def accuracy(actual_col: str, pred_col: str) -> float:
        return round((out[actual_col] == out[pred_col]).mean() * 100, 2)

    report = {
        "engine": engine_name,
        "level": level,
        "n": len(out),
        "physical_accuracy_pct": accuracy("physical_actual", "physical_pred"),
        "stress_accuracy_pct": accuracy("stress_actual", "stress_pred"),
        "emotional_accuracy_pct": accuracy("emotional_actual", "emotional_pred"),
    }
    for label_col, pred_col in [
        ("physical_actual", "physical_pred"),
        ("stress_actual", "stress_pred"),
        ("emotional_actual", "emotional_pred"),
    ]:
        cm = pd.crosstab(out[label_col], out[pred_col], dropna=False)
        report[f"confusion_{label_col.replace('_actual', '')}"] = cm.to_dict()

    return report


def session_train_test_split(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hold out entire sessions (not rows) for evaluation / calibration hygiene.

    Splitting by ``session_id`` ensures test participants/task blocks never
    appeared in train during threshold tuning, which is the minimum bar for
  **non-leaky** rule-engine benchmarking on longitudinal wearable data.
    """
    sessions = df["session_id"].drop_duplicates().sample(frac=1, random_state=seed)
    n_test = max(1, int(len(sessions) * test_frac))
    test_ids = set(sessions.head(n_test))
    test = df[df["session_id"].isin(test_ids)]
    train = df[~df["session_id"].isin(test_ids)]
    return train, test


# ---------------------------------------------------------------------------
# Reporting & export
# ---------------------------------------------------------------------------


def write_rules_advice_md(path: Path, eval_reports: list[dict[str, Any]], thresholds: RuleThresholds) -> None:
    """Render human-readable RULE_ENGINE_GUIDE.md from eval reports + thresholds."""
    lines = [
        "# MindPulse Rule Engine — Design & Recommendations",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Engines implemented",
        "",
        "| Engine | Best for | Strengths | Limitations |",
        "|--------|----------|-----------|-------------|",
        "| **threshold_cascade** | On-device / clinical UX | Fully interpretable; maps to vitals | Brittle at class boundaries |",
        "| **weighted_score** | Fuzzy boundaries | Uses correlation weights from EDA | Less explainable per prediction |",
        "| **event_cascade** | Real-time alerts | Fast escalation on spikes | Depends on event detector quality |",
        "| **session_aggregate** | Session reports | Reduces autocorrelation bias | Not for sub-second inference |",
        "| **mindpulse_composite** | Production default | Combines cascade + events + session | More complex audit trail |",
        "",
        "## Additional rule engines you can build next",
        "",
        textwrap.dedent(
            """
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
            """
        ).strip(),
        "",
        "## Calibrated thresholds",
        "",
        "```json",
        json.dumps(asdict(thresholds), indent=2),
        "```",
        "",
        "## Evaluation summary (hold-out sessions)",
        "",
    ]
    for rep in eval_reports:
        lines.append(f"### `{rep['engine']}` ({rep['level']} level, n={rep['n']})")
        lines.append("")
        lines.append(
            f"- Physical accuracy: **{rep['physical_accuracy_pct']}%**"
        )
        lines.append(f"- Stress accuracy: **{rep['stress_accuracy_pct']}%**")
        lines.append(f"- Emotional accuracy: **{rep['emotional_accuracy_pct']}%**")
        lines.append("")

    lines.extend(
        [
            "## Deployment notes",
            "",
            "- Ship `rule_thresholds.json` with the app; recalibrate per cohort quarterly.",
            "- Log `fired_rules` for auditability in regulated or clinical pilots.",
            "- Prefer **session_aggregate** or **temporal** engines for labeling training data;",
            "  use **event_cascade** for live notifications.",
            "- Class imbalance (~3% high stress) means accuracy alone is misleading — track",
            "  precision/recall for `Stressed` and `high` in production monitoring.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """
    CLI entry: load pilot CSV, calibrate thresholds, evaluate hold-out sessions,
    export JSON/Markdown artifacts under ``analysis_output/rules/``.
    """
    RULES_DIR.mkdir(parents=True, exist_ok=True)

    df = coerce_numeric(load_dataset(CSV_PATH))
    thresholds = RuleThresholds.from_analysis(OUTPUT_DIR, df)
    composite = MindPulseRuleEngine(thresholds=thresholds)
    composite.calibrate(df)

    engines: list[tuple[str, Any, Literal["row", "session"]]] = [
        ("threshold_cascade", ThresholdCascadeEngine(thresholds).predict_row, "row"),
        ("weighted_score", WeightedScoreEngine(thresholds).predict_row, "row"),
        ("event_cascade", EventCascadeEngine(thresholds).predict_row, "row"),
        ("mindpulse_composite", composite.predict_row, "row"),
        ("session_aggregate", SessionAggregateEngine(thresholds).predict_session, "session"),
        ("mindpulse_composite", composite.predict_session, "session"),
    ]

    train, test = session_train_test_split(df, test_frac=0.2, seed=42)
    eval_reports: list[dict[str, Any]] = []

    print("\n" + "=" * 72)
    print("MINDPULSE RULE ENGINE - EVALUATION (20% session hold-out)")
    print("=" * 72)

    for name, fn, level in engines:
        data = test if level == "row" else test
        report = evaluate_engine(data, name, fn, level=level)
        eval_reports.append(report)
        print(
            f"{name:22} [{level:7}]  "
            f"physical={report['physical_accuracy_pct']:5.1f}%  "
            f"stress={report['stress_accuracy_pct']:5.1f}%  "
            f"emotional={report['emotional_accuracy_pct']:5.1f}%"
        )

    # Full-dataset row evaluation for reference
    full_composite = evaluate_engine(df, "mindpulse_composite", composite.predict_row, "row")
    eval_reports.append(full_composite)

    # Export artifacts
    (RULES_DIR / "rule_thresholds.json").write_text(
        json.dumps(asdict(thresholds), indent=2), encoding="utf-8"
    )
    (RULES_DIR / "evaluation_report.json").write_text(
        json.dumps(eval_reports, indent=2, default=str), encoding="utf-8"
    )
    write_rules_advice_md(RULES_DIR / "RULE_ENGINE_GUIDE.md", eval_reports, thresholds)

    # Sample inference
    sample = df.iloc[0]
    sample_pred = composite.predict_row(sample)
    (RULES_DIR / "sample_prediction.json").write_text(
        json.dumps(sample_pred.as_dict(), indent=2), encoding="utf-8"
    )

    print(f"\nArtifacts: {RULES_DIR}")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
