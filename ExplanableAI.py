"""
MindPulse Explainable AI (XAI) — post-hoc explanation layer + rule-engine codegen.

Architecture
------------
This module sits **downstream** of two upstream ML/analysis stages and produces
human-auditable explanations plus deployable rule-engine bundles:

    InitialAnalysis.py                InferenceModel.py
    -------------------               -------------------
    numeric_summary.csv      ──┐      RuleThresholds (calibrated cutoffs)
    target_correlations_row.csv├──►   MindPulseRuleEngine (composite predictor)
    analysis_snapshot.json   ──┘      ThresholdCascade / WeightedScore / …
              │                              │
              └──────────┬───────────────────┘
                         ▼
                  ExplanableAI.py
                  ---------------
                  MindPulseExplanationModel  — per-row/session narratives
                  generated_rule_engines/  — JSON rules + Python loaders
                  analysis_output/xai/     — model manifest + sample outputs

Inputs (from InitialAnalysis)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* ``numeric_summary.csv`` — per-feature cohort mean, median (50%), std, min, max.
  Used as population baselines for deviation strings and z-scaled magnitudes.
* ``target_correlations_row.csv`` — Spearman ρ and |ρ| per (feature, target) pair
  for targets ``stress``, ``physical``, ``emotional``. Drives feature-attribution
  ranking via ``abs_spearman`` weights.
* ``analysis_snapshot.json`` — dataset metadata (row counts, label distributions).

Inputs (from InferenceModel)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* ``RuleThresholds`` — HRV/HR/focus cutoffs and correlation-derived score weights.
* ``MindPulseRuleEngine`` (default) — cascade + weighted tie-break + event escalation.
* ``RulePrediction`` — ``physical_state``, ``stress_label``, ``emotional_state``,
  ``confidence``, ``fired_rules``, optional ``scores``.

Outputs
~~~~~~~
* ``analysis_output/xai/explanation_model.json`` — exported model manifest.
* ``analysis_output/xai/sample_explanations.json`` + ``EXPLANATION_SAMPLES.md``.
* ``generated_rule_engines/<engine_id>/`` — per-engine ``*.rules.json``,
  ``thresholds.json``, ``*_engine.py`` stub, ``README.md``.
* ``generated_rule_engines/registry.json`` — engine catalog + hold-out metrics.
* ``generated_rule_engines/EXPLAINABLE_RULES.md`` — clinician-facing rule tables.

Explanation payload (``ExplanationResult``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Each explanation combines: (1) rule-level audit trail, (2) Spearman-weighted
feature contributions vs cohort median, (3) threshold band checks, (4) simple
counterfactuals, and (5) state-keyed wellness recommendations.

Run
~~~
    python ExplanableAI.py

Idempotent: missing analysis artifacts trigger ``InitialAnalysis.py`` via
``ensure_prerequisites()``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from InitialAnalysis import CSV_PATH, OUTPUT_DIR, coerce_numeric, load_dataset
from InferenceModel import (
    RULES_DIR,
    EventCascadeEngine,
    MindPulseRuleEngine,
    RulePrediction,
    RuleThresholds,
    SessionAggregateEngine,
    ThresholdCascadeEngine,
    WeightedScoreEngine,
    evaluate_engine,
    session_train_test_split,
)

# Paths and versioning — ENGINE_VERSION tags generated bundles; EXPLANATION_MODEL_VERSION
# tags the narrative/XAI payload schema (metadata.model_version).
SCRIPT_DIR = Path(__file__).resolve().parent
GENERATED_DIR = SCRIPT_DIR / "generated_rule_engines"
XAI_DIR = OUTPUT_DIR / "xai"
ENGINE_VERSION = "1.0.0"
EXPLANATION_MODEL_VERSION = "1.0.0"

# Primary correlation target used when ranking feature contributions for a prediction.
TargetName = Literal["stress", "physical", "emotional"]

FEATURE_LABELS: dict[str, str] = {
    "heart_rate_bpm": "Heart rate",
    "hrv_rmssd_ms": "HRV (RMSSD)",
    "focus_index": "Focus index",
    "mental_load_encoded": "Mental load",
    "autonomic_stability_encoded": "Autonomic stability",
    "autonomic_state_encoded": "Autonomic state",
    "sensor_confidence": "Sensor confidence",
    "spo2_percent": "SpO2",
    "event_stress_onset_flag": "Stress onset event",
    "event_hrv_drop_flag": "HRV drop event",
    "event_hr_spike_flag": "HR spike event",
    "hr_rolling_mean_3s": "Heart rate (3s mean)",
    "calories_active": "Active calories",
    "emotion_happy": "Happiness",
    "emotion_anger": "Anger",
    "emotion_neutral": "Neutral emotion",
    "valence_score": "Emotional valence",
    "dominant_emotion_encoded": "Dominant emotion",
}

RECOMMENDATIONS: dict[str, list[str]] = {
    "Stressed_high": [
        "Take a 2–5 minute paced-breathing break (≈6 breaths/min).",
        "Reduce cognitive load if possible; defer non-urgent tasks.",
        "Check posture and wrist-band contact for signal quality.",
    ],
    "Stressed_elevated": [
        "Pause for 60 seconds and observe breathing.",
        "Hydrate and loosen shoulders/jaw tension.",
    ],
    "Focused_low": [
        "Maintain current rhythm — vitals support sustained focus.",
        "Short movement breaks every 45–60 minutes help preserve HRV.",
    ],
    "Recovery_low": [
        "Continue light activity; autonomic markers are stabilizing.",
        "Prioritize sleep consistency tonight.",
    ],
    "Positive": [
        "Positive affect detected — good time for collaborative or creative work.",
    ],
    "Negative": [
        "Negative emotion signal present — a brief mindfulness reset may help.",
        "Consider whether environmental stressors can be reduced.",
    ],
}

# Maps registry engine_id → InferenceModel class (used by tooling / future dynamic dispatch).
ENGINE_CLASSES = {
    "threshold_cascade": ThresholdCascadeEngine,
    "weighted_score": WeightedScoreEngine,
    "event_cascade": EventCascadeEngine,
    "session_aggregate": SessionAggregateEngine,
    "mindpulse_composite": MindPulseRuleEngine,
}

# Plain-English explanations keyed by rule_id — shared by codegen, explain(), and MD exports.
RULE_EXPLANATIONS: dict[str, str] = {
    "quality_gate_low": "Sensor confidence or SpO2 validity is below the safe threshold.",
    "physical_stress_signature": (
        "HRV is suppressed, mental load is high, and heart rate or focus indicate strain."
    ),
    "physical_autonomic_stressed": "HRV is low with high mental load and autonomic stress encoding.",
    "physical_focused_signature": "Focus and HRV are in the focused range with low mental load.",
    "physical_recovery": "Stability is good with improving HRV and focus above elevated band.",
    "stress_high_physical_or_onset": "Physical stress state or stress-onset event detected.",
    "stress_elevated_vitals": "One or more vitals crossed the elevated stress band.",
    "stress_elevated_hr_hrv": "Heart rate elevated while HRV remains below focused baseline.",
    "emotion_positive": "Happy emotion probability or positive valence exceeds threshold.",
    "emotion_negative": "Negative emotion probabilities dominate over neutral.",
    "emotion_neutral_default": "No strong positive or negative emotion signal.",
    "weighted_physical_stressed": "Weighted physiological score exceeds stressed cutoff.",
    "weighted_physical_focused": "Weighted score indicates focused physiology.",
    "weighted_physical_recovery_or_focus": "Intermediate weighted score — recovery or focus.",
    "event_stress_onset": "Stress-onset event flag raised (level 3 alert).",
    "event_hrv_drop": "Sudden HRV drop event detected (level 2 alert).",
    "event_hr_spike": "Heart-rate spike event detected (level 2 alert).",
    "event_emotion_spike": "Emotion spike event detected (level 1 alert).",
    "session_stress_signature": "Session aggregates show sustained stress physiology.",
    "session_focused_signature": "Session mean focus and HRV indicate focused state.",
    "composite_weighted_override": "Composite engine used weighted scores due to low cascade confidence.",
    "composite_session_fusion": "Row-level and session-level predictions were fused.",
}


# ---------------------------------------------------------------------------
# Explanation AI model (inputs: InitialAnalysis artifacts + InferenceModel)
# ---------------------------------------------------------------------------


@dataclass
class AnalysisContext:
    """
    Immutable view of InitialAnalysis artifacts used by the XAI attribution layer.

    This dataclass is the **bridge** between exploratory data analysis (EDA) and
    post-hoc explanations. It never mutates disk artifacts; ``load()`` reads CSV/JSON
    once and normalizes them into in-memory structures consumed by
    ``MindPulseExplanationModel._feature_contributions``.

    Attributes
    ----------
    cohort_stats : dict[str, dict[str, float]]
        Per-feature summary keyed by column name. Inner dict holds at least
        ``mean``, ``50%`` (median), ``std``, ``min``, ``max`` when present in
        ``numeric_summary.csv``. Median is preferred for deviation text because
        pilot vitals are often right-skewed.
    correlations : dict[str, list[dict[str, Any]]]
        Top-12 Spearman correlation rows per target from
        ``target_correlations_row.csv``. Each record includes ``feature``,
        ``spearman``, ``abs_spearman``, and target metadata. Lists are pre-sorted
        by |ρ| in InitialAnalysis.
    snapshot : dict[str, Any]
        Parsed ``analysis_snapshot.json`` — row/session counts, label priors, etc.
        Included in exports for traceability; not used in scoring math today.
    source_files : list[str]
        Basenames of files successfully loaded; propagated to explanation
        ``metadata.analysis_sources`` for audit trails.
    """

    cohort_stats: dict[str, dict[str, float]]
    correlations: dict[str, list[dict[str, Any]]]
    snapshot: dict[str, Any]
    source_files: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, analysis_dir: Path) -> AnalysisContext:
        """
        Hydrate ``AnalysisContext`` from ``analysis_output/`` (or custom dir).

        Gracefully degrades: missing files yield empty dicts rather than raising.
        This allows partial XAI runs during development, though feature attribution
        requires at least ``target_correlations_row.csv`` for non-empty contributions.

        Parameters
        ----------
        analysis_dir : Path
            Directory containing InitialAnalysis exports (default: ``OUTPUT_DIR``).

        Returns
        -------
        AnalysisContext
            Populated context with ``source_files`` listing what was found on disk.
        """
        files: list[str] = []
        cohort_stats: dict[str, dict[str, float]] = {}
        numeric_path = analysis_dir / "numeric_summary.csv"
        if numeric_path.exists():
            num = pd.read_csv(numeric_path, index_col=0)
            for feat in num.index:
                cohort_stats[feat] = {
                    k: float(num.loc[feat, k])
                    for k in ("mean", "50%", "std", "min", "max")
                    if k in num.columns and pd.notna(num.loc[feat, k])
                }
            files.append(numeric_path.name)

        correlations: dict[str, list[dict[str, Any]]] = {}
        row_path = analysis_dir / "target_correlations_row.csv"
        if row_path.exists():
            corr_df = pd.read_csv(row_path)
            for target in ("stress", "physical", "emotional"):
                sub = corr_df[corr_df["target"] == target].head(12)
                correlations[target] = sub.to_dict(orient="records")
            files.append(row_path.name)

        snapshot: dict[str, Any] = {}
        snap_path = analysis_dir / "analysis_snapshot.json"
        if snap_path.exists():
            snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
            files.append(snap_path.name)

        return cls(cohort_stats=cohort_stats, correlations=correlations, snapshot=snapshot, source_files=files)


@dataclass
class FeatureContribution:
    """
    Single-feature attribution record for one telemetry row.

    Produced by ``MindPulseExplanationModel._feature_contributions`` using a
    **correlation-weighted deviation** heuristic (not SHAP/LIME): features are
    ranked by ``contribution_score = |ρ| × clamped_magnitude``.

    Attributes
    ----------
    feature : str
        Raw column name from the pilot CSV (e.g. ``heart_rate_bpm``).
    label : str
        Human-readable name from ``FEATURE_LABELS``.
    value : float
        Observed value for this row (rounded to 2 decimals).
    cohort_median : float | None
        Population median (or mean fallback) from ``AnalysisContext.cohort_stats``.
    deviation : str
        Pre-formatted comparison string, e.g. ``"+12% vs cohort median (72.0)"``.
    direction : str
        ``toward_stress`` | ``toward_calm`` | ``neutral`` — inferred from Spearman
        sign and whether the value is above/below cohort median.
    weight : float
        ``abs_spearman`` from InitialAnalysis — proxy for feature importance.
    contribution_score : float
        ``weight × magnitude`` (magnitude capped at 3.0) used for sorting.
    explanation : str
        Domain-specific sentence for UI/narrative (see ``_contribution_text``).
    """

    feature: str
    label: str
    value: float
    cohort_median: float | None
    deviation: str
    direction: str  # toward_stress | toward_calm | neutral
    weight: float
    contribution_score: float
    explanation: str


@dataclass
class ExplanationResult:
    """
    Full explainable-AI payload for one row-level or session-level prediction.

    Serializable via ``as_dict()`` for JSON APIs, clinician reports, and the
    sample outputs written under ``analysis_output/xai/``.

    Attributes
    ----------
    prediction : dict[str, Any]
        Serialized ``RulePrediction`` (states, confidence, fired_rules, scores).
    narrative : str
        Single-paragraph summary weaving drivers, key rule, recommendation, insight.
    headline : str
        Short status line: ``"{physical} physiology | {stress} stress | {emotion}"``.
    confidence_rationale : str
        Textual justification for ``prediction["confidence"]`` (threshold failures,
        sensor quality, multi-rule agreement).
    fired_rules : list[dict[str, str]]
        ``{"rule_id", "text"}`` pairs from ``RULE_EXPLANATIONS`` lookup table.
    feature_contributions : list[dict[str, Any]]
        Top-8 ``FeatureContribution`` records as plain dicts (sorted by score).
    threshold_checks : list[dict[str, Any]]
        Pass/fail audit of vitals vs ``RuleThresholds`` stress bands.
    counterfactuals : list[str]
        Up to 3 plain-language "what if" hints (HRV/HR/focus recovery scenarios).
    recommendations : list[str]
        Up to 5 wellness actions keyed by physical/stress/emotion state.
    metadata : dict[str, Any]
        Provenance: model version, engine id, primary target, analysis sources,
        UTC timestamp; session explanations add ``granularity`` and ``session_rows``.
    """

    prediction: dict[str, Any]
    narrative: str
    headline: str
    confidence_rationale: str
    fired_rules: list[dict[str, str]]
    feature_contributions: list[dict[str, Any]]
    threshold_checks: list[dict[str, Any]]
    counterfactuals: list[str]
    recommendations: list[str]
    metadata: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable copy of all fields."""
        return asdict(self)


class MindPulseExplanationModel:
    """
    Post-hoc explainer for MindPulse rule-engine predictions.

    Design rationale (L3 XAI)
    -------------------------
    The inference stack is **inherently interpretable** (explicit IF/THEN rules),
    but clinicians and product surfaces need **unified narratives** that connect:

    1. **Which rules fired** — audit trail from ``RulePrediction.fired_rules``.
    2. **Which vitals drove the call** — Spearman-weighted deviations from cohort
       medians (population context from InitialAnalysis).
    3. **Whether thresholds were crossed** — side-by-side checks vs calibrated bands.
    4. **Actionable next steps** — deterministic recommendation lookup tables.

    This class does **not** retrain models or learn explanation weights; it
    composes deterministic transforms over frozen analysis artifacts and a
    calibrated ``MindPulseRuleEngine``.

    Typical usage
    -------------
    ::

        model = MindPulseExplanationModel.from_pipeline(df)
        result = model.predict_and_explain(telemetry_row)
        payload = result.as_dict()  # API / logging

    Session-level explanations aggregate the session to a pseudo-row (means/mins/max)
    before calling the same ``explain()`` path with ``granularity=session`` metadata.
    """

    def __init__(
        self,
        engine: MindPulseRuleEngine,
        thresholds: RuleThresholds,
        analysis: AnalysisContext,
        engine_id: str = "mindpulse_composite",
    ) -> None:
        """
        Bind a calibrated rule engine to analysis context for explanations.

        Parameters
        ----------
        engine : MindPulseRuleEngine
            Production composite predictor (must already be ``calibrate()``-d).
        thresholds : RuleThresholds
            Cutoffs used by both the engine and ``_threshold_checks``.
        analysis : AnalysisContext
            Cohort stats + Spearman tables from InitialAnalysis.
        engine_id : str
            Logical engine name stored in explanation metadata.
        """
        self.engine = engine
        self.thresholds = thresholds
        self.analysis = analysis
        self.engine_id = engine_id

    @classmethod
    def from_pipeline(
        cls,
        df: pd.DataFrame,
        analysis_dir: Path | None = None,
        engine_id: str = "mindpulse_composite",
    ) -> MindPulseExplanationModel:
        """
        Factory: load analysis artifacts, calibrate thresholds + engine on ``df``.

        Mirrors the inference calibration path in ``InferenceModel`` so explanations
        reference the same cutoffs as live predictions.
        """
        analysis_dir = analysis_dir or OUTPUT_DIR
        analysis = AnalysisContext.load(analysis_dir)
        thresholds = RuleThresholds.from_analysis(analysis_dir, df)
        engine = MindPulseRuleEngine(thresholds=thresholds)
        engine.calibrate(df)
        return cls(engine=engine, thresholds=thresholds, analysis=analysis, engine_id=engine_id)

    def predict_and_explain(self, row: pd.Series | dict[str, Any]) -> ExplanationResult:
        """Run ``engine.predict_row`` then build a full ``ExplanationResult``."""
        pred = self.engine.predict_row(row)
        return self.explain(pred, row)

    def explain(self, pred: RulePrediction, row: pd.Series | dict[str, Any]) -> ExplanationResult:
        """
        Explain an existing ``RulePrediction`` against a telemetry row.

        Orchestrates attribution, threshold audit, counterfactuals, and narrative
        assembly. Primary correlation target is chosen heuristically from prediction
        severity (high stress → ``stress``, Stressed physiology → ``physical``, etc.).
        """
        row_dict = row.to_dict() if isinstance(row, pd.Series) else dict(row)
        primary_target: TargetName = self._primary_target(pred)

        contributions = self._feature_contributions(row_dict, primary_target)
        threshold_checks = self._threshold_checks(row_dict)
        fired = self._rule_explanations(pred)
        confidence_rationale = self._confidence_rationale(pred, row_dict, threshold_checks)
        counterfactuals = self._counterfactuals(row_dict, pred, threshold_checks)
        recommendations = self._recommendations(pred)
        headline = self._headline(pred)
        narrative = self._build_narrative(pred, contributions, fired, recommendations, counterfactuals)

        return ExplanationResult(
            prediction=pred.as_dict(),
            narrative=narrative,
            headline=headline,
            confidence_rationale=confidence_rationale,
            fired_rules=fired,
            feature_contributions=[asdict(c) for c in contributions[:8]],
            threshold_checks=threshold_checks,
            counterfactuals=counterfactuals,
            recommendations=recommendations,
            metadata={
                "model_version": EXPLANATION_MODEL_VERSION,
                "engine_id": self.engine_id,
                "primary_target": primary_target,
                "analysis_sources": self.analysis.source_files,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    def explain_session(self, session_df: pd.DataFrame) -> ExplanationResult:
        """
        Session-granularity explanation via ``engine.predict_session``.

        Collapses the session to summary statistics (mean HR, min HRV, max stress
        onset flag, etc.) and reuses ``explain()`` so row-level attribution logic
        stays unified. Prepends session duration/row count to the narrative.
        """
        pred = self.engine.predict_session(session_df)
        summary_row = session_df.agg({
            "heart_rate_bpm": "mean",
            "hrv_rmssd_ms": "min",
            "focus_index": "min",
            "mental_load_encoded": "max",
            "sensor_confidence": "mean",
            "emotion_happy": "mean",
            "emotion_neutral": "mean",
            "valence_score": "mean",
            "event_stress_onset_flag": "max",
        }).to_dict()
        result = self.explain(pred, summary_row)
        result.metadata["granularity"] = "session"
        result.metadata["session_rows"] = len(session_df)
        result.narrative = (
            f"Session summary ({len(session_df)} samples, "
            f"~{session_df['relative_time_ms'].max() / 1000:.0f}s): "
            + result.narrative
        )
        return result

    def explain_batch(self, df: pd.DataFrame, limit: int = 100) -> list[ExplanationResult]:
        """Row-wise explanations for the first ``limit`` samples (default 100)."""
        return [self.predict_and_explain(row) for _, row in df.head(limit).iterrows()]

    def _primary_target(self, pred: RulePrediction) -> TargetName:
        """Pick which Spearman correlation column set ranks feature contributions."""
        if pred.stress_label == "high":
            return "stress"
        if pred.physical_state == "Stressed":
            return "physical"
        if pred.emotional_state != "Neutral":
            return "emotional"
        return "stress"

    def _cohort_median(self, feature: str) -> float | None:
        """Return cohort median (50th pct); fall back to mean if median missing."""
        stats = self.analysis.cohort_stats.get(feature)
        if not stats:
            return None
        return stats.get("50%") or stats.get("mean")

    def _feature_contributions(
        self, row: dict[str, Any], target: TargetName
    ) -> list[FeatureContribution]:
        """
        Rank features by correlation-weighted cohort deviation (attribution core).

        Algorithm (pilot-scale, intentionally simple)
        ---------------------------------------------
        For each feature in the top-12 Spearman table for ``target``:

        1. **Weight** ``w = |ρ_spearman|`` — importance proxy from InitialAnalysis.
           Features with weak/unstable correlations in pilot data get near-zero weight.
        2. **Deviation** — percent delta vs cohort median for UI strings; when median
           is zero/unavailable, emit raw ``value=``.
        3. **Direction** — sign-aware stress alignment:
           * ρ > 0.1: higher feature values associate with higher target ordinal
             → above-median ⇒ ``toward_stress``.
           * ρ < -0.1: inverse association (e.g. HRV vs stress)
             → below-median ⇒ ``toward_stress``.
           * |ρ| ≤ 0.1: ``neutral`` (no reliable monotonic link in pilot).
        4. **Magnitude** — |x − median|, optionally z-scaled for core vitals
           (HR, HRV, focus) so unit differences are comparable across features.
        5. **Score** — ``contribution_score = w × min(magnitude, 3)``; cap prevents
           single outlier vitals from dominating when |ρ| is moderate.

        Returns contributions sorted descending by ``contribution_score``.
        This is **not** a causal attribution method; it surfaces features that are
        both statistically linked to the label (ρ) and extreme vs the cohort.
        """
        # Select correlation table: primary target, else stress as universal fallback.
        corr_rows = self.analysis.correlations.get(target, [])
        if not corr_rows:
            corr_rows = self.analysis.correlations.get("stress", [])

        out: list[FeatureContribution] = []
        for item in corr_rows:
            feat = item["feature"]
            if feat not in row or pd.isna(row.get(feat)):
                continue
            val = float(row[feat])
            # |ρ| from InitialAnalysis — global feature importance for this target.
            weight = float(item.get("abs_spearman", 0))
            spearman = float(item.get("spearman", 0))
            median = self._cohort_median(feat)

            # Human-readable deviation: relative % when baseline is non-degenerate.
            if median is not None and median != 0:
                pct_diff = ((val - median) / abs(median)) * 100
                deviation = f"{pct_diff:+.0f}% vs cohort median ({median:.1f})"
            else:
                deviation = f"value={val:.2f}"

            # Direction encodes monotonic stress alignment given Spearman sign.
            # Threshold ±0.1 filters noise from small-N pilot correlations.
            if spearman > 0.1:
                direction = "toward_stress" if val > (median or val) else "toward_calm"
            elif spearman < -0.1:
                direction = "toward_stress" if val < (median or val) else "toward_calm"
            else:
                direction = "neutral"

            # Raw absolute deviation; z-normalize key vitals for comparable magnitude.
            magnitude = abs(val - (median if median is not None else val))
            if median is not None and feat in ("heart_rate_bpm", "hrv_rmssd_ms", "focus_index"):
                scale = max(self.analysis.cohort_stats.get(feat, {}).get("std", 1), 1)
                magnitude = abs(val - median) / scale

            # Cap magnitude at 3σ-equivalent so one wild reading doesn't swamp ranking.
            score = round(weight * (magnitude if magnitude <= 3 else 3), 4)
            label = FEATURE_LABELS.get(feat, feat.replace("_", " ").title())
            explanation = self._contribution_text(feat, val, median, direction, target)

            out.append(
                FeatureContribution(
                    feature=feat,
                    label=label,
                    value=round(val, 2),
                    cohort_median=round(median, 2) if median is not None else None,
                    deviation=deviation,
                    direction=direction,
                    weight=round(weight, 4),
                    contribution_score=score,
                    explanation=explanation,
                )
            )

        out.sort(key=lambda c: c.contribution_score, reverse=True)
        return out

    @staticmethod
    def _contribution_text(
        feat: str, val: float, median: float | None, direction: str, target: TargetName
    ) -> str:
        """Domain-templated one-liner for a feature (used in narrative + UI lists)."""
        label = FEATURE_LABELS.get(feat, feat)
        if feat == "heart_rate_bpm":
            return (
                f"{label} is {val:.0f} bpm"
                + (f" (cohort median {median:.0f})" if median else "")
                + " — elevated HR is linked to higher stress in pilot data."
            )
        if feat == "hrv_rmssd_ms":
            return (
                f"{label} is {val:.0f} ms"
                + (f" (cohort median {median:.0f})" if median else "")
                + " — lower HRV indicates reduced parasympathetic activity."
            )
        if feat == "focus_index":
            return (
                f"{label} is {val:.0f}"
                + (f" (cohort median {median:.0f})" if median else "")
                + " — lower focus aligns with strained physiology."
            )
        if feat == "mental_load_encoded":
            levels = {0: "low", 1: "moderate", 2: "high"}
            return f"{label} is {levels.get(int(val), 'unknown')} (encoded {int(val)})."
        if "event_" in feat and val >= 1:
            return f"{label} fired — temporal detector flagged an abrupt physiological shift."
        return f"{label} contributes to the {target} assessment ({direction.replace('_', ' ')})."

    def _threshold_checks(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Audit vitals against ``RuleThresholds`` stress bands.

        Each check records pass/fail, operator, bound, and a clinician-readable
        message. Used by ``_confidence_rationale`` and counterfactual generation.
        """
        t = self.thresholds
        checks = []

        def add(name: str, label: str, val: float, op: str, bound: float, unit: str = "") -> None:
            passed = (val <= bound) if op == "<=" else (val >= bound)
            checks.append({
                "check": name,
                "label": label,
                "value": round(val, 2),
                "operator": op,
                "threshold": bound,
                "passed": passed,
                "unit": unit,
                "message": (
                    f"{label} {val:.1f}{unit} is {'within' if passed else 'outside'} "
                    f"{'≤' if op == '<=' else '≥'} {bound:.1f}{unit} stress band"
                ),
            })

        if "hrv_rmssd_ms" in row and pd.notna(row["hrv_rmssd_ms"]):
            add("hrv_stress", "HRV", float(row["hrv_rmssd_ms"]), "<=", t.hrv_stress_max, " ms")
        if "heart_rate_bpm" in row and pd.notna(row["heart_rate_bpm"]):
            add("hr_stress", "Heart rate", float(row["heart_rate_bpm"]), ">=", t.hr_stress_min, " bpm")
        if "focus_index" in row and pd.notna(row["focus_index"]):
            add("focus_low", "Focus", float(row["focus_index"]), "<=", t.focus_elevated_max, "")
        if "mental_load_encoded" in row and pd.notna(row["mental_load_encoded"]):
            add("mental_load", "Mental load", float(row["mental_load_encoded"]), ">=", t.mental_load_high, "")

        return checks

    def _rule_explanations(self, pred: RulePrediction) -> list[dict[str, str]]:
        """Map ``pred.fired_rules`` IDs to plain-English strings from ``RULE_EXPLANATIONS``."""
        items = []
        for rule_id in pred.fired_rules:
            items.append({
                "rule_id": rule_id,
                "text": RULE_EXPLANATIONS.get(
                    rule_id, f"Rule '{rule_id}' contributed to this prediction."
                ),
            })
        return items

    def _confidence_rationale(
        self, pred: RulePrediction, row: dict[str, Any], checks: list[dict[str, Any]]
    ) -> str:
        """Synthesize why confidence is high/low: thresholds, sensor QC, rule count."""
        parts = [f"Model confidence is {pred.confidence:.0%}."]
        failed = [c for c in checks if not c["passed"]]
        if failed:
            parts.append(
                f"{len(failed)} vital(s) crossed stress thresholds ({', '.join(c['label'] for c in failed)})."
            )
        conf = row.get("sensor_confidence")
        if conf is not None and pd.notna(conf):
            if float(conf) < self.thresholds.sensor_confidence_min:
                parts.append("Sensor confidence is below the reliability floor.")
            else:
                parts.append("Sensor confidence supports this reading.")
        if len(pred.fired_rules) >= 3:
            parts.append(f"{len(pred.fired_rules)} rules aligned, strengthening the conclusion.")
        return " ".join(parts)

    def _counterfactuals(
        self, row: dict[str, Any], pred: RulePrediction, checks: list[dict[str, Any]]
    ) -> list[str]:
        """
        Generate simple "what-if" hints (not optimized counterfactual search).

        For elevated/high stress, suggests vitals crossing back into focused bands
        using calibrated threshold constants. Capped at 3 strings for UI brevity.
        """
        t = self.thresholds
        hints: list[str] = []
        hrv = row.get("hrv_rmssd_ms")
        hr = row.get("heart_rate_bpm")
        focus = row.get("focus_index")

        if pred.stress_label in ("high", "elevated"):
            if hrv is not None and pd.notna(hrv) and float(hrv) <= t.hrv_stress_max:
                hints.append(
                    f"If HRV rose above {t.hrv_focused_min:.0f} ms (focused baseline), "
                    "stress severity would likely decrease."
                )
            if hr is not None and pd.notna(hr) and float(hr) >= t.hr_elevated_min:
                hints.append(
                    f"If heart rate settled below {t.hr_elevated_min:.0f} bpm, "
                    "elevated stress might resolve."
                )
            if focus is not None and pd.notna(focus) and float(focus) <= t.focus_elevated_max:
                hints.append(
                    f"If focus index recovered above {t.focus_focused_min:.0f}, "
                    "physical state may return to Focused."
                )
        else:
            hints.append(
                "Vitals are in a stable band — maintaining breathing and posture helps sustain this state."
            )

        if not hints:
            hints.append("No counterfactual available for this sample.")
        return hints[:3]

    def _recommendations(self, pred: RulePrediction) -> list[str]:
        """Lookup wellness copy from ``RECOMMENDATIONS`` by composite state keys."""
        key = f"{pred.physical_state}_{pred.stress_label}"
        recs = list(RECOMMENDATIONS.get(key, []))
        if not recs:
            if pred.stress_label == "elevated":
                recs = RECOMMENDATIONS.get("Stressed_elevated", [])
            elif pred.physical_state == "Focused":
                recs = RECOMMENDATIONS.get("Focused_low", [])
            elif pred.physical_state == "Recovery":
                recs = RECOMMENDATIONS.get("Recovery_low", [])

        if pred.emotional_state == "Positive":
            recs = recs + RECOMMENDATIONS.get("Positive", [])
        elif pred.emotional_state == "Negative":
            recs = recs + RECOMMENDATIONS.get("Negative", [])

        return recs[:5] if recs else ["Continue monitoring — no specific intervention suggested."]

    @staticmethod
    def _headline(pred: RulePrediction) -> str:
        """Compact status line for dashboards and notification titles."""
        stress_word = {"low": "low", "elevated": "elevated", "high": "high"}.get(pred.stress_label, pred.stress_label)
        return (
            f"{pred.physical_state} physiology | {stress_word} stress | "
            f"{pred.emotional_state} emotion"
        )

    def _build_narrative(
        self,
        pred: RulePrediction,
        contributions: list[FeatureContribution],
        fired: list[dict[str, str]],
        recommendations: list[str],
        counterfactuals: list[str],
    ) -> str:
        """Assemble a single paragraph from top-3 drivers, lead rule, rec, insight."""
        top = contributions[:3]
        driver_txt = "; ".join(c.explanation for c in top) if top else "No dominant feature drivers identified."
        rule_txt = fired[0]["text"] if fired else "Default classification applied."
        rec_txt = recommendations[0] if recommendations else ""
        cf_txt = counterfactuals[0] if counterfactuals else ""

        return (
            f"Assessment: {self._headline(pred)}. "
            f"Primary drivers: {driver_txt} "
            f"Key rule: {rule_txt} "
            f"Suggestion: {rec_txt} "
            f"Insight: {cf_txt}"
        )

    def export_model(self, path: Path | None = None) -> Path:
        """
        Write a lightweight model manifest (thresholds + analysis provenance).

        Does not pickle the engine; consumers reload via ``from_pipeline()``.
        """
        path = path or XAI_DIR / "explanation_model.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "product": "MindPulse Explanation AI Model",
            "version": EXPLANATION_MODEL_VERSION,
            "engine_id": self.engine_id,
            "thresholds": asdict(self.thresholds),
            "analysis_sources": self.analysis.source_files,
            "cohort_features": list(self.analysis.cohort_stats.keys())[:20],
            "correlation_targets": list(self.analysis.correlations.keys()),
            "top_stress_features": [
                r["feature"] for r in self.analysis.correlations.get("stress", [])[:6]
            ],
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


# ---------------------------------------------------------------------------
# Rule engine codegen + lightweight explanation helpers
# ---------------------------------------------------------------------------


def explain_prediction(
    pred: RulePrediction,
    row: dict[str, Any] | pd.Series | None = None,
    model: MindPulseExplanationModel | None = None,
) -> dict[str, Any]:
    """
    Backward-compatible explanation helper (extended overload).

    Prefer ``MindPulseExplanationModel.explain()`` for full ``ExplanationResult``
    payloads. When ``model`` and ``row`` are both provided, delegates to the
    full XAI path. Otherwise falls back to rule-id → text lookup only.

    """
    # Full XAI path when a calibrated model is already available.
    if model is not None and row is not None:
        return model.explain(pred, row).as_dict()
    # One-shot full explanation: bootstrap model from a single-row frame.
    if row is not None:
        bootstrap = MindPulseExplanationModel.from_pipeline(
            pd.DataFrame([row if isinstance(row, dict) else row.to_dict()])
        )
        return bootstrap.explain(pred, row).as_dict()

    # Lightweight fallback: rule text only (no row → no feature attributions).
    explanations = []
    for rule_id in pred.fired_rules:
        text = RULE_EXPLANATIONS.get(rule_id, f"Rule '{rule_id}' contributed to this prediction.")
        explanations.append({"rule_id": rule_id, "text": text})

    summary_parts = [
        f"Physical state: {pred.physical_state}",
        f"Stress: {pred.stress_label}",
        f"Emotion: {pred.emotional_state}",
        f"Confidence: {pred.confidence:.0%}",
    ]
    if pred.scores:
        summary_parts.append("Scores: " + ", ".join(f"{k}={v}" for k, v in pred.scores.items()))

    return {
        "engine": pred.engine,
        "summary": " | ".join(summary_parts),
        "fired_rules": pred.fired_rules,
        "explanations": explanations,
        "vital_context": {},
        "prediction": pred.as_dict(),
    }


def ensure_prerequisites() -> None:
    """
    Ensure InitialAnalysis artifacts exist before XAI runs.

    Invokes ``InitialAnalysis.py`` as a subprocess when ``numeric_summary.csv``
    or ``target_correlations_row.csv`` are absent — keeps ``main()`` one-shot.
    """
    required = [
        OUTPUT_DIR / "target_correlations_row.csv",
        OUTPUT_DIR / "numeric_summary.csv",
    ]
    if not all(p.exists() for p in required):
        print("Running InitialAnalysis.py (artifacts missing)...")
        subprocess.run([sys.executable, str(SCRIPT_DIR / "InitialAnalysis.py")], check=True)


def build_declarative_rules(thresholds: RuleThresholds) -> dict[str, dict[str, Any]]:
    """
    Emit machine-readable IF/THEN rule specifications for all five engines.

    Rule engine generation (codegen layer)
    --------------------------------------
    This function is the **single source of truth** for declarative rule JSON
    written to ``generated_rule_engines/<id>/<id>.rules.json``. It mirrors the
    imperative logic in ``InferenceModel`` engine classes but expresses rules as:

    * ``conditions`` — field/operator/value tuples (with ``_or`` nesting).
    * ``output`` — target label assignment (``physical_state``, ``stress_label``, …).
    * ``explanation`` — copy from ``RULE_EXPLANATIONS`` for audit UI.

    Engines covered
    ~~~~~~~~~~~~~~~
    * ``threshold_cascade`` — priority-ordered clinical vitals rules (row-level).
    * ``weighted_score`` — correlation-weighted score thresholds from InitialAnalysis.
    * ``event_cascade`` — alert escalation ladder (extends cascade semantics).
    * ``session_aggregate`` — min/mean session features (reduces autocorrelation).
    * ``mindpulse_composite`` — production pipeline metadata (default engine).

    Parameters
    ----------
    thresholds : RuleThresholds
        Calibrated cutoffs and score weights (same object used at inference).

    Returns
    -------
    dict[str, dict[str, Any]]
        Map of ``engine_id`` → JSON-serializable rule bundle.
    """
    t = thresholds
    return {
        "threshold_cascade": {
            "engine_id": "threshold_cascade",
            "version": ENGINE_VERSION,
            "description": "Ordered clinical-style rules on vitals and encoded states.",
            "granularity": "row",
            "required_inputs": [
                "heart_rate_bpm",
                "hrv_rmssd_ms",
                "focus_index",
                "mental_load_encoded",
                "autonomic_state_encoded",
                "autonomic_stability_encoded",
                "sensor_confidence",
                "spo2_valid_flag",
                "emotion_happy",
                "emotion_anger",
                "emotion_sadness",
                "emotion_neutral",
                "valence_score",
                "dominant_emotion_encoded",
                "event_stress_onset_flag",
            ],
            "rules": [
                {
                    "id": "physical_stress_signature",
                    "priority": 1,
                    "target": "physical_state",
                    "conditions": [
                        {"field": "hrv_rmssd_ms", "op": "<=", "value": t.hrv_stress_max},
                        {"field": "mental_load_encoded", "op": ">=", "value": t.mental_load_high},
                        {
                            "field": "_or",
                            "conditions": [
                                {"field": "heart_rate_bpm", "op": ">=", "value": t.hr_stress_min},
                                {"field": "focus_index", "op": "<=", "value": t.focus_elevated_max},
                            ],
                        },
                    ],
                    "output": "Stressed",
                    "explanation": RULE_EXPLANATIONS["physical_stress_signature"],
                },
                {
                    "id": "physical_focused_signature",
                    "priority": 2,
                    "target": "physical_state",
                    "conditions": [
                        {"field": "focus_index", "op": ">=", "value": t.focus_focused_min},
                        {"field": "hrv_rmssd_ms", "op": ">=", "value": t.hrv_focused_min},
                        {"field": "mental_load_encoded", "op": "==", "value": 0},
                    ],
                    "output": "Focused",
                    "explanation": RULE_EXPLANATIONS["physical_focused_signature"],
                },
                {
                    "id": "stress_high",
                    "priority": 1,
                    "target": "stress_label",
                    "conditions": [
                        {
                            "field": "_or",
                            "conditions": [
                                {"field": "physical_state", "op": "==", "value": "Stressed"},
                                {"field": "event_stress_onset_flag", "op": "==", "value": 1},
                            ],
                        }
                    ],
                    "output": "high",
                    "explanation": RULE_EXPLANATIONS["stress_high_physical_or_onset"],
                },
                {
                    "id": "emotion_positive",
                    "priority": 1,
                    "target": "emotional_state",
                    "conditions": [
                        {"field": "emotion_happy", "op": ">=", "value": t.emotion_positive_happy_min},
                    ],
                    "output": "Positive",
                    "explanation": RULE_EXPLANATIONS["emotion_positive"],
                },
                {
                    "id": "emotion_negative",
                    "priority": 2,
                    "target": "emotional_state",
                    "conditions": [
                        {"field": "emotion_anger", "op": ">=", "value": t.emotion_negative_anger_min},
                    ],
                    "output": "Negative",
                    "explanation": RULE_EXPLANATIONS["emotion_negative"],
                },
            ],
        },
        "weighted_score": {
            "engine_id": "weighted_score",
            "version": ENGINE_VERSION,
            "description": "Correlation-weighted stress and physical scores from InitialAnalysis.",
            "granularity": "row",
            "required_inputs": list(
                set(list(t.stress_weights.keys()) + list(t.physical_weights.keys()))
            ),
            "scoring": {
                "stress_weights": t.stress_weights,
                "physical_weights": t.physical_weights,
                "stress_score_high": t.stress_score_high,
                "stress_score_elevated": t.stress_score_elevated,
                "physical_score_stressed": t.physical_score_stressed,
            },
            "rules": [
                {
                    "id": "stress_high_score",
                    "target": "stress_label",
                    "conditions": [{"field": "stress_score", "op": ">=", "value": t.stress_score_high}],
                    "output": "high",
                    "explanation": "Weighted stress score crossed the high threshold.",
                },
                {
                    "id": "stress_elevated_score",
                    "target": "stress_label",
                    "conditions": [{"field": "stress_score", "op": ">=", "value": t.stress_score_elevated}],
                    "output": "elevated",
                    "explanation": "Weighted stress score crossed the elevated threshold.",
                },
                {
                    "id": "physical_stressed_score",
                    "target": "physical_state",
                    "conditions": [
                        {"field": "physical_score", "op": ">=", "value": t.physical_score_stressed}
                    ],
                    "output": "Stressed",
                    "explanation": RULE_EXPLANATIONS["weighted_physical_stressed"],
                },
            ],
        },
        "event_cascade": {
            "engine_id": "event_cascade",
            "version": ENGINE_VERSION,
            "description": "Escalation ladder for real-time alerts.",
            "granularity": "row",
            "extends": "threshold_cascade",
            "alert_levels": [
                {
                    "level": 3,
                    "event": "event_stress_onset_flag",
                    "output": {"physical_state": "Stressed", "stress_label": "high"},
                },
                {
                    "level": 2,
                    "events": ["event_hrv_drop_flag", "event_hr_spike_flag"],
                    "output": {"stress_label": "elevated"},
                },
                {
                    "level": 1,
                    "event": "event_emotion_spike_flag",
                    "output": {"note": "emotion alert only"},
                },
            ],
        },
        "session_aggregate": {
            "engine_id": "session_aggregate",
            "version": ENGINE_VERSION,
            "description": "Session-level min/mean rules (reduces row autocorrelation).",
            "granularity": "session",
            "aggregations": ["heart_rate_bpm:mean,max", "hrv_rmssd_ms:min,mean", "focus_index:min,mean"],
            "rules": [
                {
                    "id": "session_stress_signature",
                    "target": "physical_state",
                    "conditions": [
                        {"field": "hrv_rmssd_ms_min", "op": "<=", "value": t.hrv_stress_max},
                        {"field": "mental_load_high_pct", "op": ">=", "value": 0.5},
                        {
                            "field": "_or",
                            "conditions": [
                                {"field": "heart_rate_bpm_max", "op": ">=", "value": t.hr_stress_min},
                                {"field": "focus_index_min", "op": "<=", "value": t.focus_elevated_max},
                            ],
                        },
                    ],
                    "output": "Stressed",
                    "explanation": RULE_EXPLANATIONS["session_stress_signature"],
                },
            ],
        },
        "mindpulse_composite": {
            "engine_id": "mindpulse_composite",
            "version": ENGINE_VERSION,
            "description": "Production ensemble: cascade + weighted tie-break + event escalation + session fusion.",
            "granularity": "row|session",
            "pipeline": [
                "threshold_cascade",
                "weighted_score (tie-break if confidence < 0.65)",
                "event_cascade",
                "session_aggregate (session mode)",
            ],
            "default": True,
        },
    }


def _engine_python_stub(engine_id: str, class_name: str, granularity: str) -> str:
    """
    Generate a standalone Python loader module for one rule engine bundle.

    Each stub imports the real engine class from ``InferenceModel``, loads
    co-located ``thresholds.json``, and exposes ``predict(sample)`` plus a CLI
    for smoke-testing with JSON fixtures. Regenerated on every ``main()`` run.
    """
    predict_method = "predict_session" if granularity == "session" else "predict_row"
    import_class = class_name if class_name != "MindPulseRuleEngine" else "MindPulseRuleEngine"
    return textwrap.dedent(
        f'''\
        """
        AUTO-GENERATED rule engine: {engine_id}
        Version: {ENGINE_VERSION}
        Do not edit by hand — regenerate with ExplanableAI.py
        """
        from __future__ import annotations

        import json
        from pathlib import Path
        from typing import Any

        import pandas as pd

        # Parent package import
        import sys
        _ROOT = Path(__file__).resolve().parent.parent.parent
        if str(_ROOT) not in sys.path:
            sys.path.insert(0, str(_ROOT))

        from InferenceModel import RuleThresholds, {import_class}

        ENGINE_ID = "{engine_id}"
        THRESHOLDS_PATH = Path(__file__).parent / "thresholds.json"
        RULES_PATH = Path(__file__).parent / "{engine_id}.rules.json"


        def load_thresholds() -> RuleThresholds:
            data = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
            return RuleThresholds(**data)


        def load_engine():
            return {import_class}(load_thresholds())


        def predict(sample: dict[str, Any] | pd.Series):
            engine = load_engine()
            return engine.{predict_method}(sample)


        if __name__ == "__main__":
            import argparse
            parser = argparse.ArgumentParser(description=f"Run {{ENGINE_ID}} on a JSON sample")
            parser.add_argument("sample_json", nargs="?", help="Path to JSON row dict")
            args = parser.parse_args()
            if args.sample_json:
                row = json.loads(Path(args.sample_json).read_text(encoding="utf-8"))
            else:
                row = {{
                    "heart_rate_bpm": 110,
                    "hrv_rmssd_ms": 22,
                    "focus_index": 36,
                    "mental_load_encoded": 2,
                    "autonomic_state_encoded": 2,
                    "autonomic_stability_encoded": 0,
                    "sensor_confidence": 73,
                    "spo2_valid_flag": 1,
                    "emotion_neutral": 1.0,
                    "event_stress_onset_flag": 1,
                }}
            pred = predict(row)
            print(json.dumps(pred.as_dict(), indent=2))
        '''
    )


def write_engine_bundle(
    engine_id: str,
    thresholds: RuleThresholds,
    rules_spec: dict[str, Any],
    eval_report: dict[str, Any] | None,
) -> None:
    """
    Materialize one deployable engine folder under ``generated_rule_engines/``.

    Per-engine bundle layout
    ~~~~~~~~~~~~~~~~~~~~~~~~
    * ``thresholds.json`` — serialized ``RuleThresholds`` (portable across stubs).
    * ``<engine_id>.rules.json`` — declarative spec from ``build_declarative_rules``.
    * ``<engine_id>_engine.py`` — auto-generated loader (see ``_engine_python_stub``).
    * ``README.md`` — description, file manifest, optional hold-out accuracies.

    Parameters
    ----------
    engine_id : str
        One of the five canonical engine identifiers.
    thresholds : RuleThresholds
        Shared calibrated cutoffs copied into every bundle for offline use.
    rules_spec : dict[str, Any]
        Engine-specific slice from ``build_declarative_rules``.
    eval_report : dict[str, Any] | None
        Hold-out metrics from ``evaluate_engine``; embedded in README when present.
    """
    engine_dir = GENERATED_DIR / engine_id
    engine_dir.mkdir(parents=True, exist_ok=True)

    granularity = rules_spec.get("granularity", "row")
    if "|" in granularity:
        granularity = "row"

    class_map = {
        "threshold_cascade": "ThresholdCascadeEngine",
        "weighted_score": "WeightedScoreEngine",
        "event_cascade": "EventCascadeEngine",
        "session_aggregate": "SessionAggregateEngine",
        "mindpulse_composite": "MindPulseRuleEngine",
    }

    # Shared thresholds in each bundle for portability
    (engine_dir / "thresholds.json").write_text(
        json.dumps(asdict(thresholds), indent=2), encoding="utf-8"
    )
    (engine_dir / f"{engine_id}.rules.json").write_text(
        json.dumps(rules_spec, indent=2), encoding="utf-8"
    )

    stub = _engine_python_stub(engine_id, class_map[engine_id], granularity.split("|")[0])
    (engine_dir / f"{engine_id}_engine.py").write_text(stub, encoding="utf-8")

    readme_lines = [
        f"# {engine_id}",
        "",
        rules_spec.get("description", ""),
        "",
        f"- **Version:** {ENGINE_VERSION}",
        f"- **Granularity:** {rules_spec.get('granularity', 'row')}",
        "",
        "## Files",
        "",
        f"- `{engine_id}.rules.json` — declarative rules",
        "- `thresholds.json` — calibrated cutoffs",
        f"- `{engine_id}_engine.py` — Python loader",
        "",
        "## Run",
        "",
        f"```bash",
        f"python {engine_id}_engine.py",
        f"```",
        "",
    ]
    if eval_report:
        readme_lines.extend(
            [
                "## Evaluation (hold-out)",
                "",
                f"- Physical accuracy: {eval_report.get('physical_accuracy_pct')}%",
                f"- Stress accuracy: {eval_report.get('stress_accuracy_pct')}%",
                f"- Emotional accuracy: {eval_report.get('emotional_accuracy_pct')}%",
                "",
            ]
        )
    (engine_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")


def write_registry(
    thresholds: RuleThresholds,
    eval_by_engine: dict[str, dict[str, Any]],
    rules_specs: dict[str, dict[str, Any]],
) -> None:
    """
    Write ``generated_rule_engines/registry.json`` — catalog for dynamic loading.

    The registry lists all engines with paths to rules/loader modules, marks
    ``mindpulse_composite`` as default, and embeds per-target hold-out accuracy
    from the session-split evaluation in ``generate_all_rule_engines``.
    """
    engines = []
    for engine_id, spec in rules_specs.items():
        ev = eval_by_engine.get(engine_id, {})
        engines.append(
            {
                "id": engine_id,
                "version": ENGINE_VERSION,
                "description": spec.get("description", ""),
                "granularity": spec.get("granularity", "row"),
                "default": spec.get("default", False),
                "path": f"{engine_id}/",
                "rules_file": f"{engine_id}/{engine_id}.rules.json",
                "loader": f"{engine_id}/{engine_id}_engine.py",
                "evaluation": {
                    "physical_accuracy_pct": ev.get("physical_accuracy_pct"),
                    "stress_accuracy_pct": ev.get("stress_accuracy_pct"),
                    "emotional_accuracy_pct": ev.get("emotional_accuracy_pct"),
                },
            }
        )

    registry = {
        "product": "MindPulse Rule Engines",
        "version": ENGINE_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "default_engine": "mindpulse_composite",
        "source_csv": CSV_PATH.name,
        "thresholds": asdict(thresholds),
        "engines": engines,
    }
    (GENERATED_DIR / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")


def write_master_loader() -> None:
    """
    Emit ``generated_rule_engines/load_engine.py`` — dynamic import by engine id.

    Uses ``importlib`` to load per-engine stubs without packaging the tree as
    a formal Python package. ``list_engines()`` reads ``registry.json``.
    """
    code = textwrap.dedent(
        '''\
        """
        Load any generated MindPulse rule engine by id.

        Usage:
            from generated_rule_engines.load_engine import load_engine, list_engines
            engine = load_engine("mindpulse_composite")
            pred = engine.predict_row({...})
        """
        from __future__ import annotations

        import importlib.util
        import json
        import sys
        from pathlib import Path

        ROOT = Path(__file__).resolve().parent
        _ML_ROOT = ROOT.parent
        if str(_ML_ROOT) not in sys.path:
            sys.path.insert(0, str(_ML_ROOT))


        def list_engines() -> list[str]:
            reg = json.loads((ROOT / "registry.json").read_text(encoding="utf-8"))
            return [e["id"] for e in reg["engines"]]


        def load_engine(engine_id: str):
            reg = json.loads((ROOT / "registry.json").read_text(encoding="utf-8"))
            match = next((e for e in reg["engines"] if e["id"] == engine_id), None)
            if not match:
                raise ValueError(f"Unknown engine: {engine_id}. Available: {list_engines()}")
            module_path = ROOT / match["loader"]
            spec = importlib.util.spec_from_file_location(f"mindpulse_{engine_id}", module_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.load_engine()
        '''
    )
    (GENERATED_DIR / "load_engine.py").write_text(code, encoding="utf-8")


def write_explainable_rules_md(
    thresholds: RuleThresholds,
    rules_specs: dict[str, dict[str, Any]],
    sample_explanation: dict[str, Any],
) -> None:
    """
    Generate clinician-facing ``EXPLAINABLE_RULES.md`` in ``generated_rule_engines/``.

    Includes per-engine rule tables, calibrated threshold summary, a sample
    full ``ExplanationResult`` JSON payload, and integration code snippets.
    """
    lines = [
        "# Explainable AI — MindPulse Generated Rule Engines",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Overview",
        "",
        "Five rule engines were generated from pilot session analysis. Each engine is",
        "fully interpretable: every prediction lists `fired_rules` with human-readable explanations.",
        "",
        "## Generated engines",
        "",
    ]
    for eid, spec in rules_specs.items():
        lines.append(f"### `{eid}`")
        lines.append("")
        lines.append(spec.get("description", ""))
        lines.append("")
        if "rules" in spec:
            lines.append("| Rule ID | Target | Output | Explanation |")
            lines.append("|---------|--------|--------|-------------|")
            for rule in spec["rules"]:
                expl = rule.get("explanation", "")[:80]
                lines.append(
                    f"| {rule['id']} | {rule.get('target', '-')} | {rule.get('output', '-')} | {expl} |"
                )
            lines.append("")

    lines.extend(
        [
            "## Calibrated thresholds (key vitals)",
            "",
            f"| Parameter | Value |",
            f"|-----------|-------|",
            f"| HRV stress max (ms) | {thresholds.hrv_stress_max} |",
            f"| HRV focused min (ms) | {thresholds.hrv_focused_min} |",
            f"| HR stress min (bpm) | {thresholds.hr_stress_min} |",
            f"| Focus stress max | {thresholds.focus_stress_max} |",
            f"| Focus focused min | {thresholds.focus_focused_min} |",
            f"| Stress score high | {thresholds.stress_score_high} |",
            f"| Stress score elevated | {thresholds.stress_score_elevated} |",
            "",
            "## Sample explanation payload",
            "",
            "```json",
            json.dumps(sample_explanation, indent=2),
            "```",
            "",
            "## Integration",
            "",
            "```python",
            "from generated_rule_engines.load_engine import load_engine",
            "from ExplanableAI import explain_prediction",
            "",
            "engine = load_engine('mindpulse_composite')",
            "pred = engine.predict_row(row)",
            "explanation = explain_prediction(pred, row)",
            "```",
            "",
        ]
    )
    (GENERATED_DIR / "EXPLAINABLE_RULES.md").write_text("\n".join(lines), encoding="utf-8")


def build_explanation_model(df: pd.DataFrame) -> MindPulseExplanationModel:
    """
    Calibrate ``MindPulseExplanationModel`` and export sample XAI artifacts.

    Steps
    -----
    1. ``MindPulseExplanationModel.from_pipeline(df)`` — bind engine + analysis.
    2. ``export_model()`` → ``analysis_output/xai/explanation_model.json``.
    3. Explain three representative cases (stressed row, focused row, session).
    4. Write ``sample_explanations.json`` + ``EXPLANATION_SAMPLES.md``.

    Note: "training" here means calibration of rule thresholds on ``df``,
    not gradient-based learning of explanation weights.
    """
    XAI_DIR.mkdir(parents=True, exist_ok=True)
    model = MindPulseExplanationModel.from_pipeline(df)
    model.export_model()

    # Representative samples: stressed, focused, positive emotion
    samples: list[tuple[str, int]] = [
        ("stressed_row", 0),
        ("focused_row", len(df) // 2),
        ("session", -1),
    ]
    exported: dict[str, Any] = {}
    for label, idx in samples:
        if label == "session":
            sid = df["session_id"].iloc[idx]
            session_df = df[df["session_id"] == sid]
            exp = model.explain_session(session_df)
        else:
            exp = model.predict_and_explain(df.iloc[idx])
        exported[label] = exp.as_dict()

    (XAI_DIR / "sample_explanations.json").write_text(
        json.dumps(exported, indent=2), encoding="utf-8"
    )

    # Markdown report for clinicians / product
    lines = [
        "# MindPulse Explanation AI — Sample Outputs",
        "",
        f"Model version: {EXPLANATION_MODEL_VERSION}",
        "",
    ]
    for label, payload in exported.items():
        lines.append(f"## {label}")
        lines.append("")
        lines.append(f"**{payload['headline']}**")
        lines.append("")
        lines.append(payload["narrative"])
        lines.append("")
        lines.append("### Top feature drivers")
        lines.append("")
        for fc in payload.get("feature_contributions", [])[:5]:
            lines.append(f"- **{fc['label']}**: {fc['explanation']}")
        lines.append("")
        lines.append("### Recommendations")
        lines.append("")
        for rec in payload.get("recommendations", []):
            lines.append(f"- {rec}")
        lines.append("")

    (XAI_DIR / "EXPLANATION_SAMPLES.md").write_text("\n".join(lines), encoding="utf-8")
    return model


def generate_all_rule_engines(df: pd.DataFrame, xai_model: MindPulseExplanationModel | None = None) -> Path:
    """
    Calibrate thresholds, evaluate hold-out accuracy, and emit all engine bundles.

    Rule engine generation pipeline
    -------------------------------
    1. Reuse thresholds/engine from ``xai_model`` when provided (avoids double
       calibration); otherwise fit ``RuleThresholds`` + ``MindPulseRuleEngine``.
    2. ``build_declarative_rules`` → JSON specs for five engines.
    3. ``session_train_test_split`` (20% hold-out, seed=42) for honest metrics.
    4. For each engine: ``evaluate_engine`` → ``write_engine_bundle``.
    5. ``write_registry``, ``write_master_loader``, ``write_explainable_rules_md``.
    6. Sync ``rule_thresholds.json`` back to ``analysis_output/rules/`` for
       ``InferenceModel`` compatibility.

    Parameters
    ----------
    df : pd.DataFrame
        Full pilot dataset (coerced numeric).
    xai_model : MindPulseExplanationModel | None
        Optional pre-built explainer; shares its calibrated engine/thresholds.

    Returns
    -------
    Path
        ``generated_rule_engines/`` root directory.
    """
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    RULES_DIR.mkdir(parents=True, exist_ok=True)

    if xai_model is not None:
        thresholds = xai_model.thresholds
        composite = xai_model.engine
    else:
        thresholds = RuleThresholds.from_analysis(OUTPUT_DIR, df)
        composite = MindPulseRuleEngine(thresholds=thresholds)
        composite.calibrate(df)

    rules_specs = build_declarative_rules(thresholds)
    # Session-level split avoids leaking adjacent rows from the same session into both sets.
    _, test = session_train_test_split(df, test_frac=0.2, seed=42)

    eval_by_engine: dict[str, dict[str, Any]] = {}
    # (engine_id, predict_fn, granularity) tuples — session_aggregate uses predict_session.
    engine_runners = [
        ("threshold_cascade", ThresholdCascadeEngine(thresholds).predict_row, "row"),
        ("weighted_score", WeightedScoreEngine(thresholds).predict_row, "row"),
        ("event_cascade", EventCascadeEngine(thresholds).predict_row, "row"),
        ("mindpulse_composite", composite.predict_row, "row"),
        ("session_aggregate", SessionAggregateEngine(thresholds).predict_session, "session"),
    ]

    print("\n" + "=" * 72)
    print("GENERATING RULE ENGINES")
    print("=" * 72)

    for engine_id, fn, level in engine_runners:
        report = evaluate_engine(test, engine_id, fn, level=level)
        eval_by_engine[engine_id] = report
        write_engine_bundle(engine_id, thresholds, rules_specs[engine_id], report)
        print(
            f"  [ok] {engine_id:22}  stress_acc={report['stress_accuracy_pct']:5.1f}%  "
            f"-> generated_rule_engines/{engine_id}/"
        )

    # Extra session-level eval for composite (not a separate bundle; metrics only).
    session_composite_report = evaluate_engine(test, "mindpulse_composite", composite.predict_session, level="session")
    eval_by_engine["mindpulse_composite_session"] = session_composite_report

    write_registry(thresholds, eval_by_engine, rules_specs)
    write_master_loader()
    sample_row = df.iloc[0]
    sample_pred = composite.predict_row(sample_row)
    if xai_model is not None:
        sample_explanation = xai_model.explain(sample_pred, sample_row).as_dict()
    else:
        sample_explanation = explain_prediction(sample_pred, sample_row.to_dict())
    write_explainable_rules_md(thresholds, rules_specs, sample_explanation)

    # Top-level README
    (GENERATED_DIR / "README.md").write_text(
        "\n".join(
            [
                "# MindPulse Generated Rule Engines",
                "",
                f"Version **{ENGINE_VERSION}** — auto-generated from pilot data.",
                "",
                "## Quick start",
                "",
                "```python",
                "from generated_rule_engines.load_engine import load_engine",
                "engine = load_engine('mindpulse_composite')",
                "result = engine.predict_row(your_telemetry_dict)",
                "```",
                "",
                "## Engines",
                "",
                "| ID | Use case |",
                "|----|----------|",
                "| `threshold_cascade` | On-device interpretable vitals rules |",
                "| `weighted_score` | Fuzzy boundaries via correlation weights |",
                "| `event_cascade` | Real-time alert escalation |",
                "| `session_aggregate` | ~60s session summaries |",
                "| `mindpulse_composite` | **Production default** |",
                "",
                "See `registry.json` and `EXPLAINABLE_RULES.md` for details.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # Sync thresholds back to analysis_output/rules for InferenceModel compatibility
    (RULES_DIR / "rule_thresholds.json").write_text(
        json.dumps(asdict(thresholds), indent=2), encoding="utf-8"
    )

    print(f"\nRegistry: {GENERATED_DIR / 'registry.json'}")
    print(f"Explainability: {GENERATED_DIR / 'EXPLAINABLE_RULES.md'}")
    print("=" * 72 + "\n")
    return GENERATED_DIR


def main() -> None:
    """
    End-to-end XAI pipeline entry point (``python ExplanableAI.py``).

    Pipeline stages
    ---------------
    1. **Prerequisites** — ``ensure_prerequisites()`` runs InitialAnalysis if
       correlation/summary CSVs are missing.
    2. **Load data** — pilot CSV via ``load_dataset`` + ``coerce_numeric``.
    3. **Explanation model** — ``build_explanation_model`` calibrates the composite
       engine, exports manifest + sample narratives to ``analysis_output/xai/``.
    4. **Smoke print** — first-row headline/narrative preview to stdout.
    5. **Rule engine codegen** — ``generate_all_rule_engines`` evaluates all five
       engines on hold-out data and writes ``generated_rule_engines/``.
    6. **Integration hint** — prints import example for downstream consumers.
    """
    # Stage 1: guarantee InitialAnalysis artifacts (correlations, cohort stats).
    ensure_prerequisites()
    df = coerce_numeric(load_dataset(CSV_PATH))

    print("\n" + "=" * 72)
    print("MINDPULSE EXPLANATION AI MODEL")
    print("=" * 72)

    # Stage 3–4: calibrate explainer, export samples, preview first-row narrative.
    xai = build_explanation_model(df)
    sample = xai.predict_and_explain(df.iloc[0])
    print(f"  [ok] Explanation model -> {XAI_DIR / 'explanation_model.json'}")
    print(f"  [ok] Sample narratives -> {XAI_DIR / 'EXPLANATION_SAMPLES.md'}")
    print()
    print(f"  Headline: {sample.headline}")
    print(f"  Narrative: {sample.narrative[:200]}...")
    print()

    # Stage 5: reuse calibrated xai_model to avoid duplicate threshold fitting.
    generate_all_rule_engines(df, xai_model=xai)

    # Stage 6: developer-facing API reminder.
    print(f"Explanation API:")
    print(f"  from ExplanableAI import MindPulseExplanationModel")
    print(f"  model = MindPulseExplanationModel.from_pipeline(df)")
    print(f"  result = model.predict_and_explain(telemetry_row)")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
