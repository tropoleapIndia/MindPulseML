"""
Initial exploratory analysis for MindPulse pilot session data.

Architecture
------------
Single-script EDA pipeline: load row-level wearable/session CSV → coerce dtypes →
profile quality & labels → compute feature–feature and feature–target correlations
at row and session granularity → emit CSV/PNG artifacts and a markdown report.

The design intentionally runs **two correlation tracks** in parallel:
  1. **Row-level** — maximal sample size but inflated by temporal autocorrelation
     (adjacent samples from the same session are not independent).
  2. **Session-level** — one row per ``session_id`` via mean/std/min/max aggregates;
     reduces autocorrelation bias and better reflects deployment inference units.

Inputs
------
- ``mindpulse-pilot-sessions-2026-06-09.csv`` (or path overridden via ``CSV_PATH``):
  time-series rows with ``session_id``, vitals (HR, HRV, SpO₂), derived indices,
  event flags, and categorical labels (physical/emotional/stress state).

Outputs (written to ``./analysis_output/`` next to this script)
----------------------------------------------------------------
- CSV: missing profile, numeric summary, session summary, Pearson/Spearman matrices,
  high-correlation pairs, row/session target correlations.
- PNG: correlation heatmaps, label bar charts, top target-correlation bars,
  key feature histograms, Focused vs Stressed boxplots.
- ``INITIAL_ANALYSIS_REPORT.md`` — human-readable synthesis with ML guidance.
- ``analysis_snapshot.json`` — compact metrics for downstream automation.

ML caveats (read before trusting correlations)
----------------------------------------------
- **Session leakage**: Rows from the same ``session_id`` share participant, case,
  and temporal context. Never use random row splits for train/test; split by
  ``session_id`` (or ``case_id`` / ``participant_id``) so held-out sessions are
  truly unseen.
- **Autocorrelation**: Row-level Pearson/Spearman overstates significance because
  consecutive samples are correlated. Prefer session aggregates or models that
  respect grouping (mixed effects, sequence models with session boundaries).
- **Class imbalance**: Rare labels (e.g. ``stress_label=high``, ``Stressed``)
  dominate metrics if ignored; use stratified session splits, class weights, or
  resampling — and report per-class recall, not accuracy alone.
- **Ordinal label maps**: ``STRESS_ORDINAL`` / ``PHYSICAL_ORDINAL`` /
  ``EMOTIONAL_ORDINAL`` encode *direction* for correlation only; they are not
  validated psychometric scales. Spearman on ordinals is exploratory, not causal.
- **Multicollinearity**: HRV lags, rolling means, and deltas correlate highly;
  high |r| pairs flagged by ``CORR_THRESHOLD`` inform regularization / feature selection.

Run::

    python InitialAnalysis.py
"""

from __future__ import annotations

import json
import textwrap
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Suppress noisy pandas/seaborn FutureWarnings during batch plotting (no effect on numerics).
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Anchor all paths to this script's directory so the pipeline is relocatable.
SCRIPT_DIR = Path(__file__).resolve().parent
# Default pilot export; one row ≈ one time slice within a recording session.
CSV_PATH = SCRIPT_DIR / "mindpulse-pilot-sessions-2026-06-09.csv"
# Artifact root consumed by ExplanableAI / InferenceModel and human reviewers.
OUTPUT_DIR = SCRIPT_DIR / "analysis_output"

# Grouping keys — must never enter feature matrices (would leak identity / split structure).
ID_COLS = ["session_id", "case_id", "participant_id"]
# Supervised targets; excluded from X but used for imbalance and target-correlation EDA.
LABEL_COLS = ["physical_state_label", "emotional_state_label", "stress_label"]
# Binary event markers — often sparse; kept out of default feature set unless modeled explicitly.
EVENT_COLS = [
    "event_hrv_drop_flag",
    "event_hr_spike_flag",
    "event_stress_onset_flag",
    "event_emotion_spike_flag",
]
# Columns dropped from correlation: empty, constant, or metadata not suitable as regressors.
DROP_COLS = [
    "signal_quality_index",
    "activity_level",
    "cognitive_readiness_encoded",
]
# |Pearson r| above this → multicollinearity / redundancy watchlist (typical threshold 0.8–0.9).
CORR_THRESHOLD = 0.85
# Cap horizontal bar charts so only the strongest feature–target associations are shown.
TOP_N_FEATURES = 25

# Ordinal maps for label correlation (directional, not ground truth).
# Stress: monotonic intensity low → high for Spearman vs vitals.
STRESS_ORDINAL = {"low": 0, "elevated": 1, "high": 2}
# Physical: Recovery (rest) < Focused (task) < Stressed (overload) — exploratory ordering.
PHYSICAL_ORDINAL = {"Recovery": 0, "Focused": 1, "Stressed": 2}
# Emotional: Neutral baseline; Positive/Negative as symmetric extremes (simplifying assumption).
EMOTIONAL_ORDINAL = {"Neutral": 0, "Positive": 1, "Negative": 2}


def ensure_output_dir() -> None:
    """Create the analysis output directory if it does not exist.

  Returns:
      None. Side effect: ``OUTPUT_DIR`` exists and is writable.

  ML rationale:
      Downstream steps assume a stable artifact root; failing early on missing
      parent paths avoids partial runs with silent plot/CSV write failures.
  """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the pilot session CSV into a DataFrame.

  Args:
      path: Filesystem path to the exported session CSV.

  Returns:
      Raw dataframe as read from CSV (types may be object until ``coerce_numeric``).

  ML rationale:
      ``low_memory=False`` avoids mixed-type inference across chunks, which can
      silently split one logical column into multiple dtypes in large exports.
  """
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    print(f"Loaded {len(df):,} rows x {len(df.columns)} columns from {path.name}")
    return df


def coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Cast non-ID, non-label columns to numeric where possible.

  Args:
      df: Input dataframe, typically right after ``load_dataset``.

  Returns:
      Copy of ``df`` with numeric coercion on feature-like columns; IDs and labels unchanged.

  ML rationale:
      Correlation and ``describe`` require numeric dtypes. ``errors='coerce'``
      turns bad tokens into NaN rather than dropping entire columns, preserving
      missingness for the quality profile.
  """
    out = df.copy()
    for col in out.columns:
        # Preserve categorical labels and identifiers as-is for stratification EDA.
        if col in ID_COLS or col in LABEL_COLS:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def profile_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-column missing counts and percentages.

  Args:
      df: Coerced dataframe.

  Returns:
      DataFrame indexed by column name with ``missing_count`` and ``missing_pct``,
      sorted descending by ``missing_pct``; only columns with any missing values.

  ML rationale:
      High missing rates on sensor channels (e.g. HRV during motion) inform
      imputation vs drop decisions and whether a feature is viable at inference.
  """
    missing = df.isna().sum()
    pct = (missing / len(df) * 100).round(2)
    profile = (
        pd.DataFrame({"missing_count": missing, "missing_pct": pct})
        .query("missing_count > 0")
        .sort_values("missing_pct", ascending=False)
    )
    return profile


def session_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one row per ``session_id`` with duration, labels, and vital means.

  Args:
      df: Row-level session data.

  Returns:
      Session-level table: row count, duration, mode labels, mean HR/HRV/focus.

  ML rationale:
      Session is the natural **inference and CV split unit**. Mode labels approximate
      the dominant state within a session; means summarize central tendency for
      comparing cohorts without autocorrelation inflation from every row.
  """
    grouped = (
        df.groupby("session_id", as_index=False)
        .agg(
            rows=("time_index", "count"),
            duration_ms=("relative_time_ms", "max"),
            participant_id=("participant_id", "first"),
            case_id=("case_id", "first"),
            # Mode = most frequent label in session (robust to brief mis-labels).
            physical_state_label=("physical_state_label", lambda s: s.mode().iloc[0]),
            emotional_state_label=("emotional_state_label", lambda s: s.mode().iloc[0]),
            stress_label=("stress_label", lambda s: s.mode().iloc[0]),
            mean_hr=("heart_rate_bpm", "mean"),
            mean_hrv=("hrv_rmssd_ms", "mean"),
            mean_focus=("focus_index", "mean"),
        )
        .assign(duration_sec=lambda x: x["duration_ms"] / 1000)
    )
    return grouped


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Select numeric columns suitable as correlation / summary features.

  Args:
      df: Dataframe possibly including ordinals from ``add_target_ordinals``.

  Returns:
      List of column names: numeric dtype, not in ID/label/drop lists or timestamps.

  ML rationale:
      Excludes leakage columns and engineered ordinals used only as correlation
      targets. Constant or all-NaN columns are filtered later in ``correlation_matrix``.
  """
    exclude = set(
        ID_COLS
        + LABEL_COLS
        + DROP_COLS
        + ["timestamp_ms", "stress_ordinal", "physical_ordinal", "emotional_ordinal"]
    )
    cols = []
    for col in df.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def numeric_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Descriptive statistics for candidate feature columns.

  Args:
      df: Row-level data.
      cols: Feature names from ``feature_columns``.

  Returns:
      Transposed ``describe`` output plus ``zeros_pct`` and ``unique`` counts.

  ML rationale:
      Extreme skew, many zeros, or low cardinality flag candidates for log transform,
      clipping, or exclusion before tree/linear models.
  """
    summary = df[cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    summary["zeros_pct"] = (df[cols] == 0).mean().mul(100).round(2)
    summary["unique"] = df[cols].nunique()
    return summary.round(4)


def label_distribution(df: pd.DataFrame, level: str = "row") -> dict[str, pd.DataFrame]:
    """Compute class counts and percentages for each label column.

  Args:
      df: Row-level session data.
      level: ``"row"`` for per-sample imbalance; ``"session"`` for per-session
          imbalance via ``session_summary`` (mode label per session).

  Returns:
      Dict mapping each ``LABEL_COLS`` name to a DataFrame with ``count`` and ``pct``.

  ML rationale:
      Row-level imbalance often **overstates** minority classes because long
      stressed segments contribute many rows; session-level counts guide
      stratified split design closer to deployment prevalence.
  """
    dist: dict[str, pd.DataFrame] = {}
    data = df if level == "row" else session_summary(df)
    for col in LABEL_COLS:
        counts = data[col].value_counts(dropna=False)
        dist[col] = pd.DataFrame(
            {
                "count": counts,
                "pct": (counts / counts.sum() * 100).round(2),
            }
        )
    return dist


def add_target_ordinals(df: pd.DataFrame) -> pd.DataFrame:
    """Map categorical labels to integer ordinals for correlation with features.

  Args:
      df: Dataframe containing ``LABEL_COLS``.

  Returns:
      Copy with ``stress_ordinal``, ``physical_ordinal``, ``emotional_ordinal``.

  ML rationale:
      Enables Spearman/Pearson vs continuous vitals in ``target_correlations``.
      Unmapped labels become NaN and are dropped pairwise — check for unseen categories.
  """
    out = df.copy()
    out["stress_ordinal"] = out["stress_label"].map(STRESS_ORDINAL)
    out["physical_ordinal"] = out["physical_state_label"].map(PHYSICAL_ORDINAL)
    out["emotional_ordinal"] = out["emotional_state_label"].map(EMOTIONAL_ORDINAL)
    return out


def correlation_matrix(df: pd.DataFrame, cols: list[str], method: str) -> pd.DataFrame:
    """Pairwise correlation matrix over usable numeric features.

  Args:
      df: Data at row or session granularity.
      cols: Candidate feature column names.
      method: ``"pearson"`` (linear) or ``"spearman"`` (monotonic rank).

  Returns:
      Symmetric correlation matrix; empty columns (all NaN or constant) omitted.

  ML rationale:
      Drops zero-variance features to avoid NaN diagonals and meaningless pairs.
      Method choice: Pearson for roughly linear physiology links; Spearman when
      ordinals or heavy-tailed distributions dominate.
  """
    usable = [c for c in cols if df[c].notna().sum() > 0 and df[c].nunique(dropna=True) > 1]
    return df[usable].corr(method=method)


def top_correlated_pairs(corr: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """List feature pairs with |correlation| at or above threshold.

  Args:
      corr: Square correlation matrix from ``correlation_matrix``.
      threshold: Minimum absolute correlation (see ``CORR_THRESHOLD``).

  Returns:
      DataFrame with ``feature_a``, ``feature_b``, ``correlation``; sorted by |r| desc.

  ML rationale:
      Identifies redundant lag/rolling/delta families for L1/L2 regularization,
      VIF review, or keeping one representative per correlated cluster.
  """
    pairs = []
    columns = corr.columns.tolist()
    for i, a in enumerate(columns):
        for b in columns[i + 1 :]:  # Upper triangle only — avoid duplicate (a,b)/(b,a).
            value = corr.loc[a, b]
            if pd.notna(value) and abs(value) >= threshold:
                pairs.append({"feature_a": a, "feature_b": b, "correlation": round(value, 4)})
    return pd.DataFrame(pairs).sort_values("correlation", key=abs, ascending=False)


def target_correlations(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Bivariate Pearson and Spearman between each feature and each ordinal target.

  Args:
      df: Must contain ``stress_ordinal``, ``physical_ordinal``, ``emotional_ordinal``.
      feature_cols: Predictor column names (row- or session-level).

  Returns:
      Long table: ``target``, ``feature``, ``pearson``, ``spearman``, ``abs_spearman``;
      sorted per target by |Spearman| descending. Empty if no stable pairs.

  ML rationale:
      Minimum n=30 and >1 unique feature values reduce unstable correlations on
      sparse sessions. Spearman preferred for ranking feature importance in EDA
      because it is robust to outliers common in wearable HR/HRV streams.
  """
    targets = ["stress_ordinal", "physical_ordinal", "emotional_ordinal"]
    rows = []
    for target in targets:
        for feat in feature_cols:
            if feat not in df.columns or feat == target:
                continue
            sub = df[[feat, target]].dropna()
            feat_series = sub.iloc[:, 0]
            target_series = sub.iloc[:, 1]
            # Skip degenerate slices — correlation undefined or meaningless.
            if len(sub) < 30 or feat_series.nunique() <= 1:
                continue
            pearson = feat_series.corr(target_series, method="pearson")
            spearman = feat_series.corr(target_series, method="spearman")
            rows.append(
                {
                    "target": target.replace("_ordinal", ""),
                    "feature": feat,
                    "pearson": round(pearson, 4),
                    "spearman": round(spearman, 4),
                    "abs_spearman": round(abs(spearman), 4),
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["target", "abs_spearman"], ascending=[True, False])


def session_level_features(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse time series to one row per session via distributional aggregates.

  Args:
      df: Row-level data with ``session_id`` and vitals.

  Returns:
      Session index: ``{vital}_{agg}`` columns joined with mode labels and ordinals.

  ML rationale:
      Mean/std/min/max capture central tendency and variability within a session,
      aligning feature space with **session-scoped classification** and reducing
      temporal autocorrelation that inflates row-level target correlations.
  """
    agg_map = {
        "heart_rate_bpm": ["mean", "std", "min", "max"],
        "hrv_rmssd_ms": ["mean", "std", "min", "max"],
        "focus_index": ["mean", "std", "min", "max"],
        "spo2_percent": ["mean", "std"],
        "sensor_confidence": ["mean"],
        "valence_score": ["mean", "std"],
        "negative_emotion_score": ["mean"],
        "positive_emotion_score": ["mean"],
        "age": ["first"],  # Static demographics — constant within participant/session.
        "gender_encoded": ["first"],
    }
    existing = {k: v for k, v in agg_map.items() if k in df.columns}
    flat = df.groupby("session_id").agg(existing)
    flat.columns = ["_".join(col).strip() for col in flat.columns.to_flat_index()]
    labels = (
        df.groupby("session_id")[LABEL_COLS + ["stress_ordinal", "physical_ordinal", "emotional_ordinal"]]
        .agg(lambda s: s.mode().iloc[0])
    )
    return flat.join(labels)


def plot_correlation_heatmap(corr: pd.DataFrame, title: str, filename: str, max_features: int = 30) -> None:
    """Save a Pearson/Spearman heatmap for the most variable features.

  Args:
      corr: Square correlation matrix.
      title: Plot title (row- vs session-level context).
      filename: PNG basename under ``OUTPUT_DIR``.
      max_features: Max features by column variance in ``corr`` (readability cap).

  Returns:
      None. Writes PNG to ``OUTPUT_DIR / filename``.

  ML rationale:
      Full feature heatmaps are unreadable and redundant; variance-based subset
      surfaces the most discriminative correlation structure for manual review.
  """
    if corr.empty:
        return
    # Keep most variable features for readable heatmap
    variances = corr.columns.to_series().map(lambda c: corr[c].var() if c in corr else 0)
    keep = variances.sort_values(ascending=False).head(max_features).index.tolist()
    sub = corr.loc[keep, keep]

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        sub,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.2,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, pad=12)
    plt.xticks(rotation=60, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_label_bars(dist: dict[str, pd.DataFrame], level: str) -> None:
    """Bar charts of label counts for physical, emotional, and stress targets.

  Args:
      dist: Output of ``label_distribution`` for the given ``level``.
      level: ``"row"`` or ``"session"`` — embedded in title and filename.

  Returns:
      None. Saves ``label_distribution_{level}.png``.

  ML rationale:
      Visual imbalance check complements numeric tables; severe skew motivates
      class weights and per-class metrics in downstream training.
  """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, LABEL_COLS):
        data = dist[col].reset_index(names=col)
        sns.barplot(data=data, x=col, y="count", hue=col, ax=ax, palette="muted", legend=False)
        ax.set_title(f"{col} ({level})")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle(f"Label distribution — {level} level", y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / f"label_distribution_{level}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_top_target_correlations(target_corr: pd.DataFrame) -> None:
    """Horizontal bar charts of top |Spearman| features per ordinal target.

  Args:
      target_corr: Output of ``target_correlations``.

  Returns:
      None. Saves ``top_feature_target_correlations.png``.

  ML rationale:
      Quick sanity check that vitals align with expected physiology (e.g. HRV ↓
      with stress). Color by sign highlights opposing vs supporting associations.
  """
    if target_corr.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    for ax, target in zip(axes, sorted(target_corr["target"].unique())):
        sub = target_corr[target_corr["target"] == target].head(TOP_N_FEATURES)
        colors = sub["spearman"].apply(lambda x: "#c44e52" if x < 0 else "#4c72b0")
        ax.barh(sub["feature"], sub["spearman"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"Top |Spearman| vs {target}")
        ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_feature_target_correlations.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_numeric_distributions(df: pd.DataFrame, cols: list[str]) -> None:
    """Histograms + KDE for core vitals and scores at row level.

  Args:
      df: Row-level data.
      cols: Full feature list; only a fixed subset of "key" vitals are plotted.

  Returns:
      None. Saves ``key_feature_distributions.png``.

  ML rationale:
      Reveals skew, multimodality, and sensor floor/ceiling effects that inform
      scaling (StandardScaler vs RobustScaler) and outlier handling.
  """
    key_cols = [
        c
        for c in [
            "heart_rate_bpm",
            "hrv_rmssd_ms",
            "focus_index",
            "spo2_percent",
            "valence_score",
            "sensor_confidence",
        ]
        if c in cols
    ]
    if not key_cols:
        return
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for ax, col in zip(axes, key_cols):
        sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#4c72b0")
        ax.set_title(col)
    for ax in axes[len(key_cols) :]:
        ax.axis("off")
    fig.suptitle("Key feature distributions (row level)", y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "key_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_stressed_vs_focused(df: pd.DataFrame) -> None:
    """Boxplots comparing key vitals between Focused and Stressed physical labels.

  Args:
      df: Row-level data with ``physical_state_label``.

  Returns:
      None. Saves ``focused_vs_stressed_boxplots.png``.

  ML rationale:
      Contrasts the two task-relevant physical states (excluding Recovery) to
      validate separability of HR/HRV/focus before investing in classifiers.
      Row-level plots are optimistic due to autocorrelation — pair with session EDA.
  """
    compare_cols = ["heart_rate_bpm", "hrv_rmssd_ms", "focus_index", "spo2_percent"]
    compare_cols = [c for c in compare_cols if c in df.columns]
    if not compare_cols:
        return

    subset = df[df["physical_state_label"].isin(["Focused", "Stressed"])].copy()
    melted = subset.melt(
        id_vars=["physical_state_label"],
        value_vars=compare_cols,
        var_name="feature",
        value_name="value",
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.boxplot(
        data=melted,
        x="feature",
        y="value",
        hue="physical_state_label",
        palette={"Focused": "#4c72b0", "Stressed": "#c44e52"},
        ax=ax,
    )
    ax.set_title("Focused vs Stressed — key vitals (row level)")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "focused_vs_stressed_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    df: pd.DataFrame,
    sessions: pd.DataFrame,
    missing: pd.DataFrame,
    num_summary: pd.DataFrame,
    row_dist: dict[str, pd.DataFrame],
    session_dist: dict[str, pd.DataFrame],
    pearson_pairs: pd.DataFrame,
    row_target_corr: pd.DataFrame,
    session_target_corr: pd.DataFrame,
) -> None:
    """Assemble and write the human-readable INITIAL_ANALYSIS_REPORT.md.

  Args:
      df: Full row-level dataframe.
      sessions: Output of ``session_summary``.
      missing: Output of ``profile_missing``.
      num_summary: Output of ``numeric_summary``.
      row_dist: Row-level label distributions.
      session_dist: Session-level label distributions.
      pearson_pairs: High-|r| feature pairs at row level.
      row_target_corr: Feature–target correlations at row level.
      session_target_corr: Feature–target correlations at session level.

  Returns:
      None. Writes ``OUTPUT_DIR / INITIAL_ANALYSIS_REPORT.md``.

  ML rationale:
      Captures inventory, imbalance, multicollinearity, and analyst notes in one
      artifact for modelers who may not re-run this script; encodes split-by-session
      and imbalance guidance for reproducible downstream experiments.
  """
    lines = [
        "# Initial Analysis Report — MindPulse Pilot Sessions",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## 1. Dataset inventory",
        "",
        f"- **Rows:** {len(df):,}",
        f"- **Columns:** {len(df.columns)}",
        f"- **Sessions:** {df['session_id'].nunique():,}",
        f"- **Participants:** {df['participant_id'].nunique():,}",
        f"- **Cases:** {df['case_id'].nunique():,}",
        f"- **Median session length:** {sessions['rows'].median():.0f} rows "
        f"({sessions['duration_sec'].median():.1f} s)",
        "",
        "## 2. Data quality",
        "",
        "Columns with missing values:",
        "",
    ]
    if missing.empty:
        lines.append("- None")
    else:
        lines.append(missing.to_string())
    lines.extend(
        [
            "",
            "**Dropped from correlation (empty or constant):** "
            + ", ".join(DROP_COLS),
            "",
            "## 3. Target imbalance (row level)",
            "",
        ]
    )
    for col in LABEL_COLS:
        lines.append(f"### `{col}`")
        lines.append("")
        lines.append(row_dist[col].to_string())
        lines.append("")

    lines.extend(["## 4. Target imbalance (session level)", ""])
    for col in LABEL_COLS:
        lines.append(f"### `{col}`")
        lines.append("")
        lines.append(session_dist[col].to_string())
        lines.append("")

    lines.extend(
        [
            "## 5. Multicollinearity watchlist",
            "",
            f"Feature pairs with |Pearson| ≥ {CORR_THRESHOLD}:",
            "",
        ]
    )
    if pearson_pairs.empty:
        lines.append("- No pairs above threshold.")
    else:
        lines.append(pearson_pairs.head(30).to_string(index=False))

    lines.extend(
        [
            "",
            "## 6. Strongest row-level feature ↔ target associations (Spearman)",
            "",
            "Ordinal maps: stress low=0/elevated=1/high=2; physical Recovery=0/Focused=1/Stressed=2; "
            "emotional Neutral=0/Positive=1/Negative=2.",
            "",
        ]
    )
    for target in ["stress", "physical", "emotional"]:
        lines.append(f"### `{target}`")
        lines.append("")
        sub = row_target_corr[row_target_corr["target"] == target].head(15)
        lines.append(sub.to_string(index=False) if not sub.empty else "- No stable correlations.")
        lines.append("")

    lines.extend(
        [
            "## 7. Session-level feature ↔ target associations (Spearman)",
            "",
            "Aggregated per session (mean/std/min/max) to reduce temporal autocorrelation.",
            "",
        ]
    )
    for target in ["stress", "physical", "emotional"]:
        lines.append(f"### `{target}`")
        lines.append("")
        sub = session_target_corr[session_target_corr["target"] == target].head(15)
        lines.append(sub.to_string(index=False) if not sub.empty else "- No stable correlations.")
        lines.append("")

    lines.extend(
        [
            "## 8. Analyst notes for downstream ML",
            "",
            textwrap.dedent(
                """
                1. **Split by `session_id`** (or `case_id`) — never random row splits.
                2. **Class imbalance** is severe for `stress_label=high` and `physical_state_label=Stressed`; use stratified session splits, class weights, or resampling.
                3. **Temporal autocorrelation** inflates row-level correlations; prefer session aggregates or sequence models with proper grouping.
                4. **Redundant features** (HRV lags, rolling means, deltas) will correlate highly — consider PCA, regularization, or feature selection.
                5. **Primary stress signal** in this cohort: low `hrv_rmssd_ms`, low `focus_index`, high `heart_rate_bpm`, `mental_load_encoded`, `autonomic_state_encoded`.
                6. **Emotion features** are mostly neutral-dominant; emotion targets have limited positive/negative examples.
                """
            ).strip(),
            "",
            "## 9. Artifacts",
            "",
            "- `correlation_pearson.csv`, `correlation_spearman.csv`",
            "- `high_correlation_pairs.csv`",
            "- `target_correlations_row.csv`, `target_correlations_session.csv`",
            "- `numeric_summary.csv`, `session_summary.csv`, `missing_profile.csv`",
            "- PNG plots in this folder",
            "",
        ]
    )

    (OUTPUT_DIR / "INITIAL_ANALYSIS_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def print_console_summary(
    df: pd.DataFrame,
    sessions: pd.DataFrame,
    missing: pd.DataFrame,
    pearson_pairs: pd.DataFrame,
    row_target_corr: pd.DataFrame,
    session_target_corr: pd.DataFrame,
) -> None:
    """Print a compact terminal summary after the pipeline completes.

  Args:
      df: Row-level dataframe.
      sessions: Session summary table.
      missing: Missingness profile.
      pearson_pairs: High-correlation feature pairs.
      row_target_corr: Row-level target correlations.
      session_target_corr: Session-level target correlations.

  Returns:
      None. Prints to stdout.

  ML rationale:
      Gives operators immediate feedback on cohort size, imbalance, redundancy,
      and stress-related signals without opening CSV/PNG artifacts.
  """
    print("\n" + "=" * 72)
    print("MINDPULSE PILOT - INITIAL ANALYSIS SUMMARY")
    print("=" * 72)
    print(f"Sessions: {df['session_id'].nunique():,} | Participants: {df['participant_id'].nunique():,}")
    print(f"Median session duration: {sessions['duration_sec'].median():.1f}s ({sessions['rows'].median():.0f} rows)")

    print("\n--- Label balance (row level) ---")
    for col in LABEL_COLS:
        vc = df[col].value_counts(normalize=True).mul(100).round(1)
        print(f"{col}: {vc.to_dict()}")

    if not missing.empty:
        print("\n--- Missing columns ---")
        print(missing.head(10).to_string())

    print(f"\n--- High-correlation pairs (|r| >= {CORR_THRESHOLD}) ---")
    print(pearson_pairs.head(10).to_string(index=False) if not pearson_pairs.empty else "None")

    print("\n--- Top row-level Spearman correlations with stress ---")
    stress = row_target_corr[row_target_corr["target"] == "stress"].head(8)
    print(stress.to_string(index=False) if not stress.empty else "None")

    print("\n--- Top session-level Spearman correlations with stress ---")
    stress_s = session_target_corr[session_target_corr["target"] == "stress"].head(8)
    print(stress_s.to_string(index=False) if not stress_s.empty else "None")

    print(f"\nArtifacts saved to: {OUTPUT_DIR}")
    print("=" * 72 + "\n")


def main() -> None:
    """Run the full initial analysis pipeline: load → profile → correlate → plot → report.

  Returns:
      None. All artifacts written under ``OUTPUT_DIR``.

  ML rationale:
      Orchestrates row- and session-level EDA in one pass so modelers get both
      high-n exploratory correlations and less biased session-scoped signals.
  """
    # --- Setup: output dir and consistent plot styling ---
    ensure_output_dir()
    sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)

    # --- Ingest: load CSV, coerce numerics, add ordinal targets for correlation ---
    df = load_dataset(CSV_PATH)
    df = coerce_numeric(df)
    df = add_target_ordinals(df)

    feature_cols = feature_columns(df)
    sessions = session_summary(df)

    # --- Profiles: missingness, numeric describe, label imbalance (row + session) ---
    missing = profile_missing(df)
    num_summary = numeric_summary(df, feature_cols)
    row_dist = label_distribution(df, level="row")
    session_dist = label_distribution(df, level="session")

    missing.to_csv(OUTPUT_DIR / "missing_profile.csv")
    num_summary.to_csv(OUTPUT_DIR / "numeric_summary.csv")
    sessions.to_csv(OUTPUT_DIR / "session_summary.csv", index=False)

    # --- Correlations (row level): feature–feature and feature–target ---
    # Note: row-level r is optimistic due to within-session autocorrelation.
    pearson = correlation_matrix(df, feature_cols, method="pearson")
    spearman = correlation_matrix(df, feature_cols, method="spearman")
    pearson.to_csv(OUTPUT_DIR / "correlation_pearson.csv")
    spearman.to_csv(OUTPUT_DIR / "correlation_spearman.csv")

    pearson_pairs = top_correlated_pairs(pearson, CORR_THRESHOLD)
    pearson_pairs.to_csv(OUTPUT_DIR / "high_correlation_pairs.csv", index=False)

    row_target_corr = target_correlations(df, feature_cols)
    row_target_corr.to_csv(OUTPUT_DIR / "target_correlations_row.csv", index=False)

    # --- Session-level track: aggregate features, then correlate (reduced autocorrelation) ---
    session_df = session_level_features(df)
    session_feature_cols = [
        c
        for c in session_df.columns
        if c not in ID_COLS + LABEL_COLS + ["stress_ordinal", "physical_ordinal", "emotional_ordinal"]
        and pd.api.types.is_numeric_dtype(session_df[c])
        and session_df[c].nunique(dropna=True) > 1
    ]
    session_target_corr = target_correlations(session_df, session_feature_cols)
    session_target_corr.to_csv(OUTPUT_DIR / "target_correlations_session.csv", index=False)

    session_pearson = correlation_matrix(session_df, session_feature_cols, method="pearson")
    session_pearson.to_csv(OUTPUT_DIR / "correlation_session_pearson.csv")

    # --- Visualization: heatmaps, imbalance bars, target bars, distributions, boxplots ---
    plot_correlation_heatmap(pearson, "Row-level Pearson correlation (top features)", "heatmap_pearson_row.png")
    plot_correlation_heatmap(
        session_pearson,
        "Session-level Pearson correlation (aggregated features)",
        "heatmap_pearson_session.png",
        max_features=20,
    )
    plot_label_bars(row_dist, level="row")
    plot_label_bars(session_dist, level="session")
    plot_top_target_correlations(row_target_corr)
    plot_numeric_distributions(df, feature_cols)
    plot_stressed_vs_focused(df)

    # --- Machine-readable snapshot for CI / downstream scripts ---
    snapshot = {
        "rows": len(df),
        "sessions": int(df["session_id"].nunique()),
        "participants": int(df["participant_id"].nunique()),
        "feature_count": len(feature_cols),
        "high_corr_pairs": int(len(pearson_pairs)),
        "stress_high_pct_row": round(float((df["stress_label"] == "high").mean() * 100), 2),
        "stressed_physical_pct_row": round(float((df["physical_state_label"] == "Stressed").mean() * 100), 2),
    }
    (OUTPUT_DIR / "analysis_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    # --- Human report and terminal summary ---
    write_markdown_report(
        df=df,
        sessions=sessions,
        missing=missing,
        num_summary=num_summary,
        row_dist=row_dist,
        session_dist=session_dist,
        pearson_pairs=pearson_pairs,
        row_target_corr=row_target_corr,
        session_target_corr=session_target_corr,
    )

    print_console_summary(
        df=df,
        sessions=sessions,
        missing=missing,
        pearson_pairs=pearson_pairs,
        row_target_corr=row_target_corr,
        session_target_corr=session_target_corr,
    )


if __name__ == "__main__":
    main()
