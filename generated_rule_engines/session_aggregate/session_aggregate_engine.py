"""
AUTO-GENERATED rule engine: session_aggregate
Version: 1.0.0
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

from InferenceModel import RuleThresholds, SessionAggregateEngine

ENGINE_ID = "session_aggregate"
THRESHOLDS_PATH = Path(__file__).parent / "thresholds.json"
RULES_PATH = Path(__file__).parent / "session_aggregate.rules.json"


def load_thresholds() -> RuleThresholds:
    data = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    return RuleThresholds(**data)


def load_engine():
    return SessionAggregateEngine(load_thresholds())


def predict(sample: dict[str, Any] | pd.Series):
    engine = load_engine()
    return engine.predict_session(sample)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=f"Run {ENGINE_ID} on a JSON sample")
    parser.add_argument("sample_json", nargs="?", help="Path to JSON row dict")
    args = parser.parse_args()
    if args.sample_json:
        row = json.loads(Path(args.sample_json).read_text(encoding="utf-8"))
    else:
        row = {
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
        }
    pred = predict(row)
    print(json.dumps(pred.as_dict(), indent=2))
