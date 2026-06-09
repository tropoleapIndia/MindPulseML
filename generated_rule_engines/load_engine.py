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
