"""Check that scripts/scoring.py reproduces every frozen label.

Usage: python scripts/check_scoring.py <frozen grid csv> [label column]
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import parse_answer, is_correct

path = sys.argv[1]
col = sys.argv[2] if len(sys.argv) > 2 else "correct_int"
d = pd.read_csv(path, keep_default_na=False)
parsed = [parse_answer(t, b) for t, b in zip(d.raw_response, d.benchmark)]
score = [is_correct(p, r, b) for p, r, b in zip(parsed, d.reference_answer, d.benchmark)]
frozen = pd.to_numeric(d[col], errors="coerce").fillna(0).astype(int)
bad = int((pd.Series(score) != frozen).sum())
print(f"{len(d)} rows; labels reproduced: {len(d) - bad}; mismatches: {bad}")
sys.exit(1 if bad else 0)
