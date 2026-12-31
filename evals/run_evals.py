#!/usr/bin/env python3
"""Run the full experiment and write byte-stable eval_report.json.

Sorted keys, rounded floats, no timestamps: identical across runs.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tokenizer_kit.experiment import run_experiment


def main():
    report = run_experiment()
    out = Path(__file__).parent / "eval_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    for key, row in report["bpe"].items():
        print(f"{key}: tokens/word={row['tokens_per_word_eval']} "
              f"byte-fallback={row['byte_fallback_rate_eval']}")
    for name, acc in report["downstream_accuracy"].items():
        print(f"{name}: id={acc['id']} morphology={acc['morphology_help']} "
              f"control={acc['control_no_help']}")
    print(f"summary: {report['summary']}")
    print(f"checks: {report['checks']}")
    assert all(report["checks"].values()), "a headline check failed"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
