"""External models (preds/ext/<name>/ of a GPU run) next to our XLM-R v2 + hybrid on dev, test_a, test_b, test_c.

For every external system: its own spans mapped to our 4 categories (mapping / threshold chosen on dev by
external_models.py select), and the same with our hybrid layer on top (<split>.hybrid.jsonl). Official test: not scored.
Usage: python scripts/ext_table.py --run runs/<date> --out docs/results/external_models.md"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "data")]
import evaluate as ev  # noqa: E402
from compare_methods import predictions  # noqa: E402

SPLITS = ["dev", "test_a", "test_b", "test_c"]
TYPES = ["ОСОБА", "АДРЕСА", "НОМЕР", "ІНФОРМАЦІЯ"]


def load(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open(encoding="utf-8")]


def score(truth: list[dict], preds: list[dict]) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return ev.evaluate(truth, preds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    truth = {s: load(ROOT / f"data/synthetic/{s}.jsonl") for s in SPLITS}
    systems = {}
    ours = args.run / "preds/train_v2/eval_v2"
    systems["XLM-R v2 + hybrid (ours)"] = {s: predictions(truth[s], ours / f"{s}.raw.jsonl", True) for s in SPLITS}
    for d in sorted((args.run / "preds/ext").iterdir()):
        for suffix, label in (("", ""), (".hybrid", " + our hybrid")):
            files = {s: d / f"{s}{suffix}.jsonl" for s in SPLITS}
            if all(f.exists() for f in files.values()):
                systems[d.name + label] = {s: load(f) for s, f in files.items()}
    res = {name: {s: score(truth[s], p[s]) for s in SPLITS} for name, p in systems.items()}
    lines = ["# External models vs XLM-R v2 + hybrid (internal sets only)\n",
             "Relaxed macro F1 (strict in brackets).\n",
             "| System | " + " | ".join(SPLITS) + " | risk test_a |", "|---|" + "---:|" * (len(SPLITS) + 1)]
    for name, r in res.items():
        cells = [f"{r[s]['ner_relaxed']['macro']['f1']:.3f} ({r[s]['ner_strict']['macro']['f1']:.3f})" for s in SPLITS]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {r['test_a']['deanonymization_risk_by_name']:.3f} |")
    lines += ["\n## test_a, relaxed F1 by category\n", "| System | " + " | ".join(TYPES) + " |",
              "|---|" + "---:|" * len(TYPES)]
    for name, r in res.items():
        lines.append(f"| {name} | " + " | ".join(f"{r['test_a']['ner_relaxed']['per_type'][t]['f1']:.3f}" for t in TYPES) + " |")
    cfgs = []
    for d in sorted((args.run / "preds/ext").iterdir()):
        c = d / "config.json"
        if c.exists():
            cfg = json.loads(c.read_text())
            cfgs.append(f"- {d.name}: threshold {cfg.get('threshold')}, dev relaxed at selection {cfg.get('dev_relaxed_macro_f1')}")
    lines += ["\n## Mapping / threshold (chosen on dev)\n"] + cfgs
    out = "\n".join(lines) + "\n"
    print(out)
    if args.out:
        args.out.write_text(out, encoding="utf-8")


if __name__ == "__main__":
    main()
