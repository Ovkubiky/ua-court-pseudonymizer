"""Old vs new method on the internal tests and on the atypical-name pairs (test_a -> test_c).

    old  XLM-R trained on synthetic v1, raw model spans (as in the final run, official F1 0.748)
    new  XLM-R trained on synthetic v2 + hybrid layer (scripts/hybrid.py: boundary repair + rules)
    B    XLM-R trained on v3 = v2 train + hard name shapes (scripts/build_train_hard.py) + hybrid layer
         (shown when the run has its predictions)

Both are rebuilt from the raw model spans written by `ner_baseline.py infer --raw-output`, so the hybrid layer is
the only difference in post-processing and pseudonyms come from the same function (scripts/pseudonyms.py).

    python scripts/compare_methods.py --run runs/<date> --out docs/results/compare_methods.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid  # noqa: E402
import slice_eval as se  # noqa: E402
from pseudonyms import assign_pseudonyms  # noqa: E402

# name -> (raw predictions folder inside the run, apply the hybrid layer)
METHODS = {"1: XLM-R v1": ("preds/train_v1/eval_v2", False),
           "XLM-R v2, no hybrid": ("preds/train_v2/eval_v2", False),
           "2: XLM-R v2 + hybrid": ("preds/train_v2/eval_v2", True),
           "2B: XLM-R v3 + hybrid": ("preds/train_v3/eval_v2", True)}
SPLITS = ["dev", "test_a", "test_b"]           # internal tests with a realistic distribution
TYPES = ["ОСОБА", "АДРЕСА", "НОМЕР", "ІНФОРМАЦІЯ"]


def predictions(truth: list[dict], raw_path: Path, use_hybrid: bool) -> list[dict]:
    raw = {str(r["id"]): [tuple(s) for s in r["spans"]] for r in se.load_jsonl(raw_path)}
    out = []
    for row in truth:
        spans = raw[str(row["id"])]
        if use_hybrid:
            spans = hybrid.combine(row["original"], spans)
        out.append({"id": row["id"], "annotations": assign_pseudonyms(row["original"], spans)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="folder copied from the GPU (scripts/vast_sync.sh pull)")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "synthetic")
    ap.add_argument("--out", type=Path, default=None, help="markdown report")
    args = ap.parse_args()

    global METHODS
    METHODS = {m: v for m, v in METHODS.items() if (args.run / v[0] / "test_c.raw.jsonl").exists()}
    print("methods:", ", ".join(METHODS))
    ev = se.evaluator()
    lines = []
    # 1. whole internal tests: the official evaluator
    for split in SPLITS:
        truth = se.load_jsonl(args.data_dir / f"{split}.jsonl")
        res = {m: ev.evaluate(truth, predictions(truth, args.run / d / f"{split}.raw.jsonl", h))
               for m, (d, h) in METHODS.items()}
        lines += [f"\n### {split} ({len(truth)} docs)\n", "| Metric | " + " | ".join(METHODS) + " |",
                  "|---|" + "---:|" * len(METHODS)]
        rows = [("Relaxed macro F1", lambda r: r["ner_relaxed"]["macro"]["f1"]),
                ("Strict macro F1", lambda r: r["ner_strict"]["macro"]["f1"]),
                ("Deanonymization risk", lambda r: r["deanonymization_risk_by_name"])]
        rows += [(f"{t} F1 (relaxed)", lambda r, t=t: r["ner_relaxed"]["per_type"][t]["f1"]) for t in TYPES]
        for name, get in rows:
            lines.append(f"| {name} | " + " | ".join(f"{get(res[m]):.3f}" for m in METHODS) + " |")

    # 2. atypical names: the same mentions in test_a and test_c
    truth_a = se.load_jsonl(args.data_dir / "test_a.jsonl")
    truth_c = se.load_jsonl(args.data_dir / "test_c.jsonl")
    pairs = {}
    for m, (d, h) in METHODS.items():
        hits_a = se.mention_hits(truth_a, predictions(truth_a, args.run / d / "test_a.raw.jsonl", h), ev)
        hits_c = se.mention_hits(truth_c, predictions(truth_c, args.run / d / "test_c.raw.jsonl", h), ev)
        pairs[m] = se.paired(truth_c, hits_c, hits_a)
    for metric in ("recall", "hidden"):
        lines += [f"\n### Atypical names, {metric}: test_a → test_c on the same mentions (Δ, 95% CI)\n",
                  "| Phenomenon | n | " + " | ".join(METHODS) + " |", "|---|---:|" + "---|" * len(METHODS)]
        for ph in pairs[next(iter(METHODS))]:
            cells = []
            for m in METHODS:
                x = pairs[m][ph][metric]
                cells.append(f"{x['before']:.3f} → {x['after']:.3f} ({x['delta']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}])")
            lines.append(f"| {ph} | {pairs[next(iter(METHODS))][ph]['n']} | " + " | ".join(cells) + " |")

    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("# Old vs new method\n" + report, encoding="utf-8")
        (args.out.with_suffix(".json")).write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
