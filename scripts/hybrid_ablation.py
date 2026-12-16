"""Hybrid-layer ablation of XLM-R v2: the same raw model spans scored without and with scripts/hybrid.py
(person linking on in both). Internal splits from preds/train_v2/eval_v2/<split>.raw.jsonl; the official test
(preds/final/official.raw.jsonl) only with --final: the final system was fixed before, nothing is chosen here.
Usage: python scripts/hybrid_ablation.py [--final] --out docs/results/hybrid_ablation.md"""
import argparse, contextlib, io, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "data")]
import evaluate as ev, hybrid
from pseudonyms import assign_pseudonyms

def load(p): return [json.loads(l) for l in open(p, encoding="utf-8")]

def score(truth, raw, use_hybrid):
    raws = {str(r["id"]): r for r in load(raw)}
    preds = []
    for g in truth:
        spans = [tuple(x) for x in raws[str(g["id"])]["spans"]]
        spans = hybrid.combine(g["original"], spans) if use_hybrid else sorted(spans)
        preds.append({"id": g["id"], "annotations": assign_pseudonyms(g["original"], spans)})
    with contextlib.redirect_stdout(io.StringIO()):
        return ev.evaluate(truth, preds)

ap = argparse.ArgumentParser(); ap.add_argument("--final", action="store_true"); ap.add_argument("--out", type=Path)
args = ap.parse_args()
sets = [(s, ROOT / f"data/synthetic/{s}.jsonl", ROOT / f"preds/train_v2/eval_v2/{s}.raw.jsonl") for s in ("dev", "test_a", "test_b", "test_c")]
if args.final:
    sets.append(("official", ROOT / "data/test/court_cases.jsonl", ROOT / "preds/final/official.raw.jsonl"))
lines = ["# XLM-R v2: без гібридного шару vs з ним (зв'язування згадок увімкнене в обох)\n",
         "| Набір | Метрика | v2 без hybrid | v2 + hybrid |", "|---|---|---:|---:|"]
for name, t, r in sets:
    truth = load(t); m = {h: score(truth, r, h) for h in (False, True)}
    def f(x, *k):
        for kk in k: x = x[kk]
        return f"{x:.3f}"
    print(name, json.dumps({h: {k: v for k, v in m[h].items() if not isinstance(v, (dict, list))} for h in m}, default=str)[:300])
    rows = [("Relaxed macro F1", ("ner_relaxed", "macro", "f1")), ("Strict macro F1", ("ner_strict", "macro", "f1"))]
    rows += [(f"{c} F1 (relaxed)", ("ner_relaxed", "per_type", c, "f1")) for c in ("ОСОБА", "АДРЕСА", "НОМЕР", "ІНФОРМАЦІЯ")]
    rows += [("Ризик деанонімізації", ("deanonymization_risk_by_name",)), ("B³ F1", ("consistency_b3", "f1"))]
    for label, k in rows:
        lines.append(f"| {name} | {label} | {f(m[False], *k)} | {f(m[True], *k)} |")
out = "\n".join(lines) + "\n"
print(out)
if args.out: args.out.write_text(out, encoding="utf-8")
