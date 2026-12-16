"""Person linking ablation: consistency B3 / risk of the pseudonym step with linking off and on, on gold spans and on
XLM-R v2 + hybrid spans (preds/train_v2/eval_v2/<split>.raw.jsonl).  Usage: python scripts/link_eval.py dev test_a"""
import json, sys, io, contextlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "data")]
import evaluate as ev, hybrid
from pseudonyms import assign_pseudonyms

def load(p): return [json.loads(l) for l in open(p, encoding="utf-8")]

def run(truth, raw=None):
    gold = load(truth); by = {str(r["id"]): r for r in gold}
    rawrows = {str(r["id"]): r for r in load(raw)} if raw else None
    res = {}
    for link in (False, True):
        preds = []
        for g in gold:
            text = g["original"]
            if rawrows is None:
                spans = sorted((a["start"], a["end"], a["pseudonym"].split("_")[0]) for a in g["annotations"])
            else:
                r = rawrows[str(g["id"])]
                ms = [tuple(x) for x in r["spans"]]
                spans = hybrid.combine(text, ms)
            preds.append({"id": g["id"], "annotations": assign_pseudonyms(text, spans, linking=link)})
        with contextlib.redirect_stdout(io.StringIO()):
            m = ev.evaluate(gold, preds)
        res[link] = m
    return res

for split in sys.argv[1:]:
    truth = ROOT / f"data/synthetic/{split}.jsonl"
    raw = ROOT / f"preds/train_v2/eval_v2/{split}.raw.jsonl"
    for name, r in (("gold spans", None), ("model v2+hybrid", raw if raw.exists() else "skip")):
        if r == "skip": continue
        out = run(truth, r)
        def pick(m):
            c = m.get("consistency") or m.get("consistency_b3") or {}
            return json.dumps({k: m[k] for k in m if "consist" in k or "risk" in k or "deanon" in k}, ensure_ascii=False, default=str)[:400]
        print(split, name, "| off:", pick(out[False]), "\n", " "*len(split), name, "| on: ", pick(out[True]))
