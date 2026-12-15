"""Per-slice evaluation: how well each system handles atypical cases (double names, apostrophes, Latin, case x gender...).

    python scripts/slice_eval.py --truth data/synthetic/test_a.jsonl \
        --pred ours=preds/ours/test_a.jsonl pii-ua=preds/pii_ua/test_a.jsonl --out reports/slices_test_a.json

Paired mode for the atypical-name set (scripts/build_atypical.py: test_c = test_a with one person rewritten):

    python scripts/slice_eval.py --truth data/synthetic/test_c.jsonl --base-truth data/synthetic/test_a.jsonl \
        --pred ours=preds/ours/test_c.jsonl --base-pred ours=preds/ours/test_a.jsonl --out reports/pairs.json

For every phenomenon it compares the same target mentions (only those that show the phenomenon) in test_a and in
test_c: recall and hidden before -> after, the difference with a 95% bootstrap interval over base documents, and
how many mentions were lost / gained. test_c's own overall scores are meaningless (one person per document changed).

Slices of ОСОБА mentions (each mention can be in several slices):
    phenomenon:<name>   test_c only (scripts/build_atypical.py)
    form:<shape>        full / initials / two_words / one_word / latin (from the surface; any data set)
    surface:<feature>   hyphen, apostrophe, uppercase, latin (from the surface; any data set, incl. the official test)
    case:<case>/<g>     grammatical case x gender of generated names (synthetic sets)
    clear_name          real names left in clear text by the register
and of other types:
    subtype:<type>/<s>  НОМЕР / ІНФОРМАЦІЯ subtypes (synthetic sets)

Metrics per slice (matching = the official data/evaluate.py: same type and IoU >= 0.5, one-to-one per document):
    recall   share of gold mentions matched by a prediction of the same type
    strict   share matched with exact boundaries
    hidden   share of mentions fully masked by any prediction, any type (the evaluator's `covered`: no name leak)
    consist  ОСОБА only: share of gold persons (per slice) whose matched mentions all got one predicted pseudonym

The official test is refused unless --final is passed (report-only, after every choice is fixed).
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_atypical import classify_form  # noqa: E402


def evaluator():
    spec = importlib.util.spec_from_file_location("court_evaluator", ROOT / "data" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["court_evaluator"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as h:
        return [json.loads(line) for line in h if line.strip()]


def surface_features(s: str) -> list[str]:
    out = []
    if re.search(r"[А-ЯІЇЄҐа-яіїєґA-Za-z]-[А-ЯІЇЄҐа-яіїєґA-Za-z]", s):
        out.append("hyphen")
    if re.search(r"['’ʼ`]", s):
        out.append("apostrophe")
    if re.search(r"\b[А-ЯІЇЄҐ]{3,}\b", s):
        out.append("uppercase")
    if re.search(r"[A-Za-z]", s):
        out.append("latin")
    return out


def slices_of(a: dict, text: str) -> list[str]:
    typ = a["pseudonym"].split("_")[0]
    surface = text[a["start"]:a["end"]]
    if typ != "ОСОБА":
        return [f"subtype:{typ}/{a['subtype']}"] if a.get("subtype") else []
    out = ["ОСОБА:all", f"form:{classify_form(surface)}", *[f"surface:{f}" for f in surface_features(surface)]]
    if a.get("phenomenon"):
        out.append(f"phenomenon:{a['phenomenon']}")
    if a.get("subtype") == "clear_name":
        out.append("clear_name")
    if a.get("case") and a.get("gender"):
        out.append(f"case:{a['case']}/{a['gender']}")
    return out


def mention_hits(truth: list[dict], pred_rows: list[dict], ev) -> dict:
    """(doc id, annotation index) -> {"recall", "strict", "hidden": bool, "pred_label": matched label or None}."""
    preds = {str(r["id"]): r.get("annotations", []) for r in pred_rows}
    out = {}
    for row in truth:
        text = row["original"]
        gold = ev.spans_from_annotations(row["annotations"], len(text), row["id"])
        pred = ev.spans_from_annotations(preds.get(str(row["id"]), []), len(text), row["id"])
        relaxed = dict(ev.match(gold, pred, strict=False))
        strict = dict(ev.match(gold, pred, strict=True))
        for i in range(len(gold)):
            out[str(row["id"]), i] = {"recall": i in relaxed, "strict": i in strict,
                                      "hidden": bool(ev.covered(text, gold[i], pred)),
                                      "pred_label": pred[relaxed[i]].label if i in relaxed else None}
    return out


def evaluate_slices(truth: list[dict], pred_rows: list[dict], ev) -> dict:
    hits = mention_hits(truth, pred_rows, ev)
    c = collections.defaultdict(collections.Counter)
    persons = collections.defaultdict(lambda: collections.defaultdict(set))  # slice -> (doc, gold label) -> pred labels
    persons_n = collections.defaultdict(set)
    for row in truth:
        text = row["original"]
        for i, a in enumerate(row["annotations"]):
            h = hits[str(row["id"]), i]
            for sl in slices_of(a, text):
                c[sl]["n"] += 1
                for m in ("recall", "strict", "hidden"):
                    c[sl][m] += h[m]
                if a["pseudonym"].startswith("ОСОБА"):
                    key = (row["id"], a["pseudonym"])
                    persons_n[sl].add(key)
                    if h["recall"]:
                        persons[sl][key].add(h["pred_label"])
    out = {}
    for sl, cnt in c.items():
        n = cnt["n"]
        res = {"n": n, **{k: cnt[k] / n for k in ("recall", "strict", "hidden")}}
        if persons_n.get(sl):
            found = persons[sl]
            res["persons"] = len(persons_n[sl])
            res["consist"] = sum(len(v) == 1 for v in found.values()) / len(found) if found else 0.0
        out[sl] = res
    return dict(sorted(out.items()))


def paired(truth: list[dict], hits: dict, base_hits: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Per phenomenon: the same target mentions scored in the base set (test_a) and in the variant (test_c)."""
    import random
    rows = collections.defaultdict(list)  # phenomenon -> (base doc id, metric -> (before, after))
    for row in truth:
        base_id = str(row["meta"]["base_id"])
        for i, a in enumerate(row["annotations"]):
            if a.get("phenomenon") and a.get("affected", True):
                before, after = base_hits[base_id, a["base_index"]], hits[str(row["id"]), i]
                rows[a["phenomenon"]].append((base_id, {m: (before[m], after[m]) for m in ("recall", "strict", "hidden")}))
    rng = random.Random(seed)
    out = {}
    for phen, items in rows.items():
        by_doc = collections.defaultdict(list)
        for doc, d in items:
            by_doc[doc].append(d)
        docs = list(by_doc)
        res = {"n": len(items), "docs": len(docs)}
        for m in ("recall", "strict", "hidden"):
            b = sum(d[m][0] for _, d in items) / len(items)
            a = sum(d[m][1] for _, d in items) / len(items)
            deltas = []
            for _ in range(n_boot):  # bootstrap over base documents (mentions of one document are not independent)
                sample = [d for doc in rng.choices(docs, k=len(docs)) for d in by_doc[doc]]
                deltas.append(sum(d[m][1] - d[m][0] for d in sample) / len(sample))
            deltas.sort()
            res[m] = {"before": b, "after": a, "delta": a - b,
                      "ci95": [deltas[int(.025 * n_boot)], deltas[int(.975 * n_boot) - 1]],
                      "lost": sum(d[m][0] and not d[m][1] for _, d in items),
                      "gained": sum(d[m][1] and not d[m][0] for _, d in items)}
        out[phen] = res
    order = ["typical"] + sorted(p for p in out if p != "typical")
    return {p: out[p] for p in order if p in out}


def print_paired(results: dict[str, dict], metric: str) -> None:
    systems = list(results)
    phens = list(next(iter(results.values())))
    print(f"\n{metric}: test_a -> test_c on the same mentions (delta, 95% CI over documents)")
    print("| phenomenon | n | " + " | ".join(systems) + " |")
    print("|---|---:|" + "---|" * len(systems))
    for ph in phens:
        cells = []
        for s in systems:
            r = results[s].get(ph)
            if r is None:
                cells.append("")
                continue
            x = r[metric]
            cells.append(f"{x['before']:.3f} → {x['after']:.3f} ({x['delta']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}])")
        n = next(results[s][ph]["n"] for s in systems if ph in results[s])
        print(f"| {ph} | {n} | " + " | ".join(cells) + " |")


def print_table(results: dict[str, dict], metric: str) -> None:
    systems = list(results)
    slices = sorted({s for r in results.values() for s in r}, key=lambda s: (s.split(":")[0] != "ОСОБА", s))
    print(f"\n{metric} by slice")
    print(f"| slice | n | " + " | ".join(systems) + " |")
    print("|---|---:|" + "---:|" * len(systems))
    for sl in slices:
        n = next(r[sl]["n"] for r in results.values() if sl in r)
        cells = [f"{results[s][sl].get(metric, float('nan')):.3f}" if sl in results[s] else "" for s in systems]
        print(f"| {sl} | {n} | " + " | ".join(cells) + " |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--pred", nargs="+", required=True, help="name=path.jsonl ...")
    ap.add_argument("--base-truth", type=Path, default=None, help="paired mode: the base set of --truth (test_a)")
    ap.add_argument("--base-pred", nargs="+", default=[], help="paired mode: name=path.jsonl on the base set, same names")
    ap.add_argument("--metrics", nargs="+", default=["recall", "hidden", "consist"])
    ap.add_argument("--out", type=Path, default=None, help="write all numbers as JSON")
    ap.add_argument("--final", action="store_true", help="allow the official test (single final evaluation)")
    args = ap.parse_args()
    if "test/court_cases" in str(args.truth).replace("\\", "/") and not args.final:
        raise SystemExit(f"{args.truth} is the official test: pass --final only for the single final evaluation")

    ev = evaluator()
    truth = load_jsonl(args.truth)
    preds = dict(item.split("=", 1) for item in args.pred)
    if args.base_truth:
        base_preds = dict(item.split("=", 1) for item in args.base_pred)
        missing = set(preds) - set(base_preds)
        if missing:
            raise SystemExit(f"--base-pred needs the same system names as --pred: missing {sorted(missing)}")
        base_truth = load_jsonl(args.base_truth)
        results = {name: paired(truth, mention_hits(truth, load_jsonl(Path(path)), ev),
                                mention_hits(base_truth, load_jsonl(Path(base_preds[name])), ev))
                   for name, path in preds.items()}
        for m in [m for m in args.metrics if m in ("recall", "strict", "hidden")]:
            print_paired(results, m)
    else:
        results = {name: evaluate_slices(truth, load_jsonl(Path(path)), ev) for name, path in preds.items()}
        for m in args.metrics:
            print_table(results, m)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"truth": str(args.truth), "base_truth": str(args.base_truth or ""),
                                        "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
