"""Existing PII models as baselines, zero-shot or fine-tuned on our data, scored exactly like our own system.

Systems (run in the separate environment of requirements-external.txt):
    opf      OpenAI Privacy Filter (openai/privacy-filter, Apache-2.0) through its own `opf` package: the official
             BIOES + constrained Viterbi decoding. --model: a checkpoint dir (default: the released model).
    gliner   knowledgator GLiNER-PII (knowledgator/gliner-pii-base-v1.0, -large-v1.0, gliner-stream-pii-v1.0,
             Apache-2.0): zero-shot with natural-language label prompts, documents cut into overlapping word windows.
    pii-ua   illia-dagil/pii-ua (LiBERTa-large, trained for this very task; no licence declared): word-level labels as
             on its model card, overlapping windows of <= 510 sub-words.

Three steps, so a model runs once per split and every mapping choice is made on dev only:

    # 1. raw native predictions (labels as the model emits them, with scores)
    python scripts/external_models.py predict --system gliner --model knowledgator/gliner-pii-base-v1.0 \
        --truth data/synthetic/dev.jsonl --out preds/ext/gliner_base/dev.raw.jsonl
    # 2. choose label mapping / threshold on dev (never on a test set)
    python scripts/external_models.py select --system gliner --truth data/synthetic/dev.jsonl \
        --raw preds/ext/gliner_base/dev.raw.jsonl --config-out preds/ext/gliner_base/config.json
    # 3. apply the frozen config to any split (+ optionally our hybrid layer on top)
    python scripts/external_models.py apply --config preds/ext/gliner_base/config.json --truth data/synthetic/test_a.jsonl \
        --raw preds/ext/gliner_base/test_a.raw.jsonl --out preds/ext/gliner_base/test_a.jsonl [--hybrid]

Pseudonyms are assigned by scripts/pseudonyms.py for every system, so consistency / deanonymization numbers
differ only by the detected spans.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid  # noqa: E402
from pseudonyms import assign_pseudonyms  # noqa: E402

CATS = ("ОСОБА", "АДРЕСА", "НОМЕР", "ІНФОРМАЦІЯ")

# ---------------------------------------------------------------- native labels and candidate mappings
# GLiNER is zero-shot: these prompts are sent with every window; a superset, so mapping variants can be compared
# offline. English prompts, because the GLiNER-PII models were trained with English label names.
GLINER_LABELS = ["person", "street address", "city", "phone number", "tax identification number", "passport number",
                 "id card number", "bank account number", "license plate", "date of birth", "date of death",
                 "email address", "url", "username", "military unit", "organization"]
GLINER_BASE = {"person": "ОСОБА", "street address": "АДРЕСА", "phone number": "НОМЕР",
               "tax identification number": "НОМЕР", "passport number": "НОМЕР", "id card number": "НОМЕР",
               "bank account number": "НОМЕР", "license plate": "НОМЕР", "date of birth": "ІНФОРМАЦІЯ",
               "date of death": "ІНФОРМАЦІЯ", "email address": "ІНФОРМАЦІЯ", "url": "ІНФОРМАЦІЯ",
               "username": "ІНФОРМАЦІЯ"}
# labels of our own fine-tuned GLiNER (scripts/gliner_finetune.py)
GLINER_FT_LABELS = {"person name": "ОСОБА", "personal address": "АДРЕСА", "personal identification number": "НОМЕР",
                    "personal information": "ІНФОРМАЦІЯ"}
OPF_BASE = {"private_person": "ОСОБА", "private_address": "АДРЕСА", "private_phone": "НОМЕР",
            "account_number": "НОМЕР", "private_email": "ІНФОРМАЦІЯ", "private_url": "ІНФОРМАЦІЯ"}
# label space of our fine-tuned privacy filter (scripts/opf_data.py)
OPF_FT = {"osoba": "ОСОБА", "adresa": "АДРЕСА", "nomer": "НОМЕР", "informatsiia": "ІНФОРМАЦІЯ"}
PIIUA_BASE = {"ОСОБА": "ОСОБА", "АДРЕСА": "АДРЕСА", "НОМЕР": "НОМЕР", "ІНФОРМАЦІЯ": "ІНФОРМАЦІЯ"}


def candidate_configs(system: str, labels_seen: set[str]) -> list[dict]:
    """Every mapping / threshold the dev selection may choose from (fixed in advance, small)."""
    out = []
    if system == "gliner" and labels_seen & set(GLINER_FT_LABELS):
        for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            out.append({"map": GLINER_FT_LABELS, "threshold": t})
    elif system == "gliner":
        for city, org, unit, t in itertools.product((None, "АДРЕСА"), (None, "ІНФОРМАЦІЯ"), (None, "ІНФОРМАЦІЯ"),
                                                    (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)):
            out.append({"map": {**GLINER_BASE, "city": city, "organization": org, "military unit": unit}, "threshold": t})
    elif system == "opf" and labels_seen & set(OPF_FT):
        out.append({"map": OPF_FT, "threshold": 0.0})
    elif system == "opf":
        for date, secret in itertools.product((None, "ІНФОРМАЦІЯ"), (None, "НОМЕР")):
            out.append({"map": {**OPF_BASE, "private_date": date, "secret": secret}, "threshold": 0.0})
    elif system == "pii-ua":
        for org in (None, "ІНФОРМАЦІЯ"):
            out.append({"map": {**PIIUA_BASE, "ОРГАНІЗАЦІЯ": org}, "threshold": 0.0})
    else:
        raise SystemExit(f"unknown system {system}")
    return out


# ---------------------------------------------------------------- predictors: text -> [(start, end, native label, score)]
WORD_RE = re.compile(r"\w+(?:[-'’ʼ]\w+)*|\S")


def gliner_predictor(model_id: str, device: str, window: int = 200, stride: int = 150, labels: list[str] | None = None):
    import torch
    from gliner import GLiNER

    model = GLiNER.from_pretrained(model_id, map_location=device, load_tokenizer=True).eval()
    labels = labels or (list(GLINER_FT_LABELS) if (Path(model_id) / "gliner_ft.json").exists() else GLINER_LABELS)

    def predict(text: str) -> list[tuple[int, int, str, float]]:
        words = [m.span() for m in WORD_RE.finditer(text)]
        if not words:
            return []
        chunks = []
        for i in range(0, max(1, len(words) - window + stride), stride):
            ws = words[i:i + window]
            chunks.append((ws[0][0], ws[-1][1]))
            if i + window >= len(words):
                break
        with torch.inference_mode():
            res = model.inference([text[s:e] for s, e in chunks], labels, threshold=0.15, batch_size=8)
        spans = []
        for (cs, _), ents in zip(chunks, res):
            spans += [(cs + e["start"], cs + e["end"], e["label"], float(e["score"])) for e in ents]
        return spans

    return predict


def opf_predictor(model_dir: str | None, device: str):
    from opf import OPF

    redactor = OPF(model=model_dir, device="cuda" if device.startswith("cuda") else "cpu", output_mode="typed")

    def predict(text: str) -> list[tuple[int, int, str, float]]:
        res = redactor.redact(text)
        return [(s.start, s.end, s.label, 1.0) for s in res.detected_spans]

    return predict


PIIUA_REVISION = "ef5c1bf7244c5caf9de8436cac98b3b46659f27e"  # the revision whose tokenizer code was reviewed


def piiua_predictor(model_id: str, device: str, max_pieces: int = 510, overlap: int = 128, batch: int = 8):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    # trust_remote_code: the LiBERTa tokenizer is a sentencepiece wrapper (tokenization_liberta.py, audited: no I/O
    # beyond reading its own vocabulary)
    rev = PIIUA_REVISION if model_id == "illia-dagil/pii-ua" else None
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, revision=rev)
    model = AutoModelForTokenClassification.from_pretrained(model_id, revision=rev).to(device).eval()
    id2label = model.config.id2label

    def predict(text: str) -> list[tuple[int, int, str, float]]:
        words = [m.span() for m in re.finditer(r"\S+", text)]
        pieces = [tok.encode(text[s:e], add_special_tokens=False) or [tok.unk_token_id] for s, e in words]
        windows, i = [], 0
        while i < len(words):  # greedy windows of whole words, overlapping by ~`overlap` sub-words
            j, n = i, 0
            while j < len(words) and n + len(pieces[j]) <= max_pieces:
                n += len(pieces[j]); j += 1
            j = max(j, i + 1)
            windows.append((i, j))
            if j >= len(words):
                break
            back, k = 0, j
            while k > i + 1 and back < overlap:
                k -= 1; back += len(pieces[k])
            i = k
        best: dict[int, tuple[int, str, float]] = {}  # word -> (distance to window edge, tag, prob)
        for b in range(0, len(windows), batch):
            group = windows[b:b + batch]
            ids, firsts = [], []
            for s, e in group:
                flat, first = [], []
                for w in range(s, e):
                    first.append(len(flat) + 1); flat += pieces[w]
                ids.append(tok.build_inputs_with_special_tokens(flat)); firsts.append(first)
            width = max(map(len, ids))
            pad = tok.pad_token_id or 0
            x = torch.tensor([r + [pad] * (width - len(r)) for r in ids], device=device)
            mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in ids], device=device)
            with torch.inference_mode():
                prob = model(input_ids=x, attention_mask=mask).logits.softmax(-1).cpu()
            for (s, e), first, pr in zip(group, firsts, prob):
                for k, w in enumerate(range(s, e)):
                    p, lab = pr[first[k]].max(-1)
                    dist = min(k, e - s - 1 - k)
                    if w not in best or dist > best[w][0]:
                        best[w] = (dist, id2label[int(lab)], float(p))
        spans: list[list] = []
        for w, (s, e) in enumerate(words):
            _, tag, p = best[w]
            if tag == "O":
                continue
            prefix, kind = tag.split("-", 1)
            if prefix == "I" and spans and spans[-1][2] == kind and spans[-1][4] == w - 1:
                spans[-1][1], spans[-1][4] = e, w
                spans[-1][3].append(p)
            else:
                spans.append([s, e, kind, [p], w])
        return [(s, e, k, sum(ps) / len(ps)) for s, e, k, ps, _ in spans]

    return predict


# ---------------------------------------------------------------- mapping + post-processing
def strip_span(text: str, s: int, e: int) -> tuple[int, int]:
    """Edge whitespace / punctuation off; a final dot stays only after an initial or abbreviation (no word growing)."""
    while s < e and text[s] in hybrid.STRIP_CH:
        s += 1
    while e > s and text[e - 1] in hybrid.STRIP_CH:
        e -= 1
    while e > s and text[e - 1] == "." and not hybrid.ABBR_DOT.search(text[max(s, e - 8):e]):
        e -= 1
        while e > s and text[e - 1] in hybrid.STRIP_CH:
            e -= 1
    return s, e


def apply_config(text: str, raw: list, config: dict, use_hybrid: bool = False) -> list[tuple[int, int, str]]:
    spans = []
    for s, e, lab, score in raw:
        cat = config["map"].get(lab)
        if cat is None or score < config["threshold"]:
            continue
        s, e = strip_span(text, s, e)
        if e > s:
            spans.append((s, e, cat, score))
    chosen: list[tuple[int, int, str, float]] = []  # overlaps (window seams, two labels): higher score, then longer
    for sp in sorted(spans, key=lambda x: (-x[3], -(x[1] - x[0]))):
        if all(sp[1] <= c[0] or sp[0] >= c[1] for c in chosen):
            chosen.append(sp)
    out = sorted((s, e, c) for s, e, c, _ in chosen)
    if use_hybrid:
        out = hybrid.combine(text, out)
    return out


# ---------------------------------------------------------------- io / scoring
def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as h:
        return [json.loads(line) for line in h if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")


def evaluator():
    spec = importlib.util.spec_from_file_location("court_evaluator", ROOT / "data" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["court_evaluator"] = mod
    spec.loader.exec_module(mod)
    return mod


def to_predictions(truth: list[dict], raw_rows: list[dict], config: dict, use_hybrid: bool) -> list[dict]:
    raw = {str(r["id"]): r["spans"] for r in raw_rows}
    return [{"id": row["id"], "annotations": assign_pseudonyms(row["original"],
                                                               apply_config(row["original"], raw.get(str(row["id"]), []), config, use_hybrid))}
            for row in truth]


def guard(path: Path, final: bool) -> None:
    if "test/court_cases" in str(path).replace("\\", "/") and not final:
        raise SystemExit(f"{path} is the official test: pass --final only for the single final evaluation")


def cmd_predict(args) -> None:
    truth = load_jsonl(args.truth)[: args.max_docs or None]
    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.system == "gliner":
        predict = gliner_predictor(args.model, device)
    elif args.system == "opf":
        predict = opf_predictor(args.model, device)
    else:
        predict = piiua_predictor(args.model or "illia-dagil/pii-ua", device)
    rows, started = [], time.perf_counter()
    for k, row in enumerate(truth, 1):
        t = time.perf_counter()
        spans = predict(row["original"])
        rows.append({"id": row["id"], "spans": [list(s) for s in spans], "seconds": round(time.perf_counter() - t, 3)})
        if k % 50 == 0:
            print(f"  {k}/{len(truth)} docs, {time.perf_counter() - started:.0f}s", flush=True)
    write_jsonl(args.out, rows)
    print(json.dumps({"system": args.system, "model": args.model, "docs": len(rows), "device": device,
                      "seconds": round(time.perf_counter() - started, 1), "out": str(args.out)}, ensure_ascii=False))


def cmd_select(args) -> None:
    if "dev" not in args.truth.name:
        raise SystemExit("select runs on dev only (choices made on a test set would leak)")
    ev = evaluator()
    truth, raw = load_jsonl(args.truth), load_jsonl(args.raw)
    seen = {s[2] for r in raw for s in r["spans"]}
    best = None
    for cfg in candidate_configs(args.system, seen):
        res = ev.evaluate(truth, to_predictions(truth, raw, cfg, False))
        f1 = res["ner_relaxed"]["macro"]["f1"]
        if best is None or f1 > best[0]:
            best = (f1, cfg)
    f1, cfg = best
    cfg = {"system": args.system, **cfg, "selected_on": str(args.truth), "dev_relaxed_macro_f1": round(f1, 4)}
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(cfg, ensure_ascii=False))


def cmd_apply(args) -> None:
    guard(args.truth, args.final)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    truth, raw = load_jsonl(args.truth), load_jsonl(args.raw)
    preds = to_predictions(truth, raw, cfg, args.hybrid)
    write_jsonl(args.out, preds)
    if all(r.get("annotations") is not None for r in truth):
        res = evaluator().evaluate(truth, preds)
        print(f"{args.out}: relaxed macro F1 {res['ner_relaxed']['macro']['f1']:.4f}, strict {res['ner_strict']['macro']['f1']:.4f}, "
              f"deanon risk {res['deanonymization_risk_by_name']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--system", choices=("opf", "gliner", "pii-ua"), required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--truth", type=Path, required=True, help="input JSONL (only `id` and `original` are read)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-docs", type=int, default=0)
    p.set_defaults(func=cmd_predict)
    s = sub.add_parser("select")
    s.add_argument("--system", choices=("opf", "gliner", "pii-ua"), required=True)
    s.add_argument("--truth", type=Path, required=True)
    s.add_argument("--raw", type=Path, required=True)
    s.add_argument("--config-out", type=Path, required=True)
    s.set_defaults(func=cmd_select)
    a = sub.add_parser("apply")
    a.add_argument("--config", type=Path, required=True)
    a.add_argument("--truth", type=Path, required=True)
    a.add_argument("--raw", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--hybrid", action="store_true", help="add our boundary repair + rules on top")
    a.add_argument("--final", action="store_true")
    a.set_defaults(func=cmd_apply)
    args = ap.parse_args()
    if args.cmd == "predict" and args.system != "pii-ua" and args.model is None and args.system == "gliner":
        raise SystemExit("--model is required for gliner")
    args.func(args)


if __name__ == "__main__":
    main()
