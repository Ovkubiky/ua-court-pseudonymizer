"""Fine-tune a knowledgator GLiNER-PII model on our synthetic train split (environment: requirements-external.txt).

    python scripts/gliner_finetune.py --base knowledgator/gliner-pii-base-v1.0 --data-dir data/synthetic \
        --output-dir baselines/gliner_pii_base_ft --max-steps 6000

Documents are cut into windows of <= --window words (the tokenisation of scripts/external_models.py); an entity is
never split by a window border. Labels are the four categories as natural-language prompts
(external_models.GLINER_FT_LABELS). Checkpoint selection: the last checkpoint (no dev scoring inside training; the
threshold is chosen on dev afterwards by `external_models.py select`).

Known limit of span-based GLiNER: spans longer than the model's max_width (12 words for the GLiNER-PII models)
cannot be predicted; long addresses are counted by `--report-long` before training.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from external_models import GLINER_FT_LABELS, WORD_RE, load_jsonl  # noqa: E402

LABEL_OF = {cat: name for name, cat in GLINER_FT_LABELS.items()}


def doc_to_examples(row: dict, window: int, keep_empty: float, rng: random.Random) -> list[dict]:
    text = row["original"]
    words = [m.span() for m in WORD_RE.finditer(text)]
    starts = {s: i for i, (s, _) in enumerate(words)}
    ends = {e: i for i, (_, e) in enumerate(words)}
    ents = []
    for a in row["annotations"]:
        i, j = starts.get(a["start"]), ends.get(a["end"])
        if i is None or j is None:  # entity edge inside a token: shift to the covering tokens
            i = next((k for k, (s, e) in enumerate(words) if e > a["start"]), None)
            j = next((k for k in range(len(words) - 1, -1, -1) if words[k][0] < a["end"]), None)
        if i is not None and j is not None and j >= i:
            ents.append((i, j, LABEL_OF[a["pseudonym"].split("_")[0]]))
    ents.sort()
    out, k = [], 0
    while k < len(words):
        end = min(k + window, len(words))
        for i, j, _ in ents:  # never cut an entity
            if i < end <= j:
                end = j + 1
        sel = [[i - k, j - k, lab] for i, j, lab in ents if i >= k and j < end]
        if sel or rng.random() < keep_empty:
            out.append({"tokenized_text": [text[s:e] for s, e in words[k:end]], "ner": sel})
        k = end
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="knowledgator/gliner-pii-base-v1.0")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "synthetic")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--window", type=int, default=200)
    ap.add_argument("--keep-empty", type=float, default=0.3, help="share of windows without entities to keep")
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--others-lr", type=float, default=5e-5, help="lr of the non-encoder layers")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-docs", type=int, default=0, help="smoke runs")
    args = ap.parse_args()

    import torch
    from gliner import GLiNER

    rng = random.Random(args.seed)
    train_rows = load_jsonl(args.data_dir / "train.jsonl")[: args.max_docs or None]
    dev_rows = load_jsonl(args.data_dir / "dev.jsonl")[: (args.max_docs or 10 ** 9) // 10 or None]
    train = [ex for r in train_rows for ex in doc_to_examples(r, args.window, args.keep_empty, rng)]
    dev = [ex for r in dev_rows for ex in doc_to_examples(r, args.window, 1.0, rng)]
    rng.shuffle(train)

    model = GLiNER.from_pretrained(args.base, load_tokenizer=True)
    max_width = getattr(model.config, "max_width", 12)
    n_ent = sum(len(ex["ner"]) for ex in train)
    long = sum(1 for ex in train for i, j, _ in ex["ner"] if j - i + 1 > max_width)
    print(f"train windows {len(train)}, entities {n_ent}, longer than max_width={max_width}: {long} ({long / max(n_ent, 1):.1%}); "
          f"dev windows {len(dev)}", flush=True)

    cuda = torch.cuda.is_available()
    model.train_model(
        train_dataset=train, eval_dataset=dev, output_dir=str(args.output_dir),
        learning_rate=args.learning_rate, others_lr=args.others_lr, weight_decay=0.01, others_weight_decay=0.01,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        max_steps=args.max_steps, save_steps=max(args.max_steps // 3, 1), save_total_limit=1, logging_steps=100,
        warmup_ratio=0.1, bf16=cuda and torch.cuda.is_bf16_supported(), use_cpu=not cuda and not torch.backends.mps.is_available(),
        seed=args.seed, dataloader_num_workers=2, report_to="none",
    )
    final = args.output_dir / "final"
    model.save_pretrained(str(final))
    (final / "gliner_ft.json").write_text(json.dumps({"base": args.base, "labels": GLINER_FT_LABELS, "window": args.window,
                                                      "max_steps": args.max_steps, "seed": args.seed}, ensure_ascii=False, indent=1))
    print(f"saved {final}")


if __name__ == "__main__":
    main()
