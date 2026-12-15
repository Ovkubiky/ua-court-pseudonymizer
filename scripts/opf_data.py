"""Convert our synthetic splits to the dataset schema of OpenAI Privacy Filter's `opf train` / `opf eval`.

    python scripts/opf_data.py --data-dir data/synthetic --out-dir data/opf
    opf train data/opf/train.jsonl --validation-dataset data/opf/dev.jsonl \
        --label-space-json data/opf/label_space.json --output-dir baselines/opf_ft --device cuda

Schema (github.com/openai/privacy-filter, FINETUNING.md): {"text", "label": [{"category", "start", "end"}], "info"}.
The label space replaces the 8 English categories with our 4 (ASCII names; mapped back by external_models.OPF_FT).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from external_models import OPF_FT, load_jsonl, write_jsonl  # noqa: E402

CATEGORY = {cat: name for name, cat in OPF_FT.items()}


def convert(row: dict) -> dict:
    return {"text": row["original"],
            "label": [{"category": CATEGORY[a["pseudonym"].split("_")[0]], "start": a["start"], "end": a["end"]}
                      for a in sorted(row["annotations"], key=lambda a: a["start"])],
            "info": {"id": str(row["id"])}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "synthetic")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "opf")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    args = ap.parse_args()
    for split in args.splits:
        rows = load_jsonl(args.data_dir / f"{split}.jsonl")
        write_jsonl(args.out_dir / f"{split}.jsonl", [convert(r) for r in rows])
        print(f"{split}: {len(rows)} docs -> {args.out_dir / f'{split}.jsonl'}")
    (args.out_dir / "label_space.json").write_text(json.dumps(
        {"category_version": "ua_court_v1", "span_class_names": ["O", *OPF_FT]}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
