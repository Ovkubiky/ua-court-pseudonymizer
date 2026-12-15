"""Training data v3 = v2 train + hard name shapes (variant B of the round-2 comparison).

Question: does the model handle atypical names (scripts/build_atypical.py, test_c) better when it has seen such names
in training? v3 differs from v2 only in this: a share of the generated persons of v2 train (--share, default 15%) is
rewritten with one phenomenon, exactly as test_c rewrites its target person (same case, gender, surface template).

No test_c name may reach training:
- ordinary surnames / first names come from the train pool (test_c: eval pool; scripts/verify_synthetic_data.py);
- the hand lists are disjoint from test_c's: other homonym surnames (all from the train pool), other indeclinable
  surnames, other foreign families, other apostrophe surnames (none of the lexicon's 18, which test_c uses), and no
  apostrophe first names;
- a person whose surname form occurs in a test_c target mention is redrawn (the train pool holds a few of test_c's
  homonym / apostrophe surnames), and the build fails if one still gets through.

dev stays the v2 dev (epoch selection on the usual distribution); the tests are the v2 tests and test_c.

    python scripts/build_train_hard.py        # data/synthetic/train.jsonl -> data/synthetic_v3/{train,dev}.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "scripts"))
import build_atypical as ba  # noqa: E402
import synth_utils as su  # noqa: E402
from build_atypical import _f, _same  # noqa: E402

SEED = 42
PHENOMENA = [p for p in ba.PHENOMENA if p != "typical"]

# disjoint from build_atypical.HOMONYMS / INDECLINABLE / FOREIGN / the lexicon's apostrophe surnames
TRAIN_HOMONYMS = ["Кравець", "Кушнір", "Рибак", "Чумак", "Паламар", "Пушкар", "Дігтяр", "Сало"]
TRAIN_INDECLINABLE = ["Глухих", "Малих", "Старих", "Косих", "Седих", "Крутих", "Бурових", "Хитрово"]
TRAIN_APOSTROPHE = ["Дем'янюк", "Мар'янчук", "П'ятничук", "Мур'як", "Сав'юк", "Мак'яненко", "Дар'янчук", "Луп'як",
                    "Степ'юк", "Підв'язний", "Пам'ятний"]
# (називний, родовий, давальний, знахідний, орудний, місцевий, кличний)
TRAIN_FOREIGN = [
    {"ч": {"surname": _f("Мамедов", "Мамедова", "Мамедову", "Мамедова", "Мамедовим", "Мамедові", "Мамедове"),
           "name": _f("Ельчин", "Ельчина", "Ельчину", "Ельчина", "Ельчином", "Ельчині", "Ельчине"), "patronymic": _same("Тофік огли")},
     "ж": {"surname": _f("Мамедова", "Мамедової", "Мамедовій", "Мамедову", "Мамедовою", "Мамедовій", "Мамедова"),
           "name": _same("Севіндж"), "patronymic": _same("Тофік кизи")}},
    {"ч": {"surname": _f("Пак", "Пака", "Пакові", "Пака", "Паком", "Пакові", "Паку"),
           "name": _f("Віктор", "Віктора", "Вікторові", "Віктора", "Віктором", "Вікторові", "Вікторе"),
           "patronymic": _f("Олегович", "Олеговича", "Олеговичу", "Олеговича", "Олеговичем", "Олеговичу", "Олеговичу")},
     "ж": {"surname": _same("Пак"), "name": _f("Олена", "Олени", "Олені", "Олену", "Оленою", "Олені", "Олено"),
           "patronymic": _f("Олегівна", "Олегівни", "Олегівні", "Олегівну", "Олегівною", "Олегівні", "Олегівно")}},
    {"ч": {"surname": _f("Шмідт", "Шмідта", "Шмідту", "Шмідта", "Шмідтом", "Шмідті", "Шмідте"),
           "name": _f("Петер", "Петера", "Петеру", "Петера", "Петером", "Петері", "Петере"), "patronymic": None},
     "ж": {"surname": _same("Шмідт"), "name": _f("Ганна", "Ганни", "Ганні", "Ганну", "Ганною", "Ганні", "Ганно"), "patronymic": None}},
    {"ч": {"surname": _same("Лі"), "name": _same("Вей"), "patronymic": None},
     "ж": {"surname": _same("Лі"), "name": _same("Мей"), "patronymic": None}},
    {"ч": {"surname": _f("Сміт", "Сміта", "Сміту", "Сміта", "Смітом", "Сміті", "Сміте"),
           "name": _f("Джон", "Джона", "Джону", "Джона", "Джоном", "Джоні", "Джоне"), "patronymic": None},
     "ж": {"surname": _same("Сміт"), "name": _f("Сара", "Сари", "Сарі", "Сару", "Сарою", "Сарі", "Саро"), "patronymic": None}},
    {"ч": {"surname": _f("Лопес", "Лопеса", "Лопесу", "Лопеса", "Лопесом", "Лопесі", "Лопесе"),
           "name": _f("Карлос", "Карлоса", "Карлосу", "Карлоса", "Карлосом", "Карлосі", "Карлосе"), "patronymic": None},
     "ж": {"surname": _same("Лопес"), "name": _f("Лусія", "Лусії", "Лусії", "Лусію", "Лусією", "Лусії", "Лусіє"), "patronymic": None}},
    {"ч": {"surname": _same("Гелашвілі"), "name": _f("Давид", "Давида", "Давидові", "Давида", "Давидом", "Давидові", "Давиде"),
           "patronymic": _f("Георгійович", "Георгійовича", "Георгійовичу", "Георгійовича", "Георгійовичем", "Георгійовичу", "Георгійовичу")},
     "ж": {"surname": _same("Гелашвілі"), "name": _f("Тамара", "Тамари", "Тамарі", "Тамару", "Тамарою", "Тамарі", "Тамаро"),
           "patronymic": _f("Георгіївна", "Георгіївни", "Георгіївні", "Георгіївну", "Георгіївною", "Георгіївні", "Георгіївно")}},
    {"ч": {"surname": _f("Демір", "Деміра", "Деміру", "Деміра", "Деміром", "Демірі", "Деміре"),
           "name": _f("Ахмет", "Ахмета", "Ахмету", "Ахмета", "Ахметом", "Ахметі", "Ахмете"), "patronymic": None},
     "ж": {"surname": _same("Демір"), "name": _same("Зейнеп"), "patronymic": None}},
]


def persons_by_label(rec: dict) -> dict[str, list[int]]:
    by = collections.defaultdict(list)
    for i, a in enumerate(rec["annotations"]):
        if a["pseudonym"].startswith("ОСОБА") and "case" in a:
            by[a["pseudonym"]].append(i)
    return dict(sorted(by.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir", type=Path, default=ROOT / "data" / "synthetic")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "synthetic_v3")
    ap.add_argument("--share", type=float, default=0.15, help="share of generated persons that get a phenomenon")
    args = ap.parse_args()

    tab = su.load_name_tables(ROOT / "notebooks" / "resources")
    persons = ba.AtypicalPersons(tab, homonyms=TRAIN_HOMONYMS, indeclinable=TRAIN_INDECLINABLE, foreign=TRAIN_FOREIGN,
                                 apos_surnames=TRAIN_APOSTROPHE, apos_names={})
    assert len(persons.homonyms) == len(TRAIN_HOMONYMS)
    first_names = {f for g in ("ч", "ж") for forms, _, _ in tab["name"][g] for f in forms}

    # every word of a test_c target mention: no rewritten surname form may be among them
    test_c_words = {w.strip(".,").lower() for line in open(args.base_dir / "test_c.jsonl", encoding="utf-8")
                    for a in json.loads(line)["annotations"] if "phenomenon" in a for w in a["entity"].split()}

    out, phen_count, mentions, used_surnames = [], collections.Counter(), collections.Counter(), set()
    n_persons = redrawn = 0
    for line in open(args.base_dir / "train.jsonl", encoding="utf-8"):
        rec = json.loads(line)
        rng = random.Random(f"{SEED}-hard-{rec['id']}")
        for label, idx in persons_by_label(rec).items():
            n_persons += 1
            if rng.random() >= args.share:
                continue
            allowed = PHENOMENA if len(idx) >= 2 else [x for x in PHENOMENA if x not in ba.SEQUENTIAL]
            phen = rng.choice(allowed)
            g = rec["annotations"][idx[0]]["gender"]
            for _ in range(50):  # redraw while a surname form is one of test_c's targets (the train pool shares a few)
                p = persons(phen, rng, pool="train")[g]
                if not {x.lower() for x in p["surname"]} & test_c_words:
                    break
            redrawn += _ > 0
            used_surnames.update(x.lower() for x in p["surname"])
            rec["original"], rec["annotations"] = rewrite_person(rec, idx, p, first_names, rng)
            phen_count[phen] += 1
            mentions[phen] += sum(a.get("affected", False) for a in rec["annotations"]
                                  if a.get("phenomenon") == phen and a["pseudonym"] == label)
        rec["meta"] = {**rec["meta"], "split": "train_v3"}
        out.append(rec)

    leaked = used_surnames & test_c_words
    assert not leaked, f"surnames of test_c targets in training data: {sorted(leaked)[:20]}"
    sys.path.insert(0, str(ROOT / "data"))
    import evaluate as ev  # official evaluator: the set must score 1.0 against itself
    assert ev.evaluate(out, out)["final_score"] == 1.0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "train.jsonl", "w", encoding="utf-8") as h:
        for r in out:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy(args.base_dir / "dev.jsonl", args.out_dir / "dev.jsonl")
    total = sum(phen_count.values())
    print(f"{args.out_dir}: {len(out)} train docs; {total} of {n_persons} generated persons rewritten "
          f"({total / n_persons:.1%}); {redrawn} redrawn to avoid test_c surnames; dev = v2 dev")
    print("| phenomenon | persons | mentions showing it |")
    for ph in PHENOMENA:
        print(f"| {ph} | {phen_count[ph]} | {mentions[ph]} |")


rewrite_person = ba.rewrite_person

if __name__ == "__main__":
    main()
