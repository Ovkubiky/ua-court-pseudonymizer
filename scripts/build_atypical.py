"""Atypical-name test set (test_c) as minimal pairs with test_a.

Each test_c document is a test_a document in which exactly one person (the *target*) is rewritten with one
*phenomenon*; the rest of the text, every other entity and every offset outside the target's mentions are unchanged.
The comparison is paired: the same mentions, in the same context, case, gender and (where the phenomenon allows) the
same surface template, are scored in test_a and in test_c (scripts/slice_eval.py --base-truth ...).

    typical               control: another ordinary name from the eval pool (measures the effect of the swap itself)
    double_surname        Петренко-Коваль -> Петренка-Коваля (both parts inflected; feminine parts per the lexicon)
    double_first_name     Анна-Марія -> Анни-Марії, initials "А.-М."
    apostrophe            Дем'янчук, Мар'яна; apostrophe glyph ', ’ or ʼ (one per person, as in real texts)
    homonym_surname       surnames that are common nouns: Коваль, Мороз, Бондар, Гончар, Голуб, Ткач, ...
    indeclinable_surname  Білих, Чорних, Живаго, Дурново: one form in every case and gender
    foreign_name          Алієв Рашад Ільгар огли, Нгуєн Ван Тхань, Мюллер Ганс (no patronymic), ...
    uppercase_surname     ПЕТРЕНКО Олег Іванович / ПЕТРЕНКО О.І. (common in criminal judgments)
    surname_only          after the first mention, most mentions are the bare surname: «Петренко пояснив»
    name_patronymic       after the first mention, most mentions are «Олег Іванович»
    latin_script          after the first mention, some mentions are in Latin: «Petrenko Oleh Ivanovych», «PETRENKO Oleh»

Design:
- the target is the person with the most generated mentions (ties: random); the last three phenomena act only from
  the second mention, so they are drawn only for documents whose target has >= 2 mentions;
- each test_a document gets --per-doc variants with different phenomena, assigned round-robin so every phenomenon
  gets about the same number of documents; ids are "<test_a id>__<phenomenon>", meta carries base_id and target;
- target annotations keep their test_a index (offsets of other entities shift, their order does not) and get
  "phenomenon", "base_index" and "affected" (False when this mention does not show the phenomenon, e.g. the first
  mention under surname_only, or a Cyrillic mention under latin_script);
- other persons are as in test_a, so test_c is NOT a realistic distribution and its overall F1 means nothing:
  report only the paired per-phenomenon numbers.

Leakage note: homonym and apostrophe surnames are few, so they are taken from both name pools (the pool of each
surname can be recomputed with synth_utils._pool_of); all other phenomena use the eval pool only.

    python scripts/build_atypical.py                       # data/synthetic/test_a.jsonl -> data/synthetic/test_c.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "scripts"))
import synth_utils as su  # noqa: E402

SEED = 42
PHENOMENA = ["typical", "double_surname", "double_first_name", "apostrophe", "homonym_surname", "indeclinable_surname",
             "foreign_name", "uppercase_surname", "surname_only", "name_patronymic", "latin_script"]
SEQUENTIAL = {"surname_only", "name_patronymic", "latin_script"}  # act from the second mention on
HOMONYMS = ["Коваль", "Мельник", "Мороз", "Бондар", "Гончар", "Заєць", "Голуб", "Козак", "Шпак", "Горобець", "Олійник",
            "Ткач", "Коваленко"]
INDECLINABLE = ["Білих", "Чорних", "Сивих", "Довгих", "Кривих", "Живаго", "Дурново", "Рудих"]
APOS_NAMES = {"ч": ["Мар'ян", "Дем'ян", "В'ячеслав"], "ж": ["Мар'яна"]}


def _same(x: str) -> list[str]:
    return [x] * 7


def _f(*forms: str) -> list[str]:
    assert len(forms) == 7
    return list(forms)


# hand-declined foreign persons (називний, родовий, давальний, знахідний, орудний, місцевий, кличний)
# hand-declined foreign persons (називний, родовий, давальний, знахідний, орудний, місцевий, кличний)
FOREIGN = [
    {"ч": {"surname": _f("Алієв", "Алієва", "Алієву", "Алієва", "Алієвим", "Алієві", "Алієве"),
           "name": _f("Рашад", "Рашада", "Рашаду", "Рашада", "Рашадом", "Рашаді", "Рашаде"), "patronymic": _same("Ільгар огли")},
     "ж": {"surname": _f("Алієва", "Алієвої", "Алієвій", "Алієву", "Алієвою", "Алієвій", "Алієва"),
           "name": _same("Гюнай"), "patronymic": _same("Ільгар кизи")}},
    {"ч": {"surname": _f("Кім", "Кіма", "Кіму", "Кіма", "Кімом", "Кімі", "Кіме"),
           "name": _f("Сергій", "Сергія", "Сергію", "Сергія", "Сергієм", "Сергієві", "Сергію"),
           "patronymic": _f("Вікторович", "Вікторовича", "Вікторовичу", "Вікторовича", "Вікторовичем", "Вікторовичу", "Вікторовичу")},
     "ж": {"surname": _same("Кім"), "name": _f("Наталія", "Наталії", "Наталії", "Наталію", "Наталією", "Наталії", "Наталіє"),
           "patronymic": _f("Вікторівна", "Вікторівни", "Вікторівні", "Вікторівну", "Вікторівною", "Вікторівні", "Вікторівно")}},
    {"ч": {"surname": _f("Мюллер", "Мюллера", "Мюллеру", "Мюллера", "Мюллером", "Мюллері", "Мюллере"),
           "name": _f("Ганс", "Ганса", "Гансу", "Ганса", "Гансом", "Гансі", "Гансе"), "patronymic": None},
     "ж": {"surname": _same("Мюллер"), "name": _f("Анна", "Анни", "Анні", "Анну", "Анною", "Анні", "Анно"), "patronymic": None}},
    {"ч": {"surname": _same("Нгуєн"), "name": _same("Ван Тхань"), "patronymic": None},
     "ж": {"surname": _same("Нгуєн"), "name": _same("Тхі Лан"), "patronymic": None}},
    {"ч": {"surname": _f("Джонсон", "Джонсона", "Джонсону", "Джонсона", "Джонсоном", "Джонсоні", "Джонсоне"),
           "name": _f("Майкл", "Майкла", "Майклу", "Майкла", "Майклом", "Майклі", "Майкле"), "patronymic": None},
     "ж": {"surname": _same("Джонсон"), "name": _same("Емілі"), "patronymic": None}},
    {"ч": {"surname": _f("Гарсія", "Гарсії", "Гарсії", "Гарсію", "Гарсією", "Гарсії", "Гарсіє"), "name": _same("Хосе"), "patronymic": None},
     "ж": {"surname": _f("Гарсія", "Гарсії", "Гарсії", "Гарсію", "Гарсією", "Гарсії", "Гарсіє"),
           "name": _f("Марія", "Марії", "Марії", "Марію", "Марією", "Марії", "Маріє"), "patronymic": None}},
    {"ч": {"surname": _same("Беридзе"), "name": _f("Георгій", "Георгія", "Георгію", "Георгія", "Георгієм", "Георгієві", "Георгію"),
           "patronymic": _f("Давидович", "Давидовича", "Давидовичу", "Давидовича", "Давидовичем", "Давидовичу", "Давидовичу")},
     "ж": {"surname": _same("Беридзе"), "name": _same("Ніно"),
           "patronymic": _f("Давидівна", "Давидівни", "Давидівні", "Давидівну", "Давидівною", "Давидівні", "Давидівно")}},
    {"ч": {"surname": _f("Йилмаз", "Йилмаза", "Йилмазу", "Йилмаза", "Йилмазом", "Йилмазі", "Йилмазе"),
           "name": _f("Мехмет", "Мехмета", "Мехмету", "Мехмета", "Мехметом", "Мехметі", "Мехмете"), "patronymic": None},
     "ж": {"surname": _same("Йилмаз"), "name": _same("Аїше"), "patronymic": None}},
]


def translit(s: str) -> str:
    out = []
    for word in s.split(" "):
        low = word.lower().translate(su.TRANSLIT).replace("’", "").replace("ʼ", "")
        out.append("-".join(p[:1].upper() + p[1:] for p in low.split("-")))
    return " ".join(out)


def initials(name: str) -> str:
    return "-".join(part[0] + "." for part in name.split("-"))


INI = r"[А-ЯІЇЄҐ]\.(?:-[А-ЯІЇЄҐ]\.)?"


def template_of(surface: str, first_names: set[str]) -> tuple[str, str]:
    """Surface template of a generated v2 mention (synth_utils.render_name) and the separator between initials."""
    m = re.fullmatch(rf"({INI})(\s?)({INI}) (\S+)", surface)
    if m:
        return "ini_S", m.group(2)
    m = re.fullmatch(rf"(\S+) ({INI})(\s?)({INI})", surface)
    if m:
        return "S_ini", m.group(3)
    words = surface.split()
    if len(words) == 3:
        return "SNP", " "
    if len(words) == 2:
        return ("NS" if words[0] in first_names and words[1] not in first_names else "SN"), " "
    return "S", " "


def compose(p: dict, i: int, tpl: str, sep: str) -> str:
    s, n = p["surname"][i], p["name"][i]
    pt = p["patronymic"][i] if p.get("patronymic") else None
    ini = initials(p["name"][0]) + (sep + initials(p["patronymic"][0].split()[0]) if pt else "")
    if tpl == "SNP":
        return f"{s} {n} {pt}" if pt else f"{s} {n}"
    return {"S_ini": f"{s} {ini}", "ini_S": f"{ini} {s}", "SN": f"{s} {n}", "NS": f"{n} {s}", "S": s}[tpl]


def render(p: dict, case: str, k: int, tpl: str, sep: str, rng: random.Random) -> tuple[str, bool]:
    """Mention k (0-based) of the target in the template of its test_a mention -> (surface, shows the phenomenon)."""
    i = su.CASES.index(case)
    phen, q = p["phen"], dict(p)
    affected = phen not in SEQUENTIAL
    if phen == "uppercase_surname":
        q["surname"] = [x.upper() for x in p["surname"]]
    if phen == "latin_script" and k > 0 and rng.random() < .5:
        sn, nn = translit(p["surname"][0]), translit(p["name"][0])
        pn = translit(p["patronymic"][0]) if p.get("patronymic") else ""
        return rng.choice([f"{sn} {nn} {pn}".strip(), f"{sn.upper()} {nn}", f"{nn} {sn}"]), True
    if phen == "surname_only" and k > 0 and rng.random() < .7:
        out, affected = q["surname"][i], True
    elif phen == "name_patronymic" and p.get("patronymic") and k > 0 and rng.random() < .7:
        out, affected = f"{p['name'][i]} {p['patronymic'][i]}", True
    else:
        out = compose(q, i, tpl, sep)
    if p.get("apos"):
        out = out.replace("'", p["apos"])
    return out, affected


class AtypicalPersons:
    """Persons with a given phenomenon: {gender: {"surname"|"name"|"patronymic": 7 case forms, ...}}."""

    def __init__(self, tab: dict, homonyms: list[str] = HOMONYMS, indeclinable: list[str] = INDECLINABLE,
                 foreign: list[dict] = FOREIGN, apos_surnames: list[str] | None = None,
                 apos_names: dict[str, list[str]] = APOS_NAMES):
        """Defaults = the test_c lists; scripts/build_train_hard.py passes disjoint lists for training data."""
        from build_resources import inflect  # pymorphy3 inflection, same as the v2 lexicon
        self.tab = tab
        lex = {pair["ч"][0]: (pair, pool) for pair, _, pool in tab["surname"]}
        self.homonyms = [lex[h] for h in homonyms if h in lex]
        self.indeclinable, self.foreign = indeclinable, foreign
        if apos_surnames is None:  # every apostrophe surname of the lexicon
            self.apos_surnames = [(pair, pool) for pair, _, pool in tab["surname"] if "'" in pair["ч"][0]]
        else:  # inflected here: {"ч": 7 forms, "ж": 7 forms}
            self.apos_surnames = [({"ч": inflect(x, "Surn", "masc"), "ж": inflect(x, "Surn", "femn")}, "list")
                                  for x in apos_surnames]
            assert all(pair["ч"] and pair["ж"] for pair, _ in self.apos_surnames), "uninflectable apostrophe surname"
        self.apos_names = {g: [f for f in (inflect(x, "Name", "masc" if g == "ч" else "femn") for x in xs) if f]
                           for g, xs in apos_names.items()}

    def __call__(self, phen: str, rng: random.Random, pool: str = "eval") -> dict:
        tab = self.tab
        base = su.make_person(tab, rng, pool)
        name_pool = pool
        if phen == "double_surname":
            s1 = su._pick(tab, "surname", pool, rng)
            s2 = next(s for s in iter(lambda: su._pick(tab, "surname", pool, rng), None) if s["ч"][0] != s1["ч"][0])
            for g in base:
                base[g]["surname"] = [f"{a}-{b}" for a, b in zip(s1[g], s2[g])]
        elif phen == "double_first_name":
            for g in base:
                n1 = base[g]["name"]
                n2 = next(n for n in iter(lambda: su._pick(tab, f"name_{g}", pool, rng), None) if n[0] != n1[0])
                base[g]["name"] = [f"{a}-{b}" for a, b in zip(n1, n2)]
        elif phen == "apostrophe":
            pair, name_pool = rng.choice(self.apos_surnames)
            glyph = rng.choice(["'", "’", "ʼ"])
            for g in base:
                base[g]["surname"] = pair[g]
                if self.apos_names.get(g) and rng.random() < .5:
                    base[g]["name"] = rng.choice(self.apos_names[g])
                base[g]["apos"] = glyph
        elif phen == "homonym_surname":
            pair, name_pool = rng.choice(self.homonyms)
            for g in base:
                base[g]["surname"] = pair[g]
        elif phen == "indeclinable_surname":
            sur = rng.choice(self.indeclinable)
            for g in base:
                base[g]["surname"] = _same(sur)
        elif phen == "foreign_name":
            fam = rng.choice(self.foreign)
            base = {g: dict(fam[g]) for g in ("ч", "ж")}
        for g in base:
            base[g].update(phen=phen, pool=name_pool)
        return base


def classify_form(surface: str) -> str:
    """Surface shape of one ОСОБА mention (also used by scripts/slice_eval.py on any data set)."""
    if re.search(r"[A-Za-z]", surface):
        return "latin"
    if re.search(r"(?<![А-ЯІЇЄҐа-яіїєґ])[А-ЯІЇЄҐ]\.", surface):
        return "initials"
    words = surface.split()
    return {1: "one_word", 2: "two_words"}.get(len(words), "full")


def target_of(rec: dict, rng: random.Random) -> tuple[str, list[int]] | None:
    """The person with the most generated (not clear-text) mentions and the indices of its annotations."""
    by = collections.defaultdict(list)
    for i, a in enumerate(rec["annotations"]):
        if a["pseudonym"].startswith("ОСОБА") and "case" in a:
            by[a["pseudonym"]].append(i)
    if not by:
        return None
    most = max(map(len, by.values()))
    label = rng.choice(sorted(lab for lab, idx in by.items() if len(idx) == most))
    return label, by[label]


def rewrite_person(rec: dict, idx: list[int], p: dict, first_names: set[str], rng: random.Random) -> tuple[str, list[dict]]:
    """Text and annotations of `rec` with the mentions `idx` of one person rewritten as person `p` (one gender)."""
    anns = rec["annotations"]
    new = {}
    for k, i in enumerate(idx):
        a = anns[i]
        tpl, sep = template_of(a["entity"], first_names)
        new[i] = render(p, a["case"], k, tpl, sep, rng)
    text, out, last, shift = rec["original"], [], 0, 0
    new_anns = []
    for i, a in enumerate(anns):  # annotations are sorted and do not overlap
        b = dict(a)
        if i in new:
            surface, affected = new[i]
            out.append(text[last:a["start"]])
            out.append(surface)
            last = a["end"]
            b.update(start=a["start"] + shift, end=a["start"] + shift + len(surface), entity=surface,
                     phenomenon=p["phen"], base_index=i, affected=affected, form=classify_form(surface))
            shift += len(surface) - (a["end"] - a["start"])
        else:
            b.update(start=a["start"] + shift, end=a["end"] + shift)
        new_anns.append(b)
    out.append(text[last:])
    original = "".join(out)
    assert all(original[a["start"]:a["end"]] == a["entity"] for a in new_anns)
    return original, new_anns


def make_variant(rec: dict, label: str, idx: list[int], phen: str, persons: AtypicalPersons,
                 first_names: set[str], rng: random.Random) -> dict:
    p = persons(phen, rng)[rec["annotations"][idx[0]]["gender"]]
    original, new_anns = rewrite_person(rec, idx, p, first_names, rng)
    meta = {**rec["meta"], "split": "test_c", "base_id": str(rec["id"]), "target": label, "phenomenon": phen}
    return {"id": f"{rec['id']}__{phen}", "original": original, "annotations": new_anns, "meta": meta}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=ROOT / "data" / "synthetic" / "test_a.jsonl")
    ap.add_argument("--output", type=Path, default=ROOT / "data" / "synthetic" / "test_c.jsonl")
    ap.add_argument("--per-doc", type=int, default=3, help="variants (different phenomena) per base document")
    args = ap.parse_args()

    base = [json.loads(line) for line in open(args.base, encoding="utf-8") if line.strip()]
    tab = su.load_name_tables(ROOT / "notebooks" / "resources")
    persons = AtypicalPersons(tab)
    first_names = {f for g in ("ч", "ж") for forms, _, _ in tab["name"][g] for f in forms}

    records, skipped = [], 0
    turn = {True: 0, False: 0}  # round-robin position, separately for targets with one and with several mentions
    for rec in base:
        rng = random.Random(f"{SEED}-atypical-{rec['id']}")
        tgt = target_of(rec, rng)
        if tgt is None:
            skipped += 1
            continue
        label, idx = tgt
        multi = len(idx) >= 2
        allowed = PHENOMENA if multi else [x for x in PHENOMENA if x not in SEQUENTIAL]
        phens = [allowed[(turn[multi] + j) % len(allowed)] for j in range(min(args.per_doc, len(allowed)))]
        turn[multi] += len(phens)
        for phen in phens:
            vrng = random.Random(f"{SEED}-atypical-{rec['id']}-{phen}")
            records.append(make_variant(rec, label, idx, phen, persons, first_names, vrng))

    sys.path.insert(0, str(ROOT / "data"))
    import evaluate as ev  # official evaluator: the set must score 1.0 against itself
    assert ev.evaluate(records, records)["final_score"] == 1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as h:
        for r in records:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")

    docs = collections.Counter(r["meta"]["phenomenon"] for r in records)
    ment = collections.Counter((a["phenomenon"], a["affected"]) for r in records for a in r["annotations"] if "phenomenon" in a)
    print(f"{args.output}: {len(records)} variants of {len(base) - skipped} {args.base.name} documents "
          f"({skipped} without generated persons skipped)")
    print("| phenomenon | docs | target mentions | showing the phenomenon |")
    for ph in PHENOMENA:
        print(f"| {ph} | {docs[ph]} | {ment[ph, True] + ment[ph, False]} | {ment[ph, True]} |")


if __name__ == "__main__":
    main()
