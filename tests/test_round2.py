import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_atypical as ba  # noqa: E402
import external_models as em  # noqa: E402
import gliner_finetune as gf  # noqa: E402
import opf_data  # noqa: E402
import slice_eval as se  # noqa: E402


def test_surface_form_and_features():
    assert ba.classify_form("Петренко О.І.") == "initials"
    assert ba.classify_form("Петренко") == "one_word"
    assert ba.classify_form("Petrenko Oleh") == "latin"
    assert ba.classify_form("Петренко-Коваль Олег Іванович") == "full"
    assert se.surface_features("Петренка-Коваля О.І.") == ["hyphen"]
    assert set(se.surface_features("ДЕМ’ЯНЧУК Мар’яна")) == {"apostrophe", "uppercase"}


def test_render_keeps_template_and_double_names():
    p = {"phen": "double_first_name", "surname": ["Петренко"] * 7,
         "name": [f"{a}-{b}" for a, b in zip(["Анна", "Анни", "Анні", "Анну", "Анною", "Анні", "Анно"],
                                              ["Марія", "Марії", "Марії", "Марію", "Марією", "Марії", "Маріє"])],
         "patronymic": ["Іванівна", "Іванівни", "Іванівні", "Іванівну", "Іванівною", "Іванівні", "Іванівно"]}
    names = {"Олег", "Ангеліна", "Ангеліни"}  # every case form, as in build_atypical.main
    rng = random.Random(0)
    for old, new in [("Демчак Ангеліни Вікентіївни", "Петренко Анни-Марії Іванівни"), ("Коваля О. І.", "Петренко А.-М. І."),
                     ("О.І. Коваля", "А.-М.І. Петренко"), ("Ангеліни Демчак", "Анни-Марії Петренко")]:
        tpl, sep = ba.template_of(old, names)
        assert ba.render(p, "родовий", 0, tpl, sep, rng) == (new, True)
    assert ba.translit("Дем'янчук Мар’яна") == "Demianchuk Mariana"


def test_minimal_pair_changes_only_the_target():
    rec = {"id": "1", "original": "Позивач Коваль Олег Іванович та свідок Шевченко О.П., суддя Іванов.", "meta": {}}
    rec["annotations"] = []
    for ent, lab, case in [("Коваль Олег Іванович", "ОСОБА_1", "називний"), ("Шевченко О.П.", "ОСОБА_2", "називний")]:
        st = rec["original"].index(ent)
        rec["annotations"].append({"start": st, "end": st + len(ent), "entity": ent, "pseudonym": lab, "case": case, "gender": "ч"})
    forms = ["Мюллер", "Мюллера", "Мюллеру", "Мюллера", "Мюллером", "Мюллері", "Мюллере"]
    persons = lambda phen, rng: {"ч": {"surname": forms, "name": ["Ганс"] * 7, "patronymic": None, "phen": phen}}
    v = ba.make_variant(rec, "ОСОБА_2", [1], "foreign_name", persons, set(), random.Random(0))
    assert v["original"] == "Позивач Коваль Олег Іванович та свідок Мюллер Г., суддя Іванов."
    a0, a1 = v["annotations"]
    assert a0 == rec["annotations"][0] and "phenomenon" not in a0
    assert a1["entity"] == "Мюллер Г." and a1["base_index"] == 1 and a1["affected"] and v["id"] == "1__foreign_name"


def test_paired_counts_lost_mentions():
    truth = [{"id": "1__x", "meta": {"base_id": "1"},
              "annotations": [{"phenomenon": "x", "base_index": 0, "affected": True},
                              {"phenomenon": "x", "base_index": 1, "affected": False}]}]
    hit = lambda r: {"recall": r, "strict": r, "hidden": r}
    res = se.paired(truth, {("1__x", 0): hit(False), ("1__x", 1): hit(False)},
                    {("1", 0): hit(True), ("1", 1): hit(True)}, n_boot=10)
    assert res["x"]["n"] == 1 and res["x"]["recall"]["delta"] == -1.0 and res["x"]["recall"]["lost"] == 1


def test_apply_config_maps_thresholds_strips_and_resolves_overlaps():
    text = "Позивач (Петренко О.О.), тел. 0671234567."
    s = text.index("(")
    raw = [[s, text.index(")") + 1, "person", 0.9],          # brackets stripped, the initial's dot kept
           [s + 1, s + 9, "organization", 0.95],              # unmapped label -> dropped
           [text.index("067"), len(text), "phone number", 0.5],  # final sentence dot stripped
           [text.index("067"), len(text) - 1, "username", 0.1]]  # below threshold
    cfg = {"map": {**em.GLINER_BASE, "organization": None}, "threshold": 0.3}
    out = [(text[a:b], c) for a, b, c in em.apply_config(text, raw, cfg)]
    assert out == [("Петренко О.О.", "ОСОБА"), ("0671234567", "НОМЕР")]


def test_gliner_windows_never_cut_entities():
    text = " ".join(["слово"] * 8) + " Петренко Олег Іванович " + " ".join(["слово"] * 8)
    st = text.index("Петренко")
    row = {"original": text, "annotations": [{"start": st, "end": st + len("Петренко Олег Іванович"), "pseudonym": "ОСОБА_1"}]}
    exs = gf.doc_to_examples(row, window=9, keep_empty=1.0, rng=random.Random(0))
    with_ent = [ex for ex in exs if ex["ner"]]
    assert len(with_ent) == 1
    i, j, lab = with_ent[0]["ner"][0]
    assert with_ent[0]["tokenized_text"][i:j + 1] == ["Петренко", "Олег", "Іванович"] and lab == "person name"


def test_opf_conversion():
    row = {"id": 7, "original": "Іван, АА1234ВВ", "annotations": [{"start": 6, "end": 14, "pseudonym": "НОМЕР_1"},
                                                                   {"start": 0, "end": 4, "pseudonym": "ОСОБА_1"}]}
    out = opf_data.convert(row)
    assert out["label"] == [{"category": "osoba", "start": 0, "end": 4}, {"category": "nomer", "start": 6, "end": 14}]
    assert out["info"] == {"id": "7"}


def test_person_linking_joins_forms_and_keeps_namesakes_apart():
    from pseudonyms import assign_pseudonyms
    text = "Петренко О.О. позов до Петренка Олега Олеговича; Петренко І.В. свідок; Петренко пояснив."
    names = ["Петренко О.О.", "Петренка Олега Олеговича", "Петренко І.В.", "Петренко"]
    spans, pos = [], 0
    for n in names:
        s = text.index(n, pos)
        spans.append((s, s + len(n), "ОСОБА"))
        pos = s + len(n)
    codes = [a["pseudonym"] for a in assign_pseudonyms(text, spans)]
    assert codes[0] == codes[1] != codes[2]
    assert codes[3] == codes[2]          # surname only -> the most recently mentioned namesake
    old = [a["pseudonym"] for a in assign_pseudonyms(text, spans, linking=False)]
    assert old[0] != old[1]
