"""Pseudonym assignment shared by every system (ours, regex-free baselines, external models), so that consistency
and deanonymization metrics differ only by the detected spans, never by the linking step.

Person mentions are linked within a document (linking=True, default): every mention is split into surname, first
name and patronymic (pymorphy3 tags Surn / Name / Patr, initials "О.О."), and joins the most recent earlier person
whose surname shares a normal form and whose known initials do not contradict it ("Петренко О.О." ~ "Петренка Олега
Олеговича" ~ "Петренко"; "Петренко О.О." and "Петренко І.В." stay apart). Mentions without a surname fall back to
the old key: the nominative of a known surname form (notebooks/resources/name_declensions.csv), else the normalised
surface. linking=False gives that old behaviour for every mention."""
from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("ОСОБА", "АДРЕСА", "НОМЕР", "ІНФОРМАЦІЯ")


def load_surname_map() -> dict[str, str]:
    result = {}
    path = ROOT / "notebooks" / "resources" / "name_declensions.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["тип"] != "прізвище":
                continue
            nominative = row["називний"].strip().lower()
            for column in ("називний", "родовий", "давальний", "знахідний", "орудний", "місцевий", "кличний"):
                form = row[column].strip().lower()
                if form:
                    result[form] = nominative
    return result


SURNAME_MAP = load_surname_map()


def normalized_surface(text: str) -> str:
    import unicodedata
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def person_key(surface: str) -> str:
    words = re.findall(r"[А-ЯІЇЄҐа-яіїєґ'’ʼ\-]+", surface.lower())
    for word in words:
        if word in SURNAME_MAP:
            return "surname:" + SURNAME_MAP[word]
    return "surface:" + normalized_surface(surface).replace(" ", "")


_MORPH = None
INITIAL = re.compile(r"(?<![A-Za-zА-ЯІЇЄҐа-яіїєґ])([A-ZА-ЯІЇЄҐ])\.")
WORD = re.compile(r"[A-Za-zА-ЯІЇЄҐа-яіїєґ'’ʼ\-]{2,}")
PATR_END = re.compile(r"(ович|евич|євич|івна|ївна|овна)(а|у|ем|ові|еві|і|ою|о|и|ій)?$")


def _parses(word: str):
    global _MORPH
    if _MORPH is None:
        import pymorphy3
        _MORPH = pymorphy3.MorphAnalyzer(lang="uk")
    return _MORPH.parse(word)


@lru_cache(maxsize=200_000)
def _word_info(word: str) -> tuple[str, frozenset[str]]:
    """(role, normal forms): role is surname / first / patr."""
    if not re.search(r"[а-яіїєґ]", word):          # Latin script: no morphology
        return "surname", frozenset({word})
    parses = _parses(word)
    tags = {g for p in parses for g in ("Surn", "Name", "Patr") if g in p.tag}
    if "Patr" in tags or PATR_END.search(word):
        return "patr", frozenset(p.normal_form for p in parses if "Patr" in p.tag) or frozenset({word})
    if "Name" in tags and "Surn" not in tags:
        return "first", frozenset(p.normal_form for p in parses if "Name" in p.tag)
    forms = {p.normal_form for p in parses if "Surn" in p.tag} or {p.normal_form for p in parses if "NOUN" in p.tag}
    return "surname", frozenset(forms | {word})


def _surname_forms(word: str) -> frozenset[str]:
    if "-" in word:                                # double surname: normalise each part
        parts = [sorted(_word_info(part)[1])[0] for part in word.split("-") if part]
        return frozenset({"-".join(parts), word})
    return _word_info(word)[1]


def parse_person(surface: str) -> dict | None:
    """Surname normal forms and first-name / patronymic initials of one mention; None if it has no surname."""
    initials = INITIAL.findall(surface)
    rest = INITIAL.sub(" ", surface)
    surname, first, patr = None, None, None
    for word in WORD.findall(rest):
        word = word.lower().strip("-")
        role = "surname" if "-" in word else _word_info(word)[0]
        if role == "surname" and surname is None:
            surname = _surname_forms(word)
        elif role == "first" and first is None:
            first = word[0]
        elif role == "patr" and patr is None:
            patr = word[0]
        elif role == "surname":                    # second surname-like word: probably an unknown first name
            first = first or word[0]
    if surname is None:
        return None
    if initials:
        first = first or initials[0].lower()
        if len(initials) > 1:
            patr = patr or initials[1].lower()
    return {"surname": surname, "first": first, "patr": patr}


def _compatible(person: dict, mention: dict) -> bool:
    return bool(person["surname"] & mention["surname"]) and all(
        person[k] is None or mention[k] is None or person[k] == mention[k] for k in ("first", "patr"))


def assign_pseudonyms(text: str, spans: list[tuple[int, int, str]], linking: bool = True) -> list[dict]:
    counters = {category: 0 for category in CATEGORIES}
    keys = {category: {} for category in CATEGORIES}
    persons: list[dict] = []                       # linked persons of this document, in order of first mention
    annotations = []
    for start, end, category in spans:
        if start < 0 or end > len(text) or start >= end:
            raise AssertionError(
                f"Decoded invalid span [{start}, {end}) for text length {len(text)}"
            )
        surface = text[start:end]
        if not surface.strip():
            raise AssertionError(f"Decoded whitespace-only span [{start}, {end})")
        key = person_key(surface) if category == "ОСОБА" else "surface:" + normalized_surface(surface)
        mention = parse_person(surface) if linking and category == "ОСОБА" else None
        if mention is not None:
            match = [p for p in persons if _compatible(p, mention)]
            # prefer a person whose initials agree fully, then the most recently mentioned one
            match.sort(key=lambda p: (sum(p[k] is not None and p[k] == mention[k] for k in ("first", "patr")), p["last"]))
            if match:
                person = match[-1]
                person["surname"] = person["surname"] | mention["surname"]
                for k in ("first", "patr"):
                    person[k] = person[k] or mention[k]
            else:
                counters[category] += 1
                person = {**mention, "id": counters[category]}
                persons.append(person)
            person["last"] = start
            keys[category].setdefault(key, person["id"])
            annotations.append({"start": start, "end": end, "pseudonym": f"{category}_{person['id']}"})
            continue
        if key not in keys[category]:
            counters[category] += 1
            keys[category][key] = counters[category]
        annotations.append({
            "start": start,
            "end": end,
            "pseudonym": f"{category}_{keys[category][key]}",
        })
    return sorted(annotations, key=lambda item: (item["start"], item["end"], item["pseudonym"]))
