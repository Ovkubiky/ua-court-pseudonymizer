"""Pseudonym assignment shared by every system (ours, regex-free baselines, external models), so that consistency
and deanonymization metrics differ only by the detected spans, never by the linking step.

A person mention gets the code of the first earlier mention with the same key: the nominative of a known surname
form (reviewed table notebooks/resources/name_declensions.csv), otherwise the normalised surface."""
from __future__ import annotations

import csv
import re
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


def assign_pseudonyms(text: str, spans: list[tuple[int, int, str]]) -> list[dict]:
    counters = {category: 0 for category in CATEGORIES}
    keys = {category: {} for category in CATEGORIES}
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
        if key not in keys[category]:
            counters[category] += 1
            keys[category][key] = counters[category]
        annotations.append({
            "start": start,
            "end": end,
            "pseudonym": f"{category}_{keys[category][key]}",
        })
    return sorted(annotations, key=lambda item: (item["start"], item["end"], item["pseudonym"]))
