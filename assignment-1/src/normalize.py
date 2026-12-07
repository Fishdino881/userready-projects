"""Convert raw model outputs into the canonical label format.

This module never *finds* information in a document. It only reformats a value the
model has already extracted (e.g. "1st April 2008" -> "01.04.2008", "Rs.12,000/-" -> "12000",
"two months" -> "60"), so that it can be compared to the ground truth.
"""
from __future__ import annotations

import math

import dateparser
from word2number import w2n

FIELDS = [
    "Aggrement Value",
    "Aggrement Start Date",
    "Aggrement End Date",
    "Renewal Notice (Days)",
    "Party One",
    "Party Two",
]

_HONORIFICS = {"mr", "mrs", "ms", "miss", "sri", "shri", "smt", "prof", "dr", "m/s"}
_DATE_FILLERS = {"day", "of", "the", "end", "dated", "on", "from", "till", "until"}
_DAYS_PER_UNIT = {"day": 1, "week": 7, "month": 30, "year": 365}


def is_blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().lower() in {"", "none", "null", "nan", "n/a", "not found", "not mentioned"}


def _to_number(text: str) -> float | None:
    """Parse '12,000.00', 'Rs. 9,000/-', '6.500.00' or 'six thousand five hundred'."""
    cleaned = text.lower().replace("rs", " ").replace("/-", " ").replace("inr", " ")
    digits = "".join(ch for ch in cleaned if ch.isdigit() or ch in ".,")
    if any(ch.isdigit() for ch in digits):
        # Drop trailing decimal part such as ".00" / ",00"; remaining separators are thousands marks.
        for sep in (".", ","):
            head, _, tail = digits.rpartition(sep)
            if head and len(tail) == 2:
                digits = head
                break
        digits = digits.replace(",", "").replace(".", "")
        return float(digits) if digits else None
    try:
        return float(w2n.word_to_num(cleaned))
    except ValueError:
        return None


def normalize_amount(value) -> str:
    if is_blank(value):
        return ""
    number = value if isinstance(value, (int, float)) else _to_number(str(value))
    return "" if number is None else str(int(round(number)))


def normalize_date(value, prefer_day: str = "first") -> str:
    if is_blank(value):
        return ""
    # Drop filler words dateparser does not understand ("20th day of May", "end of March 2009").
    text = " ".join(w for w in str(value).replace(",", " ").split() if w.lower() not in _DATE_FILLERS)
    parsed = dateparser.parse(
        text,
        languages=["en"],
        settings={"PARSERS": ["custom-formats", "absolute-time"], "DATE_ORDER": "DMY", "PREFER_DAY_OF_MONTH": prefer_day, "REQUIRE_PARTS": ["month", "year"]},
    )
    if parsed is None:
        # Labels contain impossible calendar dates such as 31.11.2009; keep a well-formed
        # dd.mm.yyyy answer from the model even when no parser accepts it.
        parts = text.replace("/", ".").replace("-", ".").split(".")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            day, month, year = parts
            return f"{int(day):02d}.{int(month):02d}.{year}"
        return ""
    return parsed.strftime("%d.%m.%Y")


def normalize_days(value) -> str:
    if is_blank(value):
        return ""
    if isinstance(value, (int, float)):
        return str(int(value))
    text = str(value).lower().replace("-", " ").replace("(", " ").replace(")", " ")
    unit = next((u for u in _DAYS_PER_UNIT if u in text), "day")
    words = [w for w in text.split() if not any(u in w for u in _DAYS_PER_UNIT)]
    count = _to_number(" ".join(words)) if words else 1.0
    if count is None:
        count = 1.0  # "a month's notice"
    return str(int(count * _DAYS_PER_UNIT[unit]))


def normalize_party(value) -> str:
    if is_blank(value):
        return ""
    tokens = str(value).replace("\n", " ").split()
    while tokens:
        head, dot, rest = tokens[0].partition(".")
        if head.lower() not in _HONORIFICS:
            break
        tokens = ([rest] if rest else []) + tokens[1:]  # "Mr." / "Mrs.Asha" -> drop the title
    return " ".join(tokens).strip(" ,.;:")


def normalize_record(raw: dict) -> dict:
    return {
        "Aggrement Value": normalize_amount(raw.get("Aggrement Value")),
        "Aggrement Start Date": normalize_date(raw.get("Aggrement Start Date"), "first"),
        "Aggrement End Date": normalize_date(raw.get("Aggrement End Date"), "last"),
        "Renewal Notice (Days)": normalize_days(raw.get("Renewal Notice (Days)")),
        "Party One": normalize_party(raw.get("Party One")),
        "Party Two": normalize_party(raw.get("Party Two")),
    }
