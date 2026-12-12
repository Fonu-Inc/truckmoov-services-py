"""Turns OCR text lines into the fields onboarding asks about.

Kept free of any OCR dependency so the mapping can be tested against real
Nigerian document wording without a model installed, and so a change of engine
never means rewriting the part that decides what a field means.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Callable, Iterable, Sequence

FIELDS = (
    "organization_name",
    "rc_number",
    "tax_identification_number",
    "identification_number",
    "address",
    "issued_on",
    "full_name",
)

NAME_PART_FIELDS = ("surname", "first_name", "middle_name")

# The only document a person's name is read from.
NAME_DOCUMENT_TYPES = ("identification_card",)

# A vehicle licence and a certificate of ownership print the same particulars.
VEHICLE_DOCUMENT_TYPES = ("vehicle_license", "proof_of_ownership")

VEHICLE_FIELDS = (
    "registration_number",
    "vehicle_make",
    "vehicle_model",
    "owner_name",
    "chassis_number",
    "engine_number",
    "vehicle_color",
    "expiry_date",
)

# A label is only trusted when it sits on, or immediately before, the value.
# Scanning the whole page for a loose number pattern is what produces the
# confident nonsense that makes an extraction worse than no extraction.
_LOOKAHEAD_LINES = 2

# RC, BN and IT are separate CAC registers, so the prefix is part of the number.
_RC_PATTERN = re.compile(r"\b(RC|BN|IT)[\s\-/]?(\d{4,10})\b", re.IGNORECASE)
_TIN_PATTERN = re.compile(r"\b(\d{8,15}(?:-\d{4})?)\b")
_NIN_PATTERN = re.compile(r"\b(\d{11})\b")
_DATE_PATTERN = re.compile(
    r"\b(\d{1,2}[/\-\s](?:\d{1,2}|[A-Za-z]{3,9})[/\-\s]\d{2,4})\b"
)

_LABELS = {
    "organization_name": ("company name", "name of company", "business name", "registered name"),
    "rc_number": ("rc number", "rc no", "registration number", "company number"),
    "tax_identification_number": ("tin", "tax identification", "taxpayer identification"),
    "identification_number": ("nin", "national identification", "identification number"),
    "address": ("address", "registered address", "office address", "service address"),
    "issued_on": ("date of issue", "issued on", "issue date", "date issued"),
}

# Whole words only: "tin" must not match CONSULTING, nor "nin" MINING.
_LABEL_PATTERNS = {
    field: re.compile(r"\b(?:" + "|".join(map(re.escape, labels)) + r")\b")
    for field, labels in _LABELS.items()
}


@dataclass(frozen=True)
class ExtractedField:
    field: str
    value: str | None
    confidence: float


def extract_fields(
    lines: Sequence[str], document_type: str | None = None
) -> list[ExtractedField]:
    """Best reading of each field from one OCR pass."""
    cleaned = [_collapse(line) for line in lines if _collapse(line)]

    fields = [
        ExtractedField(field, *_read(field, cleaned))
        for field in FIELDS
        if field != "full_name"
    ] + [ExtractedField("full_name", *_read_full_name(cleaned, document_type))]
    if document_type in NAME_DOCUMENT_TYPES:
        fields += _read_name_parts(cleaned)
    if document_type in VEHICLE_DOCUMENT_TYPES:
        fields += extract_vehicle_fields(cleaned)
    return fields


def reconcile(
    first: Sequence[ExtractedField], second: Sequence[ExtractedField]
) -> list[ExtractedField]:
    """Keeps only what two passes over different renderings agreed on.

    A single pass reports a confidence the engine invented about itself. Two
    passes over the same page preprocessed differently disagree exactly where
    the read was marginal, which is the signal worth acting on: a field the
    passes read differently scores zero and can never reach a decision.
    """
    by_field = {entry.field: entry for entry in second}

    reconciled: list[ExtractedField] = []
    for entry in first:
        other = by_field.get(entry.field)
        if other is not None and other.value == entry.value and entry.value is not None:
            reconciled.append(
                ExtractedField(entry.field, entry.value, min(entry.confidence, other.confidence))
            )
        elif entry.value is None and (other is None or other.value is None):
            agreed_empty = other is not None and entry.confidence > 0 and other.confidence > 0
            reconciled.append(
                ExtractedField(entry.field, None, min(entry.confidence, other.confidence) if agreed_empty else 0.0)
            )
        else:
            value = entry.value if entry.value is not None else other.value
            reconciled.append(ExtractedField(entry.field, value, 0.0))

    return reconciled


# A document whose first pass misses one of these is read a second time.
KEY_FIELDS = {
    "identification_card": ("full_name", "identification_number"),
    "vehicle_license": ("registration_number", "owner_name"),
    "proof_of_ownership": ("registration_number", "owner_name"),
}


def needs_second_pass(
    fields: Sequence[ExtractedField],
    document_type: str | None,
    line_confidence: Callable[[str], float],
    floor: float,
) -> bool:
    """Whether the first pass was marginal enough to be worth checking."""
    keys = KEY_FIELDS.get(document_type or "", ())
    return any(
        (field.value is None and field.field in keys)
        or (field.value is not None and line_confidence(field.value) < floor)
        for field in fields
    )


def _read(field: str, lines: Sequence[str]) -> tuple[str | None, float]:
    labelled = _near_label(field, lines)
    if labelled is not None:
        return labelled, 0.9

    fallback = _FALLBACKS.get(field)
    if fallback is None:
        return None, 0.0

    value = fallback(lines)
    # An unlabelled hit is a guess from shape alone, and is scored as one.
    return (value, 0.5) if value else (None, 0.0)


def _near_label(field: str, lines: Sequence[str]) -> str | None:
    reader = _VALUE_READERS[field]

    for index, line in enumerate(lines):
        if not _LABEL_PATTERNS[field].search(line.lower()):
            continue

        for candidate in lines[index : index + _LOOKAHEAD_LINES + 1]:
            is_label_line = candidate is line
            # Labels delimit values. A following line that announces a
            # different field is the start of that field, not the value of
            # this one, and reading it as this one is how a company name comes
            # back as an RC number.
            if not is_label_line and _labels_another_field(candidate, field):
                break

            value = reader(candidate, is_label_line=is_label_line)
            if value:
                return value

    return None


def _labels_another_field(line: str, field: str) -> bool:
    lowered = line.lower()
    return any(
        pattern.search(lowered) for other, pattern in _LABEL_PATTERNS.items() if other != field
    )


def _read_rc(line: str, is_label_line: bool = False) -> str | None:
    match = _RC_PATTERN.search(line)
    return f"{match.group(1).upper()}{match.group(2)}" if match else None


def _read_tin(line: str, is_label_line: bool = False) -> str | None:
    match = _TIN_PATTERN.search(line)
    return match.group(1) if match else None


def _read_nin(line: str, is_label_line: bool = False) -> str | None:
    match = _NIN_PATTERN.search(line)
    return match.group(1) if match else None


def _read_date(line: str, is_label_line: bool = False) -> str | None:
    match = _DATE_PATTERN.search(line)
    return match.group(1) if match else None


def _read_text(line: str, is_label_line: bool = False) -> str | None:
    """The value written after a label, or the whole line when it stands alone."""
    if is_label_line:
        _, separator, tail = line.partition(":")
        candidate = tail if separator else ""
    else:
        candidate = line

    candidate = _collapse(candidate)
    if len(candidate) < 3:
        return None
    # A second label is not a value.
    if candidate.endswith(":"):
        return None
    return candidate


_VALUE_READERS: dict[str, Callable[..., str | None]] = {
    "organization_name": _read_text,
    "rc_number": _read_rc,
    "tax_identification_number": _read_tin,
    "identification_number": _read_nin,
    "address": _read_text,
    "issued_on": _read_date,
}


def _first_match(pattern: re.Pattern[str], lines: Iterable[str]) -> str | None:
    for line in lines:
        match = pattern.search(line)
        if match:
            return match.group(1)
    return None


_FALLBACKS: dict[str, Callable[[Sequence[str]], str | None]] = {
    # An RC number carries its own prefix, so it is recognisable without a
    # label. A bare number is not, which is why TIN and NIN have no fallback.
    "rc_number": lambda lines: next(filter(None, map(_read_rc, lines)), None),
    "issued_on": lambda lines: _first_match(_DATE_PATTERN, lines),
}


_NAME_PART_LABELS = {
    "surname": re.compile(r"\b(?:surname|last\s+name|family\s+name)\b", re.IGNORECASE),
    "first": re.compile(
        r"\b(?:first\s+name|given\s+names?|forenames?)\b", re.IGNORECASE
    ),
    "middle": re.compile(
        r"\b(?:middle\s+names?|other\s+names?)\b", re.IGNORECASE
    ),
}
# Anchored: "name" inside "First Name" or "Company Name" is not a full name.
_FULL_NAME_LABEL = re.compile(r"^(?:full\s+)?names?\b", re.IGNORECASE)

# Whatever else an ID card labels; the line that announces one ends a name.
_ID_CARD_LABELS = re.compile(
    r"\b(?:nin|date\s+of\s+birth|dob|sex|gender|nationality|height|address|"
    r"date\s+of\s+issue|issue\s+date|expiry|expiry\s+date|blood\s+group|"
    r"signature|licence|license|class|state|tracking\s+id|document\s+no)\b",
    re.IGNORECASE,
)

_TITLES = {
    "mr", "mrs", "miss", "ms", "dr", "chief", "alhaji", "alhaja", "prof", "engr",
    "rev", "hon", "barr", "sir", "dame", "mallam", "pastor", "arc",
}
_EMPTY_VALUES = {"nil", "none", "n/a", "na", "-"}
_NAME_WORD = re.compile(r"^[^\W\d_][^\W\d_'.\-]*(?:['.\-][^\W\d_]*)*\.?$")


def _read_full_name(
    lines: Sequence[str], document_type: str | None
) -> tuple[str | None, float]:
    """First, middle and last name, in that order, from a labelled ID card.

    Name parts are only read beside their own labels: an ID card carries a
    headline in capitals that is shaped exactly like a name.
    """
    if document_type not in NAME_DOCUMENT_TYPES:
        return None, 0.0

    surname = _at_least_two(_near_name_label(lines, _NAME_PART_LABELS["surname"]))
    first = _at_least_two(_near_name_label(lines, _NAME_PART_LABELS["first"]))
    if surname and first:
        middle = _near_name_label(lines, _NAME_PART_LABELS["middle"])
        return " ".join(part for part in (first, middle, surname) if part), 0.9

    # A single name line is reported in the order the card prints it.
    full = _at_least_two(_near_name_label(lines, _FULL_NAME_LABEL))
    return (full, 0.9) if full else (None, 0.0)


def _read_name_parts(lines: Sequence[str]) -> list[ExtractedField]:
    """Surname, first and middle name, each only from beside its own label.

    A middle name reads as None with full confidence when its label is printed
    empty (NIL), and with no confidence when the card has no middle name label.
    """
    surname = _at_least_two(_near_name_label(lines, _NAME_PART_LABELS["surname"]))
    first = _at_least_two(_near_name_label(lines, _NAME_PART_LABELS["first"]))
    if not (surname and first):
        return [ExtractedField(name, None, 0.0) for name in NAME_PART_FIELDS]
    middle = _near_name_label(lines, _NAME_PART_LABELS["middle"])
    middle_labelled = any(_NAME_PART_LABELS["middle"].search(line) for line in lines)
    return [
        ExtractedField("surname", surname, 0.9),
        ExtractedField("first_name", first, 0.9),
        ExtractedField("middle_name", middle, 0.9 if middle or middle_labelled else 0.0),
    ]


def _at_least_two(name: str | None) -> str | None:
    """A middle initial stands alone; a surname, first name or full name does not."""
    return name if name and len(name.replace(" ", "")) >= 2 else None


def _near_name_label(lines: Sequence[str], label: re.Pattern[str]) -> str | None:
    for index, line in enumerate(lines):
        match = label.search(line)
        if not match:
            continue

        value = _name_value(_until_next_label(line[match.end() :]))
        if value is not None:
            return value or None

        for candidate in lines[index + 1 : index + _LOOKAHEAD_LINES + 1]:
            if _labels_a_name_or_id_field(candidate):
                break
            value = _name_value(candidate)
            if value is not None:
                return value or None

    return None


def _until_next_label(text: str) -> str:
    """One OCR line can carry two labels: "Surname ADEBAYO First Name JOHN"."""
    starts = [
        match.start()
        for pattern in (_ID_CARD_LABELS, *_NAME_PART_LABELS.values())
        for match in [pattern.search(text)]
        if match
    ]
    return text[: min(starts)] if starts else text


def _labels_a_name_or_id_field(line: str) -> bool:
    return bool(
        _FULL_NAME_LABEL.search(line)
        or _ID_CARD_LABELS.search(line)
        or any(pattern.search(line) for pattern in _NAME_PART_LABELS.values())
    )


def _name_value(text: str) -> str | None:
    """The name in text, "" for a printed blank, or None when text holds no name."""
    # A bilingual label carries its translation after a slash: "Surname/Nom".
    text = re.sub(r"^\s*/\s*[^\W\d_]+", "", text)
    text = _collapse(text.strip(" :-|"))
    if not text:
        return None
    if text.lower() in _EMPTY_VALUES:
        return ""

    # A stray full stop is the commonest difference between the two passes.
    words = [word.rstrip(".") for word in text.replace(",", " ").split()]
    words = [word for word in words if word]
    while words and words[0].lower() in _TITLES:
        words.pop(0)
    if not words or not all(_NAME_WORD.match(word) for word in words):
        return None
    return " ".join(words)


_VEHICLE_LABELS = {
    "registration_number": (
        r"(?:vehicle\s+)?(?:registration|reg\.?)\s*(?:number|no\.?|#)"
        r"|plate\s*(?:number|no\.?)|number\s+plate|licen[cs]e\s+plate(?:\s+(?:number|no\.?))?"
    ),
    "vehicle_make": r"(?:vehicle\s+)?make(?:\s+of\s+vehicle)?|manufacturer",
    "vehicle_model": r"(?:vehicle\s+)?model",
    "owner_name": r"name\s+of\s+owner|owner['’]?s?\s+name|registered\s+owner|owner|^names?",
    "chassis_number": r"chassis\s*(?:number|no\.?)?|vehicle\s+identification\s+number|vin",
    "engine_number": r"engine\s*(?:number|no\.?)",
    "vehicle_color": r"colou?r",
    "expiry_date": r"expiry(?:\s+date)?|date\s+of\s+expiry|expires?(?:\s+on)?|valid\s+(?:till|until|to)",
}
_VEHICLE_LABEL_PATTERNS = {
    field: re.compile(r"(?:\b|^)(?:" + label + r")\b", re.IGNORECASE)
    for field, label in _VEHICLE_LABELS.items()
}
# Printed beside the particulars; a line that announces one ends a value.
_VEHICLE_OTHER_LABELS = re.compile(
    r"\b(?:address|date\s+of\s+issue|issue\s+date|date\s+issued|issued\s+on|engine\s+capacity|"
    r"capacity|tyre|year\s+of\s+manufacture|amount|fee|receipt|licen[cs]e\s+no|serial\s+no|"
    r"category|usage|purpose|state|lga|signature)\b",
    re.IGNORECASE,
)
_MAKE_MODEL_LABEL = re.compile(r"\bmake\s*(?:/|&|and)\s*model\b", re.IGNORECASE)
_MULTI_WORD_MAKES = (
    "MERCEDES BENZ", "MERCEDES-BENZ", "LAND ROVER", "ROLLS ROYCE", "ALFA ROMEO",
    "ASTON MARTIN", "GREAT WALL", "MAN DIESEL", "INNOSON IVM",
)
_PLATE_PATTERN = re.compile(r"\b([A-Z]{2,3})[\s\-]?(\d{2,4})[\s\-]?([A-Z]{1,3})\b")
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_MONTHS = {
    name: index
    for index, names in enumerate(
        (("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
         ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
         ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"), ("dec", "december")),
        start=1,
    )
    for name in names
}


def extract_vehicle_fields(lines: Sequence[str]) -> list[ExtractedField]:
    """The particulars a vehicle licence or certificate of ownership prints, each beside its label."""
    values: dict[str, str | None] = {field: None for field in VEHICLE_FIELDS}
    combined = _near_vehicle_label(lines, "make_model", _MAKE_MODEL_LABEL, _read_vehicle_text)
    if combined:
        values["vehicle_make"], values["vehicle_model"] = _split_make_model(combined)

    for field in VEHICLE_FIELDS:
        if values[field] is None:
            values[field] = _near_vehicle_label(
                lines, field, _VEHICLE_LABEL_PATTERNS[field], _VEHICLE_READERS[field]
            )

    readings = [
        ExtractedField(field, values[field], 0.9 if values[field] else 0.0)
        for field in VEHICLE_FIELDS
    ]
    if values["registration_number"] is None:
        plate = next(filter(None, (_read_plate_shape(line) for line in lines)), None)
        if plate:
            readings[0] = ExtractedField("registration_number", plate, 0.5)
    return readings


def _near_vehicle_label(
    lines: Sequence[str],
    field: str,
    label: re.Pattern[str],
    reader: Callable[[str], str | None],
) -> str | None:
    for index, line in enumerate(lines):
        match = label.search(line)
        if not match or _is_a_longer_label(line, match, field):
            continue
        tail = _until_next_vehicle_label(line[match.end() :], field)
        value = reader(tail.strip(" :-|."))
        if value:
            return value
        if tail.strip(" :-|."):
            continue
        for candidate in lines[index + 1 : index + _LOOKAHEAD_LINES + 1]:
            if _labels_a_vehicle_field(candidate):
                break
            value = reader(candidate)
            if value:
                return value
    return None


def _is_a_longer_label(line: str, match: re.Match[str], field: str) -> bool:
    """"Model" inside "Make/Model", or "owner" inside "Owner's Address", is another label."""
    if field in ("vehicle_make", "vehicle_model") and _MAKE_MODEL_LABEL.search(line):
        return True
    if field == "owner_name" and re.match(r"['’]?s?\s+address", line[match.end() :], re.IGNORECASE):
        return True
    return False


def _until_next_vehicle_label(text: str, field: str) -> str:
    starts = [
        match.start()
        for other, pattern in _VEHICLE_LABEL_PATTERNS.items()
        if other != field
        for match in [pattern.search(text)]
        if match and match.start() > 0
    ]
    other = _VEHICLE_OTHER_LABELS.search(text)
    if other and other.start() > 0:
        starts.append(other.start())
    return text[: min(starts)] if starts else text


def _labels_a_vehicle_field(line: str) -> bool:
    return bool(
        _VEHICLE_OTHER_LABELS.search(line)
        or _MAKE_MODEL_LABEL.search(line)
        or any(pattern.search(line) for pattern in _VEHICLE_LABEL_PATTERNS.values())
    )


def _split_make_model(value: str) -> tuple[str, str | None]:
    upper = value.upper()
    for make in _MULTI_WORD_MAKES:
        if upper.startswith(make):
            rest = value[len(make) :].strip(" /-")
            return value[: len(make)], rest or None
    first, _, rest = value.partition(" ")
    return first, rest.strip(" /-") or None


def _read_vehicle_text(text: str) -> str | None:
    value = _collapse(text.strip(" :-|"))
    if len(value) < 2 or value.lower() in _EMPTY_VALUES or value.endswith(":"):
        return None
    return value


def _read_owner(text: str) -> str | None:
    value = _read_vehicle_text(text)
    if value is None or not re.search(r"[^\W\d_]{2}", value):
        return None
    words = [word for word in value.replace(",", " ").split() if word]
    while words and words[0].lower().rstrip(".") in _TITLES:
        words.pop(0)
    return " ".join(words) or None


def _read_plate(text: str) -> str | None:
    shaped = _read_plate_shape(text.upper())
    if shaped:
        return shaped
    match = re.match(r"\s*([A-Z0-9]+(?:[\s\-][A-Z0-9]+){0,2})", text.upper())
    plate = re.sub(r"[\s\-]", "", match.group(1)) if match else ""
    if 5 <= len(plate) <= 10 and re.search(r"\d", plate) and re.search(r"[A-Z]", plate):
        return plate
    return None


def _read_plate_shape(text: str) -> str | None:
    match = _PLATE_PATTERN.search(text)
    return "".join(match.groups()) if match else None


def _read_serial(text: str) -> str | None:
    match = re.match(r"\s*([A-Z0-9][A-Z0-9\-]{4,24})\b", text.upper())
    serial = match.group(1).replace("-", "") if match else ""
    return serial if 5 <= len(serial) <= 20 and re.search(r"\d", serial) else None


def _read_color(text: str) -> str | None:
    value = _read_vehicle_text(text)
    if value is None or not re.fullmatch(r"[^\W\d_]+(?:[\s/\-][^\W\d_]+){0,2}", value):
        return None
    return value


def _read_expiry(text: str) -> str | None:
    iso = _ISO_DATE.search(text)
    if iso:
        return _iso(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
    match = _DATE_PATTERN.search(text)
    if not match:
        return None
    day, month, year = re.split(r"[/\-\s]", match.group(1))
    month_number = int(month) if month.isdigit() else _MONTHS.get(month.lower())
    if month_number is None:
        return None
    year_number = int(year) + (2000 if len(year) == 2 else 0)
    return _iso(year_number, month_number, int(day))


def _iso(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


_VEHICLE_READERS: dict[str, Callable[[str], str | None]] = {
    "registration_number": _read_plate,
    "vehicle_make": _read_vehicle_text,
    "vehicle_model": _read_vehicle_text,
    "owner_name": _read_owner,
    "chassis_number": _read_serial,
    "engine_number": _read_serial,
    "vehicle_color": _read_color,
    "expiry_date": _read_expiry,
}


def _collapse(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()
