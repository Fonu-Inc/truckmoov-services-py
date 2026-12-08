"""Turns OCR text lines into the fields onboarding asks about.

Kept free of any OCR dependency so the mapping can be tested against real
Nigerian document wording without a model installed, and so a change of engine
never means rewriting the part that decides what a field means.

A value is only read next to a label that names its field. OCR line order is
not layout: in a two-column document the detector can return every value one
line later than its label. Lines therefore keep their boxes, and a label is
paired with the nearest value to its right on the same baseline, or the nearest
value below it in the same column. A candidate that does not parse as the
field's own shape is not a value for that field, and a field whose label has no
value beside it comes back empty rather than borrowing the next number on the
page.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime

FIELDS = (
    "organization_name",
    "rc_number",
    "tax_identification_number",
    "identification_number",
    "address",
    "issued_on",
)

# How far below a label a value may sit before it belongs to another row. A
# stacked layout puts its value about half a line down; a missing value leaves
# the next row's value much further away.
_MAX_BELOW_GAP = 100
_MAX_DATE_PAIR_GAP = 300.0
# Text-only input has no boxes; keep the old bounded lookahead for it.
_LOOKAHEAD_LINES = 2

# RC, BN and IT are separate CAC registers, so the prefix is part of the number.
_RC_PATTERN = re.compile(r"\b(RC|BN|IT)[\s\-/]?(\d{4,10})\b", re.IGNORECASE)
_TIN_PATTERN = re.compile(r"\b(\d{8,15}(?:-\d{4})?)\b")
# NIMC prints some slips grouped 4-3-4. Both forms are the same identifier and
# are returned without spaces, so the two passes reconcile them as one read.
_NIN_PATTERN = re.compile(r"\b(\d{4})\s*(\d{3})\s*(\d{4})\b|\b(\d{11})\b")
_DATE_PATTERN = re.compile(
    r"\b(\d{1,2}[/\-\s](?:\d{1,2}|[A-Za-z]{3,9})[/\-\s]\d{2,4})\b"
)
# The shape a licence number is printed in is not settled, so only the label
# decides the field and the shape check below is deliberately loose.
_LICENCE_RUN = re.compile(r"[A-Za-z0-9]+(?:[ -][A-Za-z0-9]+)*")
_LICENCE_PIECE = re.compile(r"[A-Za-z]{1,4}|\d{2,}|(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{4,}")
_MAX_LICENCE_PIECES = 5
# A Nigerian mobile number is eleven digits and starts with a network prefix.
# A number with exactly that shape is a phone before it is a NIN or a TIN, and
# an ambiguous read has to be null rather than a wrong identifier.
_PHONE_PATTERN = re.compile(r"^(?:0[789][01]\d{8}|234\d{10})$")

_DATE_FORMATS = (
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%d/%m/%y",
    "%d-%m-%y",
    "%d.%m.%y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d %B %Y",
    "%d %b %Y",
    "%d %B %y",
    "%d %b %y",
    "%d-%B-%Y",
    "%d-%b-%Y",
    "%d/%B/%Y",
    "%d/%b/%Y",
)

_NIN_LABELS = ("nin", "national identification", "identification number")
_LICENCE_LABELS = ("licence no", "licence number", "dl no", "driving licence number")

_LABELS = {
    "organization_name": ("company name", "name of company", "business name", "registered name"),
    "rc_number": ("rc number", "rc no", "registration number", "company number"),
    "tax_identification_number": ("tin", "tax identification", "taxpayer identification"),
    # A licence number is an identification number: the platform sends one
    # field for both, so which reader runs is decided by the label, not by
    # documentType.
    "identification_number": _NIN_LABELS + _LICENCE_LABELS,
    "address": ("address", "registered address", "office address", "service address"),
    "issued_on": ("date of issue", "issued on", "issue date", "date issued"),
}


def _label_pattern(label: str) -> re.Pattern[str]:
    """Matches a label with any (or no) separators between its words.

    OCR drops the spaces in `DATEOFISSUE` and mixes the case in `DATE Of
    ISSuE`; both name the same field. The lookarounds keep `TIN` out of
    `CONSULTING` and `NIN` out of `MINING`.
    """
    words = [re.escape(word) for word in label.split()]
    return re.compile(
        r"(?<![A-Za-z0-9])" + r"[^A-Za-z0-9]*".join(words) + r"(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


_LABEL_PATTERNS = {
    field: tuple((label, _label_pattern(label)) for label in labels)
    for field, labels in _LABELS.items()
}

# Values with a shape of their own are claimed first, so a text field cannot
# take a date or an identifier that belongs to another field on the same row.
_CLAIM_ORDER = (
    "rc_number",
    "tax_identification_number",
    "identification_number",
    "issued_on",
    "organization_name",
    "address",
)

_IDENTIFIER_FIELDS = frozenset(
    {"rc_number", "tax_identification_number", "identification_number"}
)


@dataclass(frozen=True)
class ExtractedField:
    field: str
    value: str | None
    confidence: float


@dataclass(frozen=True)
class _Line:
    text: str
    box: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class _Candidate:
    value: str
    kind: int  # 0 inline, 1 right on the baseline, 2 below, 3 text-only lookahead
    primary: float
    secondary: float


def extract_fields(lines: Sequence[object]) -> list[ExtractedField]:
    """Best reading of each field from one OCR pass.

    Accepts plain strings (tests, callers without layout) and objects with
    ``text`` and ``box`` attributes, which is what the OCR pass returns.
    """
    entries = [_line(entry) for entry in lines]
    entries = [entry for entry in entries if entry.text]

    claimed: set[str] = set()
    by_field: dict[str, tuple[str | None, float]] = {}

    for field in _CLAIM_ORDER:
        choice = _choose(field, entries, claimed)
        if choice is not None:
            value, _kind = choice
            claimed.add(_claim_key(field, value))
            by_field[field] = (value, 0.9)
            continue

        fallback = _FALLBACKS.get(field)
        value = fallback(entries) if fallback is not None else None
        if value:
            claimed.add(_claim_key(field, value))
            # An unlabelled hit is a guess from shape alone, and scored as one.
            by_field[field] = (value, 0.5)
        else:
            by_field[field] = (None, 0.0)

    return [ExtractedField(field, *by_field[field]) for field in FIELDS]


def reconcile(
    first: Sequence[ExtractedField], second: Sequence[ExtractedField]
) -> list[ExtractedField]:
    """Keeps only what two passes over different renderings agreed on.

    A single pass reports a confidence the engine invented about itself. Two
    passes over the same page preprocessed differently disagree exactly where
    the read was marginal, which is the signal worth acting on: a field the
    passes read differently scores zero and can never reach a decision.

    Agreement is on meaning, not bytes: `12 MAZI FEDELIS STREET` and
    `12 mAZI fEDeLIS STrEet` are the same address, and `22/11/2024` and
    `22-11-2024` are the same day. A wrong casing no longer throws away a
    correct read, while a single different digit in an identifier still does.
    The first pass's original string is what comes back.
    """
    by_field = {entry.field: entry for entry in second}

    reconciled: list[ExtractedField] = []
    for entry in first:
        other = by_field.get(entry.field)
        if (
            other is not None
            and entry.value is not None
            and other.value is not None
            and _same_value(entry.field, entry.value, other.value)
        ):
            reconciled.append(
                ExtractedField(entry.field, entry.value, min(entry.confidence, other.confidence))
            )
        elif entry.value is None and (other is None or other.value is None):
            reconciled.append(ExtractedField(entry.field, None, 0.0))
        else:
            value = entry.value if entry.value is not None else other.value
            reconciled.append(ExtractedField(entry.field, value, 0.0))

    return reconciled


def _line(entry: object) -> _Line:
    if isinstance(entry, str):
        return _Line(_collapse(entry))
    text = getattr(entry, "text", None)
    if text is None:
        return _Line(_collapse(str(entry)))
    return _Line(_collapse(str(text)), getattr(entry, "box", None))


def _choose(field: str, entries: Sequence[_Line], claimed: set[str]) -> tuple[str, int] | None:
    for candidate in sorted(_candidates(field, entries), key=_candidate_order):
        if _claim_key(field, candidate.value) in claimed:
            continue
        return candidate.value, candidate.kind
    return None


def _candidate_order(candidate: _Candidate) -> tuple[int, float, float]:
    return (candidate.kind, candidate.primary, candidate.secondary)


def _candidates(field: str, entries: Sequence[_Line]) -> list[_Candidate]:
    if field == "issued_on":
        return _date_candidates(entries)

    found: list[_Candidate] = []

    for index, entry in enumerate(entries):
        for start, end, label in _label_spans(field, entry.text):
            reader = _reader_for(field, label)
            tail = _tail(entry.text, end)
            if tail and not _labels_another_field(tail, field):
                value = reader(tail)
                if value:
                    found.append(_Candidate(value, 0, 0.0, 0.0))

            if entry.box is None:
                for offset, other in enumerate(
                    entries[index + 1 : index + 1 + _LOOKAHEAD_LINES], start=1
                ):
                    if _labels_another_field(other.text, field):
                        break
                    value = reader(other.text)
                    if value:
                        found.append(_Candidate(value, 3, float(offset), 0.0))
                continue

            anchor = _anchor_x(entry, end)
            for other in entries:
                if other is entry or other.box is None:
                    continue
                if _labels_another_field(other.text, field):
                    continue
                value = reader(other.text)
                if not value:
                    continue

                if _on_same_baseline(entry.box, other.box) and other.box[0] >= anchor - 8:
                    found.append(
                        _Candidate(value, 1, max(0.0, other.box[0] - anchor), 0.0)
                    )
                elif _below_in_column(entry.box, other.box) and not _line_between(
                    entries, entry.box, other.box
                ):
                    found.append(
                        _Candidate(
                            value,
                            2,
                            max(0.0, other.box[1] - entry.box[3]),
                            abs(other.box[0] - entry.box[0]),
                        )
                    )

    return found


def _label_spans(field: str, text: str) -> list[tuple[int, int, str]]:
    spans = []
    for label, patterns in _LABEL_PATTERNS[field]:
        spans.extend(
            (match.start(), match.end(), label) for match in patterns.finditer(text)
        )
    return spans


def _reader_for(field: str, label: str) -> Callable[[str], str | None]:
    if field == "identification_number":
        return _read_licence if label in _LICENCE_LABELS else _read_nin
    return _VALUE_READERS[field]


def _tail(text: str, end: int) -> str:
    return text[end:].lstrip(" \t:;,.\\-_/|")


def _anchor_x(entry: _Line, match_end: int) -> float:
    assert entry.box is not None
    x0, _y0, x1, _y1 = entry.box
    if not entry.text:
        return x1
    fraction = min(1.0, match_end / len(entry.text))
    return x0 + (x1 - x0) * fraction


def _on_same_baseline(
    label: tuple[float, float, float, float],
    value: tuple[float, float, float, float],
) -> bool:
    top = max(label[1], value[1])
    bottom = min(label[3], value[3])
    if bottom <= top:
        return False
    shorter = min(label[3] - label[1], value[3] - value[1])
    return shorter > 0 and (bottom - top) / shorter >= 0.5


def _below_in_column(
    label: tuple[float, float, float, float],
    value: tuple[float, float, float, float],
) -> bool:
    gap = value[1] - label[3]
    if gap < -5 or gap > _MAX_BELOW_GAP:
        return False

    overlap = min(label[2], value[2]) - max(label[0], value[0])
    narrower = min(label[2] - label[0], value[2] - value[0])
    return narrower > 0 and overlap / narrower >= 0.2


# A date printed under one of these labels is not the issue date, however
# close the layout puts it. The expiry date is the one that gets borrowed.
_OTHER_DATE_LABEL = re.compile(
    r"\b(?:expir(?:y|es|ation)|valid\s+until|date\s+of\s+birth|d\.?o\.?b\.?)\b",
    re.IGNORECASE,
)


def _line_between(
    entries: Sequence[_Line],
    label: tuple[float, float, float, float],
    value: tuple[float, float, float, float],
) -> bool:
    """True when another line sits between a label and a value below it.

    A value two rows down is another row's value, even when it parses as this
    field's shape. Without this, a missing issue date would quietly borrow the
    expiry date printed under it.
    """
    top, bottom = label[3], value[1]
    if bottom <= top:
        return False

    for entry in entries:
        if entry.box is None:
            continue
        box = entry.box
        if box[3] <= top + 1 or box[1] >= bottom - 1:
            continue
        overlap = min(label[2], box[2]) - max(label[0], box[0])
        if overlap > 0:
            return True
    return False


def _labels_another_field(line: str, field: str) -> bool:
    return any(
        pattern.search(line)
        for other, patterns in _LABEL_PATTERNS.items()
        if other != field
        for _label, pattern in patterns
    )


def _read_rc(line: str) -> str | None:
    match = _RC_PATTERN.search(line)
    return f"{match.group(1).upper()}{match.group(2)}" if match else None


def _looks_like_phone(value: str) -> bool:
    digits = re.sub(r"[^0-9]", "", value)
    return bool(_PHONE_PATTERN.match(digits))


def _read_tin(line: str) -> str | None:
    match = _TIN_PATTERN.search(line)
    if not match or _looks_like_phone(match.group(1)):
        return None
    return match.group(1)


def _read_nin(line: str) -> str | None:
    match = _NIN_PATTERN.search(line)
    if not match:
        return None
    value = match.group(4) or f"{match.group(1)}{match.group(2)}{match.group(3)}"
    # An eleven-digit run that is exactly a mobile number is not an identifier.
    if _looks_like_phone(value):
        return None
    return value


def _read_licence(line: str) -> str | None:
    """The alphanumeric token a licence number is printed as, whatever its shape."""
    for run in _LICENCE_RUN.finditer(line):
        text = run.group(0)
        # A date on the same row is the expiry date, not a licence number.
        if _DATE_PATTERN.search(text) or _parse_date(text) is not None:
            continue

        pieces: list[str] = []
        for piece in re.split(r"[ -]", text):
            # A word after the number (`EXPIRE`) is not part of it.
            if not _LICENCE_PIECE.fullmatch(piece):
                break
            pieces.append(piece)

        for count in range(min(_MAX_LICENCE_PIECES, len(pieces)), 0, -1):
            value = "".join(pieces[:count]).upper()
            if _is_licence_number(value):
                return value
    return None


def _is_licence_number(value: str) -> bool:
    if not 6 <= len(value) <= 20:
        return False
    if sum(character.isdigit() for character in value) < 4:
        return False
    if not any(character.isalpha() for character in value):
        return False
    return not _looks_like_phone(value)


def _read_date(line: str) -> str | None:
    match = _DATE_PATTERN.search(line)
    if not match:
        return None
    value = match.group(1)
    # A date that does not exist (day 32, month 13) is an OCR misread, and a
    # confidently wrong issue date is worse than an empty one.
    return value if _parse_date(value) is not None else None


def _date_candidates(entries: Sequence[_Line]) -> list[_Candidate]:
    """Pairs the issue-date label with its value, not with the expiry date.

    On a tilted table the value column sits one row above the label column, so
    line order and baselines both suggest the expiry value is the issue value.
    Pair the date labels and the date values by their order in the column
    instead. If the counts differ a value is missing, and the only safe answer
    is no value: a borrowed expiry date is worse than an empty issue date.
    """
    inline: list[_Candidate] = []
    labels: list[_Line] = []
    values: list[_Line] = []

    for entry in entries:
        spans = _label_spans("issued_on", entry.text)
        if spans:
            if len(spans) == 1:
                tail = _tail(entry.text, spans[0][1])
                value = _read_date(tail)
                if value:
                    inline.append(_Candidate(value, 0, 0.0, 0.0))
            if entry.box is not None:
                labels.append(entry)
            continue
        if entry.box is None:
            continue
        if _OTHER_DATE_LABEL.search(entry.text):
            labels.append(entry)
            continue
        value = _read_date(entry.text)
        if value:
            values.append(entry)

    if inline:
        return inline
    if not labels or len(labels) != len(values):
        return []

    labels.sort(key=lambda entry: (entry.box[1], entry.box[0]))
    values.sort(key=lambda entry: (entry.box[1], entry.box[0]))
    for label, value in zip(labels, values):
        if not _label_spans("issued_on", label.text):
            continue
        if value.box[0] <= label.box[0]:
            continue
        if abs(value.box[1] - label.box[1]) > _MAX_DATE_PAIR_GAP:
            continue
        parsed = _read_date(value.text)
        if parsed:
            return [_Candidate(parsed, 0, 0.0, 0.0)]
    return []


def _read_text(line: str) -> str | None:
    """A value has to look like a value: some letters, not a bare label."""
    candidate = line.strip(" \t:;,.\\-_/|")
    if len(candidate) < 3:
        return None
    if not re.search(r"[A-Za-z]", candidate):
        return None
    if candidate.endswith(":"):
        return None
    return candidate


def _read_address(line: str) -> str | None:
    """An address has a street number or a comma; a bare state name does not.

    Without this, a label in a stacked layout pairs with `ENUGU` from the
    state-of-origin row below it, and both passes agree on that wrong value.
    """
    candidate = _read_text(line)
    if candidate is None:
        return None
    if re.search(r"\d", candidate):
        return candidate
    if "," in candidate and len(candidate.split()) >= 3:
        return candidate
    return None


_VALUE_READERS: dict[str, Callable[[str], str | None]] = {
    "organization_name": _read_text,
    "rc_number": _read_rc,
    "tax_identification_number": _read_tin,
    "address": _read_address,
    "issued_on": _read_date,
}


def _read_unlabelled_rc(entries: Sequence[_Line]) -> str | None:
    for entry in entries:
        value = _read_rc(entry.text)
        if value:
            return value
    return None


_FALLBACKS: dict[str, Callable[[Sequence[_Line]], str | None]] = {
    # An RC number carries its own prefix, so it is recognisable without a
    # label. A bare NIN, TIN or date is not, which is why they have none.
    "rc_number": _read_unlabelled_rc,
}


def _same_value(field: str, left: str, right: str) -> bool:
    return _comparable(field, left) == _comparable(field, right)


def _comparable(field: str, value: str):
    if field == "issued_on":
        parsed = _parse_date(value)
        if parsed is not None:
            return ("date", parsed)
    if field in _IDENTIFIER_FIELDS:
        # Every letter, digit and separator counts. Only case and whitespace are
        # ignored: a hyphen one pass saw and the other did not is a difference
        # worth zeroing, because the string is the identifier.
        return ("identifier", re.sub(r"\s", "", value.casefold()))
    return ("text", _normalise_text(value))


def _normalise_text(value: str) -> str:
    # The engine often drops the space after a comma on a degraded read. That
    # is the same address, not a disagreement, so punctuation spacing is not
    # part of the comparison. Letters and digits still are.
    text = re.sub(r"\s*([,.;:])\s*", r"\1", value)
    return re.sub(r"\s+", " ", text).strip().rstrip(" .,;:-").casefold()


def _claim_key(field: str, value: str) -> str:
    if field == "issued_on":
        parsed = _parse_date(value)
        if parsed is not None:
            return f"date:{parsed.isoformat()}"
    if field in _IDENTIFIER_FIELDS:
        return re.sub(r"[^0-9a-z]", "", value.casefold())
    return _normalise_text(value)


def _parse_date(value: str) -> date | None:
    spaced = " ".join(value.strip().split())
    # Try the string as printed and with spaces read as separators, so
    # `22 NOV 2024` and `22/11/2024` are both a date.
    for text in (spaced, spaced.replace(" ", "/")):
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(text, fmt).date()
            except ValueError:
                continue
    return None


def _collapse(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()
