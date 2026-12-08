#!/usr/bin/env python3
"""Builds the synthetic documents the extraction measurement runs against.

Every name, number, address and date below is invented here from a fixed seed.
No real identity document, applicant record or provider number is read, and the
script never touches the network. Output lands in eval/build/ together with
ground_truth.json, so the whole set can be rebuilt and compared later.

    python eval/generate_documents.py [--seed 20261205] [--out eval/build]
                                      [--sandbox-numbers sandbox_numbers.example.json]

    python eval/generate_documents.py --out eval/build-heldout --variant heldout --seed 991

The `heldout` variant changes font family, text size, margins, row and column
spacing and the inline label punctuation, and adds CAC and TIN certificates.
It exists to measure the rules on documents they were not written against; nothing
was tuned after seeing it.

Document types:
    nin_slip         NIMC-style national identity slip
    drivers_licence  FRSC-style driver's licence
    cac_certificate  CAC certificate of incorporation (held-out build only)
    tin_certificate  FIRS tax identification number certificate (held-out only)

Quality variants, each as a still image and as a one-page PDF:
    clean_scan      flat render, no degradation at all
    phone_photo     perspective, blur, noise, uneven light, JPEG compression
    tilted          rotated 5-12 degrees
    low_contrast    faded photocopy: grey text on grey paper
plus one 2-page PDF per identity: page 1 the identity, page 2 its particulars.
"""

from __future__ import annotations

import argparse
import json
import random
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PAGE_W, PAGE_H = 1654, 2339  # A4 at 200 DPI, the resolution the service renders at
MARGIN = 130
IMAGE_DPI = 200

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
FONT_REGULAR = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"
# A different family for the held-out set: the same letters, drawn differently,
# so a rule tuned to DejaVu's width fails here rather than in production.
ALT_FONT_DIR = Path("/usr/share/fonts/truetype/liberation")
ALT_FONT_REGULAR = ALT_FONT_DIR / "LiberationSans-Regular.ttf"
ALT_FONT_BOLD = ALT_FONT_DIR / "LiberationSans-Bold.ttf"

FIELDS = (
    "organization_name",
    "rc_number",
    "tax_identification_number",
    "identification_number",
    "address",
    "issued_on",
)

QUALITIES = ("clean_scan", "phone_photo", "tilted", "low_contrast")

DOCUMENT_TYPES = ("nin_slip", "drivers_licence")
LAYOUTS = ("inline", "columns", "stacked")

SURNAMES = [
    "ADEYEMI", "OKONKWO", "BALOGUN", "EZIKE", "MUSA",
    "OGUNDIPE", "NWACHUKWU", "ABUBAKAR", "OLADIPO", "IKHINE",
]
FIRST_NAMES = [
    "OLUWASEUN", "CHINEDU", "AISHA", "EMEKA", "TUNDE",
    "NGOZI", "IBRAHIM", "FUNMILAYO", "DANJUMA", "ADAEZE",
]
MIDDLE_NAMES = [
    "TUNDE", "CHUKWUMA", "MORENIKE", "SULEIMAN", "AYODELE",
    "IFEYINWA", "BELLO", "OLUWAKEMI", "GARBA", "UCHENNA",
]
STREETS = [
    "12 MAZI FEDELIS STREET", "45 ADEBAYO DOHERTY ROAD", "7 OKPARA AVENUE",
    "23 RING ROAD", "18 AHMADU BELLO WAY", "56 OLD ABEOKUTA ROAD",
    "9 EMIR PALACE ROAD", "31 AWOLOWO ROAD", "64 IKORODU ROAD",
    "5 TAFA BALEWA SQUARE",
]
DISTRICTS = [
    "IKEJA, LAGOS", "WUSE II, ABUJA", "SURULERE, LAGOS", "MOKOLA, IBADAN",
    "KADUNA SOUTH, KADUNA", "PORT HARCOURT, RIVERS", "GRA, BENIN CITY",
    "BODIJA, IBADAN", "KANO MUNICIPAL, KANO", "ASABA, DELTA",
]
ORIGIN_STATES = ["LAGOS", "ENUGU", "KADUNA", "OYO", "RIVERS", "KANO", "DELTA", "ANAMBRA"]


@dataclass(frozen=True)
class Style:
    """How a document is drawn. The held-out variant changes only this."""

    regular: Path
    bold: Path
    scale: float
    margin: int
    row_gap: int
    column_offset: int
    stack_offset: int
    stack_gap: int
    inline_colon: bool
    group_gap: str
    layout_offset: int


STYLES = {
    "default": Style(
        FONT_REGULAR, FONT_BOLD, 1.0, MARGIN, 104, 660, 40, 152, True, " ", 0
    ),
    "heldout": Style(
        ALT_FONT_REGULAR,
        ALT_FONT_BOLD,
        1.07,
        150,
        118,
        590,
        56,
        168,
        False,
        "  ",
        1,
    ),
}

STYLE = STYLES["default"]


def _font(bold: bool, size: int) -> ImageFont.FreeTypeFont:
    scaled = max(12, round(size * STYLE.scale))
    return ImageFont.truetype(str(STYLE.bold if bold else STYLE.regular), scaled)


def _rng_for(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{seed}:{name}".encode()))


def _date(rng: random.Random, start_year: int = 2019, end_year: int = 2025) -> str:
    year = rng.randint(start_year, end_year)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    return f"{day:02d}/{month:02d}/{year}"


def _date_of_birth(rng: random.Random) -> str:
    year = rng.randint(1972, 2001)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    return f"{day:02d}/{month:02d}/{year}"


def _nin(rng: random.Random) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(11))


def _licence_number(rng: random.Random) -> str:
    letters = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(3))
    digits = "".join(str(rng.randint(0, 9)) for _ in range(8))
    return f"{letters}{digits}"


def _group_nin(nin: str) -> str:
    """NIMC prints some slips with the 11 digits grouped 4-3-4."""
    gap = STYLE.group_gap
    return f"{nin[:4]}{gap}{nin[4:7]}{gap}{nin[7:]}"


# --------------------------------------------------------------------------- #
# Identities and their ground truth
# --------------------------------------------------------------------------- #


def build_identities(seed: int, count: int = 10) -> list[dict]:
    rng = random.Random(seed)
    identities: list[dict] = []
    used_numbers: set[str] = set()

    for index in range(count):
        number = _nin(rng)
        while number in used_numbers:
            number = _nin(rng)
        used_numbers.add(number)

        surname = SURNAMES[index % len(SURNAMES)]
        first = FIRST_NAMES[(index * 3 + 1) % len(FIRST_NAMES)]
        middle = MIDDLE_NAMES[(index * 7 + 2) % len(MIDDLE_NAMES)]
        nin_format = "grouped" if index % 3 == 1 else "plain"

        identities.append(
            {
                "identityId": f"nin_{index + 1:02d}",
                "documentType": "nin_slip",
                "layout": LAYOUTS[(index + STYLE.layout_offset) % len(LAYOUTS)],
                "ninFormat": nin_format,
                "truth": {
                    "organization_name": None,
                    "rc_number": None,
                    "tax_identification_number": None,
                    "identification_number": number,
                    "address": f"{STREETS[index % len(STREETS)]}, {DISTRICTS[index % len(DISTRICTS)]}",
                    "issued_on": _date(rng, 2020, 2024),
                },
                "display": {
                    "surname": surname,
                    "firstName": first,
                    "middleName": middle,
                    "dateOfBirth": _date_of_birth(rng),
                    "sex": "F" if index % 2 else "M",
                    "stateOfOrigin": ORIGIN_STATES[index % len(ORIGIN_STATES)],
                    "reference": f"NIMC/ABJ/{rng.randint(2019, 2024)}/{rng.randint(10000, 99999)}",
                },
            }
        )

    for index in range(count):
        number = _licence_number(rng)
        while number in used_numbers:
            number = _licence_number(rng)
        used_numbers.add(number)

        surname = SURNAMES[(index * 3 + 4) % len(SURNAMES)]
        first = FIRST_NAMES[(index * 5 + 2) % len(FIRST_NAMES)]
        middle = MIDDLE_NAMES[(index * 3 + 5) % len(MIDDLE_NAMES)]
        issued = _date(rng, 2021, 2025)
        expiry_year = int(issued.split("/")[2]) + 3

        identities.append(
            {
                "identityId": f"dl_{index + 1:02d}",
                "documentType": "drivers_licence",
                "layout": LAYOUTS[(index + 1 + STYLE.layout_offset) % len(LAYOUTS)],
                "truth": {
                    "organization_name": None,
                    "rc_number": None,
                    "tax_identification_number": None,
                    "identification_number": number,
                    "address": f"{STREETS[(index + 3) % len(STREETS)]}, {DISTRICTS[(index + 4) % len(DISTRICTS)]}",
                    "issued_on": issued,
                },
                "display": {
                    "surname": surname,
                    "firstName": first,
                    "middleName": middle,
                    "dateOfBirth": _date_of_birth(rng),
                    "sex": "M" if index % 2 else "F",
                    "bloodGroup": ["O+", "A+", "B-", "AB+"][index % 4],
                    "licenceClass": ["B", "C", "D", "E"][index % 4],
                    "expiry": f"{issued.split('/')[0]}/{issued.split('/')[1]}/{expiry_year}",
                    "reference": f"FRSC/ABJ/{rng.randint(2021, 2025)}/{rng.randint(10000, 99999)}",
                },
            }
        )

    return identities


COMPANY_NAMES = (
    "ARNE LOGISTICS LIMITED",
    "DELTA HAULAGE NIGERIA LIMITED",
    "KANO FREIGHT SERVICES LIMITED",
)
TAXPAYERS = (("OKONKWO", "CHINEDU"), ("ADEYEMI", "FUNMILAYO"), ("MUSA", "IBRAHIM"))


def build_certificates(seed: int) -> list[dict]:
    """CAC and TIN certificates, the two document types never measured before.

    They only exist in the held-out build: the first set is what the rules were
    written against, and adding types to it now would change the baseline.
    """
    rng = random.Random(seed + 7)
    certificates: list[dict] = []

    for index, name in enumerate(COMPANY_NAMES):
        certificates.append(
            {
                "identityId": f"cac_{index + 1:02d}",
                "documentType": "cac_certificate",
                "layout": LAYOUTS[(index + STYLE.layout_offset) % len(LAYOUTS)],
                "truth": {
                    "organization_name": name,
                    "rc_number": f"RC{rng.randint(1000000, 9999999)}",
                    "tax_identification_number": (
                        f"{rng.randint(10000000, 99999999)}-{rng.randint(1000, 9999)}"
                    ),
                    "identification_number": None,
                    "address": (
                        f"{STREETS[(index + 5) % len(STREETS)]}, "
                        f"{DISTRICTS[(index + 2) % len(DISTRICTS)]}"
                    ),
                    "issued_on": _date(rng, 2018, 2024),
                },
                "display": {
                    "reference": f"CAC/ABJ/{rng.randint(2018, 2024)}/{rng.randint(10000, 99999)}"
                },
            }
        )

    for index, (surname, first) in enumerate(TAXPAYERS):
        certificates.append(
            {
                "identityId": f"tin_{index + 1:02d}",
                "documentType": "tin_certificate",
                "layout": LAYOUTS[(index + 2 + STYLE.layout_offset) % len(LAYOUTS)],
                "truth": {
                    # The schema's only name field is an organisation name, and
                    # this taxpayer is a person, so the truth is null.
                    "organization_name": None,
                    "rc_number": None,
                    "tax_identification_number": (
                        f"{rng.randint(10000000, 99999999)}-{rng.randint(1000, 9999)}"
                    ),
                    "identification_number": None,
                    "address": (
                        f"{STREETS[(index + 2) % len(STREETS)]}, "
                        f"{DISTRICTS[(index + 6) % len(DISTRICTS)]}"
                    ),
                    "issued_on": _date(rng, 2018, 2024),
                },
                "display": {
                    "taxpayer": f"{first} {surname}",
                    "reference": f"FIRS/ABJ/{rng.randint(2018, 2024)}/{rng.randint(10000, 99999)}",
                },
            }
        )

    return certificates


def apply_sandbox_numbers(identities: list[dict], override: dict | None) -> None:
    """Replaces fake numbers with a provider's sandbox ones, when supplied.

    `types` overrides every identity of that type; `identities` overrides one
    identity by its id and wins over the type override.
    """
    if not override:
        return

    by_type = override.get("types") or {}
    by_identity = override.get("identities") or {}

    for identity in identities:
        for field, value in (by_type.get(identity["documentType"]) or {}).items():
            if field in FIELDS:
                identity["truth"][field] = value
        for field, value in (by_identity.get(identity["identityId"]) or {}).items():
            if field in FIELDS:
                identity["truth"][field] = value


# --------------------------------------------------------------------------- #
# Page rendering
# --------------------------------------------------------------------------- #


def _draw_header(draw: ImageDraw.ImageDraw, lines: list[tuple[str, int, bool]]) -> int:
    y = STYLE.margin
    for text, size, bold in lines:
        font = _font(bold, size)
        width = draw.textlength(text, font=font)
        draw.text(((PAGE_W - width) / 2, y), text, font=font, fill="black")
        y += size + 24
    return y


def _draw_photo(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    w, h = 360, 430
    draw.rectangle([x, y, x + w, y + h], outline="black", width=4, fill=(221, 221, 221))
    draw.ellipse([x + w / 2 - 70, y + 60, x + w / 2 + 70, y + 200], fill=(170, 170, 170))
    draw.ellipse([x + w / 2 - 120, y + 200, x + w / 2 + 120, y + h + 120], fill=(170, 170, 170))


def _draw_rows(
    draw: ImageDraw.ImageDraw,
    rows: list[tuple[str, str]],
    layout: str,
    start_y: int,
) -> int:
    label_font = _font(True, 30)
    value_font = _font(False, 32)
    y = start_y

    separator = ": " if STYLE.inline_colon else "  "
    for label, value in rows:
        if layout == "inline":
            draw.text((STYLE.margin, y), f"{label}{separator}{value}", font=value_font, fill="black")
            y += STYLE.row_gap
        elif layout == "columns":
            draw.text((STYLE.margin, y), label, font=label_font, fill="black")
            draw.text((STYLE.margin + STYLE.column_offset, y), value, font=value_font, fill="black")
            y += STYLE.row_gap
        else:  # stacked
            draw.text((STYLE.margin, y), label, font=label_font, fill="black")
            draw.text((STYLE.margin + STYLE.stack_offset, y + 46), value, font=value_font, fill="black")
            y += STYLE.stack_gap
        y += 8

    return y


def _draw_footer(draw: ImageDraw.ImageDraw, lines: list[str]) -> None:
    y = PAGE_H - STYLE.margin - 26 * len(lines)
    for line in lines:
        draw.text((STYLE.margin, y), line, font=_font(False, 22), fill=(90, 90, 90))
        y += 26


def render_nin_page(identity: dict, include_particulars: bool = True) -> Image.Image:
    """Front page of a NIN slip. Without particulars, the address and issue date
    are left for page 2, which is where a two-page PDF has to read them from."""
    truth, display = identity["truth"], identity["display"]

    number = truth["identification_number"] or ""
    if identity.get("ninFormat") == "grouped":
        number = _group_nin(number)

    rows = [
        ("SURNAME", display["surname"]),
        ("FIRST NAME", display["firstName"]),
        ("MIDDLE NAME", display["middleName"]),
        ("DATE OF BIRTH", display["dateOfBirth"]),
        ("SEX", display["sex"]),
        ("STATE OF ORIGIN", display["stateOfOrigin"]),
        ("NIN", number),
    ]
    if include_particulars:
        rows.insert(6, ("ADDRESS", truth["address"] or ""))
        rows.append(("DATE OF ISSUE", truth["issued_on"] or ""))

    page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    draw = ImageDraw.Draw(page)
    y = _draw_header(
        draw,
        [
            ("FEDERAL REPUBLIC OF NIGERIA", 36, True),
            ("NATIONAL IDENTITY MANAGEMENT COMMISSION", 32, True),
            ("NATIONAL e-ID CARD / NIN SLIP", 28, False),
        ],
    )
    draw.line([(MARGIN, y + 10), (PAGE_W - MARGIN, y + 10)], fill="black", width=3)
    _draw_photo(draw, PAGE_W - MARGIN - 360, y + 40)
    _draw_rows(draw, rows, identity["layout"], y + 60)
    _draw_footer(
        draw,
        [
            f"REF: {display['reference']}",
            "THIS SLIP IS NOT A PROOF OF NIGERIAN CITIZENSHIP",
        ],
    )
    return page


def render_dl_page(identity: dict, include_particulars: bool = True) -> Image.Image:
    """Front page of a licence. Without particulars, the address and issue date
    are left for the back page, as they are on the real card."""
    truth, display = identity["truth"], identity["display"]

    rows = [
        ("LICENCE NO", truth["identification_number"] or ""),
        ("SURNAME", display["surname"]),
        ("GIVEN NAMES", f"{display['firstName']} {display['middleName']}"),
        ("DATE OF BIRTH", display["dateOfBirth"]),
        ("SEX", display["sex"]),
        ("BLOOD GROUP", display["bloodGroup"]),
        ("EXPIRY DATE", display["expiry"]),
        ("CLASS", display["licenceClass"]),
    ]
    if include_particulars:
        rows.insert(6, ("ADDRESS", truth["address"] or ""))
        rows.insert(7, ("DATE OF ISSUE", truth["issued_on"] or ""))

    page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    draw = ImageDraw.Draw(page)
    y = _draw_header(
        draw,
        [
            ("FEDERAL REPUBLIC OF NIGERIA", 36, True),
            ("FEDERAL ROAD SAFETY CORPS", 32, True),
            ("DRIVER'S LICENCE", 30, False),
        ],
    )
    draw.line([(MARGIN, y + 10), (PAGE_W - MARGIN, y + 10)], fill="black", width=3)
    _draw_photo(draw, PAGE_W - MARGIN - 360, y + 40)
    _draw_rows(draw, rows, identity["layout"], y + 60)
    _draw_footer(
        draw,
        [
            f"REF: {display['reference']}",
            "THIS LICENCE IS THE PROPERTY OF THE FEDERAL ROAD SAFETY CORPS",
        ],
    )
    return page


def render_cac_page(certificate: dict) -> Image.Image:
    """A CAC certificate: no photograph, the register number and TIN in the body."""
    truth, display = certificate["truth"], certificate["display"]
    rc = truth["rc_number"] or ""

    rows = [
        ("COMPANY NAME", truth["organization_name"] or ""),
        ("RC NUMBER", f"RC {rc[2:]}"),
        ("TIN", truth["tax_identification_number"] or ""),
        ("REGISTERED ADDRESS", truth["address"] or ""),
        ("DATE OF ISSUE", truth["issued_on"] or ""),
    ]

    page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    draw = ImageDraw.Draw(page)
    y = _draw_header(
        draw,
        [
            ("FEDERAL REPUBLIC OF NIGERIA", 36, True),
            ("CORPORATE AFFAIRS COMMISSION", 32, True),
            ("CERTIFICATE OF INCORPORATION", 30, False),
        ],
    )
    draw.line([(STYLE.margin, y + 10), (PAGE_W - STYLE.margin, y + 10)], fill="black", width=3)
    _draw_rows(draw, rows, certificate["layout"], y + 80)
    _draw_footer(
        draw,
        [
            f"REF: {display['reference']}",
            "THIS CERTIFICATE IS ISSUED ELECTRONICALLY",
        ],
    )
    return page


def render_tin_page(certificate: dict) -> Image.Image:
    """A TIN certificate: the number, the taxpayer and where they are registered."""
    truth, display = certificate["truth"], certificate["display"]

    rows = [
        ("TIN", truth["tax_identification_number"] or ""),
        ("TAXPAYER NAME", display["taxpayer"]),
        ("REGISTERED ADDRESS", truth["address"] or ""),
        ("DATE OF ISSUE", truth["issued_on"] or ""),
    ]

    page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    draw = ImageDraw.Draw(page)
    y = _draw_header(
        draw,
        [
            ("FEDERAL REPUBLIC OF NIGERIA", 36, True),
            ("FEDERAL INLAND REVENUE SERVICE", 32, True),
            ("TAX IDENTIFICATION NUMBER CERTIFICATE", 28, False),
        ],
    )
    draw.line([(STYLE.margin, y + 10), (PAGE_W - STYLE.margin, y + 10)], fill="black", width=3)
    _draw_rows(draw, rows, certificate["layout"], y + 80)
    _draw_footer(
        draw,
        [
            f"REF: {display['reference']}",
            "QUOTE THIS NUMBER ON EVERY TAX FILING",
        ],
    )
    return page


def render_continuation_page(identity: dict) -> Image.Image:
    """Page 2 of the 2-page PDF: the particulars the front page left off.

    Address and issue date appear only here, so a two-page PDF is a real test of
    whether the second page is read rather than a repeat of page 1.
    """
    truth = identity["truth"]
    page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    draw = ImageDraw.Draw(page)
    y = _draw_header(draw, [("PARTICULARS (CONTINUED)", 32, True)])
    draw.line([(MARGIN, y + 10), (PAGE_W - MARGIN, y + 10)], fill="black", width=3)

    rows = [
        ("ADDRESS", truth["address"] or ""),
        ("DATE OF ISSUE", truth["issued_on"] or ""),
    ]
    if identity["documentType"] == "drivers_licence":
        rows.append(("ENDORSEMENTS", "NONE"))
    _draw_rows(draw, rows, "inline", y + 60)
    _draw_footer(draw, ["PAGE 2 OF 2"])
    return page


# --------------------------------------------------------------------------- #
# Quality variants
# --------------------------------------------------------------------------- #


def as_clean(page: Image.Image, rng: np.random.Generator) -> Image.Image:
    """A flat render: no sensor, no paper, no camera. The easiest possible input."""
    return page.convert("RGB")


def as_tilted(page: Image.Image, rng: np.random.Generator) -> Image.Image:
    angle = float(rng.uniform(5.0, 12.0)) * (1 if rng.random() > 0.5 else -1)
    rotated = page.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor="white")
    return rotated.convert("RGB")


def as_low_contrast(page: Image.Image, rng: np.random.Generator) -> Image.Image:
    """A faded photocopy: mid-grey ink on light-grey paper."""
    grey = np.asarray(page.convert("L"), dtype=np.float32) / 255.0
    ink = float(rng.uniform(0.78, 0.84))
    paper = float(rng.uniform(0.92, 0.95))
    faded = ink + (paper - ink) * grey
    faded = np.clip(faded * 255.0, 0, 255).astype(np.uint8)
    image = Image.fromarray(faded, mode="L").filter(ImageFilter.GaussianBlur(radius=0.4))
    return image.convert("RGB")


def _perspective_coeffs(source, target) -> tuple[float, ...]:
    matrix = []
    for (x, y), (u, v) in zip(target, source):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.array(matrix, dtype=np.float64)
    b = np.array(source, dtype=np.float64).reshape(8)
    return tuple(np.linalg.solve(a, b))


def as_phone_photo(page: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Handheld capture: perspective, blur, noise, uneven light, JPEG artefacts."""
    canvas_w, canvas_h = 1900, 2650
    desk = (62, 56, 48)

    margin = int(rng.integers(70, 150))
    quad = [
        (margin + int(rng.integers(-20, 20)), margin + int(rng.integers(-20, 20))),
        (margin + int(rng.integers(-20, 20)), canvas_h - margin + int(rng.integers(-25, 25))),
        (canvas_w - margin + int(rng.integers(-25, 25)), canvas_h - margin + int(rng.integers(-20, 20))),
        (canvas_w - margin + int(rng.integers(-20, 20)), margin + int(rng.integers(-20, 20))),
    ]
    source = [(0, 0), (0, PAGE_H), (PAGE_W, PAGE_H), (PAGE_W, 0)]

    warped = page.convert("RGB").transform(
        (canvas_w, canvas_h),
        Image.PERSPECTIVE,
        _perspective_coeffs(source, quad),
        Image.BICUBIC,
        fillcolor=desk,
    )

    warped = warped.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.7, 1.3))))

    pixels = np.asarray(warped, dtype=np.float32)

    # Uneven light: a corner-to-corner falloff plus a vignette.
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w]
    gradient = (
        0.72
        + 0.34 * (xx / canvas_w)
        + 0.12 * (yy / canvas_h)
    )
    centre_x, centre_y = canvas_w / 2, canvas_h / 2
    radius = np.sqrt(((xx - centre_x) / canvas_w) ** 2 + ((yy - centre_y) / canvas_h) ** 2)
    vignette = np.clip(1.15 - 1.6 * radius, 0.55, 1.0)
    pixels *= (gradient * vignette)[..., None]

    pixels += rng.normal(0.0, 7.0, pixels.shape)
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB")


TRANSFORMS = {
    "clean_scan": as_clean,
    "phone_photo": as_phone_photo,
    "tilted": as_tilted,
    "low_contrast": as_low_contrast,
}


# --------------------------------------------------------------------------- #
# Files and manifest
# --------------------------------------------------------------------------- #


def _save_image(image: Image.Image, path: Path, quality: str) -> None:
    if quality == "phone_photo":
        image.save(path, format="JPEG", quality=62, subsampling=2, optimize=True)
    else:
        image.save(path, format="PNG", optimize=True)


def _save_pdf(pages: list[Image.Image], path: Path) -> None:
    first, *rest = [page.convert("RGB") for page in pages]
    # Logical A4 width whatever the pixel size, so the service renders it back
    # at roughly the resolution it was drawn at.
    dpi = max(72, round(first.width / 8.27))
    first.save(
        path,
        format="PDF",
        save_all=True,
        append_images=rest,
        resolution=dpi,
        quality=95,
    )


def generate(
    seed: int,
    out_dir: Path,
    sandbox_numbers: dict | None,
    variant: str = "default",
) -> dict:
    global STYLE
    STYLE = STYLES[variant]

    identities = build_identities(seed)
    apply_sandbox_numbers(identities, sandbox_numbers)
    certificates = build_certificates(seed) if variant == "heldout" else []

    docs_dir = out_dir / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)

    documents: list[dict] = []

    for identity in identities:
        page_one = (
            render_nin_page(identity)
            if identity["documentType"] == "nin_slip"
            else render_dl_page(identity)
        )

        for quality in QUALITIES:
            transform = TRANSFORMS[quality]
            page_variant = transform(page_one, _rng_for(seed, f"{identity['identityId']}:{quality}"))

            suffix = "jpg" if quality == "phone_photo" else "png"
            mime = "image/jpeg" if quality == "phone_photo" else "image/png"
            image_name = f"{identity['identityId']}_{quality}.{suffix}"
            _save_image(page_variant, docs_dir / image_name, quality)
            documents.append(
                _document(
                    identity, quality, "image", mime, image_name, pages=1, seed=seed
                )
            )

            pdf_name = f"{identity['identityId']}_{quality}.pdf"
            _save_pdf([page_variant], docs_dir / pdf_name)
            documents.append(
                _document(
                    identity, quality, "pdf", "application/pdf", pdf_name, pages=1, seed=seed
                )
            )

        two_page_name = f"{identity['identityId']}_two_page.pdf"
        # Page 1 of the two-page variant leaves the address and issue date off, so
        # they can only be scored if page 2 is actually read.
        front = (
            render_nin_page(identity, include_particulars=False)
            if identity["documentType"] == "nin_slip"
            else render_dl_page(identity, include_particulars=False)
        )
        second_page = render_continuation_page(identity)
        _save_pdf([front, second_page], docs_dir / two_page_name)
        documents.append(
            _document(identity, "clean_scan", "pdf", "application/pdf", two_page_name, pages=2, seed=seed)
        )

    for certificate in certificates:
        page = (
            render_cac_page(certificate)
            if certificate["documentType"] == "cac_certificate"
            else render_tin_page(certificate)
        )

        for quality in QUALITIES:
            variant_page = TRANSFORMS[quality](
                page, _rng_for(seed, f"{certificate['identityId']}:{quality}")
            )
            suffix = "jpg" if quality == "phone_photo" else "png"
            mime = "image/jpeg" if quality == "phone_photo" else "image/png"
            image_name = f"{certificate['identityId']}_{quality}.{suffix}"
            _save_image(variant_page, docs_dir / image_name, quality)
            documents.append(
                _document(certificate, quality, "image", mime, image_name, pages=1, seed=seed)
            )

            pdf_name = f"{certificate['identityId']}_{quality}.pdf"
            _save_pdf([variant_page], docs_dir / pdf_name)
            documents.append(
                _document(
                    certificate, quality, "pdf", "application/pdf", pdf_name, pages=1, seed=seed
                )
            )

    manifest = {
        "seed": seed,
        "variant": variant,
        "generatedAt": datetime.now(UTC).isoformat(timespec="seconds"),
        "generator": "doc-extractor/eval/generate_documents.py",
        "sandboxNumbersApplied": bool(sandbox_numbers),
        "qualities": list(QUALITIES),
        "identities": [
            {
                "identityId": entry["identityId"],
                "documentType": entry["documentType"],
                "layout": entry["layout"],
                "ninFormat": entry.get("ninFormat"),
            }
            for entry in identities + certificates
        ],
        "documents": documents,
    }

    for document in documents:
        document["bytes"] = (docs_dir / document["file"]).stat().st_size

    (out_dir / "ground_truth.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _document(
    identity: dict,
    quality: str,
    form: str,
    mime_type: str,
    filename: str,
    pages: int,
    seed: int,
) -> dict:
    return {
        "documentId": f"{identity['identityId']}-{quality}-{form}-{'p2' if pages == 2 else 'p1'}",
        "identityId": identity["identityId"],
        "documentType": identity["documentType"],
        "layout": identity["layout"],
        "quality": quality,
        "form": form,
        "mimeType": mime_type,
        "pages": pages,
        "file": filename,
        "bytes": 0,  # filled in once the file exists
        "expected": dict(identity["truth"]),
        "display": dict(identity["display"]),
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--out", default=str(Path(__file__).parent / "build"))
    parser.add_argument(
        "--variant",
        choices=sorted(STYLES),
        default="default",
        help="heldout changes font, size, margins, spacing and inline punctuation, and adds CAC/TIN certificates",
    )
    parser.add_argument(
        "--sandbox-numbers",
        default=None,
        help="JSON file of provider sandbox numbers to print instead of the generated fakes",
    )
    args = parser.parse_args()

    sandbox = None
    if args.sandbox_numbers:
        sandbox = json.loads(Path(args.sandbox_numbers).read_text())

    manifest = generate(args.seed, Path(args.out), sandbox, args.variant)
    print(
        f"wrote {len(manifest['documents'])} documents ({args.variant}) to {args.out}"
    )


if __name__ == "__main__":
    main()
