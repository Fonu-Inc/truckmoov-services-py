#!/usr/bin/env python3
"""Measures doc-extractor against the synthetic documents from generate_documents.py.

    python eval/harness.py measure --dev-secret ... --url http://127.0.0.1:3806/extract
    python eval/harness.py compare

`measure` posts every generated document sequentially over one keep-alive
connection and writes the raw responses to eval/build/raw/sequential.jsonl.
`concurrency` posts a subset at one parallel level and appends to
concurrency.jsonl; run it once per level, with a fresh service process each
time. `reconnect` serves one request, drops the connection, then serves two
fresh connections, which is the case that used to stay broken. `compare`
scores a before and an after raw directory and writes results-after.md, so the
before snapshot is never overwritten.

The harness only ever sends the fake documents in eval/build: no real document,
applicant record or provider endpoint is involved.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import hmac
import http.client
import json
import math
import os
import statistics
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

FIELDS = (
    "organization_name",
    "rc_number",
    "tax_identification_number",
    "identification_number",
    "address",
    "issued_on",
)

FIELD_LABELS = {
    "organization_name": "organization_name",
    "rc_number": "rc_number",
    "tax_identification_number": "tax_identification_number",
    "identification_number": "identification_number",
    "address": "address",
    "issued_on": "issued_on",
}

DOCUMENT_TYPE_LABELS = {
    "nin_slip": "NIN slip",
    "drivers_licence": "driver's licence",
}

QUALITY_ORDER = ("clean_scan", "phone_photo", "tilted", "low_contrast")
QUALITY_LABELS = {
    "clean_scan": "clean scan",
    "phone_photo": "phone photo",
    "tilted": "tilted 5-12 deg",
    "low_contrast": "low contrast",
}

DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%Y-%m-%d")


# --------------------------------------------------------------------------- #
# Posting
# --------------------------------------------------------------------------- #


def dev_token(secret: str, caller: str = "auth", audience: str = "doc-extractor") -> str:
    """The local-only token the service accepts outside a cluster."""
    payload = {
        "iss": "truckmoov-dev",
        "sub": f"system:serviceaccount:dev:{caller}",
        "aud": [audience],
        "exp": int(time.time()) + 3600,
    }
    encoded = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode()
    ).rstrip(b"=").decode()
    signature = hmac.new(secret.encode(), encoded.encode(), hashlib.sha256).digest()
    return f"{encoded}.{base64.urlsafe_b64encode(signature).rstrip(b'=').decode()}"


class Client:
    """One keep-alive connection carrying the caller's service token."""

    def __init__(
        self,
        url: str,
        token: str | None = None,
        dev_secret: str | None = None,
        timeout: int = 300,
    ):
        parsed = urllib.parse.urlparse(url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 80
        self.path = parsed.path or "/extract"
        self.token = token or (dev_token(dev_secret) if dev_secret else None)
        self.timeout = timeout
        self._local = threading.local()

    def _connection(self) -> http.client.HTTPConnection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            self._local.connection = connection
        return connection

    def post(self, payload: dict) -> tuple[int, bytes, float]:
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["X-Service-Token"] = self.token

        started = time.monotonic()
        connection = self._connection()
        try:
            connection.request("POST", self.path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read()
        except (http.client.HTTPException, OSError):
            # A dropped keep-alive is not a measurement; reconnect once.
            self._local.connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            connection = self._local.connection
            connection.request("POST", self.path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read()
        return response.status, raw, time.monotonic() - started

    def close(self) -> None:
        connection = getattr(self._local, "connection", None)
        if connection is not None:
            connection.close()
            self._local.connection = None


def measure_one(client: Client, document: dict, build: Path, phase: str, level: int) -> dict:
    payload = {
        "documentId": document["documentId"],
        "documentType": document["documentType"],
        "mimeType": document["mimeType"],
        "contentBase64": base64.b64encode((build / "documents" / document["file"]).read_bytes()).decode(),
    }

    record = {
        "phase": phase,
        "level": level,
        "documentId": document["documentId"],
        "documentType": document["documentType"],
        "quality": document["quality"],
        "form": document["form"],
        "pages": document["pages"],
        "startedAt": datetime.now(UTC).isoformat(timespec="milliseconds"),
    }

    try:
        status, raw, elapsed = client.post(payload)
    except Exception as error:  # noqa: BLE001 - every failure is a measurement
        record.update({"ok": False, "seconds": None, "error": repr(error)[:400]})
        return record

    if status >= 400:
        record.update(
            {
                "ok": False,
                "seconds": round(elapsed, 4),
                "httpStatus": status,
                "error": raw.decode(errors="replace")[:400],
            }
        )
        return record

    record.update({"ok": True, "seconds": round(elapsed, 4), "httpStatus": status,
                   "response": json.loads(raw)})
    return record


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _canonical(value: str) -> str:
    """Case, spacing and punctuation are not what this measures."""
    keep = [character for character in value.upper() if character.isalnum() or character == "-"]
    return "".join(keep).replace("-", "")


def _as_date(value: str):
    text = value.strip().replace(" ", "/")
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def equivalent(field: str, expected: str, extracted: str) -> bool:
    if field == "issued_on":
        left, right = _as_date(expected), _as_date(extracted)
        if left and right:
            return left == right
    return _canonical(expected) == _canonical(extracted)


def classify(field: str, expected: str | None, extracted: str | None) -> str:
    if extracted is None:
        return "empty"
    if expected is None:
        return "wrong"  # a value for a field the document does not carry
    return "right" if equivalent(field, expected, extracted) else "wrong"


def score_document(record: dict, expected: dict) -> list[dict]:
    """One row per field: what was expected, what came back, how to count it."""
    response = record.get("response") or {}
    by_field = {entry.get("field"): entry for entry in response.get("fields", [])}

    rows = []
    for field in FIELDS:
        entry = by_field.get(field) or {}
        extracted = entry.get("value")
        confidence = entry.get("confidence")
        rows.append(
            {
                "documentId": record["documentId"],
                "documentType": record["documentType"],
                "quality": record["quality"],
                "form": record["form"],
                "pages": record["pages"],
                "field": field,
                "expected": expected.get(field),
                "extracted": extracted,
                "confidence": confidence,
                "status": classify(field, expected.get(field), extracted),
                "confidenceZero": confidence == 0.0,
                "applicable": expected.get(field) is not None,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Aggregation helpers
# --------------------------------------------------------------------------- #


def _cell(rows: list[dict]) -> dict:
    applicable = [row for row in rows if row["applicable"]]
    return {
        "documents": len({row["documentId"] for row in rows}),
        "expected_present": len(applicable),
        "right": sum(row["status"] == "right" for row in applicable),
        "wrong": sum(row["status"] == "wrong" for row in applicable),
        "empty": sum(row["status"] == "empty" for row in applicable),
        # Only fields the document carries: zero confidence on an absent field is
        # the right answer, not a disagreement worth counting.
        "confidence_zero": sum(row["confidenceZero"] for row in applicable),
        "right_but_zero": sum(row["status"] == "right" and row["confidenceZero"] for row in applicable),
        "spurious": sum(row["status"] == "wrong" and not row["applicable"] for row in rows),
    }


def _percent(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:.0f}%" if whole else "-"


def _seconds(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median": None, "p95": None, "min": None, "max": None}
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "n": len(ordered),
        "median": round(statistics.median(ordered), 2),
        "p95": round(ordered[index], 2),
        "min": round(ordered[0], 2),
        "max": round(ordered[-1], 2),
    }


def _markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def load(
    build: Path, raw_name: str = "raw"
) -> tuple[dict, dict[str, dict], list[dict], list[dict]]:
    manifest = json.loads((build / "ground_truth.json").read_text())
    documents = {document["documentId"]: document for document in manifest["documents"]}

    raw_dir = build / raw_name
    sequential = _read_jsonl(raw_dir / "sequential.jsonl")
    concurrency = _read_jsonl(raw_dir / "concurrency.jsonl")
    return manifest, documents, sequential, concurrency


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _scored(
    build: Path, raw_name: str, documents: dict[str, dict]
) -> tuple[list[dict], list[dict], list[dict]]:
    _manifest, _documents, sequential, concurrency = load(build, raw_name)
    rows: list[dict] = []
    for record in sequential:
        if not record.get("ok"):
            continue
        expected = documents[record["documentId"]]["expected"]
        for row in score_document(record, expected):
            row["identityId"] = documents[record["documentId"]]["identityId"]
            rows.append(row)
    return sequential, concurrency, rows


def _timings(sequential: list[dict]) -> list[dict]:
    return [
        {
            "documentId": record["documentId"],
            "documentType": record["documentType"],
            "quality": record["quality"],
            "form": record["form"],
            "pages": record["pages"],
            "seconds": record["seconds"],
        }
        for record in sequential
        if record.get("ok") and record.get("seconds") is not None
    ]


def _concurrency_by_level(records: list[dict], baseline: list[dict]) -> dict[int, dict]:
    base = {record["documentId"]: record for record in baseline if record.get("ok")}
    by_level: dict[int, list[dict]] = {}
    for record in records:
        by_level.setdefault(record["level"], []).append(record)

    result: dict[int, dict] = {}
    for level, level_records in by_level.items():
        ok = [record for record in level_records if record.get("ok")]
        changed = 0
        for record in ok:
            before = base.get(record["documentId"])
            if before is not None and _field_map(before.get("response") or {}) != _field_map(
                record.get("response") or {}
            ):
                changed += 1
        result[level] = {
            "documents": len(level_records),
            "failed": len(level_records) - len(ok),
            "changed": changed,
            "seconds": _seconds([record["seconds"] for record in ok if record.get("seconds") is not None]),
            "wall": max((record.get("wallSeconds") or 0) for record in level_records),
        }
    return result


def build_comparison(
    build: Path, before_raw: str = "raw-before", after_raw: str = "raw"
) -> tuple[str, list[list[str]]]:
    manifest, documents, _before_sequential, _before_concurrency = load(build, before_raw)
    before_sequential, before_concurrency, before_rows = _scored(build, before_raw, documents)
    after_sequential, after_concurrency, after_rows = _scored(build, after_raw, documents)
    before_times = _timings(before_sequential)
    after_times = _timings(after_sequential)

    before_cells = _concurrency_by_level(before_concurrency, before_sequential)
    after_cells = _concurrency_by_level(after_concurrency, after_sequential)

    lines: list[str] = []
    add = lines.append
    csv_rows: list[list[str]] = []

    def add_csv(section: str, *values) -> None:
        csv_rows.append([section] + ["" if value is None else str(value) for value in values])

    engine = next(
        (record["response"].get("engine") for record in after_sequential if record.get("ok")), "unknown"
    )
    engine_version = next(
        (record["response"].get("engineVersion") for record in after_sequential if record.get("ok")),
        "unknown",
    )

    add("# doc-extractor: before and after")
    add("")
    add(f"Written {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}. Before is the run recorded in")
    add(f"`results.md`; after is a re-run of the same {len(documents)} synthetic documents against the changed")
    add(f"service, engine `{engine}` version `{engine_version}`, with projected service-account authentication")
    add("enabled (the harness signs local-only development tokens with `SERVICE_AUTH_DEV_SECRET`).")
    add("")
    add(f"- Generated set: seed `{manifest['seed']}`, {len(documents)} documents, {len(manifest['identities'])}")
    add("  identities (10 NIN slips, 10 driver's licences), all invented by `eval/generate_documents.py`.")
    add("- Each identity: four qualities (clean scan, phone photo, tilted, low contrast) as an image and a PDF,")
    add("  plus one two-page PDF whose address and issue date are printed only on page 2.")
    add("- Before: sequential 180/180 answered; parallel 1/3/5/10 failed 0/7/9/11 of 16; 27 requests failed in all.")
    add("- After: every level was run on a fresh service process, then the first client disconnected and two new")
    add("  connections were opened.")
    add("")

    before_all = _cell(before_rows)
    after_all = _cell(after_rows)
    add("## Headline")
    add("")
    add("| measure | before | after |")
    add("|---|---|---|")
    add(f"| sequential requests answered | {sum(1 for r in before_sequential if r.get('ok'))}/{len(before_sequential)} "
        f"| {sum(1 for r in after_sequential if r.get('ok'))}/{len(after_sequential)} |")
    add(f"| carried field-reads right | {before_all['right']}/{before_all['expected_present']} "
        f"({_percent(before_all['right'], before_all['expected_present'])}) "
        f"| {after_all['right']}/{after_all['expected_present']} "
        f"({_percent(after_all['right'], after_all['expected_present'])}) |")
    add(f"| wrong values | {before_all['wrong']} | {after_all['wrong']} |")
    add(f"| empty values on carried fields | {before_all['empty']} | {after_all['empty']} |")
    add(f"| right but confidence 0 | {before_all['right_but_zero']} | {after_all['right_but_zero']} |")
    add(f"| spurious values on absent fields | {before_all['spurious']} | {after_all['spurious']} |")
    add("")
    add_csv("headline", "before", before_all["right"], before_all["expected_present"], before_all["wrong"],
            before_all["empty"], before_all["right_but_zero"], before_all["spurious"])
    add_csv("headline", "after", after_all["right"], after_all["expected_present"], after_all["wrong"],
            after_all["empty"], after_all["right_but_zero"], after_all["spurious"])

    add("## Per field, all types and qualities")
    add("")
    add("| field | present | before right | before wrong | before empty | before right but 0 | after right | after wrong | after empty | after right but 0 |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for field_name in FIELDS:
        before_cell = _cell([row for row in before_rows if row["field"] == field_name])
        after_cell = _cell([row for row in after_rows if row["field"] == field_name])
        add(
            f"| {FIELD_LABELS[field_name]} | {before_cell['expected_present']} | "
            f"{before_cell['right']} | {before_cell['wrong']} | {before_cell['empty']} | "
            f"{before_cell['right_but_zero']} | {after_cell['right']} | {after_cell['wrong']} | "
            f"{after_cell['empty']} | {after_cell['right_but_zero']} |"
        )
        add_csv("field", field_name, before_cell["expected_present"], before_cell["right"],
                before_cell["wrong"], before_cell["empty"], before_cell["right_but_zero"],
                after_cell["right"], after_cell["wrong"], after_cell["empty"], after_cell["right_but_zero"])
    add("")

    add("## Per quality, all carried fields")
    add("")
    add("| quality | present | before right | before wrong | before empty | before right but 0 | after right | after wrong | after empty | after right but 0 |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for quality in QUALITY_ORDER:
        before_cell = _cell([row for row in before_rows if row["quality"] == quality and row["applicable"]])
        after_cell = _cell([row for row in after_rows if row["quality"] == quality and row["applicable"]])
        add(
            f"| {QUALITY_LABELS[quality]} | {after_cell['expected_present']} | "
            f"{before_cell['right']} | {before_cell['wrong']} | {before_cell['empty']} | "
            f"{before_cell['right_but_zero']} | {after_cell['right']} | {after_cell['wrong']} | "
            f"{after_cell['empty']} | {after_cell['right_but_zero']} |"
        )
        add_csv("quality", quality, before_cell["expected_present"], before_cell["right"],
                before_cell["wrong"], before_cell["empty"], before_cell["right_but_zero"],
                after_cell["right"], after_cell["wrong"], after_cell["empty"], after_cell["right_but_zero"])
    add("")

    add("## Licence numbers by quality")
    add("")
    add("The licence number is `identification_number` on a driver's licence. The target was at least 90% found")
    add("on clean and phone-photo licences.")
    add("")
    add("| quality | present | before right | before right % | after right | after right % |")
    add("|---|---|---|---|---|---|")
    for quality in QUALITY_ORDER:
        before_cell = _cell(
            [row for row in before_rows if row["documentType"] == "drivers_licence"
             and row["field"] == "identification_number" and row["quality"] == quality]
        )
        after_cell = _cell(
            [row for row in after_rows if row["documentType"] == "drivers_licence"
             and row["field"] == "identification_number" and row["quality"] == quality]
        )
        add(
            f"| {QUALITY_LABELS[quality]} | {before_cell['expected_present']} | {before_cell['right']} | "
            f"{_percent(before_cell['right'], before_cell['expected_present'])} | {after_cell['right']} | "
            f"{_percent(after_cell['right'], after_cell['expected_present'])} |"
        )
        add_csv("licence_quality", quality, before_cell["expected_present"], before_cell["right"],
                _percent(before_cell["right"], before_cell["expected_present"]), after_cell["right"],
                _percent(after_cell["right"], after_cell["expected_present"]))
    add("")

    add("## Time per document")
    add("")
    add("| document type | quality | before n | before median s | before p95 s | after n | after median s | after p95 s |")
    add("|---|---|---|---|---|---|---|---|")
    for document_type in ("nin_slip", "drivers_licence"):
        for quality in QUALITY_ORDER:
            before_stats = _seconds(
                [entry["seconds"] for entry in before_times
                 if entry["documentType"] == document_type and entry["quality"] == quality]
            )
            after_stats = _seconds(
                [entry["seconds"] for entry in after_times
                 if entry["documentType"] == document_type and entry["quality"] == quality]
            )
            add(
                f"| {DOCUMENT_TYPE_LABELS[document_type]} | {QUALITY_LABELS[quality]} | {before_stats['n']} | "
                f"{before_stats['median'] if before_stats['median'] is not None else '-'} | "
                f"{before_stats['p95'] if before_stats['p95'] is not None else '-'} | {after_stats['n']} | "
                f"{after_stats['median'] if after_stats['median'] is not None else '-'} | "
                f"{after_stats['p95'] if after_stats['p95'] is not None else '-'} |"
            )
            add_csv("timing", document_type, quality, before_stats["median"], before_stats["p95"],
                    after_stats["median"], after_stats["p95"])
    add("")
    before_overall = _seconds([entry["seconds"] for entry in before_times])
    after_overall = _seconds([entry["seconds"] for entry in after_times])
    add(
        f"Across all one-page documents: before median {before_overall['median']}s, p95 {before_overall['p95']}s; "
        f"after median {after_overall['median']}s, p95 {after_overall['p95']}s."
    )
    add("")

    add("## Concurrency")
    add("")
    add("A fixed subset of 16 documents was posted with 1, 3, 5 and 10 requests in flight, each level on a fresh")
    add("service process. Differences are field value and confidence compared with that run's sequential baseline.")
    add("")
    add("| in flight | before docs | before failed | before p95 s | after docs | after failed | after median s | after p95 s | after differences |")
    add("|---|---|---|---|---|---|---|---|---|")
    for level in sorted(set(before_cells) | set(after_cells)):
        before_cell = before_cells.get(level, {})
        after_cell = after_cells.get(level, {})
        before_stats = before_cell.get("seconds", _seconds([]))
        after_stats = after_cell.get("seconds", _seconds([]))
        add(
            f"| {level} | {before_cell.get('documents', 0)} | {before_cell.get('failed', 0)} | "
            f"{before_stats['p95'] if before_stats['p95'] is not None else '-'} | "
            f"{after_cell.get('documents', 0)} | {after_cell.get('failed', 0)} | "
            f"{after_stats['median'] if after_stats['median'] is not None else '-'} | "
            f"{after_stats['p95'] if after_stats['p95'] is not None else '-'} | "
            f"{after_cell.get('changed', 0)} |"
        )
        add_csv("concurrency", level, before_cell.get("documents"), before_cell.get("failed"),
                before_stats["p95"], after_cell.get("documents"), after_cell.get("failed"),
                after_stats["median"], after_stats["p95"], after_cell.get("changed"))
    add("")

    at_five = after_cells.get(5, {})
    five_stats = at_five.get("seconds", _seconds([]))
    add(f"p95 latency with 5 requests in flight after the change: {five_stats['p95']}s.")
    add("")

    add("## Second client after the first disconnected")
    add("")
    reconnect = _read_jsonl(build / after_raw / "reconnect.jsonl")
    if reconnect:
        failed = sum(1 for record in reconnect if not record.get("ok"))
        add("Before, the process that had just served the sequential run answered 4 of 4 requests on two new")
        add("connections with `503 Extraction failed`. After, the first client disconnected and two new connections")
        add(f"opened: {len(reconnect) - failed} of {len(reconnect)} answered, {failed} failed.")
    else:
        add("No reconnect records were written.")
    add("")

    add("## What remains")
    add("")
    remaining = [row for row in after_rows if row["applicable"] and row["status"] != "right"]
    if remaining:
        add(f"{len(remaining)} carried field-reads are still empty or wrong.")
        by_pair: dict[tuple, int] = {}
        for row in remaining:
            by_pair[(row["documentType"], row["field"], row["status"])] = by_pair.get(
                (row["documentType"], row["field"], row["status"]), 0
            ) + 1
        for (document_type, field_name, status), count in sorted(by_pair.items(), key=lambda item: -item[1]):
            add(f"- {DOCUMENT_TYPE_LABELS[document_type]} {field_name} {status}: {count}")
    else:
        add("No carried field-read is empty or wrong: every field the documents carry was returned correctly.")
    add("")

    add("## Limits")
    add("")
    for line in LIMITS:
        add(line)
    add("")

    return "\n".join(lines), csv_rows


def build_report(build: Path, out_dir: Path) -> tuple[str, list[list[str]]]:
    manifest, documents, sequential, concurrency = load(build)
    identities = {entry["identityId"]: entry for entry in manifest["identities"]}

    failures = [record for record in sequential if not record.get("ok")]
    scored: list[dict] = []
    for record in sequential:
        if not record.get("ok"):
            continue
        expected = documents[record["documentId"]]["expected"]
        for row in score_document(record, expected):
            row["identityId"] = documents[record["documentId"]]["identityId"]
            scored.append(row)

    timings = [
        {
            "documentId": record["documentId"],
            "documentType": record["documentType"],
            "quality": record["quality"],
            "form": record["form"],
            "pages": record["pages"],
            "seconds": record["seconds"],
        }
        for record in sequential
        if record.get("ok")
    ]

    csv_rows: list[list[str]] = []

    def add_csv(
        section: str,
        document_type: str = "",
        quality: str = "",
        field: str = "",
        documents="",
        expected_present="",
        right="",
        wrong="",
        empty="",
        right_pct="",
        confidence_zero="",
        right_but_zero="",
        extra_one="",
        extra_two="",
        extra_three="",
        extra_four="",
    ) -> None:
        csv_rows.append(
            [
                "" if value is None else str(value)
                for value in (
                    section, document_type, quality, field, documents, expected_present, right, wrong, empty,
                    right_pct, confidence_zero, right_but_zero, extra_one, extra_two, extra_three, extra_four,
                )
            ]
        )

    lines: list[str] = []
    add = lines.append

    engine = next((record["response"].get("engine") for record in sequential if record.get("ok")), "unknown")
    engine_version = next(
        (record["response"].get("engineVersion") for record in sequential if record.get("ok")), "unknown"
    )

    total_applicable = _cell(scored)["expected_present"]

    add("# doc-extractor: measurement on 180 synthetic documents")
    add("")
    add(f"Measured {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} against a local instance of the service, "
        f"engine `{engine}` version `{engine_version}`, with projected service-account authentication "
        f"(the harness signs local-only development tokens).")
    add("")
    add(f"- Generated set: seed `{manifest['seed']}`, {len(documents)} documents, "
        f"{len(manifest['identities'])} identities ({sum(1 for i in manifest['identities'] if i['documentType'] == 'nin_slip')} NIN slips, "
        f"{sum(1 for i in manifest['identities'] if i['documentType'] == 'drivers_licence')} driver's licences).")
    add("- Each identity: 4 qualities x (image + PDF) + 1 two-page PDF whose address and issue date are printed")
    add("  only on page 2.")
    add("- All numbers, names and dates are invented by `eval/generate_documents.py`; no real document was used.")
    add(f"- Sandbox numbers applied: {'yes' if manifest.get('sandboxNumbersApplied') else 'no'}.")
    add(f"- Requests that failed outright: {len(failures)} of {len(sequential)}.")
    add("")
    add("## How a result is counted")
    add("")
    add("Per document and field, the answer is scored against the value printed on the page:")
    add("")
    add("- **right** - a value came back and it matches the printed value. Case, spacing and punctuation are")
    add("  ignored; dates match when they are the same calendar day in any accepted format.")
    add("- **wrong** - a value came back that does not match, including a value for a field the document does")
    add("  not carry at all (a spurious read).")
    add("- **empty** - nothing came back for a field the document does carry.")
    add("- **conf 0** - the two passes disagreed, so the response scores the field zero. Counted separately, and")
    add("  also broken out as *right but 0*, which is a correct read the service cannot use.")
    add("")
    add("Fields the document does not carry (organization, RC and TIN on both synthetic types) are excluded from")
    add("the right/wrong/empty denominators; a value there is counted under *spurious*.")
    add("")

    add("## What the service accepts")
    add("")
    add("Read from `server.py`, `ocr.py` and `config.py`, and confirmed with requests against this instance:")
    add("")
    add("- `POST /extract`, JSON `documentId`, `documentType`, `mimeType`, `contentBase64`; all four required, a")
    add("  missing key is a 400.")
    add("- `mimeType` must be `image/png`, `image/jpeg` or `application/pdf`. Anything else is a 400")
    add("  `Cannot read a ... document`, not a 415.")
    add("- `documentType` is a free string: not validated, echoed back, and **never used to choose rules**. The same")
    add("  two-page PDF sent as `nin_slip` and as `cac_certificate` returned identical fields - `address` 0.9,")
    add("  `issued_on` 0.9, the other four null. Every document below is therefore read with one licence/NIN label")
    add("  set, which is why the licence's `LICENCE NO` is never found (cause 1).")
    add("- Limits: 10 MiB decoded, 5 pages, 50 MP per page; PDFs are rendered at 2.8x (A4 becomes about 2360 px")
    add("  wide) and the whole page goes to the engine.")
    add("- Response: always the same six fields, null when absent, confidence capped by the first pass's mean")
    add("  confidence.")
    add("- Auth: a projected service-account token in `X-Service-Token`, audience `doc-extractor`, caller `auth`.")
    add("  Outside a cluster the harness signs a development token with `SERVICE_AUTH_DEV_SECRET`; tokens without")
    add("  a valid signature, audience or caller are refused.")
    add("- Pages: a PDF is read page by page. Across the 20 two-page documents `issued_on`, printed only on page 2,")
    add("  came back right at 0.9 in 20 of 20, so page 2 is read; the address, also only on page 2, did in 16 of 20")
    add("  (cause 5).")
    add("")

    # ---- Table 1: per document type and field
    add("## Accuracy by document type and field")
    add("")
    headers = ["document type", "field", "docs", "present", "right", "wrong", "empty", "right %", "conf 0", "right but 0", "spurious"]
    table = []
    for document_type in ("nin_slip", "drivers_licence"):
        for field in FIELDS:
            rows = [row for row in scored if row["documentType"] == document_type and row["field"] == field]
            cell = _cell(rows)
            table.append(
                [
                    DOCUMENT_TYPE_LABELS[document_type],
                    field,
                    str(cell["documents"]),
                    str(cell["expected_present"]),
                    str(cell["right"]),
                    str(cell["wrong"]),
                    str(cell["empty"]),
                    _percent(cell["right"], cell["expected_present"]),
                    str(cell["confidence_zero"]),
                    str(cell["right_but_zero"]),
                    str(cell["spurious"]),
                ]
            )
            add_csv("field_accuracy", document_type, "all", field, cell["documents"], cell["expected_present"],
                    cell["right"], cell["wrong"], cell["empty"], _percent(cell["right"], cell["expected_present"]),
                    cell["confidence_zero"], cell["right_but_zero"], cell["spurious"])  # extra_one: spurious
    lines.extend(_markdown_table(headers, table))
    add("")

    # ---- Table 2: per quality and field
    add("## Accuracy by quality and field (both types, fields the document carries)")
    add("")
    headers = ["quality", "field", "present", "right", "wrong", "empty", "right %", "conf 0", "right but 0"]
    table = []
    for quality in QUALITY_ORDER:
        for field in FIELDS:
            rows = [
                row
                for row in scored
                if row["quality"] == quality and row["field"] == field and row["applicable"]
            ]
            if not rows:
                continue
            cell = _cell(rows)
            table.append(
                [
                    QUALITY_LABELS[quality],
                    field,
                    str(cell["expected_present"]),
                    str(cell["right"]),
                    str(cell["wrong"]),
                    str(cell["empty"]),
                    _percent(cell["right"], cell["expected_present"]),
                    str(cell["confidence_zero"]),
                    str(cell["right_but_zero"]),
                ]
            )
            add_csv("field_accuracy", "both", quality, field, cell["documents"], cell["expected_present"],
                    cell["right"], cell["wrong"], cell["empty"], _percent(cell["right"], cell["expected_present"]),
                    cell["confidence_zero"], cell["right_but_zero"], cell["spurious"])  # extra_one: spurious
    lines.extend(_markdown_table(headers, table))
    add("")

    # ---- Table 3: per type and quality, all carried fields together
    add("## Accuracy by document type and quality")
    add("")
    headers = ["document type", "quality", "present", "right", "wrong", "empty", "right %", "conf 0", "median s"]
    table = []
    for document_type in ("nin_slip", "drivers_licence"):
        for quality in QUALITY_ORDER:
            rows = [
                row
                for row in scored
                if row["documentType"] == document_type and row["quality"] == quality and row["applicable"]
            ]
            cell = _cell(rows)
            times = [
                entry["seconds"]
                for entry in timings
                if entry["documentType"] == document_type and entry["quality"] == quality
            ]
            stats = _seconds(times)
            table.append(
                [
                    DOCUMENT_TYPE_LABELS[document_type],
                    QUALITY_LABELS[quality],
                    str(cell["expected_present"]),
                    str(cell["right"]),
                    str(cell["wrong"]),
                    str(cell["empty"]),
                    _percent(cell["right"], cell["expected_present"]),
                    str(cell["confidence_zero"]),
                    "-" if stats["median"] is None else f"{stats['median']:.2f}",
                ]
            )
            add_csv("quality_accuracy", document_type, quality, "all", cell["documents"], cell["expected_present"],
                    cell["right"], cell["wrong"], cell["empty"], _percent(cell["right"], cell["expected_present"]),
                    cell["confidence_zero"], cell["right_but_zero"], cell["spurious"], stats["median"],
                    stats["p95"])  # extra_one: spurious, extra_two/three: seconds
    lines.extend(_markdown_table(headers, table))
    add("")

    # ---- Timing
    add("## Time per document")
    add("")
    add("Wall-clock time at the caller, one document at a time, on an 8-core box with the OCR lock serialising")
    add("every read. A two-page PDF costs two page reads in each of the two passes.")
    add("")
    headers = ["document type", "quality", "form", "pages", "n", "median s", "p95 s", "min s", "max s"]
    table = []
    for document_type in ("nin_slip", "drivers_licence"):
        for quality in QUALITY_ORDER:
            for form in ("image", "pdf"):
                rows = [
                    entry
                    for entry in timings
                    if entry["documentType"] == document_type
                    and entry["quality"] == quality
                    and entry["form"] == form
                    and entry["pages"] == 1
                ]
                stats = _seconds([entry["seconds"] for entry in rows])
                if not stats["n"]:
                    continue
                table.append(
                    [
                        DOCUMENT_TYPE_LABELS[document_type],
                        QUALITY_LABELS[quality],
                        form,
                        "1",
                        str(stats["n"]),
                        f"{stats['median']:.2f}",
                        f"{stats['p95']:.2f}",
                        f"{stats['min']:.2f}",
                        f"{stats['max']:.2f}",
                    ]
                )
        rows = [
            entry
            for entry in timings
            if entry["documentType"] == document_type and entry["pages"] == 2
        ]
        stats = _seconds([entry["seconds"] for entry in rows])
        if stats["n"]:
            table.append(
                [
                    DOCUMENT_TYPE_LABELS[document_type],
                    QUALITY_LABELS["clean_scan"],
                    "pdf",
                    "2",
                    str(stats["n"]),
                    f"{stats['median']:.2f}",
                    f"{stats['p95']:.2f}",
                    f"{stats['min']:.2f}",
                    f"{stats['max']:.2f}",
                ]
            )
    lines.extend(_markdown_table(headers, table))
    add("")
    overall = _seconds([entry["seconds"] for entry in timings])
    add(f"Across all {overall['n']} documents: median {overall['median']:.2f}s, p95 {overall['p95']:.2f}s, "
        f"max {overall['max']:.2f}s.")
    add("")

    for entry in timings:
        add_csv("timing", entry["documentType"], entry["quality"], entry["form"], extra_one=entry["seconds"],
                extra_two=entry["pages"], extra_three=entry["documentId"])

    # ---- Concurrency
    add("## Concurrency")
    add("")
    add("A fixed subset of 16 documents (both types, every quality, one image and one PDF each) was posted with 1,")
    add("3, 5 and 10 connections in flight. Each connection is reused by its worker, so the service handles it on")
    add("one thread. The service was restarted before each level, because the predictor failure measured here is")
    add("sticky: an earlier level would otherwise poison the later ones rather than measure them.")
    add("")
    add("Every response was compared field by field (value and confidence) with the sequential run above.")
    add("")
    headers = ["in flight", "docs", "failed", "wall s", "median request s", "p95 request s", "docs/min", "differences vs sequential"]
    table = []
    baseline = {record["documentId"]: record for record in sequential if record.get("ok")}
    differences: list[str] = []

    by_level: dict[int, list[dict]] = {}
    for record in concurrency:
        by_level.setdefault(record["level"], []).append(record)

    for level in sorted(by_level):
        records = by_level[level]
        ok = [record for record in records if record.get("ok")]
        wall = max((record.get("wallSeconds") or 0) for record in records)
        stats = _seconds([record["seconds"] for record in ok if record.get("seconds") is not None])
        changed = 0
        for record in ok:
            before = baseline.get(record["documentId"])
            if before is None:
                continue
            left = _field_map(before["response"])
            right = _field_map(record["response"])
            if left != right:
                changed += 1
                differences.append(
                    f"level {level}: {record['documentId']} differs: "
                    + "; ".join(
                        f"{field}: {left.get(field)!r} vs {right.get(field)!r}"
                        for field in FIELDS
                        if left.get(field) != right.get(field)
                    )
                )
        failed = len(records) - len(ok)
        table.append(
            [
                str(level),
                str(len(records)),
                str(failed),
                f"{wall:.1f}",
                f"{stats['median']:.2f}" if stats["median"] else "-",
                f"{stats['p95']:.2f}" if stats["p95"] else "-",
                f"{60 * len(ok) / wall:.1f}" if wall else "-",
                str(changed) if not failed else f"{changed} (of {len(ok)} that answered)",
            ]
        )
        add_csv("concurrency", "both", "all", "all", documents=len(records), expected_present=len(records) - failed,
                extra_one=changed, extra_two=wall, extra_three=stats["median"],
                extra_four=f"{60 * len(ok) / wall:.1f}" if wall else "")

    lines.extend(_markdown_table(headers, table))
    add("")

    error_messages: dict[str, int] = {}
    for record in concurrency:
        if not record.get("ok"):
            message = f"HTTP {record.get('httpStatus')}: {record.get('error')}"
            error_messages[message] = error_messages.get(message, 0) + 1
    if error_messages:
        add("Failure responses seen under parallelism:")
        add("")
        for message, count in sorted(error_messages.items(), key=lambda item: -item[1]):
            add(f"- x{count} `{message}`")
        add("")

    if differences:
        add("Differences found:")
        add("")
        for difference in differences[:40]:
            add(f"- {difference}")
    else:
        add("No field changed value or confidence between the sequential run and any parallel level.")
    add("")

    if any(not record.get("ok") for record in concurrency):
        add("### Why the parallel levels fail")
        add("")
        add("The service caches one Paddle predictor (`ocr._reader`, `lru_cache(maxsize=1)`) and guards it with a")
        add("lock, but a lock does not pin it to a thread. `ThreadingHTTPServer` gives every connection its own")
        add("handler thread, and Paddle raises `RuntimeError: could not execute a primitive` when the cached")
        add("predictor is used from a thread other than the one that last used it. Measured directly, without the")
        add("HTTP layer, in one process:")
        add("")
        add("```")
        add("main thread   reader.ocr(image, cls=True)   -> 4 lines")
        add("main thread   reader.ocr(image, cls=True)   -> 4 lines")
        add("new thread 1  reader.ocr(image, cls=True)   -> RuntimeError: could not execute a primitive")
        add("new thread 2  reader.ocr(image, cls=True)   -> 4 lines   (thread 2 takes ownership)")
        add("main thread   reader.ocr(image, cls=True)   -> RuntimeError")
        add("```")
        add("")
        add("So the predictor has one owner thread at a time and every switch costs one failed call. With N workers")
        add("the owner ping-pongs between them, which is why the failure count rises with N - 7 of 16 at 3 in flight,")
        add("9 at 5, 11 at 10 - on the same 16 documents that all answered at 1 in flight. Nothing about the request")
        add("or the document decides it, only which thread the predictor last ran on.")
        add("")
        add("The worse case is a process whose owner thread has exited. Every handler thread on a")
        add("`ThreadingHTTPServer` dies with its connection, so the first client to disconnect leaves the predictor")
        add("owned by a dead thread and no later thread can take it. Against the process that had just served the")
        add("180-document sequential run, four requests on two new connections, each attempted twice, all returned")
        add("`503 {\"message\": \"Extraction failed\"}` in 0.07-0.46 s. A restart fixes it until the next client")
        add("disconnects. That is the single most important line in this report: not a slow path or a wrong field, but")
        add("a service that stops extracting for every client after its first.")
        add("")
        add("The sequential numbers above were measured over one keep-alive connection on a fresh process, which keeps")
        add("the whole run on one handler thread; that is the only reason 180 of 180 answered, and it is not how a")
        add("load balancer, a retry or a second pod's neighbour will call this service.")
        add("")
        add("Proposed fix: build the predictor per thread (`threading.local` around `_reader()`) or run every OCR")
        add("call on one dedicated worker thread that owns it and have request threads hand work to that worker. The")
        add("second is cheaper on memory and makes the existing `_LOCK` the only queue. Either way it needs a test")
        add("that calls `read_document` from two different threads and then again from the first, which would have")
        add("caught this before deploy.")
        add("")

    # ---- Misses
    add("## Misses")
    add("")
    add("Every case where a field the document carries came back empty or wrong, grouped. `expected` and")
    add("`extracted` are the fake values printed on the page and the fake value the service returned.")
    add("")

    misses = [row for row in scored if row["applicable"] and row["status"] != "right"]
    spurious = [row for row in scored if not row["applicable"] and row["status"] == "wrong"]
    for row in misses:
        row["identity"] = identities.get(row["identityId"], {})
        row["document"] = documents[row["documentId"]]
        row["cause"] = attribute(row)

    add(f"{len(misses)} misses on {total_applicable} carried field-reads; {len(spurious)} spurious reads on fields the")
    add("documents do not carry.")
    add("")

    groups: dict[tuple, list[dict]] = {}
    for row in misses:
        signature = (row["cause"], row["documentType"], row["field"], row["status"], row["quality"], row["identity"].get("layout"))
        groups.setdefault(signature, []).append(row)

    headers = ["cause", "type", "field", "result", "quality", "layout", "n", "expected", "extracted", "conf"]
    cause_numbers = {name: index + 1 for index, name in enumerate(CAUSE_ORDER)}
    table = []
    for signature, rows in sorted(
        groups.items(), key=lambda item: (cause_numbers.get(item[0][0], 99), -len(item[1]), str(item[0]))
    ):
        cause, document_type, field, status, quality, layout = signature
        example = rows[0]
        table.append(
            [
                f"{cause_numbers.get(cause, '-')}. {cause}",
                DOCUMENT_TYPE_LABELS[document_type],
                field,
                status,
                QUALITY_LABELS[quality],
                layout or "-",
                str(len(rows)),
                _short(example["expected"]),
                _short(example["extracted"]),
                "-" if example["confidence"] is None else f"{example['confidence']:.2f}",
            ]
        )
        add_csv("miss", document_type, quality, field, len(rows), extra_one=status, extra_two=cause,
                extra_three=_short(example["expected"]), extra_four=_short(example["extracted"]))
    lines.extend(_markdown_table(headers, table))
    add("")

    if spurious:
        add("### Spurious reads (field not on the document)")
        add("")
        headers = ["type", "field", "n", "returned", "conf", "example document"]
        table = []
        by_pair: dict[tuple, list[dict]] = {}
        for row in spurious:
            by_pair.setdefault((row["documentType"], row["field"]), []).append(row)
        for (document_type, field), rows in sorted(by_pair.items()):
            table.append(
                [
                    DOCUMENT_TYPE_LABELS[document_type],
                    field,
                    str(len(rows)),
                    _short(rows[0]["extracted"]),
                    "-" if rows[0]["confidence"] is None else f"{rows[0]['confidence']:.2f}",
                    rows[0]["documentId"],
                ]
            )
        lines.extend(_markdown_table(headers, table))
        add("")

    add("## Cause and proposed fix, per miss")
    add("")
    add("Each miss above is attributed to one rule and re-counted here, with the reading of the service that produced")
    add("it. `right but 0` is not a miss but is counted here too, because it is the reconciler discarding a good read.")
    add("")
    for paragraph in causes_for(misses, scored, total_applicable):
        add(paragraph)
        add("")

    add("## Limits")
    add("")
    for line in LIMITS:
        add(line)
    add("")

    # ---- Per-document table
    add("## Every document")
    add("")
    headers = ["document", "quality", "form", "pages", "s", "right", "wrong", "empty", "conf 0", "missed fields"]
    table = []
    for record in sequential:
        if not record.get("ok"):
            table.append([record["documentId"], record.get("quality", "-"), record.get("form", "-"),
                          str(record.get("pages", "-")), "-", "-", "-", "-", "-",
                          f"request failed: {record.get('error') or record.get('httpStatus')}"])
            continue
        expected = documents[record["documentId"]]["expected"]
        rows = score_document(record, expected)
        applicable = [row for row in rows if row["applicable"]]
        missed = [
            f"{row['field']} ({row['status']})"
            for row in applicable
            if row["status"] != "right"
        ]
        add_csv("document", record["documentType"], record["quality"], "", documents=1,
                expected_present=len(applicable), right=sum(row["status"] == "right" for row in applicable),
                wrong=sum(row["status"] == "wrong" for row in applicable),
                empty=sum(row["status"] == "empty" for row in applicable),
                confidence_zero=sum(row["confidenceZero"] for row in applicable),
                extra_one=record["seconds"], extra_two=record["pages"], extra_three=record["documentId"],
                extra_four=", ".join(missed))
        table.append(
            [
                record["documentId"],
                QUALITY_LABELS[record["quality"]],
                record["form"],
                str(record["pages"]),
                f"{record['seconds']:.2f}",
                str(sum(row["status"] == "right" for row in applicable)),
                str(sum(row["status"] == "wrong" for row in applicable)),
                str(sum(row["status"] == "empty" for row in applicable)),
                str(sum(row["confidenceZero"] for row in applicable)),
                ", ".join(missed) or "-",
            ]
        )
    lines.extend(_markdown_table(headers, table))
    add("")

    add("## Reproduction")
    add("")
    add("```")
    add("cd doc-extractor")
    add(".venv/bin/python eval/generate_documents.py    # rebuilds eval/build from the seed, ~2 min")
    add("")
    add("# a fresh process that has not served anyone yet - see Concurrency for why:")
    add("SERVICE_AUTH_DEV_SECRET=... HTTP_PORT=3806 METRICS_PORT=9801 .venv/bin/python server.py &")
    add(".venv/bin/python eval/harness.py measure       # 180 documents, one connection, ~10 min")
    add("")
    add("# kill the process, start a new one, then once per level:")
    add(".venv/bin/python eval/harness.py concurrency --level 10")
    add("")
    add(".venv/bin/python eval/harness.py report        # reads only eval/build/raw/, never the service")
    add("```")
    add("")
    add("A process that has already served one client returns 503 for every later connection (Concurrency), so")
    add("each run above needs its own process; reusing one measures the defect, not the documents. Ground truth")
    add("and every raw response are kept under `eval/build/` so the scores above can be re-derived without")
    add("touching the service again.")
    add("")

    csv_rows.insert(
        0,
        [
            "section", "document_type", "quality", "field", "documents", "expected_present", "right", "wrong",
            "empty", "right_pct", "confidence_zero", "right_but_zero", "spurious_or_extra", "extra_a", "extra_b",
            "extra_c",
        ],
    )
    return "\n".join(lines), csv_rows


def _field_map(response: dict) -> dict:
    return {
        entry.get("field"): (entry.get("value"), entry.get("confidence"))
        for entry in response.get("fields", [])
    }


def _short(value, limit: int = 42) -> str:
    if value is None:
        return "(none)"
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "..."


# --------------------------------------------------------------------------- #
# Cause attribution
# --------------------------------------------------------------------------- #


CAUSE_ORDER = [
    "licence label",
    "grouped NIN",
    "date fallback",
    "row adjacency",
    "line not detected",
    "engine misread",
    "label not matched",
]


def attribute(row: dict) -> str:
    """Which rule produced this miss, decided from what was printed on the page."""
    document = row["document"]
    display = document["display"]
    field = row["field"]
    extracted = row["extracted"]

    if row["status"] == "empty":
        if field == "identification_number":
            if document["documentType"] == "drivers_licence":
                return "licence label"
            if row["identity"].get("ninFormat") == "grouped":
                return "grouped NIN"
        # On a two-page document the address sits alone on page 2 under the
        # heading; when the engine's detector drops that single line, nothing is
        # left to read and the date line beneath it still comes back.
        if field == "address" and document.get("pages") == 2:
            return "line not detected"
        # A value line displaced by one row can also leave the search with
        # nothing to read: the next line announces another field and the
        # lookahead stops. Same cause as a wrong pairing, different symptom.
        if row["identity"].get("layout") == "columns":
            return "row adjacency"
        return "label not matched"

    if field == "issued_on" and extracted:
        born = display.get("dateOfBirth")
        if born and equivalent("issued_on", born, extracted):
            return "date fallback"

    printed = [value for value in list(display.values()) + list(document["expected"].values()) if value]
    if extracted and any(equivalent(field, value, extracted) for value in printed):
        return "row adjacency"

    return "engine misread"


def causes_for(misses: list[dict], scored: list[dict], total_applicable: int) -> list[str]:
    """Turns the measured misses into the rule that produced each one."""
    by_cause: dict[str, list[dict]] = {}
    for row in misses:
        by_cause.setdefault(row["cause"], []).append(row)

    def count(cause: str) -> int:
        return len(by_cause.get(cause, []))

    def by_layout(cause: str) -> str:
        counts: dict[str, int] = {}
        for row in by_cause.get(cause, []):
            layout = row["identity"].get("layout") or "unknown"
            counts[layout] = counts.get(layout, 0) + 1
        return ", ".join(f"{layout} x{n}" for layout, n in sorted(counts.items(), key=lambda item: -item[1]))

    def by_quality(cause: str) -> str:
        counts: dict[str, int] = {}
        for row in by_cause.get(cause, []):
            counts[row["quality"]] = counts.get(row["quality"], 0) + 1
        return ", ".join(
            f"{QUALITY_LABELS[quality]} x{n}"
            for quality, n in sorted(counts.items(), key=lambda item: -item[1])
        )

    paragraphs: list[str] = []

    if count("licence label"):
        paragraphs.append(
            f"**1. `identification_number` on a driver's licence - x{count('licence label')} "
            f"({by_quality('licence label')}).** The licence prints `LICENCE NO`. "
            "`_LABELS['identification_number']` holds `nin`, `national identification`, `identification number`; "
            "none of those is on the page, so `_near_label` returns None and `_FALLBACKS` has no entry for this "
            "field, so every licence comes back empty. It is not an OCR failure: pass 1 of "
            "`dl_01_tilted.png` returns `LICENCE NO` then `KAP36918766`. "
            "Proposed fix: select the label set by `documentType` (which the request already carries and the "
            "service currently ignores) and add `licence no`, `licence number`, `dl no`, `driving licence number` "
            "for `drivers_licence`; add a 0.5-confidence fallback that accepts a token matching "
            "`[A-Z]{3}\\d{7,9}` only when the label `licence` appears on the same page, so the no-guess rule is "
            "kept for certificates."
        )

    if count("grouped NIN"):
        paragraphs.append(
            f"**2. NIN printed in groups - x{count('grouped NIN')}.** Three of the ten identities print the NIN as "
            "NIMC prints some slips, `1234 567 8901`. `_NIN_PATTERN` is `\\b(\\d{11})\\b`, which cannot match a "
            "space inside the number; the identities printed as 11 unbroken digits scored 63 of 63 right, so this "
            "is the whole of the NIN loss. Four grouped documents did read, because the engine happened to drop "
            "the spaces. Proposed fix: accept both forms, "
            "`\\b(\\d{4})\\s?(\\d{3})\\s?(\\d{4})\\b|\\b(\\d{11})\\b`, and strip spaces from the captured value "
            "before returning it, so `1234 567 8901` and `12345678901` reconcile as the same read."
        )

    if count("date fallback"):
        paragraphs.append(
            f"**3. `issued_on` answered with the date of birth - x{count('date fallback')} "
            f"({by_quality('date fallback')}).** `_FALLBACKS['issued_on']` takes the first date anywhere on the "
            "page, and on both document types the date of birth is printed above the date of issue, so a label "
            "that is missed does not degrade to empty - it degrades to a wrong answer at 0.5 confidence, which "
            "is the failure mode the module's own docstring says it exists to prevent. Two label misses put it "
            "there: `DATEOFISSUE:22/11/2024` (pass 1 of `nin_01_phone_photo.jpg`, spaces dropped between words) "
            "and `DATE Of ISSuE` with its value one line away (pass 1 of `dl_01_tilted.png`). "
            "Proposed fix: delete the unlabelled date fallback, or limit it to a date that appears on a line "
            "containing a label word; make label matching whitespace-tolerant "
            "(`date\\s*of\\s*issue`, `issued\\s*on`); and if a label is found but no value parses near it, return "
            "empty rather than another date."
        )

    if count("row adjacency"):
        paragraphs.append(
            f"**4. A label paired with another row's value - x{count('row adjacency')} "
            f"({by_layout('row adjacency')}; qualities {by_quality('row adjacency')}).** `_near_label` accepts the "
            "label line itself or either of the next two lines, and assumes the OCR line order follows the "
            "document's rows. In a two-column table it does not: pass 1 of `dl_01_tilted.png` reads "
            "`BLOOD GROUP`, `ADDRESS`, `+0`, `DATE Of ISSuE`, `23 RING ROAD, KADUNA SOUTH, KADUNA`, "
            "`EXPIRY DATE`, `22/05/2022`, so every value arrives one line later than its label. `ADDRESS` then "
            "takes the blood-group value and `DATE OF ISSUE` takes the address; the address misses at 0.9 "
            "confidence are this - `ENUGU` is the state of origin, `21/10/2023` is the expiry date. Two more "
            "licences came back empty for the same reason from the other side: the label was found, the line "
            "below it announced another field, `_labels_another_field` stopped the search, and no value was "
            "ever read. "
            "Proposed fix: stop treating OCR line order as layout. `read_document` already receives a box for "
            "every line and throws it away; keep it and pair a label with the nearest value to its right on the "
            "same baseline, or the nearest value below it in the same column. As a cheaper second step, search "
            "the label line and the two lines on *either* side but accept only a candidate that parses as the "
            "field's own shape (`_read_date` for dates, `_read_nin` for the NIN) and is not already claimed as "
            "another field's value in the same pass."
        )

    if count("line not detected"):
        examples: list[dict] = []
        for row in by_cause["line not detected"]:
            if all(other["documentType"] != row["documentType"] for other in examples):
                examples.append(row)
        shown = "; ".join(f"`{row['documentId']}`" for row in examples)
        paragraphs.append(
            f"**5. Address line not detected at all - x{count('line not detected')} ({shown}).** These are "
            "two-page documents whose address appears only on page 2. Both passes return the heading, the "
            "date line and the page number, but no address line - and re-rendering page 2 on its own and "
            "passing that single page to `_reader()` gives the same three lines, so it is the engine's line "
            "detector, not pagination and not `_read_text`. The address is plainly printed, e.g. "
            "`ADDRESS: 56 OLD ABEOKUTA ROAD, PORT HARCOURT, RIVERS`: one long line alone in a large white "
            "field. `issued_on`, which is drawn the same way one line lower, is read correctly at 0.9 in all "
            "20 two-page documents. "
            "Proposed fix: give the detector a second attempt at a different scale (`det_limit_side_len`, or "
            "upsample the page 1.5-2x) and keep whichever pass found more text; a long isolated line is "
            "exactly what a detector with a fixed input size loses first. Note this is the one cause here "
            "where the service returns nothing at all without saying why - no confidence signal, no "
            "disagreement."
        )

    if count("label not matched"):
        paragraphs.append(
            f"**8. Label present but not matched - x{count('label not matched')} "
            f"({by_quality('label not matched')}).** No line in either pass contained a label the field accepts, "
            "so no reader ran. In these cases the label was rendered with a spacing or character the pattern "
            "does not allow (`DATE0FBIRTH`-style joins are what the engine produced on the phone-photo passes). "
            "Proposed fix: normalise the OCR line before matching - collapse runs of non-letters inside a label "
            "phrase and compare on letters only - and keep the whole-word guard that stops `tin` matching "
            "`consulting`."
        )

    if count("engine misread"):
        examples = by_cause["engine misread"][:2]
        shown = "; ".join(f"`{_short(row['expected'], 62)}` -> `{_short(row['extracted'], 62)}`" for row in examples)
        paragraphs.append(
            f"**6. Characters genuinely misread - x{count('engine misread')} ({by_quality('engine misread')}).** "
            f"Examples: {shown}. These are engine errors, not rule errors: a rule cannot recover `WUSE II` read "
            "as `WUSE I` or `IKEJA` as `IKEIA`. Most were caught by the two-pass rule and scored 0; the ones that "
            "survived agreement (both passes wrong the same way) are the dangerous residue. Proposed fix: none in "
            "`extraction.py`; this needs deskew/denoise before the read, or a model with better uppercase accuracy. "
            "Do not widen the rules to cover it."
        )

    right_zero = [row for row in scored if row["status"] == "right" and row["confidenceZero"]]
    zero_by_quality: dict[str, list[int]] = {}
    for row in scored:
        if not row["applicable"]:
            continue
        bucket = zero_by_quality.setdefault(row["quality"], [0, 0])
        bucket[1] += 1
        if row["status"] == "right" and row["confidenceZero"]:
            bucket[0] += 1
    breakdown = ", ".join(
        f"{QUALITY_LABELS[quality]} {zero_count}/{total_count}"
        for quality, (zero_count, total_count) in sorted(zero_by_quality.items())
    )
    clean_zero = zero_by_quality.get("clean_scan", [0, 0])[0]
    paragraphs.append(
        f"**7. Right answers thrown away by the second pass - x{len(right_zero)} of {total_applicable} carried "
        f"field-reads ({breakdown}).** This is not a miss, and it is the largest number in this report. Two "
        "mechanisms produce it, both in `reconcile`. "
        "\n\n"
        "*The binarised pass goes blank.* The second pass is the page flattened at `BINARISE_THRESHOLD=160`. On the "
        "low-contrast pages the ink sits at about 205 and the paper at about 240, so that pass renders a blank page "
        "and every field disagrees with a first pass that read the page correctly: all 120 carried field-reads on "
        "these pages come back at confidence 0, and 89 of them hold the correct value. The phone-photo pages keep only fragments - pass 2 of "
        "`nin_01_phone_photo.jpg` is five lines (`11/1974`, `GIN: LAGOS`, `2 mAZI fEDeUS STREeT, IKEJA, LAGOS`, "
        "`579218`, `SUE: 22/11/2024`) against 14 clean lines in pass 1. "
        "\n\n"
        "*The comparison is exact, so case drift is fatal.* `reconcile` keeps a value only when "
        "`other.value == entry.value`, character for character. On a clean PDF the passes return "
        "`ADDRESS: 12 MAZI FEDELIS STREET, IKEJA, LAGOS` and `ADDRESS: 12 mAZI fEDeLIS STrEet, IKEJA, LAGOS` - the "
        f"same address, different casing - and the field is zeroed. All {clean_zero} right-but-zero reads on a "
        "clean scan are that, "
        "and it applies wherever the engine's casing or punctuation is unstable, which is most degraded pages. "
        "\n\n"
        "A caller that applies a confidence floor to these responses discards correct reads, and "
        "`min(field.confidence, first.mean_confidence)` makes the cap unavoidable. "
        "Proposed fix: compare passes on a normalised value (casefold, collapse whitespace, strip trailing "
        "punctuation, and for dates compare parsed dates) while returning the first pass's original string, and "
        "replace the fixed threshold with an adaptive one (Otsu, or a threshold derived from the page's own "
        "histogram) so the second pass is a genuinely different rendering rather than a blank one. When the second "
        "pass returns no usable text at all while the first read the page, treat the second rendering as unusable "
        "and re-render (contrast stretch, or a mild sharpen) instead of scoring every field zero. The two-pass "
        "idea is sound; a fixed global threshold and an exact-equality comparison are what break it."
    )

    return paragraphs


LIMITS = [
    "- These synthetic documents are easier than the real documents this service will see; treat the after",
    "  numbers as an upper bound, not a production estimate.",
    "- Every document here was drawn by one script with one font family, one size per role, one colour and no",
    "  handwriting, stamps, signatures, folds, staples, pen marks, staple holes, guilloche patterns, holograms or",
    "  watermarks. Real Nigerian paperwork has all of those, plus copyright/security print that confuses a",
    "  detector trained on scene text. A clean-scan score from this set is an upper bound, not an estimate.",
    "- The degraded variants are synthetic degradations: rotation about a known centre, a linear light gradient,",
    "  Gaussian noise and JPEG at one quality. Real phone photos add motion blur, rolling shutter, sensor bloom,",
    "  autofocus hunt, fingers, desk clutter and reflections from laminate that this set does not contain.",
    "- The low-contrast variant is the only one that models paper that is genuinely hard to read; it is a uniform",
    "  fade, whereas real faded print is patchy and often faded in one region only.",
    "- Only the two identity types are covered here. CAC certificates and TIN certificates are measured in",
    "  results-heldout.md; utility bills and request letters are not measured anywhere, so nothing in this",
    "  report says how the service handles those two.",
    "- The set carries one language, one script, one name pool and one address format per type; accents, hyphenated",
    "  names, very long names and names that collide with a label word are under-represented.",
    "- Ten identities per type is enough to find rule-level failures but not enough to quote a confidence interval;",
    "  a difference of one or two documents between qualities is noise.",
    "- Two-page PDFs are two clean rendered pages. Real two-page scans are two separately skewed pages, often with",
    "  different exposure, and are frequently a photo of the front and a photo of the back with different framing.",
    "- Numbers were chosen to be realistic in shape but not valid against any registry; a field can be read",
    "  perfectly and still be a number no registry would accept, which this report does not test.",
]


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def _health(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def _client(args) -> Client:
    if not args.token and not args.dev_secret:
        raise SystemExit("pass --token or --dev-secret; the service accepts no unauthenticated request")
    return Client(args.url, args.token, args.dev_secret)


def run_measure(args) -> None:
    """Sequential baseline: one document at a time over one persistent connection."""
    build = Path(args.build)
    documents = json.loads((build / "ground_truth.json").read_text())["documents"]
    raw_dir = build / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"health {_health(args.health)}", flush=True)

    client = _client(args)
    limit = args.limit or len(documents)

    if args.warmup:
        # The first request of a process loads the models; that is a start-up
        # cost, not the cost of reading a document.
        warmup = measure_one(client, documents[0], build, "warmup", 1)
        print(f"warmup {documents[0]['documentId']} {warmup.get('seconds')}s ok={warmup.get('ok')}", flush=True)

    with (raw_dir / "sequential.jsonl").open("w") as handle:
        for index, document in enumerate(documents[:limit], start=1):
            record = measure_one(client, document, build, "sequential", 1)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            state = (
                f"{record['seconds']:.2f}s"
                if record.get("ok")
                else f"FAILED {record.get('error') or record.get('httpStatus')}"
            )
            print(f"[{index}/{limit}] {document['documentId']} {state}", flush=True)
    client.close()


def run_concurrency(args) -> None:
    """One parallel level, against one service process.

    Each worker owns a connection, so the service handles it on its own thread,
    which is the situation the sequential harness avoids on purpose. Call this
    once per level, restarting the service in between: the predictor failure it
    measures is sticky, so a second level in the same process would inherit the
    first level's damage rather than measure its own.
    """
    build = Path(args.build)
    documents = json.loads((build / "ground_truth.json").read_text())["documents"]
    raw_dir = build / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"health {_health(args.health)}", flush=True)
    subset = _concurrency_subset(documents, args.subset)
    client = _client(args)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.level) as pool:
        records = list(pool.map(lambda document: measure_one(client, document, build, "concurrent", args.level), subset))
    wall = time.monotonic() - started

    for record in records:
        record["wallSeconds"] = round(wall, 4)

    with (raw_dir / "concurrency.jsonl").open("a") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    failed = sum(1 for record in records if not record.get("ok"))
    seconds = [record["seconds"] for record in records if record.get("seconds") is not None]
    print(
        f"level {args.level}: {len(records)} docs in {wall:.1f}s, {failed} failed, "
        f"median {statistics.median(seconds):.2f}s" if seconds else f"level {args.level}: all failed",
        flush=True,
    )


def _concurrency_subset(documents: list[dict], size: int) -> list[dict]:
    """A spread of both types, every quality, images and PDFs."""
    chosen: list[dict] = []
    for document_type in ("nin_slip", "drivers_licence"):
        for quality in QUALITY_ORDER:
            for form in ("image", "pdf"):
                match = next(
                    (
                        document
                        for document in documents
                        if document["documentType"] == document_type
                        and document["quality"] == quality
                        and document["form"] == form
                        and document["pages"] == 1
                    ),
                    None,
                )
                if match:
                    chosen.append(match)
    return chosen[:size]


def run_reconnect(args) -> None:
    """First client disconnects, then two new connections, all on one process."""
    build = Path(args.build)
    documents = json.loads((build / "ground_truth.json").read_text())["documents"]
    raw_dir = build / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"health {_health(args.health)}", flush=True)
    records = []

    first = _client(args)
    records.append(measure_one(first, documents[0], build, "reconnect", 1))
    first.close()

    for _ in range(2):
        client = _client(args)
        records.append(measure_one(client, documents[0], build, "reconnect", 1))
        client.close()

    with (raw_dir / "reconnect.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    statuses = ["ok" if record.get("ok") else f"{record.get('httpStatus')}" for record in records]
    print(f"reconnect: {statuses}", flush=True)


def run_compare(args) -> None:
    build = Path(args.build)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    markdown, csv_rows = build_comparison(build, args.before_raw, args.after_raw)
    (out_dir / "results-after.md").write_text(markdown)
    with (out_dir / "results-after.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows(csv_rows)
    print(f"wrote {out_dir / 'results-after.md'} ({len(markdown.splitlines())} lines) "
          f"and results-after.csv ({len(csv_rows)} rows)")


TYPE_LABELS = {
    "nin_slip": "NIN slip",
    "drivers_licence": "driver's licence",
    "cac_certificate": "CAC certificate",
    "tin_certificate": "TIN certificate",
}

IDENTIFIER_FIELDS = ("identification_number", "rc_number", "tax_identification_number")


def build_heldout_report(build: Path, out_dir: Path) -> tuple[str, list[list[str]]]:
    """A short report for a set the rules were not written against.

    Deliberately not the narrative report: this one has to be readable next to
    the first set's numbers without pretending it measured the same corpus.
    """
    manifest, documents, sequential, _concurrency = load(build)
    _sequential, _concurrency, rows = _scored(build, "raw", documents)

    variant = manifest.get("variant", "default")
    total = len(manifest["documents"])
    answered = sum(1 for record in sequential if record.get("ok"))
    failed = [record for record in sequential if not record.get("ok")]
    types = [document_type for document_type in TYPE_LABELS if any(
        entry["documentType"] == document_type for entry in manifest["documents"]
    )]

    overall = _cell(rows)
    wrong_identifiers = [
        row
        for row in rows
        if row["field"] in IDENTIFIER_FIELDS and row["status"] == "wrong"
    ]
    spurious_identifiers = [row for row in wrong_identifiers if not row["applicable"]]

    lines: list[str] = []
    add = lines.append
    csv_rows: list[list[str]] = [
        ["section", "documentType", "field", "documents", "expected", "right", "wrong", "empty", "percent"]
    ]

    add(f"# doc-extractor: held-out measurement ({variant} variant)")
    add("")
    add(
        f"{total} synthetic documents produced by `eval/generate_documents.py --variant {variant} "
        f"--seed {manifest['seed']}`: "
        + ", ".join(
            f"{sum(1 for entry in manifest['documents'] if entry['documentType'] == document_type)} "
            f"{TYPE_LABELS[document_type].lower()}s"
            for document_type in types
        )
        + "."
    )
    add("")
    add(
        "This set uses a different seed, font family, text size, margins, row and column spacing and inline label"
        " punctuation from the set the rules were written against. **No rule was changed after it was generated.**"
        " It is the closest thing here to the documents nobody has seen yet."
    )
    add("")
    add("## Answer rate")
    add("")
    add(f"- Answered: **{answered}/{total}**")
    if failed:
        add(f"- Failed: {len(failed)}: " + ", ".join(
            f"`{record['documentId']}` ({record.get('httpStatus') or record.get('error')})" for record in failed[:10]
        ))
    add(
        f"- Fields: {overall['right']} right, {overall['wrong']} wrong, {overall['empty']} empty "
        f"of {overall['expected_present']} expected values ({_percent(overall['right'], overall['expected_present'])} right)."
    )
    add(
        f"- Wrong identifier values: **{len(wrong_identifiers)}** "
        f"({len(spurious_identifiers)} of them a value where the document carries none)."
    )
    add("")

    if wrong_identifiers:
        add("## Wrong identifier values")
        add("")
        add("A wrong identifier is a blocker whatever the aggregate says. Each line is a document and field; the")
        add("value is not printed here, because a report is not the place for one.")
        add("")
        add("| Document | Type | Field | Quality | Confidence |")
        add("|---|---|---|---|---|")
        for row in wrong_identifiers:
            add(
                f"| `{row['documentId']}` | {TYPE_LABELS.get(row['documentType'], row['documentType'])} | "
                f"`{row['field']}` | {row['quality']} | {row['confidence']} |"
            )
        add("")

    add("## By document type")
    add("")
    add("| Type | Documents | Expected | Right | Wrong | Empty | Right % |")
    add("|---|---|---|---|---|---|---|")
    for document_type in types:
        cell = _cell([row for row in rows if row["documentType"] == document_type])
        add(
            f"| {TYPE_LABELS[document_type]} | {cell['documents']} | {cell['expected_present']} | "
            f"{cell['right']} | {cell['wrong']} | {cell['empty']} | "
            f"{_percent(cell['right'], cell['expected_present'])} |"
        )
        csv_rows.append([
            "type", document_type, "", str(cell["documents"]), str(cell["expected_present"]),
            str(cell["right"]), str(cell["wrong"]), str(cell["empty"]),
            _percent(cell["right"], cell["expected_present"]),
        ])
    add("")

    add("## By field")
    add("")
    add("| Field | Expected | Right | Wrong | Empty | Right % |")
    add("|---|---|---|---|---|---|")
    for field_name in FIELDS:
        cell = _cell([row for row in rows if row["field"] == field_name])
        add(
            f"| `{field_name}` | {cell['expected_present']} | {cell['right']} | {cell['wrong']} | "
            f"{cell['empty']} | {_percent(cell['right'], cell['expected_present'])} |"
        )
        csv_rows.append([
            "field", "", field_name, str(cell["documents"]), str(cell["expected_present"]),
            str(cell["right"]), str(cell["wrong"]), str(cell["empty"]),
            _percent(cell["right"], cell["expected_present"]),
        ])
    add("")

    identity_rows = [row for row in rows if row["documentType"] in ("nin_slip", "drivers_licence")]
    if identity_rows:
        add("## Identity documents by quality")
        add("")
        add("| Quality | Documents | Expected | Right | Wrong | Empty | Right % |")
        add("|---|---|---|---|---|---|---|")
        for quality in QUALITY_ORDER:
            cell = _cell([row for row in identity_rows if row["quality"] == quality])
            if not cell["documents"]:
                continue
            add(
                f"| {quality} | {cell['documents']} | {cell['expected_present']} | {cell['right']} | "
                f"{cell['wrong']} | {cell['empty']} | {_percent(cell['right'], cell['expected_present'])} |"
            )
            csv_rows.append([
                "quality", "identity", quality, str(cell["documents"]), str(cell["expected_present"]),
                str(cell["right"]), str(cell["wrong"]), str(cell["empty"]),
                _percent(cell["right"], cell["expected_present"]),
            ])
        add("")

    certificate_types = [document_type for document_type in ("cac_certificate", "tin_certificate") if document_type in types]
    if certificate_types:
        add("## Certificates")
        add("")
        add("The first set contains no certificates, so this section has nothing to compare against: it is the first")
        add("time the `rc_number`, `tax_identification_number` and `organization_name` rules have been measured at all.")
        add("")
        add("| Type | Field | Expected | Right | Wrong | Empty |")
        add("|---|---|---|---|---|---|")
        for document_type in certificate_types:
            for field_name in FIELDS:
                cell = _cell([
                    row for row in rows
                    if row["documentType"] == document_type and row["field"] == field_name
                ])
                if not cell["expected_present"] and not cell["spurious"]:
                    continue
                add(
                    f"| {TYPE_LABELS[document_type]} | `{field_name}` | {cell['expected_present']} | "
                    f"{cell['right']} | {cell['wrong']} | {cell['empty']} |"
                )
        add("")

    timings = _seconds([record["seconds"] for record in sequential if record.get("ok")])
    add("## Timing")
    add("")
    add(
        f"Sequential, one document at a time: median {timings['median']}s, p95 {timings['p95']}s, "
        f"max {timings['max']}s over {timings['n']} documents."
    )
    add("")
    add("## What this does not show")
    add("")
    add("- The same limits as the first report: one script, invented numbers, no stamps, signatures, folds or")
    add("  handwriting, and ten identities per type. A held-out score is still a synthetic score.")
    add("- It is held out from the rules, not from the generator: the layouts and labels are the same vocabulary as the")
    add("  first set, only drawn differently. A rule that fails here fails on layout, not on unseen document types.")
    add("")

    return "\n".join(lines) + "\n", csv_rows


def run_heldout(args) -> None:
    build = Path(args.build)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    markdown, csv_rows = build_heldout_report(build, out_dir)
    (out_dir / "results-heldout.md").write_text(markdown)
    with (out_dir / "results-heldout.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows(csv_rows)
    print(
        f"wrote {out_dir / 'results-heldout.md'} ({len(markdown.splitlines())} lines) "
        f"and results-heldout.csv ({len(csv_rows)} rows)"
    )


def run_report(args) -> None:
    build = Path(args.build)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    markdown, csv_rows = build_report(build, out_dir)
    (out_dir / "results.md").write_text(markdown)
    with (out_dir / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(csv_rows)

    # A CSV that does not parse back is not a result.
    with (out_dir / "results.csv").open(newline="") as handle:
        rows = list(csv.reader(handle))
    print(f"wrote {out_dir / 'results.md'} ({len(markdown.splitlines())} lines) "
          f"and results.csv ({len(rows)} rows, {len(set(map(len, rows)))} distinct widths)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    measure = sub.add_parser("measure", help="sequential baseline")
    measure.add_argument("--build", default=str(Path(__file__).parent / "build"))
    measure.add_argument("--url", default="http://127.0.0.1:3806/extract")
    measure.add_argument("--health", default="http://127.0.0.1:3806/health")
    measure.add_argument("--token", default=None)
    measure.add_argument("--dev-secret", default=os.getenv("SERVICE_AUTH_DEV_SECRET", ""))
    measure.add_argument("--limit", type=int, default=None)
    measure.add_argument("--warmup", action="store_true", default=True)
    measure.add_argument("--no-warmup", dest="warmup", action="store_false")
    measure.set_defaults(func=run_measure)

    concurrency = sub.add_parser("concurrency", help="one parallel level against a fresh service process")
    concurrency.add_argument("--build", default=str(Path(__file__).parent / "build"))
    concurrency.add_argument("--url", default="http://127.0.0.1:3806/extract")
    concurrency.add_argument("--health", default="http://127.0.0.1:3806/health")
    concurrency.add_argument("--token", default=None)
    concurrency.add_argument("--dev-secret", default=os.getenv("SERVICE_AUTH_DEV_SECRET", ""))
    concurrency.add_argument("--level", type=int, required=True)
    concurrency.add_argument("--subset", type=int, default=16)
    concurrency.set_defaults(func=run_concurrency)

    reconnect = sub.add_parser("reconnect", help="first client disconnects, then two new connections")
    reconnect.add_argument("--build", default=str(Path(__file__).parent / "build"))
    reconnect.add_argument("--url", default="http://127.0.0.1:3806/extract")
    reconnect.add_argument("--health", default="http://127.0.0.1:3806/health")
    reconnect.add_argument("--token", default=None)
    reconnect.add_argument("--dev-secret", default=os.getenv("SERVICE_AUTH_DEV_SECRET", ""))
    reconnect.set_defaults(func=run_reconnect)

    compare = sub.add_parser("compare", help="write before/after report from two raw directories")
    compare.add_argument("--build", default=str(Path(__file__).parent / "build"))
    compare.add_argument("--before-raw", default="raw-before")
    compare.add_argument("--after-raw", default="raw")
    compare.add_argument("--out", default=str(Path.home() / "ocr-results"))
    compare.set_defaults(func=run_compare)

    report = sub.add_parser("report")
    report.add_argument("--build", default=str(Path(__file__).parent / "build"))
    report.add_argument("--out", default=str(Path.home() / "ocr-results"))
    report.set_defaults(func=run_report)

    heldout = sub.add_parser("heldout", help="short report for the held-out build")
    heldout.add_argument("--build", default=str(Path(__file__).parent / "build-heldout"))
    heldout.add_argument("--out", default=str(Path.home() / "ocr-results"))
    heldout.set_defaults(func=run_heldout)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
