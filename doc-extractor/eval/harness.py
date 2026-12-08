#!/usr/bin/env python3
"""Measures doc-extractor against the synthetic documents from generate_documents.py.

    python eval/harness.py measure --dev-secret ... --url http://127.0.0.1:3807/extract
    python eval/harness.py concurrency --level 5 --repeats 3 --restart-cmd '...'
    python eval/harness.py reconnect
    python eval/harness.py report

`measure` posts the whole generated set sequentially and writes
`eval/build/raw/sequential.jsonl`; `concurrency` appends one parallel level;
`reconnect` covers the first client disconnecting. `report` and `heldout` read
only those files. Only the fake documents in `eval/build` are ever sent.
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
import subprocess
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

IDENTIFIER_FIELDS = ("identification_number", "rc_number", "tax_identification_number")

TYPE_LABELS = {
    "nin_slip": "NIN slip",
    "drivers_licence": "driver's licence",
    "cac_certificate": "CAC certificate",
    "tin_certificate": "TIN certificate",
}

QUALITY_ORDER = ("clean_scan", "phone_photo", "tilted", "low_contrast")
QUALITY_LABELS = {
    "clean_scan": "clean scan",
    "phone_photo": "phone photo",
    "tilted": "tilted",
    "low_contrast": "low contrast",
}

DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%Y-%m-%d")

CSV_HEADER = (
    "section",
    "document_type",
    "quality",
    "field",
    "repeat",
    "documents",
    "answered",
    "failed",
    "retried",
    "present",
    "right",
    "usable_right",
    "wrong",
    "empty",
    "confidence_zero",
    "right_but_zero",
    "spurious",
    "median_seconds",
    "p95_seconds",
    "differences",
    "wall_seconds",
    "note",
)


def _csv_row(section: str, **values) -> list[str]:
    row = dict.fromkeys(CSV_HEADER, "")
    row["section"] = section
    for key, value in values.items():
        if key not in row:
            raise KeyError(key)
        row[key] = "" if value is None else str(value)
    return [row[key] for key in CSV_HEADER]


# --------------------------------------------------------------------------- #
# Posting
# --------------------------------------------------------------------------- #


def dev_token(secret: str, caller: str = "auth", audience: str = "doc-extractor") -> str:
    """The two-segment local-only token the service accepts outside a cluster."""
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
        """One attempt. Transport failures are raised, never retried here."""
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
            self.close()
            raise
        if response.will_close:
            self.close()
        return response.status, raw, time.monotonic() - started

    def close(self) -> None:
        connection = getattr(self._local, "connection", None)
        if connection is not None:
            connection.close()
            self._local.connection = None


def _payload(document: dict, build: Path) -> dict:
    content = (build / "documents" / document["file"]).read_bytes()
    return {
        "documentId": document["documentId"],
        "documentType": document["documentType"],
        "mimeType": document["mimeType"],
        "contentBase64": base64.b64encode(content).decode(),
    }


def measure_one(
    client: Client,
    document: dict,
    build: Path,
    phase: str,
    level: int,
    repeat: int = 1,
) -> dict:
    """One document, one retry at most, with the first attempt's failure kept."""
    payload = _payload(document, build)
    record = {
        "phase": phase,
        "level": level,
        "repeat": repeat,
        "documentId": document["documentId"],
        "documentType": document["documentType"],
        "quality": document["quality"],
        "form": document["form"],
        "pages": document["pages"],
        "startedAt": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "retried": False,
        "firstError": None,
    }

    status: int | None = None
    raw = b""
    elapsed: float | None = None
    error: str | None = None

    for attempt in (1, 2):
        try:
            status, raw, elapsed = client.post(payload)
            error = None if status < 400 else f"HTTP {status}: {raw.decode(errors='replace')[:300]}"
        except Exception as failure:  # noqa: BLE001 - every failure is a measurement
            status, raw, elapsed = None, b"", None
            error = f"{type(failure).__name__}: {failure}"[:300]

        if error is None:
            break
        if attempt == 1:
            record["retried"] = True
            record["firstError"] = error
            # The retry is a new connection: a 4xx/5xx closes the old one and a
            # reset leaves it unusable.
            client.close()

    record["seconds"] = None if elapsed is None else round(elapsed, 4)
    if error is not None:
        record.update({"ok": False, "httpStatus": status, "error": error})
        return record

    record.update({"ok": True, "httpStatus": status, "response": json.loads(raw)})
    return record


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _canonical(value: str) -> str:
    """Case, spacing and punctuation are not what this measures."""
    return "".join(character for character in value.upper() if character.isalnum())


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
    """One row per field: what was printed, what came back, how to count it."""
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
                "retried": bool(record.get("retried")),
            }
        )
    return rows


def _score(records: list[dict], documents: dict[str, dict]) -> list[dict]:
    rows: list[dict] = []
    for record in records:
        if not record.get("ok"):
            continue
        rows.extend(
            score_document(record, documents[record["documentId"]]["expected"])
        )
    return rows


def _cell(rows: list[dict]) -> dict:
    applicable = [row for row in rows if row["applicable"]]
    return {
        "documents": len({row["documentId"] for row in rows}),
        "expected_present": len(applicable),
        "right": sum(row["status"] == "right" for row in applicable),
        "usable_right": sum(
            row["status"] == "right" and row["confidence"] not in (None, 0.0)
            for row in applicable
        ),
        "wrong": sum(row["status"] == "wrong" for row in applicable),
        "empty": sum(row["status"] == "empty" for row in applicable),
        "confidence_zero": sum(row["confidenceZero"] for row in applicable),
        "right_but_zero": sum(
            row["status"] == "right" and row["confidenceZero"] for row in applicable
        ),
        "spurious": sum(row["status"] == "wrong" and not row["applicable"] for row in rows),
        "retried": sum(row["retried"] for row in rows),
    }


def _percent(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:.0f}%" if whole else "-"


def _seconds(values: list[float | None]) -> dict:
    present = [value for value in values if value is not None]
    if not present:
        return {"n": 0, "median": None, "p95": None, "min": None, "max": None}
    ordered = sorted(present)
    index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "n": len(ordered),
        "median": round(statistics.median(ordered), 2),
        "p95": round(ordered[index], 2),
        "min": round(ordered[0], 2),
        "max": round(ordered[-1], 2),
    }


def _markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _response_map(response: dict) -> dict:
    """Every field of the response that a caller could act on."""
    return {
        "documentId": response.get("documentId"),
        "documentType": response.get("documentType"),
        "engine": response.get("engine"),
        "engineVersion": response.get("engineVersion"),
        "fields": tuple(
            (entry.get("field"), entry.get("value"), entry.get("confidence"))
            for entry in response.get("fields", [])
        ),
    }


# --------------------------------------------------------------------------- #
# Reading what the runs wrote
# --------------------------------------------------------------------------- #


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load(build: Path) -> tuple[dict, dict[str, dict], list[dict], list[dict], list[dict]]:
    manifest = json.loads((build / "ground_truth.json").read_text())
    documents = {document["documentId"]: document for document in manifest["documents"]}
    raw = build / "raw"
    return (
        manifest,
        documents,
        _read_jsonl(raw / "sequential.jsonl"),
        _read_jsonl(raw / "concurrency.jsonl"),
        _read_jsonl(raw / "reconnect.jsonl"),
    )


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #


def _accuracy_table(
    rows: list[dict], groups: list[tuple[str, list[dict]]]
) -> tuple[list[str], list[list[str]]]:
    table = []
    csv_rows = []
    for label, subset in groups:
        cell = _cell(subset)
        if not cell["documents"]:
            continue
        table.append(
            [label]
            + [
                str(cell[key])
                for key in (
                    "expected_present", "right", "usable_right", "wrong", "empty",
                    "right_but_zero", "spurious",
                )
            ]
        )
        csv_rows.append(
            _csv_row(
                "accuracy",
                document_type=label,
                documents=cell["documents"],
                present=cell["expected_present"],
                right=cell["right"],
                usable_right=cell["usable_right"],
                wrong=cell["wrong"],
                empty=cell["empty"],
                confidence_zero=cell["confidence_zero"],
                right_but_zero=cell["right_but_zero"],
                spurious=cell["spurious"],
                retried=cell["retried"],
            )
        )
    headers = ["set", "present", "right", "usable right", "wrong", "empty", "right but 0", "spurious"]
    return _markdown_table(headers, table), csv_rows


def _timing_section(records: list[dict]) -> tuple[list[str], list[list[str]]]:
    groups: list[tuple[str, list[dict]]] = []
    for document_type, label in TYPE_LABELS.items():
        for form in ("image", "pdf"):
            for pages in (1, 2):
                subset = [
                    record
                    for record in records
                    if record.get("ok")
                    and record["documentType"] == document_type
                    and record["form"] == form
                    and record["pages"] == pages
                ]
                if subset:
                    groups.append((f"{label} {form} {pages}p", subset))

    table = []
    csv_rows = []
    for label, subset in groups:
        stats = _seconds([record["seconds"] for record in subset])
        table.append(
            [
                label,
                str(stats["n"]),
                f"{stats['median']:.2f}",
                f"{stats['p95']:.2f}",
                f"{stats['max']:.2f}",
            ]
        )
        csv_rows.append(
            _csv_row(
                "timing",
                document_type=label,
                documents=stats["n"],
                median_seconds=stats["median"],
                p95_seconds=stats["p95"],
                note=f"max {stats['max']}s",
            )
        )
    overall = _seconds([record["seconds"] for record in records if record.get("ok")])
    lines = [f"All documents: median {overall['median']}s, p95 {overall['p95']}s, max {overall['max']}s.", ""]
    lines += _markdown_table(["group", "n", "median s", "p95 s", "max s"], table)
    return lines, csv_rows


def _concurrency_section(
    records: list[dict], baseline: dict[str, dict]
) -> tuple[list[str], list[list[str]]]:
    by_run: dict[tuple[int, int], list[dict]] = {}
    for record in records:
        by_run.setdefault((record["level"], record.get("repeat", 1)), []).append(record)

    table = []
    csv_rows = []
    differences: list[str] = []

    for (level, repeat), run in sorted(by_run.items()):
        ok = [record for record in run if record.get("ok")]
        failed = [record for record in run if not record.get("ok")]
        retried = [record for record in run if record.get("retried")]
        recovered = [record for record in retried if record.get("ok")]
        changed: list[str] = []
        for record in ok:
            before = baseline.get(record["documentId"])
            if before is not None and _response_map(before["response"]) != _response_map(
                record["response"]
            ):
                changed.append(record["documentId"])
        stats = _seconds([record["seconds"] for record in ok])
        wall = max((record.get("wallSeconds") or 0) for record in run)

        table.append(
            [
                str(level),
                str(repeat),
                str(len(run)),
                str(len(failed) + len(recovered)),
                str(len(retried)),
                str(len(recovered)),
                str(len(changed)),
                f"{stats['p95']:.2f}" if stats["p95"] is not None else "-",
                f"{wall:.1f}",
            ]
        )
        if changed:
            differences.append(f"level {level} repeat {repeat}: " + ", ".join(changed))
        csv_rows.append(
            _csv_row(
                "concurrency",
                repeat=repeat,
                documents=len(run),
                answered=len(ok),
                failed=len(failed) + len(recovered),
                retried=len(retried),
                differences=len(changed),
                p95_seconds=stats["p95"],
                wall_seconds=round(wall, 2),
                note=(
                    f"{len(failed)} failed after the retry; "
                    f"{len(recovered)} recovered on the retry"
                    + (f"; differs: {', '.join(changed)}" if changed else "")
                ),
            )
        )

    headers = [
        "in flight",
        "repeat",
        "docs",
        "failed (incl. retried)",
        "retried",
        "recovered",
        "differences",
        "p95 s",
        "wall s",
    ]
    lines = _markdown_table(headers, table) if table else ["No parallel run recorded."]
    if differences:
        lines += ["", "Differences against the sequential run:", ""]
        lines += [f"- {difference}" for difference in differences]
    return lines, csv_rows


def _headline(
    records: list[dict], rows: list[dict], cell: dict, title: str
) -> list[str]:
    answered = sum(1 for record in records if record.get("ok"))
    retried = sum(1 for record in records if record.get("retried"))
    recovered = sum(1 for record in records if record.get("retried") and record.get("ok"))
    wrong_identifiers = [
        row
        for row in rows
        if row["field"] in IDENTIFIER_FIELDS and row["status"] == "wrong"
    ]
    engine = next(
        (record["response"].get("engine") for record in records if record.get("ok")), "unknown"
    )
    version = next(
        (record["response"].get("engineVersion") for record in records if record.get("ok")),
        "unknown",
    )
    return [
        title,
        "",
        (
            f"- Engine `{engine}` {version}. Answered **{answered}/{len(records)}**, "
            f"retried once **{retried}** ({recovered} of them recovered on the retry)."
        ),
        (
            f"- Right **{cell['right']}/{cell['expected_present']}** "
            f"({_percent(cell['right'], cell['expected_present'])}), usable right "
            f"**{cell['usable_right']}/{cell['expected_present']}**, wrong {cell['wrong']}, "
            f"empty {cell['empty']}, right but 0 {cell['right_but_zero']}, "
            f"spurious {cell['spurious']}."
        ),
        (
            f"- Wrong identifier values **{len(wrong_identifiers)}** "
            f"({sum(1 for row in wrong_identifiers if not row['applicable'])} of them a "
            "value where the document carries none)."
        ),
        "",
    ]


def build_report(build: Path) -> tuple[str, list[list[str]]]:
    """The summary table, plus one CSV row per level, document and repeat."""
    manifest, documents, sequential, concurrency, reconnect = load(build)
    rows = _score(sequential, documents)
    cell = _cell(rows)
    variant = manifest.get("variant")

    lines = _headline(
        sequential,
        rows,
        cell,
        f"# doc-extractor: {len(documents)} synthetic documents "
        f"({variant + ' variant, ' if variant else ''}seed {manifest['seed']}, "
        f"{len(manifest['identities'])} identities)",
    )

    groups: list[tuple[str, list[dict]]] = [("all", rows)]
    for document_type, label in TYPE_LABELS.items():
        if any(row["documentType"] == document_type for row in rows):
            groups.append(
                (label, [row for row in rows if row["documentType"] == document_type])
            )
    for field in FIELDS:
        groups.append((f"`{field}`", [row for row in rows if row["field"] == field]))
    for quality in QUALITY_ORDER:
        groups.append(
            (
                f"{QUALITY_LABELS[quality]} (carried fields)",
                [row for row in rows if row["quality"] == quality and row["applicable"]],
            )
        )

    table, csv_rows = _accuracy_table(rows, groups)
    lines += ["## Right and usable right", ""]
    lines += table
    lines += [
        "",
        (
            "Right counts every matching value; usable right is right with confidence "
            "above 0, i.e. what a caller keeping only confident fields would take."
        ),
        "",
    ]

    lines += ["## Time per document", ""]
    timing_lines, timing_rows = _timing_section(sequential)
    lines += timing_lines
    lines += ["", "## Concurrency", ""]
    baseline = {
        record["documentId"]: record for record in sequential if record.get("ok")
    }
    concurrency_lines, concurrency_rows = _concurrency_section(concurrency, baseline)
    lines += concurrency_lines
    lines += ["", "## Second client after the first disconnected", ""]
    if reconnect:
        failed = sum(1 for record in reconnect if not record.get("ok"))
        lines.append(
            f"{len(reconnect) - failed} of {len(reconnect)} answered, {failed} failed."
        )
        for record in reconnect:
            csv_rows.append(
                _csv_row(
                    "reconnect",
                    documents=1,
                    answered=int(bool(record.get("ok"))),
                    failed=int(not record.get("ok")),
                    retried=int(bool(record.get("retried"))),
                    note=record.get("error") or "",
                )
            )
    else:
        lines.append("No reconnect run recorded.")

    for record in sequential:
        ok = bool(record.get("ok"))
        subset = score_document(record, documents[record["documentId"]]["expected"]) if ok else []
        applicable = [row for row in subset if row["applicable"]]
        missed = [
            f"{row['field']} ({row['status']})"
            for row in applicable
            if row["status"] != "right"
        ]
        csv_rows.append(
            _csv_row(
                "document",
                document_type=record["documentType"],
                quality=record["quality"],
                documents=1,
                answered=int(ok),
                failed=int(not ok),
                retried=int(bool(record.get("retried"))),
                present=len(applicable),
                right=sum(row["status"] == "right" for row in applicable),
                usable_right=sum(
                    row["status"] == "right" and row["confidence"] not in (None, 0.0)
                    for row in applicable
                ),
                wrong=sum(row["status"] == "wrong" for row in applicable),
                empty=sum(row["status"] == "empty" for row in applicable),
                median_seconds=record.get("seconds"),
                note="; ".join(missed)
                or ("" if ok else (record.get("error") or "")),
            )
        )
    csv_rows += timing_rows + concurrency_rows

    return "\n".join(lines) + "\n", [list(CSV_HEADER)] + csv_rows


# --------------------------------------------------------------------------- #
# Running against the service
# --------------------------------------------------------------------------- #


def _health(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def _client(args) -> Client:
    if not args.token and not args.dev_secret:
        raise SystemExit("pass --token or --dev-secret; the service accepts no unauthenticated request")
    return Client(args.url, args.token, args.dev_secret)


def run_measure(args) -> None:
    """Sequential baseline: one document at a time over one keep-alive connection."""
    build = Path(args.build)
    documents = json.loads((build / "ground_truth.json").read_text())["documents"]
    raw_dir = build / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"health {_health(args.health)}", flush=True)

    client = _client(args)
    limit = args.limit or len(documents)

    if args.warmup:
        # The first request of a process loads the models; that is start-up
        # cost, not the cost of reading a document.
        warmup = measure_one(client, documents[0], build, "warmup", 1)
        print(
            f"warmup {documents[0]['documentId']} {warmup.get('seconds')}s ok={warmup.get('ok')}",
            flush=True,
        )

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
            retried = " (retried)" if record.get("retried") else ""
            print(f"[{index}/{limit}] {document['documentId']} {state}{retried}", flush=True)
    client.close()


def _wait_health(url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if _health(url).get("status") == "ok":
                return
        except (OSError, ValueError):
            pass
        time.sleep(2)
    raise SystemExit(f"the service was not healthy at {url} within {timeout:.0f}s")


def _restart(args, repeat: int) -> None:
    print(f"restarting the service before repeat {repeat}: {args.restart_cmd}", flush=True)
    result = subprocess.run(args.restart_cmd, shell=True, check=False)
    if result.returncode != 0:
        print(f"restart command exited {result.returncode}", flush=True)
    _wait_health(args.health, args.startup_timeout)


def _concurrency_subset(documents: list[dict], size: int) -> list[dict]:
    """Both types, every quality, images and single-page PDFs, plus two-page PDFs."""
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

    multipage = [document for document in documents if document["pages"] > 1]
    seen: set[str] = set()
    for document in multipage:
        if document["documentType"] in seen:
            continue
        seen.add(document["documentType"])
        chosen.append(document)

    return chosen[:size]


def run_concurrency(args) -> None:
    """One parallel level, repeated, each repeat on a freshly started process."""
    build = Path(args.build)
    documents = json.loads((build / "ground_truth.json").read_text())["documents"]
    raw_dir = build / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    baseline = {
        record["documentId"]: record
        for record in _read_jsonl(raw_dir / "sequential.jsonl")
        if record.get("ok")
    }
    if not baseline:
        raise SystemExit("run `measure` first: the parallel runs are compared with it")

    if args.repeats > 1 and not args.restart_cmd:
        raise SystemExit(
            "--repeats needs --restart-cmd: a second run on the same process measures the "
            "first run, not the second"
        )

    subset = _concurrency_subset(documents, args.subset)
    client = _client(args)

    for repeat in range(1, args.repeats + 1):
        if args.restart_cmd:
            _restart(args, repeat)
        else:
            print(f"health {_health(args.health)}", flush=True)

        def run_one(document, current=client, number=repeat) -> dict:
            return measure_one(
                current, document, build, "concurrent", args.level, number
            )

        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.level) as pool:
            records = list(pool.map(run_one, subset))
        wall = time.monotonic() - started
        client.close()
        client = _client(args)

        for record in records:
            record["wallSeconds"] = round(wall, 4)

        with (raw_dir / "concurrency.jsonl").open("a") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")

        ok = [record for record in records if record.get("ok")]
        retried = [record for record in records if record.get("retried")]
        recovered = [record for record in retried if record.get("ok")]
        changed = 0
        for record in ok:
            before = baseline.get(record["documentId"])
            if before is not None and _response_map(before["response"]) != _response_map(
                record["response"]
            ):
                changed += 1
        seconds = _seconds([record["seconds"] for record in ok])
        print(
            f"level {args.level} repeat {repeat}: {len(records)} docs in {wall:.1f}s, "
            f"{len(ok)} answered, {len(records) - len(ok)} failed, "
            f"{len(retried)} retried ({len(recovered)} recovered), "
            f"{changed} differences, p95 {seconds['p95']}s",
            flush=True,
        )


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


def run_report(args) -> None:
    build = Path(args.build)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    markdown, csv_rows = build_report(build)
    (out_dir / "results.md").write_text(markdown)
    with (out_dir / "results.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows(csv_rows)

    # A CSV that does not parse back is not a result.
    with (out_dir / "results.csv").open(newline="") as handle:
        parsed = list(csv.reader(handle))
    print(
        f"wrote {out_dir / 'results.md'} ({len(markdown.splitlines())} lines) and "
        f"results.csv ({len(parsed)} rows, {len(set(map(len, parsed)))} distinct widths)"
    )


def run_heldout(args) -> None:
    build = Path(args.build)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    markdown, csv_rows = build_report(build)
    (out_dir / "results-heldout.md").write_text(markdown)
    with (out_dir / "results-heldout.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows(csv_rows)
    print(
        f"wrote {out_dir / 'results-heldout.md'} ({len(markdown.splitlines())} lines) and "
        f"results-heldout.csv ({len(csv_rows)} rows)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def network(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--build", default=str(Path(__file__).parent / "build"))
        parser.add_argument("--url", default="http://127.0.0.1:3807/extract")
        parser.add_argument("--health", default="http://127.0.0.1:3807/health")
        parser.add_argument("--token", default=None)
        parser.add_argument(
            "--dev-secret", default=os.getenv("SERVICE_AUTH_DEV_SECRET", "")
        )

    measure = sub.add_parser("measure", help="sequential baseline")
    network(measure)
    measure.add_argument("--limit", type=int, default=None)
    measure.add_argument("--warmup", action="store_true", default=True)
    measure.add_argument("--no-warmup", dest="warmup", action="store_false")
    measure.set_defaults(func=run_measure)

    concurrency = sub.add_parser("concurrency", help="one parallel level, repeated")
    network(concurrency)
    concurrency.add_argument("--level", type=int, required=True)
    concurrency.add_argument("--subset", type=int, default=18)
    concurrency.add_argument("--repeats", type=int, default=3)
    concurrency.add_argument(
        "--restart-cmd",
        default=None,
        help="shell command that restarts the service; run before every repeat",
    )
    concurrency.add_argument("--startup-timeout", type=float, default=600)
    concurrency.set_defaults(func=run_concurrency)

    reconnect = sub.add_parser("reconnect", help="first client disconnects, then two new connections")
    network(reconnect)
    reconnect.set_defaults(func=run_reconnect)

    report = sub.add_parser("report", help="write results.md and results.csv from the raw runs")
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
