# doc-extractor-service

Reads the fields off an onboarding document so the platform can check what a
registry cannot answer: a utility bill, a request letter, a signature card.

PaddleOCR, self-hosted. The documents passing through are identity documents —
CAC certificates, government IDs, utility bills — so they never leave our
infrastructure, and only auth may call it: every request carries a projected
Kubernetes service account token bound to the `doc-extractor` audience.

## What it is not

An extraction never approves an application. It can contradict a registry
answer or support one; a decision is never made on it alone. Production OCR
accuracy on real Nigerian paperwork runs well below what any vendor advertises,
and the design accounts for that rather than hoping otherwise.

## Reading a document twice

One pass reports a confidence the engine invented about itself. When the first
pass leaves a key field unread (an ID card's name or NIN) or reads any field
from a line the engine was unsure of, the service reads the document again,
flattened to black and white, and a field the two passes read differently
scores zero. That is what keeps a marginal read out of a decision; a clean
read skips the second pass and answers in a few seconds.

All inference runs on one worker thread that loads and warms the models at
startup. `/health` reports 503 until the engine is warm, and again if it keeps
failing after a rebuild, so the probes restart a broken pod.

## API

    POST /extract
    x-service-token: <service account token, audience doc-extractor>

    { "documentId", "documentType", "mimeType", "contentBase64" }

Returns the fields with a confidence each, plus the engine and version, so a
re-run years later can be compared with this one. `full_name` is read only from
an `identification_card` (NIN slip or card, driver's licence), as "First Middle
Last". An ID card also returns `surname`, `first_name` and `middle_name`, each
read only beside its own label; `middle_name` is null with confidence 0.9 when
its label is printed empty and 0 when the card has no middle name label.

A `vehicle_license` or `proof_of_ownership` also returns `registration_number`
(spaces and hyphens removed), `vehicle_make`, `vehicle_model`, `owner_name`,
`chassis_number`, `engine_number`, `vehicle_color` and `expiry_date`
(`YYYY-MM-DD`, read day first). Each is read beside its own label; a plate with
no label scores 0.5, and a particular the document does not print is null.
Other document types do not get these fields.

    GET /health

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `HTTP_PORT` | 3006 | Listening port |
| `ALLOWED_CALLERS` | auth | Service accounts in this namespace that may call |
| `SERVICE_AUTH_DEV_SECRET` | — | Signs dev tokens outside the cluster only. Outside the cluster without it the service will not start. |
| `AUTH_OPTIONAL` | false | Explicit opt-out, for local runs only |
| `MAX_PAGES` | 5 | Pages read per document; vehicle licences read 1 and ID cards 2 |
| `QUEUE_WAIT_SECONDS` | 12 | How long a request waits for the reader before a 503 |
| `MAX_DOCUMENT_BYTES` | 10485760 | Largest document accepted |
| `MAX_PAGE_PIXELS` | 50000000 | Largest page, in pixels, after rendering |
| `PDF_RENDER_SCALE` | 2.0 | ~144 DPI, then capped by `MAX_IMAGE_SIDE` |
| `MAX_IMAGE_SIDE` | 1600 | Longest side, in pixels, a page is read at |
| `BINARISE_THRESHOLD` | 160 | Exposure the second pass flattens to |
| `SECOND_PASS_BELOW` | 0.9 | Line confidence under which the second pass runs |
| `OCR_CPU_THREADS` | 2 | Inference threads |
| `OCR_ENABLE_MKLDNN` | false | oneDNN acceleration on CPU; its cache grows with every line width |
| `OCR_MAX_ENGINE_FAILURES` | 2 | Failed reads, after a rebuild each, before `/health` reports unhealthy |
