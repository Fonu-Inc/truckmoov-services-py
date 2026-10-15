# doc-extractor-service

Reads the fields off an onboarding document so the platform can check what a
registry cannot answer: a utility bill, a request letter, a signature card.

PaddleOCR, self-hosted. The documents passing through are identity documents —
CAC certificates, government IDs, utility bills — so they never leave our
infrastructure, and the service refuses to start without an auth token.

## What it is not

An extraction never approves an application. It can contradict a registry
answer or support one; a decision is never made on it alone. Production OCR
accuracy on real Nigerian paperwork runs well below what any vendor advertises,
and the design accounts for that rather than hoping otherwise.

## Reading a document twice

One pass reports a confidence the engine invented about itself. This service
reads every document twice — once as rendered, once flattened to black and
white — and a field the two passes read differently scores zero. That is what
keeps a marginal read out of a decision.

## API

    POST /extract
    Authorization: Bearer $DOC_EXTRACTOR_AUTH_TOKEN

    { "documentId", "documentType", "mimeType", "contentBase64" }

Returns the fields with a confidence each, plus the engine and version, so a
re-run years later can be compared with this one.

    GET /health

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `HTTP_PORT` | 3006 | Listening port |
| `DOC_EXTRACTOR_AUTH_TOKEN` | — | Shared secret. Unset means the service will not start. |
| `AUTH_OPTIONAL` | false | Explicit opt-out, for local runs only |
| `MAX_PAGES` | 5 | Pages read per document |
| `MAX_DOCUMENT_BYTES` | 10485760 | Largest document accepted |
| `MAX_PAGE_PIXELS` | 50000000 | Largest page, in pixels, after rendering |
| `PDF_RENDER_SCALE` | 2.8 | ~200 DPI; below this small print stops resolving |
| `BINARISE_THRESHOLD` | 160 | Exposure the second pass flattens to |
