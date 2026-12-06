# doc-extractor-service

Reads the fields off an onboarding document so the platform can check what a
registry cannot answer: a utility bill, a request letter, a signature card.

PaddleOCR, self-hosted. The documents passing through are identity documents —
CAC certificates, government IDs, utility bills — so they never leave our
infrastructure. Every request must carry a projected service-account token
addressed to this service.

## What it is not

An extraction never approves an application. It can contradict a registry
answer or support one; a decision is never made on it alone. Production OCR
accuracy on real Nigerian paperwork runs well below what any vendor advertises,
and the design accounts for that rather than hoping otherwise.

## Reading a document twice

One pass reports a confidence the engine invented about itself. This service
reads every document twice — once as rendered, once flattened to black and
white with a threshold chosen from the page's own histogram — and a field the
two passes read differently scores zero. The comparison ignores case and
whitespace (and date punctuation), but two identifiers that differ in any digit,
letter or separator still disagree. That is what keeps a marginal read out of a
decision.

OCR runs on one dedicated worker thread that owns the predictor, which is the
only thread that may touch it. Request threads hand work to it through a
bounded queue and wait. A predictor failure fails that request, rebuilds the
model for the next one, and shows up in `/health`.

## API

    POST /extract
    Authorization: Bearer <projected service-account JWT>
    (or X-Service-Token: <same token>)

    { "documentId", "documentType", "mimeType", "contentBase64" }

`documentType` is echoed back and used for metrics only; the extraction rules
do not branch on it. `documentId` is the only client string that appears in a
log line.

Returns the fields with a confidence each, plus the engine and version, so a
re-run years later can be compared with this one.

    GET /health

`/health` is open to the kubelet. It answers `200` with
`{"status":"ok","engine":"paddleocr","ready":true,"restarts":0}` once the model
is loaded, and `503` while it is loading (`"status":"loading"`) or after the
worker failed (`"status":"unhealthy"`). It carries no document data and no free
text from the worker. `/metrics` is on its own port and is also unauthenticated.

`/extract` answers:

| Status | When |
| --- | --- |
| `400` | The envelope, base64, mime type or document is not readable, or over a limit |
| `401` | No token, or a token that does not verify |
| `403` | A valid token for another audience, caller or namespace |
| `503` | The worker is saturated or unavailable; `Retry-After` is set (5 s busy, 30 s otherwise) |

Every response of `400` or above closes the connection, so a body the server
did not read cannot be parsed as the next request on a kept-alive socket.

## Authentication

The token is a Kubernetes projected service-account token. The service checks
its signature against the cluster's published JWKS (RS256 only; any other
`alg`, including `none`, is refused), its `iss`, its expiry and `nbf`, its
audience (`doc-extractor`) and its subject. Only the `auth` service in this
namespace is accepted.

Keys are cached for ten minutes and a token naming an unknown key id triggers a
refetch at most every five seconds, which covers rotation without letting a
burst of bad tokens become a burst of requests to the API server. If the keys
cannot be fetched, or a cached key can no longer be confirmed, the request is
refused rather than trusted.

A missing or malformed token is `401`; a valid token for another audience,
caller or namespace is `403`.

For local development only, a two-part HMAC token signed with
`SERVICE_AUTH_DEV_SECRET` is accepted while `KUBERNETES_SERVICE_HOST` is unset.
That fallback is refused inside a cluster, so a leaked development secret
cannot impersonate a service there.

## Limits

| Limit | Value | Enforced |
| --- | --- | --- |
| Body | 10 MiB | Before reading more than twice that, then on the decoded bytes |
| Pages per document | 5 | Page count before any page is rendered |
| Pixels per rendered page | 50 MP | At render, so a huge PDF page is refused instead of decoded |
| `documentId` / `documentType` | 256 chars | Before extraction |
| Concurrent requests in the service | 32 | `503` + `Retry-After: 5` |
| Requests queued for the worker | 16 | `503` + `Retry-After: 5` |
| Time on the worker | 55 s | `503` + `Retry-After: 30`; the caller waits 60 s |

A request whose client disconnects while it is still queued is cancelled when
it reaches the front, so it does not consume a worker slot. One that is already
being read is left to finish: the predictor cannot be interrupted safely.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `HTTP_PORT` | 3006 | Listening port |
| `METRICS_PORT` | 9091 | Prometheus port, separate from the API |
| `LOG_LEVEL` | INFO | Standard logging level |
| `SERVICE_AUTH_DEV_SECRET` | — | Signs local-only development tokens; refused in a cluster |
| `OCR_LANGUAGE` | en | PaddleOCR language pack |
| `OCR_RETRY_MIN_LINES` | 5 | A page with fewer lines is read again in bands |
| `OCR_WORKER_TIMEOUT_SECONDS` | 55 | Longest a request waits for the worker (below the caller's 60 s) |
| `OCR_MAX_QUEUE` | 16 | Jobs queued behind the one being read |
| `OCR_WARMUP_TIMEOUT_SECONDS` | 300 | How long startup waits for the model |
| `MAX_CONCURRENT_REQUESTS` | 32 | Requests admitted at once |
| `REQUEST_TIMEOUT_SECONDS` | 30 | Socket read timeout per request |
| `SHUTDOWN_GRACE_SECONDS` | 30 | Time in-flight work gets after SIGTERM |
| `MAX_PAGES` | 5 | Pages read per document |
| `MAX_DOCUMENT_BYTES` | 10485760 | Largest document accepted |
| `MAX_PAGE_PIXELS` | 50000000 | Largest page, in pixels, after rendering |
| `MAX_FIELD_LENGTH` | 256 | Longest `documentId` / `documentType` |
| `PDF_RENDER_SCALE` | 2.8 | ~200 DPI; below this small print stops resolving |
| `OCR_CPU_THREADS` | cgroup allowance | Threads per predictor; unset derives it from the cgroup quota |

## Running it

    pip install -r requirements.txt
    SERVICE_AUTH_DEV_SECRET=local-dev-secret python server.py

The model loads on a background thread at startup — about 7–10 s on two cores,
using ~520 MB — and `/health` answers `503` until then. The first request does
not pay that cost.

In the image the models are baked in at build (`RUN python -c "from ocr import
_reader; _reader()"`), so nothing is downloaded at runtime. The container runs
as a non-root user and works with `--read-only`: `/app/.paddleocr` is only read
and the process writes nothing outside `/tmp`, which needs to be a tmpfs or an
emptyDir.

Memory is the number to size the pod on. Measured with this Paddle build: 525
MB after the model loads, 3.4 GB after the first page is read, and 5.1 GB after
the first page that needs the band re-read — then flat over hundreds of pages.
The jump is Paddle's own allocator, not the document: it is the same for a
700×1000 image as for a 1654×2339 one, and it does not follow the thread count.
A memory limit below 6 GiB gets the container OOM-killed on its first document,
which looks like a crash loop rather than a sizing mistake.

## Evaluation

`eval/` holds the synthetic corpus (identity slips, licences, CAC and TIN
certificates) and the harness that measures the service end to end. Two sets
exist: the one the rules were written against (`--seed` default) and a held-out
one with different fonts, spacing and layout that was never used to tune a rule.

    cd doc-extractor
    .venv/bin/python eval/generate_documents.py --out eval/build
    .venv/bin/python eval/generate_documents.py --out eval/build-heldout --variant heldout --seed 991
    .venv/bin/python eval/harness.py measure --build eval/build --url http://127.0.0.1:3806/extract
    .venv/bin/python eval/harness.py heldout --build eval/build-heldout
    .venv/bin/python eval/harness.py concurrency --level 10
    .venv/bin/python eval/harness.py reconnect
    .venv/bin/python eval/harness.py report      # the long narrative report, reads eval/build/raw
    .venv/bin/python eval/harness.py compare

The harness starts nothing: run the service first and pass `--url`/`--health`.
`measure` writes `raw/sequential.jsonl` into the build, so a re-run of the same
build overwrites it; `heldout` reads that and writes `~/ocr-results/results-heldout.md`,
where a wrong identifier count above zero is a failure whatever else the table says.
