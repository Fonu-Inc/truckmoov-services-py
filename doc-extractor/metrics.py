"""Prometheus metrics for the document extraction service.

Metrics register against the default global REGISTRY on import, so the server
and any test importing this module share the same collectors.
"""

from prometheus_client import Counter, Histogram

EXTRACTION_DURATION_SECONDS = Histogram(
    "doc_extractor_duration_seconds",
    "Wall-clock time spent reading one document, in seconds.",
)

EXTRACTION_TOTAL = Counter(
    "doc_extractor_extractions_total",
    "Extraction outcomes, labelled by result.",
    ["result"],
)

# How often the two passes disagreed on a field. A climbing rate means the
# documents arriving have got harder to read, which is worth seeing before it
# shows up as a queue of manual reviews.
FIELD_DISAGREEMENT_TOTAL = Counter(
    "doc_extractor_field_disagreements_total",
    "Fields the two passes read differently, labelled by field.",
    ["field"],
)

SECOND_PASS_TOTAL = Counter(
    "doc_extractor_second_passes_total",
    "Documents read, labelled by whether the first pass needed checking.",
    ["ran"],
)
