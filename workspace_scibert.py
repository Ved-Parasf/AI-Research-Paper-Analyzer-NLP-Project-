
"""Conservative SciBERT assistance for existing BGE-ranked Phase 2 evidence.

SciBERT is trained on five abstract-sentence roles, not PaperLens's ten
research fields. It never removes evidence or changes extracted facts.
"""
import re

ROLE_HINTS = {
    "Research Problem": {"Background", "Objective"},
    "Research Objectives and Contributions": {"Objective", "Method"},
    "Methodology and Algorithms": {"Method"},
    "Experimental Setup": {"Method"},
    "Reported Results": {"Result"},
}

def _key(page, text):
    try:
        page = int(page)
    except (ValueError, TypeError):
        page = 0
    return page, re.sub(r"\\s+", " ", str(text or "")).strip().casefold()

def prioritize_phase2_evidence(extraction, predictions, threshold=0.75):
    """Retain BGE's top two sources and all other existing evidence.

    Confident SciBERT predictions reorder only the later candidates.
    Equations, numeric checks, source text and field values are untouched.
    """
    predictions_by_source = {}
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        label = str(prediction.get("label") or "")
        try:
            confidence = float(prediction.get("confidence") or 0)
        except (ValueError, TypeError):
            continue
        if label in {"Background", "Objective", "Method", "Result", "Other"}:
            key = _key(prediction.get("page_number"), prediction.get("passage"))
            predictions_by_source[key] = (label, confidence)

    reordered_fields = []
    fields = extraction.get("fields") or {}
    for field, allowed in ROLE_HINTS.items():
        sources = fields.get(field)
        if not isinstance(sources, list) or len(sources) < 4:
            continue

        def support(item):
            if not isinstance(item, dict):
                return 0.0
            text = item.get("text") or item.get("context") or ""
            label, confidence = predictions_by_source.get(
                _key(item.get("page_number"), text), ("", 0.0)
            )
            return confidence if label in allowed and confidence >= threshold else 0.0

        # Keep the top two original retrieval results fixed.
        # High-confidence role matches may rise from later positions,
        # but no evidence gets discarded.
        fixed = sources[:2]
        tail = list(enumerate(sources[2:]))
        ordered = sorted(tail, key=lambda pair: (-support(pair[1]), pair[0]))
        if [index for index, _ in ordered] != list(range(len(tail))):
            fields[field] = fixed + [item for _, item in ordered]
            reordered_fields.append(field)

    extraction.setdefault("scibert", {})["evidence_assistance"] = {
        "mode": "conservative reranking alongside BGE",
        "threshold": threshold,
        "reordered_fields": reordered_fields,
        "facts_modified": False,
        "evidence_removed": False,
        "note": "Five abstract-role labels are not the ten PaperLens fields.",
    }
    return extraction
