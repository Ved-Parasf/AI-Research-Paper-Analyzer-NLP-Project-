
"""Phase 4 scientific comparison refinement.

Works with existing Phase 1 and Phase 2 outputs.
Does not overwrite saved extraction files.
"""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations
import re


METHOD_TERMS = re.compile(
    r"\b(?:residual|shortcut|distill(?:ation|ed)?|"
    r"pre[- ]?train(?:ing)?|masking|transformer|"
    r"neural network|architecture|framework|"
    r"learning objective|optimization|algorithm|"
    r"representation|training strategy|approach|"
    r"fine[- ]?tun(?:e|ing)|model compression)\b",
    re.I,
)

NOVELTY_TERMS = re.compile(
    r"\b(?:we (?:present|propose|introduce|develop|"
    r"design|formulate|explore|investigate)|"
    r"this paper (?:presents|proposes|introduces)|"
    r"our (?:method|approach|framework|model|"
    r"contribution|study)|"
    r"we explicitly reformulate)\b",
    re.I,
)


def _clean(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _sentences(text):
    text = _clean(text)

    pieces = re.split(
        r"(?<=[.!?])\s+(?=[A-Z(])",
        text,
    )

    return [
        item.strip()
        for item in pieces
        if len(item.split()) >= 8
    ]


def _shorten(value, max_words=85):
    """Prefer complete sentences, preserving source wording."""
    text = _clean(value)

    if not text:
        return "Not confidently identified"

    if len(text.split()) <= max_words:
        return text

    result = []

    for sentence in _sentences(text):
        if len((" ".join(result) + " " + sentence).split()) > max_words:
            break

        result.append(sentence)

        if len(result) >= 2:
            break

    if result:
        return " ".join(result)

    return " ".join(text.split()[:max_words]) + " …"


def _author_abstract(paper):
    """Read the author's abstract from original Phase 1 pages."""
    pages = paper.get("pages") or []

    for index, page in enumerate(pages[:3]):
        raw = str(page.get("cleaned_text") or "")

        match = re.search(
            r"(?im)^\s*abstract\s*[:.\-–—]?\s*",
            raw,
        )

        if not match:
            continue

        tail = raw[match.end():]

        tail = re.split(
            r"(?im)^\s*(?:(?:\d+|[IVX]+)\s*[.)]?\s*)?"
            r"(?:introduction|keywords|index terms)\b",
            tail,
            maxsplit=1,
        )[0]

        abstract = _clean(tail[:3500])

        if len(abstract.split()) >= 45:
            return abstract, page.get("page_number", index + 1)

    return "", None



    
def _verified_on_page(text, page_number, paper):
    """Check whether a selected passage occurs on its PDF page."""
    if page_number is None:
        return False

    def normalize(value):
        return re.sub(
            r"[^a-z0-9]+", " ",
            str(value or "").lower()
        ).strip()

    normalized = normalize(text)
    words = normalized.split()

    if len(words) < 8:
        return False

    phrase = " ".join(words[:min(12, len(words))])

    for index, page in enumerate(
        paper.get("pages") or [], start=1
    ):
        if not isinstance(page, dict):
            continue

        try:
            actual_page = int(
                page.get("page_number", index)
            )
            expected_page = int(page_number)
        except (ValueError, TypeError):
            continue

        if actual_page != expected_page:
            continue

        source_text = normalize(
            page.get("cleaned_text")
        )

        return phrase in source_text

    return False


def _method_candidates(result, paper):
    """Phase 2 evidence first; original abstract as fallback."""
    candidates = []

    fields = result.get("fields") or {}

    phase2_sources = (
        (
            "Methodology and Algorithms",
            "Phase 2 methodology",
        ),
        (
            "Research Objectives and Contributions",
            "Phase 2 contributions",
        ),
    )

    # PRIMARY: Source-linked passages already extracted by Phase 2.
    for field_name, origin in phase2_sources:
        passages = fields.get(field_name) or []

        for item in passages:
            if not isinstance(item, dict):
                continue

            passage = _clean(
                item.get("text")
                or item.get("quote")
                or item.get("evidence")
            )

            page = item.get("page_number")

            for sentence in _sentences(passage):
                if not _verified_on_page(
                    sentence, page, paper
                ):
                    continue

                candidates.append({
                    "text": sentence,
                    "page": page,
                    "origin": origin,
                    "source_type": "phase2",
                })

    # SECONDARY: Original author abstract.
    # This is used only when Phase 2 cannot supply
    # a sufficiently strong methodology candidate.
    abstract, page = _author_abstract(paper)

    if abstract:
        for sentence in _sentences(abstract):
            if not _verified_on_page(
                sentence, page, paper
            ):
                continue

            candidates.append({
                "text": sentence,
                "page": page,
                "origin": "Original PDF abstract fallback",
                "source_type": "abstract",
            })

    # Remove duplicated sentences.
    unique = []
    seen = set()

    for candidate in candidates:
        signature = _clean(
            candidate["text"]
        ).casefold()

        if signature in seen:
            continue

        seen.add(signature)
        unique.append(candidate)

    return unique


def _method_score(candidate):
    """Score scientific relevance, not just keyword overlap."""
    text = candidate["text"]
    words = len(text.split())

    if words < 10 or words > 110:
        return -100

    score = 0

    # Phase 2 is preferred when evidence quality is adequate.
    if candidate["origin"] == "Phase 2 methodology":
        score += 8
    elif candidate["origin"] == "Phase 2 contributions":
        score += 5

    # Core scientific contributions.
    if NOVELTY_TERMS.search(text):
        score += 14

    method_matches = METHOD_TERMS.findall(text)
    score += min(len(method_matches) * 4, 16)

    if re.search(
        r"\b(?:proposed|introduces|"
        r"residual mapping|shortcut connections|"
        r"knowledge distillation|dynamic masking|"
        r"optimization|based on|consists of|"
        r"combines|leverages|reformulates)\b",
        text,
        re.I,
    ):
        score += 6

    if 16 <= words <= 75:
        score += 3

    # Penalize passages about peripheral experiments,
    # discussion or background statements.
    if re.search(
        r"\b(?:we also note|future work|"
        r"as shown in table|related work|"
        r"we leave .*future)\b",
        text,
        re.I,
    ):
        score -= 14

    if re.search(
        r"^\s*(?:table|figure|fig\.|\d+\.\d+\s+)",
        text,
        re.I,
    ):
        score -= 10

    return score


def _select_methodology(result, paper):
    
    candidates = _method_candidates(result, paper)

    phase2 = [
        candidate
        for candidate in candidates
        if candidate["source_type"] == "phase2"
    ]

    abstract = [
        candidate
        for candidate in candidates
        if candidate["source_type"] == "abstract"
    ]

    phase2.sort(
        key=_method_score,
        reverse=True,
    )

    abstract.sort(
        key=_method_score,
        reverse=True,
    )

    best = None

    # Phase 2 wins when its evidence clearly describes
    # a scientific method or contribution.
    for candidate in phase2:
        if (
            _method_score(candidate) >= 23
            and METHOD_TERMS.search(candidate["text"])
        ):
            best = candidate
            break

    # Fallback only when Phase 2 is insufficient.
    if best is None:
        for candidate in abstract:
            if (
                _method_score(candidate) >= 20
                and METHOD_TERMS.search(candidate["text"])
            ):
                best = candidate
                break

    if best is None:
        return None

    return {
        "text": best["text"],
        "source": best["origin"],
        "evidence": [
            {
                "page_number": best["page"],
                "text": best["text"],
                "section_type": best["origin"],
            }
        ],
    }



def _method_score(candidate):
    text = candidate["text"]
    words = len(text.split())

    if words < 10 or words > 110:
        return -100

    score = 0

    if candidate["origin"] == "abstract":
        score += 10
    elif candidate["origin"] == "phase2":
        score += 3

    if NOVELTY_TERMS.search(text):
        score += 14

    method_matches = METHOD_TERMS.findall(text)
    score += min(len(method_matches) * 4, 16)

    if re.search(
        r"\b(?:proposed|introduces|central|key innovation|"
        r"based on|consists of|combines|uses|"
        r"leverages|reformulates)\b",
        text,
        re.I,
    ):
        score += 4

    if 16 <= words <= 75:
        score += 3

    # Prefer the main contribution over peripheral discussion.
    if re.search(
        r"\b(?:we also note|future work|"
        r"as shown in table|figure \d+|"
        r"related work|we leave .*future)\b",
        text,
        re.I,
    ):
        score -= 12

    if re.search(
        r"^\s*(?:table|figure|fig\.|\d+\.\d+\s+)",
        text,
        re.I,
    ):
        score -= 10

    return score


def _select_methodology(result, paper):
    candidates = _method_candidates(result, paper)

    ranked = sorted(
        candidates,
        key=_method_score,
        reverse=True,
    )

    if not ranked or _method_score(ranked[0]) < 8:
        return None

    best = ranked[0]

    selected = [best]
    total_words = len(best["text"].split())

    # Add one supporting sentence only when it is relevant,
    # from a traceable source page and not a duplicate.
    for candidate in ranked[1:]:
        if total_words >= 60:
            break

        if candidate["page"] != best["page"]:
            continue

        if candidate["origin"] != best["origin"]:
            continue

        if _method_score(candidate) < 12:
            continue

        if candidate["text"] in best["text"]:
            continue

        extra_words = len(candidate["text"].split())

        if total_words + extra_words > 90:
            continue

        selected.append(candidate)
        break

    return {
        "text": " ".join(item["text"] for item in selected),
        "evidence": [
            {
                "page_number": item["page"],
                "text": item["text"],
                "section_type": item["origin"],
            }
            for item in selected
            if item["page"] is not None
        ],
    }


def refine_phase4_result(result, paper):
    """Refine an in-memory copy, never saved Phase 2 data."""
    refined = deepcopy(result)

    info = refined.setdefault("extracted_information", {})
    fields = refined.setdefault("fields", {})

    method = _select_methodology(result, paper)

    if method:
        entry = info.get("Methodology and Algorithms") or {}

        if not isinstance(entry, dict):
            entry = {"value": _clean(entry)}

        entry["value"] = method["text"]
        entry["phase4_source"] = method.get("source", "Phase 2 evidence")

        info["Methodology and Algorithms"] = entry

        old_evidence = list(
            fields.get("Methodology and Algorithms") or []
        )

        # Prioritize the selected passage in the evidence UI.
        fields["Methodology and Algorithms"] = (
            method["evidence"] + old_evidence
        )

    # Remove excessive concatenated prose from the comparison
    # view without changing the original extraction JSON.
    for name in (
        "Research Problem",
        "Research Objectives and Contributions",
        "Methodology and Algorithms",
        "Experimental Setup",
        "Reported Results",
        "Limitations",
        "Future Work",
    ):
        entry = info.get(name)

        if isinstance(entry, dict):
            entry["value"] = _shorten(entry.get("value"))

    return refined


def _canonical(value, kind):
    key = re.sub(r"[^a-z0-9]", "", _clean(value).lower())

    if kind == "dataset":
        return {
            "gluebenchmark": "glue",
            "imagenet2012": "imagenet",
            "imagenet1k": "imagenet",
            "mscoco": "coco",
        }.get(key, key)

    return {
        "f1score": "f1",
        "fmeasure": "f1",
        "f1measure": "f1",
        "acc": "accuracy",
        "exactmatch": "exactmatch",
        "em": "exactmatch",
    }.get(key, key)


def _names(result, kind):
    structured = result.get("structured") or {}

    plural = "datasets" if kind == "dataset" else "metrics"

    names = set()

    for item in structured.get(plural) or []:
        if isinstance(item, dict):
            value = _clean(item.get(kind))

            if value:
                names.add(_canonical(value, kind))

    if not names:
        category = (
            "Datasets"
            if kind == "dataset"
            else "Evaluation Metrics"
        )

        entry = (
            result.get("extracted_information") or {}
        ).get(category) or {}

        value = entry.get("value", "") if isinstance(entry, dict) else entry

        for name in str(value).split(","):
            name = _clean(name)

            if name and len(name.split()) <= 5:
                names.add(_canonical(name, kind))

    return {name for name in names if name}


def _reported_context(result):
    passages = []

    for item in (
        (result.get("fields") or {}).get("Reported Results") or []
    ):
        if isinstance(item, dict):
            passages.append(_clean(item.get("text")))

    return passages


def _co_occurs(result, dataset, metric):
    """Check whether both names occur in a results passage.

    Co-occurrence is only weak evidence, NOT proof of
    an equivalent experimental score.
    """
    for passage in _reported_context(result):
        normalized = re.sub(
            r"[^a-z0-9]", "", passage.lower()
        )

        if dataset in normalized and metric in normalized:
            return True

    return False


def improved_validity_checks(extractions):
    reports = []

    for (name_a, a), (name_b, b) in combinations(extractions, 2):
        da = _names(a, "dataset")
        db = _names(b, "dataset")

        ma = _names(a, "metric")
        mb = _names(b, "metric")

        shared_datasets = sorted(da & db)
        shared_metrics = sorted(ma & mb)

        has_aligned_mentions = False

        for dataset in shared_datasets:
            for metric in shared_metrics:
                if (
                    _co_occurs(a, dataset, metric)
                    and _co_occurs(b, dataset, metric)
                ):
                    has_aligned_mentions = True
                    break

        if not da or not db or not ma or not mb:
            status = "Insufficient extracted evidence"
            explanation = (
                "Dataset or metric information is missing "
                "for at least one paper. A reliable numerical "
                "comparison cannot be established."
            )

        elif not shared_datasets or not shared_metrics:
            status = "Not directly comparable from extracted evidence"
            explanation = (
                "No common dataset-and-metric basis was found. "
                "The studies can be compared conceptually, "
                "but their headline scores should not be "
                "ranked against each other."
            )

        elif has_aligned_mentions:
            status = "Potentially comparable — further checks required"
            explanation = (
                "Shared dataset and metric names also appear "
                "together in extracted results passages from "
                "both papers. However, this does not prove "
                "the same task, split or evaluation protocol."
            )

        else:
            status = "Shared benchmarks — score alignment unverified"
            explanation = (
                "Both papers mention common datasets and "
                "metrics, but the extracted results do not "
                "establish that those measurements belong "
                "to corresponding experiments."
            )

        if shared_datasets:
            explanation += (
                " Shared benchmark names: "
                + ", ".join(shared_datasets) + "."
            )

        if shared_metrics:
            explanation += (
                " Shared metric names: "
                + ", ".join(shared_metrics) + "."
            )

        explanation += (
            " Verify matching tasks, data splits, metric "
            "definitions, training conditions and evaluation "
            "protocols before comparing numerical scores."
        )

        reports.append({
            "Paper A": name_a,
            "Paper B": name_b,
            "Assessment": status,
            "Shared datasets": shared_datasets,
            "Shared metrics": shared_metrics,
            "Task alignment": "Not independently verified",
            "Split alignment": "Not independently verified",
            "Protocol alignment": "Not independently verified",
            "Explanation": explanation,
        })

    return reports
