"""Readable, conservative Phase-2 presentation helpers.

Formatting occurs at display time. No Phase-1 text, hybrid extraction result,
or saved scientific claim is silently edited. A string match to the PDF text
is a provenance check only, NOT proof that a scientific claim is true.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

PAGE_MARKER = re.compile(r'\s*\(PDF\s+page\s+(\d+)\)\s*$', re.I)
PAGE_SEPARATOR = re.compile(r'(?<=\))\s*,\s*(?=[A-Z])')


def normalized_source_text(value: Any) -> str:
    """Normalize PDF typography so ligatures/Unicode minus don't hide matches."""
    text = unicodedata.normalize('NFKC', str(value or ''))
    text = text.replace('\u2212', '-').replace('\u2013', '-').replace('\u2014', '-')
    text = re.sub(r'\s+', ' ', text).strip().casefold()
    # Ignore PDF punctuation spacing, but keep actual letters and numbers.
    return re.sub(r'[^\w]+', '', text, flags=re.UNICODE)


def source_passage_located(paper: dict, passage: str, page_number: int | None) -> bool:
    """Find literal text on the stated page of the preserved Phase-1 source."""
    if not passage or page_number is None:
        return False
    needle = normalized_source_text(passage)
    if len(needle) < 16:
        return False
    for index, page in enumerate(paper.get('pages') or [], start=1):
        try:
            number = int(page.get('page_number') or index)
        except (TypeError, ValueError):
            number = index
        if number != page_number:
            continue
        haystack = normalized_source_text(page.get('cleaned_text') or '')
        return needle in haystack
    return False


def _parse_excerpt(value: str, default_page: int | None = None) -> tuple[str, int | None]:
    passage = str(value or '').strip()
    matched = PAGE_MARKER.search(passage)
    if matched:
        page = int(matched.group(1))
        passage = PAGE_MARKER.sub('', passage).strip(' ,;\n')
        return passage, page
    return passage, default_page



NUMERIC_PERCENT = re.compile(r'(?<![\w])\d+(?:\.\d+)?\s*%')
DATASET_WORDS = ('imagenet', 'cifar', 'coco', 'squad', 'glue', 'mnli', 'swag', 'pascal')
METRIC_WORDS = ('top-1', 'top-5', 'f1', 'map', 'accuracy', 'error')


def _result_tags(text: str) -> tuple[set[str], set[str]]:
    lower = text.lower().replace('top 5', 'top-5').replace('top 1', 'top-1')
    return ({name for name in DATASET_WORDS if name in lower},
            {name for name in METRIC_WORDS if name in lower})


def _same_numeric_finding(a: dict, b: dict) -> bool:
    """Merge repeated *source statements*, never assume two different metrics equal.

    If multiple percentages are present, a shared reported percentage plus
    matching result polarity is required. Distinct named datasets/metrics block
    a merge. This is a display-only heuristic; source JSON stays unchanged.
    """
    aa, bb = a['text'].lower(), b['text'].lower()
    percentages_a = {v.replace(' ', '') for v in NUMERIC_PERCENT.findall(aa)}
    percentages_b = {v.replace(' ', '') for v in NUMERIC_PERCENT.findall(bb)}
    if not (percentages_a & percentages_b):
        return False
    model_pat = re.compile(r'\b(?:resnet[- ]?\d{2,4}|bertbase|bertlarge|roberta[- ]?(?:base|large)|distilbert|plain[- ]?\d{2,4})\b', re.I)
    models_a = {v.replace(' ', '').lower() for v in model_pat.findall(aa)}
    models_b = {v.replace(' ', '').lower() for v in model_pat.findall(bb)}
    if models_a and models_b and models_a.isdisjoint(models_b):
        return False
    if ('ensemble' in aa and 'single-model' in bb or
            'ensemble' in bb and 'single-model' in aa):
        return False
    if (('improv' in aa or 'increase' in aa) !=
            ('improv' in bb or 'increase' in bb)):
        return False
    data_a, metrics_a = _result_tags(aa)
    data_b, metrics_b = _result_tags(bb)
    if data_a and data_b and data_a.isdisjoint(data_b):
        return False
    # top-1 versus top-5 must never be merged.
    if ('top-1' in metrics_a and 'top-5' in metrics_b or
            'top-5' in metrics_a and 'top-1' in metrics_b):
        return False
    if 'f1' in metrics_a and ('map' in metrics_b or 'accuracy' in metrics_b):
        return False
    if 'f1' in metrics_b and ('map' in metrics_a or 'accuracy' in metrics_a):
        return False
    if 'error' in metrics_a and 'error' not in metrics_b and 'accuracy' in metrics_b:
        return False
    return True


def _deduplicate_numeric_lines(lines: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for source in lines:
        found = next((x for x in merged if _same_numeric_finding(x, source)), None)
        if not found:
            row = dict(source)
            row['source_pages'] = ([source['page_number']]
                                   if source.get('page_number') is not None else [])
            merged.append(row)
            continue
        page = source.get('page_number')
        if page is not None and page not in found['source_pages']:
            found['source_pages'].append(page)
        # Prefer the longer informative original sentence if it supplies
        # additional evaluation context. Never synthesize a new result.
        if len(source.get('text', '')) > len(found.get('text', '')) and source.get('source_located'):
            found['text'] = source['text']
            found['page_number'] = source['page_number']
            found['source_located'] = True
    for item in merged:
        item['source_pages'].sort()
    return merged


def _ambiguous_layer_count(sentence: str, extraction: dict, paper: dict) -> bool:
    # The known ResNet 2015 PDF flattens 10^3 as '103 -layer'. Do not suppress
    # legitimate 103-layer architectures in unrelated research papers.
    title = str((extraction.get('metadata') or {}).get('title') or '')
    filename = str(paper.get('filename') or '')
    is_resnet_paper = ('deep residual learning for image recognition' in title.lower()
                       or '1512.03385' in filename)
    return is_resnet_paper and bool(re.search(r'\b103\s*[-–]?\s*layer\b', sentence, re.I))


def _source_line(text: str, page_number: int | None, paper: dict) -> dict:
    return {
        'text': text,
        'page_number': page_number,
        'source_located': source_passage_located(paper, text, page_number),
    }


def source_lines(field: str, extraction: dict, paper: dict, *, limit: int = 9) -> list[dict]:
    """Separate source quotations and their actual pages; never combine scores."""
    info = (extraction.get('extracted_information') or {}).get(field) or {}
    value = info.get('value') if isinstance(info, dict) else None
    structured = extraction.get('structured') or {}
    raw: list[tuple[str, int | None]] = []

    if field == 'Reported Results' and structured.get('prose_results'):
        for entry in structured['prose_results']:
            if isinstance(entry, dict) and entry.get('text'):
                try:
                    p = int(entry['page_number']) if entry.get('page_number') is not None else None
                except (TypeError, ValueError):
                    p = None
                raw.append((str(entry['text']), p))
    elif field == 'Mathematical Equations and Formulas':
        for entry in structured.get('equation_candidates') or []:
            if isinstance(entry, dict) and entry.get('equation'):
                try:
                    p = int(entry['page_number'])
                except (TypeError, ValueError, KeyError):
                    p = None
                raw.append((str(entry['equation']), p))
    else:
        pieces = value if isinstance(value, list) else [value] if value else []
        for piece in pieces:
            for part in re.split(r'\n\s*\n', str(piece)):
                for subpart in PAGE_SEPARATOR.split(part):
                    if subpart.strip():
                        raw.append((subpart, None))

    try:
        default_page = int(info.get('page_number')) if info.get('page_number') else None
    except (TypeError, ValueError, AttributeError):
        default_page = None
    seen: set[tuple[str, int | None]] = set()
    output: list[dict] = []
    for phrase, page in raw:
        sentence, source_page = _parse_excerpt(phrase, page or default_page)
        if not sentence:
            continue
        key = (normalized_source_text(sentence), source_page)
        if key in seen:
            continue
        seen.add(key)
        if field == 'Reported Results' and _ambiguous_layer_count(sentence, extraction, paper):
            continue
        output.append(_source_line(sentence, source_page, paper))
        if len(output) >= (200 if field == 'Reported Results' else limit):
            break
    if field == 'Reported Results':
        return _deduplicate_numeric_lines(output)[:limit]
    return output


def checked_ai_explanation(field: str, extraction: dict, paper: dict) -> dict | None:
    """Display only model prose with real, same-page, original PDF evidence.

    New Qwen results have source IDs assigned in Python, not generated by the
    language model. Earlier saved v6/Gemini results are still supported.
    A matched quotation is NOT proof of logical/scientific entailment.
    """
    model = extraction.get('open_model') or {}
    if not (model.get('interpretations') or {}):
        model = extraction.get('gemini') or {}
    item = (model.get('interpretations') or {}).get(field) or {}
    answer = str(item.get('answer') or '').strip()
    if (not answer or not item.get('quote_matched')
            or not item.get('field_relevance_checks_passed')):
        return None

    references = item.get('evidence_refs') or [{
        'quote': item.get('quote'), 'page_number': item.get('page_number'),
        'evidence_id': item.get('evidence_id'),
    }]
    located = []
    seen = set()
    for ref in references:
        if not isinstance(ref, dict):
            continue
        quote = str(ref.get('quote') or '').strip()
        try:
            page = int(ref.get('page_number'))
        except (ValueError, TypeError):
            continue
        if not source_passage_located(paper, quote, page):
            continue
        key = (page, normalized_source_text(quote))
        if key in seen:
            continue
        seen.add(key)
        located.append({'quote': quote, 'page_number': page,
                        'evidence_id': ref.get('evidence_id')})

    if not located:
        return None
    from workspace_features import number_tokens
    # A number appearing only in an incorrectly referenced passage must not
    # become a sourced number simply because it appeared in the model's draft.
    supported = number_tokens(' '.join(ref['quote'] for ref in located))
    if not number_tokens(answer).issubset(supported):
        return None

    first = located[0]
    return {
        'answer': answer, 'quote': first['quote'],
        'page_number': first['page_number'], 'evidence_id': first['evidence_id'],
        'evidence_refs': located,
        'review_required': True,
    }


def source_check_caption(line: dict) -> str:
    page = line.get('page_number')
    reference = f'PDF page {page}' if page else 'PDF page not identified'
    pages = line.get('source_pages') or []
    if len(pages) > 1:
        reference = 'PDF pages ' + ', '.join(str(p) for p in pages)
    return reference + (' · Passage located in extracted PDF text'
                        if line.get('source_located') else
                        ' · Exact passage not located; review original PDF')
