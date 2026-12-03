"""Phase 2 v8: expanded, source-first fields; no changes to Phase 1, Phase 3 or Phase 4.

Conservative passage selection: original saved extracts remain untouched. Missing
information is reported as absent, never invented. Mathematical notation is shown
as a candidate only when present literally in the preserved extracted page text.
"""
from __future__ import annotations

import re
from typing import Any

NEW_FIELDS = (
    'Research Objectives and Contributions',
    'Mathematical Equations and Formulas',
    'Experimental Setup',
    'Future Work',
)

FIELD_CUES = {
    'Research Objectives and Contributions': (
        (r'\b(?:we (?:propose|present|introduce|develop|demonstrate|show|aim|address|contribute|design)|'
         r'our (?:contribution|objective|goal|main (?:contribution|idea))|'
         r'this paper (?:proposes|presents|introduces)|'
         r'the (?:main|key|primary) contribution)\b', 5),
        (r'\b(?:objective|contribution|novel|state.of.the.art|new (?:method|framework|approach))\b', 2),
    ),
    'Experimental Setup': (
        (r'\b(?:we (?:train|trained|fine.tune|fine.tuned|evaluate|evaluated)|'
         r'(?:training|fine.tuning|experiment(?:al)?) (?:procedure|setup|configuration|details)|'
         r'we use (?:a |an |the )?(?:batch size|learning rate|optimizer|training set))\b', 5),
        (r'\b(?:batch size|learning rate|epochs?|optimizer|weight decay|momentum|iterations?|'
         r'training corpus|pre.training corpus|validation set|data augmentation|hyperparameters?)\b', 3),
    ),
    'Future Work': (
        (r'\b(?:future work|future research|in the future|we (?:plan|intend|leave)|'
         r'will (?:investigate|explore|study)|remains? (?:to be|an? open)|open (?:problem|question))\b', 7),
        (r'\b(?:further (?:work|investigation|study)|could be (?:extended|improved)|'
         r'(?:investigate|explore|study) (?:this|these|the) (?:in future|further))\b', 3),
    ),
}

# Preserve complete source formulas, including multi-character symbols such
# as Ws and Wi. Equations are *candidates*, never mathematically reconstructed.
# Do not silently accept a valid-looking prefix of a longer broken formula.
EQUATION_SYMBOL = r'[A-Za-z][A-Za-z0-9_]*(?:\s*\([^()\n]{1,90}\))?'
EQUATION_RX = re.compile(
    rf'(?<![\w])(?P<lhs>{EQUATION_SYMBOL})\s*(?P<assign>:=|=)\s*'
    rf'(?P<rhs>{EQUATION_SYMBOL}(?:\s*[-+−×*/]\s*{EQUATION_SYMBOL}'
    rf'(?:\s+{EQUATION_SYMBOL})?){{0,5}})'
)
INCOMPLETE_END = re.compile(r'\b(?:of|and|or|the|a|an|in|to|for|with|by|from|on|at|as|than|when|using|size|batch)\s*$', re.I)


def _complete_excerpt(text: str) -> bool:
    """Filter incomplete PDF column fragments, not complete source quotes."""
    value = str(text or '').strip()
    if len(value.split()) < 9 or INCOMPLETE_END.search(value):
        return False
    if value.count('(') > value.count(')') + 1:
        return False
    # Missing terminal punctuation strongly suggests a broken source fragment.
    if value[-1] not in '.!?;:)\u201d':
        return False
    return True


def _page_sentence_fallback(paper: dict, field: str) -> list[dict]:
    """Revisit exact Phase-1 pages when the passage ranker misses a field.

    This is evidence selection, NOT generation. Every fallback snippet must
    appear literally on the stated PDF page.
    """
    pages = paper.get('pages') or []
    if field == 'Research Objectives and Contributions':
        candidates = pages[:3]
    elif field == 'Future Work':
        candidates = pages[max(0, len(pages)-5):]
    else:
        candidates = pages
    output = []
    sentence_split = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    for idx, page in enumerate(candidates, 1):
        text = str(page.get('cleaned_text') or '')
        number = int(page.get('page_number') or (pages.index(page) + 1))
        for sentence in sentence_split.split(re.sub(r'\s+', ' ', text)):
            sentence = sentence.strip()
            if not _complete_excerpt(sentence) or len(sentence) > 650:
                continue
            output.append({'id': f'phase1-fallback-{field[:3]}-{number}-{len(output)}',
                           'page_number': number, 'text': sentence,
                           'context': sentence,
                           'section_type': ('abstract' if number == 1 else 'other')})
    return output


def _sentence_key(value: Any) -> str:
    value = re.sub(r'\(PDF page\s*\d+\)', '', str(value or ''), flags=re.I)
    return re.sub(r'[^a-z0-9]+', '', value.casefold())


def _clean_passage(source: dict) -> str:
    return str(source.get('text') or '').strip()


def _rank_passages(passages: list[dict], field: str, limit: int = 4) -> list[dict]:
    candidates = []
    seen = set()
    for item in passages:
        text = _clean_passage(item)
        if not text or len(text.split()) < 9 or len(text) > 1050:
            continue
        if not _complete_excerpt(text):
            continue
        key = _sentence_key(text)
        if key in seen:
            continue
        seen.add(key)
        section = str(item.get('section_type') or '').lower()
        if section in ('references', 'background', 'front'):
            continue
        matches = [(weight, re.search(pattern, text, re.I)) for pattern, weight in FIELD_CUES[field]]
        score = sum(weight for weight, matched in matches if matched)
        if not score:
            continue
        page = int(item.get('page_number') or 1)
        if field == 'Research Objectives and Contributions':
            if section in ('abstract', 'introduction', 'conclusion'): score += 3
            if page <= 3: score += 2
        elif field == 'Experimental Setup':
            if section in ('methods', 'experiments', 'datasets'): score += 4
            if section == 'abstract': score -= 4
        elif field == 'Future Work':
            if section in ('discussion', 'conclusion'): score += 4
            if section in ('abstract', 'introduction'): score -= 4
            # Exclude statements about other studies whenever possible.
            if re.search(r'\b(?:prior work|previous studies|related work|literature)\b', text, re.I):
                score -= 6
        if score > 2:
            candidates.append((score, item))
    candidates.sort(key=lambda v: (-v[0], int(v[1].get('page_number') or 0)))
    # Prefer distinct source pages when possible without losing a high-score quote.
    return [item for _, item in candidates[:limit]]


def _remove_equation_prefixes(candidates: list[dict]) -> list[dict]:
    """Suppress short, partial prefixes when the complete equation is present.

    This works only within the same source PDF page and never changes an
    equation. If a candidate might be truncated but no fuller form is visible,
    we leave it labeled for visual review.
    """
    remaining = []
    for candidate in candidates:
        fragment = re.sub(r'\s+', '', candidate['equation'])
        more_complete = any(
            other is not candidate and
            other['page_number'] == candidate['page_number'] and
            re.sub(r'\s+', '', other['equation']).startswith(fragment) and
            len(re.sub(r'\s+', '', other['equation'])) > len(fragment) and
            re.sub(r'\s+', '', other['equation'])[len(fragment)] in '+-−×*/'
            for other in candidates
        )
        if not more_complete:
            remaining.append(candidate)
    return remaining


def _extract_equations(paper: dict, limit: int = 8) -> list[dict]:
    """Find full equations even inside long PDF paragraphs.

    Match actual characters from the preserved Phase-1 page, not AI-created
    formulas. The user must still visually review PDF subscripts/superscripts.
    """
    found = []
    seen = set()
    for index, page in enumerate(paper.get('pages') or [], 1):
        page_no = int(page.get('page_number') or index)
        raw = str(page.get('cleaned_text') or '')
        # Scan the entire extracted page: previous line-length restriction hid
        # ResNet's F(x) := H(x) - x embedded in an introductory paragraph.
        for match in EQUATION_RX.finditer(raw):
            trailing = raw[match.end():].lstrip()
            if trailing.startswith(('_', '(', '^', '+', '-', '−', '*', '/', '×', '=')):
                continue  # reject a shortened prefix of an unparsed formula
            equation = re.sub(r'\s+', ' ', match.group(0)).strip(' ,.;')
            if len(equation) < 7 or len(equation) > 135:
                continue
            if not (re.search(r'[-+−×*/]|\(', equation.split('=', 1)[-1])
                    or ':=' in equation):
                continue
            # Do not confuse prose, URL parameters, table rows, and percentages
            # with a mathematical relationship.
            near = raw[max(0, match.start() - 60):match.end() + 75]
            if re.search(r'https?://|@\w+', near, re.I):
                continue
            lhs = equation.split(':=', 1)[0] if ':=' in equation else equation.split('=', 1)[0]
            if len(lhs.split()) > 3:
                continue
            key = _sentence_key(equation)
            if key in seen:
                continue
            seen.add(key)
            line_start = raw.rfind('\n', 0, match.start()) + 1
            line_end = raw.find('\n', match.end())
            if line_end < 0: line_end = len(raw)
            source_line = raw[line_start:line_end].strip()
            if len(source_line) > 520:
                source_line = raw[max(0, match.start()-70):min(len(raw), match.end()+70)].strip()
            found.append({'equation': equation, 'page_number': page_no,
                          'source_line': source_line,
                          'status': 'Extracted PDF text; visually confirm every symbol'})
    found = _remove_equation_prefixes(found)
    # Favor informative formula definitions over incidental equalities when
    # there are more than eight; do not make up any missing equations.
    def priority(entry: dict) -> tuple[int, int]:
        eq = entry['equation']
        score = (4 if ':=' in eq else 0) + (2 if '+' in eq or '−' in eq or '-' in eq else 0)
        return (-score, entry['page_number'])
    return sorted(found, key=priority)[:limit]


def _valid_new_field_passages(passages: list[dict], field: str, paper: dict) -> list[dict]:
    """Keep only complete, literally page-located evidence for new headings."""
    from workspace_phase2_presentation import source_passage_located
    good = []
    seen = set()
    for item in passages:
        quote = str(item.get('text') or '').strip()
        page_no = int(item.get('page_number') or 0)
        key = (page_no, _sentence_key(quote))
        if (key in seen or any(key[1].endswith(old) or old.endswith(key[1]) for p, old in seen if p == page_no)
                or not _complete_excerpt(quote)):
            continue
        if not source_passage_located(paper, quote, page_no):
            continue
        if field == 'Experimental Setup':
            # "Figure 4 compares the errors" is an observation, NOT setup.
            # Require a training or evaluation action with concrete detail.
            has_action = bool(re.search(r'\b(?:we|authors|researchers|models?|networks?)\s+(?:were\s+|are\s+)?(?:train\w*|evaluat\w*|pretrain\w*|fine.tun\w*|use[ds]?|adopt\w*)\b|\b(?:were|was|are|is)\s+(?:trained|evaluated|fine.tuned)\b|\b(?:training configuration|hyperparameters?|experimental setup)\b', quote, re.I))
            detail = bool(re.search(r'\b(?:dataset|images?|epochs?|batch|GPU|learning rate|optimizer|momentum|weight decay|training set|validation set|architecture|layers?|corpus|configur|augmentation|\d{2,}\s*classes)\b', quote, re.I))
            if not has_action or not detail:
                continue
        seen.add(key)
        good.append(item)
    return good


def _related_contribution_sources(fields: dict, paper: dict) -> list[dict]:
    """Use genuinely located author-method evidence if a contribution ranker misses it."""
    from workspace_phase2_presentation import source_passage_located
    found = []
    for name in ('Methodology and Algorithms', 'Research Problem'):
        for item in (fields.get(name) or []):
            quote = str(item.get('text') or '').strip()
            page = int(item.get('page_number') or 0)
            if page > 3 or not source_passage_located(paper, quote, page):
                continue
            if re.search(r'\b(?:we (?:introduce|propose|present|develop|show|demonstrate|address|reformulate)|'
                         r'our (?:method|framework|approach)|we (?:explicitly reformulate|explicitly let)|the authors (?:introduce|propose))\b', quote, re.I):
                found.append(item)
    return _valid_new_field_passages(found, 'Research Objectives and Contributions', paper)[:4]


def _additional_limitation_sources(paper: dict, existing: list[dict], limit: int = 4) -> list[dict]:
    """Supplement isolated limitation quotes with other explicit caveats.

    Never inject a paper-specific finding: select only verbatim complete lines
    from that paper's own Phase-1 passages, on their actual original pages.
    """
    from phase2_hybrid_core import prepare_passages
    from workspace_phase2_presentation import source_passage_located
    passages, _ = prepare_passages(paper)
    # Also check the untouched Phase-1 pages: PDF columns can cause the base
    # sentence segmenter to miss a valid limitation passage.
    passages = passages + _page_sentence_fallback(paper, 'Limitations')
    seen = {(int(p.get('page_number') or 0), _sentence_key(p.get('text'))) for p in existing}
    candidates = []
    for item in passages:
        q = str(item.get('text') or '').strip()
        page = int(item.get('page_number') or 0)
        key = (page, _sentence_key(q))
        if key in seen or not _complete_excerpt(q) or not source_passage_located(paper, q, page):
            continue
        # Explicit caveats, constraints, unfavorable findings, and what was NOT done.
        weights = [
            (r'\b(?:worse than|lower than|underperform\w*|overfitting|test error is|failed to|limitation\w*)\b', 7),
            (r'\b(?:have not|did not|was not|were not|we use no|we do not|due to limited|because of limited)\b', 6),
            (r'\b(?:open problems?|may be|could not|remains unsolved|cannot|does not improve)\b', 4),
        ]
        score = sum(weight for pattern, weight in weights if re.search(pattern, q, re.I))
        if score <= 0:
            continue
        if item.get('section_type') == 'background':
            continue
        # Prefer caveats with a dataset or an explicit architecture identifier.
        if re.search(r'\b(?:CIFAR|ImageNet|COCO|SQuAD|BERT|ResNet|\d+[- ]layer|training|testing)\b', q, re.I):
            score += 2
        candidates.append((score, item))
    candidates.sort(key=lambda x: (-x[0], int(x[1].get('page_number') or 0)))
    unique = []
    seen_normalized = set()
    for _, item in candidates:
        page = int(item.get('page_number') or 0)
        norm = _sentence_key(item.get('text'))
        if any(page == prev_page and (norm.endswith(prev) or prev.endswith(norm))
               for prev_page, prev in seen_normalized):
            continue  # Avoid a second copy prefixed by a PDF section heading
        unique.append(item)
        seen_normalized.add((page, norm))
        if len(unique) >= limit:
            break
    return unique


def expand_phase2_fields(extraction: dict, paper: dict) -> dict:
    """Only add missing structured fields; leave original six fields untouched."""
    from phase2_hybrid_core import prepare_passages
    passages, _ = prepare_passages(paper)
    fields = extraction.setdefault('fields', {})
    info = extraction.setdefault('extracted_information', {})
    structured = extraction.setdefault('structured', {})

    for name in ('Research Objectives and Contributions', 'Experimental Setup', 'Future Work'):
        ranked = _rank_passages(passages, name, limit=10)
        fallback = _rank_passages(_page_sentence_fallback(paper, name), name, limit=10)
        # Filter before taking the top 4; weak figure observations no longer
        # crowd out useful actual training procedures.
        selected = _valid_new_field_passages(ranked + fallback, name, paper)[:4]
        if name == 'Research Objectives and Contributions' and not selected:
            selected = _related_contribution_sources(fields, paper)
        fields[name] = selected
        info[name] = {
            'value': [str(s['text']) + f" (PDF page {s['page_number']})" for s in selected] or None,
            'page_number': selected[0]['page_number'] if selected else None,
            'evidence_id': selected[0]['id'] if selected else None,
            'status': ('Original PDF passages selected for review' if selected else
                       'Not explicitly identified in the extracted source'),
            'review_required': True,
        }

    # A paper can have several different explicit limitations. The base
    # extractor sometimes retrieves only one (e.g. one appendix caveat).
    # Supplement with other exact page-located caveats; keep originals first.
    limitation_sources = list(fields.get('Limitations') or [])
    extras = _additional_limitation_sources(paper, limitation_sources)
    if extras:
        existing_keys = {(int(p.get('page_number') or 0), _sentence_key(p.get('text')))
                         for p in limitation_sources}
        for extra in extras:
            key = (int(extra.get('page_number') or 0), _sentence_key(extra.get('text')))
            if key not in existing_keys:
                limitation_sources.append(extra)
                existing_keys.add(key)
        fields['Limitations'] = limitation_sources
        # Keep the original saved limitation source statement and add only
        # distinct verbatim originals, each with its own correct page.
        item = info.get('Limitations') or {}
        values = item.get('value')
        values = list(values) if isinstance(values, list) else [values] if values else []
        value_keys = {_sentence_key(v) for v in values}
        for extra in extras:
            value = str(extra['text']) + f" (PDF page {extra['page_number']})"
            if _sentence_key(value) not in value_keys:
                values.append(value)
                value_keys.add(_sentence_key(value))
        item['value'] = values
        info['Limitations'] = item

    equations = _extract_equations(paper)
    structured['equation_candidates'] = equations
    fields['Mathematical Equations and Formulas'] = [
        {'id': f'equation-{i}', 'page_number': item['page_number'],
         'text': item['source_line'], 'context': item['source_line'],
         'section': 'Equation candidate', 'section_type': 'methods'}
        for i, item in enumerate(equations, 1)
    ]
    info['Mathematical Equations and Formulas'] = {
        'value': [entry['equation'] for entry in equations] or None,
        'page_number': equations[0]['page_number'] if equations else None,
        'status': ('Extracted equation candidates requiring visual confirmation' if equations else
                   'No reliably readable equation identified in extracted text'),
        'review_required': True,
    }
    structured['phase2_expanded_headings'] = True
    return extraction
