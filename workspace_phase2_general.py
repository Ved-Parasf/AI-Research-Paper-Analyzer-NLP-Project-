"""Domain-independent, section-aware Phase 2 source retrieval.

Reads ONLY the existing Phase-1 JSON. No PDF rewriting, no LLM-generated
facts, and no network calls. Source quotations are linked to their actual pages.
The pre-existing hybrid extraction remains available for NLP/CV papers.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Any

from workspace_phase2_presentation import normalized_source_text, source_passage_located

# These describe kinds of paper sections, not individual subjects or named papers.
SECTION_RULES = (
    (r'\b(?:abstract|summary)\b', 'abstract'),
    (r'\b(?:introduct\w*|background|motivation)\b', 'introduction'),
    (r'\b(?:objective\w*|contribution\w*|aims?|research questions?)\b', 'objectives'),
    (r'\b(?:limitation\w*|limits? of|weakness\w*|uncertaint\w*|threats? to validity)\b', 'limitations'),
    (r'\b(?:future work\w*|future research|future directions?\w*)\b', 'future'),
    (r'\b(?:experimental setup|experiment\w*|training|implementation|evaluation|study design)\b', 'experiments'),
    (r'\b(?:result\w*|finding\w*|scenario impacts?|sensitivity analysis|outcome\w*)\b', 'results'),
    (r'\b(?:method\w*|approach|framework|model \d+|analysis|protocol|material\w*)\b', 'methods'),
    (r'\b(?:data\w*|corpus|corpora|source\w*|inventory|benchmark\w*)\b', 'data'),
    (r'\b(?:metric\w*|indicator\w*|criteria|measurement\w*)\b', 'metrics'),
    (r'\b(?:discussion|conclusion\w*)\b', 'discussion'),
    (r'\b(?:reference\w*|bibliography|acknowledgment\w*|declaration\w*)\b', 'backmatter'),
)

# Broad measurement vocabulary, used only when the candidate words occur in
# the actual source. It is not a list of special cases for any paper.
MEASURES = {
    'Electricity consumption': r'\belectricity (?:use|usage|consumption|demand)\b',
    'Energy consumption': r'\benergy (?:use|usage|consumption|demand)\b',
    'Greenhouse gas emissions': r'\b(?:GHG|greenhouse gas) emissions?\b',
    'Carbon emissions': r'\b(?:carbon|CO2) emissions?\b',
    'Water consumption': r'\bwater (?:usage|use|consumption|deprivation)\b',
    'Resource depletion': r'\b(?:resource|abiotic) depletion\b',
    'Primary energy': r'\bprimary energy (?:consumption|use)\b',
    'Global warming potential': r'\bglobal warming potential\b',
    'Execution time': r'\b(?:runtime|execution time|latency)\b',
    'Throughput': r'\bthroughput\b',
    'Cost': r'\b(?:financial cost|monetary cost|operating cost)\b',
}

STOP = set('a an and are as at be been by for from how in into is it its of on or our paper research study studies that the their them these this those to use used using was were we which with will'.split())
COMPLETE_END = re.compile(r'[.!?;:]\s*[\])\"\u201d]*$')
CLAIM_CUE = re.compile(
    r'\b(?:we (?:propose|present|introduce|develop|estimate|forecast|model|evaluate|analyze|explore|assess|investigate|identify|define|construct|use)|'
    r'our (?:method|framework|model|approach|analysis|results|contribution)|this (?:paper|study|work) (?:proposes|presents|develops|evaluates|uses)|'
    r'(?:proposed|developed|modeled|evaluated|assessed|performed|computed|investigated|estimated|forecast|projection|scenario|analysis|experiment|result|finding|demonstrate|indicat|show|suggest|report))\b', re.I)
NUMERIC_CUE = re.compile(r'(?:\bfactor\s+of\s+\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?[- ]?fold\b|(?<!\w)\d+(?:[,.]\d+)?\s*(?:%|×|x|GWh|TWh|MWh|kWh|Wh|kg|tCO2|CO2|m3|million|billion|times)\b|\b\d+(?:[.,]\d+)?\s*%)', re.I)
RESULT_CUE = re.compile(r'\b(?:results?|findings?|achiev\w*|show\w*|suggest\w*|increas\w*|decreas\w*|reduc\w*|consum\w*|improv\w*|outperform\w*|project\w*|estim\w*|factor|rise|falls?|stands? at)\b', re.I)


def _norm(text: Any) -> str:
    return re.sub(r'\s+', ' ', str(text or '')).strip()


def _category(label: str) -> str:
    for pattern, name in SECTION_RULES:
        if re.search(pattern, label, re.I):
            return name
    return 'other'


def _is_heading(value: str) -> bool:
    """Conservative detection of real textual section headings, not captions."""
    line = value.strip().strip(':')
    if not line or len(line) > 95 or len(line.split()) > 11:
        return False
    if re.match(r'^(?:we|our|this|these|those|the)\s+', line, re.I):
        return False
    if not line[0].isupper() and not line[0].isdigit():
        return False
    if re.search(r'^(?:fig(?:ure)?\.?|table|https?://|doi\b|\d+\s*%|\d{4}\b|article in press)', line, re.I):
        return False
    if '@' in line or re.search(r'[.!?]\s*\w+', line):
        return False
    if re.fullmatch(r'(?:\d+(?:\.\d+)*\.?\s+)?[A-Za-z][\w() /:,&+\-]*', line, re.UNICODE) is None:
        return False
    return _category(line) != 'other'


def _subsentences(paragraph: str) -> list[str]:
    """Only split at actual punctuation; never invent the missing half of a line."""
    paragraph = _norm(paragraph)
    if len(paragraph) < 550:
        return [paragraph]
    protected = re.sub(r'\b(?:Fig|Figs|Eq|Eqs|i\.e|e\.g)\.', lambda m: m.group().replace('.', '§'), paragraph, flags=re.I)
    sentences = [s.replace('§', '.') for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\u2022])', protected)]
    chunks = []
    current = ''
    for sentence in sentences:
        if len(sentence) > 950:
            # Retain the full source text: do not truncate inside a sentence.
            if current:
                chunks.append(current)
                current = ''
            chunks.append(sentence)
        elif len(current) + len(sentence) < 590:
            current = (current + ' ' + sentence).strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def page_section_passages(paper: dict) -> tuple[list[dict], list[str]]:
    """Locate complete source paragraphs using PDF headings present in Phase 1."""
    output, headings = [], []
    active = 'front'
    active_heading = ''
    for position, page in enumerate(paper.get('pages') or [], 1):
        page_no = int(page.get('page_number') or position)
        text = str(page.get('cleaned_text') or '')
        if not text:
            continue
        group = []
        def emit() -> None:
            paragraph = _norm(' '.join(group))
            group.clear()
            if not paragraph or len(paragraph.split()) < 9:
                return
            if not COMPLETE_END.search(paragraph) and not (paragraph.startswith('•') and len(paragraph.split()) > 12):
                return
            if re.match(r'^(?:Table|Fig(?:ure)?\.|https?://|\u00a9)\s', paragraph, re.I):
                return
            for chunk in _subsentences(paragraph):
                chunk = _norm(chunk)
                if len(chunk.split()) < 9 or len(chunk) > 2300:
                    continue
                if not source_passage_located(paper, chunk, page_no):
                    continue
                output.append({'id': f'section-{page_no}-{len(output)}', 'page_number': page_no,
                               'section': active_heading, 'section_type': active,
                               'text': chunk, 'context': chunk,
                               'source_type': 'Phase-1 PDF section paragraph'})
        for rawline in text.splitlines():
            line = rawline.strip()
            if not line:
                # Phase 1 deliberately places blank lines between *wrapped
                # physical lines* in several two-column journals. A blank
                # line alone must NOT split an unfinished original sentence.
                continue
            if re.match(r'^(?:scientific reports?|article in press|https?://(?:doi\.org|dx\.doi)|\u00a9 the author)',line,re.I):
                emit()
                continue  # nonresearch running header/footer
            inline=re.match(r'^(Abstract|Introduction|Methods|Results|Discussion|Conclusions?)\s+(.{30,})$',line,re.I)
            if inline and re.search(r'[.!?]',inline.group(2)):
                emit()
                active_heading=inline.group(1)
                active=_category(active_heading)
                headings.append(active_heading)
                group.append(inline.group(2))
                continue
            if _is_heading(line):
                emit()
                active_heading = line
                active = _category(line)
                headings.append(line)
                if active == 'backmatter':
                    # Preserve later author-affiliation pages for metadata but
                    # never treat references as experiment/result evidence.
                    break
                continue
            if active == 'backmatter':
                continue
            group.append(line)
        emit()
        if active == 'backmatter':
            break
    return output, headings


def document_profile(paper: dict, headings: list[str]) -> dict:
    """Derive study vocabulary FROM title, abstract, and observed headings."""
    first = str((paper.get('pages') or [{}])[0].get('cleaned_text') or '')
    abstract = re.split(r'\b(?:Introduction|Methods?)\b', first, maxsplit=1, flags=re.I)[0][-2000:]
    metadata = paper.get('metadata') or {}
    title = metadata.get('title') if isinstance(metadata, dict) else ''
    text = str(title or '') + ' ' + abstract + ' ' + ' '.join(headings)
    common = Counter(word.lower() for word in re.findall(r'[A-Za-z][A-Za-z\-]{3,}', text)
                     if word.lower() not in STOP and len(word) > 3)
    common = [word for word, _ in common.most_common(28)]
    genre = 'research study'
    heading_text = ' '.join(headings).lower()
    if re.search(r'\b(scenario|projection|forecast|simulation|portfolio)\b', heading_text):
        genre = 'scenario/modeling study'
    elif re.search(r'\b(experiment|benchmark|evaluation|ablation)\b', heading_text):
        genre = 'experimental evaluation'
    return {'study_type_candidate': genre, 'source_terminology': common,
            'observed_section_headings': headings[:80],
            'method': 'Unsupervised word frequencies and observed section headings; review required'}


FIELD_SECTION = {
    'Research Problem': ('abstract','introduction'),
    'Research Objectives and Contributions': ('objectives','abstract','introduction','methods'),
    'Methodology and Algorithms': ('methods',),
    'Experimental Setup': ('experiments','methods','data'),
    'Limitations': ('limitations',),
    'Future Work': ('future','discussion','limitations'),
}
FIELD_SIGNAL = {
    'Research Problem': re.compile(r'\b(?:challenge|problem|limited|difficult\w*|lack|need|gap|constraint|concern|hinder|barrier|struggle)\b', re.I),
    'Research Objectives and Contributions': re.compile(r'\b(?:aim|propos\w*|introduc\w*|develop\w*|contribut\w*|objective|framework|we (?:model|estimate|define)|this paper)\b', re.I),
    'Methodology and Algorithms': re.compile(r'\b(?:method\w*|model\w*|algorithm|framework|assessment|procedure|formul\w*|approach|technique|designed|cluster\w*|pipeline)\b', re.I),
    'Experimental Setup': re.compile(r'\b(?:configur\w*|setting\w*|simulat\w*|training|fine.tuning|train\w*|evalua\w*|dataset|scenario|sample|cluster\w*|parameters|implemented|database|study design|number of|portfolio|experiments?)\b', re.I),
    'Limitations': re.compile(r'\b(?:limitation\w*|uncertain\w*|oversimplif\w*|cannot|not include|not cover|omitt\w*|not perform|underestimat\w*|excluded|missing|limited|may\b|lack)\b', re.I),
    'Future Work': re.compile(r'\b(?:future|further|recommend\w*|should|could|intend|plan|improve\w*|next steps?)\b', re.I),
}


def _rank_field(items: list[dict], name: str, profile: dict, *, limit: int = 5) -> list[dict]:
    choices = []
    for item in items:
        section = item['section_type']
        if section in ('front','backmatter','background'):
            continue
        text = item['text']
        if len(text.split()) < 12 or len(text) > 1250:
            continue
        matched = bool(FIELD_SIGNAL[name].search(text))
        sections = FIELD_SECTION[name]
        if not matched and section not in sections[:1]:
            continue
        score = (14 if section == sections[0] else 9 if section in sections[1:] else 0)
        score += (5 if matched else 0)
        if CLAIM_CUE.search(text):  # paper-owned action is more valuable than general prose
            score += 2
        if name == 'Experimental Setup':
            if re.search(r'\b(?:sample|N\s*=|size|number|clusters?|settings?|parameters?|scenarios?|training|datasets?|simulat|class\w*|uses?)\b', text, re.I):
                score += 3
            if re.search(r'\b(?:figure \d+|fig\. \d+|to reveal the reasons)\b', text, re.I):
                score -= 7
        if name == 'Research Objectives and Contributions':
            if item['page_number'] <= 3:
                score += 3
            if 'we ' in text.lower() or 'our ' in text.lower():
                score += 2
        if name == 'Limitations':
            if re.search(r'\b(?:may|uncertain|not include|excluded|oversimplif|limited|omit)\b', text, re.I):
                score += 4
            if re.search(r'\b(?:oversimplif\w*|excluded|does not include|do not include|predefined|worse than|uncertainty due to|cannot account)\b', text, re.I):
                score += 5
        if name == 'Future Work':
            if re.search(r'\b(?:future|further|we (?:plan|intend)|research should)\b', text, re.I):
                score += 4
        domain_overlap = sum(1 for token in profile['source_terminology'][:14]
                             if len(token) >= 5 and re.search(r'\b'+re.escape(token)+r'\b', text, re.I))
        score += min(3, domain_overlap)
        if score < 7:
            continue
        choices.append((score, item))
    choices.sort(key=lambda x:(-x[0], x[1]['page_number']))
    found = []
    seen = set()
    used_sections = Counter()
    for _, item in choices:
        sig = normalized_source_text(item['text'])
        if any(sig in old or old in sig for old in seen):
            continue
        if used_sections[item['page_number']] >= 2 and len(found) >= 2:
            continue
        seen.add(sig)
        found.append(item)
        used_sections[item['page_number']] += 1
        if len(found) >= limit:
            break
    return found


def _numeric_findings(items: list[dict], max_items: int = 12) -> list[dict]:
    """Report original numbered RESULTS sentences, with separate source pages.

    This intentionally does not invent an interpretation or use an unrelated
    benchmark as the current authors' own result. Model/dataset/units remain in
    the original sentence for reviewers to check.
    """
    picks = []
    seen = set()
    for item in items:
        if item['section_type'] not in ('results','abstract','discussion'):
            continue
        # Extract complete numerical statements rather than a paragraph that
        # combines a result with a preceding unrelated disclaimer.
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\u2022])', item['text'])
        for sentence in sentences:
            text = _norm(sentence)
            if len(text.split()) < 9 or len(text)>850:
                continue
            if not (RESULT_CUE.search(text) and NUMERIC_CUE.search(text)):
                continue
            if not COMPLETE_END.search(text) or text[0].islower():
                continue
            if not source_passage_located({'pages':[{'page_number':item['page_number'],
                                                   'cleaned_text':item['text']}]},text,item['page_number']):
                continue
            sig=normalized_source_text(text)
            if sig in seen:continue
            seen.add(sig)
            score=12 if item['section_type']=='results' else 6
            score+=min(5,len(NUMERIC_CUE.findall(text)))
            score+=4 if re.search(r'\b(?:our|we|this (?:model|study|analysis)|the (?:results|findings))\b',text,re.I) else 0
            score+=5 if re.search(r'\b(?:factor of|fold|GWh|TWh|scenario|estimated|projected|modeling)\b',text,re.I) else 0
            if re.search(r'\b(?:prior studies|previous studies|reported by|aligns with the International|other studies)\b',text,re.I):score-=9
            record={'id':item['id']+f'-result-{len(picks)}',
                    'page_number':item['page_number'], 'text':text,
                    'source':'Original Results/Abstract claim', 'review_required':True}
            picks.append((score,record))
    picks.sort(key=lambda pair:(-pair[0],pair[1]['page_number']))
    return [e for _,e in picks[:max_items]]


def _candidate_data_sources(items: list[dict]) -> list[dict]:
    """Only label named data sources explicitly used by the authors."""
    result = {}
    source_rx = re.compile(r'\b([A-Z][A-Za-z0-9\-]{2,}(?:\s+(?:and|&|[A-Z][A-Za-z0-9\-]{2,})){0,3})\s+(?:databases?|datasets?|corpora|inventor(?:y|ies)|data sources?)\b')
    for item in items:
        txt=item['text']
        if item['section_type'] not in ('methods','data','experiments','results','introduction'):
            continue
        if not re.search(r'\b(?:we (?:used|use|rely|worked|obtained)|\b(?:database|dataset|corpus|inventory|data source)s?\b)',txt,re.I):
            continue
        for match in source_rx.finditer(txt):
            raw=match.group(1)
            for name in re.split(r'\s+and\s+|\s*&\s*',raw):
                name=name.strip()
                if len(name)<4 or name.lower() in ('the','our','data','various','several','prior'):
                    continue
                name=re.sub(r'^(?:The|A|An)\s+', '', name, flags=re.I).strip()
                if len(name)<4:continue
                result.setdefault(name,{'name':name,'pages':[],'evidence':[],'review_required':True})
                rec=result[name]
                if item['page_number'] not in rec['pages']: rec['pages'].append(item['page_number'])
                if len(rec['evidence'])<3:rec['evidence'].append({'page_number':item['page_number'],'text':txt})
    return list(result.values())[:20]


def _candidate_measures(items: list[dict]) -> list[dict]:
    result={}
    for item in items:
        txt=item['text']
        if item['section_type'] not in ('methods','data','experiments','results','metrics','abstract'):
            continue
        # Indicators/metrics must be described in the paper's own methods/results.
        if not re.search(r'\b(?:indicator|metric|criteria|measure|consumption|emission|depletion|performance|impact)\b',txt,re.I):
            continue
        for name,pat in MEASURES.items():
            if re.search(pat,txt,re.I):
                rec=result.setdefault(name,{'name':name,'pages':[],'evidence':[],'review_required':True})
                if item['page_number'] not in rec['pages']:rec['pages'].append(item['page_number'])
                if len(rec['evidence'])<3:rec['evidence'].append({'page_number':item['page_number'],'text':txt})
    return list(result.values())


def _trusted_meta(paper: dict) -> dict:
    """Accept explicit Phase-1 metadata as the authority; do NOT re-extract it."""
    candidates=(paper.get('metadata'),paper.get('paper_metadata'),paper.get('bibliographic_metadata'),paper)
    for candidate in candidates:
        if not isinstance(candidate,dict):continue
        title=_norm(candidate.get('title') or candidate.get('paper_title'))
        raw_authors=candidate.get('authors') or candidate.get('author_names')
        if isinstance(raw_authors,str):
            authors=[x.strip() for x in re.split(r'\s*[,;·]\s*',raw_authors) if x.strip()]
        elif isinstance(raw_authors,list):
            authors=[_norm(x.get('name') if isinstance(x,dict) else x) for x in raw_authors]
        else:authors=[]
        authors=[a for a in authors if a]
        if title and not title.lower().startswith(('not confidently','unknown','untitled')):
            return {'title':title,'authors':authors,'metadata_source':'Existing Phase 1 metadata'}
    return {}


def _first_page_meta_fallback(paper: dict) -> dict:
    """Only when Phase 1 JSON lacks structured metadata; uses its page text."""
    pages=paper.get('pages') or []
    if not pages:return {}
    lines=[x.strip() for x in str(pages[0].get('cleaned_text') or '').splitlines() if x.strip()]
    pre=[]
    for x in lines:
        # Publisher banners may be joined to a valid title by Phase-1 cleaning.
        x=re.sub(r'^\s*ARTICLE\s*\|\s*Article in Press\s*', '', x, flags=re.I).strip()
        if x.casefold().startswith('abstract'):
            break
        if re.search(r'^\s*(?:scientific reports?|article in press|article\s*\||arxiv|https?://|doi|received:|accepted:|\u00a9|research article)\b',x,re.I):
            continue
        pre.append(x)
    if not pre:return {}
    title_lines=[]
    authors=[]
    i=0
    while i<len(pre):
        s=pre[i]
        if '·' in s or re.search(r'\b(?:[A-ZÀ-Ö][a-zà-ö]+\s+[A-ZÀ-Ö][a-zà-ö]+)\s*,\s*(?:[A-ZÀ-Ö][a-zà-ö]+\s+)',s):
            break
        if len(s.split())>=4 or (title_lines and len(s.split())<=3 and len(s)<55):
            title_lines.append(s)
        elif title_lines:break
        i+=1
    if not title_lines:return {}
    title=_norm(' '.join(title_lines))
    for line in pre[i:i+4]:
        for name in re.split(r'\s*[·,;]\s*',line):
            name=re.sub(r'\d+$','',name).strip()
            if re.fullmatch(r"[A-ZÀ-Ö][a-zà-öA-Za-zÀ-ž'\-]+(?:\s+[A-ZÀ-Ö][a-zà-öA-Za-zÀ-ž'\-]+){1,3}",name):
                if name not in authors:authors.append(name)
    return {'title':title,'authors':authors,'metadata_source':'Phase 1 first-page text fallback (review required)'}


def enrich_general_phase2(extraction: dict, paper: dict) -> dict:
    """Improve gaps without changing the existing six-field extraction logic."""
    paragraphs,headings=page_section_passages(paper)
    profile=document_profile(paper,headings)
    structured=extraction.setdefault('structured',{})
    fields=extraction.setdefault('fields',{})
    info=extraction.setdefault('extracted_information',{})
    structured['document_profile']=profile
    structured['source_sections']=[{'heading':h} for h in headings]
    structured['section_retrieval_count']=len(paragraphs)

    metadata=_trusted_meta(paper)
    if not metadata:
        existing=extraction.get('metadata') or {}
        fallback=_first_page_meta_fallback(paper)
        # The older independent Phase-2 PDF typography path can return just
        # the last author in a multi-line byline. The first-page *Phase-1* text
        # is the authority when it identifies more explicit author names.
        if (fallback and (len(fallback.get('authors') or [])>len(existing.get('authors') or [])
                          or existing.get('title') in ('Not confidently identified','Unknown PDF'))):
            metadata=fallback
    if metadata:
        existing=extraction.setdefault('metadata',{})
        existing['title']=metadata['title']
        if metadata.get('authors'):
            existing['authors']=metadata['authors']
        existing['metadata_source']=metadata['metadata_source']

    for field in FIELD_SECTION:
        ranked=_rank_field(paragraphs,field,profile)
        original=list(fields.get(field) or [])
        if not ranked:
            continue
        # Prefer actual section evidence when previous ranking used an unrelated
        # sentence, while preserving valid existing evidence for paper types
        # already covered by the hybrid extractor.
        prior_quality=sum(1 for item in original if source_passage_located(paper,
            str(item.get('text') or ''),int(item.get('page_number') or 0)))
        original_top=original[0] if original else {}
        old_type=str(original_top.get('section_type') or '').lower()
        poor_original=(not original or prior_quality==0 or
                       (field=='Methodology and Algorithms' and old_type not in ('methods','methodology','model','experiments','abstract')) or
                       (field=='Experimental Setup' and old_type not in ('experiments','methods','data')) or
                       (field=='Limitations' and old_type not in ('limitations',)) or
                       (field in ('Limitations','Experimental Setup') and len(original)<2))
        candidates=(ranked+original) if poor_original else (original+ranked)
        selected=[]
        seen=set()
        for row in candidates:
            text=_norm(row.get('text'))
            number=int(row.get('page_number') or 0)
            signature=normalized_source_text(text)
            if not text or number<1 or not source_passage_located(paper,text,number):continue
            if any(signature in prev or prev in signature for prev in seen):continue
            seen.add(signature)
            selected.append(row)
            if len(selected)>=5:break
        if not selected:continue
        fields[field]=selected
        info[field]={'value':[x['text']+f" (PDF page {x['page_number']})" for x in selected],
                     'evidence_id':selected[0]['id'],'page_number':selected[0]['page_number'],
                     'status':'Section-linked original PDF evidence; AI explanation requires separate checks',
                     'review_required':True}

    # The existing source model uses conventional benchmark vocabulary. Add
    # *explicitly cited* data sources and metric candidates as a separate layer.
    data_sources=_candidate_data_sources(paragraphs)
    measures=_candidate_measures(paragraphs)
    # Avoid two different names for the same greenhouse-gas measurement.
    if any(x['name']=='Greenhouse gas emissions' for x in measures):
        measures=[x for x in measures if x['name']!='Carbon emissions']
    structured['data_sources']=data_sources
    structured['domain_measures']=measures
    if not (info.get('Datasets') or {}).get('value') and data_sources:
        info['Datasets']={'value':[x['name'] for x in data_sources],
            'page_number':data_sources[0]['pages'][0],
            'status':'Source-identified data sources (not necessarily ML datasets)',
            'review_required':True}
        fields['Datasets']=[{'id':f"data-{i}",'page_number':s['pages'][0],
                             'text':s['evidence'][0]['text']} for i,s in enumerate(data_sources)]
    if not (info.get('Evaluation Metrics') or {}).get('value') and measures:
        info['Evaluation Metrics']={'value':[x['name'] for x in measures],
            'page_number':measures[0]['pages'][0],
            'status':'Source-identified measurements/indicators requiring context review',
            'review_required':True}
        fields['Evaluation Metrics']=[{'id':f"measure-{i}",'page_number':s['pages'][0],
                                      'text':s['evidence'][0]['text']} for i,s in enumerate(measures)]

    existing_results=structured.get('prose_results') or []
    if len(existing_results)<2 or profile['study_type_candidate']=='scenario/modeling study':
        extras=_numeric_findings(paragraphs)
        # For scenario/modeling studies, prefer original findings from real
        # Results sections over pre-existing ML-focused lexical ranks.
        if profile['study_type_candidate']=='scenario/modeling study':
            old=existing_results
            existing_results=[]
            seen_extra={normalized_source_text(x['text']) for x in extras}
            for item in extras:
                existing_results.append(item)
            for item in old:
                page=int(item.get('page_number') or 0)
                txt=str(item.get('text') or '')
                if (len(existing_results)<12 and normalized_source_text(txt) not in seen_extra
                        and source_passage_located(paper,txt,page)):
                    existing_results.append(item)
            extras=[]
        seen={normalized_source_text(x.get('text')) for x in existing_results}
        for e in extras:
            if normalized_source_text(e['text']) not in seen:
                existing_results.append(e)
                seen.add(normalized_source_text(e['text']))
        structured['prose_results']=existing_results[:12]
        fields['Reported Results']=[{'id':e['id'],'page_number':e['page_number'],
             'text':e['text'],'context':e['text']} for e in existing_results[:12]]
        info['Reported Results']={'value':[e['text']+f" (PDF page {e['page_number']})" for e in existing_results[:12]] or None,
                                  'page_number':existing_results[0]['page_number'] if existing_results else None,
                                  'status':'Source numerical findings; verify scenario, metric and units',
                                  'review_required':True}
    return extraction
