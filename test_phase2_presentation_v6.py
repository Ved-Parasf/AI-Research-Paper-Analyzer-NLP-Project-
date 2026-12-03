"""Offline Phase-2 formatting / provenance regressions. No cloud account needed."""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'workspace_engines'))

from workspace_phase2_presentation import (checked_ai_explanation, source_lines,
                                           normalized_source_text, source_passage_located)
from phase2_hybrid_orchestrator import extract_hybrid
from test_workspace import PAPER


def test_resnet_style_method_equation_and_pdf_pages_preserved():
    paper = {'pages': [
        {'page_number': 1, 'cleaned_text': 'We propose residual connections.'},
        {'page_number': 3, 'cleaned_text':
            'We explicitly let these layers approximate a residual function F(x) := H(x) −x.'},
    ]}
    extraction = {'extracted_information': {
        'Methodology and Algorithms': {
            'value': 'We propose residual connections. (PDF page 1)\n\n'
                     'We explicitly let these layers approximate a residual function F(x) := H(x) −x. (PDF page 3)',
            'page_number': 1,
        },
    }}
    lines = source_lines('Methodology and Algorithms', extraction, paper)
    assert len(lines) == 2
    assert [l['page_number'] for l in lines] == [1, 3]
    assert all(l['source_located'] for l in lines)
    assert 'F(x) := H(x) −x' in lines[1]['text']
    assert 'PDF page' not in lines[1]['text']


def test_multiple_numerical_results_stay_separate_and_provenance_checked():
    paper = {'pages': [
        {'page_number': 1, 'cleaned_text': 'An ensemble reaches 3.57% top-5 error on the ImageNet test set.'},
        {'page_number': 7, 'cleaned_text': 'Single-model top-5 validation error is 4.49% for ResNet-152.'},
    ]}
    extraction = {
        'extracted_information': {'Reported Results': {'value': ['invalid merged result']}},
        'structured': {'prose_results': [
            {'text': 'An ensemble reaches 3.57% top-5 error on the ImageNet test set.', 'page_number': 1},
            {'text': 'Single-model top-5 validation error is 4.49% for ResNet-152.', 'page_number': 7},
        ]},
    }
    original = copy.deepcopy(extraction)
    lines = source_lines('Reported Results', extraction, paper)
    assert len(lines) == 2
    assert lines[0]['page_number'] == 1 and lines[1]['page_number'] == 7
    assert all(line['source_located'] for line in lines)
    assert '4.49%' not in lines[0]['text'] and '3.57%' not in lines[1]['text']
    assert extraction == original


def test_no_wrong_page_and_no_invented_numeric_interpretation():
    paper = {'pages': [{'page_number': 2, 'cleaned_text':
        'Our 152-layer ResNet has a single-model top-5 validation error of 4.49%.'}]}
    extraction = {'open_model': {'interpretations': {
        'Reported Results': {'answer':'The model achieved 99.91% validation accuracy.',
                             'quote':'Our 152-layer ResNet has a single-model top-5 validation error of 4.49%.',
                             'page_number': 2, 'quote_matched': True,
                             'field_relevance_checks_passed': True}}}}
    assert checked_ai_explanation('Reported Results', extraction, paper) is None
    extraction['open_model']['interpretations']['Reported Results']['answer'] = 'The 152-layer ResNet achieved 4.49% top-5 validation error.'
    assert checked_ai_explanation('Reported Results', extraction, paper)
    extraction['open_model']['interpretations']['Reported Results']['page_number'] = 1
    assert checked_ai_explanation('Reported Results', extraction, paper) is None


def test_ligatures_and_source_fallback_for_saved_results():
    assert normalized_source_text('ﬁrst residual F(x) − x') == normalized_source_text('first residual F(x) - x')
    paper = {'pages': [{'page_number': 2, 'cleaned_text': 'The residual network makes training easier.'}]}
    assert source_passage_located(paper, 'The residual network makes training easier.', 2)
    assert not source_passage_located(paper, 'The residual network makes training easier.', 9)
    output = extract_hybrid(PAPER, model=None, use_local_llm=False, include_tables=False)
    assert source_lines('Reported Results', output, PAPER)
    assert source_lines('Methodology and Algorithms', output, PAPER)
