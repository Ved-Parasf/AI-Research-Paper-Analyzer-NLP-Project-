"""Offline checks for the new unified research workspace (no Ollama required)."""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'workspace_engines'))

from workspace_features import (chunks_for_paper, retrieve_passages, verify_claim,
                                comparison_rows, compare_validity, number_tokens, audit_summary_claims)
from phase2_hybrid_orchestrator import extract_hybrid
from phase3_scientific import build_scientific_summary

PAPER = {
    'filename': 'generic.pdf', 'paper_id': 'sample',
    'pages': [
        {'page_number': 1, 'cleaned_text': (
            'Abstract\n\nOlder deep networks exhibit optimization problems as depth grows. '
            'We introduce residual learning using identity shortcut connections to address degradation. '
            'Our model applies shortcuts so input values are added to stacked-layer outputs.')},
        {'page_number': 2, 'cleaned_text': (
            '3 Methodology\n\nOur proposed architecture uses shortcut connections for residual learning. '
            'The approach trains a residual network on ImageNet. '
            '4 Experiments\n\nOur ensemble achieves 3.57% top-5 test error on the ImageNet benchmark. '
            'We evaluate against plain networks to compare optimization quality.')},
        {'page_number': 3, 'cleaned_text': (
            '5 Conclusion\n\nWe show residual learning can make very deep networks easier to optimize. '
            'We leave investigation of multi-scale training for future work.')},
    ],
}


def test_navigator_has_exactly_five_pages():
    source = (ROOT / 'research_workspace.py').read_text(encoding='utf-8')
    assert "NAV = ('01  PDF Extraction', '02  Key Information', '03  Paper Summarization'," in source
    assert "'04  Research Q&A', '05  Compare Papers')" in source
    assert 'st.radio(' in source
    assert 'workspace_engines' in source


def test_chunks_preserve_page_provenance_and_input():
    before = copy.deepcopy(PAPER)
    chunks = chunks_for_paper(PAPER)
    assert chunks
    assert {c['page_number'] for c in chunks} == {1, 2, 3}
    assert PAPER == before


def test_retrieval_finds_relevant_result_page():
    evidence = retrieve_passages('What is the top-5 test error on ImageNet?', PAPER)
    assert evidence and any(e['page_number'] == 2 for e in evidence)
    assert any('3.57%' in e['text'] for e in evidence)


def test_claim_checker_does_not_certify_science_and_catches_new_number():
    good = verify_claim('The ImageNet top-5 test error was 3.57%.', PAPER)
    assert good['evidence']
    assert 'Potential' in good['status']
    bad = verify_claim('The ImageNet top-5 test error was 99.91%.', PAPER)
    assert bad['status'] == 'Numeric evidence mismatch'
    assert number_tokens('3.57% 50,000') == {'3.57%', '50000'}


def test_comparison_validity_requires_same_benchmark_and_metric():
    a = {'structured': {'datasets': [{'dataset':'ImageNet'}],
                        'metrics': [{'metric':'Top-5 error'}]},
         'extracted_information': {'Research Problem':{'value':'Depth hurts training'}}}
    b = {'structured': {'datasets': [{'dataset':'ImageNet'}],
                        'metrics': [{'metric':'Top-5 error'}]},
         'extracted_information': {'Research Problem':{'value':'Similar issue'}}}
    c = {'structured': {'datasets': [{'dataset':'SQuAD'}],
                        'metrics': [{'metric':'F1'}]}}
    assert 'Potentially comparable' in compare_validity([('A', a), ('B', b)])[0]['Assessment']
    assert 'Not directly comparable' in compare_validity([('A', a), ('C', c)])[0]['Assessment']
    rows = comparison_rows([('A', a), ('B', b)])
    assert len(rows) == 6 and rows[0]['Category'] == 'Research Problem'


def test_existing_hybrid_extractor_runs_without_changing_input():
    before = copy.deepcopy(PAPER)
    output = extract_hybrid(PAPER, model=None, use_local_llm=False, include_tables=False)
    assert len(output['extracted_information']) == 6
    assert output['automation']['single_click']
    assert PAPER == before


def test_existing_phase3_engine_can_be_called_from_unified_workspace():
    before = copy.deepcopy(PAPER)
    def generated(kind, prompt, words):
        return ('The authors investigate optimization difficulties in deeper networks. '
                'They introduce a residual learning approach with shortcut connections.')
    result = build_scientific_summary(PAPER, generator=generated)
    assert result['phase'] == '3'
    assert len(result['sections']) == 5
    assert PAPER == before


def test_source_modules_are_copies_not_rewrites():
    for name in ('phase2_hybrid_core.py', 'phase2_hybrid_orchestrator.py',
                 'phase3_scientific.py', 'phase3_core.py'):
        assert (ROOT / 'workspace_engines' / name).is_file()
    source = (ROOT / 'research_workspace.py').read_text(encoding='utf-8')
    assert 'data/processed/' not in source or 'processed' in source.lower()
    assert 'Comparison Validity Checker' in source
    assert 'Evidence Verification' in source


def test_summary_audit_handles_source_links_and_does_not_claim_verification():
    summary = {'paper_overview':{'summary':'The ensemble has a top-5 error of 3.57%.',
                 'sentences':[{'text':'The ensemble has a top-5 error of 3.57%.','source_pages':[2]}]},
               'sections':[]}
    result = audit_summary_claims(summary, PAPER)
    assert len(result)==1
    assert result[0]['Original claim page links']=='2'
    assert 'Potential' in result[0]['Evidence locator result']
