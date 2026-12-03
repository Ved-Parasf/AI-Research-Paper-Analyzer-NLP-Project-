"""Regression checks for the environmental study and general Phase-1 metadata reuse."""
import copy
import pathlib
import re
import sys

ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'workspace_engines'))
from workspace_phase2_general import enrich_general_phase2, page_section_passages, _trusted_meta
from workspace_phase2_presentation import source_passage_located


def synthetic_paper():
    return {'metadata': {'title': 'An example observational paper', 'authors': ['Dr A', 'Dr B']},
            'pages':[
                {'page_number':1, 'cleaned_text': 'Abstract\n\nThis paper proposes a method to estimate annual environmental impacts. The method evaluates electricity consumption and greenhouse gas emissions.\n\nIntroduction\n\nLimited transparency makes environmental analysis difficult.'},
                {'page_number':2, 'cleaned_text': 'Methods\n\nOverall methodology\n\nWe propose four models and use the Delta and Omega databases to evaluate emissions. We generate 192 clusters for scenario modeling.\n\nExperimental setup\n\nWe simulate multiple deployment scenarios using different numbers of users and computational resources.'},
                {'page_number':3, 'cleaned_text': 'Results\n\nUnder a high adoption scenario, electricity consumption could rise by a factor of 24.4. We project an 18.6% increase in greenhouse gas emissions under the same scenario.\n\nLimits of the methodology\n\nOur predefined use-case clusters may oversimplify nuanced applications and the model excludes pre-training impacts.'},
                {'page_number':4, 'cleaned_text': 'Future works\n\nFuture research should address pre-training impacts and improve the forecasting of electricity grids.\n\nReferences\n\nUnrelated study says consumption increases by a factor of 500.'},
            ]}


def base():
    return {'metadata': {'title':'Not confidently identified','authors':[]},
            'fields':{'Research Problem':[], 'Methodology and Algorithms':[], 'Limitations':[], 'Reported Results':[]},
            'extracted_information':{},'structured':{'prose_results':[]}}


def test_reuses_phase1_metadata_without_reextracting():
    p=synthetic_paper()
    o=enrich_general_phase2(base(),p)
    assert o['metadata']['title']==p['metadata']['title']
    assert o['metadata']['authors']==p['metadata']['authors']


def test_general_section_retrieval_and_evidence_pages():
    p=synthetic_paper()
    o=enrich_general_phase2(base(),p)
    assert o['structured']['document_profile']['observed_section_headings']
    for name in ('Research Problem','Research Objectives and Contributions','Methodology and Algorithms','Experimental Setup','Limitations','Future Work'):
        rows=o['fields'][name]
        assert rows, name
        assert all(source_passage_located(p,x['text'],x['page_number']) for x in rows),name
    assert any('oversimplify' in x['text'] for x in o['fields']['Limitations'])
    assert not any('Unrelated study' in x['text'] for x in o['fields']['Reported Results'])


def test_reported_results_metrics_and_sources_are_found():
    o=enrich_general_phase2(base(),synthetic_paper())
    assert any('24.4' in x['text'] for x in o['structured']['prose_results'])
    assert any(m['name']=='Electricity consumption' for m in o['structured']['domain_measures'])
    assert any(m['name']=='Greenhouse gas emissions' for m in o['structured']['domain_measures'])
    assert o['structured']['data_sources']


def test_does_not_replace_existing_numerical_result_extraction():
    o=base();o['structured']['prose_results']=[{'text':'On the evaluation set, we achieved 93.2% F1.', 'page_number':3},{'text':'On the validation set, we achieved 91.8% F1.', 'page_number':3}]
    x=enrich_general_phase2(o,synthetic_paper())
    assert len(x['structured']['prose_results'])==2


def test_phase1_inline_abstract_and_multiline_journal_authors():
    from workspace_phase2_general import _first_page_meta_fallback
    first=('Scientific Reports\n\nARTICLE | Article in Press\n\n'
           'Exploring the scaling impacts of AI on the environment\n\n'
           'Clément Desroches · Martin Chauvin · Louis Ladan · Caroline Vateau · Simon Gosset · Philippe Cordier\n\n'
           'Abstract The study estimates model impacts. The projected impact could rise by a factor of 24.4.\n\n'
           'Introduction\n\nThe growth presents a sustainability concern.')
    paper={'pages':[{'page_number':1,'cleaned_text':first}]}
    meta=_first_page_meta_fallback(paper)
    assert meta['title']=='Exploring the scaling impacts of AI on the environment'
    assert len(meta['authors'])==6
    sections,headers=page_section_passages(paper)
    assert 'Abstract' in headers
    assert any(x['section_type']=='abstract' for x in sections)


def test_prefer_complete_bylines_over_partial_phase2_metadata():
    from workspace_phase2_general import _first_page_meta_fallback
    paper=synthetic_paper()
    del paper['metadata']
    paper['pages'][0]['cleaned_text'] = ('Scientific Reports\n\nA general study on technology and ecology\n\n'
        'Alice Winters · Berta Campos · Carol Evans\n\nAbstract The experiment investigates the impact. '
        'The participants were selected from a representative population.\n\nIntroduction\n\n'
        'The study addresses an important problem.')
    x=base()
    x['metadata']={'title':'A general study on technology','authors':['Carol Evans']}
    enrich_general_phase2(x,paper)
    assert x['metadata']['authors']==['Alice Winters','Berta Campos','Carol Evans']
