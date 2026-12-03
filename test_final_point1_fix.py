"""Targeted, offline tests for the last Phase-2 Point-1 fixes.

Snippets are from reported ResNet/BERT issues, represented as synthetic Phase-1
pages. They do not claim to validate live Qwen or every PDF layout.
"""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'workspace_engines'))

from workspace_phase2_enrichment import (expand_phase2_fields, _extract_equations,
                                         _valid_new_field_passages)
from workspace_open_models import _qwen_explanation_verdict, _qwen_source_excerpt
from workspace_phase2_presentation import checked_ai_explanation, source_passage_located


P1 = ('Abstract\n\nWe present a residual learning framework to ease the training of networks '
      'that are substantially deeper than those used previously. '
      'We explicitly reformulate the layers as learning residual functions with reference '
      'to the layer inputs, instead of learning unreferenced functions. '
      'When deeper networks are able to start converging, a degradation problem has been exposed.')
P3 = ('3. Deep Residual Learning\n\nInstead of hoping each few stacked layers directly fit a desired '
      'underlying mapping, we explicitly let these layers fit a residual mapping. '
      'We evaluate our method on the ImageNet 2012 classification dataset that consists of 1000 classes. '
      + ('Mathematical background with many words explaining the connection to deep learning. ' * 12) +
      'Formally, these layers fit another mapping of F(x) := H(x) − x. '
      'The original mapping is recast into F(x)+x.\n\ny = F(x, {Wi }) + x.\n'
      'The dimensions must match; in this case we use y = F(x, {Wi }) + Ws x.')
P5 = ('4. Experiments\n\nTo reveal the reasons, in Fig. 4 we compare their training/validation '
      'errors during the training procedure. '
      'We train the network on ImageNet for 90 epochs with a batch size of 64. '
      'The 34-layer plain net has higher training error throughout the whole training procedure.')
P8 = ('4.2 CIFAR-10 and Analysis\n\nThe testing result of this 1202-layer network '
      'is worse than that of our 110-layer network, although both have similar training error. '
      'We argue that this is because of overfitting. '
      'In this paper, we use no maxout/dropout and just simply impose regularization '
      'via deep and thin architectures by design. '
      'Combining with stronger regularization may improve results, which we will study in the future.')
P10 = ('A. Object Detection Baselines\n\nWe train the COCO models with an 8-GPU implementation, '
       'and thus the RPN step has a mini-batch size of 8 images. '
       'In our current implementation, we have performed multi-scale testing following '
       'previous work; we have not performed multi-scale training because of limited time.')

PAPER = {'filename':'1512.03385v1.pdf', 'pages': [
    {'page_number':1,'cleaned_text':P1},
    {'page_number':3,'cleaned_text':P3},
    {'page_number':5,'cleaned_text':P5},
    {'page_number':8,'cleaned_text':P8},
    {'page_number':10,'cleaned_text':P10},
]}


def base_output():
    method = 'We explicitly reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions.'
    limit = 'In our current implementation, we have performed multi-scale testing following previous work; we have not performed multi-scale training because of limited time.'
    return {'fields': {
        'Methodology and Algorithms': [{'id':'m1','text':method,'page_number':1,'context':method}],
        'Research Problem': [],
        'Limitations': [{'id':'l1','text':limit,'page_number':10,'context':limit}],
    }, 'extracted_information': {'Limitations':{'value':[limit + ' (PDF page 10)'], 'page_number':10}},
    'structured':{}}


def test_long_paragraph_equation_and_projection_are_complete():
    equations = _extract_equations(PAPER)
    assert any(e['equation'] == 'F(x) := H(x) − x' and e['page_number'] == 3 for e in equations)
    assert any('y = F(x, {Wi }) + Ws x' == e['equation'] for e in equations)
    assert any('y = F(x, {Wi }) + x' == e['equation'] for e in equations)
    assert all(e['equation'] != 'y = F(x, {Wi })' for e in equations)


def test_expansion_recovers_objectives_and_relevant_experimental_setup():
    original=copy.deepcopy(base_output())
    result = expand_phase2_fields(original, PAPER)
    objectives = result['fields']['Research Objectives and Contributions']
    assert objectives, 'Do not render a blank heading when original objective evidence exists'
    assert all(source_passage_located(PAPER, t['text'], t['page_number']) for t in objectives)
    exp = result['fields']['Experimental Setup']
    assert exp and any('ImageNet' in x['text'] or 'batch size' in x['text'] for x in exp)
    assert not any('To reveal the reasons' in x['text'] or 'has higher training error' in x['text'] for x in exp)
    assert 'F(x) := H(x) − x' in [e['equation'] for e in result['structured']['equation_candidates']]


def test_limitations_augment_one_page_with_other_literal_caveats():
    result=expand_phase2_fields(base_output(),PAPER)
    sources=result['fields']['Limitations']
    assert {x['page_number'] for x in sources} >= {8,10}
    assert any('worse than' in x['text'] for x in sources)
    assert any('multi-scale training' in x['text'] for x in sources)


def test_reversed_comparison_is_not_accepted_as_qwen_fact():
    evidence = 'The testing result of this 1202-layer network is worse than that of our 110-layer network, although both have similar training error.'
    source={'id':'p8','page_number':8,'text':evidence, 'context':evidence}
    draft='The 1202-layer ResNet outperformed the 110-layer network, despite their similar training errors.'
    verdict=_qwen_explanation_verdict('Limitations',draft,[source])
    assert verdict['answer'] is None
    assert 'comparison' in verdict['status'].lower()


def test_no_false_display_rejection_from_unquoted_context_numbers():
    quote='We evaluate our method on the ImageNet 2012 classification dataset that consists of 1000 classes.'
    source={'id':'exp','page_number':3,'text':quote, 'context':quote + ' Extra: 99.9% not in quote.'}
    assert _qwen_source_excerpt(source)==quote
    draft='The authors evaluate the proposed method using ImageNet 2012, which contains 1000 classes.'
    verdict=_qwen_explanation_verdict('Experimental Setup', draft,[source])
    assert verdict['answer']
    extraction={'open_model':{'interpretations':{'Experimental Setup':verdict}}}
    assert checked_ai_explanation('Experimental Setup', extraction, PAPER)


def test_broken_experimental_fragments_are_never_promoted():
    q='We train the COCO models with an 8-GPU implementation, and thus the RPN step has a mini-batch size of'
    candidates=[{'text':q, 'page_number':10}]
    assert not _valid_new_field_passages(candidates,'Experimental Setup',PAPER)
