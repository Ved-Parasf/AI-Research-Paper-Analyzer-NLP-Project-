"""End-to-end adapters tested with fake Gemini replies. No network or API key."""
import copy
import json
import sys
from pathlib import Path
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'workspace_engines'))
from workspace_gemini import (GeminiClient, GeminiError, apply_gemini_interpretations,
                              answer_with_gemini, phase2_index, summary_generator)
from phase2_hybrid_orchestrator import extract_hybrid
from phase3_scientific import build_scientific_summary
from test_workspace import PAPER


class MockResponse:
    def __init__(self, payload):
        self.payload=payload
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self): return json.dumps(self.payload).encode()


def test_gemini_transport_uses_only_selected_text_and_hides_key_from_body():
    seen = {}
    def fake_urlopen(request, timeout):
        seen['url']=request.full_url
        seen['headers']=request.headers
        seen['body']=json.loads(request.data)
        return MockResponse({'candidates':[{'content':{'parts':[{'text':'A summary.'}]}}]})
    client=GeminiClient('my-private-key', transport=fake_urlopen)
    assert client.generate('Scientific passage') == 'A summary.'
    assert client.model in seen['url']
    assert seen['headers']['X-goog-api-key']=='my-private-key'
    assert 'my-private-key' not in json.dumps(seen['body'])
    assert seen['body']['contents'][0]['parts'][0]['text']=='Scientific passage'


def test_json_response_and_missing_key():
    with pytest.raises(GeminiError):
        GeminiClient('')
    def fake(request, timeout):
        assert json.loads(request.data)['generationConfig']['responseMimeType']=='application/json'
        return MockResponse({'candidates':[{'content':{'parts':[{'text':'{"fields": {}}'}]}}]})
    result=GeminiClient('test',transport=fake).generate('Research extract',as_json=True)
    assert result=={'fields':{}}


def test_429_is_explained_without_secret():
    def limit(req,timeout):
        raise HTTPError(req.full_url, 429, 'Too Many Requests', None, None)
    with pytest.raises(GeminiError, match='quota') as exc:
        GeminiClient('private-key',transport=limit).generate('Paper text')
    assert 'private-key' not in str(exc.value)


def test_phase2_one_batch_and_no_unvalidated_numeric_promotion():
    paper=copy.deepcopy(PAPER)
    result=extract_hybrid(paper,include_tables=False,use_local_llm=False)
    source_fields=result['fields']
    problem=source_fields['Research Problem'][0]
    method=source_fields['Methodology and Algorithms'][0]
    limitation=source_fields['Limitations'][0]
    result_evidence=source_fields['Reported Results'][0]
    calls=[]
    class FakeGemini:
        model='gemini-2.5-flash'
        def generate(self,prompt,**kwargs):
            calls.append((prompt,kwargs))
            return {'fields':{
                'Research Problem': {'answer':'The research addresses optimization problems in deep networks.',
                                     'evidence_id':problem['id'],'quote':problem['text']},
                'Methodology and Algorithms': {'answer':'The authors introduce residual learning with shortcuts.',
                                               'evidence_id':method['id'],'quote':method['text']},
                'Reported Results': {'answer':'The paper reports 99.91% accuracy on ImageNet.',
                                    'evidence_id':result_evidence['id'],'quote':result_evidence['text']},
                'Limitations': {'answer':'The authors leave investigation of multi-scale training for future work.',
                                'evidence_id':limitation['id'],'quote':limitation['text']},
            }}
    before_method=copy.deepcopy(result['extracted_information']['Methodology and Algorithms'])
    before_results=copy.deepcopy(result['extracted_information']['Reported Results'])
    apply_gemini_interpretations(result, FakeGemini())
    assert len(calls)==1 and calls[0][1]['as_json']
    assert result['gemini']['model']=='gemini-2.5-flash'
    assert result['extracted_information']['Methodology and Algorithms']==before_method
    assert result['extracted_information']['Reported Results']==before_results
    assert result['gemini']['interpretations']['Reported Results']['answer'] is None
    assert paper==PAPER


def test_phase3_generator_gets_phase2_source_index_and_existing_guard():
    paper=copy.deepcopy(PAPER)
    extracted=extract_hybrid(paper,use_local_llm=False,include_tables=False)
    prompts=[]
    class FakeGemini:
        model='gemini-2.5-flash'
        def generate(self,prompt,**kwargs):
            prompts.append(prompt)
            # deliberately invented number must be rejected by unmodified v10 guard
            if 'KEY RESULTS' in prompt:
                return 'The proposed network achieves 99.91% top-5 error on ImageNet.'
            return ('The authors investigate optimization problems in deeper networks. '
                    'They introduce residual learning using shortcut connections.')
    cb=summary_generator(FakeGemini(),phase2=extracted)
    output=build_scientific_summary(paper,generator=cb,model='gemini-2.5-flash')
    assert len(prompts)>=5
    assert any('PHASE-2 SOURCE INDEX' in p for p in prompts)
    assert '99.91%' not in output['full_summary']
    assert paper==PAPER


def test_question_answering_runs_without_ollama():
    class FakeGemini:
        def generate(self,prompt,**kwargs):
            assert 'ORIGINAL PDF EVIDENCE:' in prompt
            return 'The authors use residual learning with shortcuts (p. 1).'
    answer=answer_with_gemini('What is the main research contribution?',PAPER,FakeGemini())
    assert 'residual' in answer['answer']
    assert answer['evidence']
    assert 'source review required' in answer['status'].lower()


def test_original_premium_ui_retained_and_ollama_unused():
    app=(ROOT/'research_workspace.py').read_text()
    assert "st.number_input('Page number'" in app
    assert 'PaperLens' in app
    assert 'render_reader(' in app and 'render_identity_card(' in app
    assert 'use_local_llm=False' in app
    assert 'check_ollama()' not in app
    assert "get_gemini_key()" in app
