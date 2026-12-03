"""No GPU, network, secret, model weights or paid API required."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'workspace_engines'))

from workspace_open_models import (RemoteModelClient, RemoteModelError, RemoteBGEEncoder,
                                   apply_open_model_interpretations,
                                   qwen_summary_generator, classify_source_evidence)
from phase2_hybrid_orchestrator import extract_hybrid
from phase3_scientific import build_scientific_summary
from test_workspace import PAPER


class FakeCloud:
    def __init__(self, *args, **kwargs):
        assert kwargs.get('auth') == ('private-user', 'long-private-password')
        self.calls = []

    def predict(self, *args, api_name):
        self.calls.append((api_name, args))
        if api_name == '/status':
            return json.dumps({'generation_model':'Qwen/Qwen3-8B',
                               'generation_ready':True,'bge_ready':True,'scibert_ready':True})
        if api_name == '/embed':
            return json.dumps([[float(i+1), float(i+2)] for i,_ in enumerate(json.loads(args[0]))])
        if api_name == '/classify':
            return json.dumps([{'label':'Research Problem','confidence':0.67}
                               for _ in json.loads(args[0])])
        if api_name == '/generate':
            if 'Return a JSON object' in args[0]:
                return '{"fields":{"Reported Results":{"answer":"Invented 99.91% accuracy","evidence_id":"n/a","quote":"This quotation is absent"}}}'
            return 'The authors introduce residual learning using shortcut connections.'
        raise AssertionError(api_name)


def make_client():
    return RemoteModelClient('https://example.gradio.live','private-user',
                             'long-private-password',client_factory=FakeCloud)


def test_remote_client_auth_status_generate_json_and_secret_not_logged():
    client=make_client()
    status=client.status()
    assert status['generation_ready']
    assert client.model=='Qwen/Qwen3-8B'
    assert client.generate('Explain the method').startswith('The authors')
    assert client.generate('Return a JSON object',as_json=True)['fields']
    assert 'long-private-password' not in repr(client)
    with pytest.raises(RemoteModelError):
        RemoteModelClient('http://localhost:7860','user','password')


def test_bge_remote_encoder_and_classification():
    client=make_client()
    encoded=RemoteBGEEncoder(client).encode(['method','results'],normalize_embeddings=True)
    assert encoded.shape==(2,2)
    assert np.allclose(np.linalg.norm(encoded,axis=1),[1,1])
    assert client.classify(['Some passage'])[0]['label']=='Research Problem'


def test_phase2_source_results_do_not_get_overwritten_by_remote_model():
    source=extract_hybrid(PAPER,include_tables=False,use_local_llm=False)
    original=json.dumps(source['extracted_information'],sort_keys=True)
    result=apply_open_model_interpretations(source,make_client())
    assert result['open_model']['provider'].startswith('Your open-weight')
    assert result['open_model']['interpretations']['Reported Results']['answer'] is None
    assert json.dumps(result['extracted_information'],sort_keys=True)==original
    assert 'gemini' not in result


def test_classifier_is_supplemental_and_not_promoted():
    extracted=extract_hybrid(PAPER,include_tables=False,use_local_llm=False)
    previous=json.dumps(extracted['extracted_information'],sort_keys=True)
    result=classify_source_evidence(extracted,make_client(),max_passages=3)
    assert result['predictions']
    assert result['predictions'][0]['label']=='Research Problem'
    assert json.dumps(extracted['extracted_information'],sort_keys=True)==previous


def test_phase3_original_guard_rejects_invented_results():
    class Fabricator:
        model='Qwen/Qwen3-8B'
        def generate(self, prompt, **kwargs):
            if 'KEY RESULTS' in prompt:
                return 'A network achieves 99.91% accuracy on a made-up benchmark.'
            return 'The authors introduce residual learning with shortcut connections to ease deep network optimization.'
    cb=qwen_summary_generator(Fabricator())
    result=build_scientific_summary(PAPER,generator=cb,model='Qwen/Qwen3-8B')
    assert '99.91%' not in result.get('full_summary','')


def test_notebook_code_compiles_and_is_real_unexecuted_code():
    notebooks=list((ROOT/'cloud').glob('*.ipynb')) + list((ROOT/'training').glob('*.ipynb'))
    assert len(notebooks)==3
    for path in notebooks:
        notebook=json.loads(path.read_text())
        assert notebook['nbformat']==4
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                src=cell['source']
                if src.startswith('!'):
                    continue
                compile(src,str(path),'exec')


def test_prev_premium_ui_and_training_not_faked():
    ui=(ROOT/'research_workspace.py').read_text()
    assert 'st.number_input(\'Page number\'' in ui
    assert 'render_reader(' in ui and 'render_identity_card(' in ui
    assert "'Your Qwen model (remote GPU)'" in ui
    assert "bool(report.get('scibert_ready'))" in ui  # reports real remote status
    assert not any((ROOT/'training').glob('*.safetensors'))
