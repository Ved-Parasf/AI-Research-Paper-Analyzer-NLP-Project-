"""Point 2 dataset converter + richer Phase 2 output defaults. No network/GPU used."""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'training'))

import prepare_csabstruct as prep
from workspace_open_models import apply_open_model_interpretations


def _raw(records):
    return ('\n'.join(json.dumps(row) for row in records) + '\n').encode('utf-8')


def test_converter_uses_actual_label_fields_and_keeps_abstract_groups():
    blob = _raw([
        {'abstract_id': 0, 'sentences': ['Research background.', 'Our goal is a new method.'],
         'labels': ['background', 'objective'], 'confs': [0.8, 0.6]},
        {'abstract_id': 0, 'sentences': ['The model performs well.'],
         'labels': ['result'], 'confs': [0.9]},
    ])
    rows, papers = prep.convert_jsonl(blob, 'train')
    assert papers == 2
    assert [r['label'] for r in rows] == ['Background', 'Objective', 'Result']
    assert rows[0]['paper_id'] == rows[1]['paper_id']
    assert rows[0]['paper_id'] != rows[2]['paper_id']
    assert rows[0]['confidence'] == 0.8
    assert all(r['split'] == 'train' for r in rows)
    assert all(r['source_abstract_id'] == 0 for r in rows)


def test_converter_does_not_invent_missing_labels():
    with pytest.raises(ValueError, match='unknown'):
        prep.convert_jsonl(_raw([{'sentences': ['Text'], 'labels': ['Limitations']}]), 'train')
    with pytest.raises(ValueError, match='lengths differ'):
        prep.convert_jsonl(_raw([{'sentences': ['A', 'B'], 'labels': ['method']}]), 'train')


def test_real_source_offline_fixture_produces_all_csvs(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    for split, source_file in prep.SOURCE_SPLITS.items():
        sample = [{'abstract_id': 0, 'sentences': [f'{split} abstract method.', 'A verified result.'],
                   'labels': ['method', 'result'], 'confs': [0.6, 0.7]}]
        (raw / source_file).write_bytes(_raw(sample))
    manifest = prep.prepare(tmp_path, allow_network=False)
    assert manifest['total_abstracts'] == 3
    assert manifest['total_labeled_sentences'] == 6
    assert manifest['training_status'].startswith('NOT TRAINED')
    with (tmp_path / 'paperlens_labels.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert {r['split'] for r in rows} == {'train', 'validation', 'test'}
    assert len({r['paper_id'] for r in rows}) == 3
    assert set(r['label'] for r in rows) == {'Method', 'Result'}
    assert (tmp_path / 'dataset_manifest.json').exists()


def test_phase2_explanations_have_larger_per_field_budgets():
    class StubClient:
        model = 'Qwen/Qwen3-8B'
        def __init__(self):
            self.calls = []
        def generate(self, prompt, **kwargs):
            self.calls.append((prompt, kwargs))
            return 'The authors describe an experiment using machine-learning models and relevant datasets.'
    source = {'fields': {}, 'extracted_information': {}}
    for name in ('Research Problem', 'Research Objectives and Contributions',
                 'Methodology and Algorithms', 'Experimental Setup', 'Limitations', 'Future Work'):
        source['fields'][name] = [{'page_number': 1, 'id': f'evidence_{name}',
                                   'text': 'The authors describe experiments using machine-learning models and relevant datasets.'}]
    client=StubClient()
    apply_open_model_interpretations(source, client)
    assert len(client.calls) == 6
    for prompt, opts in client.calls:
        assert '100-150 words' in prompt
        assert opts['max_tokens'] >= 400
        assert opts['temperature'] == 0.2
    assert all('PaperLens' not in prompt or isinstance(prompt, str) for prompt, _ in client.calls)


def test_scibert_training_notebook_preserves_five_source_labels_and_official_splits():
    notebook = json.loads((ROOT/'training'/'02_train_scibert_kaggle.ipynb').read_text())
    cell2 = notebook['cells'][2]['source']
    cell3 = notebook['cells'][3]['source']
    assert "LABELS=['Background', 'Objective', 'Method', 'Result', 'Other']" in cell2
    assert "frame['split']=='validation'" in cell3
    assert "frame['split']=='test'" in cell3
