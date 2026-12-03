"""Download and prepare the *real* CSAbstruct annotations for future SciBERT training.

Point 2 only: this script does NOT train a model, invent labels, or alter PaperLens.
Public source: allenai/sequential_sentence_classification (Apache-2.0).
Run: python training/prepare_csabstruct.py
Requires internet when the raw dataset files have not already been downloaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

SOURCE_BASE = (
    'https://raw.githubusercontent.com/allenai/'
    'sequential_sentence_classification/master/data/CSAbstruct'
)
SOURCE_SPLITS = {'train': 'train.jsonl', 'validation': 'dev.jsonl', 'test': 'test.jsonl'}
LABEL_MAP = {
    'background': 'Background',
    'objective': 'Objective',
    'method': 'Method',
    'result': 'Result',
    'other': 'Other',
}
FIELDS = [
    'paper_id', 'text', 'label', 'split', 'sentence_index',
    'confidence', 'source_abstract_id', 'original_label', 'source_dataset',
]
ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / 'datasets' / 'csabstruct'


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_source(split: str, dest: Path, *, allow_network: bool = True) -> bytes:
    filename = SOURCE_SPLITS[split]
    path = dest / 'raw' / filename
    if path.is_file():
        return path.read_bytes()
    if not allow_network:
        raise FileNotFoundError(f'Missing source file: {path}')
    url = f'{SOURCE_BASE}/{filename}'
    request = Request(url, headers={'User-Agent': 'PaperLens-Research-Dataset-Prep/1.0'})
    try:
        with urlopen(request, timeout=40) as response:
            content = response.read()
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(
            f'Could not download {filename} from the official AllenAI repository. '
            'Check your internet connection and retry. '
            f'Source: {url}. Error: {exc}'
        ) from exc
    if not content.strip():
        raise ValueError(f'Empty downloaded dataset: {url}')
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + '.partial')
    part.write_bytes(content)
    part.replace(path)
    return content


def convert_jsonl(raw: bytes, split: str) -> tuple[list[dict], int]:
    rows = []
    abstract_count = 0
    for index, line in enumerate(raw.decode('utf-8-sig').splitlines()):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f'{split}: invalid JSON in record {index+1}') from exc
        sentences = record.get('sentences')
        labels = record.get('labels')
        confidence = record.get('confs', [])
        if not isinstance(sentences, list) or not isinstance(labels, list):
            raise ValueError(f'{split}: missing sentences/labels for record {index+1}')
        if len(sentences) != len(labels):
            raise ValueError(f'{split}: sentence-label lengths differ for record {index+1}')
        if confidence and len(confidence) != len(sentences):
            raise ValueError(f'{split}: confidence lengths differ for record {index+1}')
        # NOTE: source abstract_id may be 0 for every entry. The original
        # dataset row index plus its official split provides unique paper IDs.
        paper_id = f'csabstruct_{split}_{abstract_count:05d}'
        abstract_count += 1
        for sentence_index, (sentence, original_label) in enumerate(zip(sentences, labels)):
            if not isinstance(sentence, str) or not sentence.strip():
                raise ValueError(f'{split}: empty sentence in record {index+1}')
            normalized = str(original_label).strip().lower()
            if normalized not in LABEL_MAP:
                raise ValueError(f'{split}: unknown *source* label: {original_label!r}')
            rows.append({
                'paper_id': paper_id,
                'text': sentence.strip(),
                'label': LABEL_MAP[normalized],
                'split': split,
                'sentence_index': sentence_index,
                'confidence': confidence[sentence_index] if confidence else '',
                'source_abstract_id': record.get('abstract_id', ''),
                'original_label': normalized,
                'source_dataset': 'allenai/CSAbstruct',
            })
    if not rows:
        raise ValueError(f'{split}: no labeled sentences found')
    return rows, abstract_count


def write_csv(file: Path, rows: list[dict]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def prepare(output: Path, *, allow_network: bool = True) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    all_rows = []
    counts = {}
    for split in SOURCE_SPLITS:
        raw = download_source(split, output, allow_network=allow_network)
        rows, papers = convert_jsonl(raw, split)
        write_csv(output / f'csabstruct_{split}.csv', rows)
        counts[split] = {
            'abstracts': papers,
            'labeled_sentences': len(rows),
            'label_counts': dict(sorted(Counter(row['label'] for row in rows).items())),
            'raw_sha256': sha256(raw),
            'source_url': f'{SOURCE_BASE}/{SOURCE_SPLITS[split]}',
        }
        all_rows.extend(rows)
    write_csv(output / 'paperlens_labels.csv', all_rows)
    # Ensure the same paper id cannot be present in multiple official splits.
    split_by_paper = {}
    for row in all_rows:
        other = split_by_paper.setdefault(row['paper_id'], row['split'])
        if other != row['split']:
            raise AssertionError('Paper-level train/dev/test leakage')
    manifest = {
        'dataset': 'CSAbstruct',
        'origin': 'Allen Institute for AI, manually annotated computer-science abstracts',
        'dataset_home': 'https://huggingface.co/datasets/allenai/csabstruct',
        'repository': 'https://github.com/allenai/sequential_sentence_classification',
        'license': 'Apache-2.0 (source repository)',
        'labels': list(LABEL_MAP.values()),
        'splits': counts,
        'total_labeled_sentences': len(all_rows),
        'total_abstracts': sum(v['abstracts'] for v in counts.values()),
        'training_status': 'NOT TRAINED: preparing labeled data only',
        'scope_warning': (
            'Labels are five rhetorical roles of sentences in ABSTRACTS, '
            'not the ten complete research-information fields of PaperLens. '
            'A future trained classifier can assist evidence selection; '
            'it cannot directly classify all ten headings or verify Qwen claims.'
        ),
    }
    (output / 'dataset_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--offline', action='store_true',
                        help='Use previously downloaded raw JSONL files; no network access.')
    args = parser.parse_args()
    try:
        manifest = prepare(args.output, allow_network=not args.offline)
    except (ValueError, RuntimeError, FileNotFoundError, UnicodeError) as exc:
        print(f'Dataset preparation failed: {exc}', file=sys.stderr)
        return 1
    print('CSAbstruct dataset prepared from REAL author-released labels.')
    for split, stats in manifest['splits'].items():
        print(f"  {split}: {stats['abstracts']} abstracts, "
              f"{stats['labeled_sentences']} labeled sentences")
    print('  total:', manifest['total_labeled_sentences'], 'labeled sentences')
    print('  CSV:', args.output / 'paperlens_labels.csv')
    print('  Manifest:', args.output / 'dataset_manifest.json')
    print('No model training has been run.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
