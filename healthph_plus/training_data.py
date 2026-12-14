"""Build and load the shared HealthPH+ post-label training dataset."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from healthph_disease_training.data import LABELS, load_annotations, split_annotations
from healthph_plus.misinformation_data import CSV_COLUMNS as MISINFORMATION_COLUMNS
from healthph_plus.misinformation_data import prepare_misinformation_data
from healthph_plus.sentiment_data import (
    SPLITS, SYNTHETIC_COLUMNS, duplicate_key, prepare_sentiment_data, sha256_file,
)


DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[1] / 'data/training_data/gold_standard_final.csv'
SCHEMA_VERSION = 1
GOLD_SOURCE = 'gold_standard'
SENTIMENT_SOURCE = 'synthetic_sentiment_v1'
MISINFORMATION_SOURCE = 'synthetic_misinformation_v1'
TRAINING_COLUMNS = (
    'id', 'post', 'source_dataset', 'split', 'annotate', 'sentiment_label',
    'misinformation_label', 'language', 'code_switched', 'family_id', 'is_synthetic',
    'disease_topic', 'example_type', 'source_rows',
)
TASK_LABELS = {
    'disease': 'annotate',
    'sentiment': 'sentiment_label',
    'misinformation': 'misinformation_label',
}
MISINFORMATION_RENAME = {'label': 'misinformation_label', 'disease': 'disease_topic'}
REBUILD = 'python -m healthph_plus.training_data build'


def predefined_splits(frame):
    """Select the stored partitions in train, validation, test order."""
    return {name: frame.loc[frame['split'].eq(name)].reset_index(drop=True) for name in SPLITS}


def _task_rows(frame, task):
    if task == 'language':
        selected = frame['source_dataset'].eq(SENTIMENT_SOURCE) & frame['language'].ne('')
    else:
        selected = frame[TASK_LABELS[task]].ne('')
    return frame.loc[selected].reset_index(drop=True)


def _split_counts(frame):
    return {split: int(frame['split'].eq(split).sum()) for split in SPLITS}


def _read_csv(payload):
    return pd.read_csv(io.BytesIO(payload), dtype=str, encoding='utf-8-sig', keep_default_na=False)


def _read_synthetic_source(directory, source):
    path = directory / f'{source}.csv'
    manifest = json.loads(path.with_suffix('.manifest.json').read_text(encoding='utf-8'))
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest['dataset_sha256']:
        raise ValueError(f'{path}: source CSV does not match its manifest SHA-256.')
    return _read_csv(payload), manifest


def _data_row_numbers(locations):
    return [location['csv_row'] - 1 for location in locations]


def _disease_rows(directory):
    records, audit = load_annotations(
        [directory / f'{GOLD_SOURCE}.csv'], architecture='electra', conflict_policy='exclude',
    )
    source_hash = audit.pop('sources')[0]['sha256']
    partitions = split_annotations(records, validation_size=0.1, test_size=0.1, seed=42)
    split_by_fingerprint = {
        record['text_fingerprint']: split for split, part in partitions.items() for record in part
    }
    rows = [{
        'id': f"gold:{record['text_fingerprint']}",
        'post': record['text'],
        'annotate': json.dumps(record['labels'], separators=(',', ':')),
        'source_dataset': GOLD_SOURCE,
        'split': split_by_fingerprint[record['text_fingerprint']],
        'is_synthetic': 'false',
        'source_rows': json.dumps(_data_row_numbers(record['source_rows']), separators=(',', ':')),
    } for record in records]
    audit['excluded_conflicts'] = [
        {'text_fingerprint': group['text_fingerprint'], 'source_rows': _data_row_numbers(group['source_rows'])}
        for group in audit['excluded_conflicts']
    ]
    audit['retained_label_counts'] = dict(zip(LABELS, map(sum, zip(*(record['labels'] for record in records)))))
    return pd.DataFrame.from_records(rows), audit, source_hash


def _validate_identity(frame):
    keys = frame['post'].map(duplicate_key)
    if keys.eq('').any() or not keys.is_unique:
        raise ValueError('Shared dataset requires distinct nonblank posts across sources.')
    if frame['id'].eq('').any() or not frame['id'].is_unique:
        raise ValueError('Shared dataset requires distinct nonblank IDs across sources.')
    if not frame['split'].isin(SPLITS).all():
        raise ValueError('Shared dataset contains an invalid split.')
    families = frame.loc[frame['family_id'].ne('')]
    if families.groupby('family_id')['split'].nunique().gt(1).any():
        raise ValueError('A synthetic family crosses shared dataset splits.')


def build_training_data(source_dir=DEFAULT_DATASET_PATH.parent, output_path=DEFAULT_DATASET_PATH):
    """Regenerate the CSV and manifest from the three versioned source CSVs."""
    source_dir = Path(source_dir).resolve()
    output_path = Path(output_path).resolve()
    source_paths = {source_dir / f'{source}.csv' for source in (GOLD_SOURCE, SENTIMENT_SOURCE, MISINFORMATION_SOURCE)}
    if output_path in source_paths:
        raise ValueError('Choose a build output path distinct from the source corpora.')

    disease, disease_audit, disease_hash = _disease_rows(source_dir)
    sentiment, sentiment_manifest = _read_synthetic_source(source_dir, SENTIMENT_SOURCE)
    misinformation, misinformation_manifest = _read_synthetic_source(source_dir, MISINFORMATION_SOURCE)
    prepare_sentiment_data(sentiment)
    prepare_misinformation_data(misinformation, misinformation_manifest)

    frame = pd.concat([
        disease,
        sentiment.assign(source_dataset=SENTIMENT_SOURCE),
        misinformation.rename(columns=MISINFORMATION_RENAME).assign(source_dataset=MISINFORMATION_SOURCE),
    ], ignore_index=True).loc[:, list(TRAINING_COLUMNS)].fillna('')
    _validate_identity(frame)

    sources = {GOLD_SOURCE: {'file': f'{GOLD_SOURCE}.csv', 'sha256': disease_hash}}
    for source, manifest in ((SENTIMENT_SOURCE, sentiment_manifest), (MISINFORMATION_SOURCE, misinformation_manifest)):
        sources[source] = {
            'file': f'{source}.csv', 'sha256': manifest['dataset_sha256'], 'manifest': manifest,
        }
    manifest = {
        'schema_version': SCHEMA_VERSION,
        'dataset_file': output_path.name,
        'rows': len(frame),
        'sources': sources,
        'disease_label_order': list(LABELS),
        'disease_audit': disease_audit,
        'counts_by_task_and_split': {
            task: _split_counts(_task_rows(frame, task)) for task in (*TASK_LABELS, 'language')
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path.with_suffix('.manifest.json')
    with TemporaryDirectory(prefix='.training-data-', dir=output_path.parent) as directory:
        csv_stage = Path(directory) / output_path.name
        manifest_stage = Path(directory) / manifest_path.name
        frame.to_csv(csv_stage, index=False, encoding='utf-8', lineterminator='\n')
        manifest['dataset_sha256'] = sha256_file(csv_stage)
        manifest_stage.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + '\n', encoding='utf-8',
        )
        csv_stage.replace(output_path)
        manifest_stage.replace(manifest_path)
    return manifest


def load_training_data(path, task, *, min_class_rows=10):
    """Load one task's rows and audit from the checked-in CSV and manifest."""
    if task not in (*TASK_LABELS, 'language'):
        raise ValueError(f'Unknown training task {task!r}. Choose disease, sentiment, misinformation, or language.')
    path = Path(path).expanduser().resolve()
    try:
        manifest = json.loads(path.with_suffix('.manifest.json').read_text(encoding='utf-8'))
        payload = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f'Shared training dataset is incomplete at {path}. Run {REBUILD}.') from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid training dataset manifest at {path}. Run {REBUILD}.') from exc

    digest = hashlib.sha256(payload).hexdigest()
    if manifest.get('schema_version') != SCHEMA_VERSION or digest != manifest.get('dataset_sha256'):
        raise ValueError(f'Training dataset manifest version or SHA-256 mismatch at {path}. Run {REBUILD}.')
    frame = _read_csv(payload)
    if tuple(frame.columns) != TRAINING_COLUMNS or len(frame) != manifest.get('rows'):
        raise ValueError(f'Training dataset schema or row count mismatch at {path}. Run {REBUILD}.')
    view = _task_rows(frame, task)
    split_counts = _split_counts(view)
    if min(split_counts.values()) == 0 or split_counts != manifest['counts_by_task_and_split'][task]:
        raise ValueError(f'Training dataset has an unexpected {task} split. Run {REBUILD}.')
    audit = {'dataset_path': str(path), 'dataset_sha256': digest, 'counts_by_split': split_counts}

    if task == 'disease':
        return view, {**audit, **manifest['disease_audit'], 'source': manifest['sources'][GOLD_SOURCE]}
    if task == 'sentiment':
        clean, sentiment_audit = prepare_sentiment_data(
            view.loc[:, list(SYNTHETIC_COLUMNS)], min_class_rows=min_class_rows,
        )
        return clean, {**audit, **sentiment_audit, 'source': manifest['sources'][SENTIMENT_SOURCE]['file']}
    if task == 'misinformation':
        columns = {target: source for source, target in MISINFORMATION_RENAME.items()}
        raw = view.rename(columns=columns).loc[:, list(MISINFORMATION_COLUMNS)]
        source_manifest = manifest['sources'][MISINFORMATION_SOURCE]['manifest']
        return prepare_misinformation_data(raw, source_manifest), {**audit, 'evaluation_source': 'synthetic'}
    return view, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build',), help='Regenerate the shared CSV and manifest.')
    parser.parse_args()
    manifest = build_training_data()
    print(f"Built {manifest['rows']:,} posts at {DEFAULT_DATASET_PATH}")


if __name__ == '__main__':
    main()
