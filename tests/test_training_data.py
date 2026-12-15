"""Protect the shared dataset's annotations and on-demand partitions."""

import json
from shutil import copyfile

import pandas as pd
import pytest

from healthph_disease_training.data import load_annotations, parse_labels, split_annotations
from healthph_plus.misinformation_data import load_misinformation_data
from healthph_plus.sentiment_data import SYNTHETIC_COLUMNS, duplicate_key, load_sentiment_data
from healthph_plus.training_data import (
    DEFAULT_DATASET_PATH, build_training_data, load_training_data, split_training_data,
)


SOURCE_DIR = DEFAULT_DATASET_PATH.parent


def test_build_reproduces_checked_in_dataset(tmp_path):
    for directory in ('first', 'second'):
        output = tmp_path / directory / DEFAULT_DATASET_PATH.name
        manifest = build_training_data(output_path=output)
        assert manifest['rows'] == 11_639
        assert output.read_bytes() == DEFAULT_DATASET_PATH.read_bytes()
        assert output.with_suffix('.manifest.json').read_bytes() == (
            DEFAULT_DATASET_PATH.with_suffix('.manifest.json').read_bytes()
        )


def test_complete_labels_preserve_supplied_annotations_and_posts():
    full, audit = load_training_data(DEFAULT_DATASET_PATH, 'disease')
    assert full['id'].is_unique and full['post'].map(duplicate_key).is_unique
    assert {'split', 'source_dataset'}.isdisjoint(full.columns)
    assert full['annotate'].map(parse_labels).map(len).eq(4).all()
    assert full[['sentiment_label', 'misinformation_label']].isin(['0', '1']).all().all()
    assert audit['supplement']['added_counts'] == {
        'annotate': 7000, 'sentiment_label': 6639, 'misinformation_label': 9639,
    }
    original, _ = load_annotations([SOURCE_DIR / 'gold_standard.csv'], 'electra', conflict_policy='exclude')
    gold = full.loc[full['is_synthetic'].eq('false')]
    assert list(gold['id']) == [f"gold:{row['text_fingerprint']}" for row in original]
    assert list(gold['post']) == [row['text'] for row in original]
    assert list(gold['annotate'].map(json.loads)) == [row['labels'] for row in original]
    assert audit['conflicting_posts'] == 1651
    assert gold.iloc[:2].sentiment_label.tolist() == ['1', '0']
    assert gold.iloc[:2].misinformation_label.tolist() == ['0', '0']

    for loader, source in ((load_sentiment_data, 'synthetic_sentiment_v1.csv'),
                           (load_misinformation_data, 'synthetic_misinformation_v1.csv')):
        shared, audit = loader()
        supplied, _ = loader(SOURCE_DIR / source)
        assert shared.id.tolist() == full.id.tolist()
        assert 'split' not in shared and audit['evaluation_source'] == 'mixed_with_draft_labels'
        originals = shared.set_index('id').loc[supplied.id]
        assert originals.post.tolist() == supplied.post.tolist()
        assert originals.label.tolist() == supplied.label.tolist()

    language, _ = load_training_data(DEFAULT_DATASET_PATH, 'language')
    original = pd.read_csv(SOURCE_DIR / 'synthetic_sentiment_v1.csv', dtype=str, keep_default_na=False)
    columns = [c for c in SYNTHETIC_COLUMNS if c != 'split']
    pd.testing.assert_frame_equal(language[columns], original[columns])


def test_manual_train_test_selection_groups_families_and_keeps_unrelated_posts_separate():
    full, _ = load_training_data(DEFAULT_DATASET_PATH, 'disease')
    one = full.iloc[0]
    sibling = full.loc[full.family_id.ne('')].iloc[0]
    parts = split_training_data(full, test_ids=[one.id, sibling.id])
    assert list(parts) == ['train', 'test']
    assert set(parts['test'].id) == {one.id, *full.loc[full.family_id.eq(sibling.family_id)].id}
    assert len(parts['train']) + len(parts['test']) == len(full)
    assert set(parts['train'].id).isdisjoint(parts['test'].id)
    pandas_default = pd.read_csv(DEFAULT_DATASET_PATH)
    selected = split_training_data(pandas_default, test_ids=[one.id])
    assert selected['test'].id.tolist() == [one.id]
    for bad in ([], ['unknown'], full.id):
        with pytest.raises(ValueError):
            split_training_data(full, test_ids=bad)


def test_runtime_splits_respect_seed_fractions_and_families():
    full, _ = load_training_data(DEFAULT_DATASET_PATH, 'disease')
    parts = split_training_data(full, validation_size=0.1, test_size=0.1)
    assert list(parts) == ['train', 'validation', 'test']
    combined = pd.concat([part.assign(split=name) for name, part in parts.items()])
    assert len(combined) == len(full) and set(combined.id) == set(full.id)
    families = combined.loc[combined.family_id.ne('')]
    assert families.groupby('family_id')['split'].nunique().eq(1).all()
    assert len(split_training_data(full, test_size=0.3)['test']) > len(parts['test'])
    assert not split_training_data(full, seed=13, test_size=0.1)['test'].id.equals(parts['test'].id)
    records, _ = load_annotations([DEFAULT_DATASET_PATH], 'electra')
    for split, rows in split_annotations(records).items():
        assert [row['id'] for row in rows] == parts[split].id.tolist()


def test_incomplete_or_changed_dataset_reports_rebuild_command(tmp_path):
    output = tmp_path / DEFAULT_DATASET_PATH.name
    with pytest.raises(FileNotFoundError, match=r'python -m healthph_plus\.training_data build'):
        load_training_data(output, 'sentiment')

    copyfile(DEFAULT_DATASET_PATH.with_suffix('.manifest.json'), output.with_suffix('.manifest.json'))
    output.write_bytes(DEFAULT_DATASET_PATH.read_bytes() + b'\n')
    with pytest.raises(ValueError, match=r'SHA-256 mismatch.*python -m healthph_plus\.training_data build'):
        load_training_data(output, 'sentiment')


def test_task_loaders_accept_renamed_shared_dataset(tmp_path):
    output = tmp_path / 'training.csv'
    copyfile(DEFAULT_DATASET_PATH, output)
    copyfile(DEFAULT_DATASET_PATH.with_suffix('.manifest.json'), output.with_suffix('.manifest.json'))
    for loader in (load_sentiment_data, load_misinformation_data):
        expected, audit = loader()
        actual, copied_audit = loader(output)
        pd.testing.assert_frame_equal(actual, expected)
        assert audit['dataset_sha256'] == copied_audit['dataset_sha256']
    records, _ = load_annotations([output], 'electra')
    assert sum(map(len, split_annotations(records).values())) == 11639
