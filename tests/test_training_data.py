"""Protect the shared dataset's label provenance and held-out partitions."""

import json
from shutil import copyfile

import pandas as pd
import pytest

from healthph_disease_training.data import load_annotations, split_annotations
from healthph_plus.misinformation_data import load_misinformation_data
from healthph_plus.sentiment_data import SYNTHETIC_COLUMNS, duplicate_key, load_sentiment_data
from healthph_plus.training_data import (
    DEFAULT_DATASET_PATH, build_training_data, load_training_data, predefined_splits,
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


def test_task_views_match_sources_and_keep_original_splits():
    full = pd.read_csv(DEFAULT_DATASET_PATH, dtype=str, keep_default_na=False)
    assert full['id'].is_unique and full['post'].map(duplicate_key).is_unique
    labels = ['annotate', 'sentiment_label', 'misinformation_label']
    assert full[labels].ne('').sum(axis=1).eq(1).all()
    synthetic = full.loc[full['is_synthetic'].eq('true')]
    assert synthetic['annotate'].eq('').all()
    assert synthetic.groupby('family_id')['split'].nunique().eq(1).all()

    disease, audit = load_training_data(DEFAULT_DATASET_PATH, 'disease')
    disease_splits = predefined_splits(disease)
    source_rows, _ = load_annotations([SOURCE_DIR / 'gold_standard.csv'], 'electra', conflict_policy='exclude')
    for split, originals in split_annotations(source_rows).items():
        rows = disease_splits[split]
        annotations = list(rows['annotate'].map(json.loads))
        assert list(rows['id']) == [f"gold:{row['text_fingerprint']}" for row in originals]
        assert list(rows['post']) == [row['text'] for row in originals]
        assert annotations == [row['labels'] for row in originals]
        assert [0, 0, 0, 0] in annotations
    assert audit['conflicting_posts'] == 1651
    assert list(map(len, disease_splits.values())) == [3711, 464, 464]

    sentiment, audit = load_training_data(DEFAULT_DATASET_PATH, 'sentiment')
    old_sentiment, _ = load_sentiment_data(SOURCE_DIR / 'synthetic_sentiment_v1.csv')
    pd.testing.assert_frame_equal(sentiment, old_sentiment)
    assert list(audit['counts_by_split'].values()) == [3500, 750, 750]

    misinformation, audit = load_training_data(DEFAULT_DATASET_PATH, 'misinformation')
    old_misinformation, _ = load_misinformation_data(SOURCE_DIR / 'synthetic_misinformation_v1.csv')
    pd.testing.assert_frame_equal(misinformation, old_misinformation)
    assert list(audit['counts_by_split'].values()) == [1400, 300, 300]

    language, _ = load_training_data(DEFAULT_DATASET_PATH, 'language')
    original = pd.read_csv(SOURCE_DIR / 'synthetic_sentiment_v1.csv', dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(language.loc[:, list(SYNTHETIC_COLUMNS)], original)


def test_incomplete_or_changed_dataset_reports_rebuild_command(tmp_path):
    output = tmp_path / DEFAULT_DATASET_PATH.name
    with pytest.raises(FileNotFoundError, match=r'python -m healthph_plus\.training_data build'):
        load_training_data(output, 'sentiment')

    copyfile(DEFAULT_DATASET_PATH.with_suffix('.manifest.json'), output.with_suffix('.manifest.json'))
    output.write_bytes(DEFAULT_DATASET_PATH.read_bytes() + b'\n')
    with pytest.raises(ValueError, match=r'SHA-256 mismatch.*python -m healthph_plus\.training_data build'):
        load_training_data(output, 'sentiment')
