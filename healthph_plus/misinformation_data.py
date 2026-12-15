"""Validate the synthetic misinformation corpus and its evaluation partitions."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from healthph_disease_training.data import LABELS as DISEASES
from healthph_disease_training.data import is_shared_training_csv
from healthph_plus.sentiment_data import LANGUAGES, duplicate_key, normalize_text, sha256_file


SEED = 42
CSV_COLUMNS = (
    'id', 'post', 'label', 'language', 'disease', 'example_type',
    'code_switched', 'family_id', 'split', 'is_synthetic',
)
SPLIT_FAMILIES = {'train': 70, 'validation': 15, 'test': 15}
LABEL_NAMES = {0: 'not_misinformation', 1: 'misinformation'}
LABEL_IDS = {name: index for index, name in LABEL_NAMES.items()}
EXAMPLE_LABELS = {
    'assertion': 1, 'endorsement': 1,
    'factual': 0, 'question': 0, 'neutral_mention': 0, 'debunk': 0,
}
NEGATIVE_VARIANTS = ('question', 'neutral_mention', 'debunk')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_misinformation_data(raw, manifest):
    """Validate the authored corpus and prepare its text and binary labels."""
    require(set(raw.columns) == set(CSV_COLUMNS), 'Unexpected misinformation CSV columns.')
    frame = raw.copy()
    require(manifest.get('seed') == SEED, 'Unexpected corpus split seed.')
    require(manifest.get('label_ids') == LABEL_IDS, 'Expected not_misinformation=0 and misinformation=1.')
    definitions = manifest.get('labels')
    require(
        isinstance(definitions, dict) and definitions.keys() == LABEL_IDS.keys()
        and all(isinstance(value, str) and value.strip() for value in definitions.values()),
        'Expected definitions for both corpus labels.',
    )
    require(len(frame) == 2000, 'Expected 2,000 synthetic posts.')
    for column in ('id', 'family_id'):
        require(frame[column].ne('').all() and frame[column].eq(frame[column].str.strip()).all(),
                f'Expected nonblank {column} values without surrounding whitespace.')
    require(frame['id'].is_unique, 'Duplicate post IDs.')

    frame['text'] = frame['post'].map(normalize_text)
    require(frame['text'].ne('').all(), 'Blank post text.')
    require(frame['text'].map(duplicate_key).is_unique, 'Duplicate or conflicting normalized posts.')
    require(frame['is_synthetic'].eq('true').all(), 'Expected synthetic posts.')
    require(frame['label'].isin(['0', '1']).all(), 'Expected binary labels 0 or 1.')
    require(frame['code_switched'].isin(['true', 'false']).all(), 'Invalid code-switch indicator.')
    require(frame['language'].isin(LANGUAGES).all(), 'Invalid language code.')
    require(frame['disease'].isin(DISEASES).all(), 'Invalid disease code.')
    require(frame['split'].isin(SPLIT_FAMILIES).all(), 'Invalid split.')
    frame['label'] = frame['label'].astype(int)
    frame['code_switched'] = frame['code_switched'].eq('true')
    require(frame['example_type'].map(EXAMPLE_LABELS).eq(frame['label']).all(),
            'Example type and label disagree.')

    family_sizes = frame.groupby('family_id').size()
    require(len(family_sizes) == 100 and family_sizes.eq(20).all(),
            'Expected 100 claim families with 20 posts each.')
    family_counts = frame.groupby('family_id')[['disease', 'split']].nunique()
    require(family_counts.eq(1).all().all(), 'Each family must belong to exactly one disease and split.')
    families = frame.drop_duplicates('family_id').set_index('family_id')
    require(families['disease'].value_counts().reindex(DISEASES).eq(25).all(),
            'Expected 25 claim families per disease.')
    family_evidence = manifest.get('claim_families')
    require(isinstance(family_evidence, dict) and set(family_evidence) == set(families.index),
            'Manifest evidence must cover every family.')

    for family_id, family in families.iterrows():
        evidence = family_evidence[family_id]
        require(evidence.get('disease') == family['disease'] and evidence.get('split') == family['split'],
                f'Manifest disease or split mismatch for {family_id}.')
        require(bool(evidence.get('correction', '').strip()), f'Missing correction for {family_id}.')
        source = urlparse(evidence.get('source_url', ''))
        require(source.scheme == 'https' and source.hostname is not None,
                f'Expected an HTTPS evidence source for {family_id}.')
        verification_date = evidence.get('verified_on', '')
        require(date.fromisoformat(verification_date).isoformat() == verification_date,
                f'Expected an ISO verification date for {family_id}.')

    for (family_id, language), group in frame.groupby(['family_id', 'language']):
        type_counts = group['example_type'].value_counts()
        require(
            len(group) == 4
            and all(type_counts.get(kind) == 1 for kind in ('assertion', 'endorsement', 'factual'))
            and group['example_type'].isin(NEGATIVE_VARIANTS).sum() == 1,
            f'Expected an assertion, an endorsement, a factual post, and a negative variant for {family_id}/{language}.',
        )

    for split, expected_families in SPLIT_FAMILIES.items():
        counts = families.loc[families['split'].eq(split), 'disease'].value_counts()
        counts = counts.reindex(DISEASES, fill_value=0)
        require(counts.sum() == expected_families and counts.max() - counts.min() <= 1,
                f'Unexpected disease stratification in {split}.')
        split_posts = frame.loc[frame['split'].eq(split)]
        for language in LANGUAGES:
            for label in LABEL_NAMES:
                group = split_posts.loc[
                    split_posts['language'].eq(language) & split_posts['label'].eq(label)
                ]
                expected_rows = expected_families * 2
                expected_mixed = 0 if language == 'en' else expected_rows // 5
                require(len(group) == expected_rows and group['code_switched'].sum() == expected_mixed,
                        f'Unexpected row or code-switch quota for {split}/{language}/{label}.')

    return frame


def load_misinformation_data(path=None):
    """Load the shared misinformation rows or a standalone versioned corpus."""
    from healthph_plus.training_data import DEFAULT_DATASET_PATH, load_training_data

    path = DEFAULT_DATASET_PATH if path is None else Path(path).expanduser()
    if is_shared_training_csv(path):
        return load_training_data(path, 'misinformation')
    manifest = json.loads(path.with_suffix('.manifest.json').read_text(encoding='utf-8'))
    require(sha256_file(path) == manifest.get('dataset_sha256'), 'Corpus SHA-256 mismatch.')
    raw = pd.read_csv(path, dtype=str, encoding='utf-8-sig', keep_default_na=False)
    return prepare_misinformation_data(raw, manifest), manifest
