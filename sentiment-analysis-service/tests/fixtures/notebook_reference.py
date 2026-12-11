"""Single-post CPU scoring from the XLM-RoBERTa sentiment notebook's reload cell."""
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_sentiment_predictor(model_dir):
    model_dir = Path(model_dir)
    config = json.loads((model_dir / 'run_config.json').read_text())
    labels = {int(key): value for key, value in
              json.loads((model_dir / 'label_mapping.json').read_text())['labels'].items()}
    threshold = float(json.loads((model_dir / 'threshold.json').read_text())['worried_threshold'])
    if labels != {0: 'calm', 1: 'worried'} or not 0 <= threshold <= 1:
        raise ValueError('Saved label mapping or threshold does not match this notebook.')
    expected_normalization = 'collapse whitespace and strip; preserve casing and Unicode'
    if config['text_normalization'] != expected_normalization:
        raise ValueError('Unsupported saved normalization contract.')
    if config['model_key'] != 'xlmr':
        raise ValueError(f"Unknown saved model type: {config['model_key']}")
    saved_tokenizer = AutoTokenizer.from_pretrained(model_dir / 'best_model', local_files_only=True)
    saved_model = AutoModelForSequenceClassification.from_pretrained(
        model_dir / 'best_model', local_files_only=True,
    ).to('cpu').eval()
    if saved_model.config.id2label != labels:
        raise ValueError('Transformer label mapping differs from the saved label mapping.')

    def predict(text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('text must be a non-empty string')
        text = re.sub(r'\s+', ' ', text).strip()
        encoded = saved_tokenizer(
            text, truncation=True, max_length=config['max_length'], return_tensors='pt',
        )
        with torch.inference_mode():
            probability = float(torch.softmax(saved_model(**encoded).logits.float(), dim=-1)[0, 1])
        label = int(probability >= threshold)
        return {'predicted_label': label, 'predicted_label_name': labels[label],
                'worried_probability': probability, 'threshold_used': threshold}

    return predict
