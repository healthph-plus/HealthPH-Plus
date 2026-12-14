import json
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaForSequenceClassification

from healthph_misinformation import MisinformationPredictor
from healthph_misinformation.api import create_app
from healthph_misinformation.export import export_model_bundle


@pytest.fixture
def notebook_run(tmp_path):
    run = tmp_path / "run"
    model_dir = run / "xlmr" / "model"
    model_dir.mkdir(parents=True)
    labels = {0: "not_misinformation", 1: "misinformation"}
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": 4, "post": 5}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<s>", eos_token="</s>", pad_token="<pad>",
        unk_token="<unk>", mask_token="<mask>", model_max_length=8,
        model_input_names=["input_ids", "attention_mask"],
    )
    tokenizer.save_pretrained(model_dir)
    config = XLMRobertaConfig(
        vocab_size=len(vocab), hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, max_position_embeddings=10, id2label=labels,
        label2id={name: label for label, name in labels.items()},
    )
    model = XLMRobertaForSequenceClassification(config)
    with torch.no_grad():
        model.classifier.out_proj.weight.zero_()
        model.classifier.out_proj.bias.copy_(torch.tensor([0.0, -1.0]))
    model.save_pretrained(model_dir)
    (model_dir / "training_args.bin").touch()
    (run / "run_config.json").write_text(json.dumps({
        "label_mapping": labels,
        "model_input": "post text with whitespace collapsed and Unicode, case, and punctuation preserved",
        "xlmr": {"max_length": 8},
    }), encoding="utf-8")
    (run / "thresholds.json").write_text('{"xlmr": 0.2, "tfidf_logreg": 0.99}', encoding="utf-8")
    return run


def test_export_and_saved_threshold(notebook_run, tmp_path):
    target = export_model_bundle(notebook_run, tmp_path / "bundle")
    assert export_model_bundle(notebook_run, target) == target
    assert not (target / "xlmr" / "model" / "training_args.bin").exists()
    predictor = MisinformationPredictor(target)
    result = predictor.predict("post")
    assert result["misinformation_probability"] == pytest.approx(0.26894142)
    assert result["predicted_label"] == 1
    assert result["predicted_label_name"] == "misinformation"
    assert result["threshold_used"] == 0.2
    assert result == MisinformationPredictor(notebook_run).predict("post")

    (notebook_run / "thresholds.json").write_text(
        json.dumps({"xlmr": result["misinformation_probability"]}), encoding="utf-8",
    )
    with pytest.raises(FileExistsError):
        export_model_bundle(notebook_run, target)
    updated = MisinformationPredictor(notebook_run).predict("post")
    assert updated["threshold_used"] == updated["misinformation_probability"]
    assert updated["predicted_label"] == 1
    assert updated["model_version"] != result["model_version"]
    assert MisinformationPredictor(target).predict("post") == result


def test_http_batch_validates_all_inputs_and_uses_notebook_preprocessing(notebook_run):
    predictor = MisinformationPredictor(notebook_run)
    with TestClient(create_app(lambda: predictor)) as client:
        assert client.get("/health/ready").json() == {
            "status": "ready", "model_version": predictor.model_version,
        }
        with patch.object(predictor, "tokenizer", wraps=predictor.tokenizer) as tokenizer:
            invalid = client.post("/v1/misinformation/predict-batch", json={"texts": ["post", " \t "]})
            assert invalid.status_code == 422
            tokenizer.assert_not_called()

            valid = client.post("/v1/misinformation/predict-batch", json={
                "texts": [" Post\nTB?  😷  ", "post " * 20],
            })
            assert valid.status_code == 200
            assert len(valid.json()["results"]) == 2
            tokenizer.assert_called_once_with(
                ["Post TB? 😷", "post " * 19 + "post"], padding=True, truncation=True,
                max_length=8, return_tensors="pt",
            )
        single = client.post("/v1/misinformation/predict", json={"text": "post"})
        assert single.status_code == 200
        assert single.json() == predictor.predict("post")


@pytest.mark.parametrize("threshold", [True, "0.2", -0.1, 1.1, float("nan")])
def test_invalid_saved_threshold_fails_before_model_load(notebook_run, threshold):
    (notebook_run / "thresholds.json").write_text(json.dumps({"xlmr": threshold}), encoding="utf-8")
    with patch("healthph_misinformation.inference.AutoModelForSequenceClassification.from_pretrained") as load:
        with pytest.raises(ValueError, match="xlmr threshold"):
            MisinformationPredictor(notebook_run)
        load.assert_not_called()
