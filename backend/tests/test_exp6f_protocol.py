from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from backend.app.ml.labels import LabelEncoder
from backend.app.ml.models.gru_classifier import SignBridgeGRUClassifier
from backend.app.ml.training.config import TrainingConfig
from scripts.exp6f_attention_vs_mean_evaluation import (
    _build_paired_model,
    _configuration_for_pair,
    _evaluate_outer,
)


def _config(pooling: str, checkpoint_dir: Path) -> TrainingConfig:
    return TrainingConfig(
        input_dim=229,
        hidden_dim=16,
        num_layers=1,
        num_classes=4,
        bidirectional=True,
        dropout=0.4,
        batch_size=16,
        learning_rate=0.001,
        weight_decay=0.0001,
        epochs=100,
        early_stopping_patience=10,
        seed=42,
        device="cpu",
        pooling_strategy=pooling,
        checkpoint_dir=str(checkpoint_dir),
    )


def test_paired_initialization_matches_every_shared_parameter(tmp_path: Path) -> None:
    _build_paired_model(_config("mean", tmp_path / "rng-mean"))
    mean_rng_state = torch.get_rng_state().clone()
    mean_model, mean_hash = _build_paired_model(_config("mean", tmp_path / "mean"))
    attention_model, attention_hash = _build_paired_model(_config("attention", tmp_path / "attention"))
    attention_rng_state = torch.get_rng_state().clone()

    mean_state = mean_model.state_dict()
    attention_state = attention_model.state_dict()
    assert set(attention_state) - set(mean_state) == {
        "attention_scorer.weight",
        "attention_scorer.bias",
    }
    assert set(mean_state) == set(attention_state) - {
        "attention_scorer.weight",
        "attention_scorer.bias",
    }
    assert all(torch.equal(mean_state[key], attention_state[key]) for key in mean_state)
    assert mean_hash == attention_hash
    assert torch.equal(mean_rng_state, attention_rng_state)


def test_configurations_differ_only_in_pooling_and_output_location(tmp_path: Path) -> None:
    mean = _configuration_for_pair(42, tmp_path / "mean", 12, "mean")
    attention = _configuration_for_pair(42, tmp_path / "attention", 12, "attention")
    mean_values = mean.to_dict()
    attention_values = attention.to_dict()
    for config in (mean_values, attention_values):
        config.pop("checkpoint_dir", None)
        config.pop("model_name", None)
    assert mean_values.pop("pooling_strategy") == "mean"
    assert attention_values.pop("pooling_strategy") == "attention"
    assert mean_values == attention_values


def test_paired_models_preserve_classifier_dimensions(tmp_path: Path) -> None:
    mean_model, _ = _build_paired_model(_config("mean", tmp_path / "mean"))
    attention_model, _ = _build_paired_model(_config("attention", tmp_path / "attention"))
    assert mean_model.classifier[0].in_features == 32
    assert attention_model.classifier[0].in_features == 32
    assert mean_model.classifier[-1].out_features == 4
    assert attention_model.classifier[-1].out_features == 4
    assert attention_model.pooling_strategy == "attention"
    assert mean_model.pooling_strategy == "mean"


def test_outer_evaluation_keeps_unseen_class_labels_without_encoder_mapping() -> None:
    class HeldOutSamples:
        rows = ("seen", "unseen")
        label_key = "sentence_text"

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, object]:
            label = self.rows[index]
            return {
                "features": np.zeros((12 + index, 229), dtype=np.float32),
                "presence_mask": None,
                "label_id": -1,
                "label_str": label,
                "metadata": {
                    "signer_id": "1",
                    "sentence_text": label,
                    "clip_id": f"sample-{index}",
                },
            }

    encoder = LabelEncoder().fit(["seen"])
    model = SignBridgeGRUClassifier(
        input_dim=229,
        hidden_dim=8,
        num_classes=encoder.num_classes,
        bidirectional=True,
        pooling_strategy="mean",
    )
    result = _evaluate_outer(
        model=model,
        dataset=HeldOutSamples(),
        encoder=encoder,
        all_class_names=["seen", "unseen"],
        label_key="sentence_text",
        arm="mean",
        fold=1,
    )

    assert result["sample_count"] == 2
    assert result["shared_class_sample_count"] == 1
    assert result["unseen_class_sample_count"] == 1
    assert {row["true_class"] for row in result["predictions"]} == {"seen", "unseen"}
