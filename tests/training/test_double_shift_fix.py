"""Regression tests ensuring training loops do not double-shift labels."""

from pathlib import Path
import torch

from src.training.thought_token_trainer import ThoughtTokenConfig, ThoughtTokenInserter


def test_thought_token_inserter_single_shift_alignment():
    ins = ThoughtTokenInserter(ThoughtTokenConfig(loss_on_thoughts=True))
    prompt = torch.tensor([[1, 2]])
    resp = torch.tensor([[3, 4]])
    aug_ids, thought_mask = ins.insert_thoughts(prompt)
    labels = ins.create_labels(aug_ids, thought_mask, resp)
    k = ins.config.n_thought_tokens
    assert torch.equal(labels[:, 2 : 2 + k], aug_ids[:, 2 : 2 + k])


def test_dp_and_layer_lr_do_not_preshift_before_model_forward():
    dp = Path("/home/aurelien033/Aurelius/src/training/dp_training.py").read_text()
    ll = Path("/home/aurelien033/Aurelius/src/training/layer_lr.py").read_text()
    assert "self.model(input_ids, labels=input_ids)" in dp
    assert "self.model(input_ids, labels=input_ids)" in ll
