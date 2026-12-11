"""Regression tests ensuring training loops do not double-shift labels."""
from pathlib import Path
import torch

from src.training.thought_token_trainer import ThoughtTokenConfig, ThoughtTokenInserter


def test_thought_token_inserter_single_shift_alignment():
    ins = ThoughtTokenInserter(ThoughtTokenConfig(loss_on_thoughts=True))
    prompt = torch.tensor([[1, 2]])
    resp = torch.tensor([[3, 4]])
    full_ids, _ = ins.insert(prompt, resp)
    labels = ins.create_labels(full_ids, prompt_len=2, loss_on_thoughts=True)
    k = ins.config.n_thoughts
    assert torch.equal(labels[:, 2 : 2 + k], full_ids[:, 2 : 2 + k])


def test_dp_and_layer_lr_do_not_preshift_before_model_forward():
    dp = Path("/home/aurelien033/Aurelius/src/training/dp_training.py").read_text()
    ll = Path("/home/aurelien033/Aurelius/src/training/layer_lr.py").read_text()
    assert "self.model(input_ids, labels=input_ids)" in dp
    assert "self.model(input_ids, labels=input_ids)" in ll
