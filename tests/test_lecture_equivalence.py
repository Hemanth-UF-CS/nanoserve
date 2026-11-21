import torch
from conftest import tiny_config
from gpt_lecture import GPTLanguageModel

from nanoserve.model import GPT


def test_fused_heads_match_lecture_model():
    """EX1: the fused-qkv model is the same function as the lecture's per-head model."""
    cfg = tiny_config(n_head=4)
    torch.manual_seed(0)
    lecture = GPTLanguageModel(
        cfg.vocab_size, cfg.n_embd, cfg.n_head, cfg.n_layer, cfg.block_size, 0.0
    ).eval()
    ours = GPT.from_lecture_state_dict(lecture.state_dict(), cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    ref_logits, ref_loss = lecture(idx, idx)
    logits, loss = ours(idx, idx)
    torch.testing.assert_close(logits, ref_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(loss, ref_loss)
