# From the lecture to this repo

Karpathy's ["Let's build GPT: from scratch, in code, spelled out"](https://www.youtube.com/watch?v=kCc8FmEb1nY),
chapter by chapter, mapped to the code that implements it here.

`gpt_lecture.py` is a reference copy of the lecture's final model, written the lecture's way
(one `Head` module per head). `tests/test_lecture_equivalence.py` loads its weights into
`nanoserve.model.GPT` and checks that both compute the same logits and loss.

| Lecture chapter | Where it lives |
|---|---|
| Reading the data, character-level tokenizer | `nanoserve/data.py` (`CharTokenizer`, `shakespeare_text`) |
| Train/val split, batches of `block_size` chunks | `nanoserve/data.py` (`train_val_split`, `get_batch`) |
| Bigram baseline | not reimplemented; the GPT is the starting point |
| The "mathematical trick": masked, softmax-weighted averaging | `CausalSelfAttention.forward` (explicit path) in `nanoserve/model.py` |
| Self-attention head, scaled attention | `CausalSelfAttention` in `nanoserve/model.py` |
| Multi-head attention | `CausalSelfAttention` (all heads fused; see EX1) |
| Feed-forward | `FeedForward` in `nanoserve/model.py` |
| Residual connections, pre-norm LayerNorm | `Block` in `nanoserve/model.py` |
| Scaling up, dropout | `GPTConfig` defaults and `nanoserve/train.py` |
| Pretraining vs fine-tuning (SFT, RLHF) | `nanoserve/sft.py` (LoRA SFT), `nanoserve/dpo.py` (DPO in place of RLHF/PPO) |

## Exercises

| Exercise | Implementation | Evidence |
|---|---|---|
| EX1: merge `Head` and `MultiHeadAttention` into one module that runs every head in parallel | `CausalSelfAttention` (one `qkv` matmul) and `GPT.from_lecture_state_dict` | `tests/test_lecture_equivalence.py` |
| EX2: train the GPT on your own dataset (the lecture suggests addition) | `nanoserve/arith.py` (3-digit addition, answers written reversed), then LoRA SFT on subtraction and DPO | `results/arith_*.json` |
| EX3: pretrain on a large corpus, then fine-tune on Shakespeare at a lower LR | `scripts/prepare_tinystories.py`, `train.py --init-from` | `results/ex3_*.json`, `results/ex3_loss.png` |
| EX4: add a feature from the transformer literature | rotary position embeddings (`GPTConfig.rope`); also the `F.scaled_dot_product_attention` fast path | `results/shakespeare_rope.json`, `tests/test_model.py` |

## The two corrections from the video description

1. **Scale by `head_size`, not `n_embd`.** In the video the attention scores were scaled by
   `C ** -0.5` with `C = n_embd`. The correct scale is `head_size ** -0.5`, which keeps the
   softmax inputs at unit variance. Both `gpt_lecture.py` and `CausalSelfAttention` use
   `head_size`; `tests/test_model.py::test_attention_scaled_by_head_size` pins it.
2. **Future tokens cannot talk to the past.** The video misspoke this the other way round. The
   triangular mask stops a token from attending to *later* positions;
   `tests/test_model.py::test_future_tokens_do_not_affect_past` checks it: changing tokens
   after position t never changes the logits at or before t.
