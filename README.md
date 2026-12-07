# nanoserve

nanoserve is the GPT from Karpathy's "Let's build GPT" grown into a small LLM platform. The
lecture's character-level model runs on a serving engine with a slot KV cache, continuous
batching, batched prefill and CUDA-graph decode. Multi-LoRA serving routes each row of a batch
to its own adapter. The same repo covers LoRA SFT and DPO, int8 weight-only quantization, an
OpenAI-style FastAPI server with SSE streaming, and a gateway with least-loaded routing,
circuit breakers, per-tenant rate limits, cost attribution and Prometheus metrics. Everything
was trained and benchmarked on one RTX 3090 and one RTX 4090. Every number below comes from a
JSON file in [`results/`](results/) written by a committed script, and each file records the
GPU, driver, CUDA, torch version and git SHA. [`results/summary.md`](results/summary.md)
renders all of them.

```mermaid
flowchart LR
    C[clients<br/>API key per tenant] --> G
    subgraph G[gateway · nanoserve/gateway.py]
        direction TB
        A[auth + token-bucket<br/>rate limit] --> R[least-inflight routing<br/>ties to cheaper backend]
        R --> B[circuit breaker per backend<br/>+ health probes]
        B --> U[usage + cost per tenant/backend]
    end
    G -->|HTTP, aiohttp| S1
    G -->|HTTP, aiohttp| S2
    subgraph S1[model server :8001 · nanoserve/server.py]
        E1[engine thread<br/>continuous batching] --> K1[slot KV cache]
        E1 --> L1[base + LoRA adapters<br/>per-row routing]
    end
    subgraph S2[model server :8002]
        E2[engine thread] --> K2[slot KV cache]
        E2 --> L2[base + LoRA adapters]
    end
    S1 --> GPU1[(RTX 3090<br/>$0.20 / 1k tok)]
    S2 --> GPU2[(RTX 4090<br/>$0.35 / 1k tok)]
    P[Prometheus] -. /metrics .-> G
    P -. /metrics .-> S1
    P -. /metrics .-> S2
```

## Headline results

| what | result | source |
|---|---|---|
| Shakespeare, lecture config (10.79M params) | best val loss **1.4848** at step 3000, 1.5639 at step 5000 (overfits) | `shakespeare_learned.json` |
| + RoPE (EX4) | best val **1.4668** with 98k fewer params | `shakespeare_rope.json` |
| TinyStories pretrain then Shakespeare fine-tune (EX3) | best val **1.3777** at lr 1e-4, against 1.4848 from scratch | `ex3_finetune_lr1e-4.json` |
| Training throughput, fp32 to bf16+SDPA+compile | 3090: 163k to 533k tok/s (3.27x); 4090: 262k to **1.12M tok/s (4.28x)** | `train_throughput.json` |
| LoRA SFT on subtraction (131k params, 4.14% of base) | `-` from 0.20% to **100.00%**; `+` with the adapter off stays at 100.00% | `arith_table.json` |
| DPO after a weak 100-step SFT | 13.47% to **91.57%** (NLL-only control: 89.98%) | `arith_table.json`, `arith_dpo_sweep.json` |
| Engine on the 4090, 128 slots, bf16 | 32,713 tok/s eager; **61,584 tok/s** with CUDA-graph decode | `engine_rtx4090.json` |
| Gateway over both GPUs, concurrency 64 | **1,479 req/s**, p50 41.7 ms, p99 82.4 ms, 0 failures | `platform_demo.json` |
| Failover: 4090 server SIGKILLed mid-load | **0 failed** of 38,412 requests; breaker opened, probed, closed | `platform_demo.json` |
| DDP, 3090 + 4090 | 825k tok/s, **slower** than the 4090 alone (977k) | `ddp_scaling.json` |

Arithmetic accuracy is exact match on 40,050 held-out test problems. Hyperparameters were
chosen on a separate 10,000-problem dev split. The loss curves are in
[`results/shakespeare_loss.png`](results/shakespeare_loss.png) and
[`results/ex3_loss.png`](results/ex3_loss.png), and a generated sample is in
[`results/sample_shakespeare.txt`](results/sample_shakespeare.txt).

### Findings worth reading

- **DPO does not improve an SFT model that is already at 100%.** The dev-selected
  configuration gives 99.98% on test, slightly below the SFT. Starting from a deliberately weak
  SFT (13.47%), DPO with an NLL term reaches 91.57%, but an NLL-only control on the same pairs
  reaches 89.98%. So the preference term adds about 1.6 points and the supervised term does
  most of the work. Pure DPO peaks at 63.06% on dev. The full 36-run grid is in `summary.md`.
- **At one slot the KV cache is slower than recomputing everything** (4090: 529 vs 747 tok/s).
  At 10M parameters a cached decode step is a long chain of tiny kernel launches, so the CPU is
  the bottleneck and the cache saves FLOPs nobody was waiting on. CUDA graphs remove the launch
  overhead: 2,873 tok/s at one slot (5.4x) and 61,584 at 128 slots.
- **Eager serving is host-bound, so the 3090 and the 4090 perform the same** (31.6k vs 32.7k
  tok/s at 128 slots). The 4090 pulls ahead only with CUDA graphs (52.0k vs 61.6k).
- **On an offline burst of 256 requests, static batching beats eager continuous batching at
  64 and 128 slots** (128 slots: 38,919 vs 32,713 tok/s). Static batching runs one big prefill
  per wave, while continuous batching runs an extra prefill forward on every step that admits
  requests. Continuous batching still wins on TTFT (p50 72 vs 267 ms) and at 4 and 16 slots.
- **int8 halves weight memory with no measurable quality loss but is 22% slower than bf16**
  (14,785 vs 18,963 tok/s on the 4090). Weights are dequantized to bf16 on every call, which
  adds kernels to a launch-bound step, and with no fused int8 GEMM the saved bandwidth is
  never used.
- **fp32 and bf16 serve at the same speed on the 4090** (18.5k vs 19.0k tok/s). On the 3090,
  bf16 is 28% faster. bf16 halves KV-cache memory either way.
- **Heterogeneous DDP is a net loss.** Synchronous data parallelism steps at the 3090's pace:
  91.6% efficient relative to 2x the 3090, but 0.85x the 4090 alone.
- **Two scaling bugs were found by the first platform demo and fixed.** In that run,
  throughput fell as concurrency rose. One cause was per-request prefill, now batched (commit
  `engine: prefill all admitted requests in one batched forward`). The other was httpx
  connection-pool collapse, which moved the gateway and load generator to aiohttp (commit
  `gateway: proxy with aiohttp behind an Upstream interface`). The pre-fix runs were
  discarded, not committed. Every result here is from after both fixes.

## From the lecture to production

| lecture | where it lives |
|---|---|
| char tokenizer, train/val split, batching | `nanoserve/data.py` |
| self-attention, scaling, causal mask | `CausalSelfAttention` in `nanoserve/model.py` |
| multi-head attention, feed-forward, residual + pre-norm LayerNorm, dropout | `nanoserve/model.py` (`CausalSelfAttention`, `FeedForward`, `Block`) |
| the lecture's exact model, used as a reference | `lectures/gpt_lecture.py`, `tests/test_lecture_equivalence.py` (same logits and loss) |
| training loop (lecture hyperparameters) | `nanoserve/train.py` (+ bf16, SDPA, `torch.compile`, DDP) |
| "pretraining vs fine-tuning" (SFT, RLHF) | `nanoserve/sft.py` (LoRA SFT), `nanoserve/dpo.py` (DPO in place of PPO) |
| `generate()` | `GPT.generate`, then `nanoserve/engine.py` (KV cache, batching, CUDA graphs) |
| **EX1** merge heads into one batched module | `CausalSelfAttention` (one fused `qkv` matmul), `GPT.from_lecture_state_dict` |
| **EX2** train on your own dataset (addition) | `nanoserve/arith.py`: 3-digit addition with reversed answers, split on operand pairs |
| **EX3** pretrain large, fine-tune on Shakespeare | `scripts/prepare_tinystories.py`, `train.py --init-from`, `results/ex3_*.json` |
| **EX4** a feature from the literature | RoPE (`GPTConfig.rope`) plus the SDPA fast path, tested against explicit math |
| **correction 1**: scale by `head_size ** -0.5`, not `n_embd` | `tests/test_model.py::test_attention_scaled_by_head_size` |
| **correction 2**: the past cannot see the future (the video said the reverse) | `tests/test_model.py::test_future_tokens_do_not_affect_past` |

The chapter-by-chapter version is in [`lectures/README.md`](lectures/README.md).

## Design decisions and trade-offs

- **Slot KV cache, not paged attention.** Each request owns a preallocated `(L, H, Tmax, D)`
  slice, and decode is one batched forward over all slots with per-row positions and an
  additive mask. That makes the cache simple and CUDA-graph friendly, because shapes are
  static. It wastes memory: every slot reserves `Tmax` tokens, so 128 slots take 288 MiB
  whatever the actual lengths. At real scale this is the problem PagedAttention (vLLM) solves
  with block tables, and SGLang's RadixAttention adds prefix sharing on top. For a 256-token
  context the waste is bounded and the simplicity is worth it.
- **Continuous batching with batched, right-padded prefill.** All requests admitted in a step
  are prefilled in one forward. Production engines go further, with chunked prefill (prefill
  and decode in one step, bounded per-step token budget) and separate prefill and decode pools.
  The static-vs-continuous result above is the symptom chunked prefill fixes.
- **CUDA graphs for decode only.** One graph per slot count is captured over static buffers.
  Prefill runs eagerly because its shapes vary. This is the biggest single win (1.9x to 5.4x)
  because the model is launch-bound.
- **Multi-LoRA by per-row gather + `bmm`, the BGMV pattern.** Adapters are stacked into one
  tensor and each row indexes its own (id 0 is the base). A single batch can mix tenants and
  adapters without being split. S-LoRA and Punica add fused kernels and pagination of adapter
  weights between host and GPU for thousands of adapters. Here they all stay resident.
- **int8 weight-only with per-channel scales, dequantized on the fly.** It is correct and
  simple, and as measured it is slower. Getting the speed-up needs fused int8 or FP8 GEMMs
  (cuBLASLt, Marlin, TensorRT-LLM FP8), and a model large enough for decode to be bound by
  memory bandwidth.
- **DPO against a frozen SFT reference, with an optional NLL anchor (RPO-style) and an NLL-only
  control.** The control is what shows how much of the gain is the preference term itself.
  Selection is on dev, and only test numbers are reported.
- **Gateway: least-inflight routing with ties going to the cheaper backend.** The breaker has
  closed, open and half-open states and claims exactly one probe, and a background health
  loop closes it again. A backend's 4xx is passed through to the client without a retry.
  Connection errors, 5xx responses, and successful responses with unusable token accounting
  fail over to the next backend. Usage counters are kept in memory.
- **The engine runs on its own thread, fed through a queue**, so the asyncio server never
  blocks on GPU work. Tokens go back to each request's asyncio queue for SSE.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'        # 1. install (torch 2.5.1+cu121 tested)
.venv/bin/pytest -q && .venv/bin/ruff check . && .venv/bin/ruff format --check .  # 2. tests (CUDA tests run if a GPU is visible)
scripts/train_all.sh shakespeare && scripts/train_all.sh control  # 3. Shakespeare: learned, RoPE, fp32 control
scripts/train_all.sh arith                                        # 4. arithmetic: pretrain, SFT, weak SFT, DPO sweep, test table
.venv/bin/python scripts/prepare_tinystories.py && scripts/train_all.sh ex3   # 5. EX3
CUDA_DEVICE_ORDER=PCI_BUS_ID .venv/bin/python benchmarks/bench_train.py && .venv/bin/python benchmarks/bench_ddp.py   # 6. training throughput, DDP
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/bench_engine.py --out results/engine_rtx4090.json   # 7. engine (repeat per GPU)
CUDA_DEVICE_ORDER=PCI_BUS_ID .venv/bin/python benchmarks/platform_demo.py   # 8. two servers + gateway, load, kill, usage
.venv/bin/python scripts/plot_curves.py && .venv/bin/python scripts/summarize_results.py   # 9. plots and results/summary.md
```

The trained checkpoints and adapters are attached to the
[v0.1.0 release](https://github.com/Hemanth-UF-CS/nanoserve/releases/tag/v0.1.0). Put them in
`checkpoints/` and `adapters/` to skip steps 3 to 5. To serve by hand:

```bash
.venv/bin/python -m nanoserve.server --ckpt checkpoints/arith.pt --adapter sub=adapters/sub_dpo.pt --port 8001 --cuda-graph
.venv/bin/python -m nanoserve.gateway --backend gpu3090=http://127.0.0.1:8001,0.20 --tenant k1=alpha --port 8000
curl -s localhost:8000/v1/completions -H 'Authorization: Bearer k1' -H 'Content-Type: application/json' -d '{"model":"sub","prompt":"512-128=","max_tokens":4,"temperature":0}'
```

The answer comes back reversed (`4830`, i.e. 384). See `nanoserve/arith.py`.

## Limitations

- **Character-level tokenizer and a 256-token context.** The model is a toy, and the platform
  numbers measure scheduling and HTTP overhead far more than GPU math. In the platform demo
  each request generates 4 tokens.
- **No paged attention, chunked prefill or prefix caching.** The KV cache reserves `Tmax` per
  slot.
- **The gateway doesn't proxy streaming.** The model servers stream SSE, but `stream: true`
  through the gateway is rejected with 400 rather than half-supported.
- **Single node.** The two GPUs share one host. Gateway usage and rate-limit state live in
  memory, and nothing coordinates multiple gateway replicas.
- **int8 is weight-only and unfused**, so it saves memory but not time.
- **Prices are made up** ($0.20 and $0.35 per 1k tokens) to make cost attribution visible.
- **`deploy/` (Dockerfile, docker-compose with Prometheus) is untested.** Every result here
  was produced from the venv.
