# kv-cache-decode-lab

A single-file numpy demo of how LLM inference actually runs: the
**prefill** phase (process the whole prompt in parallel, compute-bound)
and the **decode** phase (one token at a time, memory-bound), and why the
**KV cache** is the difference between quadratic and linear generation
cost.

## What it does

`demo.py` builds a toy causal transformer decoder (single-head attention
plus an MLP per layer, random weights, greedy sampling) and generates the
same continuation two ways:

1. **No cache** -- every step reruns attention over the entire sequence,
   recomputing K/V projections for all previous tokens.
2. **KV cache** -- prefill runs once over the prompt and stores each
   layer's K and V tensors; each decode step then projects Q/K/V only for
   the new token and attends with a vector-matrix product against the
   cached keys and values.

The script asserts both paths emit **identical tokens**, times them
(expect a several-fold wall-clock speedup that grows with generation
length), and reports how many token positions attention had to process in
each mode (quadratic vs linear). It finishes with two memory tables that
make the serving trade-offs concrete:

- KV-cache footprint for a 13B-class config (40 layers, d_model 5120,
  fp16): roughly **1 MB per token**, so a 4K context costs ~4 GB of VRAM
  for the cache alone -- memory that directly competes with batch size.
- Weight memory for a 7B model at FP32 / FP16 / INT8 / INT4
  (28 / 14 / 7 / 3.5 GB), i.e. why INT4 models fit on laptop GPUs.

## Architecture

```mermaid
flowchart LR
    P["prompt tokens"] --> PRE["prefill: all positions in parallel<br/>(compute-bound, fills KV cache)"]
    PRE --> C[("KV cache<br/>K,V per layer")]
    PRE --> T1["first token"]
    T1 --> DEC["decode loop: one token/step<br/>(memory-bound, reads cache)"]
    C --> DEC
    DEC -->|append new K,V| C
    DEC --> OUT["generated text"]
```

## Code map

| File | Responsibility |
| --- | --- |
| `demo.py` | Toy decoder, uncached vs cached generation, timing + equivalence check, memory tables. |
| `requirements.txt` | numpy only. |

## Run it

```bash
pip install -r requirements.txt
python demo.py
python demo.py --prompt-len 64 --gen-len 256   # longer generation, bigger gap
```

## Notes

Real inference stacks push far past this: grouped-query attention and
sliding windows shrink the cache, PagedAttention
([vLLM](https://github.com/vllm-project/vllm)) removes cache
fragmentation, and continuous batching plus speculative decoding keep the
GPU busy during the memory-bound decode phase. This demo isolates just
the core mechanism those systems build on.
