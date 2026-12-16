# Transformer prefill and decoding with a KV cache

A small NumPy transformer compares **prefill**, which processes the
prompt, with **decoding**, which generates one token at a time. Saving
keys and values avoids repeating projections for earlier tokens. Each
new query still attends to the growing history.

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

The script checks that both paths emit **identical tokens** and times
them. Its printed position counts are estimates of repeated work.
For prompt length $`P`$ and $`G`$ new tokens, the uncached loop actually
processes $`GP+G(G-1)/2`$ input positions. The cached loop processes
$`P+G-1`$ because prefill already produces logits for the first token.
The total arithmetic cost also depends on how many keys each query reads.

The final two tables estimate memory use.

- For 40 layers, a model width of 5,120 and FP16 keys and values, each
  cached token needs 819,200 bytes. A 4,096-token context needs **3.125 GiB**
  for its cache alone.
- Seven billion weights require 28, 14, 7 or 3.5 GB at FP32, FP16, INT8
  or INT4 respectively, before additional runtime overhead.

## Architecture

![Transformer prefill and decoding with a KV cache workflow from prompt tokens to generated text](docs/architecture.svg)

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
