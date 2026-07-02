"""Prefill vs decode, and why the KV cache matters -- in plain numpy.

A toy causal transformer decoder (single-head attention + MLP per layer,
random weights, greedy sampling) generates the same continuation two ways:

1. no cache  -- every decode step reruns attention over the *entire*
   sequence so far (quadratic total work), which is what generation
   would cost if K/V projections were recomputed each step;
2. KV cache  -- prefill processes the prompt once and stores each
   layer's K and V; every decode step then projects Q/K/V only for the
   single new token and attends against the cached keys/values
   (linear total work in generated length).

Both paths produce *identical* tokens; only the cost differs. The script
verifies that, times both, and then prints back-of-the-envelope memory
tables: KV-cache bytes per token for a 13B-class configuration and
weight-memory for a 7B model at FP32/FP16/INT8/INT4.

Usage:
    python demo.py
    python demo.py --prompt-len 64 --gen-len 256 --d-model 256 --layers 4
"""

from __future__ import annotations

import argparse
import time

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class ToyDecoder:
    """A minimal causal decoder: embed -> [attn + MLP] x L -> logits."""

    def __init__(self, vocab=512, d_model=128, n_layers=4, seed=0):
        rng = np.random.default_rng(seed)
        self.vocab, self.d = vocab, d_model
        s = 1.0 / np.sqrt(d_model)
        self.embed = rng.standard_normal((vocab, d_model)) * s
        self.layers = []
        for _ in range(n_layers):
            self.layers.append({
                "wq": rng.standard_normal((d_model, d_model)) * s,
                "wk": rng.standard_normal((d_model, d_model)) * s,
                "wv": rng.standard_normal((d_model, d_model)) * s,
                "wo": rng.standard_normal((d_model, d_model)) * s,
                "w1": rng.standard_normal((d_model, 4 * d_model)) * s,
                "w2": rng.standard_normal((4 * d_model, d_model)) * (s / 2),
            })

    # ---------------- full forward (used by the no-cache path) -----------

    def forward_full(self, token_ids):
        """Run all positions through every layer; return last-position logits."""
        h = self.embed[np.asarray(token_ids)]          # (t, d)
        t = h.shape[0]
        mask = np.triu(np.full((t, t), -1e9), k=1)     # causal mask
        for L in self.layers:
            q, k, v = h @ L["wq"], h @ L["wk"], h @ L["wv"]
            scores = q @ k.T / np.sqrt(self.d) + mask
            h = h + softmax(scores) @ v @ L["wo"]
            h = h + np.tanh(h @ L["w1"]) @ L["w2"]
        return h[-1] @ self.embed.T                    # (vocab,)

    # ---------------- cached path ----------------------------------------

    def prefill(self, token_ids):
        """Process the whole prompt once; return (cache, last logits).

        cache[i] = (K, V) arrays of shape (t, d) for layer i -- the KV cache.
        """
        h = self.embed[np.asarray(token_ids)]
        t = h.shape[0]
        mask = np.triu(np.full((t, t), -1e9), k=1)
        cache = []
        for L in self.layers:
            q, k, v = h @ L["wq"], h @ L["wk"], h @ L["wv"]
            cache.append([k, v])
            scores = q @ k.T / np.sqrt(self.d) + mask
            h = h + softmax(scores) @ v @ L["wo"]
            h = h + np.tanh(h @ L["w1"]) @ L["w2"]
        return cache, h[-1] @ self.embed.T

    def decode_step(self, token_id, cache):
        """One decode step: project q/k/v for the single new token, append
        k/v to the cache, attend (vector-matrix, not matrix-matrix)."""
        h = self.embed[token_id]                       # (d,)
        for L, kv in zip(self.layers, cache):
            q, k, v = h @ L["wq"], h @ L["wk"], h @ L["wv"]
            kv[0] = np.vstack([kv[0], k])              # append new K row
            kv[1] = np.vstack([kv[1], v])              # append new V row
            scores = kv[0] @ q / np.sqrt(self.d)       # (t,)
            h = h + softmax(scores) @ kv[1] @ L["wo"]
            h = h + np.tanh(h @ L["w1"]) @ L["w2"]
        return h @ self.embed.T


def generate_no_cache(model, prompt, n_new):
    ids = list(prompt)
    for _ in range(n_new):
        logits = model.forward_full(ids)               # recompute everything
        ids.append(int(logits.argmax()))
    return ids[len(prompt):]


def generate_with_cache(model, prompt, n_new):
    cache, logits = model.prefill(prompt)              # compute-bound phase
    out = [int(logits.argmax())]
    for _ in range(n_new - 1):                         # memory-bound phase
        logits = model.decode_step(out[-1], cache)
        out.append(int(logits.argmax()))
    return out


def memory_tables():
    print("KV-cache size, 13B-class config (40 layers, d_model=5120, fp16):")
    n_layers, d_model, bytes_per = 40, 5120, 2
    per_token = 2 * n_layers * d_model * bytes_per     # K and V per layer
    print(f"  per token : {per_token / 2**20:6.2f} MiB  (~1 MB/token)")
    for ctx in (1024, 4096, 32768):
        print(f"  {ctx:>6} ctx: {ctx * per_token / 2**30:6.2f} GiB of VRAM, cache alone")
    print()
    print("Weight memory for a 7B-parameter model by precision:")
    params = 7e9
    for name, b in (("FP32", 4), ("FP16/BF16", 2), ("INT8", 1), ("INT4", 0.5)):
        print(f"  {name:<10}: {params * b / 1e9:5.1f} GB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=512)
    args = ap.parse_args()

    model = ToyDecoder(vocab=args.vocab, d_model=args.d_model, n_layers=args.layers)
    rng = np.random.default_rng(1)
    prompt = rng.integers(0, args.vocab, size=args.prompt_len).tolist()

    t0 = time.perf_counter()
    slow = generate_no_cache(model, prompt, args.gen_len)
    t_slow = time.perf_counter() - t0

    t0 = time.perf_counter()
    fast = generate_with_cache(model, prompt, args.gen_len)
    t_fast = time.perf_counter() - t0

    assert slow == fast, "cached and uncached decoding must agree"
    print(f"prompt={args.prompt_len} tokens, generated={args.gen_len} tokens, "
          f"{args.layers} layers, d_model={args.d_model}")
    print(f"  no cache : {t_slow:7.3f} s  ({t_slow / args.gen_len * 1e3:6.2f} ms/token)")
    print(f"  KV cache : {t_fast:7.3f} s  ({t_fast / args.gen_len * 1e3:6.2f} ms/token)")
    print(f"  speedup  : {t_slow / t_fast:5.1f}x   (identical outputs: True)")
    print()

    # Attention work grows quadratically without a cache, linearly with one.
    p, g = args.prompt_len, args.gen_len
    quad = sum(p + i for i in range(1, g + 1))         # positions re-attended
    lin = p + g                                        # each attended once
    print(f"token positions processed by attention: {quad} without cache "
          f"vs {lin} with cache ({quad / lin:.0f}x less work)")
    print()
    memory_tables()


if __name__ == "__main__":
    main()
